"""Unit tests for the active Returnal motion, history, registration, and shared-head paths."""

import unittest

import numpy as np

from nrprobe import recorded_motion as motion

# Student-history and registration tests exercise private research modules that live in the
# gitignored scripts/archive/ folder. They run locally when that folder exists and skip in a
# public clone.
try:
    from nrprobe.student_history import TemporalStudent
    from scripts.audit_returnal_output_phases import flat_probe, high_pass
    from scripts.audit_returnal_suit_pairs import aligned
    from scripts import train_returnal_student_v2 as student_v2
    HAVE_ARCHIVE = True
except ImportError:
    HAVE_ARCHIVE = False
needs_archive = unittest.skipUnless(HAVE_ARCHIVE, "needs private scripts/archive research modules")


class RecordedMotionTests(unittest.TestCase):
    def test_identical_frames_zero_flow_and_full_confidence(self):
        flat = np.full((64, 80, 3), 0.35, dtype=np.float32)
        result = motion.estimate(flat, flat)
        self.assertFalse(result.cut)
        self.assertTrue(np.all(result.xy == 0))
        self.assertTrue(np.all(result.confidence == 1))

    def test_known_translation_recovers_displacement(self):
        rng = np.random.default_rng(7)
        h, w = 96, 128
        y, x = np.indices((h, w), dtype=np.float32)
        base = np.stack([
            0.5 + 0.3 * np.sin(x * 0.25) * np.cos(y * 0.22),
            0.5 + 0.3 * np.cos((x + y) * 0.18),
            0.5 + 0.25 * np.sin((x - y) * 0.21),
        ], axis=-1).astype(np.float32)
        base = np.clip(base + rng.normal(0, 0.03, base.shape).astype(np.float32), 0.0, 1.0)
        # Shift content right by +3 and down by -2 so current(x, y) == previous(x - 3, y + 2).
        dx, dy = 3, -2
        current = np.roll(np.roll(base, dx, axis=1), dy, axis=0)
        result = motion.estimate(current, base)
        self.assertFalse(result.cut)
        interior = np.s_[16:-16, 16:-16]
        conf = result.confidence[interior]
        self.assertGreater(float(np.mean(conf > 0.5)), 0.8)
        est_dx = float(np.median(result.xy[interior][..., 0][conf > 0.5]))
        est_dy = float(np.median(result.xy[interior][..., 1][conf > 0.5]))
        self.assertAlmostEqual(est_dx, -dx, delta=0.25)
        self.assertAlmostEqual(est_dy, -dy, delta=0.25)

    def test_scene_cut_zeroes_confidence(self):
        rng = np.random.default_rng(11)
        prev = np.full((64, 64, 3), 0.1, dtype=np.float32)
        curr = np.clip(0.85 + rng.normal(0, 0.05, (64, 64, 3)).astype(np.float32), 0.0, 1.0)
        result = motion.estimate(curr, prev)
        self.assertTrue(result.cut)
        self.assertTrue(np.all(result.confidence == 0))

    def test_rejects_invalid_inputs(self):
        img = np.zeros((64, 64, 3), dtype=np.float32)
        bad = img.copy()
        bad[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            motion.estimate(bad, img)
        with self.assertRaises(ValueError):
            motion.estimate(np.zeros((16, 16, 3), dtype=np.float32), np.zeros((16, 16, 3), dtype=np.float32))

    def test_resize_flow_scales_displacement_units(self):
        flow = np.ones((24, 40, 2), dtype=np.float32) * np.array([2.0, -3.0], dtype=np.float32)
        resized = motion.resize_flow(flow, (48, 80))
        self.assertEqual(resized.shape, (48, 80, 2))
        self.assertTrue(np.allclose(resized[..., 0], 4.0, atol=1e-5))
        self.assertTrue(np.allclose(resized[..., 1], -6.0, atol=1e-5))


@needs_archive
class StudentHistoryTests(unittest.TestCase):
    def _student(self, spatial, **kwargs):
        return TemporalStudent(
            spatial,
            pre_weights=np.zeros((12, 3), dtype=np.float32),
            blend_weights=np.array([0.0, 0.0, 0.0, 0.0, 10.0], dtype=np.float32),
            blend_cap=0.5,
            **kwargs,
        )

    def test_zero_strength_bypasses_spatial_and_clears_state(self):
        calls = []

        def spatial(x):
            calls.append(1)
            return np.clip(x + 0.1, 0, 1)

        student = self._student(spatial)
        frame = np.full((16, 20, 3), 0.4, dtype=np.float32)
        student.step(frame, 0)
        self.assertIsNotNone(student.state)
        out = student.step(frame, 1, strength=0.0)
        self.assertEqual(len(calls), 1)
        self.assertIsNone(student.state)
        self.assertTrue(np.array_equal(out, frame))

    def test_valid_mask_and_reset_guard_history(self):
        offset = [0.2]

        def spatial(x):
            return np.clip(x + offset[0], 0, 1)

        student = self._student(spatial, use_input=False, use_blend=True)
        frame = np.full((16, 16, 3), 0.3, dtype=np.float32)
        first = student.step(frame, 0)
        self.assertTrue(np.allclose(first, 0.5, atol=1e-5))

        offset[0] = 0.0
        zero_motion = np.zeros((16, 16, 2), dtype=np.float32)
        valid = np.zeros((16, 16), dtype=bool)
        valid[:8, :] = True
        second = student.step(frame, 1, motion=zero_motion, valid=valid)
        # Upper half blends ~0.5 toward previous 0.5 => ~0.4; lower half stays at spatial 0.3.
        self.assertGreater(float(second[:8].mean()), 0.39)
        self.assertTrue(np.allclose(second[8:], 0.3, atol=1e-5))

        # Reset must ignore carried state even on consecutive frame index.
        reset_out = student.step(frame, 2, motion=zero_motion, valid=np.ones((16, 16), dtype=bool), reset=True)
        self.assertTrue(np.allclose(reset_out, 0.3, atol=1e-5))


@needs_archive
class RegistrationAndSharedHeadTests(unittest.TestCase):
    def test_padded_filter_exact_self_correlation_and_large_shift_tracking(self):
        rng = np.random.default_rng(42)
        img = rng.integers(30, 220, size=(220, 260, 3), dtype=np.uint8)
        box = (80, 70, 114, 111)

        _, _, self_padded = aligned(img, img, box, radius=24, padded_filter=True)
        self.assertEqual(self_padded["shift"], (0, 0))
        self.assertAlmostEqual(self_padded["correlation"], 1.0, places=5)

        # Shift content by (+42, -19): exceeds default RADIUS=24, recovered cleanly with radius=64.
        shifted = np.roll(np.roll(img, 42, axis=1), -19, axis=0)
        _, _, clipped = aligned(img, shifted, box)
        self.assertNotEqual(clipped["shift"], (42, -19))

        _, _, found = aligned(img, shifted, box, radius=64, padded_filter=True)
        self.assertEqual(found["shift"], (42, -19))
        self.assertGreater(found["correlation"], 0.99)

    def test_shared_head_high_pass_and_flat_probe_invariants(self):
        flat = np.full((12, 16, 3), 0.25, dtype=np.float32)
        self.assertTrue(np.all(high_pass(flat) == 0))

        rng = np.random.default_rng(123)
        hidden = rng.standard_normal((16, 20, 64)).astype(np.float32)
        matrix = rng.standard_normal((64, 48)).astype(np.float32) * 0.05
        shared = matrix.reshape(64, 16, 3).mean(axis=1)
        result = flat_probe(hidden, matrix, shared, (48, 36, 96, 84))
        self.assertEqual(result["shared_phase_rgb8_rms"], 0.0)
        self.assertGreater(result["packed_phase_rgb8_rms"], 0.0)

    def test_student_v2_bilinear_lift_matches_reference_and_exact_adjoint(self):
        rng = np.random.default_rng(99)
        grid = rng.standard_normal((2, 90, 160, 3)).astype(np.float32)
        lifted = student_v2.lift_edit_forward(grid)
        ref = student_v2.screen.capacity.resize_edit(grid[0], 360, 640)
        self.assertTrue(np.allclose(lifted[0], ref, rtol=0, atol=1e-6))

        grad_out = rng.standard_normal(lifted.shape).astype(np.float32)
        grad_in = student_v2.lift_edit_adjoint(grad_out)
        lhs = float(np.sum(lifted.astype(np.float64) * grad_out.astype(np.float64)))
        rhs = float(np.sum(grid.astype(np.float64) * grad_in.astype(np.float64)))
        self.assertAlmostEqual(lhs, rhs, places=3)

    def test_student_v2_packed_horizontal_flip_is_involution(self):
        rng = np.random.default_rng(77)
        packed = rng.integers(0, 65535, size=(1, 96, 160, 48), dtype=np.uint16)
        flipped = student_v2.flip_packed_horiz(packed)
        self.assertFalse(np.array_equal(packed, flipped))
        self.assertTrue(np.array_equal(packed, student_v2.flip_packed_horiz(flipped)))


if __name__ == "__main__":
    unittest.main()
