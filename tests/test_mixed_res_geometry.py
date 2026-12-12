"""Regression tests for mixed-resolution active-rectangle alignment, HMX timeout enum fix, and Returnal fixture guards."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent


def _fit_rect(src_w: int, src_h: int, grid_w: int, grid_h: int) -> tuple[int, int, int, int]:
    sx = float(src_w) * float(grid_h) / float(src_h)
    sy = float(src_h) * float(grid_w) / float(src_w)
    fit_w = max(16, min(grid_w, int(round(min(float(grid_w), sx)))))
    fit_h = max(16, min(grid_h, int(round(min(float(grid_h), sy)))))
    off_x = (grid_w - fit_w) // 2
    off_y = (grid_h - fit_h) // 2
    return off_x, off_y, fit_w, fit_h


def _bridge_map_coord(c2: int, w2: int, off2: int, fit2: int, w1: int, off1: int, fit1: int, legacy: bool = False) -> float:
    if legacy:
        return max(0.0, min(float(w1 - 1), (float(c2) + 0.5) * (float(w1) / float(w2)) - 0.5))
    xc = max(off2, min(off2 + fit2 - 1, c2))
    x1_raw = float(off1) + ((float(xc) + 0.5 - float(off2)) / float(fit2)) * float(fit1) - 0.5
    return max(0.0, min(float(w1 - 1), x1_raw))


class TestMixedResGeometryAndPowerPolicy(unittest.TestCase):
    def test_2880x1800_320_to_384_active_rect_coordinates(self) -> None:
        o1x, o1y, f1w, f1h = _fit_rect(2880, 1800, 320, 192)
        o2x, o2y, f2w, f2h = _fit_rect(2880, 1800, 384, 224)
        self.assertEqual((o1x, o1y, f1w, f1h), (6, 0, 307, 192))
        self.assertEqual((o2x, o2y, f2w, f2h), (13, 0, 358, 224))

        # Legacy bug mapped col 13 -> 10.75; image-aligned maps col 13 -> ~5.928771
        self.assertAlmostEqual(_bridge_map_coord(13, 384, o2x, f2w, 320, o1x, f1w, legacy=True), 10.75, places=4)
        c13 = _bridge_map_coord(13, 384, o2x, f2w, 320, o1x, f1w, legacy=False)
        self.assertAlmostEqual(c13, 5.928771, places=5)
        # Left padded border repeats edge active coordinate (consistent with downsample_proxy edge extension)
        for c in range(0, 13):
            self.assertEqual(_bridge_map_coord(c, 384, o2x, f2w, 320, o1x, f1w), c13)
        # Right active edge & right padded border
        c370 = _bridge_map_coord(370, 384, o2x, f2w, 320, o1x, f1w)
        self.assertAlmostEqual(c370, 312.071229, places=5)
        for c in range(371, 384):
            self.assertEqual(_bridge_map_coord(c, 384, o2x, f2w, 320, o1x, f1w), c370)
        # Center maps exact center of active rect (191.5 -> 159.0)
        mid = 0.5 * (
            _bridge_map_coord(191, 384, o2x, f2w, 320, o1x, f1w)
            + _bridge_map_coord(192, 384, o2x, f2w, 320, o1x, f1w)
        )
        self.assertAlmostEqual(mid, 159.0, places=5)

    def test_16_9_and_21_9_vertical_active_rect_coordinates(self) -> None:
        # 16:9 1920x1080: 320x192 (off_y=6, fit_h=180) -> 384x224 (off_y=4, fit_h=216)
        _, o1y, _, f1h = _fit_rect(1920, 1080, 320, 192)
        _, o2y, _, f2h = _fit_rect(1920, 1080, 384, 224)
        self.assertEqual((o1y, f1h), (6, 180))
        self.assertEqual((o2y, f2h), (4, 216))
        self.assertAlmostEqual(_bridge_map_coord(4, 224, o2y, f2h, 192, o1y, f1h), 5.916667, places=5)

        # 21:9 2560x1080: 320x192 (off_y=28, fit_h=135) -> 384x224 (off_y=31, fit_h=162)
        _, u1y, _, uf1h = _fit_rect(2560, 1080, 320, 192)
        _, u2y, _, uf2h = _fit_rect(2560, 1080, 384, 224)
        self.assertEqual((u1y, uf1h), (28, 135))
        self.assertEqual((u2y, uf2h), (31, 162))
        self.assertAlmostEqual(_bridge_map_coord(31, 224, u2y, uf2h, 192, u1y, uf1h), 27.916667, places=5)

    def test_same_resolution_identity(self) -> None:
        o1x, _, f1w, _ = _fit_rect(2880, 1800, 384, 224)
        for c in range(o1x, o1x + f1w):
            self.assertAlmostEqual(_bridge_map_coord(c, 384, o1x, f1w, 384, o1x, f1w), float(c), places=5)

    def test_native_bridge_and_power_policy_invariants(self) -> None:
        eng_src = (ROOT / "native" / "universal_teacher_engine.hpp").read_text(encoding="utf-8")
        self.assertIn("bridge_map_coord(", eng_src)
        self.assertIn("bridge_cache_.off1_x", eng_src)
        self.assertIn("bridge_cache_.fit2_w", eng_src)
        self.assertIn("off1_x == off_x_ && off1_y == off_y_", eng_src)

        for rel in ("native/universal_hexagon_overlay.cpp", "native/teacher_v35_unified_bench.cpp"):
            txt = (ROOT / rel).read_text(encoding="utf-8")
            # Enum constant must NEVER be guarded by #ifdef!
            self.assertNotIn("#ifdef QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_HMX_TIMEOUT_INTERVAL_US", txt)
            self.assertIn("QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_HMX_TIMEOUT_INTERVAL_US", txt)

        ov_src = (ROOT / "native" / "universal_hexagon_overlay.cpp").read_text(encoding="utf-8")
        for flag in ("--audit-power", "--verify-geometry", "--max-npu-hz", "--relax-idle-power", "--session-log", "--legacy-bridge"):
            self.assertIn(flag, ov_src)

    def test_prep_returnal_frame_refuses_placeholder_fallback(self) -> None:
        prep_path = ROOT / "results" / "probes" / "prep_returnal_frame.py"
        if not prep_path.is_file():
            self.skipTest("results/probes/prep_returnal_frame.py not present")
        spec = importlib.util.spec_from_file_location("prep_returnal_frame_test", prep_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with self.assertRaises(KeyError):
            mod.resolve_returnal_scene("nonexistent_scene")
        with tempfile.TemporaryDirectory() as td:
            # Even if an unrelated astronaut.png exists under assets/, resolve_returnal_scene MUST raise FileNotFoundError!
            fake_root = Path(td)
            (fake_root / "assets" / "offline-scenes").mkdir(parents=True)
            (fake_root / "assets" / "offline-scenes" / "astronaut.png").write_bytes(b"fake")
            with self.assertRaises(FileNotFoundError):
                mod.resolve_returnal_scene("returnal_live_01", root=fake_root)


if __name__ == "__main__":
    unittest.main()
