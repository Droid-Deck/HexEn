"""Unit tests for Experiments 1 (288x160->384x224), 2 (zero-copy PublishedEffect async display), and 3 (Preset A b70 FFN banding)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
import numpy as np

from scripts import convert_dlss5_weights as conv
from scripts import export_teacher_tiers as tiers
from scripts import export_teacher_v35_preseta as v35a
from tests.test_mixed_res_geometry import _bridge_map_coord, _fit_rect
from tests.test_preseta_strips_and_dlbc import _synthetic_c32_block_weights, _synthetic_ranges

ROOT = Path(__file__).resolve().parent.parent


class TestThreeExperiments(unittest.TestCase):
    # --- Experiment 1: 288x160 -> 384x224 geometry, pyramid, and preset backward compatibility ---
    def test_exp1_288_spec_and_pyramid(self) -> None:
        self.assertEqual(conv.RES_SPECS["288"], (288, 160, 288, 160))
        # Default profiles must remain untouched (320 is floor of default unified/fast profiles)
        self.assertNotIn("288", conv.PROFILES["unified"]["resolutions"])
        self.assertNotIn("288", conv.PROFILES["fast"]["resolutions"])
        self.assertEqual(
            tiers.make_levels(288, 160),
            [(80, 144), (40, 72), (20, 36), (12, 20), (8, 12), (4, 8)],
        )

    def test_exp1_preset_list_backward_compat_and_optin_288(self) -> None:
        default_presets = conv.build_presets_for_graphs(["320", "384", "448", "512", "640"])
        self.assertEqual(len(default_presets), 12)
        self.assertFalse(any("288" in p["id"] for p in default_presets))

        probe_presets = conv.build_presets_for_graphs(["288", "320", "384"])
        ids = [p["id"] for p in probe_presets]
        self.assertIn("1x_288", ids)
        self.assertIn("2x_288", ids)
        self.assertIn("2x_288_384", ids)
        self.assertIn("2x_320_384", ids)

    def test_exp1_288_to_384_active_rect_mapping(self) -> None:
        # 16:10 2880x1800: 288x160 -> [16, 0, 256, 160], 384x224 -> [13, 0, 358, 224]
        o1x, o1y, f1w, f1h = _fit_rect(2880, 1800, 288, 160)
        o2x, o2y, f2w, f2h = _fit_rect(2880, 1800, 384, 224)
        self.assertEqual((o1x, o1y, f1w, f1h), (16, 0, 256, 160))
        self.assertEqual((o2x, o2y, f2w, f2h), (13, 0, 358, 224))
        self.assertAlmostEqual(_bridge_map_coord(13, 384, o2x, f2w, 288, o1x, f1w, legacy=True), 9.625, places=4)
        c13 = _bridge_map_coord(13, 384, o2x, f2w, 288, o1x, f1w, legacy=False)
        self.assertAlmostEqual(c13, 15.857542, places=5)
        self.assertEqual(_bridge_map_coord(0, 384, o2x, f2w, 288, o1x, f1w, legacy=False), c13)
        c370 = _bridge_map_coord(370, 384, o2x, f2w, 288, o1x, f1w, legacy=False)
        self.assertAlmostEqual(c370, 271.142458, places=5)
        self.assertEqual(_bridge_map_coord(383, 384, o2x, f2w, 288, o1x, f1w, legacy=False), c370)
        mid = 0.5 * (
            _bridge_map_coord(191, 384, o2x, f2w, 288, o1x, f1w, legacy=False)
            + _bridge_map_coord(192, 384, o2x, f2w, 288, o1x, f1w, legacy=False)
        )
        self.assertAlmostEqual(mid, 143.5, places=5)

        # 16:9 1920x1080 & 21:9 2560x1080 active rect fit checks
        self.assertEqual(_fit_rect(1920, 1080, 288, 160), (2, 0, 284, 160))
        self.assertEqual(_fit_rect(2560, 1080, 288, 160), (0, 19, 288, 122))

    # --- Experiment 2: Zero-copy PublishedEffect C++ contract ---
    def test_exp2_zerocopy_published_effect_contract(self) -> None:
        eng_src = (ROOT / "native" / "universal_teacher_engine.hpp").read_text(encoding="utf-8")
        self.assertIn("struct PublishedEffect", eng_src)
        self.assertIn("void run_back_into(", eng_src)
        self.assertIn("void decode_pass2_total_edit_into(", eng_src)

        ov_src = (ROOT / "native" / "universal_hexagon_overlay.cpp").read_text(encoding="utf-8")
        for sym in (
            "using universal_teacher::PublishedEffect;",
            "acquire_writable_effect()",
            "std::shared_ptr<const PublishedEffect> ready_effect;",
            "std::shared_ptr<const PublishedEffect> disp_effect;",
            "--legacy-async-copy",
            "--verify-async-zerocopy",
        ):
            self.assertIn(sym, ov_src)

    # --- Experiment 3: Preset A 512x288 b70 FFN horizontal banding ---
    def test_exp3_b70_ffn_band24_structure_and_weight_sharing(self) -> None:
        w = _synthetic_c32_block_weights()
        ranges = _synthetic_ranges(70)
        with tempfile.TemporaryDirectory() as td_c, tempfile.TemporaryDirectory() as td_b:
            bc = v35a.TeacherV35PresetABuilder(
                Path(td_c), ranges,
                ffn_u16_blocks={70}, attn_u16_blocks={70}, skip_u8_blocks=set(),
                act_map={70: "sigmul"}, b70_ffn_band_h=None,
            )
            xc = bc.add_act("b0_in", [1, 288, 512, 32], role=1)
            bc.add_preseta_block(70, xc, "b0_in", 288, 512, 32, 1, w, role=2)

            bb = v35a.TeacherV35PresetABuilder(
                Path(td_b), ranges,
                ffn_u16_blocks={70}, attn_u16_blocks={70}, skip_u8_blocks=set(),
                act_map={70: "sigmul"}, b70_ffn_band_h=24,
            )
            xb = bb.add_act("b0_in", [1, 288, 512, 32], role=1)
            bb.add_preseta_block(70, xb, "b0_in", 288, 512, 32, 1, w, role=2)

            # Exact 12 horizontal bands of 24 rows, sharing single static (w1_w, w1_b) and (w2_w, w2_b)
            w1_nodes = [n for n in bb.nodes if n["type"] == "Conv2d" and ("_w1_c" in n["name"])]
            w2_nodes = [n for n in bb.nodes if n["type"] == "Conv2d" and ("_w2_c" in n["name"])]
            self.assertEqual(len(w1_nodes), 12)
            self.assertEqual(len(w2_nodes), 12)
            self.assertEqual(len({(n["inputs"][1], n["inputs"][2]) for n in w1_nodes}), 1)
            self.assertEqual(len({(n["inputs"][1], n["inputs"][2]) for n in w2_nodes}), 1)

            # Concat reassembly along axis=1 with matching shape & encoding to control b70_w2_c
            cat_nodes = [n for n in bb.nodes if n["name"] == "b70_w2_cat"]
            self.assertEqual(len(cat_nodes), 1)
            self.assertEqual(len(cat_nodes[0]["inputs"]), 12)
            self.assertEqual(bb.tensors[cat_nodes[0]["outputs"][0]]["shape"], [1, 288, 512, 32])
            ctrl_w2_t = next(t for t in bc.tensors if t["name"] == "b70_w2_c")
            band_cat_t = bb.tensors[cat_nodes[0]["outputs"][0]]
            self.assertEqual(ctrl_w2_t["enc"], band_cat_t["enc"])

            # Identical parameter count, MAC count, and untouched 8 coarse384 attention strips
            self.assertEqual(bc.param_count, bb.param_count)
            self.assertEqual(bc.mac_count, bb.mac_count)
            sc_ctrl = sum(1 for n in bc.nodes if n["type"] == "MatMul" and "_sc" in n["name"])
            sc_band = sum(1 for n in bb.nodes if n["type"] == "MatMul" and "_sc" in n["name"])
            self.assertEqual(sc_ctrl, 8)
            self.assertEqual(sc_band, 8)

    def test_exp3_b70_band_does_not_affect_b00_and_rejects_indivisible_height(self) -> None:
        w = _synthetic_c32_block_weights()
        with tempfile.TemporaryDirectory() as td0, tempfile.TemporaryDirectory() as td1:
            r0 = _synthetic_ranges(0)
            b_plain = v35a.TeacherV35PresetABuilder(
                Path(td0), r0, ffn_u16_blocks={0}, attn_u16_blocks={0}, skip_u8_blocks=set(),
                act_map={0: "sigmul"}, b70_ffn_band_h=None,
            )
            b_plain.add_preseta_block(0, b_plain.add_act("b0_in", [1, 288, 512, 32], role=1), "b0_in", 288, 512, 32, 0, w, role=2)

            b_with70 = v35a.TeacherV35PresetABuilder(
                Path(td1), r0, ffn_u16_blocks={0}, attn_u16_blocks={0}, skip_u8_blocks=set(),
                act_map={0: "sigmul"}, b70_ffn_band_h=24,
            )
            b_with70.add_preseta_block(0, b_with70.add_act("b0_in", [1, 288, 512, 32], role=1), "b0_in", 288, 512, 32, 0, w, role=2)
            self.assertEqual([n["name"] for n in b_plain.nodes], [n["name"] for n in b_with70.nodes])

        with tempfile.TemporaryDirectory() as td_bad:
            b_bad = v35a.TeacherV35PresetABuilder(
                Path(td_bad), _synthetic_ranges(70), ffn_u16_blocks={70}, attn_u16_blocks={70}, skip_u8_blocks=set(),
                act_map={70: "sigmul"}, b70_ffn_band_h=25,
            )
            with self.assertRaises(ValueError):
                b_bad.add_preseta_block(70, b_bad.add_act("b0_in", [1, 288, 512, 32], role=1), "b0_in", 288, 512, 32, 1, w, role=2)


if __name__ == "__main__":
    unittest.main()
