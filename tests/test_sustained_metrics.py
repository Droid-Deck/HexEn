"""Regression checks for matched session counters and isolated A ladder controls."""
import tempfile
import unittest
from pathlib import Path

from scripts.benchmark_sustained_session import select_game, session_table
from scripts.qnn_game_trace import GameTrace, renderer_stats

from scripts.benchmark_sustained_session import correction_energy, verify_replay_mode
from scripts.npu_ffn import decoder_band_schedules, schedules


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.session = dict(wall_window_epoch_ms=[1000, 11000], elapsed_s=10,
                            overall=dict(fresh_corrections=20, distinct_enhanced_presents=50),
                            counters=dict(npu_calls=40))
        self.samples = [dict(ts=i*1000, power_mw={"SOC": 3000, "NPU": i*100})
                        for i in range(1, 12)]

    def test_fresh_denominator_and_window(self):
        outside = dict(ts=900, power_mw={"SOC": 99000, "NPU": 99000})
        result = correction_energy(self.session, [outside, *reversed(self.samples), self.samples[0]])
        self.assertEqual(result["rails"]["SOC"]["gross_mj_per_fresh"], 1500)
        self.assertEqual(result["rails"]["NPU"]["gross_mj_per_fresh"], 300)
        self.assertNotIn("SYSTEM", result["rails"])
        self.assertEqual(result["rails"]["NPU"]["gross_mj_per_distinct"], 120)
        self.assertEqual(result["status"], "measured")

    def test_no_estimates_for_missing_stale_or_sparse_samples(self):
        for samples in ([], self.samples[:2], self.samples[4:], self.samples[:3] + self.samples[-3:],
                        [dict(ts=i*1000, power_mw={"SOC": -1, "SYSTEM": 0, "NPU": float("nan")})
                         for i in range(1, 12)]):
            self.assertEqual(correction_energy(self.session, samples)["rails"], {})
        self.session["overall"]["fresh_corrections"] = 0
        self.assertEqual(correction_energy(self.session, self.samples)["rails"], {})
        self.session["overall"].pop("fresh_corrections")
        self.assertEqual(correction_energy(self.session, self.samples)["rails"], {})

    def test_hwinfo_poll_time_and_source_continuity(self):
        samples = [{**s, "rail_source": {"NPU": "HWiNFO"}, "rail_ts": {"NPU": 1000}} for s in self.samples]
        self.assertNotIn("NPU", correction_energy(self.session, samples)["rails"])
        for s in samples:
            s["rail_ts"]["NPU"] = s["ts"]
        self.assertEqual(correction_energy(self.session, samples)["rails"]["NPU"]["source"], "HWiNFO")
        samples[-1]["rail_source"]["NPU"] = "Windows PDH"
        self.assertNotIn("NPU", correction_energy(self.session, samples)["rails"])

    def test_reprojection_flag_checked(self):
        config = dict(sync_mode=True, npu_deadline_hz=60)
        with self.assertRaises(RuntimeError):
            verify_replay_mode("sync_reproject_60", {"config": config})
        config["temporal_reprojection"] = True
        verify_replay_mode("sync_reproject_60", {"config": config})

    def test_game_target(self):
        windows = [dict(title="Game", hwnd=123, pid=456), dict(title="Game launcher", hwnd=3, pid=4)]
        self.assertEqual(select_game("GAME", windows), (123, 456))
        for title in ("", "  ", "Gam", "missing"):
            with self.assertRaises(ValueError):
                select_game(title, windows)

    def test_session_table_distinguishes_game_and_replay(self):
        data = dict(overall=dict(game_frame_p95_ms=16.67, qnn_ms_p95=9, correction_age_p95_ms=11,
                                 distinct_enhanced_presents=50, fresh_corrections_per_s=2),
                    counters=dict(npu_calls=40), correction_energy=correction_energy(self.session, []),
                    power_audit=dict(deadline=dict(inference_frames=40, duty_frames=8, blocked=True)))
        summary = dict(preset="1x_384", arms={"sync": data})
        table = session_table(summary)
        self.assertIn("16.67 | - | - | 9.00", table)
        self.assertIn("8/40 fallback", table)
        self.assertIn("No power samples", table)
        data["renderer"] = dict(fps=42, between_presents_ms=dict(p95=26))
        self.assertIn("16.67 | 42.00 | 26.00 | 9.00", session_table(summary))

    def test_renderer_window_and_validation(self):
        session = dict(qpc_window=[100, 160], qpc_frequency=1000, elapsed_s=.06)
        header = "pid,qpc_frequency,present_start_qpc,swap_chain_index,between_presents_ms,until_displayed_ms,dropped"
        good = ["5,1000,90,2,99,,0", "5,1000,100,1,10,8,0", "5,1000,120,1,20,,1",
                "5,1000,135,1,15,7,0", "5,1000,160,1,25,10,0", "5,1000,180,2,20,12,0"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "game.csv"
            path.write_text("\n".join([header, *good]))
            stats = renderer_stats(path, 5, session)
            self.assertEqual((stats["presents"], stats["dropped"], stats["fps"]), (4, 1, 50))
            self.assertEqual(stats["between_presents_ms"]["p95"], 25)
            self.assertEqual(stats["displayed_samples"], 3)
            for invalid in ("6,1000,120,1,20,,1", "5,1001,120,1,20,,1", "5,1000,120,2,20,,1",
                            "5,1000,120,1,nan,,1", "5,1000,120,1,12,,1", "5,1000,100,1,0,,1"):
                path.write_text("\n".join([header, *good[:2], invalid, *good[3:]]))
                self.assertEqual(GameTrace(5, path).summarize(session)["status"], "unavailable")
            path.write_text("\n".join([header, *good[:4]]))
            with self.assertRaisesRegex(ValueError, "80%"):
                renderer_stats(path, 5, session)

    def test_only_decoder_band_changes(self):
        plans = decoder_band_schedules()
        self.assertEqual(plans["d4merge16"], schedules("a512")["d4merge16"])
        for rows in (8, 16, 24, 32):
            self.assertEqual(plans[f"d4merge{rows}"],
                             {"b70": 4, "ffn": {"tiles": {"b70": rows}, "merge": True}})
