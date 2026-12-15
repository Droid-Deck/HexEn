"""Regression checks for matched session counters and isolated A ladder controls."""
import tempfile
import unittest
from pathlib import Path

from scripts.benchmark_sustained_session import compare_to_bypass, select_game, session_table, window_power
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

    def test_battery_is_separate_and_ac_transitions_disqualify_the_run(self):
        points = [{**s, "ac": False, "discharging": True,
                   "power_mw": {"BATTERY": 14000, "SOC": 6000},
                   "rail_source": {"BATTERY": "Windows battery discharge"}} for s in self.samples]
        energy = correction_energy(self.session, points)
        self.assertEqual(energy["rails"]["BATTERY"]["gross_mj_per_fresh"], 7000)
        self.assertNotIn("NPU", energy["rails"])
        points[3]["discharging"] = False
        self.assertNotIn("BATTERY", window_power(points, [1000, 11000]))
        points[4]["ac"] = True
        self.assertFalse(window_power(points, [1000, 11000]))

    def test_bypass_is_paired_across_reverse_order_and_matching_sources(self):
        data = dict(arm="sync", round=2, counters=dict(npu_calls=40),
                    overall=dict(fresh_corrections_per_s=2),
                    renderer=dict(status="measured",pid=7,fps=59,between_presents_ms=dict(p95=18)),
                    correction_energy=correction_energy(self.session, self.samples))
        self.session["overall"]["fresh_corrections"] = 0
        base = dict(arm="bypass", round=2, counters=dict(npu_calls=0),
                    renderer=dict(status="measured",pid=7,fps=60,between_presents_ms=dict(p95=17)),
                    correction_energy=correction_energy(self.session,
                        [{**s, "power_mw": {"SOC": 2000}} for s in self.samples]))
        self.assertFalse(base["correction_energy"]["rails"])
        arms = {"2_sync": data, "2_bypass": base}
        pair = compare_to_bypass(arms)["2_sync"]
        self.assertEqual(pair["game_fps_delta"], -1)
        self.assertEqual(pair["game_p95_delta_ms"], 1)
        self.assertEqual(pair["rail_delta"]["SOC"]["mj_per_fresh"], 500)
        self.assertNotIn("NPU", pair["rail_delta"])
        base["renderer"]["pid"] = 8
        base["correction_energy"]["window_power"]["SOC"]["source"] = "HWiNFO"
        self.assertEqual(compare_to_bypass(arms), {})
        base["renderer"]["pid"] = 7
        base["round"] = 1
        self.assertEqual(compare_to_bypass(arms), {})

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

    def test_paired_work_and_order(self):
        from scripts.benchmark_sustained_session import session_order, paired_work
        order = session_order(["sync", "async"], 2, True)
        self.assertEqual([(a, v) for _, a, v in order[:4]], [(a, v) for _, a, v in reversed(order[4:])])
        def row(variant, time, source="PDH"):
            rail = dict(source=source, gross_mj_per_fresh=time)
            return dict(variant=variant, arm="sync", round=1, resolution=[2880, 1800],
                        overall=dict(fresh_corrections=10, qnn_ms_p95=time),
                        correction_energy=dict(rails={"SOC":rail}))
        arms = {"a": row("candidate", 12)}
        self.assertFalse(paired_work(arms))
        arms["b"] = row("control", 14, "HWiNFO")
        work = paired_work(arms)["sync"]
        self.assertEqual(work["qnn_ms_p95"], {"delta": -2, "pairs": 1})
        self.assertNotIn("SOC_mj_per_fresh", work)
        arms["b"] = row("control", 14)
        self.assertEqual(paired_work(arms)["sync"]["SOC_mj_per_fresh"]["delta"], -2)
        arms["b"]["overall"]["fresh_corrections"] = 0
        self.assertFalse(paired_work(arms))

    def test_local_motion_requires_the_expected_mode_and_real_samples(self):
        sess = dict(config=dict(sync_mode=False, temporal_reprojection=True, local_motion=False),
                    overall=dict(suppressed_edits=1))
        with self.assertRaisesRegex(RuntimeError, "Local motion state"):
            verify_replay_mode("async_local", sess)
        sess["config"]["local_motion"] = True
        with self.assertRaisesRegex(RuntimeError, "No local motion"):
            verify_replay_mode("async_local", sess)
        sess["async_handoff"] = dict(local_motion_frames=42)
        verify_replay_mode("async_local", sess)
        with self.assertRaisesRegex(RuntimeError, "Local motion state"):
            verify_replay_mode("async_reproject", sess)

    def test_async_reprojection_requires_scene_cut_telemetry(self):
        sess = {"config": {"sync_mode": False, "temporal_reprojection": True}}
        with self.assertRaisesRegex(RuntimeError, "scene cuts"):
            verify_replay_mode("async_reproject", sess)
        sess["overall"] = {"suppressed_edits": 0}
        verify_replay_mode("async_reproject", sess)
        sess["config"]["temporal_reprojection"] = False
        with self.assertRaisesRegex(RuntimeError, "temporal reprojection"):
            verify_replay_mode("async_reproject", sess)

    def test_session_table_distinguishes_game_and_replay(self):
        data = dict(overall=dict(game_frame_p95_ms=16.67, qnn_ms_p95=9, correction_age_p95_ms=11,
                                 distinct_enhanced_presents=50, fresh_corrections_per_s=2),
                    counters=dict(npu_calls=40), correction_energy=correction_energy(self.session, []),
                    power_audit=dict(deadline=dict(inference_frames=40, duty_frames=8, blocked=True)))
        summary = dict(preset="1x_384", arms={"sync": data})
        table = session_table(summary)
        self.assertIn("16.67 | - | - | 9.00", table)
        self.assertIn("8/40 fallback", table)
        data["overall"].update(capture_lead_p95_ms=1.5, source_to_present_p95_ms=12.5,
                               source_age_samples=48, suppressed_edits=2)
        self.assertIn("1.50 | 12.50 | 48 | 2", session_table(summary))
        data["async_handoff"] = dict(late_checks=11, late_hits=9, late_wait_ms=5)
        self.assertIn("9 | 11 | 5.00", session_table(summary))
        data["async_handoff"].update(local_motion_applied=15, local_motion_frames=17,
                                     local_motion_ms_median=.087, local_motion_ms_p95=.199)
        self.assertIn("15 | 17 | 0.087 | 0.199", session_table(summary))
        data["overall"]["fresh_corrections"] = 10
        data["process_cpu"] = {"total_ms": 110}
        data["unified_graph_work"] = {"execute_ms_per_fresh": 9.5}
        self.assertIn("9.50 | 11.00 | 40", session_table(summary))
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
