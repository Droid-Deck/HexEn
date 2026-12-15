"""Unit tests for the four V3.6 Preset B energy-reduction candidates, defaults preservation,
trapezoidal EnergyMeter integration, and predeclared tolerance decision gates.
"""

from __future__ import annotations

from pathlib import Path
import json
import unittest
from unittest.mock import patch
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import tempfile

from scripts import benchmark_sustained_session as bench
from scripts import run_universal_overlay as overlay
from scripts import run_v36_c1_study as c1_study
from scripts import run_v36_e567_study as e567_study
from scripts import run_v36_energy_candidates as energy

ROOT = Path(__file__).resolve().parent.parent


class TestEnergyCandidates(unittest.TestCase):
    def test_promoted_energy_defaults_and_opt_out_flags(self) -> None:
        eng_src = (ROOT / "native" / "universal_teacher_engine.hpp").read_text(encoding="utf-8")
        for sym in (
            "bool temporal_sigmoid_skip_ = true;",
            "bool fast_host_pipeline_ = true;",
            "bool fast_npu_lift_ = true;",
            "std::shared_ptr<const PublishedEffect> prev_published_;",
            "void commit_published_history(",
            "void downsample_proxy_pair(",
            "void run_front_from_proxy_nocopy(",
            "void decode_raw_delta_grid_ptr(",
        ):
            self.assertIn(sym, eng_src)

        panel_src = (ROOT / "native" / "unified_overlay_panel.hpp").read_text(encoding="utf-8")
        self.assertIn("bool stop_timer_when_hidden_ = true;", panel_src)
        self.assertIn("bool stop_timer_when_hidden = true", panel_src)

        ov_src = (ROOT / "native" / "universal_hexagon_overlay.cpp").read_text(encoding="utf-8")
        for sym in (
            "int rpc_polling_us = 1000;",
            "int rpc_polling_pass2_us = -1;",
            "int rpc_control_latency_us = -1;",
            "std::atomic<bool> npu_wakeup_prio{true};",
            "std::atomic<bool> temporal_sigmoid_skip{true};",
            "std::atomic<bool> reuse_published_history{true};",
            "std::atomic<bool> park_bypass{true};",
            "std::atomic<bool> relax_idle_power{true};",
            "std::atomic<bool> fast_host_pipeline{true};",
            "std::atomic<bool> fast_npu_lift{true};",
            "--rpc-polling-us",
            "--rpc-polling-pass2-us",
            "--rpc-control-latency-us",
            "--npu-wakeup-prio",
            "--no-npu-wakeup-prio",
            "--probe-c1-mechanisms",
            "--temporal-sigmoid-skip",
            "--no-temporal-sigmoid-skip",
            "--reuse-published-history",
            "--no-reuse-published-history",
            "--park-bypass",
            "--no-park-bypass",
            "--relax-idle-power",
            "--no-relax-idle-power",
            "--fast-host-pipeline",
            "--no-fast-host-pipeline",
            "--fast-npu-lift",
            "--no-fast-npu-lift",
            "--verify-energy-candidates",
            'PowerOptionAudit{"ADAPTIVE_POLLING_TIME", true, false, 0, "disabled", 0, false}',
        ):
            self.assertIn(sym, ov_src)

    def test_replay_requires_requested_execution_mode(self) -> None:
        deadline = {"config": {"sync_mode": True, "npu_deadline_hz": 60}}
        bench.verify_replay_mode("sync_deadline_60", deadline)
        self.assertIn("--no-npu-deadline", bench.ARMS["sync"])
        with self.assertRaisesRegex(RuntimeError, "deadline"):
            bench.verify_replay_mode("sync", deadline)
        with self.assertRaisesRegex(RuntimeError, "deadline"):
            bench.verify_replay_mode("sync_deadline_60", {"config": {"sync_mode": True}})
        for arm, sync in (("sync", True), ("async_uncapped", False)):
            bench.verify_replay_mode(arm, {"config": {"sync_mode": sync}})
            for bad in ({}, {"config": {"sync_mode": not sync}}):
                with self.assertRaisesRegex(RuntimeError, "sync_mode"):
                    bench.verify_replay_mode(arm, bad)

    def test_deadline_launcher_preserves_native_prefs_and_overrides(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(overlay, "build_overlay", return_value="test"), \
                patch.object(overlay, "_run_overlay", return_value=0) as run, \
                redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            context = Path(tmp) / "context"
            context.mkdir()
            (context / "context.bin").touch()
            def launch(*options):
                argv = ["overlay", "--skip-dep-check", "--config", tmp, *options]
                with patch("sys.argv", argv):
                    self.assertEqual(overlay.main(), 0)
                return run.call_args.args[0]

            for flag in ("--sync", "--async"):
                cmd = launch(flag)
                self.assertIn(flag, cmd)
                self.assertNotIn("--npu-deadline-hz", cmd)
                self.assertNotIn("--no-npu-deadline", cmd)
                self.assertNotIn("--temporal-reprojection", cmd)
                self.assertIn("--temporal-reprojection", launch(flag, "--temporal-reprojection"))
                for motion in ("--local-motion", "--no-local-motion"):
                    self.assertNotIn(motion, cmd)
                    selected = launch(flag, motion)
                    self.assertIn(motion, selected)
                    self.assertIn(flag, selected)
                    self.assertNotIn("--temporal-reprojection", selected)
            self.assertIn("--no-npu-deadline", launch("--no-npu-deadline"))
            cmd = launch("--npu-deadline-hz", "90")
            self.assertIn("--sync", cmd)
            self.assertEqual(cmd[cmd.index("--npu-deadline-hz")+1], "90")
            for bad in (["14"], ["241"], ["60", "--async"], ["60", "--no-npu-deadline"]):
                with self.assertRaises(SystemExit):
                    launch("--npu-deadline-hz", *bad)

    def test_benchmark_arms_include_energy_candidates(self) -> None:
        for arm in (
            "bypass",
            "bypass_park",
            "async_uncapped",
            "async_rpc1000",
            "async_sigskip",
            "async_reusehist",
            "async_parkbypass",
            "async_legacy_b0",
        ):
            self.assertIn(arm, bench.ARMS)
        self.assertIn("--rpc-polling-us", bench.ARMS["async_rpc1000"])
        self.assertIn("1000", bench.ARMS["async_rpc1000"])
        self.assertIn("--temporal-sigmoid-skip", bench.ARMS["async_sigskip"])
        self.assertIn("--reuse-published-history", bench.ARMS["async_reusehist"])
        self.assertIn("--park-bypass", bench.ARMS["async_parkbypass"])
        self.assertIn("--park-bypass", bench.ARMS["bypass_park"])
        self.assertIn("--no-fast-host-pipeline", bench.ARMS["async_legacy_b0"])
        self.assertIn("--no-fast-npu-lift", bench.ARMS["async_legacy_b0"])
        self.assertIn("--no-relax-idle-power", bench.ARMS["async_legacy_b0"])

    def test_integrate_rail_energy_trapezoidal_and_window_slicing(self) -> None:
        # Linear ramp from 10 W at t=1.0s to 20 W at t=3.0s -> mean 15 W, 30 J over 2.0 s
        samples = [
            {"ts": 0, "power_mw": {"SOC": 50000}},       # outside window
            {"ts": 1000, "power_mw": {"SOC": 10000}},
            {"ts": 2000, "power_mw": {"SOC": 15000}},
            {"ts": 3000, "power_mw": {"SOC": 20000}},
            {"ts": 5000, "power_mw": {"SOC": 50000}},    # outside window
        ]
        res = bench.integrate_rail_energy_j(samples, "SOC", window_epoch_ms=(1000, 3000), target_duration_s=2.0)
        self.assertEqual(res["samples"], 3)
        self.assertAlmostEqual(float(res["mean_w"]), 15.0, places=4)
        self.assertAlmostEqual(float(res["peak_w"]), 20.0, places=4)
        self.assertAlmostEqual(float(res["energy_j"]), 30.0, places=4)

    def test_decide_active_candidate_gate_rules(self) -> None:
        def _agg(fps_d: float, age_d: float, game_d: float, j_d: float, pair_js: list[float], waits: float = 0.0) -> dict:
            return {
                "delta_mean": {
                    "distinct_enhanced_fps": fps_d,
                    "correction_age_p95_ms": age_d,
                    "game_frame_p95_ms": game_d,
                    "soc_j_per_fresh_effect": j_d,
                },
                "cand_mean": {"writable_buffer_waits": waits},
                "pair_deltas": {"soc_j_per_fresh_effect": pair_js},
            }

        # Pixel mismatch -> reject
        d, _ = energy.decide_active_candidate(False, True, _agg(0.0, 0.0, 0.0, -0.05, [-0.05, -0.05]), 0.01)
        self.assertEqual(d, "reject")
        # Fresh-effect rate drop breaches tolerance -> reject (even with big energy saving!)
        d, _ = energy.decide_active_candidate(True, True, _agg(-2.5, 0.0, 0.0, -0.05, [-0.05, -0.05]), 0.01)
        self.assertEqual(d, "reject")
        # Writable-buffer waits introduced -> reject
        d, _ = energy.decide_active_candidate(
            True, True, _agg(0.0, 0.0, 0.0, -0.05, [-0.05, -0.05], waits=1.0), 0.01, waits_zero_required=True
        )
        self.assertEqual(d, "reject")
        # Within noise floor -> inconclusive
        d, _ = energy.decide_active_candidate(True, True, _agg(0.2, -0.05, 0.0, -0.008, [-0.02, 0.004]), 0.02)
        self.assertEqual(d, "inconclusive")
        # Exceeds noise floor consistently across all pairs & service matched -> retain
        d, _ = energy.decide_active_candidate(True, True, _agg(0.1, -0.1, 0.0, -0.03, [-0.025, -0.035]), 0.02)
        self.assertEqual(d, "retain")

    def test_c1_study_flags_and_launcher_passthrough(self) -> None:
        flags = c1_study.build_c1_flags(
            {
                "rpc_polling_us": 1000,
                "rpc_polling_pass2_us": 200,
                "rpc_control_latency_us": 10,
                "npu_wakeup_prio": True,
                "temporal_sigmoid_skip": True,
                "reuse_published_history": True,
            }
        )
        self.assertEqual(
            flags,
            [
                "--rpc-polling-us",
                "1000",
                "--rpc-polling-pass2-us",
                "200",
                "--rpc-control-latency-us",
                "10",
                "--npu-wakeup-prio",
                "--temporal-sigmoid-skip",
                "--reuse-published-history",
            ],
        )
        self.assertEqual(c1_study.build_c1_flags({"rpc_polling_us": 0}), ["--rpc-polling-us", "0"])

        launcher_src = (ROOT / "scripts" / "run_universal_overlay.py").read_text(encoding="utf-8")
        for opt in (
            "--rpc-polling-us",
            "--rpc-polling-pass2-us",
            "--rpc-control-latency-us",
            "--npu-wakeup-prio",
            "--temporal-sigmoid-skip",
            "--reuse-published-history",
            "--park-bypass",
            "--relax-idle-power",
            "--fast-host-pipeline",
            "--fast-npu-lift",
            "--no-fast-host-pipeline",
            "--no-fast-npu-lift",
            "--no-relax-idle-power",
        ):
            self.assertIn(opt, launcher_src)

        e567_flags = e567_study.build_e567_flags(e567_study.LEGACY_B0_CFG)
        self.assertIn("--rpc-polling-us", e567_flags)
        self.assertIn("9999", e567_flags)
        self.assertIn("--no-fast-host-pipeline", e567_flags)
        self.assertIn("--no-fast-npu-lift", e567_flags)
        self.assertIn("--no-relax-idle-power", e567_flags)

    def test_e567_verification_and_study_artifacts_if_present(self) -> None:
        study_dir = ROOT / "results" / "probes" / "v36_e567_study"
        eq_p = study_dir / "e5_e6_equiv.json"
        if eq_p.is_file():
            eq = json.loads(eq_p.read_text(encoding="utf-8"))
            self.assertTrue(eq["all_checks_passed"])
            self.assertEqual(eq["direct_u16_lift_check"]["differing_u16_g320"], 0)
            self.assertEqual(eq["direct_u16_lift_check"]["differing_u16_g384"], 0)
            self.assertEqual(eq["direct_downsample_check"]["differing_floats_pair"], 0)
            self.assertTrue(eq["direct_compose_2880x1800_check"]["all_byte_identical"])
            for k, arm in eq["full_32f_async_vs_legacy_b0"].items():
                self.assertEqual(arm["differing_bgra_bytes"], 0, k)

        bp_p = study_dir / "bypass_lifecycle_e7.json"
        if bp_p.is_file():
            bp = json.loads(bp_p.read_text(encoding="utf-8"))
            self.assertTrue(bp["all_checks_passed"])
            self.assertEqual(bp["park_bypass"]["resume_first_frame_bgra_diff_bytes"], 0)
            self.assertGreaterEqual(bp["park_bypass"]["idle_relax_transitions"], 1)
            self.assertGreaterEqual(bp["park_bypass"]["idle_restore_transitions"], 1)

        sum_p = study_dir / "v36_e567_study_summary.json"
        if sum_p.is_file():
            s = json.loads(sum_p.read_text(encoding="utf-8"))
            self.assertTrue(s["execution_context"]["headless_silicon_benchmark"])
            self.assertTrue(s["screen1_active_120hz"]["D1_vs_D1_E5"]["service_within_tolerances"])
            self.assertTrue(s["screen1_active_120hz"]["B0_vs_D1_E567"]["service_within_tolerances"])
            self.assertLess(s["screen2_bypass_idle"]["deltas"]["soc_w_mean"], 0.0)
            self.assertTrue(s["screen3_sustained_thermal_soak"]["service_within_tolerances"])

    def test_c1_probe_and_power_audit_artifacts_if_present(self) -> None:
        study_dir = ROOT / "results" / "probes" / "v36_c1_study"
        audit_p = study_dir / "power_audit_poll0_clat10.json"
        if audit_p.is_file():
            audit = json.loads(audit_p.read_text(encoding="utf-8"))
            self.assertTrue(audit["core_power_votes_accepted"])
            opts = {o["name"]: o for o in audit["startup_power_audit"]["options"]}
            self.assertTrue(opts["RPC_POLLING_TIME"]["submitted"])
            self.assertEqual(opts["RPC_POLLING_TIME"]["requested_value"], 0)
            self.assertTrue(opts["RPC_POLLING_TIME"]["accepted"])
            self.assertTrue(opts["RPC_CONTROL_LATENCY"]["submitted"])
            self.assertEqual(opts["RPC_CONTROL_LATENCY"]["requested_value"], 10)
            self.assertTrue(opts["RPC_CONTROL_LATENCY"]["accepted"])

        for pe_name in (
            "pixel_equiv_c1_200_prio.json",
            "pixel_equiv_c1_1000_prio.json",
            "pixel_equiv_c1_1000_prio_c2c3.json",
            "pixel_equiv_c1_asym_6400_200_c2c3.json",
        ):
            pe_p = study_dir / pe_name
            if pe_p.is_file():
                pe = json.loads(pe_p.read_text(encoding="utf-8"))
                self.assertTrue(pe["all_checks_passed"], pe_name)
                self.assertEqual(pe["lockstep_comparison"]["differing_bgra_bytes"], 0, pe_name)
                self.assertEqual(pe["slow_consumer_45ms_comparison"]["differing_bgra_bytes"], 0, pe_name)

        summary_p = study_dir / "v36_c1_study_summary.json"
        if summary_p.is_file():
            s = json.loads(summary_p.read_text(encoding="utf-8"))
            self.assertTrue(s["execution_context"]["headless_silicon_benchmark"])
            self.assertIn("C1_1000_prio_c2c3", s["bench_a_standalone_120hz"])
            self.assertTrue(s["bench_a_standalone_120hz"]["C1_1000_prio_c2c3"]["service_within_tolerances"])
            self.assertIn("C1_1000_prio", s["bench_b_cpu_contention"])
            self.assertTrue(s["bench_b_cpu_contention"]["C1_1000_prio"]["service_within_tolerances"])
            self.assertIn("bracketed_deltas_vs_b0", s["bench_c_sustained_gpu_cpu_soak"])


if __name__ == "__main__":
    unittest.main()
