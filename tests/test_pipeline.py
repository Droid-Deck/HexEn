"""Weight-free tests of the replay scorer, profile installer and live governor."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from scripts import tune_pipeline as pipeline


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.args = pipeline.parser().parse_args([])
        self.args.min_fps = 114

    def run_data(self, preset="large", **updates):
        row = dict(arm=asdict(pipeline.Arm(preset, "async")), key="100", ac=1, work=preset,
                   fps=120, fresh=42, age=42, reject=0, qnn=20, center=1, rim=1, temporal=1,
                   cpu=9, rails={"NPU": {"source":"PDH", "gross_mj_per_fresh":100}})
        row.update(updates)
        return row

    def test_limits_and_missing_rail(self):
        a = self.run_data()
        b = self.run_data("small", age=30, rails={})
        rows = pipeline.summarize([a, b], self.args)
        self.assertTrue(all(row["mj"] is None for row in rows))
        self.assertEqual(rows[0]["work"], "small")
        for changes in [dict(age=100),dict(fps=110),dict(reject=.1),dict(fresh=20),
                        dict(center=3),dict(rim=4),dict(temporal=4)]:
            rows = pipeline.summarize([a,b,{**b,**changes}], self.args)
            self.assertEqual([r["eligible"] for r in rows], [True,False])
        for changes in [dict(key="101"),dict(ac=0)]:
            with self.assertRaises(ValueError):
                pipeline.summarize([a, {**b, **changes}], self.args)

    def test_tiered_fidelity(self):
        primary = self.run_data(age=52)
        cheap = self.run_data("small", age=36, center=4)
        too_blurry = self.run_data("tiny", age=33, center=6)
        cut = self.run_data("cut", age=20, reject=.20)
        runs = [primary, cheap, too_blurry, cut]
        self.assertEqual(pipeline.tiered_rows(runs,self.args), pipeline.summarize(runs,self.args))
        self.args.fallback_age = [40]
        rows = pipeline.tiered_rows(runs,self.args)
        self.assertEqual([r["work"] for r in rows if r["eligible"]], ["large","small"])
        self.assertEqual(rows[1]["fallback_age"], 40)
        self.assertEqual(len(rows), len(runs))

    def test_live_arms(self):
        from scripts.benchmark_sustained_session import verify_replay_mode
        session = dict(config=dict(sync_mode=False, local_motion=True, native_mode=True,
                                   temporal_reprojection=False, foveated_preset=""))
        verify_replay_mode("pipeline_uniform", session)
        session["capture"] = {"actual": "Window WGC"}
        session["live_stages_ms"] = {"samples": 10, "interval_after": 160000}
        with self.assertRaisesRegex(RuntimeError, "1 ms"):
            verify_replay_mode("pipeline_fast", session)
        session["live_stages_ms"]["interval_after"] = 10000
        for arm in ("pipeline_fast", "pipeline_auto_fast", "pipeline_uniform", "pipeline_auto"):
            for invalid in ({"capture": {"actual": "Monitor WGC crop"}}, {"live_stages_ms": {}}):
                with self.assertRaisesRegex(RuntimeError, "Window WGC"):
                    verify_replay_mode(arm, {**session, **invalid}, compare_interval=True)
        verify_replay_mode("pipeline_fast", session)
        with self.assertRaisesRegex(RuntimeError, "occluded"):
            verify_replay_mode("pipeline_fast", dict(session, overall={"overlay_presents_occluded": 1}))
        for arm, policy in (("pipeline_adaptive", 3), ("pipeline_eco", 4)):
            stages = dict(samples=100, interval_after=160000, pacing=dict(fast=80, limited=20, failures=0))
            paced = dict(session, wgc_interval_policy=policy, live_stages_ms=stages)
            verify_replay_mode(arm, paced)
            with self.assertRaisesRegex(RuntimeError, "Adaptive"):
                verify_replay_mode(arm, dict(paced, wgc_interval_policy=1))
            stages["pacing"]["failures"] = 1
            with self.assertRaisesRegex(RuntimeError, "Adaptive"):
                verify_replay_mode(arm, paced)
        with self.assertRaises(RuntimeError):
            verify_replay_mode("pipeline_auto", session)
        session["calibrated_frames"] = {"2x_384":100}
        verify_replay_mode("pipeline_auto", session)
        with self.assertRaises(RuntimeError):
            verify_replay_mode("pipeline_uniform", session)
        with self.assertRaisesRegex(RuntimeError,"refresh policy"):
            verify_replay_mode("pipeline_wake", session)
        session["early_refresh"] = True
        verify_replay_mode("pipeline_wake", session)
        with self.assertRaisesRegex(RuntimeError,"refresh policy"):
            verify_replay_mode("pipeline_auto", session)

    def test_install(self):
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            a = self.run_data()
            report = dict(key=a["key"], ac=a["ac"], settings=vars(self.args),
                          rows=pipeline.summarize([a], self.args))
            with self.assertRaises(ValueError):
                pipeline.install(report, home)
            report["rows"] = pipeline.summarize([a,a], self.args)
            with self.assertRaisesRegex(ValueError, "replay experiment"):
                pipeline.install(dict(report, settings=dict(report["settings"], pan_recovery=True)), home)
            self.assertFalse((home/"100.json").exists())
            pipeline.install(report, home)
            payload = (home/"100.json").read_bytes()
            self.assertEqual(json.loads(payload)["rows"][0]["preset"], "large")
            self.assertNotIn(b"bundle",payload)
            pipeline.install(report, home)
            self.assertEqual((home/"100.json.bak").read_bytes(), payload)
            report["rows"][0]["rail"] = None
            with self.assertRaises(ValueError):
                pipeline.install(report, home)
            report["key"] = "../bad"
            with self.assertRaises(ValueError):
                pipeline.install(report, home)
            self.assertEqual((home/"100.json").read_bytes(), payload)

    def test_grid_filter(self):
        names = ["384","448","512"]
        presets = [dict(id="1x_"+n,pass1=n,is_2x=False) for n in names]
        presets.append(dict(id="2x_512", pass1="512", pass2="512",is_2x=True))
        manifest = dict(presets=presets, graphs=[dict(name=n,valid=[int(n),int(n)*5//8]) for n in names])
        self.args.presets = ["1x_448","2x_512"]
        self.args.strategies = ["off","single","both","dense","balanced"]
        self.args.mode = "both"
        self.args.centers = [60,70]
        arms = list(pipeline.candidates(manifest,self.args))
        self.assertTrue(any(a.pair=="dense" for a in arms))
        self.assertFalse(any(a.pair=="dense" and a.center>65 for a in arms))
        self.assertFalse(any(a.mode=="async" and a.pair in ("single","both") for a in arms))
        self.assertTrue(any(a.mode=="sync" and a.pair=="both" for a in arms))

    def test_live_governor_and_quality(self):
        compiler = shutil.which("g++" if os.name == "nt" else "c++")
        if not compiler and os.name == "nt":
            from scripts.run_universal_overlay import COMPILER
            compiler = COMPILER if COMPILER.is_file() else None
        if not compiler:
            self.skipTest("C++17 compiler unavailable")
        with tempfile.TemporaryDirectory() as folder:
            exe = Path(folder)/"pipeline_auto.exe"
            flags = ["-static"] if os.name=="nt" else []
            subprocess.run([compiler,"-std=c++17","-O1",*flags,"-Inative",
                            "tests/pipeline_auto.cpp","-o",exe],
                           cwd=Path(__file__).resolve().parents[1],check=True,timeout=120)
            subprocess.run([exe], cwd=folder, check=True, timeout=20)
