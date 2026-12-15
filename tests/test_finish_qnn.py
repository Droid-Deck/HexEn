"""Fail closed when timing, fidelity or publication checks fail."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import finish_qnn_ladders as ladders
from scripts.convert_dlss5_weights import build_presets_for_graphs, conversion_target


class ValidationTests(unittest.TestCase):
    def setUp(self):
        names = [p["id"] for p in build_presets_for_graphs(list(ladders.WIDTHS))]
        self.report = {
            "runs": 24, "parity": {"g_" + w: 24 for w in ladders.WIDTHS},
            "frames_per_preset": 2,
            "renders": {arm: {k: ["one", "two"] for k in names} for arm in ("control", "stock")},
            "spill": {"control": 1024, "stock": 900},
            "rounds": [{"control": {"1x_512": {"median": 10}}, "stock": {"1x_512": {"median": 9}}}
                       for _ in range(2)],
            "ms": {k: {"control": {"median": 10, "p95": 11}, "stock": {"median": 9, "p95": 10}}
                   for k in names},
        }

    def test_guard_timing_and_memory(self):
        self.assertEqual(ladders.decision(self.report, "b512"), [])
        self.report["ms"]["1x_512"]["stock"]["p95"] = 11.01
        self.report["ms"]["2x_512_640"]["stock"]["median"] = 11
        self.report["rounds"][0]["stock"]["1x_512"]["median"] = 10
        self.report["spill"]["stock"] = 1025
        self.assertEqual(len(ladders.decision(self.report, "b512")), 4)

    def test_equal_spill_and_thresholds(self):
        target = self.report["ms"]["1x_512"]
        for size in (0, 1024):
            self.report["spill"] = dict(control=size, stock=size)
            target["stock"] = dict(median=9.9, p95=11)
            self.assertEqual(ladders.decision(self.report, "b512"), [])
        target["stock"]["median"] = 9.901
        self.assertIn("1x_512 median", ladders.decision(self.report, "b512")[0])
        target["stock"]["median"] = 9.9
        self.report["spill"]["stock"] = 1025
        self.assertEqual(ladders.decision(self.report, "b512"), ["Target spill allocation increased"])
        self.report["spill"]["stock"] = -1
        with self.assertRaisesRegex(ValueError, "spill"):
            ladders.decision(self.report, "b512")

    def test_round_consistency(self):
        import copy
        self.report["rounds"] = [copy.deepcopy(self.report["rounds"][0]) for _ in range(6)]
        for i in range(2):
            self.report["rounds"][i]["stock"]["1x_512"]["median"] = 10
        self.assertIn("75%", ladders.decision(self.report, "b512")[0])
        self.report["rounds"][0]["stock"]["1x_512"]["median"] = 9
        self.assertFalse(ladders.decision(self.report, "b512"))

    def test_replay_and_energy_checks(self):
        metrics = {name: [[100, 100]]*4 for name in ladders.REPLAY_METRICS}
        self.report["replay"] = {"1x_512": metrics, "2x_512": dict(metrics)}
        self.assertFalse(ladders.decision(self.report, "b512"))
        metrics["NPU_mj_per_fresh"] = [[100, 110]]*2
        self.assertFalse(ladders.decision(self.report, "b512"))
        metrics["NPU_mj_per_fresh"] += [[100, 108], [100, 90]]
        metrics["fresh_corrections_per_s"] = [[100, 93]]*4
        metrics["correction_age_p95_ms"] = [[100, 111]]*4
        self.assertEqual(len(ladders.decision(self.report, "b512")), 3)
        del self.report["replay"]["2x_512"]
        with self.assertRaisesRegex(ValueError, "replay"):
            ladders.decision(self.report, "b512")

    def test_pairing_checks_context_and_rail_source(self):
        def arm(i, variant):
            rail = dict(source="Windows PDH", ac=True, gross_mj_per_fresh=100)
            return dict(round=i, variant=variant, resolution=[2880,1800], arm="pair_auto",
                        overall=dict(fresh_corrections=1, **dict.fromkeys(ladders.REPLAY_METRICS, 1)),
                        correction_energy=dict(rails=dict(NPU=rail)))
        arms = {f"{i}{v}":arm(i,v) for i in range(1,5) for v in ("control","candidate")}
        summary = dict(mode="headless_local_frames", seconds_per_arm=10, preset="1x_512", arms=arms,
                       contexts={"control":{"sha256":"a"}, "candidate":{"sha256":"b"}})
        fingerprints = {"control":{"context/context.bin":"a"}, "stock":{"context/context.bin":"b"}}
        arms["1candidate"]["correction_energy"]["rails"]["NPU"]["source"] = "other"
        metrics = ladders.replay_metrics(summary,"1x_512",fingerprints)
        self.assertEqual(len(metrics["NPU_mj_per_fresh"]),3)
        fingerprints["stock"]["context/context.bin"] = "wrong"
        with self.assertRaisesRegex(ValueError,"different context"):
            ladders.replay_metrics(summary,"1x_512",fingerprints)

    def test_centered_layout(self):
        from scripts import attention_modes as modes
        with patch.object(modes, "reschedule_graph", return_value=4365) as emit:
            self.assertEqual(modes.tune_stock_graph(Path("g_512"), "b512"),
                             (4365, "e3d5-centered"))
            emit.assert_called_once_with(Path("g_512"), {"b00": 3, "b30": [5] + [2] * 5 + [5, 5] + [2] * 6})
            self.assertEqual(modes.tune_stock_graph(Path("g_512"), "b512", centered=True),
                             (4365, modes.B512_CENTERED))
            self.assertEqual(emit.call_args.args[1], {"b00": 3, "b30": [5]+[2]*5+[5,5]+[2]*6})
            with self.assertRaisesRegex(ValueError,"B512"):
                modes.tune_stock_graph(Path("g_640"),"a640",centered=True)

    def test_no_synthetic_only_or_missing_render(self):
        self.report["parity"]["g_640"] = 4
        with self.assertRaisesRegex(ValueError, "Local frames"):
            ladders.decision(self.report, "b512")
        self.report["parity"]["g_640"] = 6
        self.report["renders"]["stock"]["2x_384_640"] = "changed"
        with self.assertRaisesRegex(ValueError, "renders"):
            ladders.decision(self.report, "b512")

    def test_already_installed_with_no_staging_directory(self):
        from scripts import finish_preseta_ladder as guards
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            work = root / "results/qnn_ladders"
            work.mkdir(parents=True)
            (root / "models/dlss5_presetb_unified").mkdir(parents=True)
            ready = ({"g_512": {"schedule": ladders.SCHEDULES["b512"]}}, [])
            with patch.object(ladders, "ROOT", root), patch.object(guards, "ROOT", root), \
                    patch.object(ladders, "WORK", work), patch.object(ladders, "validate", return_value=ready):
                self.assertIsNone(ladders.finish(None, "b512"))
            self.assertFalse((work / "b512").exists())

    def test_centered_install_preserves_control_and_rolls_back_on_failure(self):
        from scripts import finish_preseta_ladder as guards
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            work = root / "results/qnn_ladders"
            old = root / "models/dlss5_presetb_unified"
            new = work / "b512-centered"
            for folder, value in ((old, "old"), (new, "new")):
                folder.mkdir(parents=True)
                (folder / "fixture").write_text(value)
            folders = dict(control=old, stock=new)
            metrics = {name: [[1,1]]*4 for name in ladders.REPLAY_METRICS}
            self.report.update(schedule="e3d5-centered", fingerprints=dict(control="old", stock="new"),
                               replay={"1x_512":metrics, "2x_512":metrics})
            self.report["spill"]["stock"] = 1024
            rename = Path.rename
            def fail_candidate(src, dest):
                if src == new:
                    raise PermissionError("locked")
                return rename(src,dest)
            with patch.object(ladders,"WORK",work), patch.object(ladders,"ROOT",root), \
                    patch.object(guards,"ROOT",root), \
                    patch.object(ladders,"fingerprint",lambda p:(p/"fixture").read_text()):
                with patch.object(Path,"rename",fail_candidate), self.assertRaises(PermissionError):
                    ladders.install(folders, self.report, "b512")
                self.assertEqual((old/"fixture").read_text(), "old")
                backup = ladders.install(folders, self.report, "b512")
                self.assertEqual((backup/"fixture").read_text(), "old")
                self.assertEqual((old/"fixture").read_text(), "new")

    def test_archive_opt_in(self):
        env = os.environ.copy()
        env.pop("HEXEN_ENABLE_RESEARCH_ARCHIVE", None)
        subprocess.run([sys.executable, "-B", "-c",
                        "import scripts, pathlib; assert all(pathlib.Path(x).name != 'archive' "
                        "for x in scripts.__path__)"], env=env, check=True)


class ConversionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name) / "model"
        self.write_bundle(self.dest, "original")

    @staticmethod
    def write_bundle(path, tag):
        path.mkdir()
        (path / "unified_manifest.json").write_text(json.dumps({"preset": "preset-b"}))
        (path / "session.json").write_text("{}")
        (path / "context").mkdir()
        (path / "context/context.bin").write_text(tag)

    def test_failure_does_not_touch_installed_files(self):
        with self.assertRaisesRegex(RuntimeError, "compiler"):
            with conversion_target(self.dest, "preset-b") as path:
                self.write_bundle(path, "partial")
                raise RuntimeError("compiler")
        self.assertEqual((self.dest / "context/context.bin").read_text(), "original")

    def test_success_keeps_backup(self):
        with conversion_target(self.dest, "preset-b") as path:
            self.write_bundle(path, "new")
        self.assertEqual((self.dest / "context/context.bin").read_text(), "new")
        backup, = self.dest.parent.glob(".hexen-previous-*/model")
        self.assertEqual((backup / "context/context.bin").read_text(), "original")

    def test_rename_failure_rolls_back(self):
        rename = Path.rename
        def fail(staged, dest):
            if staged.name == "bundle":
                raise PermissionError("locked")
            return rename(staged, dest)
        with patch.object(Path, "rename", fail), self.assertRaises(PermissionError):
            with conversion_target(self.dest, "preset-b") as path:
                self.write_bundle(path, "new")
        self.assertEqual((self.dest / "context/context.bin").read_text(), "original")

    def test_refuse_other_data(self):
        with self.assertRaises(FileExistsError), conversion_target(self.dest, "preset-a"):
            self.fail("model mismatch")
        with self.assertRaises(FileExistsError), conversion_target(self.dest, "preset-b", export_only=True):
            self.fail("would disable installed context")
        with self.assertRaises(FileExistsError), conversion_target(self.dest.parent, "preset-b"):
            self.fail("unrelated folder")
