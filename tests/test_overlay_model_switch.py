"""Opt-in live Hexagon regression. Set HEXEN_TEST_SWITCH_BUNDLE to a unified 320 bundle."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from nrprobe.dependency_check import resolve_runtime_sdk, sdk_htp_environment
from scripts import run_universal_overlay as overlay


@unittest.skipUnless(os.environ.get("HEXEN_TEST_SWITCH_BUNDLE"), "requires a local Hexagon test bundle")
class ModelSwitchTests(unittest.TestCase):
    def test_exact_partial_reuse(self):
        source = Path(os.environ["HEXEN_TEST_SWITCH_BUNDLE"]).resolve()
        manifest = json.loads((source / "unified_manifest.json").read_bytes())
        if "2x_320_384" not in {p["id"] for p in manifest["presets"]}:
            self.skipTest("requires the mixed 320 to 384 preset")
        sdk, _ = resolve_runtime_sdk()
        exe = overlay.build_overlay()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame = bytearray([110, 110, 110, 255]) * (2880*1800)
            paths = []
            # Each of these points affects one of the two proxy grids.
            for i in range(4):
                if i == 1:
                    frame[(6*2880+6)*4+2] = 250
                if i == 2:
                    frame[(7*2880+7)*4] = 250
                if i == 3:
                    for y in range(800, 900):
                        offset = (y*2880 + 1500)*4
                        frame[offset:offset+800] = bytes([255])*800
                path = root / f"input{i}.bgra"
                path.write_bytes(frame)
                paths.append(str(path))
            inputs, report = root / "frames.txt", root / "result.json"
            inputs.write_text("\n".join(paths), encoding="utf-8")
            subprocess.run([exe, "--config", source, "--threads", "8", "--preset", "2x_320_384",
                            "--bench-frames-list", inputs, "--verify-energy-candidates", "repeat_equiv", report],
                           cwd=overlay.ROOT, env=sdk_htp_environment(sdk), stdout=subprocess.DEVNULL,
                           check=True, timeout=120)
            result = json.loads(report.read_bytes())
            for mode in ("sync", "async"):
                row = result[mode]
                self.assertTrue(row["byte_identical"])
                self.assertEqual(row["baseline_calls"], 16)
                self.assertEqual(row["executed_calls"], 9)
                self.assertEqual(row["reused_first_only"], 1)
                self.assertEqual(row["reused_calls"], 7)

            # The returning scene and the resident scene differ on just one
            # grid. Neither a shared coarse grid nor a stale key may win.
            report.unlink()
            subprocess.run([exe, "--config", source, "--threads", "8", "--preset", "2x_320_384",
                            "--bench-frames-list", inputs, "--verify-energy-candidates", "return_equiv", report],
                           cwd=overlay.ROOT, env=sdk_htp_environment(sdk), stdout=subprocess.DEVNULL,
                           check=True, timeout=120)
            result = json.loads(report.read_bytes())
            self.assertTrue(result["all_checks_passed"])
            self.assertEqual(result["sync"]["returned_corrections"], 3)
            self.assertEqual(result["async"]["returned_corrections"], 0)
            for mode in ("sync", "async"):
                row = result[mode]
                self.assertTrue(row["byte_identical"])
                self.assertEqual(row["executed_calls"] + row["reused_calls"], 24)

    def test_switch_and_double_failure(self):
        source = Path(os.environ["HEXEN_TEST_SWITCH_BUNDLE"]).resolve()
        manifest = json.loads((source / "unified_manifest.json").read_bytes())
        self.assertIn("1x_320", [p["id"] for p in manifest["presets"]])
        sdk, _ = resolve_runtime_sdk(bundle_dir=source)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "switch_test.exe"
            cmd = overlay.overlay_compile_command(overlay.COMPILER, overlay.ROOT / "tests/overlay_model_switch.cpp", exe)
            subprocess.run(cmd, cwd=overlay.ROOT, check=True, timeout=180)
            # A session hint, cwd, bundle ancestor and PATH must never redirect QNN.
            decoy = root / "qairt" / "99" / "lib" / "aarch64-windows-msvc"
            decoy.mkdir(parents=True)
            for name in ("QnnHtp.dll", "QnnSystem.dll", "libcdsprpc.dll"):
                (decoy / name).write_bytes(b"not a library")
                (root / name).write_bytes(b"not a library")
            (root / "metadata").mkdir()
            (root / "metadata/unified_manifest.json").write_text("{", encoding="utf-8")
            for name in ("good", "other", "weights", "rollback"):
                dest = root / name
                (dest / "context").mkdir(parents=True)
                for rel in ("unified_manifest.json", "context/context.bin"):
                    shutil.copyfile(source / rel, dest / rel)
                if name != "rollback":
                    session = json.loads((source / "session.json").read_bytes())
                    session["sdk"] = str(decoy)
                    (dest / "session.json").write_text(json.dumps(session), encoding="utf-8")
                if name != "weights":
                    for graph in manifest["graphs"]:
                        file = graph["weights_file"]
                        self.assertEqual(Path(file).name, file)
                        shutil.copyfile(source / file, dest / file)
            env = sdk_htp_environment(sdk)
            env["PATH"] = str(decoy) + os.pathsep + env["PATH"]
            subprocess.run([exe, root], cwd=root, env=env,
                           check=True, timeout=150)
