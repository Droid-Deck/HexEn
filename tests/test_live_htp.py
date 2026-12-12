"""Regression tests for isolated V81 startup and per-child SDK selection."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from nrprobe.dependency_check import resolve_runtime_sdk, sdk_htp_environment
from scripts import check_dependencies as check
from scripts import run_universal_overlay as overlay


class LiveHtpTests(unittest.TestCase):
    def test_native_fault_reports_stage_and_rpc_without_dumping_logs(self):
        lines = (
            "[rails] npu=0 soc=0\n[htp] load\n[htp] deviceCreate\n"
            "openSessionForPriority failed: status=0x80000406 uri=private\n"
            "Switching to user driver path\n"
        )
        device, rails = check._probe_results(-1073741819, lines)
        self.assertEqual(device.status, "error")
        self.assertEqual(device.detected, "deviceCreate")
        self.assertIn("0xC0000005", device.detail)
        self.assertIn("0x80000406", device.detail)
        self.assertNotIn("private", device.detail)
        self.assertEqual(rails.status, "warn")
        self.assertEqual(rails.detected, "unavailable")

    def test_success_requires_ready_and_clean_exit(self):
        self.assertEqual(check._probe_results(0, "[htp] release")[0].status, "error")
        self.assertEqual(check._probe_results(1, "[htp] ready")[0].status, "error")
        device, rails = check._probe_results(0, "[rails] npu=1 soc=0\n[htp] ready")
        self.assertEqual(device.status, "ok")
        self.assertEqual(rails.status, "warn")
        self.assertEqual(rails.detected, "NPU")

    def test_catalog_and_matching_sdk_are_required(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"ADSP_LIBRARY_PATH": "parent"}):
            root = Path(tmp)
            sdk = root / "2.53.0.261127"
            lib = sdk / "lib" / "aarch64-windows-msvc"
            skels = sdk / "lib" / "hexagon-v81" / "unsigned"
            lib.mkdir(parents=True)
            skels.mkdir(parents=True)
            for name in ("QnnHtp.dll", "QnnSystem.dll"):
                (lib / name).touch()
            (root / "session.json").write_text(json.dumps({"sdk": str(sdk)}), encoding="utf-8")
            self.assertEqual(resolve_runtime_sdk(bundle_dir=root)[0], lib.resolve())
            (skels / "libQnnHtpV81Skel.so").touch()
            with self.assertRaisesRegex(FileNotFoundError, "cat"):
                sdk_htp_environment(lib)
            (skels / "libqnnhtpv81.cat").touch()
            with patch.object(overlay.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as run:
                self.assertEqual(overlay._run_overlay(["overlay"], root, True), 0)
                self.assertEqual(run.call_args.kwargs["env"]["ADSP_LIBRARY_PATH"], str(skels.resolve()))
                self.assertEqual(os.environ["ADSP_LIBRARY_PATH"], "parent")
                self.assertEqual(overlay._run_overlay(["overlay"], root, False), 0)
                self.assertIsNone(run.call_args.kwargs["env"])

    def test_failed_probe_never_loads_bundle(self):
        with patch.object(check, "resolve_runtime_sdk", return_value=(Path("lib"), "version")), \
             patch.object(overlay, "build_overlay", return_value=Path("overlay.exe")), \
             patch.object(check.subprocess, "run", return_value=subprocess.CompletedProcess(
                 [], 1, stderr=b"[htp] deviceCreate\n")) as run:
            result = check.live_checks(bundle_dir="model")
            self.assertEqual(result[0].status, "error")
            self.assertEqual(run.call_count, 1)
            self.assertIn("--probe-htp", run.call_args.args[0])

    def test_audit_checks_both_power_transitions(self):
        def run(cmd, **kwargs):
            report = {"core_power_votes_accepted": True, "relax_restore_test": {
                "relax_ok": True, "restore_ok": False,
                "pre_relax_qnn_med_ms": 6.2, "post_restore_qnn_med_ms": 6.3}}
            Path(cmd[-1]).write_text(json.dumps(report), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0)

        with patch.object(check.subprocess, "run", side_effect=run):
            result = check._audit_bundle(Path("overlay.exe"), Path("bundle"), None)
            self.assertEqual(result.status, "error")
