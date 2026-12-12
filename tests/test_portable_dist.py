"""Unit tests for zero-installer portable HexEn packaging & prebuilt bin/ resolution."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts import build_portable_dist as dist_mod

ROOT = Path(__file__).resolve().parent.parent


class TestPortableDistribution(unittest.TestCase):
    def test_stage_portable_dist_source_layout_and_hygiene(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "HexEn-Portable"
            res = dist_mod.stage_portable_dist(
                out_dir,
                include_native_binaries=False,
                make_zip=True,
                run_smoke_test=True,
            )
            self.assertEqual(res["audit"]["exes"], [])
            self.assertIsNotNone(res["zip_path"])
            self.assertTrue(Path(res["zip_path"]).is_file())
            for rel in (
                "HexEn.cmd",
                "HexEn.ps1",
                "Onboard-DLSS5.cmd",
                "Check-System.cmd",
                "QUICKSTART.md",
                "AGENTS.md",
                "README.md",
                "models/README.md",
                "docs/images/hexen_logo.png",
                "docs/images/hexen_logo_wordmark.png",
                "docs/SNAPDRAGON_X2_EE_SILICON_REVIEW.md",
                "native/third_party/json.hpp",
            ):
                self.assertTrue((out_dir / rel).is_file(), f"Missing staged file: {rel}")

    def test_portable_prebuilt_bin_resolution_without_clang(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "HexEn-Portable"
            dist_mod.stage_portable_dist(
                out_dir,
                include_native_binaries=False,
                make_zip=False,
                run_smoke_test=False,
            )
            bin_dir = out_dir / "bin"
            bin_dir.mkdir(parents=True, exist_ok=True)
            ov_exe = bin_dir / "universal_hexagon_overlay.exe"
            bn_exe = bin_dir / "teacher_v35_unified_bench.exe"
            ov_exe.write_bytes(b"MZ_STUB_OVERLAY")
            bn_exe.write_bytes(b"MZ_STUB_BENCH")
            future_ts = max(p.stat().st_mtime for p in (out_dir / "native").rglob("*") if p.is_file()) + 5.0
            os.utime(ov_exe, (future_ts, future_ts))
            os.utime(bn_exe, (future_ts, future_ts))

            # Verify audit accepts the two whitelisted bin/*.exe binaries
            audit = dist_mod.audit_staged_package(out_dir, expect_prebuilt_exes=True)
            self.assertEqual(
                audit["exes"],
                ["bin/teacher_v35_unified_bench.exe", "bin/universal_hexagon_overlay.exe"],
            )

            # Verify isolated portable folder resolves bin/*.exe and reports arm64_clang='ok' without clang++
            probe = (
                "import json; from pathlib import Path; "
                "from nrprobe import dependency_check as dc; "
                "from scripts import run_universal_overlay as ro, convert_dlss5_weights as cw; "
                "dc._discover_clang_info = lambda: (None, None); "
                "p_ov = ro.build_overlay(force=False); "
                "p_bn = cw.ensure_unified_compiler(Path('.'), force=False); "
                "assert p_ov.resolve() == (Path.cwd() / 'bin' / 'universal_hexagon_overlay.exe').resolve(), p_ov; "
                "assert p_bn.resolve() == (Path.cwd() / 'bin' / 'teacher_v35_unified_bench.exe').resolve(), p_bn; "
                "res_full = {r.key: r for r in dc.check_all_dependencies(mode='full')}; "
                "assert res_full['arm64_clang'].status == 'ok', res_full['arm64_clang']; "
                "assert 'prebuilt' in res_full['arm64_clang'].detected.lower(), res_full['arm64_clang']; "
                "res_ov = {r.key: r for r in dc.check_all_dependencies(mode='convert', overrides={'arm64_clang': '15.0.0'})}; "
                "assert res_ov['arm64_clang'].status == 'warn', res_ov['arm64_clang']; "
                "print(json.dumps({'ok': True}))"
            )
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            proc = subprocess.run(
                [sys.executable, "-c", probe],
                cwd=str(out_dir),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"Portable probe failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
            self.assertTrue(json.loads(proc.stdout)["ok"])


if __name__ == "__main__":
    unittest.main()
