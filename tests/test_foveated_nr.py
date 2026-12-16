"""Exercise production grid selection and coordinate tables without weights or a GPU."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class FoveatedNRTests(unittest.TestCase):
    def test_single_grid_benchmark_rejects_fallback_and_reuse(self):
        from scripts.benchmark_single_foveation import choices, check_jobs
        arms = list(choices())
        targets = {name: (f"1x_{work}", bool(grid)) for name, _, grid, work, _ in arms}
        self.assertEqual(len(arms), len(targets))
        self.assertEqual(targets["512-step"], ("1x_448", True))
        self.assertEqual(targets["512-320"], ("1x_320", True))
        self.assertEqual(targets["448-384"], ("1x_384", True))
        jobs = [dict(name=name, working_preset=work, foveation=dict(enabled=enabled),
                     protected_center="40% x 40%" if enabled else "",
                     frames=[dict(npu_calls=1, qnn_ms=22, processing_ms=24)])
                for name, (work, enabled) in targets.items()]
        check_jobs(jobs, targets, 1)
        with self.assertRaisesRegex(ValueError, "order"):
            check_jobs(jobs[:-1], targets, 1)
        with self.assertRaisesRegex(ValueError, "fallback"):
            check_jobs(jobs[:-1] + [dict(jobs[-1], protected_center="")], targets, 1)
        jobs[-1]["frames"][0]["npu_calls"] = 0
        with self.assertRaisesRegex(ValueError, "dispatch"):
            check_jobs(jobs, targets, 1)

    def test_ladder_and_mapping(self):
        compiler = shutil.which("g++" if os.name == "nt" else "c++")
        if not compiler and os.name == "nt":
            from scripts.run_universal_overlay import COMPILER
            compiler = COMPILER if COMPILER.is_file() else None
        if not compiler:
            self.skipTest("C++17 compiler unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "foveated_nr.exe"
            flags = ["-static"] if os.name == "nt" else []
            subprocess.run([compiler, "-std=c++17", "-O2", *flags, "-Inative",
                            "tests/foveated_nr.cpp", "-o", exe],
                           cwd=Path(__file__).resolve().parents[1], check=True, timeout=60)
            subprocess.run([exe], check=True, timeout=20)
