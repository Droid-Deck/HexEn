"""Exercise production grid selection and coordinate tables without weights or a GPU."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class FoveatedNRTests(unittest.TestCase):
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
