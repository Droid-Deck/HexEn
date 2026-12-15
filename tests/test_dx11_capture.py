"""Opt in with HEXEN_TEST_DX11_BUNDLE on the interactive Windows desktop."""
import ctypes
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from nrprobe.dependency_check import resolve_runtime_sdk, sdk_htp_environment
from scripts import run_universal_overlay as overlay


@unittest.skipUnless(os.environ.get("HEXEN_TEST_DX11_BUNDLE"), "requires an interactive DX11 test desktop")
class Dx11Capture(unittest.TestCase):
    def test_legacy_and_flip(self):
        bundle = Path(os.environ["HEXEN_TEST_DX11_BUNDLE"]).resolve()
        env = sdk_htp_environment(resolve_runtime_sdk(bundle_dir=bundle)[0])
        app = overlay.build_overlay()
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "target.exe"
            subprocess.run([overlay.COMPILER, "-std=c++17", "-static", "-municode", "-D_WIN32_WINNT=0x0A00",
                            "tests/dx11_capture.cpp", "-o", target, "-ld3d11", "-ldxgi", "-luser32"],
                           cwd=overlay.ROOT, check=True, timeout=90)
            for mode in ("discard", "flip"):
                with self.subTest(mode=mode), subprocess.Popen(
                    [target, mode], stdout=subprocess.PIPE, text=True
                ) as game:
                    hwnd = int(game.stdout.readline())
                    try:
                        log = Path(tmp) / f"{mode}.json"
                        subprocess.run([app, "--config", bundle, "--hwnd", str(hwnd), "--always-visible",
                                        "--no-prefs", "--hide-menu", "--sync", "--preset", "1x_384",
                                        "--capture", "auto", "--session-seconds", "3", "--session-log", log],
                                       cwd=overlay.ROOT, env=env, check=True, timeout=60, capture_output=True)
                        data = json.loads(log.read_bytes())
                        route = data["capture"]
                        frames = data["overall"]["overlay_presents_ok"]
                        print(mode, route["actual"], data["resolution"], frames, "presents", flush=True)
                        self.assertEqual(data["resolution"], [960, 540])
                        self.assertIn(route["actual"], ("Window WGC", "Monitor WGC crop"))
                        self.assertIsNotNone(route["first_frame_ms"])
                        self.assertGreater(frames, 5)
                        self.assertGreater(data["counters"]["npu_calls"], 5)
                    finally:
                        if game.poll() is None:
                            ctypes.windll.user32.PostMessageW(ctypes.c_void_p(hwnd), 0x0010, 0, 0)
                        self.assertEqual(game.wait(timeout=35), 0)
