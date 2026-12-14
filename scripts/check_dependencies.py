"""Standalone CLI to check Hexagon V81 NPU / Adreno drivers, QAIRT runtime, toolchain, & Python packages.

Usage:
  python -m scripts.check_dependencies
  python -m scripts.check_dependencies --json
  python -m scripts.check_dependencies --strict
  python -m scripts.check_dependencies --simulate-outdated
"""
from __future__ import annotations

import argparse
import os
from contextlib import redirect_stdout
import re
import subprocess
import tempfile
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nrprobe.dependency_check import CheckResult, check_all_dependencies, format_warnings, resolve_runtime_sdk, sdk_htp_environment


def _probe_results(code: int, output: str) -> list[CheckResult]:
    """Use flushed milestones even when the native process could not unwind."""
    stages = re.findall(r"\[htp\] (\w+)", output)
    phase = stages[-1] if stages else "startup"
    ready = code == 0 and phase == "ready"
    detail = "Opened and released an HTP device without loading a model."
    remedy = ""
    if not ready:
        detail = f"Model-free HTP probe stopped at {phase} (exit 0x{code & 0xffffffff:08X})."
        rpc = re.search(r"(?:qnn_open failed,\s*|openSessionForPriority failed:.*?status=)(0x[\da-fA-F]+)", output)
        if rpc:
            detail += f" FastRPC session open returned {rpc[1]}."
        if "Switching to user driver path" in output:
            detail += " QNN attempted the user-driver fallback."
        remedy = ("Run Check-System.cmd --live from a normal Windows terminal in the same user session. "
                  "If this also fails there, check the signed Qualcomm NPU driver and matching QAIRT installation "
                  "before rebuilding any model.")
    checks = [CheckResult("htp_live", "Live Hexagon device", "ok" if ready else "error",
                          phase, "ready", "ready", detail, remedy)]
    rails = re.search(r"\[rails\] npu=([01]) soc=([01])", output)
    if rails:
        available = [name for name, flag in zip(("NPU", "SoC"), rails.groups()) if flag == "1"]
        code_match = re.search(r"\[rails\].*? status=(0x[0-9a-fA-F]+)", output)
        detail = "Only readable counters are listed. A missing sample cannot establish zero power."
        if code_match and int(code_match[1], 16) != 0:
            detail += f" PDH returned {code_match[1]}."
            if int(code_match[1], 16) == 0xC0000BC8:
                detail += " Windows could not read the performance counter names."
        checks.append(CheckResult(
            "energy_meter_live", "Windows Energy Meter", "ok" if len(available) == 2 else "warn",
            ", ".join(available) or "unavailable", "optional", "NPU, SoC",
            detail,
            "Verify Energy Meter counters in the Windows session used for benchmarking." if len(available) < 2 else "",
        ))
    if "[desktop] appcontainer=1" in output:
        checks.append(CheckResult(
            "windows_session", "Windows session", "warn", "AppContainer", "interactive", "interactive",
            "This restricted process may lack access to game capture, PDH counters and driver discovery.",
            "Launch HexEn.ps1 from a normal PowerShell terminal on the unlocked game desktop."))
    return checks


def _audit_bundle(exe: Path, bundle: Path, env: dict[str, str] | None) -> CheckResult:
    """Exercise the existing synthetic graph and power-vote audit only on request."""
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "audit.json"
        run = subprocess.run([str(exe), "--config", str(bundle.resolve()), "--audit-power", str(report)],
                             cwd=ROOT, env=env, capture_output=True, timeout=90)
        if run.returncode or not report.is_file():
            raise RuntimeError(f"Bundle power audit failed (exit 0x{run.returncode & 0xffffffff:08X}).")
        data = json.loads(report.read_text(encoding="utf-8"))
    test = data["relax_restore_test"]
    passed = data["core_power_votes_accepted"] and test["relax_ok"] and test["restore_ok"]
    return CheckResult(
        "htp_bundle_live", "Synthetic inference and idle power votes", "ok" if passed else "error",
        "passed" if passed else "rejected", "passed", "passed",
        f"Graph 0 median before idle {test['pre_relax_qnn_med_ms']:.3f} ms, "
        f"after restore {test['post_restore_qnn_med_ms']:.3f} ms.",
        "" if passed else "Inspect the overlay --audit-power report for rejected votes.",
    )


def live_checks(qnn_sdk=None, bundle_dir=None, sdk_htp=None) -> list[CheckResult]:
    from scripts.run_universal_overlay import build_overlay

    checks = []
    try:
        lib, _ = resolve_runtime_sdk(qnn_sdk, bundle_dir)
        if lib is None:
            raise RuntimeError("QAIRT runtime libraries were not found.")
        env = {**os.environ, "QAIRT_SDK_ROOT": str(lib.resolve())}
        selected_sdk = False
        if sdk_htp is True or (sdk_htp is None and not os.environ.get("ADSP_LIBRARY_PATH")):
            try:
                env = sdk_htp_environment(lib)
                selected_sdk = True
            except OSError:
                if sdk_htp:
                    raise
        elif sdk_htp is False:
            env.pop("ADSP_LIBRARY_PATH", None)
        with redirect_stdout(sys.stderr):
            exe = build_overlay()
        run = subprocess.run([str(exe), "--probe-htp", str(lib.resolve())],
                             cwd=ROOT, env=env, capture_output=True, timeout=30)
        checks = _probe_results(run.returncode, run.stderr.decode("utf-8", errors="replace"))
        if selected_sdk:
            checks[0].detail += " Selected the SDK V81 library for this check."
        elif checks[0].status == "error" and checks[0].detected == "deviceCreate":
            checks[0].remedy = ("Compare with Check-System.cmd --live --sdk-htp using the SDK catalog. "
                                "If it passes, start HexEn.cmd --sdk-htp --sync --threads 8.")
        if checks[0].status == "ok" and bundle_dir is not None:
            checks.append(_audit_bundle(exe, Path(bundle_dir), env))
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError, KeyError) as exc:
        checks.append(CheckResult(
            "htp_bundle_live" if checks else "htp_live", "Live Hexagon check", "error",
            "incomplete", "passed", "passed", str(exc),
            "Check the QAIRT SDK, overlay build, and any requested bundle directory.",
        ))
    return checks


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit drivers, QAIRT runtime, toolchain, and Python dependencies.")
    ap.add_argument("--mode", choices=["full", "convert", "overlay"], default="full")
    ap.add_argument("--qnn-sdk", default=None, help="Explicit QAIRT SDK root or lib directory to validate.")
    ap.add_argument("--bundle-dir", default=None, help="Optional model for live inference. SDK selection is independent of the bundle.")
    ap.add_argument("--include-optional", action="store_true", help="Also check optional nrprobe packages (onnxruntime-qnn).")
    ap.add_argument("--json", action="store_true", help="Print machine-readable JSON report.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--sdk-htp", dest="sdk_htp", action="store_true", help="Require the SDK V81 library and Windows catalog")
    mode.add_argument("--system-htp", dest="sdk_htp", action="store_false", help="Test the system runtime instead of auto selection")
    ap.set_defaults(sdk_htp=None)
    ap.add_argument("--live", action="store_true",
                    help="Probe the actual HTP device and power counters. Add --bundle-dir to also run synthetic inference.")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero on warnings as well as errors.")
    ap.add_argument(
        "--simulate-outdated",
        action="store_true",
        help="Simulate outdated NPU/GPU drivers and QAIRT SDK to preview warning output and remedy links.",
    )
    args = ap.parse_args()

    if args.sdk_htp and not args.live:
        ap.error("--sdk-htp requires --live")
    if args.live and args.simulate_outdated:
        ap.error("--live cannot be combined with --simulate-outdated")
    overrides = None
    if args.simulate_outdated:
        overrides = {
            "hexagon_npu_driver": "30.0.228.10000",
            "adreno_gpu_driver": "32.0.172.2",
            "qairt_sdk": "2.51.40.260930",
            "fastrpc_ion": "false",
        }

    results = check_all_dependencies(
        mode=args.mode,
        qnn_sdk=args.qnn_sdk,
        bundle_dir=args.bundle_dir,
        include_optional=args.include_optional,
        overrides=overrides,
    )

    if args.live:
        results.extend(live_checks(args.qnn_sdk, args.bundle_dir, args.sdk_htp))

    if args.json:
        payload = {
            "all_ok": all(r.status == "ok" for r in results),
            "has_errors": any(r.status == "error" for r in results),
            "has_warnings": any(r.status == "warn" for r in results),
            "checks": [r.to_dict() for r in results],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(format_warnings(results, verbose=True))

    if any(r.status == "error" for r in results):
        return 1
    if args.strict and any(r.status == "warn" for r in results):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
