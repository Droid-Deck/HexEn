"""Build a Zero-Installer, Copy-Into-Any-Working-Directory Portable HexEn Distribution.

Stages a clean, relocatable `dist/HexEn-Portable/` folder (and optional `.zip`) that any
Snapdragon X2 Elite / X2 Elite Extreme Windows 11 ARM64 user or AI agent can copy into any
working directory and run immediately:
  - Prebuilt MIT native ARM64 executables in `bin/` (`universal_hexagon_overlay.exe` &
    `teacher_v35_unified_bench.exe`) so end users do NOT need `llvm-mingw` or Windows SDK headers
  - Double-clickable `.cmd` + auto-bootstrapping `HexEn.ps1` launchers
  - 1-page `QUICKSTART.md` for humans + `AGENTS.md` technical runbook for AI coding agents
  - Strict post-stage audit guaranteeing ZERO proprietary NVIDIA weights/DLLs/bins and ZERO
    personal `C:\\Users\\<user>\\` paths, plus isolated working-directory smoke tests.

Usage:
  python -m scripts.build_portable_dist
  python -m scripts.build_portable_dist --rebuild-native --zip
  python -m scripts.build_portable_dist --output dist\\HexEn-Portable --zip
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ROOT_FILES: tuple[str, ...] = (
    "HexEn.cmd",
    "HexEn.ps1",
    "Onboard-DLSS5.cmd",
    "Check-System.cmd",
    "QUICKSTART.md",
    "AGENTS.md",
    "README.md",
    "BUILD_AND_PUBLISHING.md",
    "LICENSE",
    "NOTICE",
    "requirements.txt",
    "pyproject.toml",
)

FORBIDDEN_EXTS: frozenset[str] = frozenset({
    ".dll", ".bin", ".npz", ".npy", ".onnx", ".raw", ".f16", ".f32", ".dmp", ".pdb", ".zip",
})

ALLOWED_EXES: frozenset[str] = frozenset({
    "bin/universal_hexagon_overlay.exe",
    "bin/teacher_v35_unified_bench.exe",
})

TEXT_AUDIT_EXTS: frozenset[str] = frozenset({
    ".py", ".cpp", ".hpp", ".h", ".md", ".ps1", ".cmd", ".json", ".txt", ".toml",
})

PERSONAL_PATH_RE = re.compile(r"C:\\Users\\(?!(?:<your-user>|Public|Default)\\)[A-Za-z0-9._-]+\\")


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def audit_staged_package(out_dir: Path, *, expect_prebuilt_exes: bool) -> dict:
    """Audit staged portable directory for zero proprietary assets and zero personal paths."""
    required_files = [
        "HexEn.cmd",
        "HexEn.ps1",
        "Onboard-DLSS5.cmd",
        "Check-System.cmd",
        "QUICKSTART.md",
        "AGENTS.md",
        "README.md",
        "models/README.md",
        "docs/images/hexen_logo.png",
        "docs/SNAPDRAGON_X2_EE_SILICON_REVIEW.md",
    ]
    missing = [rel for rel in required_files if not (out_dir / rel).is_file()]
    if missing:
        raise RuntimeError(f"Portable package missing required files: {missing}")

    forbidden_hits: list[str] = []
    found_exes: set[str] = set()
    personal_hits: list[str] = []
    file_count = 0
    total_bytes = 0

    for p in out_dir.rglob("*"):
        if not p.is_file():
            continue
        file_count += 1
        total_bytes += p.stat().st_size
        rel = p.relative_to(out_dir).as_posix()
        suf = p.suffix.lower()
        if suf in FORBIDDEN_EXTS:
            forbidden_hits.append(rel)
        elif suf == ".exe":
            found_exes.add(rel)
            if rel not in ALLOWED_EXES:
                forbidden_hits.append(rel)
        if suf in TEXT_AUDIT_EXTS:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if PERSONAL_PATH_RE.search(txt):
                personal_hits.append(rel)

    if forbidden_hits:
        raise RuntimeError(f"Forbidden binary/weight artifacts found in staged package: {forbidden_hits[:10]}")
    if personal_hits:
        raise RuntimeError(f"Personal user-profile paths found in staged package: {personal_hits[:10]}")
    if expect_prebuilt_exes:
        missing_exes = sorted(ALLOWED_EXES - found_exes)
        if missing_exes:
            raise RuntimeError(f"Missing expected prebuilt native binaries: {missing_exes}")
    else:
        if found_exes:
            raise RuntimeError(f"Unexpected .exe files when --skip-native-build was set: {sorted(found_exes)}")

    return {
        "file_count": file_count,
        "total_bytes": total_bytes,
        "exes": sorted(found_exes),
    }


def smoke_test_staged_package(out_dir: Path, *, expect_prebuilt_exes: bool) -> dict:
    """Execute isolated CLI checks with cwd=out_dir to verify complete standalone portability."""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)

    checks = [
        ("check_dependencies", [sys.executable, "-m", "scripts.check_dependencies", "--json"]),
        ("run_universal_overlay", [sys.executable, "-m", "scripts.run_universal_overlay", "--help"]),
        ("onboard_dlss5", [sys.executable, "-m", "scripts.onboard_dlss5", "--help"]),
        ("convert_dlss5_weights", [sys.executable, "-m", "scripts.convert_dlss5_weights", "--help"]),
    ]
    summary: dict[str, object] = {}
    for name, cmd in checks:
        res = subprocess.run(cmd, cwd=str(out_dir), env=env, capture_output=True, text=True, check=False)
        if name == "check_dependencies":
            if res.returncode not in (0, 1):
                raise RuntimeError(f"Smoke test '{name}' crashed (rc={res.returncode}): {res.stderr}")
            parsed = json.loads(res.stdout)
            checks_list = parsed.get("checks") if isinstance(parsed, dict) else parsed
            if not isinstance(checks_list, list) or not checks_list:
                raise RuntimeError(f"Smoke test '{name}' emitted invalid JSON payload.")
            summary["dep_checks"] = len(checks_list)
        else:
            if res.returncode != 0:
                raise RuntimeError(f"Smoke test '{name}' failed (rc={res.returncode}): {res.stderr}")
            summary[name] = "ok"

    if expect_prebuilt_exes:
        probe_code = (
            "from pathlib import Path; "
            "from scripts import run_universal_overlay as ro, convert_dlss5_weights as cw; "
            "p1 = ro.build_overlay(force=False); "
            "p2 = cw.ensure_unified_compiler(Path('.'), force=False); "
            "assert p1.resolve() == (Path.cwd() / 'bin' / 'universal_hexagon_overlay.exe').resolve(), p1; "
            "assert p2.resolve() == (Path.cwd() / 'bin' / 'teacher_v35_unified_bench.exe').resolve(), p2; "
            "print('PREBUILT_OK')"
        )
        res = subprocess.run(
            [sys.executable, "-c", probe_code],
            cwd=str(out_dir),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0 or "PREBUILT_OK" not in res.stdout:
            raise RuntimeError(
                f"Portable prebuilt binary resolution probe failed (rc={res.returncode}):\n"
                f"STDOUT: {res.stdout}\nSTDERR: {res.stderr}"
            )
        summary["prebuilt_bin_resolution"] = "ok"

    return summary


def create_portable_zip(out_dir: Path, zip_path: Path) -> Path:
    """Zip staged portable directory with a clean top-level folder prefix."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    top = out_dir.name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file():
                arcname = f"{top}/{p.relative_to(out_dir).as_posix()}"
                zf.write(p, arcname=arcname)
    return zip_path


def stage_portable_dist(
    out_dir: Path,
    *,
    include_native_binaries: bool = True,
    rebuild_native: bool = False,
    make_zip: bool = False,
    run_smoke_test: bool = True,
    qnn_sdk: str | None = None,
) -> dict:
    """Stage, audit, smoke-test, and optionally zip the portable HexEn distribution."""
    out_dir = out_dir.resolve()
    if out_dir == ROOT.resolve():
        raise ValueError("Output directory must not be the repository root itself.")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Root launchers, user/agent docs, license & metadata
    for rel in ROOT_FILES:
        src = ROOT / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing required root file for portable dist: {src}")
        _copy_file(src, out_dir / rel)

    # 2. Empty models/ folder with README.md (zero proprietary bundles)
    _copy_file(ROOT / "models" / "README.md", out_dir / "models" / "README.md")

    # 3. Clean active scripts/*.py (exclude archive/ and __pycache__/)
    for p in sorted((ROOT / "scripts").iterdir()):
        if p.is_file() and p.suffix.lower() == ".py":
            _copy_file(p, out_dir / "scripts" / p.name)

    # 4. Clean nrprobe/*.py
    for p in sorted((ROOT / "nrprobe").iterdir()):
        if p.is_file() and p.suffix.lower() == ".py":
            _copy_file(p, out_dir / "nrprobe" / p.name)

    # 5. Active native C++17 sources + vendored MIT nlohmann/json (exclude native/archive/)
    max_native_mtime = 0.0
    for p in sorted((ROOT / "native").iterdir()):
        if p.is_file() and p.suffix.lower() in {".cpp", ".hpp", ".h"}:
            dst = out_dir / "native" / p.name
            _copy_file(p, dst)
            max_native_mtime = max(max_native_mtime, dst.stat().st_mtime)
    json_hpp = ROOT / "native" / "third_party" / "json.hpp"
    if json_hpp.is_file():
        dst_json = out_dir / "native" / "third_party" / "json.hpp"
        _copy_file(json_hpp, dst_json)
        max_native_mtime = max(max_native_mtime, dst_json.stat().st_mtime)

    # 6. Public docs & logo images (exclude gitignored docs/source-snapshots/)
    docs_root = ROOT / "docs"
    for p in sorted(docs_root.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(docs_root).parts
        if "source-snapshots" in rel_parts or "__pycache__" in rel_parts:
            continue
        _copy_file(p, out_dir / "docs" / p.relative_to(docs_root))

    # 7. Third-party open-source license texts
    lic_root = ROOT / "licenses"
    if lic_root.is_dir():
        for p in sorted(lic_root.rglob("*")):
            if p.is_file():
                _copy_file(p, out_dir / "licenses" / p.relative_to(lic_root))

    # 8. Prebuilt MIT native ARM64 binaries in bin/
    build_info: dict | None = None
    if include_native_binaries:
        from nrprobe.dependency_check import _discover_clang_info, _discover_qairt_sdk_info
        from scripts import convert_dlss5_weights as cw
        from scripts import run_universal_overlay as ro

        sdk_lib_dir = cw.discover_qnn_sdk(qnn_sdk)
        overlay_exe = ro.build_overlay(force=rebuild_native)
        bench_exe = cw.ensure_unified_compiler(sdk_lib_dir, force=rebuild_native)

        bin_dir = out_dir / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        dst_overlay = bin_dir / "universal_hexagon_overlay.exe"
        dst_bench = bin_dir / "teacher_v35_unified_bench.exe"
        _copy_file(overlay_exe, dst_overlay)
        _copy_file(bench_exe, dst_bench)

        # Ensure bin/*.exe timestamps are >= copied native/* sources so portable launches never try to recompile
        stamp = max(max_native_mtime, dst_overlay.stat().st_mtime, dst_bench.stat().st_mtime) + 2.0
        os.utime(dst_overlay, (stamp, stamp))
        os.utime(dst_bench, (stamp, stamp))

        _, clang_ver = _discover_clang_info()
        _, qairt_ver = _discover_qairt_sdk_info(sdk_lib_dir)
        build_info = {
            "package": "HexEn-Portable",
            "full_name": "HexEn — Hexagon Neural Visual Enhancer",
            "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "target_arch": "aarch64-windows-msvc (armv8.6-a+fp16+dotprod+i8mm)",
            "compiler": f"llvm-mingw Clang {clang_ver or 'unknown'} (-std=c++17 -O3 -ffp-contract=off -static)",
            "qairt_headers_version": str(qairt_ver or "2.53.0+"),
            "zero_proprietary_assets": True,
            "binaries": {
                "bin/universal_hexagon_overlay.exe": {
                    "bytes": dst_overlay.stat().st_size,
                    "sha256": _sha256_file(dst_overlay),
                },
                "bin/teacher_v35_unified_bench.exe": {
                    "bytes": dst_bench.stat().st_size,
                    "sha256": _sha256_file(dst_bench),
                },
            },
        }
        (bin_dir / "BUILD_INFO.json").write_text(json.dumps(build_info, indent=2) + "\n", encoding="utf-8")

    # 9. Mandatory post-stage audit & isolated working-directory smoke test
    audit = audit_staged_package(out_dir, expect_prebuilt_exes=include_native_binaries)
    smoke: dict | None = None
    if run_smoke_test:
        smoke = smoke_test_staged_package(out_dir, expect_prebuilt_exes=include_native_binaries)

    zip_out: Path | None = None
    if make_zip:
        zip_out = create_portable_zip(out_dir, out_dir.parent / f"{out_dir.name}-win-arm64.zip")

    return {
        "output_dir": str(out_dir),
        "zip_path": str(zip_out) if zip_out else None,
        "zip_bytes": zip_out.stat().st_size if zip_out else 0,
        "audit": audit,
        "smoke": smoke,
        "build_info": build_info,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build a zero-installer copy-and-run HexEn-Portable folder (and optional .zip)."
    )
    ap.add_argument(
        "--output", "-o", type=Path, default=ROOT / "dist" / "HexEn-Portable",
        help="Target directory for the portable folder (default: dist/HexEn-Portable).",
    )
    ap.add_argument(
        "--zip", dest="make_zip", action="store_true",
        help="Also emit <output>-win-arm64.zip alongside the folder.",
    )
    ap.add_argument(
        "--rebuild-native", action="store_true",
        help="Force recompilation of native ARM64 executables before staging.",
    )
    ap.add_argument(
        "--skip-native-build", action="store_true",
        help="Stage scripts/docs/sources only without bin/*.exe (dry-run / non-ARM64 CI).",
    )
    ap.add_argument(
        "--no-smoke-test", action="store_true",
        help="Skip isolated subprocess smoke tests inside the staged folder.",
    )
    ap.add_argument(
        "--qnn-sdk", type=str, default=None,
        help="Optional explicit QAIRT SDK root when compiling native binaries.",
    )
    args = ap.parse_args(argv)

    result = stage_portable_dist(
        args.output,
        include_native_binaries=not args.skip_native_build,
        rebuild_native=args.rebuild_native,
        make_zip=args.make_zip,
        run_smoke_test=not args.no_smoke_test,
        qnn_sdk=args.qnn_sdk,
    )
    audit = result["audit"]
    print("\n=== HexEn Portable Distribution Ready ===", flush=True)
    print(f"Folder : {result['output_dir']}", flush=True)
    print(f"Files  : {audit['file_count']} files ({audit['total_bytes'] / (1024 * 1024):.2f} MiB)", flush=True)
    print(f"Binaries: {', '.join(audit['exes']) if audit['exes'] else 'none (--skip-native-build)'}", flush=True)
    if result["zip_path"]:
        print(f"Zip    : {result['zip_path']} ({result['zip_bytes'] / (1024 * 1024):.2f} MiB)", flush=True)
    if result["smoke"]:
        print(f"Smoke  : PASS ({result['smoke']})", flush=True)
    print("Audit  : PASS (zero proprietary weights/DLLs/bins, zero personal paths)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
