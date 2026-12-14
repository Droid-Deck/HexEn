"""Build and validate the three real-time Preset A ladders. Installation is reversible."""
from argparse import ArgumentParser, Namespace
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import os
import stat
import sys
import tempfile

from nrprobe.dependency_check import resolve_runtime_sdk, sdk_htp_environment
from scripts.attention_modes import MODES, stage, variant_path
from scripts.convert_dlss5_weights import ensure_unified_compiler
from scripts.run_universal_overlay import resolve_default_bundle
from scripts.tune_npu_strips import ROOT, digest, invoke, read, require, save
from scripts.verify_preseta_ladder import WIDTHS, check, validate, fingerprint

WORK = ROOT / "results/preseta_ladder"


def is_tuned(folder):
    file = folder / "unified_manifest.json"
    return file.is_file() and any(g["name"] == "g_512" and g.get("schedule") == "d4merge16"
                                  for g in read(file)["graphs"])


def check_report(report, folders):
    require(set(folders) == set(MODES) and len(set(folders.values())) == len(MODES), "Missing or duplicate ladder")
    require(set(report["parity"]) == {"g_"+w for w in WIDTHS} and min(report["parity"].values()) > 4,
            "Need exact raw U16 comparisons including local frames at every resolution")
    renders = report["renders"]
    require(renders["stock"] == renders["control"] and len(renders["stock"]) == 12, "Stock render mismatch")
    for mode in MODES:
        require(set(renders[mode]) == set(renders["control"]), f"Incomplete {mode} renders")
        require(fingerprint(folders[mode]) == report["fingerprints"][mode], f"{mode} changed since validation")
    require(set(report["ms"]) == set(renders["control"]) and len(report["rounds"]) >= 2, "Incomplete timing checks")


def safe_path(path):
    """Refuse a move if any path component redirects outside the project."""
    require(path.is_absolute() and path != ROOT and path.is_relative_to(ROOT)
            and path.resolve() == path, f"Unsafe path {path}")
    entry = path
    while entry != ROOT:
        if os.path.lexists(entry):
            attr = getattr(entry.lstat(), "st_file_attributes", 0)
            require(not entry.is_symlink() and not attr & stat.FILE_ATTRIBUTE_REPARSE_POINT, f"Link at {entry}")
        entry = entry.parent


def safe_tree(path):
    safe_path(path)
    def fail(err):
        raise err

    for root, dirs, files in os.walk(path, onerror=fail):
        for name in dirs + files:
            item = Path(root) / name
            attr = getattr(item.lstat(), "st_file_attributes", 0)
            require(not item.is_symlink() and not attr & stat.FILE_ATTRIBUTE_REPARSE_POINT, f"Link at {item}")


def install_verified(folders, report):
    """Keep previous bundles and roll back all completed renames on failure."""
    check_report(report, folders)
    destinations = {mode: variant_path("unified_preseta", mode) for mode in MODES}
    models = ROOT / "models"
    safe_path(models)
    models.mkdir(exist_ok=True)
    safe_path(WORK)
    for mode, src in folders.items():
        dst = destinations[mode]
        require(src.parent == WORK or (src.name == "bundle" and src.parent.parent == models
                                      and src.parent.name.startswith("tmp")), "Unexpected staging path")
        require(dst.parent == models and src != dst and dst not in src.parents, "Invalid model destination")
        safe_tree(src)
        safe_path(dst)
        validate(src, mode)
        require(is_tuned(src), "Missing A512 schedule")
        if dst.exists():
            safe_tree(dst)
            old = read(dst/"unified_manifest.json")
            require(old["preset"] == "preset-a" and old.get("attention", "stock") == mode,
                    f"Another model occupies {dst}")
    WORK.mkdir(parents=True, exist_ok=True)
    backup = Path(tempfile.mkdtemp(prefix="previous-", dir=WORK))
    moves = []

    def move(src, dst):
        safe_path(src)
        safe_path(dst)
        require(not os.path.lexists(dst), f"Refusing to overwrite {dst}")
        src.rename(dst)

    try:
        for mode in MODES:
            src, dst = folders[mode], destinations[mode]
            if dst.exists():
                old = backup / dst.name
                move(dst, old)
                moves.append((old, dst))
            move(src, dst)
            moves.append((dst, src))
        for mode, dst in destinations.items():
            validate(dst, mode)
            require(fingerprint(dst) == report["fingerprints"][mode], f"Unexpected {mode} installation")
        require(resolve_default_bundle("unified_preseta").resolve() == destinations["stock"],
                "Launcher selected a different A ladder")
    except BaseException:
        for src, dst in reversed(moves):
            move(src, dst)
        raise
    print("Installed stock, clipped and narrow Preset A. Prior model folders preserved in", backup)
    return backup


def run(args):
    import msvcrt
    if not __debug__:
        raise RuntimeError("Do not disable assertions during model verification")
    safe_path(WORK)
    WORK.mkdir(exist_ok=True, parents=True)
    with (WORK/"build.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("A Preset A build is running") from exc
        installed = {m: variant_path("unified_preseta",m) for m in MODES}
        if all(is_tuned(p) for p in installed.values()):
            for mode, p in installed.items():
                validate(p, mode)
            print("All three optimized A ladders are already installed and valid.")
            return
        control = (args.control or resolve_default_bundle("unified_preseta")).resolve()
        validate(control, "stock")
        frames = args.frames_list.resolve(strict=True)
        require(any(x.strip() for x in frames.read_text(encoding="utf-8-sig").splitlines()), "Empty frame list")
        sdk = resolve_runtime_sdk()[0]
        require(sdk is not None, "QAIRT SDK required")
        env = sdk_htp_environment(sdk)
        exe = ensure_unified_compiler(sdk)
        key = digest(control/"context/context.bin")[:16]
        folders = {m: WORK/f"{key}-{m}" for m in MODES}

        def build(mode):
            folder = folders[mode]
            safe_path(folder)
            if not folder.exists():
                with tempfile.TemporaryDirectory(dir=WORK) as scratch:
                    tmp = Path(scratch)/"staged"
                    stage(control,tmp,mode,None,sdk,tune_decoder=True)
                    safe_tree(tmp)
                    tmp.rename(folder)
            safe_tree(folder)
            require(is_tuned(folder), "Unexpected staging data")
            if not (folder/"compile.json").is_file():
                require(not (folder/"context/context.bin").exists(), f"Unverified partial binary in {folder}")
                log = WORK/f"{mode}.log"
                print(f"Compiling {mode}. Progress in {log}",flush=True)
                invoke(exe,folder,["--compile-multi"],log,env,timeout=10800)
            validate(folder,mode)
            print(f"{mode} ready",flush=True)

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            pending = [pool.submit(build,m) for m in MODES]
            for job in as_completed(pending):
                job.result()
        report = WORK/f"{key}-verified.json"
        check(Namespace(control=control, frames_list=frames, report=report, sdk_htp=True,
                        rounds=2, runs=24, **folders))
        results = read(report)
        check_report(results,folders)
        print("Verified 12 presets per ladder. Report",report)
        if args.install:
            install_verified(folders,results)


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--control",type=Path,help="Existing five-grid stock Preset A bundle")
    ap.add_argument("--frames-list",type=Path,default=ROOT/"results/npu_main/unique.txt")
    ap.add_argument("--jobs",type=int,choices=(1,2,3),default=3)
    ap.add_argument("--install",action="store_true",help="Activate only after parity, render and timing checks")
    run(ap.parse_args())


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, AssertionError) as exc:
        sys.exit(f"[Preset A] {exc}")
