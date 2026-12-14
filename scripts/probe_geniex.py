"""Exercise the pinned GenieX GGML libraries in a disposable ARM64 process.

No service installation or changes to the game backend.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.13.0"
REV = "56354d960f6da37d0de1d52f3cc5254b24298423"
PACKAGE = f"geniex-bench-windows-arm64-v{VERSION}"
RUNTIME = ROOT / "tooling" / f"geniex-bench-v{VERSION}" / PACKAGE / "lib" / "llama_cpp"
URL = f"https://github.com/qualcomm/GenieX/releases/download/v{VERSION}/{PACKAGE}.zip"
ARCHIVE_SHA = "53498e60a0575f6b3a03cf5f78c41887754d09da214fd187034cff43b2e4483a"
FILES = {
    "ggml-base.dll": "737abeb50cee1e585a8d92e3ba8763854f660804ba9c640dca39687babb79f71",
    "ggml-cpu.dll": "cc2828b236d6161b33f7d2e3874c4b66072b6f636ffc8e332238b9924f593b25",
    "ggml-hexagon.dll": "5d07abaf2647e93afd2f6dc6c4b65e78b45db17fa8c3d49ab58a8bd0e85135cf",
    "libggml-htp-v81.so": "09d997e792a1d863178ee8523731e7602f5a1a34755acf3944535ac85a71b1d6",
    "libggml-htp.cat": "5b9ac089a54c1e83680f103891202238da91c39a2fa73a8694778bdc75bdc352",
}
OUT = ROOT / "results" / "geniex"
POWERS = ("power_saver", "balanced", "high_performance", "sustained_high_performance", "burst")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_runtime(folder, *, htp_only=False):
    for name, expected in FILES.items():
        if htp_only and name == "ggml-cpu.dll":
            continue
        path = folder / name
        if path.resolve().parent != folder.resolve() or sha(path) != expected:
            raise ValueError(f"Unexpected {name}. Use the unmodified Windows ARM64 GenieX {VERSION} bundle.")


def fetch():
    if RUNTIME.exists():
        check_runtime(RUNTIME)
        return
    RUNTIME.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=RUNTIME.parent) as tmp:
        archive = Path(tmp) / "package.zip"
        with urllib.request.urlopen(URL, timeout=120) as src, archive.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        if sha(archive) != ARCHIVE_SHA:
            raise ValueError("GenieX release checksum mismatch")
        staging = Path(tmp) / "runtime"
        staging.mkdir()
        with zipfile.ZipFile(archive) as z:
            for name in FILES:
                with z.open(f"{PACKAGE}/lib/llama_cpp/{name}") as src, (staging / name).open("xb") as dst:
                    shutil.copyfileobj(src, dst)
        check_runtime(staging)
        staging.rename(RUNTIME)


PLAN_REV = "6790357d4f99d81e3ead72b4e7f64e33467d6066"
PLAN_SHA = "f544ee2c6390c73d63ce77463a6620c206b0b18c4b0dc0bb3914ce261cc58db6"
PLAN_DIR = ROOT / "tooling" / f"ggml-plan-{PLAN_REV[:12]}"


def plan_runtime(fetch_source):
    """Build upstream's no-device stub locally, without touching the GenieX DLLs."""
    receipt = PLAN_DIR / "build.json"
    if receipt.is_file():
        hashes = json.loads(receipt.read_text(encoding="utf-8"))
        for name in ("ggml-base.dll", "ggml-hexagon.dll"):
            if hashes.get(name) != sha(PLAN_DIR / name):
                raise ValueError(f"Changed planner library {name}")
        return PLAN_DIR
    if PLAN_DIR.exists():
        raise ValueError("Incomplete local GGML planner installation")
    from scripts.run_universal_overlay import COMPILER
    if not COMPILER.is_file():
        raise RuntimeError("Planning requires the ARM64 LLVM-MinGW toolchain.")
    tools = ROOT / "tooling/ggml-tools"
    cmake = next(tools.glob("cmake/cmake/data/bin/cmake.exe"), shutil.which("cmake"))
    ninja = next(tools.glob("ninja/*/scripts/ninja.exe"), shutil.which("ninja"))
    if not cmake or not ninja:
        raise RuntimeError("Install CMake and Ninja to build the optional GGML planner.")
    archive = ROOT / "tooling/downloads" / f"llama-{PLAN_REV}.zip"
    with tempfile.TemporaryDirectory(dir=PLAN_DIR.parent) as tmp:
        tmp = Path(tmp)
        if not archive.exists():
            if not fetch_source:
                raise RuntimeError("Add --fetch to download the pinned llama.cpp source.")
            archive = tmp / "upstream.zip"
            url = f"https://codeload.github.com/ggml-org/llama.cpp/zip/{PLAN_REV}"
            with urllib.request.urlopen(url, timeout=120) as src, archive.open("xb") as dst:
                shutil.copyfileobj(src, dst)
        if sha(archive) != PLAN_SHA:
            raise ValueError("Unexpected upstream source digest")
        prefix = f"llama.cpp-{PLAN_REV}/"
        with zipfile.ZipFile(archive) as z:
            for member in z.namelist():
                if member.startswith((prefix+"ggml/", prefix+"cmake/")) or member == prefix+"LICENSE":
                    z.extract(member, tmp)
        src = tmp / prefix / "ggml"
        # llama.cpp vendors ggml without the standalone pkg-config template.
        (src / "ggml.pc.in").write_text("# local host stub only\n", encoding="ascii")
        out = tmp / "build"
        env = dict(os.environ, PATH=str(COMPILER.parent)+os.pathsep+os.environ["PATH"])
        subprocess.run([cmake, "-S", src, "-B", out, "-G", "Ninja",
                        f"-DCMAKE_MAKE_PROGRAM={ninja}", f"-DCMAKE_CXX_COMPILER={COMPILER}",
                        f"-DCMAKE_C_COMPILER={COMPILER.with_name('aarch64-w64-mingw32-clang.exe')}",
                        "-DCMAKE_BUILD_TYPE=Release", "-DGGML_HEXAGON=ON", "-DGGML_HEXAGON_STUB=ON",
                        "-DGGML_CPU=OFF", "-DGGML_BUILD_TESTS=OFF", "-DGGML_BUILD_EXAMPLES=OFF",
                        "-DGGML_NATIVE=OFF", "-DGGML_OPENMP=OFF", "-DGGML_CCACHE=OFF",
                        "-DBUILD_SHARED_LIBS=ON", "-DGGML_ALL_WARNINGS=OFF",
                        "-DCMAKE_SHARED_LINKER_FLAGS=-static"], env=env, check=True, timeout=120)
        subprocess.run([cmake, "--build", out, "--target", "ggml-hexagon", "--parallel", "3"],
                       check=True, env=env, timeout=360)
        dest = tmp / "plan"
        dest.mkdir()
        shutil.copyfile(tmp / prefix / "LICENSE", dest / "LICENSE")
        hashes = {}
        for name in ("ggml-base.dll", "ggml-hexagon.dll"):
            shutil.copyfile(out / "bin" / name, dest / name)
            hashes[name] = sha(dest / name)
        (dest / "build.json").write_text(json.dumps(hashes), encoding="utf-8")
        dest.rename(PLAN_DIR)
    return PLAN_DIR


def planned_ops(stderr):
    """Decode only backend-selected operations, never requested flags or timing."""
    ops = []
    for line in stderr.splitlines():
        if " execute-op " not in line:
            continue
        fields = line.split(" execute-op ", 1)[1].split("|")
        if len(fields) >= 3:
            ops.append({"op": fields[0], "plan": fields[-2]})
    return ops


def build(planning=False):
    source = ROOT / "native" / "geniex_ggml_probe.cpp"
    exe = OUT / ("ggml_plan.exe" if planning else "geniex_ggml_probe.exe")
    if not exe.exists() or exe.stat().st_mtime_ns < max(
            p.stat().st_mtime_ns for p in (source, source.parent / "ggml_swin_block.hpp", source.parent / "ggml_network.hpp", source.parent / "third_party/json.hpp")):
        from scripts.run_universal_overlay import COMPILER
        if not COMPILER.is_file():
            raise RuntimeError("The optional GGML experiment requires the ARM64 LLVM-MinGW toolchain.")
        flags = ["-DHEXEN_GGML_PLAN_ONLY"] if planning else []
        subprocess.run([COMPILER, *flags, "-std=c++17", "-O3", "-ffp-contract=off", "-static", "-municode",
                        "-march=armv8.6-a+fp16", "-D_WIN32_WINNT=0x0A00", source, "-o", exe],
                       check=True, cwd=ROOT, timeout=120)
    return exe


def environment(args, backend):
    env = {k:v for k,v in os.environ.items() if not k.upper().startswith("GGML_HEXAGON_")}
    if backend == "cpu":
        return env
    options = dict(MM_SELECT=2, FA_SELECT=args.fa, FA_SPLIT=args.fa_split, OPFUSION=1,
                   OPLOWER=0, NHVX=args.hvx, VTCM_SIZE=f"{args.vtcm_mib}M",
                   POWER_MODE=args.power, NDEV=1, VERBOSE=int(backend=="plan")*2)
    if backend=="plan":
        options["ARCH"]=81
    env.update({f"GGML_HEXAGON_{key}":str(value) for key,value in options.items()})
    return env


def settings(args):
    if args.backend == "cpu":
        return {}
    return {f"GGML_HEXAGON_{name}": str(value) for name, value in {
        "MM_SELECT": args.mm, "OPFUSION": args.fusion, "OPLOWER": args.lower,
        "NHVX": args.hvx, "VTCM_SIZE": f"{args.vtcm_mib}M",
        "OPBATCH": args.batch, "OPQUEUE": args.queue, "POWER_MODE": args.power,
        "PROFILE": int(args.profile), "VERBOSE": 2 if args.verbose or args.backend == "plan" else 0, "NDEV": 1,
    }.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch", action="store_true", help="Fetch and verify the pinned GenieX runtime or upstream planner source")
    ap.add_argument("--runtime", type=Path, default=RUNTIME, help="Directory containing the verified GGML DLLs")
    ap.add_argument("--backend", choices=("hexagon", "cpu", "plan"), default="hexagon",
                    help="plan submits descriptors to a host-only upstream stub with no hardware measurements")
    ap.add_argument("--preseta-ffn", action="store_true", help="Use actual local Preset A block 0 weights, scales and inputs")
    ap.add_argument("--frame", type=Path, help="Optional 2880x1800 BGRA frame for --preseta-ffn")
    ap.add_argument("--compare-qnn", action="store_true", help="Also run the corresponding U16 A512 block on QNN")
    ap.add_argument("--skip-order", choices=("early", "late"), help="Place residual scale before the expansion or after the projection")
    ap.add_argument("--activation", choices=("silu", "sigmoid-mul"),
                    help="Express SiLU directly or with the two operators used by the production graph")
    ap.add_argument("--weights", choices=("f16", "q8_0"), default="f16", help="FFN weight format compared with the same FP16 reference")
    ap.add_argument("--schedule", choices=("whole", "split", "both"), default="both")
    ap.add_argument("--rows", type=int, default=512, help="FFN rows, 32 to 8192 in increments of 32")
    ap.add_argument("--mm", type=int, choices=(1, 2, 3), default=2,
                    help="Matmul preference, 1 HVX, 2 FP16 HMX, 3 INT HMX when eligible")
    ap.add_argument("--fusion", type=int, choices=(0, 1), default=1)
    ap.add_argument("--lower", type=int, choices=(0, 1), default=0, help="Allow internal F32 to F16 lowering")
    ap.add_argument("--hvx", type=int, choices=range(0, 9), default=0)
    ap.add_argument("--vtcm-mib", type=int, choices=(0, 4, 6, 8), default=0, help="0 uses device default")
    ap.add_argument("--batch", type=int, choices=(16, 64, 256, 2048), default=2048)
    ap.add_argument("--queue", type=int, choices=(1, 2, 4, 8), default=8)
    ap.add_argument("--power", choices=POWERS, default="burst")
    ap.add_argument("--verbose", action="store_true", help="Record GGML backend diagnostics")
    ap.add_argument("--profile", action="store_true", help="Enable basic GGML Hexagon operation profiling")
    args = ap.parse_args()
    if args.rows < 32 or args.rows > 8192 or args.rows % 32:
        ap.error("--rows must be a multiple of 32 between 32 and 8192")
    planning = args.backend == "plan"
    if (args.compare_qnn or args.frame or args.skip_order) and not args.preseta_ffn:
        ap.error("--compare-qnn, --frame and --skip-order require --preseta-ffn")
    if planning and args.compare_qnn:
        ap.error("The scheduler cannot produce numerical output. Use --backend cpu or hexagon.")
    args.activation = args.activation or ("sigmoid-mul" if args.preseta_ffn else "silu")
    args.skip_order = args.skip_order or "early"
    if (planning or args.fetch) and args.runtime != RUNTIME:
        ap.error("--runtime only applies to local GenieX probes")
    if planning:
        folder = plan_runtime(args.fetch)
    else:
        if args.fetch:
            fetch()
        folder = args.runtime.resolve()
        if not folder.exists():
            ap.error("Missing the pinned GenieX runtime. Add --fetch for the initial download.")
        check_runtime(folder)
    OUT.mkdir(parents=True, exist_ok=True)
    payload = None
    extra = []
    if args.preseta_ffn:
        from scripts.ggml_preseta import payload as make_block
        from scripts.run_universal_overlay import resolve_default_bundle
        payload = make_block(resolve_default_bundle("unified_preseta"), args.rows, args.frame, args.compare_qnn, OUT)
        extra = [args.skip_order, "qnn" if args.compare_qnn else "fp16"]
    exe = build(planning)
    conf = settings(args)
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GGML_HEXAGON_")}
    if planning:
        conf["GGML_HEXAGON_ARCH"] = "81"
    env.update(conf)
    runs = ("whole", "split") if args.schedule == "both" else (args.schedule,)
    report = {"activation": args.activation, "version": None if planning else VERSION, "revision": PLAN_REV if planning else REV, "backend": args.backend, "rows": args.rows,
              "weights": args.weights, "requested": conf, "schedules": {}}
    tag = ""
    if payload is not None:
        report.update(block="preset-a/b00", skip_order=args.skip_order, compared_to_qnn=args.compare_qnn,
                      input="local BGRA" if args.frame else "seeded stress")
        tag = f"b00_{args.skip_order}_{hashlib.sha256(payload).hexdigest()[:10]}_"
    path = OUT / f"{tag}{args.backend}_{args.activation}_{args.weights}_{args.rows}_{args.schedule}_{hashlib.sha256(json.dumps(conf).encode()).hexdigest()[:10]}.json"
    status = 0
    if planning:
        print("Host scheduler simulation only. No NPU execution, timings or numerical checks.")
    for schedule in runs:
        run = subprocess.run([exe, folder, args.backend, schedule, str(args.rows), args.weights, args.activation, *extra], cwd=OUT, input=payload,
                             capture_output=True, timeout=90, env=env)
        error = run.stderr.decode(errors="replace")
        if error and (not planning or run.returncode):
            print(error.rstrip(), file=sys.stderr)
        try:
            data = json.loads(run.stdout)
        except ValueError:
            data = {"error": "driver discovery denied" if "Failed to open SCManager" in error
                    else "GGML probe failed"}
        if planning or args.verbose:
            data["operations"] = planned_ops(error)
            if planning and ("running in stub mode" not in error or not data["operations"]):
                data["error"] = "No confirmed host stub trace"
                status = 1
        if args.verbose or args.profile:
            data["diagnostics"] = error.splitlines()
        data["exit_code"] = run.returncode
        report["schedules"][schedule] = data
        if data.get("backend") != args.backend:
            status = 1
            break
        status |= int(run.returncode != 0)
        if planning:
            for op in data["operations"]:
                print(schedule, op["op"], op["plan"])
            continue
        for trial in data["trials"]:
            if not trial["supported"]:
                print(schedule, trial["kernel"], "unsupported operations", trial["operations"])
            else:
                print(schedule, trial["kernel"], trial["resident"], "max error", trial["max_abs_error"])
                if "qnn_u16" in trial:
                    print("Difference vs QNN U16",trial["qnn_u16"])
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Report", path)
    return status


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError, zipfile.BadZipFile) as exc:
        print(f"[GGML] {exc}", file=sys.stderr)
        sys.exit(1)
