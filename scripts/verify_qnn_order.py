"""Measure Preset B graph finalization order without changing an installed bundle."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile

from nrprobe.dependency_check import resolve_runtime_sdk, sdk_htp_environment
from scripts.attention_modes import stage
from scripts.convert_dlss5_weights import ensure_unified_compiler
from scripts.finish_qnn_ladders import decision
from scripts.tune_npu_strips import ROOT, invoke, read, require, save
from scripts.tune_pipeline import synthetic
from scripts.verify_preseta_ladder import compare_ladders, fingerprint, validate


def compile_order(session, first=("g_640",)):
    # Use existing settings and change only the order of finalization.
    graphs = session["graphs"]
    names = [g["name"] for g in graphs]
    require(len(set(names))==len(names) and len(set(first))==len(first)
            and set(first)<=set(names) and "g_640" in first, "Invalid priority graphs")
    priority = {name: index for index,name in enumerate(first)}
    order = sorted(graphs, key=lambda g: priority.get(g["name"], len(first)))
    require(graphs != order, "This is already the original compile order")
    return dict(session, graphs=order)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=ROOT/"models/dlss5_presetb_unified")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--runs", type=int, default=24)
    parser.add_argument("--adjacent", action="store_true",
                        help="Compile both orders of 384 and 640 at the front, then benchmark serially")
    args = parser.parse_args()
    if args.rounds < 2 or args.rounds % 2 or args.runs < 20:
        parser.error("Use an even number of rounds >= 2 and at least 20 executions")
    source = args.bundle.resolve()
    validate(source, "stock", "preset-b")
    identity = fingerprint(source)
    sdk, _ = resolve_runtime_sdk(bundle_dir=source)
    require(sdk is not None, "QAIRT SDK missing")
    base = ROOT/"results/qnn_ladders"
    base.mkdir(parents=True, exist_ok=True)
    exe = ensure_unified_compiler(sdk)
    priorities = [("g_640","g_384"), ("g_384","g_640")] if args.adjacent else [("g_640",)]
    with ThreadPoolExecutor(max_workers=len(priorities)) as pool:
        jobs = [pool.submit(build_trial, base, source, sdk, exe, priority) for priority in priorities]
    # Wait for all compiler workers before measuring. Run a fresh matched
    # control for each order. Never benchmark two contexts concurrently.
    for job in jobs:
        out, order = job.result()
        require(identity == fingerprint(source), "Control changed during compilation")
        compare(args, source, out, order)


def build_trial(base, source, sdk, exe, priority):
    out = Path(tempfile.mkdtemp(prefix="order-", dir=base))
    print(out.relative_to(ROOT), *priority, flush=True)
    candidate = out/"trial"
    stage(source, candidate, "stock", None, sdk)
    original = read(candidate/"session.json")
    test = compile_order(original, priority)
    save(candidate/"session.json", test)
    try:
        invoke(exe, candidate, ["--compile-multi"],
               out/"compile.log", sdk_htp_environment(sdk), timeout=12600)
    finally:
        # Hold runtime registration order constant in both arms.
        save(candidate/"session.json", original)
    compiled = read(candidate/"compile.json")
    order = [g["name"] for g in compiled["graphs"]]
    require(order == [g["name"] for g in test["graphs"]], "Unexpected compile order")
    return out, order


def compare(args, source, out, order):
    candidate = out/"trial"
    print("Checking", *order, flush=True)
    args = argparse.Namespace(**vars(args))
    args.sdk_htp = True
    args.report = out/"validation.json"
    folders = dict(control=source, stock=candidate)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        frames = synthetic(Path(tmp), 46, False)
        args.frames_list = Path(tmp)/"inputs.txt"
        args.frames_list.write_text("\n".join(str(p) for p in frames[:16:2]), encoding="utf8")
        report = compare_ladders(args, folders, "preset-b", sequence=True)
    report["compile_order"] = order
    report["spill"] = {k: read(p/"compile.json")["compiled_htp"]["g_640"]["spill_fill_buffer_bytes"]
                       for k,p in folders.items()}
    report["issues"] = decision(report, "b640")
    save(args.report, report)
    for name in ("1x_640","2x_384_640","2x_512_640"):
        print(name, report["ms"][name])
    print("Graph checks:", report["issues"] or "passed")
    print("Measurement only. Live replay and installation are separate.")


if __name__ == "__main__":
    main()
