"""Time exact Swin QK packing and working-set alternatives on the real b00 encoder."""
import argparse
from copy import deepcopy
import os
from pathlib import Path
import shutil
import statistics
import tempfile

from scripts.profile_npu_attention import compile_group, infer
from scripts.npu_ffn import liveness
from scripts.tune_npu_strips import (ROOT, TARGETS, OPS, digest, features, graph_info,
                                     inspect_block, load_graph, measure, read, require, reschedule, save)


MODES = ("stock", "late_v", "stripe", "stripe_late", "direct_k", "shared", "shared_strips", "local_norm")
ROWS = tuple(f"rows{i}" for i in range(2, 9))


def schedule(nodes, ts, mode):
    """Rewrite b00 only. Source strides, weight tensors and encodings stay fixed."""
    if mode in ROWS:
        reschedule(nodes, ts, "b00", int(mode[4:]))
        return
    require(mode in MODES, "Unknown schedule")
    start, end, sizes, nw = inspect_block(nodes, ts, "b00")
    by_name = {op["name"]: op for op in nodes[:start]}
    project = [by_name[f"b00_{key}_c"] for key in "qkv"]
    norms = [by_name[f"b00_{key}n0"] for key in "qk"]
    src = project[0]["inputs"][0]
    require(all(op["type"] == "Conv2d" and op["inputs"][0] == src
                and list(map(int, ts[op["inputs"][1]][7:11])) == [1, 1, 32, 32]
                for op in project), "Expected shared pointwise C32 QKV")
    require(all(op["type"] == "L2Norm" and op["inputs"] == proj["outputs"]
                for op, proj in zip(norms, project)), "Unexpected normalization")
    if mode == "stock":
        return
    local = mode in ("stripe", "stripe_late", "shared_strips")
    delay = mode in ("late_v", "stripe_late")
    shared = mode in ("shared", "shared_strips")
    rewritten = [op for op in nodes[:start] if not local or op not in project + norms]
    if mode == "local_norm":
        rewritten = [op for op in rewritten if op not in norms]

    def pack_once(feed, tag, rows):
        # Pointwise Q/K/V convolution and channel normalization commute with
        # window packing. Move a single permutation ahead of all three.
        for offset, shape in enumerate(([rows, 8, nw, 256], [rows, nw, 8, 256],
                                        [1, rows * nw, 64, 32])):
            name = tag + "pack" + str(offset)
            t = ts[feed].copy()
            t[0], t[7:11] = name, list(map(str, shape))
            ts.append(t)
            rewritten.append(dict(nodes[start + 3 + offset], name=name, inputs=[feed],
                                  outputs=[len(ts) - 1]))
            feed = len(ts) - 1
        return feed

    if mode == "shared":
        rewritten = [op for op in rewritten if op not in project + norms]
        packed = pack_once(src, "b00_", sum(sizes))
        for op in project + norms:
            if op in project:
                op["inputs"][0] = packed
            ts[op["outputs"][0]][7:11] = ts[packed][7:11]
            rewritten.append(op)
    for idx, rows in enumerate(sizes):
        pos = start + len(OPS) * idx
        s = dict(zip(OPS, nodes[pos:pos + len(OPS)]))
        tag = f"b00_h0s{idx}_"
        require([s[k+"s"]["inputs"] for k in "qkv"] ==
                [o["outputs"] for o in norms + project[2:]], "Padded projection unsupported")

        def append_tensor(name, like):
            t = ts[like].copy()
            t[0], t[8] = name, str(rows * 8)
            ts.append(t)
            return len(ts) - 1

        if local:
            # A shared spatial slice feeds three 1x1 projections. No halo
            # or cross-strip reduction is required for channel-wise L2Norm.
            stripe = append_tensor(tag + "input", src)
            rewritten.append(dict(s["qs"], name=tag + "input", inputs=[src], outputs=[stripe]))
            if shared:
                stripe = pack_once(stripe, tag, rows)

        def pack(key):
            sl = s[key + "s"]
            if shared:
                sl["outputs"] = s[key + "r2"]["outputs"]
            if local:
                proj = project["qkv".index(key)]
                norm = key != "v"
                name = tag + key + "_c"
                dst = append_tensor(name, proj["outputs"][0]) if norm else sl["outputs"][0]
                if shared:
                    ts[dst][7:11] = ts[stripe][7:11]
                rewritten.append(dict(proj, name=name, inputs=[stripe, *proj["inputs"][1:]], outputs=[dst]))
                if norm:
                    rewritten.append(dict(norms["qk".index(key)], name=tag + key + "n",
                                          inputs=[dst], outputs=sl["outputs"]))
            elif mode == "local_norm" and key != "v":
                norm = norms["qk".index(key)]
                name = tag + key + "_raw"
                raw = append_tensor(name, norm["inputs"][0])
                rewritten.append(dict(sl, name=name, inputs=norm["inputs"], outputs=[raw]))
                rewritten.append(dict(norm, name=tag + key + "n", inputs=[raw], outputs=sl["outputs"]))
            else:
                if shared:
                    start_win = sum(sizes[:idx]) * nw
                    sl["params"] = deepcopy(sl["params"])
                    sl["params"][0]["values"][3:8] = [start_win, start_win + rows * nw, 1, 0, 64]
                rewritten.append(sl)
            if not shared:
                rewritten.extend(s[key + suffix] for suffix in ("r1", "t1", "r2"))

        if mode == "direct_k":
            # Fold K^T into the existing window permutation, keeping batch=1 at QK.
            for key, dims in [("kr1", [rows, 8, nw, 8, 32]), ("kt1", [rows, nw, 32, 8, 8]),
                              ("kr2", [1, rows * nw, 32, 64])]:
                ts[s[key]["outputs"][0]][6:-1] = list(map(str, [len(dims), *dims]))
            s["kt1"]["params"] = [dict(name="perm", values=[0, 2, 4, 1, 3], shape=[5], kind="tensor_u32")]
            s["sc"]["params"] = []
        pack("q")
        pack("k")
        if not delay:
            pack("v")
        rewritten.extend(s[key] for key in ("sc", "lg", "pr"))
        if delay:
            pack("v")
        rewritten.extend(s[key] for key in ("at", "u1", "u2", "u3"))
    nodes[:] = rewritten + nodes[end:]


def attention_peak(ops, tensors):
    """Logical peak of the projection-to-join interval in graph order."""
    begin = next(i for i, op in enumerate(ops)
                 if op["name"] in ("b00_q_c", "b00_pack0", "b00_h0s0_input"))
    end = next(i for i, op in enumerate(ops) if op["name"] == "b00_scat0")
    section = ops[begin:end+1]
    ts = [t.copy() for t in tensors]
    for t in ts:
        if t[1] in ("1", "2"):
            t[1] = "0"
    ts[section[0]["inputs"][0]][1] = "1"
    ts[section[-1]["outputs"][0]][1] = "2"
    return liveness(section, ts, "b30")["peak"]["graph"]["bytes"]


def run(args, target):
    from scripts.benchmark_sustained_session import TelemetrySampler, sample_system_telemetry_once
    from nrprobe.dependency_check import resolve_runtime_sdk, sdk_htp_environment
    from scripts.convert_dlss5_weights import ensure_unified_compiler
    from scripts.run_universal_overlay import resolve_default_bundle
    bundle = resolve_default_bundle("unified" if target.startswith("b") else "unified_preseta").resolve()
    if target in TARGETS:
        info = graph_info(bundle, target)
    else:
        manifest = read(bundle / "unified_manifest.json")
        require(manifest["preset"] == "preset-" + target[0], "Missing requested model family")
        info, = [g for g in manifest["graphs"] if g["name"] == "g_320"]
        require(info["in_bits"] == info["out_bits"] == 16, "Expected U16 graph boundaries")
    src = bundle / "graphs" / info["name"]
    nodes, tensors = load_graph(src)
    if not args.whole_graph:
        nodes = [op for op in nodes if op["name"].startswith("b00_")]
    lib, _ = resolve_runtime_sdk(bundle_dir=bundle)
    require(lib is not None, "Missing SDK")
    exe = ensure_unified_compiler(lib)
    env = sdk_htp_environment(lib) if args.sdk_htp else None
    scope = "installed" if args.installed_control else "full" if args.whole_graph else "swin"
    logs = ROOT / "results" / "attention" / target / scope / "_".join(args.modes)
    logs.mkdir(parents=True, exist_ok=True)
    results = {}
    with tempfile.TemporaryDirectory(dir=logs) as temp:
        root = Path(temp)
        inputs = []
        for i, data in enumerate(features(bundle, info, args.frames_list)):
            inputs.append(root / f"{i}.in")
            inputs[-1].write_bytes(data)
        for mode in dict.fromkeys(["stock", *args.modes]):
            ops, ts = deepcopy(nodes), deepcopy(tensors)
            schedule(ops, ts, mode)
            require(len(ops) < 8000, "Exceeds O=3 node budget")
            peak = attention_peak(ops, ts)
            home = root / mode
            name = info["name"] if mode == "stock" and args.installed_control else mode
            if mode == "stock" and args.installed_control:
                # Keep all benchmark writes and the 1000 us runtime vote private.
                (home / "context").mkdir(parents=True)
                shutil.copy2(bundle / "context/context.bin", home / "context/context.bin")
                shutil.copy2(bundle / "compile.json", home / "compile.json")
                session = read(bundle / "session.json")
                session["graphs"] = [g for g in session["graphs"] if g["name"] == name]
                session["graphs"][0]["graph"] = Path(os.path.relpath(src, ROOT)).as_posix()
                session["graph_options"]["rpc_polling_us"] = 1000
                session["bench_chains"] = []
                save(home / "session.json", session)
            else:
                compile_group(exe, env, bundle, src, home, {name: ops}, ts, logs)
            outputs = infer(exe, env, home, name, inputs, root / ("io_" + mode), logs)
            channels = 4 if args.whole_graph else 32
            require(all(p.stat().st_size == info["field"][0] * info["field"][1] * channels * 2
                        for p in outputs), "Unexpected probe output size")
            hashes = [digest(p) for p in outputs]
            if mode == "stock":
                reference = hashes
            compiled = read(home / "compile.json")["compiled_htp"][name]
            results[mode] = dict(graph=name, exact=hashes == reference, frames=len(outputs), nodes=len(ops), samples=[],
                                 logical_attention_peak_bytes=peak,
                                 spill_buffer_bytes=compiled.get("spill_fill_buffer_bytes"))
            print(target, mode, results[mode], flush=True)
        modes = [m for m in results if results[m].get("exact")]
        rails = sample_system_telemetry_once().get("power_mw") or {}
        sampler = TelemetrySampler() if "NPU" in rails or "SOC" in rails else None
        # Cover multiple seconds of 1 Hz samples when the machine exposes rails.
        long_runs = (1600, 270) if args.whole_graph else (7800, 2400)
        runs = args.runs or (long_runs[int(target == "a512")] if sampler else 200)
        try:
            if sampler:
                sampler.start()
                sampler.wait_for_first_sample()
            for i in range(args.rounds):
                for mode in (modes if i % 2 == 0 else modes[::-1]):
                    sample = measure(exe, env, root / mode, results[mode]["graph"], runs, i, sampler)
                    results[mode]["samples"].append(dict(median=sample["median_ms"], p95=sample["p95_ms"],
                                                         npu_mj=sample["npu_mj"], soc_mj=sample["soc_mj"]))
        finally:
            if sampler:
                sampler.stop()
        for mode in modes:
            entry = results[mode]
            entry["ms"] = {k: statistics.median(s[k] for s in entry["samples"]) for k in ("median", "p95")}
            print(target, mode, entry["ms"], flush=True)
    save(logs / "report.json", dict(runs=runs, rounds=args.rounds, target=target,
                                   sdk_htp=args.sdk_htp, whole_graph=args.whole_graph, results=results))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", choices=[*TARGETS, "a320", "b320", "both"], default="both",
                    help="both compares B 384 and A 512")
    ap.add_argument("--sdk-htp", action="store_true")
    ap.add_argument("--frames-list", type=Path)
    ap.add_argument("--whole-graph", action="store_true", help="Time the entire model with the b00 change")
    ap.add_argument("--installed-control", action="store_true",
                    help="Use the existing multi-graph bundle as the whole-graph baseline")
    ap.add_argument("--modes", choices=MODES + ROWS, nargs="+", default=MODES)
    ap.add_argument("--runs", type=int, help="Override the energy-aware run length")
    ap.add_argument("--rounds", type=int, default=4)
    args = ap.parse_args()
    if args.installed_control:
        args.whole_graph = True
    require((args.runs is None or args.runs > 0) and args.rounds > 0, "Expected positive runs and rounds")
    for target in TARGETS if args.target == "both" else [args.target]:
        run(args, target)
