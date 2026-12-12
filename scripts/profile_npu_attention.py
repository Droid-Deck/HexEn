"""Profile the first Swin strip and first ViT block on Hexagon, outside game bundles."""
import argparse
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from nrprobe import numerics
from nrprobe.blocks import physical_order
from scripts.attention_modes import clip_op, narrow_encoding
from scripts.tune_npu_strips import (ROOT, TARGETS, features, graph_info, invoke, load_graph,
                                     read, require, save)


def reference(scores, global_mode):
    """Effective weights before applying V. ViT actually divides after the product."""
    n = numerics
    if global_mode:
        pad = (-scores.shape[-1]) % 64
        exp = n.exp_weight(np.pad(scores, ((0, 0), (0, pad))), True)
        total = np.zeros(scores.shape[0], np.float32)
        for off in range(0, exp.shape[-1], 64):
            total = n.h(total + n.sum64(exp[:, off:off+64]))
        total = n.h(total - n.h(n.exp_weight(0, True) * pad))
        return n.publish(exp[:, :scores.shape[-1]]) * n.h(1 / total)[:, None]
    exp = n.exp_weight(scores)
    denom = n.sum64(exp[:, physical_order()])
    return n.publish(n.h(exp * n.h(1 / denom)[:, None]))


def prefix(nodes, output):
    needed = {output}
    subset = []
    for op in reversed(nodes):
        if needed.intersection(op["outputs"]):
            subset.append(op)
            needed.update(op["inputs"])
    return subset[::-1]


def emit(src, dst, ops, tensors):
    """Expose only the cut edges of a contiguous kernel or dependency closure."""
    produced = {i for op in ops for i in op["outputs"]}
    consumed = {i for op in ops for i in op["inputs"]}
    output, = produced - consumed
    ids = {i: k for k, i in enumerate(sorted(produced | consumed))}
    live = []
    for i in ids:
        t = tensors[i].copy()
        if t[1] != "3":
            t[1] = "2" if i == output else "0" if i in produced else "1"
        if t[-1] != "-":
            t[-1] = Path(os.path.relpath(src / t[-1], dst)).as_posix()
        live.append(t)
    dst.mkdir(parents=True)
    save(dst / "graph.json", [dict(op, inputs=[ids[i] for i in op["inputs"]],
                                  outputs=[ids[i] for i in op["outputs"]]) for op in ops])
    (dst / "tensors.txt").write_text("".join(" ".join(t) + "\n" for t in live), encoding="utf-8")
    axes = read(src / "axis_scales.json")
    save(dst / "axis_scales.json", {t[0]: axes[t[0]] for t in live if t[0] in axes})
    return sum(t[1] == "1" for t in live)


def probes(nodes, tensors, target):
    prefixes, kernels, specs = {}, {}, {}
    for kind, block in (("window", "b00"), ("global", "b11" if target == "b384" else "b31")):
        j = next(i for i, op in enumerate(nodes)
                 if op["type"] == "Softmax" and op["name"].startswith(block + "_"))
        soft = nodes[j]
        src, = soft["inputs"]
        dst, = soft["outputs"]
        beta = next(p["value"] for p in soft["params"] if p["name"] == "beta")
        vit = kind == "global"
        start = j - (1 if vit else 2)
        core = nodes[start:j+2]
        names = ["score", "softmax", "value"] if vit else ["score", "bias", "softmax", "value"]
        require([op["type"] for op in core] == ["MatMul"] + ([] if vit else ["ElementWiseAdd"])
                + ["Softmax", "MatMul"], "Unexpected attention layout")
        require(tensors[src][7] == "1" and beta > 0, "Unexpected batch or temperature")
        prefixes[kind] = prefix(nodes[:j], src)
        specs[kind] = (tensors[src], tensors[dst], beta)
        for name, op in zip(names, core):
            kernels[kind + "_" + name] = [op]
        kernels[kind + "_core"] = core
        # Approximate the two saturation regions of exp_weight in pre-beta units.
        bound = (3.0 if vit else 6.0) / beta
        new_id = len(tensors)
        tag = kind + "_bounded"
        tensors.append([tag, *tensors[src][1:]])
        clip = clip_op(tag, src, new_id, bound)
        pair = [clip, dict(soft, inputs=[new_id])]
        kernels[kind + "_clipped"] = pair
        kernels[kind + "_clipped_core"] = nodes[start:j] + pair + [nodes[j+1]]
        if vit:
            # Let QK's output quantizer saturate. Recompute from its actual
            # upstream inputs, never by requantizing the coarser stock logits.
            narrow = len(tensors)
            quant = tensors[src].copy()
            quant[0] = "global_narrow_scores"
            narrow_encoding(quant, bound)
            tensors.append(quant)
            qk = dict(core[0], outputs=[narrow])
            norm = dict(soft, inputs=[narrow])
            prefixes["narrow_logits"] = prefixes[kind][:-1] + [qk]
            kernels["global_narrow_softmax"] = [norm]
            kernels["global_narrow_core"] = [qk, norm, core[-1]]
    return prefixes, kernels, specs


def compile_group(exe, env, bundle, src, home, graphs, tensors, logs):
    s = read(bundle / "session.json")
    s.update(graphs=[], bench_chains=[], context_options={"weight_sharing": False}, share_mode="same_name")
    s["graph_options"].update(vtcm_mb=8, opt_level=3, dcvs_burst=True, sleep_latency_us=10,
                              hmx_timeout_us=30000, zero_copy_ion=True, rpc_polling_us=1000)
    for name, ops in graphs.items():
        path = home / name
        inputs = emit(src, path, ops, tensors)
        if name in ("window", "global", "narrow_logits") or name.endswith(("_softmax", "_clipped")):
            require(inputs == 1, "Inference requires one input")
        s["graphs"].append(dict(name=name, graph=Path(os.path.relpath(path, ROOT)).as_posix(),
                                graph_options=dict(dlbc=src.name not in ("g_288", "g_320"), opt_level=3)))
    save(home / "session.json", s)
    print(f"Compiling {home.name} ({len(graphs)} graphs)", flush=True)
    invoke(exe, home, ["--compile-multi"], logs / (home.name + ".log"), env)


def infer(exe, env, home, name, inputs, out, logs):
    out.mkdir()
    records = [{"in": os.path.relpath(p, out), "out": f"{i}.out"} for i, p in enumerate(inputs)]
    save(out / "manifest.json", {"frames": records})
    invoke(exe, home, ["--infer-graph", name, out], logs / (name + "_infer.log"), env)
    return [out / r["out"] for r in records]


def sample(path, tensor, indices):
    require(tensor[2] in ("8", "16") and tensor[3] == "0", "Expected U8/U16")
    data = np.fromfile(path, dtype="<u2" if tensor[2] == "16" else "u1")
    require(data.size == math.prod(map(int, tensor[7:11])), "Wrong probe output size")
    rows = data.reshape(-1, int(tensor[10]))[indices]
    return (rows.astype(np.float32) - int(tensor[5])) * float(tensor[4])


def compare(kind, spec, logits, variants):
    src, dst, beta = spec
    rows = math.prod(map(int, src[7:10]))
    rng = np.random.default_rng(3108)
    results = {}
    for i, path in enumerate(logits):
        indices = rng.choice(rows, size=min(512, rows), replace=False)
        scores = sample(path, src, indices) * beta
        expected = reference(scores, kind == "global")
        require(np.isfinite(expected).all(), "Non-finite reference weights")
        group = results.setdefault("synthetic" if i < 4 else "frames", {})
        for label, paths in variants.items():
            actual = sample(paths[i], dst, indices)
            error = np.abs(actual - expected).sum(axis=1)
            group.setdefault(label, []).append(error)
    return {name: {key: dict(mean_row_l1=float(np.mean(values)), p95_row_l1=float(np.percentile(values, 95)),
                              rows=int(np.size(values))) for key, values in group.items()}
            for name, group in results.items()}


def profile(args, target):
    from nrprobe.dependency_check import resolve_runtime_sdk, sdk_htp_environment
    from scripts.convert_dlss5_weights import ensure_unified_compiler
    from scripts.run_universal_overlay import resolve_default_bundle
    bundle = resolve_default_bundle("unified" if target == "b384" else "unified_preseta").resolve()
    info = graph_info(bundle, target)
    src = bundle / "graphs" / info["name"]
    nodes, ts = load_graph(src)
    prefixes, kernels, specs = probes(nodes, ts, target)
    logs = ROOT / "results" / "attention" / target
    logs.mkdir(parents=True, exist_ok=True)
    lib, _ = resolve_runtime_sdk(bundle_dir=bundle)
    require(lib is not None, "Missing QAIRT SDK")
    exe = ensure_unified_compiler(lib)
    env = sdk_htp_environment(lib) if args.sdk_htp else None
    report = dict(target=target, runs=args.runs, runtime="sdk" if args.sdk_htp else "system",
                  weights={}, timing_ms={})
    with tempfile.TemporaryDirectory(dir=logs) as temp:
        root = Path(temp)
        pre, micro = root / "prefixes", root / "kernels"
        compile_group(exe, env, bundle, src, micro, kernels, ts, logs)
        invoke(exe, micro, ["--bench-multi", str(args.runs)], logs / "bench.log", env)
        bench = read(micro / "bench.json")
        require(bench["zero_copy_ion"] and bench["fixed_power_applied"] and bench["runs"] == args.runs,
                "Missing ION, power vote or incorrect run count")
        for name in kernels:
            timing = bench["graphs"][name]["qnn_ms"]
            report["timing_ms"][name] = {k: timing[k] for k in ("median", "p95")}
        print(target, report["timing_ms"], flush=True)
        compile_group(exe, env, bundle, src, pre, prefixes, ts, logs)
        inputs = []
        for i, data in enumerate(features(bundle, info, args.frames_list)):
            inputs.append(root / f"{i}.in")
            inputs[-1].write_bytes(data)
        for kind, spec in specs.items():
            logits = infer(exe, env, pre, kind, inputs, root / kind, logs)
            variants = {v: infer(exe, env, micro, kind + "_" + v, logits, root / (kind + v), logs)
                        for v in ("softmax", "clipped")}
            if kind == "global":
                narrow = infer(exe, env, pre, "narrow_logits", inputs, root / "narrow", logs)
                variants["narrow"] = infer(exe, env, micro, "global_narrow_softmax", narrow,
                                           root / "narrow_weights", logs)
            report["weights"][kind] = compare(kind, spec, logits, variants)
            print(target, kind, report["weights"][kind], flush=True)
    save(logs / "report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=[*TARGETS, "both"], default="both")
    parser.add_argument("--frames-list", type=Path)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--sdk-htp", action="store_true")
    args = parser.parse_args()
    require(args.runs > 0, "Expected positive run count")
    for target in TARGETS if args.target == "both" else [args.target]:
        profile(args, target)
