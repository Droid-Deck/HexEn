"""Compare Preset B reset-frame proxy RGB to the local offline numerical reference."""
import argparse
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from nrprobe import numerics as n, offline as o
from nrprobe.dependency_check import resolve_runtime_sdk, sdk_htp_environment
from nrprobe.image_features import lift
from scripts.attention_modes import MODES, variant_path
from scripts.check_teacher_hexagon_fidelity import decode_all_presetb_weights
from scripts.convert_dlss5_weights import ensure_unified_compiler
from scripts.export_teacher_tiers import make_levels
from scripts.profile_npu_attention import infer
from scripts.run_universal_overlay import resolve_default_bundle
from scripts.tune_npu_strips import ROOT, read, require, save


def head(features, weights):
    """Rectangular equivalent of nrprobe.offline.run, without saving activations."""
    phases = [0] * 7
    levels = make_levels(features.shape[1], features.shape[0])

    def block(i, x, level, raw=None):
        phase = phases[level] % 4
        phases[level] += 1
        return o.block(x, weights[i], phase, raw)

    x = n.h(features @ weights["lift"])
    adapter, raw = block(0, n.publish(x), 6, x)
    state = o.pool(raw, levels[0][::-1])
    skips = []
    for level in range(5):
        i = 2 * level + 1
        state, _ = block(i, state, level)
        state, raw = block(i + 1, state, level)
        skips.append(state)
        low = o.pool(raw, levels[level + 1][::-1])
        state = n.publish(o.mm(low, weights[f"down{level}"]))
    for i in range(11, 19):
        state, _ = block(i, state, 5)
    up, scale = weights["up19"]
    state, _ = o.merge(o.mm(state, up), skips[4], scale)
    state, _ = block(20, state, 4)
    state, _ = block(21, state, 4)
    for level, i in enumerate(range(22, 30, 2)):
        up, scale = weights[f"up{i}"]
        state, raw = o.merge(o.mm(state, up), skips[3-level], scale)
        state, _ = block(i, state, 3-level, raw if i == 28 else None)
        state, _ = block(i + 1, state, 3-level)
    state, raw = o.merge(state, adapter, *weights["up30"])
    _, raw = block(30, state, 6, raw)
    return o.mm(raw, weights["head"])


def compare(args):
    bundles = {mode: variant_path("unified", mode) for mode in MODES}
    bundles["stock"] = resolve_default_bundle("unified")
    sdk, _ = resolve_runtime_sdk(bundle_dir=bundles["stock"])
    exe = ensure_unified_compiler(sdk)
    env = sdk_htp_environment(sdk) if args.sdk_htp else None
    files = [args.frames_list.parent / line.strip()
             for line in args.frames_list.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    require(files, "Empty input list")
    weights = decode_all_presetb_weights()
    logs = ROOT / "results/attention" / ("quality_" + args.resolution)
    logs.mkdir(parents=True, exist_ok=True)
    key = "g_" + args.resolution
    info = {}
    matrices = {}
    for mode, bundle in bundles.items():
        manifest = read(bundle / "unified_manifest.json")
        require(manifest.get("attention", "stock") == mode and manifest["preset"] == "preset-b"
                and manifest["provenance"]["manifest_sha256"] == o.sha(o.MODEL / "manifest.json"),
                "Reference requires matching local Preset B stage data")
        g, = [g for g in manifest["graphs"] if g["name"] == key]
        require(g["in_bits"] == g["out_bits"] == 16 and g["valid"] == g["field"], "Expected unpadded U16")
        info[mode] = g
        matrices[mode] = np.fromfile(bundle / g["weights_file"], "<f4", count=512, offset=52).reshape(16, 32)
    w, h = info["stock"]["field"]
    with tempfile.TemporaryDirectory(dir=logs) as temp:
        root = Path(temp)
        inputs = {m: [] for m in MODES}
        for i, file in enumerate(files):
            require(file.stat().st_size == 2880 * 1800 * 4, "Expected 2880x1800 BGRA")
            im = Image.frombytes("RGB", (2880, 1800), file.read_bytes(), "raw", "BGRX")
            proxy = np.asarray(im.resize((w, h), Image.Resampling.BILINEAR), np.float32) / 255
            _, feats = lift(proxy, weights["b0_raw_tensor"], seed=3108, constant=1.0)
            feats[..., 11:13] = 1
            proxy.tofile(root / f"{i}.rgb")
            feats.tofile(root / f"{i}.feat")
            for mode, g in info.items():
                q = np.rint((feats @ matrices[mode]) / g["in_scale"]) + g["in_zp"]
                inputs[mode].append(root / f"{mode}_{i}.in")
                np.clip(q, 0, 65535).astype("<u2").tofile(inputs[mode][-1])
        outputs = {m: infer(exe, env, b, key, inputs[m], root / m, logs) for m, b in bundles.items()}
        scores = {m: [] for m in MODES}
        for i in range(len(files)):
            proxy = np.fromfile(root / f"{i}.rgb", "<f4").reshape(h, w, 3)
            feats = np.fromfile(root / f"{i}.feat", "<f4").reshape(h, w, 16)
            ref = o.compose(proxy, head(feats, weights))[1]
            require(np.isfinite(ref).all(), "Invalid offline reference")
            for mode, g in info.items():
                q = np.fromfile(outputs[mode][i], "<u2").reshape(h, w, 4)
                pred = (q.astype(np.float32) - g["out_zp"]) * g["out_scale"]
                rgb = o.compose(proxy, pred)[1]
                mse = np.mean(np.square(rgb-ref, dtype=np.float64))
                scores[mode].append(float(-10 * np.log10(max(mse, 1e-20))))
            print(i, {m: round(v[-1], 4) for m, v in scores.items()}, flush=True)
            save(logs / "psnr.json", scores)
    print("Mean dB", {m: float(np.mean(v)) for m, v in scores.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-list", type=Path, required=True)
    parser.add_argument("--sdk-htp", action="store_true")
    parser.add_argument("--resolution", choices=("320", "384"), default="320")
    compare(parser.parse_args())
