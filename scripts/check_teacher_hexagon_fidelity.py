"""Analyze DLSS 5 preset-b activation/softmax approximations and exact weight decoding."""
from __future__ import annotations
import math
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image

from nrprobe import offline as o, numerics as n
from nrprobe.image_features import lift, decode_lift
from nrprobe.blocks import geometry, window_pack, window_unpack


def decode_all_presetb_weights():
    a = o.StageView(o.MODEL, "preset-b")
    ws = {}
    ws["lift"] = decode_lift(a.tensor(0))
    ws["b0_raw_tensor"] = a.tensor(0)
    ws[0] = o.decode(a, 0, 32, "pre")
    for lvl, (f, l, c) in enumerate([(1, 2, 32), (3, 4, 64), (5, 6, 128), (7, 8, 256), (9, 10, 512)]):
        for b in range(f, l + 1):
            ws[b] = o.decode(a, b, c)
        rec = a.tensor(l, 4 if c == 512 else 0)
        ws[f"down{lvl}"] = o.matrix(rec, 0 if c == 512 else o.layout(c)["end"], c, c * 2)
    for b in range(11, 19):
        ws[b] = o.decode(a, b, 1024)
    rec19 = a.tensor(19)
    ws["up19"] = (o.matrix(rec19, 0, 1024, 512), o.half(rec19, 1024 * 512, 512))
    for b in (20, 21):
        ws[b] = o.decode(a, b, 512)
    for f, l, lvl, c in [(22, 23, 3, 256), (24, 25, 2, 128), (26, 27, 1, 64), (28, 29, 0, 32)]:
        rec = a.tensor(f)
        ly = o.layout(c, "up")
        ws[f"up{f}"] = (o.matrix(rec, ly["up"], 2 * c, c), o.half(rec, ly["transition"], c))
        ws[f] = o.decode(a, f, c, "up")
        ws[l] = o.decode(a, l, c)
    rec30 = a.tensor(30)
    ly30 = o.layout(32, "post")
    ws["up30"] = (o.half(rec30, ly30["adapter_scale"], 32), o.half(rec30, ly30["input_scale"], 32))
    ws[30] = o.decode(a, 30, 32, "post")
    ws["head"] = o.head_matrix(rec30)
    return ws


def fast_erf(z):
    sgn = np.sign(z)
    az = np.abs(z)
    t = 1.0 / (1.0 + 0.3275911 * az)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-az * az)
    return (sgn * y).astype(np.float32)


def prepare_640x360(src_rgb: np.ndarray, ws, seed: int = 3108):
    W, H = 640, 360
    im = Image.fromarray(src_rgb).resize((W, H), Image.Resampling.LANCZOS)
    proxy = np.asarray(im, np.float32) / 255.0
    g = geometry(W, H)
    fw, fh = g["field"]

    def reflect_idx(valid, field):
        p = np.arange(field)
        p = np.where(p < valid, p, 2 * valid - p - 2)
        p = p % (2 * valid)
        return np.where(p < valid, p, 2 * valid - 1 - p)

    padded = proxy[reflect_idx(H, fh)[:, None], reflect_idx(W, fw)[None, :]]
    _, feats = lift(padded, ws["b0_raw_tensor"], seed=seed, constant=1.0)
    feats[..., 11:13] = 1.0
    x0 = (feats @ ws["lift"]).astype(np.float32)
    return proxy, x0, g


def forward_presetb_fp32(x0, proxy, g, ws, *, act_mode="cubic", softmax_mode="std", publish_e4=False):
    def pub(v):
        return n.publish(v) if publish_e4 else v

    def act(v):
        if act_mode == "cubic":
            b = np.clip(v, -4.0, 4.0)
            p = (-0.055908203125 * np.abs(b) + 0.447265625) * b + 0.89453125
            return (v * p).astype(np.float32)
        if act_mode == "gelu_fit":
            s = np.float32(0.60811183)
            z = v * s
            return (np.float32(1.79 / 0.60811183) * np.float32(0.5) * z * (np.float32(1.0) + fast_erf(z * np.float32(0.70710678)))).astype(np.float32)
        if act_mode == "sig_fit":
            return (np.float32(1.80) * v / (np.float32(1.0) + np.exp(-np.clip(np.float32(1.05) * v, -30.0, 30.0)))).astype(np.float32)
        if act_mode == "hardswish_fit":
            return (np.float32(1.78) * v * np.clip(np.float32(1.07) * v + np.float32(3.0), 0.0, 6.0) / np.float32(6.0)).astype(np.float32)
        raise ValueError(act_mode)

    def run_blk(x, w, phase, c, raw_skip=None):
        xp = pub(x)
        skip = (xp if raw_skip is None else raw_skip) * w["ffn_scale"]
        if "w1" in w:
            y = pub(act(xp @ w["w1"])) @ w["w2"] + skip
        elif "experts" in w:
            W1 = np.concatenate([a for a, _ in w["experts"]], axis=-1)
            h = pub(act(xp @ W1)).reshape(*x.shape[:-1], len(w["experts"]), 128)
            paths = [pub(h[..., e, :] @ w["experts"][e][1]) for e in range(len(w["experts"]))]
            y = np.concatenate(paths, axis=-1) @ w["w3"] + skip
        else:
            paths = [pub(pub(act(pub(xp @ a) @ q0)) @ q2) for a, q0, q2 in zip(w["split_a"], w["split_q0"], w["split_q2"])]
            y = np.concatenate(paths, axis=-1) @ w["w3"] + skip
        yp = pub(y)
        h_px, w_px, _ = y.shape
        heads = c // 32
        qkv = (yp @ w["qkv"]).reshape(h_px, w_px, heads, 3, 32)
        q, k, v = qkv[..., 0, :], qkv[..., 1, :], pub(qkv[..., 2, :])
        q = pub(q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-6) * w["temperature"].reshape(1, 1, heads, 1))
        k = pub(k / np.maximum(np.linalg.norm(k, axis=-1, keepdims=True), 1e-6))
        if c == 1024:
            q = pub(q * np.float32(np.sqrt(32.0)))
            tok = h_px * w_px
            q, k, v = [z.reshape(1, tok, heads, 32).transpose(0, 2, 1, 3) for z in (q, k, v)]
            sc = q @ k.swapaxes(-1, -2)
            if softmax_mode == "std":
                e = np.exp(sc - sc.max(-1, keepdims=True))
                att = pub((pub(e / e.sum(-1, keepdims=True))) @ v)
            else:
                ew = n.exp_weight(sc, True)
                att = pub((pub(ew) @ v) / ew.sum(-1, keepdims=True))
            att = att.transpose(0, 2, 1, 3).reshape(h_px, w_px, c)
        else:
            sp = SimpleNamespace(channels=c, height=h_px, width=w_px, phase=phase)
            q, k, v = [window_pack(z, sp).transpose(0, 2, 1, 3) for z in (q, k, v)]
            sc = q @ k.swapaxes(-1, -2) + w["prior"]
            if softmax_mode == "std":
                e = np.exp(sc - sc.max(-1, keepdims=True))
                att = pub(pub(e / e.sum(-1, keepdims=True)) @ v)
            else:
                ew = n.exp_weight(sc, False)
                att = pub(pub(ew / ew.sum(-1, keepdims=True)) @ v)
            att = window_unpack(att.transpose(0, 2, 1, 3).reshape(-1, 64, c), sp)
        attn_skip = y if c == 32 else yp
        raw = att @ w["projection"] + attn_skip * w["attn_scale"]
        return pub(raw), raw

    def pool2(x, ow, oh):
        hh, ww = x.shape[0] // 2, x.shape[1] // 2
        out = np.zeros((oh, ow, x.shape[-1]), np.float32)
        out[:hh, :ww] = 0.25 * (
            x[0 : 2 * hh : 2, 0 : 2 * ww : 2]
            + x[0 : 2 * hh : 2, 1 : 2 * ww : 2]
            + x[1 : 2 * hh : 2, 0 : 2 * ww : 2]
            + x[1 : 2 * hh : 2, 1 : 2 * ww : 2]
        )
        return pub(out)

    def merge(low, skip, sc, isc=None):
        h_s, w_s = skip.shape[:2]
        up = np.repeat(np.repeat(low, 2, 0), 2, 1)[:h_s, :w_s]
        if isc is not None:
            up = up * isc
        raw = skip * sc + up
        return pub(raw), raw

    phases = [0] * 7
    skips = {}

    def step(b, x, c, lvl, raw_skip=None):
        ph = phases[lvl] % 4
        phases[lvl] += 1
        return run_blk(x, ws[b], ph, c, raw_skip=raw_skip)

    adapter, raw = step(0, x0, 32, 6, raw_skip=x0)
    st = pool2(raw, *g["levels"][0])
    for lvl, (f, l, c) in enumerate([(1, 2, 32), (3, 4, 64), (5, 6, 128), (7, 8, 256), (9, 10, 512)]):
        for b in range(f, l + 1):
            st, raw = step(b, st, c, lvl)
        skips[lvl] = st
        st = pub(pool2(raw, *g["levels"][lvl + 1]) @ ws[f"down{lvl}"])
    for b in range(11, 19):
        st, raw = step(b, st, 1024, 5)
    w19, sc19 = ws["up19"]
    st, raw = merge(st @ w19, skips[4], sc19)
    for b in (20, 21):
        st, raw = step(b, st, 512, 4)
    for f, l, lvl, c in [(22, 23, 3, 256), (24, 25, 2, 128), (26, 27, 1, 64), (28, 29, 0, 32)]:
        wu, scu = ws[f"up{f}"]
        st, raw = merge(st @ wu, skips[lvl], scu)
        st, raw = step(f, st, c, lvl, raw_skip=(raw if c == 32 else None))
        st, raw = step(l, st, c, lvl)
    sc_ad, sc_in = ws["up30"]
    st, raw = merge(st, adapter, sc_ad, sc_in)
    st, raw = step(30, st, 32, 6, raw_skip=raw)
    head = raw @ ws["head"]
    _, disp = o.compose(proxy, head)
    return np.clip(disp * 255.0, 0.0, 255.0), head


def main():
    from scripts import train_returnal_student_v2 as v2
    labels_dir = v2.BUNDLE / "paired_suit_complete_assembled"
    src_rgb = t1_640 = None
    for row, src, _, _, t2, _ in v2.paired.verified_samples(labels_dir):
        if row["split"] == "evaluation" and f"{row['encounter']}_{row['frame']}" == "blue_forest_mechanism_9":
            src_rgb = src
            p1 = labels_dir / row["second_input_proxy"]
            if p1.is_file():
                t1_640 = np.asarray(Image.open(p1).convert("RGB").resize((640, 360), Image.Resampling.LANCZOS), np.float32)
            else:
                t1_640 = np.asarray(Image.fromarray(t2).resize((640, 360), Image.Resampling.LANCZOS), np.float32)
            break
    assert src_rgb is not None
    ws = decode_all_presetb_weights()
    proxy, x0, g = prepare_640x360(src_rgb, ws)

    ref_e4, _ = forward_presetb_fp32(x0, proxy, g, ws, act_mode="cubic", softmax_mode="exp", publish_e4=True)
    for name, am, sm, e4 in [
        ("cubic + exp + E4 (exact offline)", "cubic", "exp", True),
        ("cubic + exp (no E4, clean FP32)", "cubic", "exp", False),
        ("cubic + std_softmax (no E4)", "cubic", "std", False),
        ("gelu_fit + std_softmax (no E4)", "gelu_fit", "std", False),
        ("sig_fit + std_softmax (no E4)", "sig_fit", "std", False),
        ("hardswish_fit + std_softmax", "hardswish_fit", "std", False),
    ]:
        t0 = time.perf_counter()
        out = ref_e4 if name.startswith("cubic + exp + E4") else forward_presetb_fp32(x0, proxy, g, ws, act_mode=am, softmax_mode=sm, publish_e4=e4)[0]
        dt = time.perf_counter() - t0
        rms_ref = float(np.sqrt(np.mean((out - ref_e4) ** 2)))
        psnr_ref = 20.0 * math.log10(255.0 / max(rms_ref, 1e-6)) if rms_ref > 0 else 99.9
        rms_gpu = float(np.sqrt(np.mean((out - t1_640) ** 2)))
        psnr_gpu = 20.0 * math.log10(255.0 / max(rms_gpu, 1e-6))
        print(f"{name:34s} | vs offline E4: {psnr_ref:5.2f} dB (RMS {rms_ref:4.2f}) | vs live GPU 1x: {psnr_gpu:5.2f} dB (RMS {rms_gpu:4.2f}) | {dt:.1f}s")


if __name__ == "__main__":
    main()
