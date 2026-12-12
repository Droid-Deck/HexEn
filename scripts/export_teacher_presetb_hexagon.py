"""Real-Weight Calibrated + Cross-Layer Equalized (CLE) Exporter for DLSS 5 preset-b Hybrid Engine.

Exports:
  1. Authentic Hexagon V81 QNN HTP graph for the 25-block deep core b03..b27 (114.16M params, 99.95% of weights):
       - Input : down0_in [1, 96, 160, 64] U16
       - Output: b27_end  [1, 96, 160, 64] U16
       - Lossless algebraic fusions: W1_cat, W23 = blkdiag(w2_e) @ w3 (C=64,128,256),
         4-Conv C=512 split_ffn (A, Q0_g8, Q2_g8, W3), Sigmoid(1.05x)*x*1.80 scale fold,
         sqrt(32) ViT temperature fold.
       - Lossless Cross-Layer Equalization (CLE) on Wv <-> Wproj (all 25 blocks) and
         A <-> Q0, Q2 <-> W3 (C=512 blocks).
       - Real multi-frame activation range calibration across Returnal + external frames,
         strictly enforcing sym=True (zp=32768) on all MatMul inputs (Q/K/V/Prob).
  2. Binary weight pack (cpu_front_back_weights.bin) for the native 16-core Oryon NEON FP16
     engine covering lift + b00..b02 + down0 (front) and up28 + b28..b30 + head (back).
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import struct
from types import SimpleNamespace
import numpy as np
from PIL import Image

from nrprobe import offline as o
from nrprobe.blocks import PHASES, geometry, window_pack, window_unpack
from scripts import check_teacher_hexagon_fidelity as fid


def _sha256_file(path: Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


ROOT = Path(__file__).resolve().parent.parent
OUT_DEFAULT = ROOT / "results" / "teacher_hexagon_opt" / "real_hybrid_640"
SDK_DIR = ROOT / "tooling" / "sdk" / "qairt" / "2.51.40.260930" / "lib" / "aarch64-windows-msvc"

ACT_ALPHA = 1.05
ACT_GAIN = 1.80
ACT_OUT_SCALE = ACT_GAIN / ACT_ALPHA  # exact: 1.80 * x * sig(1.05*x) = (1.80/1.05) * (1.05*x) * sig(1.05*x)


def collect_calibration_frames() -> list[tuple[str, np.ndarray]]:
    """Gather diverse real Returnal + external RGB frames for activation range calibration."""
    from scripts import train_returnal_student_v2 as v2
    frames: list[tuple[str, np.ndarray]] = []
    labels_dir = v2.BUNDLE / "paired_suit_complete_assembled"
    for row, src, _, _, _, _ in v2.paired.verified_samples(labels_dir):
        shot = f"{row['encounter']}_{row['frame']}"
        if shot in ("blue_forest_mechanism_9", "blue_boulder_passage_2"):
            frames.append((shot, src))
        elif len(frames) < 4 and row["split"] == "training":
            frames.append((shot, src))
        if len(frames) >= 5:
            break

    sp_sheet = v2.BUNDLE / "student_v7_apex" / "stone_platform_12_compare.png"
    if sp_sheet.is_file():
        im = Image.open(sp_sheet).convert("RGB")
        sw, sh = im.size
        frames.append(("stone_platform_12", np.asarray(im.crop((0, 28, sw // 2, sh // 2)))))

    for key in ("gears_tactics_faces", "sintel_scene", "xonotic_fps"):
        p = v2.BUNDLE / "student_v7_apex" / "external_compare" / f"{key}_v4_compare.png"
        if p.is_file():
            im = Image.open(p).convert("RGB")
            w, h = im.size
            frames.append((key, np.asarray(im.crop((0, 32, w // 2, h // 2)))))
    return frames


def fuse_and_cle_block_weights(w_orig: dict, c: int, do_cle: bool = True) -> dict:
    """Apply lossless algebraic fusions + CLE to a single decoded preset-b block weight dict."""
    w = {}
    w["ffn_scale"] = w_orig["ffn_scale"].astype(np.float32).copy()
    w["attn_scale"] = w_orig["attn_scale"].astype(np.float32).copy()
    heads = c // 32

    # 1. FFN fusion + Sigmoid(1.05*x)*x*1.80 scale fold
    if c == 1024:
        w["w1"] = (w_orig["w1"].astype(np.float32) * ACT_ALPHA).astype(np.float32)
        w["w2"] = (w_orig["w2"].astype(np.float32) * ACT_OUT_SCALE).astype(np.float32)
    elif c in (64, 128, 256):
        e = c // 32
        w1_cat = np.concatenate([a.astype(np.float32) for a, _ in w_orig["experts"]], axis=1)  # (C, 4C)
        # Build block-diagonal W2 (4C, C) and fuse W23 = W2_blk @ W3 -> (4C, C)
        w2_blk = np.zeros((4 * c, c), dtype=np.float32)
        for i, (_, b) in enumerate(w_orig["experts"]):
            w2_blk[i * 128 : (i + 1) * 128, i * 32 : (i + 1) * 32] = b.astype(np.float32)
        w23 = (w2_blk @ w_orig["w3"].astype(np.float32)).astype(np.float32)
        w["w1"] = (w1_cat * ACT_ALPHA).astype(np.float32)
        w["w23"] = (w23 * ACT_OUT_SCALE).astype(np.float32)
    elif c == 512:
        # 4-Conv fused split_ffn: A(512,512), Q0(8,64,256), Q2(8,256,64), W3(512,512)
        A = np.concatenate([a.astype(np.float32) for a in w_orig["split_a"]], axis=1)  # (512, 512)
        Q0 = np.stack([q.astype(np.float32) * ACT_ALPHA for q in w_orig["split_q0"]], axis=0)  # (8, 64, 256)
        Q2 = np.stack([q.astype(np.float32) * ACT_OUT_SCALE for q in w_orig["split_q2"]], axis=0)  # (8, 256, 64)
        W3 = w_orig["w3"].astype(np.float32).copy()  # (512, 512)

        if do_cle:
            # Exact lossless CLE Pair A <-> Q0 (per channel g*64 + ch)
            for g in range(8):
                for ch in range(64):
                    col = g * 64 + ch
                    r_a = float(np.max(np.abs(A[:, col])))
                    r_q = float(np.max(np.abs(Q0[g, ch, :])))
                    if r_a > 1e-6 and r_q > 1e-6:
                        s = float(np.clip(math.sqrt(r_q / r_a), 0.25, 4.0))
                        A[:, col] *= s
                        Q0[g, ch, :] /= s
            # Exact lossless CLE Pair Q2 <-> W3 (per channel g*64 + ch)
            for g in range(8):
                for ch in range(64):
                    col = g * 64 + ch
                    r_q = float(np.max(np.abs(Q2[g, :, ch])))
                    r_w = float(np.max(np.abs(W3[col, :])))
                    if r_q > 1e-6 and r_w > 1e-6:
                        s = float(np.clip(math.sqrt(r_w / r_q), 0.25, 4.0))
                        Q2[g, :, ch] *= s
                        W3[col, :] /= s
        w["sa"] = A
        w["sq0"] = Q0
        w["sq2"] = Q2
        w["w3"] = W3
    else:
        raise ValueError(c)

    # 2. Split QKV (C, heads, 3, 32) -> Wq, Wk, Wv (C, C) + CLE on Wv <-> Wproj
    qkv = w_orig["qkv"].astype(np.float32).reshape(c, heads, 3, 32)
    wq = qkv[:, :, 0, :].reshape(c, c).copy()
    wk = qkv[:, :, 1, :].reshape(c, c).copy()
    wv = qkv[:, :, 2, :].reshape(c, c).copy()
    wproj = w_orig["projection"].astype(np.float32).copy()

    if do_cle:
        for ch in range(c):
            r_v = float(np.max(np.abs(wv[:, ch])))
            r_p = float(np.max(np.abs(wproj[ch, :])))
            if r_v > 1e-6 and r_p > 1e-6:
                s = float(np.clip(math.sqrt(r_p / r_v), 0.25, 4.0))
                wv[:, ch] *= s
                wproj[ch, :] /= s

    w["wq"] = wq
    w["wk"] = wk
    w["wv"] = wv
    w["wproj"] = wproj
    temp = w_orig["temperature"].astype(np.float32).copy()
    if c == 1024:
        temp = temp * np.float32(math.sqrt(32.0))
    w["temp"] = temp
    if "prior" in w_orig:
        w["prior"] = w_orig["prior"].astype(np.float32).copy()
    return w


def run_front_fp32(x0, g, ws):
    """Exact FP32 front end (b00 -> pool0 -> b01 -> b02 -> pool1 -> down0) matching our CPU engine."""
    def act_cubic(v):
        b = np.clip(v, -4.0, 4.0)
        p = (-0.055908203125 * np.abs(b) + 0.447265625) * b + 0.89453125
        return (v * p).astype(np.float32)

    def blk32(x, w, phase):
        h_px, w_px, _ = x.shape
        y = act_cubic(x @ w["w1"]) @ w["w2"] + x * w["ffn_scale"]
        qkv = (y @ w["qkv"]).reshape(h_px, w_px, 1, 3, 32)
        q, k, v = qkv[..., 0, :], qkv[..., 1, :], qkv[..., 2, :]
        q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-6) * w["temperature"].reshape(1, 1, 1, 1)
        k = k / np.maximum(np.linalg.norm(k, axis=-1, keepdims=True), 1e-6)
        sp = SimpleNamespace(channels=32, height=h_px, width=w_px, phase=phase)
        q, k, v = [window_pack(z, sp).transpose(0, 2, 1, 3) for z in (q, k, v)]
        sc = q @ k.swapaxes(-1, -2) + w["prior"]
        e = np.exp(sc - sc.max(-1, keepdims=True))
        att = (e / e.sum(-1, keepdims=True)) @ v
        att = window_unpack(att.transpose(0, 2, 1, 3).reshape(-1, 64, 32), sp)
        return (att @ w["projection"] + y * w["attn_scale"]).astype(np.float32)

    def pool2(x):
        hh, ww = x.shape[0] // 2, x.shape[1] // 2
        return (0.25 * (
            x[0 : 2 * hh : 2, 0 : 2 * ww : 2]
            + x[0 : 2 * hh : 2, 1 : 2 * ww : 2]
            + x[1 : 2 * hh : 2, 0 : 2 * ww : 2]
            + x[1 : 2 * hh : 2, 1 : 2 * ww : 2]
        )).astype(np.float32)

    adapter = blk32(x0, ws[0], 0)
    st = pool2(adapter)
    st = blk32(st, ws[1], 0)
    skip0 = blk32(st, ws[2], 1)
    down0 = (pool2(skip0) @ ws["down0"]).astype(np.float32)
    return adapter, skip0, down0


def run_back_fp32(b27_out, skip0, adapter, proxy, ws):
    """Exact FP32 back end (up28 -> merge -> b28 -> b29 -> merge30 -> b30 -> head -> compose)."""
    def act_cubic(v):
        b = np.clip(v, -4.0, 4.0)
        p = (-0.055908203125 * np.abs(b) + 0.447265625) * b + 0.89453125
        return (v * p).astype(np.float32)

    def blk32(x, w, phase):
        h_px, w_px, _ = x.shape
        y = act_cubic(x @ w["w1"]) @ w["w2"] + x * w["ffn_scale"]
        qkv = (y @ w["qkv"]).reshape(h_px, w_px, 1, 3, 32)
        q, k, v = qkv[..., 0, :], qkv[..., 1, :], qkv[..., 2, :]
        q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-6) * w["temperature"].reshape(1, 1, 1, 1)
        k = k / np.maximum(np.linalg.norm(k, axis=-1, keepdims=True), 1e-6)
        sp = SimpleNamespace(channels=32, height=h_px, width=w_px, phase=phase)
        q, k, v = [window_pack(z, sp).transpose(0, 2, 1, 3) for z in (q, k, v)]
        sc = q @ k.swapaxes(-1, -2) + w["prior"]
        e = np.exp(sc - sc.max(-1, keepdims=True))
        att = (e / e.sum(-1, keepdims=True)) @ v
        att = window_unpack(att.transpose(0, 2, 1, 3).reshape(-1, 64, 32), sp)
        return (att @ w["projection"] + y * w["attn_scale"]).astype(np.float32)

    def merge(low, skip, sc, isc=None):
        h_s, w_s = skip.shape[:2]
        up = np.repeat(np.repeat(low, 2, 0), 2, 1)[:h_s, :w_s]
        if isc is not None:
            up = up * isc
        return (skip * sc + up).astype(np.float32)

    wu28, scu28 = ws["up28"]
    st = merge(b27_out @ wu28, skip0, scu28)
    st = blk32(st, ws[28], 2)
    st = blk32(st, ws[29], 3)
    sc_ad, sc_in = ws["up30"]
    st = merge(st, adapter, sc_ad, sc_in)
    st = blk32(st, ws[30], 1)
    head = (st @ ws["head"]).astype(np.float32)
    _, disp = o.compose(proxy, head)
    return np.clip(disp * 255.0, 0.0, 255.0), head


def trace_core_b03_b27(down0_in: np.ndarray, fused_ws: dict, ws_raw: dict, lvls: list[tuple[int, int]], ranges: dict):
    """Run exact fused+CLE FP32 forward pass of b03..b27 and update min/max activation ranges."""
    def rec(name: str, arr: np.ndarray):
        lo, hi = float(arr.min()), float(arr.max())
        if name not in ranges:
            ranges[name] = [lo, hi]
        else:
            ranges[name][0] = min(ranges[name][0], lo)
            ranges[name][1] = max(ranges[name][1], hi)
        return arr

    def sig_mul(prefix: str, x: np.ndarray):
        sg = (1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))).astype(np.float32)
        rec(f"{prefix}_sig", sg)
        return rec(f"{prefix}_sw", (x * sg).astype(np.float32))

    def run_blk(b: int, x: np.ndarray, c: int, phase: int):
        nm = f"b{b:02d}"
        w = fused_ws[b]
        fskip = rec(f"{nm}_fskip", (x * w["ffn_scale"]).astype(np.float32))
        if c == 1024:
            h1 = rec(f"{nm}_w1_c", (x @ w["w1"]).astype(np.float32))
            ha = sig_mul(f"{nm}_act", h1)
            h2 = rec(f"{nm}_w2_c", (ha @ w["w2"]).astype(np.float32))
        elif c in (64, 128, 256):
            h1 = rec(f"{nm}_w1_c", (x @ w["w1"]).astype(np.float32))
            ha = sig_mul(f"{nm}_act", h1)
            h2 = rec(f"{nm}_w23_c", (ha @ w["w23"]).astype(np.float32))
        elif c == 512:
            a0 = rec(f"{nm}_sa_c", (x @ w["sa"]).astype(np.float32))
            a0_g = a0.reshape(*a0.shape[:-1], 8, 64)
            q0 = np.concatenate([a0_g[..., g, :] @ w["sq0"][g] for g in range(8)], axis=-1).astype(np.float32)
            rec(f"{nm}_sq0_c", q0)
            qa = sig_mul(f"{nm}_act", q0)
            qa_g = qa.reshape(*qa.shape[:-1], 8, 256)
            q2 = np.concatenate([qa_g[..., g, :] @ w["sq2"][g] for g in range(8)], axis=-1).astype(np.float32)
            rec(f"{nm}_sq2_c", q2)
            h2 = rec(f"{nm}_w3_c", (q2 @ w["w3"]).astype(np.float32))
        y = rec(f"{nm}_fadd", (h2 + fskip).astype(np.float32))

        askip = rec(f"{nm}_askip", (y * w["attn_scale"]).astype(np.float32))
        q_all = rec(f"{nm}_q_c", (y @ w["wq"]).astype(np.float32))
        k_all = rec(f"{nm}_k_c", (y @ w["wk"]).astype(np.float32))
        v_all = rec(f"{nm}_v_c", (y @ w["wv"]).astype(np.float32))

        h_px, w_px, _ = y.shape
        heads = c // 32
        if c == 1024:
            tok = h_px * w_px
            qt = q_all.reshape(1, tok, heads, 32).transpose(0, 2, 1, 3)
            kt = k_all.reshape(1, tok, heads, 32).transpose(0, 2, 1, 3)
            vt = v_all.reshape(1, tok, heads, 32).transpose(0, 2, 1, 3)
            qn = rec(f"{nm}_qn", (qt / np.maximum(np.linalg.norm(qt, axis=-1, keepdims=True), 1e-6)).astype(np.float32))
            qs = rec(f"{nm}_qs", (qn * w["temp"].reshape(1, heads, 1, 1)).astype(np.float32))
            kn = rec(f"{nm}_kn", (kt / np.maximum(np.linalg.norm(kt, axis=-1, keepdims=True), 1e-6)).astype(np.float32))
            sc = rec(f"{nm}_sc", (qs @ kn.swapaxes(-1, -2)).astype(np.float32))
            e = np.exp(sc - sc.max(-1, keepdims=True))
            pr = rec(f"{nm}_pr", (e / e.sum(-1, keepdims=True)).astype(np.float32))
            at = rec(f"{nm}_at", (pr @ vt).astype(np.float32))
            atr = at.transpose(0, 2, 1, 3).reshape(h_px, w_px, c)
        else:
            sp = SimpleNamespace(channels=32, height=h_px, width=w_px, phase=phase)
            head_outs = []
            for hi in range(heads):
                qh = q_all[..., hi * 32 : (hi + 1) * 32]
                kh = k_all[..., hi * 32 : (hi + 1) * 32]
                vh = v_all[..., hi * 32 : (hi + 1) * 32]
                qn = rec(f"{nm}_qn{hi}", (qh / np.maximum(np.linalg.norm(qh, axis=-1, keepdims=True), 1e-6)).astype(np.float32))
                qs = rec(f"{nm}_qsc{hi}", (qn * w["temp"][hi]).astype(np.float32))
                kn = rec(f"{nm}_kn{hi}", (kh / np.maximum(np.linalg.norm(kh, axis=-1, keepdims=True), 1e-6)).astype(np.float32))
                qw = window_pack(qs, sp)
                kw = window_pack(kn, sp)
                vw = window_pack(vh, sp)
                sc = rec(f"{nm}_sc{hi}", (qw @ kw.swapaxes(-1, -2)).astype(np.float32))
                lg = rec(f"{nm}_lg{hi}", (sc + w["prior"][hi]).astype(np.float32))
                e = np.exp(lg - lg.max(-1, keepdims=True))
                pr = rec(f"{nm}_pr{hi}", (e / e.sum(-1, keepdims=True)).astype(np.float32))
                at = rec(f"{nm}_at{hi}", (pr @ vw).astype(np.float32))
                head_outs.append(window_unpack(at, sp))
            atr = rec(f"{nm}_hcat", np.concatenate(head_outs, axis=-1).astype(np.float32))

        proj = rec(f"{nm}_proj_c", (atr @ w["wproj"]).astype(np.float32))
        return rec(f"{nm}_end", (proj + askip).astype(np.float32))

    def pool2_pad(nm: str, x: np.ndarray, oh: int, ow: int):
        hh, ww = x.shape[0] // 2, x.shape[1] // 2
        p = (0.25 * (
            x[0 : 2 * hh : 2, 0 : 2 * ww : 2]
            + x[0 : 2 * hh : 2, 1 : 2 * ww : 2]
            + x[1 : 2 * hh : 2, 0 : 2 * ww : 2]
            + x[1 : 2 * hh : 2, 1 : 2 * ww : 2]
        )).astype(np.float32)
        rec(f"{nm}_pool", p)
        if oh > hh or ow > ww:
            out = np.zeros((oh, ow, x.shape[-1]), dtype=np.float32)
            out[:hh, :ww] = p
            return out
        return p

    def merge_up(nm: str, low: np.ndarray, skip: np.ndarray, sc: np.ndarray):
        sh, sw = skip.shape[:2]
        up = np.repeat(np.repeat(low, 2, 0), 2, 1)[:sh, :sw]
        sk = rec(f"{nm}_smul", (skip * sc).astype(np.float32))
        return rec(f"{nm}_madd", (up + sk).astype(np.float32))

    st = rec("down0_in", down0_in)
    phases = [0] * 7
    skips = {}

    def blk(b, x_t, c, lvl):
        ph = phases[lvl] % 4
        phases[lvl] += 1
        return run_blk(b, x_t, c, ph)

    for lvl, f, l, c in [(1, 3, 4, 64), (2, 5, 6, 128), (3, 7, 8, 256), (4, 9, 10, 512)]:
        for b in range(f, l + 1):
            st = blk(b, st, c, lvl)
        skips[lvl] = st
        hn, wn = lvls[lvl + 1]
        pl = pool2_pad(f"pool_{lvl}", st, hn, wn)
        st = rec(f"down{lvl}_c", (pl @ ws_raw[f"down{lvl}"]).astype(np.float32))

    for b in range(11, 19):
        st = blk(b, st, 1024, 5)

    w19, sc19 = ws_raw["up19"]
    low19 = rec("up19_c", (st @ w19).astype(np.float32))
    st = merge_up("m19", low19, skips[4], sc19)
    for b in (20, 21):
        st = blk(b, st, 512, 4)

    for f, l, lvl, c in [(22, 23, 3, 256), (24, 25, 2, 128), (26, 27, 1, 64)]:
        wu, scu = ws_raw[f"up{f}"]
        low = rec(f"up{f}_c", (st @ wu).astype(np.float32))
        st = merge_up(f"m{f}", low, skips[lvl], scu)
        st = blk(f, st, c, lvl)
        st = blk(l, st, c, lvl)

    return st


class RealTeacherQNNBuilder:
    """Calibrated per-channel W8A16 QNN HTP V81 exporter for real preset-b weights."""

    def __init__(self, out_graph: Path, ranges: dict):
        self.out_graph = out_graph
        self.out_graph.mkdir(parents=True, exist_ok=True)
        (self.out_graph / "weights").mkdir(parents=True, exist_ok=True)
        self.ranges = ranges
        self.tensors: list[dict] = []
        self.nodes: list[dict] = []
        self.axis_scales: dict = {}
        self.files: dict[str, str] = {}
        self.param_count = 0
        self.mac_count = 0

    def _u16_enc(self, name: str, *, sym: bool = False, unit: bool = False, margin: float = 0.01) -> dict:
        if unit:
            return dict(bits=16, sign=0, scale=1.0 / 65535.0, zp=0)
        lo, hi = self.ranges[name]
        if sym:
            pk = max(abs(lo), abs(hi), 1e-4) * (1.0 + margin)
            return dict(bits=16, sign=0, scale=float(np.float32(pk / 32767.0)), zp=32768)
        span = max(hi - lo, 1e-4)
        lo_m = lo - span * margin
        hi_m = hi + span * margin
        lo_m = min(lo_m, 0.0)
        hi_m = max(hi_m, 0.0)
        sc = float(np.float32((hi_m - lo_m) / 65535.0))
        zp = int(np.clip(round(-lo_m / sc), 0, 65535))
        return dict(bits=16, sign=0, scale=sc, zp=zp)

    def add_tensor(self, name: str, role: int, shape, enc: dict, file_ref: str = "-") -> int:
        tid = len(self.tensors)
        self.tensors.append(dict(id=tid, name=name, role=role, shape=[int(d) for d in shape], enc=enc, file=file_ref))
        return tid

    def add_act(self, name: str, shape, *, range_key: str | None = None, copy_enc: dict | None = None,
                sym: bool = False, unit: bool = False, role: int = 0) -> int:
        enc = copy_enc if copy_enc is not None else self._u16_enc(range_key or name, sym=sym, unit=unit)
        return self.add_tensor(name, role, shape, enc, "-")

    def add_node(self, name: str, op_type: str, inputs: list[int], output_id: int, params: list | None = None) -> int:
        self.nodes.append(dict(name=name, type=op_type, inputs=inputs, outputs=[output_id], params=params or []))
        return output_id

    def add_static_u16(self, name: str, arr: np.ndarray, *, sym: bool = False) -> int:
        arr = np.asarray(arr, dtype=np.float32)
        self.param_count += int(arr.size)
        lo, hi = float(arr.min()), float(arr.max())
        if sym:
            pk = max(abs(lo), abs(hi), 1e-6)
            sc = float(np.float32(pk / 32767.0))
            zp = 32768
        else:
            lo = min(lo, 0.0)
            hi = max(hi, 0.0)
            span = max(hi - lo, 1e-6)
            sc = float(np.float32(span / 65535.0))
            zp = int(np.clip(round(-lo / sc), 0, 65535))
        q = np.clip(np.rint(arr / sc) + zp, 0, 65535).astype("<u2")
        rel = f"weights/{name}.bin"
        fpath = self.out_graph / rel
        q.tofile(fpath)
        self.files[str(fpath)] = _sha256_file(fpath)
        return self.add_tensor(name, 3, list(arr.shape), dict(bits=16, sign=0, scale=sc, zp=zp), rel)

    def add_conv1x1(self, name: str, x: int, w_2d: np.ndarray, h: int, w_sz: int, *,
                    group: int = 1, sym_out: bool = False, wbits: int = 8, role: int = 0) -> int:
        """w_2d is (cin_per_grp, cout) for group=1 or (group, cin_per_grp, cout_per_grp) for group>1."""
        if group == 1:
            cin, cout = w_2d.shape
            w4 = w_2d.reshape(1, 1, cin, cout).astype(np.float32)
        else:
            g_n, cin_g, cout_g = w_2d.shape
            assert g_n == group
            cin, cout = g_n * cin_g, g_n * cout_g
            # QNN Conv2d grouped weight layout: [kh, kw, cin/group, cout]
            w4 = np.concatenate([w_2d[i] for i in range(group)], axis=1).reshape(1, 1, cin_g, cout).astype(np.float32)

        self.param_count += int(w4.size)
        self.mac_count += int(h) * int(w_sz) * int(cout) * (int(cin) // int(group))

        w_name = f"{name}_w"
        rel_w = f"weights/{w_name}.bin"
        fpath_w = self.out_graph / rel_w
        if wbits == 8:
            mx = np.maximum(np.max(np.abs(w4), axis=(0, 1, 2)), 1e-7)
            sc = (mx / 127.0).astype(np.float32)
            codes = np.clip(np.rint(w4 / sc[None, None, None, :]), -127, 127).astype("<i1")
            codes.tofile(fpath_w)
            self.axis_scales[w_name] = {"axis": 3, "scales": [float(v) for v in sc], "offsets": [0] * cout}
            w_enc = dict(bits=8, sign=1, scale=float(sc.max()), zp=0)
        else:
            pk = max(float(np.max(np.abs(w4))), 1e-7)
            sc_s = float(np.float32(pk / 32767.0))
            codes = np.clip(np.rint(w4 / sc_s), -32767, 32767).astype("<i2")
            codes.tofile(fpath_w)
            w_enc = dict(bits=16, sign=1, scale=sc_s, zp=0)
        self.files[str(fpath_w)] = _sha256_file(fpath_w)
        w_id = self.add_tensor(w_name, 3, list(w4.shape), w_enc, rel_w)

        # Fused zero S32 bias (3-input fused Conv2d on HTP V81)
        b_name = f"{name}_b"
        rel_b = f"weights/{b_name}.bin"
        fpath_b = self.out_graph / rel_b
        np.zeros((cout,), dtype="<i4").tofile(fpath_b)
        self.files[str(fpath_b)] = _sha256_file(fpath_b)
        in_sc = self.tensors[x]["enc"]["scale"]
        if wbits == 8:
            b_scs = [float(in_sc * s) for s in self.axis_scales[w_name]["scales"]]
            self.axis_scales[b_name] = {"axis": 0, "scales": b_scs, "offsets": [0] * cout}
            b_enc = dict(bits=32, sign=1, scale=float(max(b_scs)), zp=0)
        else:
            b_enc = dict(bits=32, sign=1, scale=float(in_sc * w_enc["scale"]), zp=0)
        b_id = self.add_tensor(b_name, 3, [cout], b_enc, rel_b)

        params = [
            dict(name="stride", values=[1, 1], shape=[2], kind="tensor_u32"),
            dict(name="dilation", values=[1, 1], shape=[2], kind="tensor_u32"),
            dict(name="pad_amount", values=[0, 0, 0, 0], shape=[2, 2], kind="tensor_u32"),
            dict(name="group", value=group, kind="uint"),
        ]
        out_name = f"{name}_c"
        out_id = self.add_act(out_name, [1, h, w_sz, cout], sym=sym_out, role=role)
        return self.add_node(out_name, "Conv2d", [x, w_id, b_id], out_id, params)

    def add_sig_mul(self, prefix: str, x: int, shape) -> int:
        sg = self.add_node(f"{prefix}_sig", "Sigmoid", [x], self.add_act(f"{prefix}_sig", shape, unit=True))
        return self.add_node(f"{prefix}_sw", "ElementWiseMultiply", [x, sg], self.add_act(f"{prefix}_sw", shape))

    def add_presetb_block(self, b: int, x: int, h: int, w_sz: int, c: int, phase: int, w: dict, *,
                          max_win: int = 320, role: int = 0) -> int:
        nm = f"b{b:02d}"
        # 1. FFN
        fsc = self.add_static_u16(f"{nm}_fsc", w["ffn_scale"].reshape(1, 1, 1, c))
        fskip = self.add_node(f"{nm}_fskip", "ElementWiseMultiply", [x, fsc], self.add_act(f"{nm}_fskip", [1, h, w_sz, c]))
        if c == 1024:
            h1 = self.add_conv1x1(f"{nm}_w1", x, w["w1"], h, w_sz)
            ha = self.add_sig_mul(f"{nm}_act", h1, [1, h, w_sz, 4096])
            h2 = self.add_conv1x1(f"{nm}_w2", ha, w["w2"], h, w_sz)
        elif c in (64, 128, 256):
            h1 = self.add_conv1x1(f"{nm}_w1", x, w["w1"], h, w_sz)
            ha = self.add_sig_mul(f"{nm}_act", h1, [1, h, w_sz, 4 * c])
            h2 = self.add_conv1x1(f"{nm}_w23", ha, w["w23"], h, w_sz)
        elif c == 512:
            a0 = self.add_conv1x1(f"{nm}_sa", x, w["sa"], h, w_sz)
            q0 = self.add_conv1x1(f"{nm}_sq0", a0, w["sq0"], h, w_sz, group=8)
            qa = self.add_sig_mul(f"{nm}_act", q0, [1, h, w_sz, 2048])
            q2 = self.add_conv1x1(f"{nm}_sq2", qa, w["sq2"], h, w_sz, group=8)
            h2 = self.add_conv1x1(f"{nm}_w3", q2, w["w3"], h, w_sz)
        y = self.add_node(f"{nm}_fadd", "ElementWiseAdd", [h2, fskip], self.add_act(f"{nm}_fadd", [1, h, w_sz, c]))

        # 2. Attention
        asc = self.add_static_u16(f"{nm}_asc", w["attn_scale"].reshape(1, 1, 1, c))
        askip = self.add_node(f"{nm}_askip", "ElementWiseMultiply", [y, asc], self.add_act(f"{nm}_askip", [1, h, w_sz, c]))
        q_all = self.add_conv1x1(f"{nm}_q", y, w["wq"], h, w_sz)
        k_all = self.add_conv1x1(f"{nm}_k", y, w["wk"], h, w_sz)
        # V goes directly into MatMul(Prob, V) -> MUST be sym=True (zp=32768) for HTP V81 U16 MatMul!
        v_all = self.add_conv1x1(f"{nm}_v", y, w["wv"], h, w_sz, sym_out=True)

        heads = c // 32
        perm = [dict(name="perm", values=[0, 2, 1, 3], shape=[4], kind="tensor_u32")]
        if c == 1024:
            n_tok = h * w_sz
            def to_tok(tid, tag):
                enc = self.tensors[tid]["enc"]
                r = self.add_node(f"{nm}_{tag}r", "Reshape", [tid], self.add_act(f"{nm}_{tag}r", [1, n_tok, heads, 32], copy_enc=enc))
                return self.add_node(f"{nm}_{tag}t", "Transpose", [r], self.add_act(f"{nm}_{tag}t", [1, heads, n_tok, 32], copy_enc=enc), perm)
            qt, kt, vt = to_tok(q_all, "q"), to_tok(k_all, "k"), to_tok(v_all, "v")
            qn = self.add_node(f"{nm}_qn", "L2Norm", [qt], self.add_act(f"{nm}_qn", [1, heads, n_tok, 32], sym=True),
                               [dict(name="axis", value=3, kind="uint"), dict(name="epsilon", value=1e-6, kind="float")])
            tmp = self.add_static_u16(f"{nm}_tmp", w["temp"].reshape(1, heads, 1, 1))
            qs = self.add_node(f"{nm}_qs", "ElementWiseMultiply", [qn, tmp], self.add_act(f"{nm}_qs", [1, heads, n_tok, 32], sym=True))
            kn = self.add_node(f"{nm}_kn", "L2Norm", [kt], self.add_act(f"{nm}_kn", [1, heads, n_tok, 32], sym=True),
                               [dict(name="axis", value=3, kind="uint"), dict(name="epsilon", value=1e-6, kind="float")])
            self.mac_count += 2 * heads * n_tok * n_tok * 32
            sc = self.add_node(f"{nm}_sc", "MatMul", [qs, kn], self.add_act(f"{nm}_sc", [1, heads, n_tok, n_tok]),
                               [dict(name="transpose_in1", value=True, kind="bool")])
            pr = self.add_node(f"{nm}_pr", "Softmax", [sc], self.add_act(f"{nm}_pr", [1, heads, n_tok, n_tok], unit=True),
                               [dict(name="axis", value=3, kind="uint"), dict(name="beta", value=1.0, kind="float")])
            at = self.add_node(f"{nm}_at", "MatMul", [pr, vt], self.add_act(f"{nm}_at", [1, heads, n_tok, 32]))
            att = self.add_node(f"{nm}_att", "Transpose", [at], self.add_act(f"{nm}_att", [1, n_tok, heads, 32], copy_enc=self.tensors[at]["enc"]), perm)
            atr = self.add_node(f"{nm}_atr", "Reshape", [att], self.add_act(f"{nm}_atr", [1, h, w_sz, c], copy_enc=self.tensors[at]["enc"]))
        else:
            sx, sy = PHASES[phase]
            nh, nw = (h + sy + 7) // 8, (w_sz + sx + 7) // 8
            hp, wp = nh * 8, nw * 8
            pad_b, pad_r = hp - h - sy, wp - w_sz - sx
            need_pad = (sy > 0 or pad_b > 0 or sx > 0 or pad_r > 0)
            head_outs = []
            for hi in range(heads):
                rg = [dict(name="ranges", shape=[4, 3], values=[0, 1, 1, 0, h, 1, 0, w_sz, 1, hi * 32, (hi + 1) * 32, 1], kind="tensor_i32")]
                qh_s = self.add_node(f"{nm}_qs{hi}", "StridedSlice", [q_all], self.add_act(f"{nm}_qs{hi}", [1, h, w_sz, 32], copy_enc=self.tensors[q_all]["enc"]), rg)
                kh_s = self.add_node(f"{nm}_ks{hi}", "StridedSlice", [k_all], self.add_act(f"{nm}_ks{hi}", [1, h, w_sz, 32], copy_enc=self.tensors[k_all]["enc"]), rg)
                vh_s = self.add_node(f"{nm}_vs{hi}", "StridedSlice", [v_all], self.add_act(f"{nm}_vs{hi}", [1, h, w_sz, 32], copy_enc=self.tensors[v_all]["enc"]), rg)

                qn_s = self.add_node(f"{nm}_qn{hi}", "L2Norm", [qh_s], self.add_act(f"{nm}_qn{hi}", [1, h, w_sz, 32], sym=True),
                                     [dict(name="axis", value=3, kind="uint"), dict(name="epsilon", value=1e-6, kind="float")])
                tmp = self.add_static_u16(f"{nm}_tmp{hi}", np.array([[[[w["temp"][hi]]]]], dtype=np.float32))
                qsc_s = self.add_node(f"{nm}_qsc{hi}", "ElementWiseMultiply", [qn_s, tmp], self.add_act(f"{nm}_qsc{hi}", [1, h, w_sz, 32], sym=True))
                kn_s = self.add_node(f"{nm}_kn{hi}", "L2Norm", [kh_s], self.add_act(f"{nm}_kn{hi}", [1, h, w_sz, 32], sym=True),
                                     [dict(name="axis", value=3, kind="uint"), dict(name="epsilon", value=1e-6, kind="float")])

                def pad_t(tid, tag):
                    if not need_pad:
                        return tid
                    return self.add_node(
                        f"{nm}_{tag}pad", "Pad", [tid],
                        self.add_act(f"{nm}_{tag}pad", [1, hp, wp, 32], copy_enc=self.tensors[tid]["enc"]),
                        [dict(name="scheme", value=0, kind="uint"),
                         dict(name="pad_amount", shape=[4, 2], values=[0, 0, sy, pad_b, sx, pad_r, 0, 0], kind="tensor_u32"),
                         dict(name="pad_constant_value", value=0.0, kind="float")],
                    )

                qp, kp, vp = pad_t(qsc_s, f"q{hi}"), pad_t(kn_s, f"k{hi}"), pad_t(vh_s, f"v{hi}")
                pb = self.add_static_u16(f"{nm}_pb{hi}", w["prior"][hi].reshape(1, 1, 64, 64))

                nh_chunk = max(1, max_win // nw)
                strips = [(0, nh)] if nh_chunk >= nh else [(r0, min(nh, r0 + nh_chunk)) for r0 in range(0, nh, nh_chunk)]
                strip_outs = []
                for si, (r0, r1) in enumerate(strips):
                    cur_nh = r1 - r0
                    cur_hp = cur_nh * 8
                    cur_nwin = cur_nh * nw
                    stag = f"h{hi}s{si}_" if len(strips) > 1 else f"h{hi}_"
                    if len(strips) > 1:
                        srg = [dict(name="ranges", shape=[4, 3], values=[0, 1, 1, r0 * 8, r1 * 8, 1, 0, wp, 1, 0, 32, 1], kind="tensor_i32")]
                        q_in = self.add_node(f"{nm}_{stag}qs", "StridedSlice", [qp], self.add_act(f"{nm}_{stag}qs", [1, cur_hp, wp, 32], copy_enc=self.tensors[qp]["enc"]), srg)
                        k_in = self.add_node(f"{nm}_{stag}ks", "StridedSlice", [kp], self.add_act(f"{nm}_{stag}ks", [1, cur_hp, wp, 32], copy_enc=self.tensors[kp]["enc"]), srg)
                        v_in = self.add_node(f"{nm}_{stag}vs", "StridedSlice", [vp], self.add_act(f"{nm}_{stag}vs", [1, cur_hp, wp, 32], copy_enc=self.tensors[vp]["enc"]), srg)
                    else:
                        q_in, k_in, v_in = qp, kp, vp

                    def pk(tid, tag):
                        enc = self.tensors[tid]["enc"]
                        r1_n = self.add_node(f"{nm}_{stag}{tag}r1", "Reshape", [tid], self.add_act(f"{nm}_{stag}{tag}r1", [cur_nh, 8, nw, 256], copy_enc=enc))
                        t1_n = self.add_node(f"{nm}_{stag}{tag}t1", "Transpose", [r1_n], self.add_act(f"{nm}_{stag}{tag}t1", [cur_nh, nw, 8, 256], copy_enc=enc), perm)
                        return self.add_node(f"{nm}_{stag}{tag}r2", "Reshape", [t1_n], self.add_act(f"{nm}_{stag}{tag}r2", [1, cur_nwin, 64, 32], copy_enc=enc))

                    qw, kw, vw = pk(q_in, "q"), pk(k_in, "k"), pk(v_in, "v")
                    self.mac_count += 2 * cur_nwin * 64 * 64 * 32
                    sc = self.add_node(f"{nm}_{stag}sc", "MatMul", [qw, kw], self.add_act(f"{nm}_{stag}sc", [1, cur_nwin, 64, 64], range_key=f"{nm}_sc{hi}"),
                                       [dict(name="transpose_in1", value=True, kind="bool")])
                    lg = self.add_node(f"{nm}_{stag}lg", "ElementWiseAdd", [sc, pb], self.add_act(f"{nm}_{stag}lg", [1, cur_nwin, 64, 64], range_key=f"{nm}_lg{hi}"))
                    pr = self.add_node(f"{nm}_{stag}pr", "Softmax", [lg], self.add_act(f"{nm}_{stag}pr", [1, cur_nwin, 64, 64], unit=True),
                                       [dict(name="axis", value=3, kind="uint"), dict(name="beta", value=1.0, kind="float")])
                    at = self.add_node(f"{nm}_{stag}at", "MatMul", [pr, vw], self.add_act(f"{nm}_{stag}at", [1, cur_nwin, 64, 32], range_key=f"{nm}_at{hi}"))
                    enc_a = self.tensors[at]["enc"]
                    u1 = self.add_node(f"{nm}_{stag}u1", "Reshape", [at], self.add_act(f"{nm}_{stag}u1", [cur_nh, nw, 8, 256], copy_enc=enc_a))
                    u2 = self.add_node(f"{nm}_{stag}u2", "Transpose", [u1], self.add_act(f"{nm}_{stag}u2", [cur_nh, 8, nw, 256], copy_enc=enc_a), perm)
                    strip_outs.append(self.add_node(f"{nm}_{stag}u3", "Reshape", [u2], self.add_act(f"{nm}_{stag}u3", [1, cur_hp, wp, 32], copy_enc=enc_a)))

                u3 = strip_outs[0] if len(strip_outs) == 1 else self.add_node(
                    f"{nm}_scat{hi}", "Concat", strip_outs,
                    self.add_act(f"{nm}_scat{hi}", [1, hp, wp, 32], copy_enc=self.tensors[strip_outs[0]]["enc"]),
                    [dict(name="axis", value=1, kind="uint")],
                )
                if need_pad:
                    u3 = self.add_node(
                        f"{nm}_uc{hi}", "StridedSlice", [u3],
                        self.add_act(f"{nm}_uc{hi}", [1, h, w_sz, 32], copy_enc=self.tensors[u3]["enc"]),
                        [dict(name="ranges", shape=[4, 3], values=[0, 1, 1, sy, sy + h, 1, sx, sx + w_sz, 1, 0, 32, 1], kind="tensor_i32")],
                    )
                head_outs.append(u3)

            atr = self.add_node(f"{nm}_hcat", "Concat", head_outs, self.add_act(f"{nm}_hcat", [1, h, w_sz, c]),
                                [dict(name="axis", value=3, kind="uint")])

        proj = self.add_conv1x1(f"{nm}_proj", atr, w["wproj"], h, w_sz)
        return self.add_node(f"{nm}_end", "ElementWiseAdd", [proj, askip], self.add_act(f"{nm}_end", [1, h, w_sz, c], role=role))

    def add_pool2_pad(self, nm: str, x: int, h: int, w_sz: int, c: int, oh: int, ow: int) -> int:
        hh, ww = h // 2, w_sz // 2
        p = self.add_node(
            f"{nm}_pool", "PoolAvg2d", [x], self.add_act(f"{nm}_pool", [1, hh, ww, c]),
            [dict(name="filter_size", shape=[2], values=[2, 2], kind="tensor_u32"),
             dict(name="stride", shape=[2], values=[2, 2], kind="tensor_u32"),
             dict(name="pad_amount", shape=[2, 2], values=[0, 0, 0, 0], kind="tensor_u32"),
             dict(name="count_pad_for_edges", value=False, kind="bool")],
        )
        if oh > hh or ow > ww:
            p = self.add_node(
                f"{nm}_ppad", "Pad", [p], self.add_act(f"{nm}_ppad", [1, oh, ow, c], copy_enc=self.tensors[p]["enc"]),
                [dict(name="scheme", value=0, kind="uint"),
                 dict(name="pad_amount", shape=[4, 2], values=[0, 0, 0, oh - hh, 0, ow - ww, 0, 0], kind="tensor_u32"),
                 dict(name="pad_constant_value", value=0.0, kind="float")],
            )
        return p

    def add_merge_up(self, nm: str, low: int, skip: int, lh: int, lw: int, sh: int, sw: int, c: int, sc_arr: np.ndarray) -> int:
        uh, uw = lh * 2, lw * 2
        up = self.add_node(
            f"{nm}_up", "ResizeNearestNeighbor", [low],
            self.add_act(f"{nm}_up", [1, uh, uw, c], copy_enc=self.tensors[low]["enc"]),
            [dict(name="align_corners", value=False, kind="bool"),
             dict(name="half_pixel_centers", value=False, kind="bool")],
        )
        if uh > sh or uw > sw:
            up = self.add_node(
                f"{nm}_ucrop", "StridedSlice", [up],
                self.add_act(f"{nm}_ucrop", [1, sh, sw, c], copy_enc=self.tensors[up]["enc"]),
                [dict(name="ranges", shape=[4, 3], values=[0, 1, 1, 0, sh, 1, 0, sw, 1, 0, c, 1], kind="tensor_i32")],
            )
        sc = self.add_static_u16(f"{nm}_msc", sc_arr.reshape(1, 1, 1, c))
        sk = self.add_node(f"{nm}_smul", "ElementWiseMultiply", [skip, sc], self.add_act(f"{nm}_smul", [1, sh, sw, c]))
        return self.add_node(f"{nm}_madd", "ElementWiseAdd", [up, sk], self.add_act(f"{nm}_madd", [1, sh, sw, c]))

    def save(self):
        lines = []
        for t in self.tensors:
            e = t["enc"]
            lines.append(" ".join(map(str, [
                t["name"], t["role"], e["bits"], e["sign"], f"{e['scale']:.9g}", e["zp"],
                len(t["shape"]), *t["shape"], t["file"],
            ])))
        (self.out_graph / "tensors.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (self.out_graph / "graph.json").write_text(json.dumps(self.nodes, indent=2), encoding="utf-8")
        (self.out_graph / "axis_scales.json").write_text(json.dumps(self.axis_scales, indent=2), encoding="utf-8")


def write_cpu_weight_pack(path: Path, ws: dict, in_enc: dict, out_enc: dict):
    """Write flat FP32 weight pack for native 16-core Oryon NEON FP16 front/back engine."""
    with path.open("wb") as f:
        f.write(b"NRHYB001")
        # Quantization parameters for down0_in (CPU -> Hexagon) and b27_end (Hexagon -> CPU)
        f.write(struct.pack("<fi", float(in_enc["scale"]), int(in_enc["zp"])))
        f.write(struct.pack("<fi", float(out_enc["scale"]), int(out_enc["zp"])))

        def put(arr):
            a = np.ascontiguousarray(arr, dtype="<f4")
            f.write(a.tobytes())

        put(ws["lift"])  # (16, 32)
        for b in (0, 1, 2, 28, 29, 30):
            wb = ws[b]
            put(wb["w1"])          # (32, 128)
            put(wb["w2"])          # (128, 32)
            put(wb["ffn_scale"])   # (32,)
            put(wb["qkv"])         # (32, 96)
            put(wb["prior"][0])    # (64, 64)
            put(wb["temperature"]) # (1,)
            put(wb["projection"])  # (32, 32)
            put(wb["attn_scale"])  # (32,)
        put(ws["down0"])       # (32, 64)
        put(ws["up28"][0])     # (64, 32)
        put(ws["up28"][1])     # (32,) transition scale for skip0
        put(ws["up30"][0])     # (32,) adapter_scale
        put(ws["up30"][1])     # (32,) input_scale
        put(ws["head"])        # (32, 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--no-cle", action="store_true")
    args = ap.parse_args()

    out_dir = args.out.resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Decoding all 77 authentic preset-b tensors (manifest SHA-256 verified)...", flush=True)
    ws_raw = fid.decode_all_presetb_weights()
    geom = geometry(640, 360)
    lvls = [(h, w) for (w, h) in geom["levels"]]

    print(f"[2/4] Applying lossless algebraic fusions + CLE (cle={not args.no_cle}) to b03..b27...", flush=True)
    fused_ws = {}
    for lvl, f, l, c in [(1, 3, 4, 64), (2, 5, 6, 128), (3, 7, 8, 256), (4, 9, 10, 512)]:
        for b in range(f, l + 1):
            fused_ws[b] = fuse_and_cle_block_weights(ws_raw[b], c, do_cle=not args.no_cle)
    for b in range(11, 19):
        fused_ws[b] = fuse_and_cle_block_weights(ws_raw[b], 1024, do_cle=not args.no_cle)
    for b in (20, 21):
        fused_ws[b] = fuse_and_cle_block_weights(ws_raw[b], 512, do_cle=not args.no_cle)
    for f, l, lvl, c in [(22, 23, 3, 256), (24, 25, 2, 128), (26, 27, 1, 64)]:
        fused_ws[f] = fuse_and_cle_block_weights(ws_raw[f], c, do_cle=not args.no_cle)
        fused_ws[l] = fuse_and_cle_block_weights(ws_raw[l], c, do_cle=not args.no_cle)

    print("[3/4] Running multi-frame real activation calibration across Returnal + external scenes...", flush=True)
    cal_frames = collect_calibration_frames()
    ranges: dict[str, list[float]] = {}
    for name, src in cal_frames:
        proxy, x0, g = fid.prepare_640x360(src, ws_raw)
        adapter, skip0, down0 = run_front_fp32(x0, g, ws_raw)
        b27_out = trace_core_b03_b27(down0, fused_ws, ws_raw, lvls, ranges)
        disp, _ = run_back_fp32(b27_out, skip0, adapter, proxy, ws_raw)
        print(f"  Calibrated {name:26s} | down0=[{down0.min():.2f}, {down0.max():.2f}] | b27=[{b27_out.min():.2f}, {b27_out.max():.2f}] | rgb_mean={disp.mean():.1f}", flush=True)

    print("[4/4] Exporting calibrated per-channel W8A16 QNN HTP V81 graph + CPU weight pack...", flush=True)
    graph_dir = out_dir / "graph"
    qb = RealTeacherQNNBuilder(graph_dir, ranges)
    h1, w1 = lvls[1]  # 96, 160
    st = qb.add_act("down0_in", [1, h1, w1, 64], role=1)
    in_enc = qb.tensors[st]["enc"]

    phases = [0] * 7
    skips = {}

    def blk(b, x_t, h, w_sz, c, lvl, role=0):
        ph = phases[lvl] % 4
        phases[lvl] += 1
        return qb.add_presetb_block(b, x_t, h, w_sz, c, ph, fused_ws[b], max_win=320, role=role)

    for lvl, f, l, c in [(1, 3, 4, 64), (2, 5, 6, 128), (3, 7, 8, 256), (4, 9, 10, 512)]:
        hl, wl = lvls[lvl]
        for b in range(f, l + 1):
            st = blk(b, st, hl, wl, c, lvl)
        skips[lvl] = st
        hn, wn = lvls[lvl + 1]
        pl = qb.add_pool2_pad(f"pool_{lvl}", st, hl, wl, c, hn, wn)
        st = qb.add_conv1x1(f"down{lvl}", pl, ws_raw[f"down{lvl}"], hn, wn, wbits=16 if c <= 128 else 8)

    hb, wb = lvls[5]
    for b in range(11, 19):
        st = blk(b, st, hb, wb, 1024, 5)

    w19, sc19 = ws_raw["up19"]
    low19 = qb.add_conv1x1("up19", st, w19, hb, wb, wbits=8)
    h4, w4 = lvls[4]
    st = qb.add_merge_up("m19", low19, skips[4], hb, wb, h4, w4, 512, sc19)
    for b in (20, 21):
        st = blk(b, st, h4, w4, 512, 4)

    for f, l, lvl, c in [(22, 23, 3, 256), (24, 25, 2, 128), (26, 27, 1, 64)]:
        hp_u, wp_u = lvls[lvl + 1]
        hs, ws_u = lvls[lvl]
        wu, scu = ws_raw[f"up{f}"]
        low = qb.add_conv1x1(f"up{f}", st, wu, hp_u, wp_u, wbits=16 if c <= 128 else 8)
        st = qb.add_merge_up(f"m{f}", low, skips[lvl], hp_u, wp_u, hs, ws_u, c, scu)
        st = blk(f, st, hs, ws_u, c, lvl)
        st = blk(l, st, hs, ws_u, c, lvl, role=(2 if l == 27 else 0))

    out_enc = qb.tensors[st]["enc"]
    qb.save()

    session = dict(
        sdk=str(SDK_DIR),
        graph=str(graph_dir),
        graph_options=dict(vtcm_mb=8, opt_level=3.0, rpc_polling_us=9999, dcvs_burst=True),
    )
    (out_dir / "session.json").write_text(json.dumps(session, indent=2), encoding="utf-8")
    meta = dict(
        params=qb.param_count,
        macs=qb.mac_count,
        gmac=qb.mac_count / 1e9,
        gop=2.0 * qb.mac_count / 1e9,
        nodes=len(qb.nodes),
        cle=not args.no_cle,
        cal_frames=[nm for nm, _ in cal_frames],
        down0_in_enc=in_enc,
        b27_end_enc=out_enc,
    )
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    write_cpu_weight_pack(out_dir / "cpu_front_back_weights.bin", ws_raw, in_enc, out_enc)
    print(f"Exported OK -> {out_dir} | {qb.param_count/1e6:.2f}M params | {meta['gop']:.2f} GOP | {len(qb.nodes)} nodes", flush=True)


if __name__ == "__main__":
    main()
