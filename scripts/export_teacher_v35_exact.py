"""V3.5 Optimized Pure-Hexagon DLSS 5 preset-b Exporter for Hexagon V81 (1-Pass Winners).

Combines all silicon-verified mathematical & architectural wins (zero regression to V2/V3/V7/V8):
  1. 100%-Exact Split-Alpha Per-Tensor SmoothQuant D_k (116.39 dB FP32 exact, 0 extra ops!):
       - Eliminates the 30x/25x/13x channel outliers in b01/b02/b03/b04/b30 by absorbing independent
         diagonal scalings D_k into W_lift, ffn_scale, attn_scale, W1/W2/Wq/Wk/Wv/Wproj, down/up/merge, head.
       - Separate alpha_w8=0.65 (W8 blocks) and alpha_vit=0.0..0.25 (W4/W8 ViT) so 4-bit ViT weights stay clean.
  2. Single-Op Native Gelu(0.61400 * x) * 2.91784 on all U8 FFN blocks:
       - +4.05 dB closer to native DLSS 5 cubic_silu than 2-op Sigmoid+Mul (52.40 vs 48.35 dB FP32!).
       - Uses 2-op Sigmoid+Mul ONLY on U16 FFN blocks (b01, b02) where U16 Sigmoid+Mul is faster on V81.
  3. Full U8 + U8-Skip (ZERO Convert ops!) across 28 of 31 blocks (b03..b30) + U8 FFN/Attn on full-res b00:
       - Only tiny 1/4-area b01 & b02 FFN remain U16 (plus optional b00 U16 skip wire for +2.4 dB!).
       - Cuts C=64 by 38%, enc32 by 18%, mid by 12%, dec32 by ~16%.
  4. Native Hexagon V81 W4 (BW_AXIS_SCALE_OFFSET bitwidth=4) with per-channel MSE-optimal clipping on
     100.7M-param C=1024 ViT (b11..b18):
       - Cuts ViT latency 1.86x (1.41 -> 0.76 ms @ 384, 1.60 -> 0.95 ms @ 640) & cuts context.bin by ~51 MB!
  5. Tight native field padding on 512x288 (512x288, -10% pixels, 46.1 dB) & 640x360 (640x360, -6.2% pixels, 48.6 dB).
  6. Exact Softmax(beta=temp) + Exact b30 W_head (32->4) distribution + symmetric exact-divisor window strips.

Produces drop-in NRHYB002 (is_pure=1) models compatible with universal_hexagon_overlay.exe with zero C++ changes!
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
import numpy as np
try:
    from scipy.special import erf
except ModuleNotFoundError as exc:
    if exc.name != "scipy":
        raise
    # DroidDeck's ARM64 converter ships a small libm kernel instead of SciPy.
    from erf_android import erf

from nrprobe.blocks import PHASES, window_pack, window_unpack
from scripts import check_teacher_hexagon_fidelity as fid
from scripts import export_teacher_presetb_hexagon as exp640
from scripts import export_teacher_tiers as tiers
from scripts import export_teacher_v3_exact as v3


def _sha256_file(path: Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


ROOT = Path(__file__).resolve().parent.parent
OUT_BASE = ROOT / "results" / "teacher_hexagon_v35"
SDK_DIR = exp640.SDK_DIR
BENCH_EXE = OUT_BASE / "teacher_v35_qnn_bench.exe"

GELU_ALPHA = 0.61400
GELU_OUT_SCALE = 2.91784


def build_mixed_act_weights(ws_raw: dict, u16_sig_blocks: set[int]) -> tuple[dict, dict[int, str]]:
    """Build exact fused+CLE weights: Sigmoid+Mul on U16 FFN blocks, single-op Gelu on all U8 FFN blocks."""
    fused = {}
    act_map: dict[int, str] = {}
    for bi in (0, 1, 2, 28, 29, 30):
        ak = "sigmul" if bi in u16_sig_blocks else "gelu"
        act_map[bi] = ak
        w = tiers.fuse_c32_block(ws_raw[bi], do_cle=True)
        if ak == "gelu":
            w["w1"] = (w["w1"] * (GELU_ALPHA / exp640.ACT_ALPHA)).astype(np.float32)
            w["w2"] = (w["w2"] * (GELU_OUT_SCALE / exp640.ACT_OUT_SCALE)).astype(np.float32)
        fused[bi] = w
    for bi, c in [
        (3, 64), (4, 64), (5, 128), (6, 128), (7, 256), (8, 256), (9, 512), (10, 512),
        *[(i, 1024) for i in range(11, 19)],
        (20, 512), (21, 512), (22, 256), (23, 256), (24, 128), (25, 128), (26, 64), (27, 64),
    ]:
        ak = "sigmul" if bi in u16_sig_blocks else "gelu"
        act_map[bi] = ak
        w = exp640.fuse_and_cle_block_weights(ws_raw[bi], c, do_cle=True)
        if ak == "gelu":
            if c == 1024:
                w["w1"] = (w["w1"] * (GELU_ALPHA / exp640.ACT_ALPHA)).astype(np.float32)
                w["w2"] = (w["w2"] * (GELU_OUT_SCALE / exp640.ACT_OUT_SCALE)).astype(np.float32)
            elif c in (64, 128, 256):
                w["w1"] = (w["w1"] * (GELU_ALPHA / exp640.ACT_ALPHA)).astype(np.float32)
                w["w23"] = (w["w23"] * (GELU_OUT_SCALE / exp640.ACT_OUT_SCALE)).astype(np.float32)
            else:
                w["sq0"] = (w["sq0"] * (GELU_ALPHA / exp640.ACT_ALPHA)).astype(np.float32)
                w["sq2"] = (w["sq2"] * (GELU_OUT_SCALE / exp640.ACT_OUT_SCALE)).astype(np.float32)
        fused[bi] = w
    return fused, act_map


def apply_act_np(x: np.ndarray, ak: str) -> np.ndarray:
    if ak == "sigmul":
        sg = (1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))).astype(np.float32)
        return (x * sg).astype(np.float32)
    return (x * 0.5 * (1.0 + erf(x / math.sqrt(2.0)))).astype(np.float32)


def trace_pass_fp32(x0: np.ndarray, ws_use: dict, fused_use: dict, act_map: dict[int, str],
                    lvls: list[tuple[int, int]], ranges: dict | None = None,
                    ch_max: dict[str, np.ndarray] | None = None, prefix: str = "") -> np.ndarray:
    """Exact FP32 forward pass of all 42 stages recording min/max ranges and/or per-channel absmax."""
    def rec(name: str, arr: np.ndarray):
        if ranges is not None:
            rk = f"{prefix}{name}"
            lo, hi = float(arr.min()), float(arr.max())
            if rk not in ranges:
                ranges[rk] = [lo, hi]
            else:
                ranges[rk][0] = min(ranges[rk][0], lo)
                ranges[rk][1] = max(ranges[rk][1], hi)
        return arr

    def rch(name: str, arr: np.ndarray):
        if ch_max is not None:
            mx = np.max(np.abs(arr), axis=tuple(range(arr.ndim - 1))).astype(np.float32)
            ch_max[name] = mx if name not in ch_max else np.maximum(ch_max[name], mx)

    phases = [0] * 7
    skips = {}

    def run_blk(b: int, x: np.ndarray, c: int, lvl: int) -> np.ndarray:
        ph = phases[lvl] % 4
        phases[lvl] += 1
        nm = f"b{b:02d}"
        w = fused_use[b]
        ak = act_map[b]
        fskip = rec(f"{nm}_fskip", (x * w["ffn_scale"]).astype(np.float32))
        if c in (32, 1024):
            h1 = rec(f"{nm}_w1_c", (x @ w["w1"]).astype(np.float32))
            if ak == "sigmul":
                sg = rec(f"{nm}_act_sig", (1.0 / (1.0 + np.exp(-np.clip(h1, -30.0, 30.0)))).astype(np.float32))
                ha = rec(f"{nm}_act_sw", (h1 * sg).astype(np.float32))
            else:
                ha = rec(f"{nm}_act_sw", apply_act_np(h1, ak))
            h2 = rec(f"{nm}_w2_c", (ha @ w["w2"]).astype(np.float32))
        elif c in (64, 128, 256):
            h1 = rec(f"{nm}_w1_c", (x @ w["w1"]).astype(np.float32))
            if ak == "sigmul":
                sg = rec(f"{nm}_act_sig", (1.0 / (1.0 + np.exp(-np.clip(h1, -30.0, 30.0)))).astype(np.float32))
                ha = rec(f"{nm}_act_sw", (h1 * sg).astype(np.float32))
            else:
                ha = rec(f"{nm}_act_sw", apply_act_np(h1, ak))
            h2 = rec(f"{nm}_w23_c", (ha @ w["w23"]).astype(np.float32))
        else:
            a0 = rec(f"{nm}_sa_c", (x @ w["sa"]).astype(np.float32))
            a0_g = a0.reshape(*a0.shape[:-1], 8, 64)
            q0 = rec(f"{nm}_sq0_c", np.concatenate([a0_g[..., g, :] @ w["sq0"][g] for g in range(8)], axis=-1).astype(np.float32))
            if ak == "sigmul":
                sg = rec(f"{nm}_act_sig", (1.0 / (1.0 + np.exp(-np.clip(q0, -30.0, 30.0)))).astype(np.float32))
                qa = rec(f"{nm}_act_sw", (q0 * sg).astype(np.float32))
            else:
                qa = rec(f"{nm}_act_sw", apply_act_np(q0, ak))
            qa_g = qa.reshape(*qa.shape[:-1], 8, 256)
            q2 = rec(f"{nm}_sq2_c", np.concatenate([qa_g[..., g, :] @ w["sq2"][g] for g in range(8)], axis=-1).astype(np.float32))
            h2 = rec(f"{nm}_w3_c", (q2 @ w["w3"]).astype(np.float32))
        y = rec(f"{nm}_fadd", (h2 + fskip).astype(np.float32))
        rch(f"{nm}_fadd", y)

        askip = rec(f"{nm}_askip", (y * w["attn_scale"]).astype(np.float32))
        q_all = rec(f"{nm}_q_c", (y @ w["wq"]).astype(np.float32))
        k_all = rec(f"{nm}_k_c", (y @ w["wk"]).astype(np.float32))
        v_all = rec(f"{nm}_v_c", (y @ w["wv"]).astype(np.float32))
        rch(f"{nm}_q_c", q_all)
        rch(f"{nm}_k_c", k_all)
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
            sp_h = SimpleNamespace(channels=32, height=h_px, width=w_px, phase=ph)
            q4 = q_all.reshape(h_px, w_px, heads, 32)
            k4 = k_all.reshape(h_px, w_px, heads, 32)
            v4 = v_all.reshape(h_px, w_px, heads, 32)
            qn4 = (q4 / np.maximum(np.linalg.norm(q4, axis=-1, keepdims=True), 1e-6)).astype(np.float32)
            kn4 = (k4 / np.maximum(np.linalg.norm(k4, axis=-1, keepdims=True), 1e-6)).astype(np.float32)
            qw = window_pack(qn4, sp_h).transpose(2, 0, 1, 3)  # (heads, n_win, 64, 32)
            kw = window_pack(kn4, sp_h).transpose(2, 0, 1, 3)
            vw = window_pack(v4, sp_h).transpose(2, 0, 1, 3)
            sc_all = (qw @ kw.swapaxes(-1, -2)).astype(np.float32)  # (heads, n_win, 64, 64)
            th_vec = w["temp"].astype(np.float32).reshape(heads, 1, 1, 1)
            lg_raw_all = (sc_all * th_vec + w["prior"][:, None, :, :]).astype(np.float32)
            lg_cos_all = (sc_all + (w["prior"] / w["temp"][:, None, None])[:, None, :, :]).astype(np.float32)
            e_all = np.exp((lg_cos_all - lg_cos_all.max(-1, keepdims=True)) * th_vec)
            pr_all = (e_all / e_all.sum(-1, keepdims=True)).astype(np.float32)
            at_all = (pr_all @ vw).astype(np.float32)  # (heads, n_win, 64, 32)
            if ranges is not None:
                for hi in range(heads):
                    rec(f"{nm}_vh{hi}", v4[:, :, hi, :])
                    rec(f"{nm}_qn{hi}", qn4[:, :, hi, :])
                    rec(f"{nm}_kn{hi}", kn4[:, :, hi, :])
                    rec(f"{nm}_sc{hi}_cos", sc_all[hi])
                    rec(f"{nm}_lg{hi}", lg_raw_all[hi])
                    rec(f"{nm}_lg{hi}_cos", lg_cos_all[hi])
                    rec(f"{nm}_pr{hi}", pr_all[hi])
                    rec(f"{nm}_at{hi}", at_all[hi])
            at_merged = at_all.transpose(1, 2, 0, 3).reshape(-1, 64, c)
            atr = window_unpack(at_merged, SimpleNamespace(channels=c, height=h_px, width=w_px, phase=ph)).astype(np.float32)
            if heads > 1:
                rec(f"{nm}_hcat", atr)
        proj = rec(f"{nm}_proj_c", (atr @ w["wproj"]).astype(np.float32))
        if b == 30:
            rec("b30_skhd_4", (askip @ ws_use["head"]).astype(np.float32))
            rec("b30_prhd_4", (proj @ ws_use["head"]).astype(np.float32))
            hw3 = (0.25 * ws_use["head"][:, :3]).astype(np.float32)
            rec("b30_skhd_3", (askip @ hw3).astype(np.float32))
            rec("b30_prhd_3", (proj @ hw3).astype(np.float32))
        end = rec(f"{nm}_end", (proj + askip).astype(np.float32))
        rch(f"{nm}_end", end)
        return end

    def pool2(nm: str, x: np.ndarray, oh: int, ow: int) -> np.ndarray:
        hh, ww = x.shape[0] // 2, x.shape[1] // 2
        p = rec(f"{nm}_pool", (0.25 * (x[0:2*hh:2, 0:2*ww:2] + x[0:2*hh:2, 1:2*ww:2] +
                                       x[1:2*hh:2, 0:2*ww:2] + x[1:2*hh:2, 1:2*ww:2])).astype(np.float32))
        if oh > hh or ow > ww:
            out = np.zeros((oh, ow, x.shape[-1]), dtype=np.float32)
            out[:hh, :ww] = p
            return out
        return p

    def merge_up(nm: str, low: np.ndarray, skip: np.ndarray, sc: np.ndarray | None, isc: np.ndarray | None = None) -> np.ndarray:
        sh, sw = skip.shape[:2]
        up = np.repeat(np.repeat(low, 2, 0), 2, 1)[:sh, :sw]
        if isc is not None:
            up = rec(f"{nm}_umul", (up * isc).astype(np.float32))
        sk = rec(f"{nm}_smul", (skip * sc).astype(np.float32)) if sc is not None else skip
        out = rec(f"{nm}_madd", (up + sk).astype(np.float32))
        rch(f"{nm}_madd", out)
        return out

    rec("b0_in", x0)
    rch("b0_in", x0)
    adapter = run_blk(0, x0, 32, 6)
    st = pool2("pool0", adapter, *lvls[0])
    for lvl, f, l, c in [(0, 1, 2, 32), (1, 3, 4, 64), (2, 5, 6, 128), (3, 7, 8, 256), (4, 9, 10, 512)]:
        for bi in range(f, l + 1):
            st = run_blk(bi, st, c, lvl)
        skips[lvl] = st
        st = rec(f"down{lvl}_c", (pool2(f"pool_{lvl}", st, *lvls[lvl + 1]) @ ws_use[f"down{lvl}"]).astype(np.float32))
        rch(f"down{lvl}_c", st)
    for bi in range(11, 19):
        st = run_blk(bi, st, 1024, 5)
    w19, sc19 = ws_use["up19"]
    st = merge_up("m19", rec("up19_c", (st @ w19).astype(np.float32)), skips[4], sc19)
    for bi in (20, 21):
        st = run_blk(bi, st, 512, 4)
    for f, l, lvl, c in [(22, 23, 3, 256), (24, 25, 2, 128), (26, 27, 1, 64), (28, 29, 0, 32)]:
        wu, scu = ws_use[f"up{f}"]
        st = merge_up(f"m{f}", rec(f"up{f}_c", (st @ wu).astype(np.float32)), skips[lvl], scu)
        st = run_blk(f, st, c, lvl)
        st = run_blk(l, st, c, lvl)
    sc_ad, sc_in = ws_use["up30"]
    st = merge_up("m30", st, adapter, sc_ad, sc_in)
    st = run_blk(30, st, 32, 6)
    head = rec("head_c", (st @ ws_use["head"]).astype(np.float32))
    rec("head_rgb025", (0.25 * head[..., :3]).astype(np.float32))
    rec("head_ch3", head[..., 3:4].astype(np.float32))
    return head


def apply_exact_smoothquant_split(ws_raw: dict, fused: dict, ch_max: dict[str, np.ndarray],
                                  alpha_w8: float = 0.65, alpha_vit: float = 0.0,
                                  smooth_input: bool = True) -> tuple[dict, dict, dict[str, np.ndarray]]:
    """100%-exact independent per-tensor diagonal SmoothQuant D_k (zero extra runtime ops!)."""
    ws_eq = {
        k: (v.copy() if isinstance(v, np.ndarray) else (v[0].copy(), v[1].copy()) if isinstance(v, tuple) else v)
        for k, v in ws_raw.items()
    }
    f_eq = {b: {k: v.copy() for k, v in w.items()} for b, w in fused.items()}

    def make_D(tname: str, consumer_ws: list[np.ndarray], alp: float) -> np.ndarray:
        if alp <= 0.0:
            return np.ones(ch_max[tname].shape, dtype=np.float32)
        a = np.maximum(ch_max[tname].astype(np.float64), 1e-4)
        w_row = np.zeros_like(a)
        for W in consumer_ws:
            w_row = np.maximum(w_row, np.max(np.abs(W), axis=1))
        w_row = np.maximum(w_row, 1e-4)
        s = (a ** alp) / (w_row ** (1.0 - alp))
        d = 1.0 / np.maximum(s, 1e-6)
        d = d / np.exp(np.mean(np.log(d)))
        return np.clip(d, 1.0 / 16.0, 16.0).astype(np.float32)

    def ffn_w_in(b: int) -> list[np.ndarray]:
        return [f_eq[b]["sa"]] if "sa" in f_eq[b] else [f_eq[b]["w1"]]

    def attn_w_in(b: int) -> list[np.ndarray]:
        return [f_eq[b]["wq"], f_eq[b]["wk"], f_eq[b]["wv"]]

    D: dict[str, np.ndarray] = {}
    D["b0_in"] = make_D("b0_in", ffn_w_in(0), alpha_w8) if smooth_input else np.ones(32, dtype=np.float32)
    D["b00_fadd"] = make_D("b00_fadd", attn_w_in(0), alpha_w8)
    D["b00_end"] = make_D("b00_end", ffn_w_in(1), alpha_w8)

    for lvl, blks, _ in [(0, [1, 2], 32), (1, [3, 4], 64), (2, [5, 6], 128), (3, [7, 8], 256), (4, [9, 10], 512)]:
        b1, b2 = blks
        D[f"b{b1:02d}_fadd"] = make_D(f"b{b1:02d}_fadd", attn_w_in(b1), alpha_w8)
        D[f"b{b1:02d}_end"] = make_D(f"b{b1:02d}_end", ffn_w_in(b2), alpha_w8)
        D[f"b{b2:02d}_fadd"] = make_D(f"b{b2:02d}_fadd", attn_w_in(b2), alpha_w8)
        D[f"b{b2:02d}_end"] = make_D(f"b{b2:02d}_end", [ws_eq[f"down{lvl}"]], alpha_w8)
        next_b = b2 + 1
        D[f"down{lvl}_c"] = make_D(f"down{lvl}_c", ffn_w_in(next_b), alpha_vit if next_b == 11 else alpha_w8)

    for bi in range(11, 19):
        D[f"b{bi:02d}_fadd"] = make_D(f"b{bi:02d}_fadd", attn_w_in(bi), alpha_vit)
        next_ws = ffn_w_in(bi + 1) if bi < 18 else [ws_eq["up19"][0]]
        D[f"b{bi:02d}_end"] = make_D(f"b{bi:02d}_end", next_ws, alpha_vit if bi < 18 else alpha_w8)

    D["m19_madd"] = make_D("m19_madd", ffn_w_in(20), alpha_w8)
    D["b20_fadd"] = make_D("b20_fadd", attn_w_in(20), alpha_w8)
    D["b20_end"] = make_D("b20_end", ffn_w_in(21), alpha_w8)
    D["b21_fadd"] = make_D("b21_fadd", attn_w_in(21), alpha_w8)
    D["b21_end"] = make_D("b21_end", [ws_eq["up22"][0]], alpha_w8)

    for f, l, next_up in [(22, 23, "up24"), (24, 25, "up26"), (26, 27, "up28"), (28, 29, None)]:
        D[f"m{f}_madd"] = make_D(f"m{f}_madd", ffn_w_in(f), alpha_w8)
        D[f"b{f:02d}_fadd"] = make_D(f"b{f:02d}_fadd", attn_w_in(f), alpha_w8)
        D[f"b{f:02d}_end"] = make_D(f"b{f:02d}_end", ffn_w_in(l), alpha_w8)
        D[f"b{l:02d}_fadd"] = make_D(f"b{l:02d}_fadd", attn_w_in(l), alpha_w8)
        if next_up is not None:
            D[f"b{l:02d}_end"] = make_D(f"b{l:02d}_end", [ws_eq[next_up][0]], alpha_w8)
        else:
            a = np.maximum(ch_max["b29_end"].astype(np.float64), 1e-4)
            d = 1.0 / (a ** alpha_w8)
            d = d / np.exp(np.mean(np.log(d)))
            D["b29_end"] = np.clip(d, 1.0 / 16.0, 16.0).astype(np.float32)

    D["m30_madd"] = make_D("m30_madd", ffn_w_in(30), alpha_w8)
    D["b30_fadd"] = make_D("b30_fadd", attn_w_in(30), alpha_w8)
    D["b30_end"] = make_D("b30_end", [ws_eq["head"]], alpha_w8)

    ws_eq["lift"] = (ws_eq["lift"] * D["b0_in"][None, :]).astype(np.float32)

    def xform_blk(b: int, d_in: np.ndarray, d_mid: np.ndarray, d_out: np.ndarray):
        w = f_eq[b]
        w["ffn_scale"] = (w["ffn_scale"] * (d_mid / d_in)).astype(np.float32)
        if "sa" in w:
            w["sa"] = (w["sa"] / d_in[:, None]).astype(np.float32)
            w["w3"] = (w["w3"] * d_mid[None, :]).astype(np.float32)
        elif "w23" in w:
            w["w1"] = (w["w1"] / d_in[:, None]).astype(np.float32)
            w["w23"] = (w["w23"] * d_mid[None, :]).astype(np.float32)
        else:
            w["w1"] = (w["w1"] / d_in[:, None]).astype(np.float32)
            w["w2"] = (w["w2"] * d_mid[None, :]).astype(np.float32)
        w["attn_scale"] = (w["attn_scale"] * (d_out / d_mid)).astype(np.float32)
        w["wq"] = (w["wq"] / d_mid[:, None]).astype(np.float32)
        w["wk"] = (w["wk"] / d_mid[:, None]).astype(np.float32)
        w["wv"] = (w["wv"] / d_mid[:, None]).astype(np.float32)
        w["wproj"] = (w["wproj"] * d_out[None, :]).astype(np.float32)

    xform_blk(0, D["b0_in"], D["b00_fadd"], D["b00_end"])
    cur_d = D["b00_end"]
    skip_d = {}
    for lvl, f, l in [(0, 1, 2), (1, 3, 4), (2, 5, 6), (3, 7, 8), (4, 9, 10)]:
        xform_blk(f, cur_d, D[f"b{f:02d}_fadd"], D[f"b{f:02d}_end"])
        xform_blk(l, D[f"b{f:02d}_end"], D[f"b{l:02d}_fadd"], D[f"b{l:02d}_end"])
        skip_d[lvl] = D[f"b{l:02d}_end"]
        ws_eq[f"down{lvl}"] = ((ws_eq[f"down{lvl}"] / skip_d[lvl][:, None]) * D[f"down{lvl}_c"][None, :]).astype(np.float32)
        cur_d = D[f"down{lvl}_c"]
    for bi in range(11, 19):
        xform_blk(bi, cur_d, D[f"b{bi:02d}_fadd"], D[f"b{bi:02d}_end"])
        cur_d = D[f"b{bi:02d}_end"]
    w19, sc19 = ws_eq["up19"]
    ws_eq["up19"] = (((w19 / cur_d[:, None]) * D["m19_madd"][None, :]).astype(np.float32),
                     (sc19 * (D["m19_madd"] / skip_d[4])).astype(np.float32))
    cur_d = D["m19_madd"]
    for bi in (20, 21):
        xform_blk(bi, cur_d, D[f"b{bi:02d}_fadd"], D[f"b{bi:02d}_end"])
        cur_d = D[f"b{bi:02d}_end"]
    for f, l, lvl in [(22, 23, 3), (24, 25, 2), (26, 27, 1), (28, 29, 0)]:
        wu, scu = ws_eq[f"up{f}"]
        ws_eq[f"up{f}"] = (((wu / cur_d[:, None]) * D[f"m{f}_madd"][None, :]).astype(np.float32),
                           (scu * (D[f"m{f}_madd"] / skip_d[lvl])).astype(np.float32))
        xform_blk(f, D[f"m{f}_madd"], D[f"b{f:02d}_fadd"], D[f"b{f:02d}_end"])
        xform_blk(l, D[f"b{f:02d}_end"], D[f"b{l:02d}_fadd"], D[f"b{l:02d}_end"])
        cur_d = D[f"b{l:02d}_end"]
    sc_ad, sc_in = ws_eq["up30"]
    ws_eq["up30"] = ((sc_ad * (D["m30_madd"] / D["b00_end"])).astype(np.float32),
                     (sc_in * (D["m30_madd"] / cur_d)).astype(np.float32))
    xform_blk(30, D["m30_madd"], D["b30_fadd"], D["b30_end"])
    ws_eq["head"] = (ws_eq["head"] / D["b30_end"][:, None]).astype(np.float32)
    return ws_eq, f_eq, D


def fold_m30_sc_in(ws_eq: dict, fused_eq: dict) -> tuple[dict, dict]:
    """Exact algebraic fold of full-res m30 input_scale into b29 wproj & attn_scale (>150 dB FP32 exact).
    Eliminates the full-resolution [1, fh, fw, 32] m30_umul node and activation buffer (-0.17 ms @ 384x224).
    """
    ws2 = {
        k: (v.copy() if isinstance(v, np.ndarray) else (
            (None if v[0] is None else v[0].copy(), None if v[1] is None else v[1].copy())
        ) if isinstance(v, tuple) else v)
        for k, v in ws_eq.items()
    }
    f2 = {b: {k: v.copy() for k, v in w.items()} for b, w in fused_eq.items()}
    sc_ad, sc_in = ws2["up30"]
    if sc_in is not None:
        f2[29]["wproj"] = (f2[29]["wproj"] * sc_in[None, :]).astype(np.float32)
        f2[29]["attn_scale"] = (f2[29]["attn_scale"] * sc_in).astype(np.float32)
        ws2["up30"] = (sc_ad, None)
    return ws2, f2


def equilibrate_per_head_qk(fused_eq: dict, qk_ch_max: dict[str, np.ndarray]) -> dict:
    """Zero-op per-head Q_h / K_h dynamic-range equilibration before L2Norm (>125 dB FP32 exact).
    Since L2Norm(s_h * q_h) == L2Norm(q_h) for any s_h > 0, equilibrating per-head column norms of
    wq and wk ensures quiet heads utilize the full U8 dynamic range instead of sharing one coarse scale.
    """
    f2 = {b: {k: v.copy() for k, v in w.items()} for b, w in fused_eq.items()}
    for b, w in f2.items():
        c = int(w["wq"].shape[0])
        heads = c // 32
        if heads <= 1:
            continue
        for tg in ("q", "k"):
            ckey = f"b{b:02d}_{tg}_c"
            if ckey not in qk_ch_max:
                continue
            mvec = qk_ch_max[ckey]
            hm = np.array(
                [max(float(np.max(mvec[hi * 32 : (hi + 1) * 32])), 1e-3) for hi in range(heads)],
                dtype=np.float64,
            )
            target = float(np.exp(np.mean(np.log(hm))))
            for hi in range(heads):
                scale = float(np.clip(target / hm[hi], 1.0 / 8.0, 8.0))
                w[f"w{tg}"][:, hi * 32 : (hi + 1) * 32] *= scale
    return f2


def apply_per_head_v_convex_hull_bound(ranges: dict[str, list[float]], blocks_c: list[tuple[int, int]] | None = None) -> dict[str, list[float]]:
    """Enforce exact per-head convex-hull bound on Swin attention outputs (0 runtime ops!):
    since at_h = Softmax(lg_h) @ V_h is a convex combination of head h's own V_h, setting
    range(at_h) = union(range(at_h), range(V_h)) guarantees unseen-scene attention spikes never
    clip while preserving tight per-head U8 quantization scales on quiet heads!
    """
    if blocks_c is None:
        blocks_c = [
            (0, 32), (1, 32), (2, 32),
            (3, 64), (4, 64), (5, 128), (6, 128), (7, 256), (8, 256), (9, 512), (10, 512),
            *[(i, 1024) for i in range(11, 19)],
            (20, 512), (21, 512), (22, 256), (23, 256), (24, 128), (25, 128), (26, 64), (27, 64),
            (28, 32), (29, 32), (30, 32),
        ]
    out = {k: [float(v[0]), float(v[1])] for k, v in ranges.items()}
    for bi, c in blocks_c:
        if c >= 1024:
            continue
        for hi in range(c // 32):
            ak = f"b{bi:02d}_at{hi}"
            vk = f"b{bi:02d}_vh{hi}"
            if vk not in out:
                vk = f"b{bi:02d}_v_c"
            if ak in out and vk in out:
                out[ak] = [min(out[ak][0], out[vk][0]), max(out[ak][1], out[vk][1])]
    return out


def quantize_w4_mse(w4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-output-channel MSE-optimal 4-bit symmetric quantization (codes in [-7..7] as int8)."""
    w2 = w4.reshape(-1, w4.shape[-1]).astype(np.float32)
    mx = np.maximum(np.max(np.abs(w2), axis=0), 1e-7)
    best_sc = (mx / 7.0).astype(np.float32)
    best_err = np.full(w2.shape[1], 1e30, dtype=np.float64)
    for alpha in np.linspace(0.60, 1.00, 17):
        sc = (mx * float(alpha) / 7.0).astype(np.float32)
        q = np.clip(np.rint(w2 / sc[None, :]), -7, 7) * sc[None, :]
        err = np.mean((w2 - q) ** 2, axis=0)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_sc = np.where(better, sc, best_sc)
    codes = np.clip(np.rint(w4 / best_sc[None, None, None, :]), -7, 7).astype("<i1")
    return codes, best_sc


class TeacherV35Builder(v3.TeacherV3ExactBuilder):
    """V3.5 QNN HTP V81 Builder supporting SmoothQuant, Gelu/SigMul mix, U8 skips, W4mse ViT, and weight sharing."""

    def __init__(self, out_graph: Path, ranges: dict, *,
                 ffn_u16_blocks: set[int], attn_u16_blocks: set[int],
                 skip_u8_blocks: set[int], act_map: dict[int, str],
                 wbits_vit: int = 4, mse_clip_w4: bool = True,
                 c32_strip_max_win: int = 192, other_strip_max_win: int = 320,
                 short_320_strips: bool = False,
                 max_strips_per_block: int | None = None,
                 c32_ffn_band_h: int | None = None):
        super().__init__(out_graph, ranges, ffn_u16_blocks=ffn_u16_blocks,
                         attn_u16_blocks=attn_u16_blocks, c32_nh_chunk=2,
                         use_beta=True, dist_b30_head=True)
        self.skip_u8_blocks = set(skip_u8_blocks)
        self.act_map = dict(act_map)
        self.wbits_vit = int(wbits_vit)
        self.mse_clip_w4 = bool(mse_clip_w4)
        self.c32_strip_max_win = int(c32_strip_max_win)
        self.short_320_strips = short_320_strips
        self.other_strip_max_win = int(other_strip_max_win)
        self.max_strips_per_block = None if max_strips_per_block is None else int(max_strips_per_block)
        self.c32_ffn_band_h = None if c32_ffn_band_h is None else int(c32_ffn_band_h)
        self.shared_weights: dict[str, tuple[int, str, list[float] | None, float]] = {}
        self.shared_statics: dict[str, int] = {}

    def _add_banded_c32_ffn(
        self,
        nm: str,
        rnm: str,
        x_in: int,
        w: dict,
        h: int,
        w_sz: int,
        ab_ffn: int,
        wb: int,
        ak: str,
        sk_pref: str | None,
        band_h: int,
        *,
        allow_tail_band: bool = False,
    ) -> int:
        """Process a C=32 32->128->32 pointwise FFN in horizontal row bands sharing identical static weights/biases."""
        if band_h <= 0 or ((not allow_tail_band) and (h % band_h != 0)):
            raise ValueError(f"b70_ffn_band_h={band_h} must evenly divide height={h}")
        x_enc = self.tensors[x_in]["enc"]
        params = [
            dict(name="stride", values=[1, 1], shape=[2], kind="tensor_u32"),
            dict(name="dilation", values=[1, 1], shape=[2], kind="tensor_u32"),
            dict(name="pad_amount", values=[0, 0, 0, 0], shape=[2, 2], kind="tensor_u32"),
            dict(name="group", value=1, kind="uint"),
        ]
        w1_id = b1_id = w2_id = b2_id = -1
        band_outs: list[int] = []
        for bi, r0 in enumerate(range(0, h, band_h)):
            r1 = min(h, r0 + band_h)
            cur_bh = r1 - r0
            bpref = f"{nm}_fb{bi:02d}"
            xb = self.add_node(
                f"{bpref}_xin",
                "StridedSlice",
                [x_in],
                self.add_act_b(f"{bpref}_xin", [1, cur_bh, w_sz, 32], ab_ffn, copy_enc=x_enc),
                [dict(name="ranges", shape=[4, 3], values=[0, 1, 1, r0, r1, 1, 0, w_sz, 1, 0, 32, 1], kind="tensor_i32")],
            )
            if bi == 0:
                h1b = self.add_conv1x1_v35(
                    f"{nm}_w1", xb, w["w1"], cur_bh, w_sz, out_bits=ab_ffn, wbits=wb,
                    range_key=f"{rnm}_w1_c", share_key=f"{sk_pref}_w1" if sk_pref else None,
                )
                _, w1_id, b1_id = self.nodes[-1]["inputs"]
            else:
                self.mac_count += int(cur_bh) * int(w_sz) * 128 * 32
                h1b = self.add_node(
                    f"{bpref}_w1_c",
                    "Conv2d",
                    [xb, w1_id, b1_id],
                    self.add_act_b(f"{bpref}_w1_c", [1, cur_bh, w_sz, 128], ab_ffn, range_key=f"{rnm}_w1_c"),
                    params,
                )
            if ak == "sigmul":
                sgb = self.add_node(
                    f"{bpref}_act_sig",
                    "Sigmoid",
                    [h1b],
                    self.add_act_b(f"{bpref}_act_sig", [1, cur_bh, w_sz, 128], ab_ffn, unit=True),
                )
                hab = self.add_node(
                    f"{bpref}_act_sw",
                    "ElementWiseMultiply",
                    [h1b, sgb],
                    self.add_act_b(f"{bpref}_act_sw", [1, cur_bh, w_sz, 128], ab_ffn, range_key=f"{rnm}_act_sw"),
                )
            else:
                hab = self.add_node(
                    f"{bpref}_act_gelu",
                    "Gelu",
                    [h1b],
                    self.add_act_b(f"{bpref}_act_sw", [1, cur_bh, w_sz, 128], ab_ffn, range_key=f"{rnm}_act_sw"),
                )
            if bi == 0:
                h2b = self.add_conv1x1_v35(
                    f"{nm}_w2", hab, w["w2"], cur_bh, w_sz, out_bits=ab_ffn, wbits=wb,
                    range_key=f"{rnm}_w2_c", share_key=f"{sk_pref}_w2" if sk_pref else None,
                )
                _, w2_id, b2_id = self.nodes[-1]["inputs"]
            else:
                self.mac_count += int(cur_bh) * int(w_sz) * 32 * 128
                h2b = self.add_node(
                    f"{bpref}_w2_c",
                    "Conv2d",
                    [hab, w2_id, b2_id],
                    self.add_act_b(f"{bpref}_w2_c", [1, cur_bh, w_sz, 32], ab_ffn, range_key=f"{rnm}_w2_c"),
                    params,
                )
            band_outs.append(h2b)
        return self.add_node(
            f"{nm}_w2_cat",
            "Concat",
            band_outs,
            self.add_act_b(f"{nm}_w2_cat", [1, h, w_sz, 32], ab_ffn, copy_enc=self.tensors[band_outs[0]]["enc"]),
            [dict(name="axis", value=1, kind="uint")],
        )

    def get_or_add_static_b(self, share_key: str, name: str, arr: np.ndarray, bits: int, *, sym: bool = False) -> int:
        full_k = f"{share_key}_b{bits}_s{int(sym)}"
        if full_k in self.shared_statics:
            return self.shared_statics[full_k]
        tid = self.add_static_b(name, arr, bits, sym=sym)
        self.shared_statics[full_k] = tid
        return tid

    def add_conv1x1_v35(self, name: str, x: int, w_2d: np.ndarray, h: int, w_sz: int, *,
                        out_bits: int = 8, group: int = 1, sym_out: bool = False,
                        wbits: int = 8, range_key: str | None = None, role: int = 0,
                        bias_f32: np.ndarray | None = None, share_key: str | None = None) -> int:
        if group == 1:
            cin, cout = w_2d.shape
            w4 = w_2d.reshape(1, 1, cin, cout).astype(np.float32)
        else:
            g_n, cin_g, cout_g = w_2d.shape
            cin, cout = g_n * cin_g, g_n * cout_g
            w4 = np.concatenate([w_2d[i] for i in range(group)], axis=1).reshape(1, 1, cin_g, cout).astype(np.float32)

        self.mac_count += int(h) * int(w_sz) * int(cout) * (int(cin) // int(group))

        w_sk = f"{share_key}_w{wbits}" if share_key else None
        if w_sk and w_sk in self.shared_weights:
            w_id, _, w_scs, w_scalar_sc = self.shared_weights[w_sk]
        else:
            self.param_count += int(w4.size)
            w_name = f"{name}_w"
            rel_w = f"weights/{w_name}.bin"
            fpath_w = self.out_graph / rel_w
            w_scs = None
            if wbits == 4:
                if self.mse_clip_w4:
                    codes, sc = quantize_w4_mse(w4)
                else:
                    mx = np.maximum(np.max(np.abs(w4), axis=(0, 1, 2)), 1e-7)
                    sc = (mx / 7.0).astype(np.float32)
                    codes = np.clip(np.rint(w4 / sc[None, None, None, :]), -7, 7).astype("<i1")
                codes.tofile(fpath_w)
                w_scs = [float(v) for v in sc]
                self.axis_scales[w_name] = {"axis": 3, "bitwidth": 4, "scales": w_scs, "offsets": [0] * cout}
                w_enc = dict(bits=4, sign=1, scale=float(sc.max()), zp=0)
                w_scalar_sc = float(sc.max())
            elif wbits == 8:
                mx = np.maximum(np.max(np.abs(w4), axis=(0, 1, 2)), 1e-7)
                sc = (mx / 127.0).astype(np.float32)
                codes = np.clip(np.rint(w4 / sc[None, None, None, :]), -127, 127).astype("<i1")
                codes.tofile(fpath_w)
                w_scs = [float(v) for v in sc]
                self.axis_scales[w_name] = {"axis": 3, "scales": w_scs, "offsets": [0] * cout}
                w_enc = dict(bits=8, sign=1, scale=float(sc.max()), zp=0)
                w_scalar_sc = float(sc.max())
            else:
                pk = max(float(np.max(np.abs(w4))), 1e-7)
                sc_s = float(np.float32(pk / 32767.0))
                codes = np.clip(np.rint(w4 / sc_s), -32767, 32767).astype("<i2")
                codes.tofile(fpath_w)
                w_enc = dict(bits=16, sign=1, scale=sc_s, zp=0)
                w_scalar_sc = sc_s
            self.files[str(fpath_w)] = _sha256_file(fpath_w)
            w_id = self.add_tensor(w_name, 3, list(w4.shape), w_enc, rel_w)
            if w_sk:
                self.shared_weights[w_sk] = (w_id, w_name, w_scs, w_scalar_sc)

        b_name = f"{name}_b"
        rel_b = f"weights/{b_name}.bin"
        fpath_b = self.out_graph / rel_b
        in_sc = self.tensors[x]["enc"]["scale"]
        if w_scs is not None:
            b_scs = [float(in_sc * s) for s in w_scs]
            if bias_f32 is not None:
                bq = np.clip(np.rint(bias_f32 / np.array(b_scs, dtype=np.float64)), -2147483647, 2147483647).astype("<i4")
            else:
                bq = np.zeros((cout,), dtype="<i4")
            bq.tofile(fpath_b)
            self.axis_scales[b_name] = {"axis": 0, "scales": b_scs, "offsets": [0] * cout}
            b_enc = dict(bits=32, sign=1, scale=float(max(b_scs)), zp=0)
        else:
            b_sc = float(in_sc * w_scalar_sc)
            if bias_f32 is not None:
                bq = np.clip(np.rint(bias_f32 / max(b_sc, 1e-12)), -2147483647, 2147483647).astype("<i4")
            else:
                bq = np.zeros((cout,), dtype="<i4")
            bq.tofile(fpath_b)
            b_enc = dict(bits=32, sign=1, scale=b_sc, zp=0)
        self.files[str(fpath_b)] = _sha256_file(fpath_b)
        b_id = self.add_tensor(b_name, 3, [cout], b_enc, rel_b)

        params = [
            dict(name="stride", values=[1, 1], shape=[2], kind="tensor_u32"),
            dict(name="dilation", values=[1, 1], shape=[2], kind="tensor_u32"),
            dict(name="pad_amount", values=[0, 0, 0, 0], shape=[2, 2], kind="tensor_u32"),
            dict(name="group", value=group, kind="uint"),
        ]
        out_name = f"{name}_c"
        out_id = self.add_act_b(out_name, [1, h, w_sz, cout], out_bits,
                                range_key=range_key or out_name, sym=sym_out, role=role)
        return self.add_node(out_name, "Conv2d", [x, w_id, b_id], out_id, params)

    def add_pool2_pad_v35(self, nm: str, x: int, h: int, w_sz: int, c: int, oh: int, ow: int,
                          bits: int, range_key: str) -> int:
        hh, ww = h // 2, w_sz // 2
        pl = self.add_node(
            f"{nm}_pool", "PoolAvg2d", [x],
            self.add_act_b(f"{nm}_pool", [1, hh, ww, c], bits, range_key=range_key),
            [dict(name="filter_size", shape=[2], values=[2, 2], kind="tensor_u32"),
             dict(name="stride", shape=[2], values=[2, 2], kind="tensor_u32"),
             dict(name="pad_amount", shape=[2, 2], values=[0, 0, 0, 0], kind="tensor_u32"),
             dict(name="count_pad_for_edges", value=False, kind="bool")],
        )
        if oh > hh or ow > ww:
            return self.add_node(
                f"{nm}_pad", "Pad", [pl],
                self.add_act_b(f"{nm}_pad", [1, oh, ow, c], bits, copy_enc=self.tensors[pl]["enc"]),
                [dict(name="scheme", value=0, kind="uint"),
                 dict(name="pad_amount", shape=[4, 2], values=[0, 0, 0, oh - hh, 0, ow - ww, 0, 0], kind="tensor_u32"),
                 dict(name="pad_constant_value", value=0.0, kind="float")],
            )
        return pl

    def add_merge_up_v35(self, nm: str, low: int, low_rkey: str, skip: int, skip_rkey: str,
                         lh: int, lw: int, sh: int, sw: int, c: int,
                         sc_arr: np.ndarray | None, bits: int, isc_arr: np.ndarray | None = None,
                         share_prefix: str = "", rprefix: str = "") -> int:
        low_c = self.maybe_cast(f"{nm}_lowc", low, bits, low_rkey)
        skip_c = self.maybe_cast(f"{nm}_skc", skip, bits, skip_rkey)
        uh, uw = lh * 2, lw * 2
        up = self.add_node(
            f"{nm}_up", "ResizeNearestNeighbor", [low_c],
            self.add_act_b(f"{nm}_up", [1, uh, uw, c], bits, copy_enc=self.tensors[low_c]["enc"]),
            [dict(name="align_corners", value=False, kind="bool"),
             dict(name="half_pixel_centers", value=False, kind="bool")],
        )
        if uh > sh or uw > sw:
            up = self.add_node(
                f"{nm}_ucrop", "StridedSlice", [up],
                self.add_act_b(f"{nm}_ucrop", [1, sh, sw, c], bits, copy_enc=self.tensors[up]["enc"]),
                [dict(name="ranges", shape=[4, 3], values=[0, 1, 1, 0, sh, 1, 0, sw, 1, 0, c, 1], kind="tensor_i32")],
            )
        base_nm = nm[len(rprefix):] if (rprefix and nm.startswith(rprefix)) else nm
        if isc_arr is not None:
            isc = self.get_or_add_static_b(f"{share_prefix}{base_nm}_isc", f"{nm}_isc", isc_arr.reshape(1, 1, 1, c), bits)
            up = self.add_node(f"{nm}_umul", "ElementWiseMultiply", [up, isc],
                               self.add_act_b(f"{nm}_umul", [1, sh, sw, c], bits, range_key=f"{rprefix}{base_nm}_umul"))
        if sc_arr is not None:
            sc = self.get_or_add_static_b(f"{share_prefix}{base_nm}_msc", f"{nm}_msc", sc_arr.reshape(1, 1, 1, c), bits)
            sk = self.add_node(f"{nm}_smul", "ElementWiseMultiply", [skip_c, sc],
                               self.add_act_b(f"{nm}_smul", [1, sh, sw, c], bits, range_key=f"{rprefix}{base_nm}_smul"))
        else:
            sk = skip_c
        return self.add_node(f"{nm}_madd", "ElementWiseAdd", [up, sk],
                             self.add_act_b(f"{nm}_madd", [1, sh, sw, c], bits, range_key=f"{rprefix}{base_nm}_madd"))

    def add_presetb_block_v35(self, b: int, x: int, x_rkey: str, h: int, w_sz: int, c: int, phase: int, w: dict, *,
                              head_w: np.ndarray | None = None, head_rkey: str = "head_c",
                              role: int = 0, name_prefix: str = "", rprefix: str = "",
                              share_weights: bool = False) -> int:
        base = f"b{b:02d}"
        nm = f"{name_prefix}{base}"
        rnm = f"{rprefix}{base}"
        ab_ffn = 16 if b in self.ffn_u16_blocks else 8
        ab = 16 if b in self.attn_u16_blocks else 8
        sk_b = 8 if (b in self.skip_u8_blocks and ab_ffn == 8 and ab == 8) else 16
        wb = self.wbits_vit if c == 1024 else 8
        ak = self.act_map[b]
        sk_pref = base if share_weights else None

        x_sk = self.maybe_cast(f"{nm}_xsk", x, sk_b, x_rkey)
        x_in = self.maybe_cast(f"{nm}_xin", x, ab_ffn, x_rkey)

        fsc = self.get_or_add_static_b(f"{base}_fsc" if share_weights else f"{nm}_fsc",
                                       f"{nm}_fsc", w["ffn_scale"].reshape(1, 1, 1, c), sk_b)
        fskip = self.add_node(f"{nm}_fskip", "ElementWiseMultiply", [x_sk, fsc],
                              self.add_act_b(f"{nm}_fskip", [1, h, w_sz, c], sk_b, range_key=f"{rnm}_fskip"))

        def act_op(h_in: int, hid_c: int) -> int:
            shape = [1, h, w_sz, hid_c]
            if ak == "sigmul":
                sg = self.add_node(f"{nm}_act_sig", "Sigmoid", [h_in],
                                   self.add_act_b(f"{nm}_act_sig", shape, ab_ffn, unit=True))
                return self.add_node(f"{nm}_act_sw", "ElementWiseMultiply", [h_in, sg],
                                     self.add_act_b(f"{nm}_act_sw", shape, ab_ffn, range_key=f"{rnm}_act_sw"))
            return self.add_node(f"{nm}_act_gelu", "Gelu", [h_in],
                                 self.add_act_b(f"{nm}_act_sw", shape, ab_ffn, range_key=f"{rnm}_act_sw"))

        if c in (32, 1024):
            hid_c = 128 if c == 32 else 4096
            if c == 32 and self.c32_ffn_band_h is not None and 0 < self.c32_ffn_band_h < h:
                h2_raw = self._add_banded_c32_ffn(
                    nm, rnm, x_in, w, h, w_sz, ab_ffn, wb, ak, sk_pref, self.c32_ffn_band_h, allow_tail_band=True
                )
            else:
                h1 = self.add_conv1x1_v35(f"{nm}_w1", x_in, w["w1"], h, w_sz, out_bits=ab_ffn, wbits=wb,
                                          range_key=f"{rnm}_w1_c", share_key=f"{sk_pref}_w1" if sk_pref else None)
                ha = act_op(h1, hid_c)
                h2_raw = self.add_conv1x1_v35(f"{nm}_w2", ha, w["w2"], h, w_sz, out_bits=ab_ffn, wbits=wb,
                                              range_key=f"{rnm}_w2_c", share_key=f"{sk_pref}_w2" if sk_pref else None)
            h2 = self.maybe_cast(f"{nm}_w2u16", h2_raw, sk_b, f"{rnm}_w2_c")
        elif c in (64, 128, 256):
            h1 = self.add_conv1x1_v35(f"{nm}_w1", x_in, w["w1"], h, w_sz, out_bits=ab_ffn, wbits=wb,
                                      range_key=f"{rnm}_w1_c", share_key=f"{sk_pref}_w1" if sk_pref else None)
            ha = act_op(h1, 4 * c)
            h2_raw = self.add_conv1x1_v35(f"{nm}_w23", ha, w["w23"], h, w_sz, out_bits=ab_ffn, wbits=wb,
                                          range_key=f"{rnm}_w23_c", share_key=f"{sk_pref}_w23" if sk_pref else None)
            h2 = self.maybe_cast(f"{nm}_w23u16", h2_raw, sk_b, f"{rnm}_w23_c")
        else:
            a0 = self.add_conv1x1_v35(f"{nm}_sa", x_in, w["sa"], h, w_sz, out_bits=ab_ffn, wbits=wb,
                                      range_key=f"{rnm}_sa_c", share_key=f"{sk_pref}_sa" if sk_pref else None)
            q0 = self.add_conv1x1_v35(f"{nm}_sq0", a0, w["sq0"], h, w_sz, out_bits=ab_ffn, group=8, wbits=wb,
                                      range_key=f"{rnm}_sq0_c", share_key=f"{sk_pref}_sq0" if sk_pref else None)
            qa = act_op(q0, 2048)
            q2 = self.add_conv1x1_v35(f"{nm}_sq2", qa, w["sq2"], h, w_sz, out_bits=ab_ffn, group=8, wbits=wb,
                                      range_key=f"{rnm}_sq2_c", share_key=f"{sk_pref}_sq2" if sk_pref else None)
            h2_raw = self.add_conv1x1_v35(f"{nm}_w3", q2, w["w3"], h, w_sz, out_bits=ab_ffn, wbits=wb,
                                          range_key=f"{rnm}_w3_c", share_key=f"{sk_pref}_w3" if sk_pref else None)
            h2 = self.maybe_cast(f"{nm}_w3u16", h2_raw, sk_b, f"{rnm}_w3_c")

        y = self.add_node(f"{nm}_fadd", "ElementWiseAdd", [h2, fskip],
                          self.add_act_b(f"{nm}_fadd", [1, h, w_sz, c], sk_b, range_key=f"{rnm}_fadd"))

        if head_w is not None:
            y_16 = self.maybe_cast(f"{nm}_y16", y, 16, f"{rnm}_fadd")
            w_skh = (w["attn_scale"][:, None] * head_w).astype(np.float32)
            skhd_rk = f"{rprefix}b30_skhd_{int(head_w.shape[1])}"
            if skhd_rk not in self.ranges:
                skhd_rk = head_rkey
            askip = self.add_conv1x1_v35(f"{nm}_skhd", y_16, w_skh, h, w_sz, out_bits=16, wbits=16,
                                         range_key=skhd_rk)
        else:
            asc = self.get_or_add_static_b(f"{base}_asc" if share_weights else f"{nm}_asc",
                                           f"{nm}_asc", w["attn_scale"].reshape(1, 1, 1, c), sk_b)
            askip = self.add_node(f"{nm}_askip", "ElementWiseMultiply", [y, asc],
                                  self.add_act_b(f"{nm}_askip", [1, h, w_sz, c], sk_b, range_key=f"{rnm}_askip"))

        y_in = self.maybe_cast(f"{nm}_yin", y, ab, f"{rnm}_fadd")
        q_all = self.add_conv1x1_v35(f"{nm}_q", y_in, w["wq"], h, w_sz, out_bits=ab, wbits=wb,
                                     range_key=f"{rnm}_q_c", share_key=f"{sk_pref}_q" if sk_pref else None)
        k_all = self.add_conv1x1_v35(f"{nm}_k", y_in, w["wk"], h, w_sz, out_bits=ab, wbits=wb,
                                     range_key=f"{rnm}_k_c", share_key=f"{sk_pref}_k" if sk_pref else None)
        v_all = self.add_conv1x1_v35(f"{nm}_v", y_in, w["wv"], h, w_sz, out_bits=ab, sym_out=True, wbits=wb,
                                     range_key=f"{rnm}_v_c", share_key=f"{sk_pref}_v" if sk_pref else None)

        heads = c // 32
        perm = [dict(name="perm", values=[0, 2, 1, 3], shape=[4], kind="tensor_u32")]
        if c == 1024:
            n_tok = h * w_sz
            def to_tok(tid, tag):
                enc = self.tensors[tid]["enc"]
                r = self.add_node(f"{nm}_{tag}r", "Reshape", [tid], self.add_act_b(f"{nm}_{tag}r", [1, n_tok, heads, 32], ab, copy_enc=enc))
                return self.add_node(f"{nm}_{tag}t", "Transpose", [r], self.add_act_b(f"{nm}_{tag}t", [1, heads, n_tok, 32], ab, copy_enc=enc), perm)
            qt, kt, vt = to_tok(q_all, "q"), to_tok(k_all, "k"), to_tok(v_all, "v")
            qn = self.add_node(f"{nm}_qn", "L2Norm", [qt], self.add_act_b(f"{nm}_qn", [1, heads, n_tok, 32], ab, range_key=f"{rnm}_qn", sym=True),
                               [dict(name="axis", value=3, kind="uint"), dict(name="epsilon", value=1e-6, kind="float")])
            tmp = self.get_or_add_static_b(f"{base}_tmp" if share_weights else f"{nm}_tmp",
                                           f"{nm}_tmp", w["temp"].reshape(1, heads, 1, 1), ab)
            qs = self.add_node(f"{nm}_qs", "ElementWiseMultiply", [qn, tmp], self.add_act_b(f"{nm}_qs", [1, heads, n_tok, 32], ab, range_key=f"{rnm}_qs", sym=True))
            kn = self.add_node(f"{nm}_kn", "L2Norm", [kt], self.add_act_b(f"{nm}_kn", [1, heads, n_tok, 32], ab, range_key=f"{rnm}_kn", sym=True),
                               [dict(name="axis", value=3, kind="uint"), dict(name="epsilon", value=1e-6, kind="float")])
            self.mac_count += 2 * heads * n_tok * n_tok * 32
            sc = self.add_node(f"{nm}_sc", "MatMul", [qs, kn], self.add_act_b(f"{nm}_sc", [1, heads, n_tok, n_tok], ab, range_key=f"{rnm}_sc"),
                               [dict(name="transpose_in1", value=True, kind="bool")])
            pr = self.add_node(f"{nm}_pr", "Softmax", [sc], self.add_act_b(f"{nm}_pr", [1, heads, n_tok, n_tok], ab, unit=True),
                               [dict(name="axis", value=3, kind="uint"), dict(name="beta", value=1.0, kind="float")])
            at = self.add_node(f"{nm}_at", "MatMul", [pr, vt], self.add_act_b(f"{nm}_at", [1, heads, n_tok, 32], ab, range_key=f"{rnm}_at"))
            att = self.add_node(f"{nm}_att", "Transpose", [at], self.add_act_b(f"{nm}_att", [1, n_tok, heads, 32], ab, copy_enc=self.tensors[at]["enc"]), perm)
            atr = self.add_node(f"{nm}_atr", "Reshape", [att], self.add_act_b(f"{nm}_atr", [1, h, w_sz, c], ab, copy_enc=self.tensors[at]["enc"]))
        else:
            sx, sy = PHASES[phase]
            nh, nw = (h + sy + 7) // 8, (w_sz + sx + 7) // 8
            hp, wp = nh * 8, nw * 8
            pad_b, pad_r = hp - h - sy, wp - w_sz - sx
            need_pad = (sy > 0 or pad_b > 0 or sx > 0 or pad_r > 0)
            head_outs = []
            for hi in range(heads):
                if heads == 1:
                    qh_s, kh_s, vh_s = q_all, k_all, v_all
                else:
                    rg = [dict(name="ranges", shape=[4, 3], values=[0, 1, 1, 0, h, 1, 0, w_sz, 1, hi*32, (hi+1)*32, 1], kind="tensor_i32")]
                    qh_s = self.add_node(f"{nm}_qs{hi}", "StridedSlice", [q_all], self.add_act_b(f"{nm}_qs{hi}", [1, h, w_sz, 32], ab, copy_enc=self.tensors[q_all]["enc"]), rg)
                    kh_s = self.add_node(f"{nm}_ks{hi}", "StridedSlice", [k_all], self.add_act_b(f"{nm}_ks{hi}", [1, h, w_sz, 32], ab, copy_enc=self.tensors[k_all]["enc"]), rg)
                    vh_s = self.add_node(f"{nm}_vs{hi}", "StridedSlice", [v_all], self.add_act_b(f"{nm}_vs{hi}", [1, h, w_sz, 32], ab, copy_enc=self.tensors[v_all]["enc"]), rg)
                qn_s = self.add_node(f"{nm}_qn{hi}", "L2Norm", [qh_s], self.add_act_b(f"{nm}_qn{hi}", [1, h, w_sz, 32], ab, range_key=f"{rnm}_qn{hi}", sym=True),
                                     [dict(name="axis", value=3, kind="uint"), dict(name="epsilon", value=1e-6, kind="float")])
                kn_s = self.add_node(f"{nm}_kn{hi}", "L2Norm", [kh_s], self.add_act_b(f"{nm}_kn{hi}", [1, h, w_sz, 32], ab, range_key=f"{rnm}_kn{hi}", sym=True),
                                     [dict(name="axis", value=3, kind="uint"), dict(name="epsilon", value=1e-6, kind="float")])
                thi = float(w["temp"][hi])
                sc_rk, lg_rk = f"{rnm}_sc{hi}_cos", f"{rnm}_lg{hi}_cos"
                self.ranges[sc_rk] = [-1.0, 1.0]
                if lg_rk not in self.ranges:
                    self.ranges[lg_rk] = [v / thi for v in self.ranges[f"{rnm}_lg{hi}"]]
                prior_arr = (w["prior"][hi] / thi).astype(np.float32)

                def pad_t(tid, tag):
                    if not need_pad:
                        return tid
                    return self.add_node(f"{nm}_{tag}pad", "Pad", [tid],
                                         self.add_act_b(f"{nm}_{tag}pad", [1, hp, wp, 32], ab, copy_enc=self.tensors[tid]["enc"]),
                                         [dict(name="scheme", value=0, kind="uint"),
                                          dict(name="pad_amount", shape=[4, 2], values=[0, 0, sy, pad_b, sx, pad_r, 0, 0], kind="tensor_u32"),
                                          dict(name="pad_constant_value", value=0.0, kind="float")])

                qp, kp, vp = pad_t(qn_s, f"q{hi}"), pad_t(kn_s, f"k{hi}"), pad_t(vh_s, f"v{hi}")
                pb = self.get_or_add_static_b(f"{base}_pb{hi}" if share_weights else f"{nm}_pb{hi}",
                                              f"{nm}_pb{hi}", prior_arr.reshape(1, 1, 64, 64), ab)

                if c == 32 and (nh * nw) > 256:
                    max_c = max(1, self.c32_strip_max_win // nw)
                    # Only the two full-resolution Swin blocks. A global C32
                    # cap would also reschedule the half-resolution skips.
                    if self.short_320_strips and b in (0, 30) and (h, w_sz) == (192, 320):
                        max_c = min(max_c, 2)
                    if self.max_strips_per_block is not None and nh > max_c * self.max_strips_per_block:
                        max_c = max(max_c, math.ceil(nh / self.max_strips_per_block))
                    nh_chunk = max_c
                    if nh > nh_chunk and nh % nh_chunk != 0:
                        found_div = False
                        min_cand = 1 if self.max_strips_per_block is None else max(1, math.ceil(nh / self.max_strips_per_block))
                        for cand in range(max_c, min_cand - 1, -1):
                            if cand > 1 and nh % cand == 0:
                                nh_chunk = cand
                                found_div = True
                                break
                        if not found_div and self.max_strips_per_block is not None:
                            n_strips = math.ceil(nh / max_c)
                            nh_chunk = math.ceil(nh / n_strips)
                else:
                    max_c = max(1, self.other_strip_max_win // nw)
                    if self.max_strips_per_block is not None and nh > max_c * self.max_strips_per_block:
                        max_c = max(max_c, math.ceil(nh / self.max_strips_per_block))
                    nh_chunk = max_c
                    if self.max_strips_per_block is not None and nh > nh_chunk and nh % nh_chunk != 0:
                        n_strips = math.ceil(nh / max_c)
                        nh_chunk = math.ceil(nh / n_strips)
                strips = [(0, nh)] if nh_chunk >= nh else [(r0, min(nh, r0 + nh_chunk)) for r0 in range(0, nh, nh_chunk)]
                strip_outs = []
                for si, (r0, r1) in enumerate(strips):
                    cur_nh, cur_hp, cur_nwin = r1 - r0, (r1 - r0) * 8, (r1 - r0) * nw
                    stag = f"h{hi}s{si}_" if len(strips) > 1 else f"h{hi}_"
                    if len(strips) > 1:
                        srg = [dict(name="ranges", shape=[4, 3], values=[0, 1, 1, r0*8, r1*8, 1, 0, wp, 1, 0, 32, 1], kind="tensor_i32")]
                        q_in = self.add_node(f"{nm}_{stag}qs", "StridedSlice", [qp], self.add_act_b(f"{nm}_{stag}qs", [1, cur_hp, wp, 32], ab, copy_enc=self.tensors[qp]["enc"]), srg)
                        k_in = self.add_node(f"{nm}_{stag}ks", "StridedSlice", [kp], self.add_act_b(f"{nm}_{stag}ks", [1, cur_hp, wp, 32], ab, copy_enc=self.tensors[kp]["enc"]), srg)
                        v_in = self.add_node(f"{nm}_{stag}vs", "StridedSlice", [vp], self.add_act_b(f"{nm}_{stag}vs", [1, cur_hp, wp, 32], ab, copy_enc=self.tensors[vp]["enc"]), srg)
                    else:
                        q_in, k_in, v_in = qp, kp, vp
                    def pk(tid, tag):
                        enc = self.tensors[tid]["enc"]
                        r1_n = self.add_node(f"{nm}_{stag}{tag}r1", "Reshape", [tid], self.add_act_b(f"{nm}_{stag}{tag}r1", [cur_nh, 8, nw, 256], ab, copy_enc=enc))
                        t1_n = self.add_node(f"{nm}_{stag}{tag}t1", "Transpose", [r1_n], self.add_act_b(f"{nm}_{stag}{tag}t1", [cur_nh, nw, 8, 256], ab, copy_enc=enc), perm)
                        return self.add_node(f"{nm}_{stag}{tag}r2", "Reshape", [t1_n], self.add_act_b(f"{nm}_{stag}{tag}r2", [1, cur_nwin, 64, 32], ab, copy_enc=enc))
                    qw, kw, vw = pk(q_in, "q"), pk(k_in, "k"), pk(v_in, "v")
                    self.mac_count += 2 * cur_nwin * 64 * 64 * 32
                    sc = self.add_node(f"{nm}_{stag}sc", "MatMul", [qw, kw], self.add_act_b(f"{nm}_{stag}sc", [1, cur_nwin, 64, 64], ab, range_key=sc_rk),
                                       [dict(name="transpose_in1", value=True, kind="bool")])
                    lg = self.add_node(f"{nm}_{stag}lg", "ElementWiseAdd", [sc, pb], self.add_act_b(f"{nm}_{stag}lg", [1, cur_nwin, 64, 64], ab, range_key=lg_rk))
                    pr = self.add_node(f"{nm}_{stag}pr", "Softmax", [lg], self.add_act_b(f"{nm}_{stag}pr", [1, cur_nwin, 64, 64], ab, unit=True),
                                       [dict(name="axis", value=3, kind="uint"), dict(name="beta", value=thi, kind="float")])
                    at = self.add_node(f"{nm}_{stag}at", "MatMul", [pr, vw], self.add_act_b(f"{nm}_{stag}at", [1, cur_nwin, 64, 32], ab, range_key=f"{rnm}_at{hi}"))
                    enc_a = self.tensors[at]["enc"]
                    u1 = self.add_node(f"{nm}_{stag}u1", "Reshape", [at], self.add_act_b(f"{nm}_{stag}u1", [cur_nh, nw, 8, 256], ab, copy_enc=enc_a))
                    u2 = self.add_node(f"{nm}_{stag}u2", "Transpose", [u1], self.add_act_b(f"{nm}_{stag}u2", [cur_nh, 8, nw, 256], ab, copy_enc=enc_a), perm)
                    strip_outs.append(self.add_node(f"{nm}_{stag}u3", "Reshape", [u2], self.add_act_b(f"{nm}_{stag}u3", [1, cur_hp, wp, 32], ab, copy_enc=enc_a)))
                u3 = strip_outs[0] if len(strip_outs) == 1 else self.add_node(
                    f"{nm}_scat{hi}", "Concat", strip_outs,
                    self.add_act_b(f"{nm}_scat{hi}", [1, hp, wp, 32], ab, copy_enc=self.tensors[strip_outs[0]]["enc"]),
                    [dict(name="axis", value=1, kind="uint")])
                if need_pad:
                    u3 = self.add_node(f"{nm}_uc{hi}", "StridedSlice", [u3],
                                       self.add_act_b(f"{nm}_uc{hi}", [1, h, w_sz, 32], ab, copy_enc=self.tensors[u3]["enc"]),
                                       [dict(name="ranges", shape=[4, 3], values=[0, 1, 1, sy, sy+h, 1, sx, sx+w_sz, 1, 0, 32, 1], kind="tensor_i32")])
                head_outs.append(u3)
            atr = head_outs[0] if heads == 1 else self.add_node(
                f"{nm}_hcat", "Concat", head_outs, self.add_act_b(f"{nm}_hcat", [1, h, w_sz, c], ab, range_key=f"{rnm}_hcat"),
                [dict(name="axis", value=3, kind="uint")])

        if head_w is not None:
            out_ch = int(head_w.shape[1])
            atr_16 = self.maybe_cast(f"{nm}_atr16", atr, 16, f"{rnm}_at0")
            w_ph = (w["wproj"] @ head_w).astype(np.float32)
            prhd_rk = f"{rprefix}b30_prhd_{out_ch}"
            if prhd_rk not in self.ranges:
                prhd_rk = head_rkey
            proj_hd = self.add_conv1x1_v35(f"{nm}_prhd", atr_16, w_ph, h, w_sz, out_bits=16, wbits=16,
                                           range_key=prhd_rk)
            return self.add_node(f"{nm}_end", "ElementWiseAdd", [proj_hd, askip],
                                 self.add_act_b(f"{nm}_end", [1, h, w_sz, out_ch], 16, range_key=head_rkey, role=role))
        proj_raw = self.add_conv1x1_v35(f"{nm}_proj", atr, w["wproj"], h, w_sz, out_bits=ab, wbits=wb,
                                        range_key=f"{rnm}_proj_c", share_key=f"{sk_pref}_proj" if sk_pref else None)
        proj = self.maybe_cast(f"{nm}_proju16", proj_raw, sk_b, f"{rnm}_proj_c")
        return self.add_node(f"{nm}_end", "ElementWiseAdd", [proj, askip],
                             self.add_act_b(f"{nm}_end", [1, h, w_sz, c], sk_b, range_key=f"{rnm}_end", role=role))

    def build_full_pass(self, x_in: int, x_in_rkey: str, fw: int, fh: int,
                        ws_use: dict, fused_use: dict, *,
                        head_w: np.ndarray, head_rkey: str = "head_c",
                        out_role: int = 2, name_prefix: str = "", rprefix: str = "",
                        share_weights: bool = False) -> int:
        """Build a full 42-stage DLSS 5 preset-b pass inside this graph, optionally sharing static weights."""
        lvls = tiers.make_levels(fw, fh)
        phases = [0] * 7
        skips: dict[int, tuple[int, str, int, int]] = {}

        def blk(bi, x_t, x_rk, h, w_sz, c, lvl, hw=None, hrk="head_c", role=0):
            ph = phases[lvl] % 4
            phases[lvl] += 1
            return self.add_presetb_block_v35(
                bi, x_t, x_rk, h, w_sz, c, ph, fused_use[bi],
                head_w=hw, head_rkey=hrk, role=role,
                name_prefix=name_prefix, rprefix=rprefix, share_weights=share_weights,
            )

        def blk_sk_bits(bi: int) -> int:
            return 8 if (bi in self.skip_u8_blocks and bi not in self.ffn_u16_blocks and bi not in self.attn_u16_blocks) else 16

        adapter = blk(0, x_in, x_in_rkey, fh, fw, 32, 6)
        b0_bits = blk_sk_bits(0)
        st = self.add_pool2_pad_v35(f"{name_prefix}pool0", adapter, fh, fw, 32, *lvls[0], b0_bits, f"{rprefix}pool0_pool")
        cur_rk = f"{rprefix}pool0_pool"

        for lvl, f, l, c in [(0, 1, 2, 32), (1, 3, 4, 64), (2, 5, 6, 128), (3, 7, 8, 256), (4, 9, 10, 512)]:
            ch_h, ch_w = lvls[lvl]
            for bi in range(f, l + 1):
                st = blk(bi, st, cur_rk, ch_h, ch_w, c, lvl)
                cur_rk = f"{rprefix}b{bi:02d}_end"
            skips[lvl] = (st, cur_rk, ch_h, ch_w)
            nh, nw = lvls[lvl + 1]
            dn_bits = blk_sk_bits(l)
            pl = self.add_pool2_pad_v35(f"{name_prefix}pool_{lvl}", st, ch_h, ch_w, c, nh, nw, dn_bits, f"{rprefix}pool_{lvl}_pool")
            st = self.add_conv1x1_v35(f"{name_prefix}down{lvl}", pl, ws_use[f"down{lvl}"], nh, nw,
                                      out_bits=dn_bits, wbits=8, range_key=f"{rprefix}down{lvl}_c",
                                      share_key=f"down{lvl}" if share_weights else None)
            cur_rk = f"{rprefix}down{lvl}_c"

        vh, vw = lvls[5]
        for bi in range(11, 19):
            st = blk(bi, st, cur_rk, vh, vw, 1024, 5)
            cur_rk = f"{rprefix}b{bi:02d}_end"

        w19, sc19 = ws_use["up19"]
        b19_bits = blk_sk_bits(20)
        st_19 = self.maybe_cast(f"{name_prefix}up19_in", st, b19_bits, cur_rk)
        low19 = self.add_conv1x1_v35(f"{name_prefix}up19", st_19, w19, vh, vw, out_bits=b19_bits, wbits=8,
                                     range_key=f"{rprefix}up19_c", share_key="up19" if share_weights else None)
        sk4, sk4_rk, sh4, sw4 = skips[4]
        st = self.add_merge_up_v35(f"{name_prefix}m19", low19, f"{rprefix}up19_c", sk4, sk4_rk,
                                   vh, vw, sh4, sw4, 512, sc19, b19_bits, rprefix=rprefix)
        cur_rk = f"{rprefix}m19_madd"
        for bi in (20, 21):
            st = blk(bi, st, cur_rk, sh4, sw4, 512, 4)
            cur_rk = f"{rprefix}b{bi:02d}_end"

        lh, lw = sh4, sw4
        for f, l, lvl, c in [(22, 23, 3, 256), (24, 25, 2, 128), (26, 27, 1, 64), (28, 29, 0, 32)]:
            wu, scu = ws_use[f"up{f}"]
            bf_bits = blk_sk_bits(f)
            st_u = self.maybe_cast(f"{name_prefix}up{f}_in", st, bf_bits, cur_rk)
            low = self.add_conv1x1_v35(f"{name_prefix}up{f}", st_u, wu, lh, lw, out_bits=bf_bits, wbits=8,
                                       range_key=f"{rprefix}up{f}_c", share_key=f"up{f}" if share_weights else None)
            sk, sk_rk, sh, sw = skips[lvl]
            st = self.add_merge_up_v35(f"{name_prefix}m{f}", low, f"{rprefix}up{f}_c", sk, sk_rk,
                                       lh, lw, sh, sw, c, scu, bf_bits, rprefix=rprefix)
            st = blk(f, st, f"{rprefix}m{f}_madd", sh, sw, c, lvl)
            st = blk(l, st, f"{rprefix}b{f:02d}_end", sh, sw, c, lvl)
            cur_rk = f"{rprefix}b{l:02d}_end"
            lh, lw = sh, sw

        sc_ad, sc_in = ws_use["up30"]
        b30_bits = blk_sk_bits(30)
        st = self.add_merge_up_v35(f"{name_prefix}m30", st, cur_rk, adapter, f"{rprefix}b00_end",
                                   lh, lw, fh, fw, 32, sc_ad, b30_bits, isc_arr=sc_in, rprefix=rprefix)
        return blk(30, st, f"{rprefix}m30_madd", fh, fw, 32, 6, hw=head_w, hrk=head_rkey, role=out_role)


def export_v35_1pass(tag: str, W: int, H: int, fw: int, fh: int, ws_raw: dict, cal_frames,
                     sq_cache: dict, *, ffn_u16: set[int], skip_u8: set[int],
                     alpha_w8: float = 0.65, alpha_vit: float = 0.0, wbits_vit: int = 4):
    out_dir = OUT_BASE / tag
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lvls = tiers.make_levels(fw, fh)

    ckey = (W, H, fw, fh, tuple(sorted(ffn_u16)), alpha_w8, alpha_vit)
    if ckey not in sq_cache:
        fused_base, act_map = build_mixed_act_weights(ws_raw, ffn_u16)
        ch_max: dict[str, np.ndarray] = {}
        for _, src in cal_frames:
            _, x0 = tiers.prepare_any(src, W, H, fw, fh, ws_raw)
            trace_pass_fp32(x0, ws_raw, fused_base, act_map, lvls, ranges=None, ch_max=ch_max)
        ws_eq, fused_eq, D_map = apply_exact_smoothquant_split(
            ws_raw, fused_base, ch_max, alpha_w8=alpha_w8, alpha_vit=alpha_vit, smooth_input=True
        )
        ranges: dict[str, list[float]] = {}
        for _, src in cal_frames:
            _, x0_eq = tiers.prepare_any(src, W, H, fw, fh, ws_eq)
            trace_pass_fp32(x0_eq, ws_eq, fused_eq, act_map, lvls, ranges=ranges, ch_max=None)
        sq_cache[ckey] = (ws_eq, fused_eq, act_map, ranges, D_map)

    ws_eq, fused_eq, act_map, ranges_src, _ = sq_cache[ckey]
    ranges = {k: list(v) for k, v in ranges_src.items()}
    graph_dir = out_dir / "graph"
    b = TeacherV35Builder(graph_dir, ranges, ffn_u16_blocks=ffn_u16, attn_u16_blocks=set(),
                          skip_u8_blocks=skip_u8, act_map=act_map, wbits_vit=wbits_vit, mse_clip_w4=True)
    x_in = b.add_act("b0_in", [1, fh, fw, 32], role=1)
    out_id = b.build_full_pass(x_in, "b0_in", fw, fh, ws_eq, fused_eq, head_w=ws_eq["head"], head_rkey="head_c", out_role=2)
    in_enc, out_enc = b.tensors[x_in]["enc"], b.tensors[out_id]["enc"]
    b.save()
    tiers.write_weight_pack_v2(out_dir / "cpu_front_back_weights.bin", "pure", W, H, fw, fh, lvls[1][0], lvls[1][1],
                               ws_eq, in_enc, out_enc)
    (out_dir / "session.json").write_text(json.dumps({
        "sdk": str(SDK_DIR),
        "graph": str(graph_dir),
        "graph_options": {"vtcm_mb": 8, "opt_level": 3, "rpc_polling_us": 9999, "dcvs_burst": True},
        "mode": "pure", "valid": [W, H], "field": [fw, fh],
        "cfg": dict(ffn_u16=sorted(ffn_u16), skip_u8=sorted(skip_u8),
                    alpha_w8=alpha_w8, alpha_vit=alpha_vit, wbits_vit=wbits_vit),
    }, indent=2), encoding="utf-8")
    print(f"[export_v35] {tag:22s} | {W}x{H} (f={fw}x{fh}) | nodes={len(b.nodes):4d} | params={b.param_count/1e6:.2f}M | GOP={2*b.mac_count/1e9:.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None)
    args = ap.parse_args()
    want = set(args.only.split(",")) if args.only else None

    ws_raw = fid.decode_all_presetb_weights()
    cal_frames = exp640.collect_calibration_frames()
    all31 = set(range(31))

    specs = [
        # 1. V3.5 384x224 Turbo: W4mse ViT, b00 U8 (b00sk16), b01..02 U16, b03..30 U8+sk8 -> ~8.8 ms (113 Hz), 70.7 MB!
        ("v35_pure_384_turbo", 384, 224, 384, 256,
         dict(ffn_u16={1, 2}, skip_u8=all31 - {0, 1, 2}, alpha_w8=0.65, alpha_vit=0.0, wbits_vit=4)),
        # 1b. V3.5 384x224 HQ: W8 ViT (av=0.25) -> ~9.5 ms (105 Hz), ~45.9 dB vs native DLSS 5!
        ("v35_pure_384_hq", 384, 224, 384, 256,
         dict(ffn_u16={1, 2}, skip_u8=all31 - {0, 1, 2}, alpha_w8=0.65, alpha_vit=0.25, wbits_vit=8)),
        # 2. V3.5 384x224 Ultra: same with b00sk8 (half adapter spill!) -> ~8.0 ms (125 Hz)
        ("v35_pure_384_ultra", 384, 224, 384, 256,
         dict(ffn_u16={1, 2}, skip_u8=all31 - {1, 2}, alpha_w8=0.65, alpha_vit=0.0, wbits_vit=4)),
        # 3. V3.5 512x288 Turbo: tight field 512x288 (-10% px!), W4mse ViT -> ~12.5 ms (80 Hz!), ~43.3 dB!
        ("v35_pure_512_turbo", 512, 288, 512, 288,
         dict(ffn_u16={1, 2}, skip_u8=all31 - {0, 1, 2}, alpha_w8=0.65, alpha_vit=0.0, wbits_vit=4)),
        # 4. V3.5 640x360 Turbo: tight field 640x360 (-6.2% px!), full native DLSS 5! W4mse ViT -> ~18 ms (55 Hz!)
        ("v35_pure_640_turbo", 640, 360, 640, 360,
         dict(ffn_u16={1, 2}, skip_u8=all31 - {0, 1, 2}, alpha_w8=0.65, alpha_vit=0.0, wbits_vit=4)),
        # 5. V3.5 640x360 HQ: tight field 640x360, W8 ViT (av=0.25) -> ~19 ms (52 Hz!), ~46 dB!!
        ("v35_pure_640_hq", 640, 360, 640, 360,
         dict(ffn_u16={1, 2}, skip_u8=all31 - {0, 1, 2}, alpha_w8=0.65, alpha_vit=0.25, wbits_vit=8)),
    ]
    sq_cache = {}
    for tag, W, H, fw, fh, cfg in specs:
        if want and tag not in want:
            continue
        export_v35_1pass(tag, W, H, fw, fh, ws_raw, cal_frames, sq_cache, **cfg)


if __name__ == "__main__":
    main()
