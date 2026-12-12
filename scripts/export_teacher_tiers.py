"""Export Multi-Resolution Real-Weight DLSS 5 preset-b Profiles (CLE + 9-Scene Calibrated):

  1. real_pure_384   : 384x224 (field 384x256) ALL 42 stages on 100% Pure Hexagon V81 (~16.9 ms NPU, ~0% CPU neural load!)
  2. real_hybrid_384 : 384x224 (field 384x256) Hybrid Core b03..b27 on Hexagon V81 (~5.25 ms NPU, 0 B spill!) + 6T CPU
  3. real_hybrid_512 : 512x288 (field 512x320) Hybrid Core b03..b27 on Hexagon V81 (~8.32 ms NPU, 0 B spill!) + 8T CPU
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import struct
from types import SimpleNamespace
import numpy as np
from PIL import Image

from nrprobe import offline as o
from nrprobe.blocks import PHASES, window_pack, window_unpack
from nrprobe.image_features import lift
from scripts import check_teacher_hexagon_fidelity as fid
from scripts import export_teacher_presetb_hexagon as exp640


ROOT = Path(__file__).resolve().parent.parent
OUT_BASE = ROOT / "results" / "teacher_hexagon_opt"
SDK_DIR = exp640.SDK_DIR


def make_levels(fw: int, fh: int) -> list[tuple[int, int]]:
    lvls = []
    tw, th = fw, fh
    for _ in range(6):
        tw = ((tw + 1) // 2 + 3) // 4 * 4
        th = ((th + 1) // 2 + 3) // 4 * 4
        lvls.append((th, tw))
    return lvls


def prepare_any(src_rgb: np.ndarray, W: int, H: int, fw: int, fh: int, ws: dict, seed: int = 3108):
    im = Image.fromarray(src_rgb).resize((W, H), Image.Resampling.LANCZOS)
    proxy = np.asarray(im, np.float32) / 255.0

    def ridx(valid, field):
        p = np.arange(field)
        p = np.where(p < valid, p, 2 * valid - p - 2)
        p = p % (2 * valid)
        return np.where(p < valid, p, 2 * valid - 1 - p)

    padded = proxy[ridx(H, fh)[:, None], ridx(W, fw)[None, :]]
    _, feats = lift(padded, ws["b0_raw_tensor"], seed=seed, constant=1.0)
    feats[..., 11:13] = 1.0
    x0 = (feats @ ws["lift"]).astype(np.float32)
    return proxy, x0


def fuse_c32_block(w_orig: dict, do_cle: bool = True) -> dict:
    """Lossless Sigmoid(1.05x)*x*1.80 scale fold + QKV split + CLE(Wv<->Wproj) for C=32 blocks (Pure Hexagon)."""
    w = {}
    w["ffn_scale"] = w_orig["ffn_scale"].astype(np.float32).copy()
    w["attn_scale"] = w_orig["attn_scale"].astype(np.float32).copy()
    w["w1"] = (w_orig["w1"].astype(np.float32) * exp640.ACT_ALPHA).astype(np.float32)
    w["w2"] = (w_orig["w2"].astype(np.float32) * exp640.ACT_OUT_SCALE).astype(np.float32)
    qkv = w_orig["qkv"].astype(np.float32).reshape(32, 1, 3, 32)
    wq = qkv[:, 0, 0, :].copy()
    wk = qkv[:, 0, 1, :].copy()
    wv = qkv[:, 0, 2, :].copy()
    wproj = w_orig["projection"].astype(np.float32).copy()
    if do_cle:
        for ch in range(32):
            rv = float(np.max(np.abs(wv[:, ch])))
            rp = float(np.max(np.abs(wproj[ch, :])))
            if rv > 1e-6 and rp > 1e-6:
                s = float(np.clip((rp / rv) ** 0.5, 0.25, 4.0))
                wv[:, ch] *= s
                wproj[ch, :] /= s
    w["wq"], w["wk"], w["wv"], w["wproj"] = wq, wk, wv, wproj
    w["temp"] = w_orig["temperature"].astype(np.float32).copy()
    w["prior"] = w_orig["prior"].astype(np.float32).copy()
    return w


def trace_pure_all42(x0: np.ndarray, fused_ws: dict, ws_raw: dict, lvls: list[tuple[int, int]], ranges: dict):
    """Exact fused+CLE FP32 forward pass of ALL 42 stages (b00..b30 + head) recording min/max ranges."""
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
        if c in (32, 1024):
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
            atr = head_outs[0] if heads == 1 else rec(f"{nm}_hcat", np.concatenate(head_outs, axis=-1).astype(np.float32))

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

    def merge_up(nm: str, low: np.ndarray, skip: np.ndarray, sc: np.ndarray, isc: np.ndarray | None = None):
        sh, sw = skip.shape[:2]
        up = np.repeat(np.repeat(low, 2, 0), 2, 1)[:sh, :sw]
        if isc is not None:
            up = rec(f"{nm}_umul", (up * isc).astype(np.float32))
        sk = rec(f"{nm}_smul", (skip * sc).astype(np.float32))
        return rec(f"{nm}_madd", (up + sk).astype(np.float32))

    phases = [0] * 7
    skips = {}

    def blk(b, x_t, c, lvl):
        ph = phases[lvl] % 4
        phases[lvl] += 1
        return run_blk(b, x_t, c, ph)

    rec("b0_in", x0)
    adapter = blk(0, x0, 32, 6)
    st = pool2_pad("pool0", adapter, *lvls[0])

    for lvl, f, l, c in [(0, 1, 2, 32), (1, 3, 4, 64), (2, 5, 6, 128), (3, 7, 8, 256), (4, 9, 10, 512)]:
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

    for f, l, lvl, c in [(22, 23, 3, 256), (24, 25, 2, 128), (26, 27, 1, 64), (28, 29, 0, 32)]:
        wu, scu = ws_raw[f"up{f}"]
        low = rec(f"up{f}_c", (st @ wu).astype(np.float32))
        st = merge_up(f"m{f}", low, skips[lvl], scu)
        st = blk(f, st, c, lvl)
        st = blk(l, st, c, lvl)

    sc_ad, sc_in = ws_raw["up30"]
    st = merge_up("m30", st, adapter, sc_ad, sc_in)
    st = blk(30, st, 32, 6)
    return rec("head_c", (st @ ws_raw["head"]).astype(np.float32))


class FlexTeacherQNNBuilder(exp640.RealTeacherQNNBuilder):
    """Extends RealTeacherQNNBuilder to support C=32 blocks (1-head Swin, no hcat) + m30 input_scale."""

    def add_presetb_block(self, b: int, x: int, h: int, w_sz: int, c: int, phase: int, w: dict, *,
                          max_win: int = 320, role: int = 0) -> int:
        if c != 32:
            return super().add_presetb_block(b, x, h, w_sz, c, phase, w, max_win=max_win, role=role)
        nm = f"b{b:02d}"
        fsc = self.add_static_u16(f"{nm}_fsc", w["ffn_scale"].reshape(1, 1, 1, 32))
        fskip = self.add_node(f"{nm}_fskip", "ElementWiseMultiply", [x, fsc], self.add_act(f"{nm}_fskip", [1, h, w_sz, 32]))
        h1 = self.add_conv1x1(f"{nm}_w1", x, w["w1"], h, w_sz)
        ha = self.add_sig_mul(f"{nm}_act", h1, [1, h, w_sz, 128])
        h2 = self.add_conv1x1(f"{nm}_w2", ha, w["w2"], h, w_sz)
        y = self.add_node(f"{nm}_fadd", "ElementWiseAdd", [h2, fskip], self.add_act(f"{nm}_fadd", [1, h, w_sz, 32]))

        asc = self.add_static_u16(f"{nm}_asc", w["attn_scale"].reshape(1, 1, 1, 32))
        askip = self.add_node(f"{nm}_askip", "ElementWiseMultiply", [y, asc], self.add_act(f"{nm}_askip", [1, h, w_sz, 32]))
        q_all = self.add_conv1x1(f"{nm}_q", y, w["wq"], h, w_sz)
        k_all = self.add_conv1x1(f"{nm}_k", y, w["wk"], h, w_sz)
        v_all = self.add_conv1x1(f"{nm}_v", y, w["wv"], h, w_sz, sym_out=True)

        perm = [dict(name="perm", values=[0, 2, 1, 3], shape=[4], kind="tensor_u32")]
        sx, sy = PHASES[phase]
        nh, nw = (h + sy + 7) // 8, (w_sz + sx + 7) // 8
        hp, wp = nh * 8, nw * 8
        pad_b, pad_r = hp - h - sy, wp - w_sz - sx
        need_pad = (sy > 0 or pad_b > 0 or sx > 0 or pad_r > 0)

        qn_s = self.add_node(f"{nm}_qn0", "L2Norm", [q_all], self.add_act(f"{nm}_qn0", [1, h, w_sz, 32], sym=True),
                             [dict(name="axis", value=3, kind="uint"), dict(name="epsilon", value=1e-6, kind="float")])
        tmp = self.add_static_u16(f"{nm}_tmp0", np.array([[[[w["temp"][0]]]]], dtype=np.float32))
        qsc_s = self.add_node(f"{nm}_qsc0", "ElementWiseMultiply", [qn_s, tmp], self.add_act(f"{nm}_qsc0", [1, h, w_sz, 32], sym=True))
        kn_s = self.add_node(f"{nm}_kn0", "L2Norm", [k_all], self.add_act(f"{nm}_kn0", [1, h, w_sz, 32], sym=True),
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

        qp, kp, vp = pad_t(qsc_s, "q0"), pad_t(kn_s, "k0"), pad_t(v_all, "v0")
        pb = self.add_static_u16(f"{nm}_pb0", w["prior"][0].reshape(1, 1, 64, 64))

        nh_chunk = max(1, max_win // nw)
        strips = [(0, nh)] if nh_chunk >= nh else [(r0, min(nh, r0 + nh_chunk)) for r0 in range(0, nh, nh_chunk)]
        strip_outs = []
        for si, (r0, r1) in enumerate(strips):
            cur_nh = r1 - r0
            cur_hp = cur_nh * 8
            cur_nwin = cur_nh * nw
            stag = f"h0s{si}_" if len(strips) > 1 else "h0_"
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
            sc = self.add_node(f"{nm}_{stag}sc", "MatMul", [qw, kw], self.add_act(f"{nm}_{stag}sc", [1, cur_nwin, 64, 64], range_key=f"{nm}_sc0"),
                               [dict(name="transpose_in1", value=True, kind="bool")])
            lg = self.add_node(f"{nm}_{stag}lg", "ElementWiseAdd", [sc, pb], self.add_act(f"{nm}_{stag}lg", [1, cur_nwin, 64, 64], range_key=f"{nm}_lg0"))
            pr = self.add_node(f"{nm}_{stag}pr", "Softmax", [lg], self.add_act(f"{nm}_{stag}pr", [1, cur_nwin, 64, 64], unit=True),
                               [dict(name="axis", value=3, kind="uint"), dict(name="beta", value=1.0, kind="float")])
            at = self.add_node(f"{nm}_{stag}at", "MatMul", [pr, vw], self.add_act(f"{nm}_{stag}at", [1, cur_nwin, 64, 32], range_key=f"{nm}_at0"))
            enc_a = self.tensors[at]["enc"]
            u1 = self.add_node(f"{nm}_{stag}u1", "Reshape", [at], self.add_act(f"{nm}_{stag}u1", [cur_nh, nw, 8, 256], copy_enc=enc_a))
            u2 = self.add_node(f"{nm}_{stag}u2", "Transpose", [u1], self.add_act(f"{nm}_{stag}u2", [cur_nh, 8, nw, 256], copy_enc=enc_a), perm)
            strip_outs.append(self.add_node(f"{nm}_{stag}u3", "Reshape", [u2], self.add_act(f"{nm}_{stag}u3", [1, cur_hp, wp, 32], copy_enc=enc_a)))

        u3 = strip_outs[0] if len(strip_outs) == 1 else self.add_node(
            f"{nm}_scat0", "Concat", strip_outs,
            self.add_act(f"{nm}_scat0", [1, hp, wp, 32], copy_enc=self.tensors[strip_outs[0]]["enc"]),
            [dict(name="axis", value=1, kind="uint")],
        )
        if need_pad:
            u3 = self.add_node(
                f"{nm}_uc0", "StridedSlice", [u3],
                self.add_act(f"{nm}_uc0", [1, h, w_sz, 32], copy_enc=self.tensors[u3]["enc"]),
                [dict(name="ranges", shape=[4, 3], values=[0, 1, 1, sy, sy + h, 1, sx, sx + w_sz, 1, 0, 32, 1], kind="tensor_i32")],
            )
        proj = self.add_conv1x1(f"{nm}_proj", u3, w["wproj"], h, w_sz)
        return self.add_node(f"{nm}_end", "ElementWiseAdd", [proj, askip], self.add_act(f"{nm}_end", [1, h, w_sz, 32], role=role))

    def add_merge_up_isc(self, nm: str, low: int, skip: int, lh: int, lw: int, sh: int, sw: int, c: int,
                         sc_arr: np.ndarray, isc_arr: np.ndarray) -> int:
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
        isc = self.add_static_u16(f"{nm}_isc", isc_arr.reshape(1, 1, 1, c))
        up = self.add_node(f"{nm}_umul", "ElementWiseMultiply", [up, isc], self.add_act(f"{nm}_umul", [1, sh, sw, c]))
        sc = self.add_static_u16(f"{nm}_msc", sc_arr.reshape(1, 1, 1, c))
        sk = self.add_node(f"{nm}_smul", "ElementWiseMultiply", [skip, sc], self.add_act(f"{nm}_smul", [1, sh, sw, c]))
        return self.add_node(f"{nm}_madd", "ElementWiseAdd", [up, sk], self.add_act(f"{nm}_madd", [1, sh, sw, c]))


def write_weight_pack_v2(path: Path, mode: str, W: int, H: int, fw: int, fh: int,
                         core_h: int, core_w: int, ws: dict, in_enc: dict, out_enc: dict):
    """Unified NRHYB002 weight pack supporting both Hybrid (any res) and Pure-Hexagon (any res)."""
    is_pure = 1 if mode == "pure" else 0
    with path.open("wb") as f:
        f.write(b"NRHYB002")
        f.write(struct.pack("<iiiiiii", is_pure, W, H, fw, fh, core_h, core_w))
        f.write(struct.pack("<fi", float(in_enc["scale"]), int(in_enc["zp"])))
        f.write(struct.pack("<fi", float(out_enc["scale"]), int(out_enc["zp"])))

        def put(arr):
            f.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())

        put(ws["lift"])  # (16, 32)
        if not is_pure:
            for b in (0, 1, 2, 28, 29, 30):
                wb = ws[b]
                put(wb["w1"])
                put(wb["w2"])
                put(wb["ffn_scale"])
                put(wb["qkv"])
                put(wb["prior"][0])
                put(wb["temperature"])
                put(wb["projection"])
                put(wb["attn_scale"])
            put(ws["down0"])
            put(ws["up28"][0])
            put(ws["up28"][1])
            put(ws["up30"][0])
            put(ws["up30"][1])
            put(ws["head"])


def export_profile(tag: str, mode: str, W: int, H: int, fw: int, fh: int, ws_raw: dict, fused_all: dict, cal_frames):
    out_dir = OUT_BASE / tag
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lvls = make_levels(fw, fh)
    ranges: dict[str, list[float]] = {}
    print(f"\n=== Exporting {tag} ({mode}, valid={W}x{H}, field={fw}x{fh}, core={lvls[1][0]}x{lvls[1][1]}) ===", flush=True)

    for nm, src in cal_frames:
        proxy, x0 = prepare_any(src, W, H, fw, fh, ws_raw)
        if mode == "pure":
            head = trace_pure_all42(x0, fused_all, ws_raw, lvls, ranges)
            print(f"  Cal {nm:24s} | x0=[{x0.min():.2f},{x0.max():.2f}] | head=[{head.min():.2f},{head.max():.2f}]", flush=True)
        else:
            _, _, down0 = exp640.run_front_fp32(x0, dict(levels=[(w, h) for h, w in lvls]), ws_raw)
            b27 = exp640.trace_core_b03_b27(down0, fused_all, ws_raw, lvls, ranges)
            print(f"  Cal {nm:24s} | down0=[{down0.min():.2f},{down0.max():.2f}] | b27=[{b27.min():.2f},{b27.max():.2f}]", flush=True)

    qb = FlexTeacherQNNBuilder(out_dir / "graph", ranges)
    phases = [0] * 7
    skips = {}

    def blk(b, x_t, h, w_sz, c, lvl, role=0):
        ph = phases[lvl] % 4
        phases[lvl] += 1
        return qb.add_presetb_block(b, x_t, h, w_sz, c, ph, fused_all[b], max_win=320, role=role)

    if mode == "pure":
        x0_t = qb.add_act("b0_in", [1, fh, fw, 32], role=1)
        in_enc = qb.tensors[x0_t]["enc"]
        adapter = blk(0, x0_t, fh, fw, 32, 6)
        st = qb.add_pool2_pad("pool0", adapter, fh, fw, 32, *lvls[0])
        enc_lvls = [(0, 1, 2, 32), (1, 3, 4, 64), (2, 5, 6, 128), (3, 7, 8, 256), (4, 9, 10, 512)]
        dec_lvls = [(22, 23, 3, 256), (24, 25, 2, 128), (26, 27, 1, 64), (28, 29, 0, 32)]
    else:
        h1, w1 = lvls[1]
        st = qb.add_act("down0_in", [1, h1, w1, 64], role=1)
        in_enc = qb.tensors[st]["enc"]
        enc_lvls = [(1, 3, 4, 64), (2, 5, 6, 128), (3, 7, 8, 256), (4, 9, 10, 512)]
        dec_lvls = [(22, 23, 3, 256), (24, 25, 2, 128), (26, 27, 1, 64)]

    for lvl, f, l, c in enc_lvls:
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

    for f, l, lvl, c in dec_lvls:
        hp_u, wp_u = lvls[lvl + 1]
        hs, ws_u = lvls[lvl]
        wu, scu = ws_raw[f"up{f}"]
        low = qb.add_conv1x1(f"up{f}", st, wu, hp_u, wp_u, wbits=16 if c <= 128 else 8)
        st = qb.add_merge_up(f"m{f}", low, skips[lvl], hp_u, wp_u, hs, ws_u, c, scu)
        st = blk(f, st, hs, ws_u, c, lvl)
        is_end = (mode == "hybrid" and l == 27)
        st = blk(l, st, hs, ws_u, c, lvl, role=(2 if is_end else 0))

    if mode == "pure":
        sc_ad, sc_in = ws_raw["up30"]
        st = qb.add_merge_up_isc("m30", st, adapter, lvls[0][0], lvls[0][1], fh, fw, 32, sc_ad, sc_in)
        st = blk(30, st, fh, fw, 32, 6)
        st = qb.add_conv1x1("head", st, ws_raw["head"], fh, fw, wbits=16, role=2)

    out_enc = qb.tensors[st]["enc"]
    qb.save()
    (out_dir / "session.json").write_text(json.dumps(dict(
        sdk=str(SDK_DIR),
        graph=str(out_dir / "graph"),
        graph_options=dict(vtcm_mb=8, opt_level=3.0, rpc_polling_us=9999, dcvs_burst=True),
    ), indent=2), encoding="utf-8")
    (out_dir / "meta.json").write_text(json.dumps(dict(
        tag=tag, mode=mode, valid=[W, H], field=[fw, fh], core=[lvls[1][0], lvls[1][1]],
        params=qb.param_count, gop=2.0 * qb.mac_count / 1e9, nodes=len(qb.nodes),
        in_enc=in_enc, out_enc=out_enc,
    ), indent=2), encoding="utf-8")
    write_weight_pack_v2(out_dir / "cpu_front_back_weights.bin", mode, W, H, fw, fh, lvls[1][0], lvls[1][1], ws_raw, in_enc, out_enc)
    print(f"Exported {tag} -> {qb.param_count/1e6:.2f}M params | {2*qb.mac_count/1e9:.2f} GOP | {len(qb.nodes)} nodes", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="+", default=["real_pure_384", "real_hybrid_384", "real_hybrid_512"])
    args = ap.parse_args()

    ws_raw = fid.decode_all_presetb_weights()
    fused_all = {}
    for b in (0, 1, 2, 28, 29, 30):
        fused_all[b] = fuse_c32_block(ws_raw[b], do_cle=True)
    for lvl, f, l, c in [(1, 3, 4, 64), (2, 5, 6, 128), (3, 7, 8, 256), (4, 9, 10, 512)]:
        for b in range(f, l + 1):
            fused_all[b] = exp640.fuse_and_cle_block_weights(ws_raw[b], c, do_cle=True)
    for b in range(11, 19):
        fused_all[b] = exp640.fuse_and_cle_block_weights(ws_raw[b], 1024, do_cle=True)
    for b in (20, 21):
        fused_all[b] = exp640.fuse_and_cle_block_weights(ws_raw[b], 512, do_cle=True)
    for f, l, lvl, c in [(22, 23, 3, 256), (24, 25, 2, 128), (26, 27, 1, 64)]:
        fused_all[f] = exp640.fuse_and_cle_block_weights(ws_raw[f], c, do_cle=True)
        fused_all[l] = exp640.fuse_and_cle_block_weights(ws_raw[l], c, do_cle=True)

    cal_frames = exp640.collect_calibration_frames()
    specs = {
        "real_pure_384": ("pure", 384, 224, 384, 256),
        "real_hybrid_384": ("hybrid", 384, 224, 384, 256),
        "real_hybrid_512": ("hybrid", 512, 288, 512, 320),
    }
    for tag in args.only:
        mode, W, H, fw, fh = specs[tag]
        export_profile(tag, mode, W, H, fw, fh, ws_raw, fused_all, cal_frames)


if __name__ == "__main__":
    main()
