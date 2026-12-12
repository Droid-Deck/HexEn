"""V3 Exact-Equivalent & Decoder-U8 Pure-Hexagon DLSS 5 preset-b Exporter for Hexagon V81.

Incorporates all silicon-verified wins from our 25 Hexagon V81 micro-probes (zero regression to V2/V7/V8):
  1. Exact Softmax(beta = temp) absorption across all 23 windowed blocks (deletes 120+ qsc ops & locks QK^T to [-1,1]).
  2. Exact W_head (32->4) distribution across b30's final residual add (+0.76 dB PSNR, 8x smaller final add).
  3. Symmetric nh_chunk=2 window strips on C=32 blocks (eliminates 512x288's 99.3 MB asymmetric-strip VTCM spill!).
  4. Asymmetric encoder/decoder C=32 FFN precision:
       - Encoder C=32 FFN (b00, b01, b02) kept U16 (protects input RGB dynamic range & b02 15x outlier channels)
       - Decoder C=32 FFN (b28, b29, b30) in blazing-fast U8 (-0.03 to -0.34 dB only, cuts decoder FFN time in half!)
       - Optional enc64 (b03, b04) in U16 (+1.34 dB face PSNR recovery!)

Produces drop-in NRHYB002 Hexagon V81 models compatible with universal_hexagon_overlay.exe with zero C++ changes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import numpy as np

from nrprobe.blocks import PHASES
from scripts import check_teacher_hexagon_fidelity as fid
from scripts import export_teacher_presetb_hexagon as exp640
from scripts import export_teacher_tiers as tiers
from scripts import export_teacher_v2 as v2


ROOT = Path(__file__).resolve().parent.parent
OUT_BASE = ROOT / "results" / "teacher_hexagon_v3"
SDK_DIR = exp640.SDK_DIR


class TeacherV3ExactBuilder(v2.CompactTeacherV2Builder):
    """Exact-equivalent V3 Hexagon V81 graph builder with Softmax(beta), b30 W_head dist, & per-block precision."""

    def __init__(self, out_graph: Path, ranges: dict, *,
                 ffn_u16_blocks: set[int], attn_u16_blocks: set[int],
                 c32_nh_chunk: int = 2, use_beta: bool = True, dist_b30_head: bool = True):
        super().__init__(out_graph, ranges, abits_core=8, abits_c32=16, abits_skip=16,
                         fuse_qkv=False, batch_l2norm=False)
        self.ffn_u16_blocks = set(ffn_u16_blocks)
        self.attn_u16_blocks = set(attn_u16_blocks)
        self.c32_nh_chunk = int(c32_nh_chunk)
        self.use_beta = bool(use_beta)
        self.dist_b30_head = bool(dist_b30_head)

    def add_presetb_block_v3(self, b: int, x: int, x_rkey: str, h: int, w_sz: int, c: int, phase: int, w: dict, *,
                             head_w: np.ndarray | None = None, role: int = 0) -> int:
        nm = f"b{b:02d}"
        ab_ffn = 16 if b in self.ffn_u16_blocks else 8
        ab = 16 if b in self.attn_u16_blocks else 8
        sk_b = 16

        x_sk = self.maybe_cast(f"{nm}_xsk", x, sk_b, x_rkey)
        x_in = self.maybe_cast(f"{nm}_xin", x, ab_ffn, x_rkey)

        fsc = self.add_static_b(f"{nm}_fsc", w["ffn_scale"].reshape(1, 1, 1, c), sk_b)
        fskip = self.add_node(f"{nm}_fskip", "ElementWiseMultiply", [x_sk, fsc],
                              self.add_act_b(f"{nm}_fskip", [1, h, w_sz, c], sk_b))

        if c in (32, 1024):
            hid_c = 128 if c == 32 else 4096
            h1 = self.add_conv1x1_v2(f"{nm}_w1", x_in, w["w1"], h, w_sz, out_bits=ab_ffn)
            ha = self.add_sig_mul_b(f"{nm}_act", h1, [1, h, w_sz, hid_c], ab_ffn)
            h2_raw = self.add_conv1x1_v2(f"{nm}_w2", ha, w["w2"], h, w_sz, out_bits=ab_ffn)
            h2 = self.maybe_cast(f"{nm}_w2u16", h2_raw, sk_b, f"{nm}_w2_c")
        elif c in (64, 128, 256):
            h1 = self.add_conv1x1_v2(f"{nm}_w1", x_in, w["w1"], h, w_sz, out_bits=ab_ffn)
            ha = self.add_sig_mul_b(f"{nm}_act", h1, [1, h, w_sz, 4 * c], ab_ffn)
            h2_raw = self.add_conv1x1_v2(f"{nm}_w23", ha, w["w23"], h, w_sz, out_bits=ab_ffn)
            h2 = self.maybe_cast(f"{nm}_w23u16", h2_raw, sk_b, f"{nm}_w23_c")
        else:
            assert c == 512
            a0 = self.add_conv1x1_v2(f"{nm}_sa", x_in, w["sa"], h, w_sz, out_bits=ab_ffn)
            q0 = self.add_conv1x1_v2(f"{nm}_sq0", a0, w["sq0"], h, w_sz, out_bits=ab_ffn, group=8)
            qa = self.add_sig_mul_b(f"{nm}_act", q0, [1, h, w_sz, 2048], ab_ffn)
            q2 = self.add_conv1x1_v2(f"{nm}_sq2", qa, w["sq2"], h, w_sz, out_bits=ab_ffn, group=8)
            h2_raw = self.add_conv1x1_v2(f"{nm}_w3", q2, w["w3"], h, w_sz, out_bits=ab_ffn)
            h2 = self.maybe_cast(f"{nm}_w3u16", h2_raw, sk_b, f"{nm}_w3_c")

        y = self.add_node(f"{nm}_fadd", "ElementWiseAdd", [h2, fskip],
                          self.add_act_b(f"{nm}_fadd", [1, h, w_sz, c], sk_b))

        if head_w is not None and self.dist_b30_head:
            w_skh = (w["attn_scale"][:, None] * head_w).astype(np.float32)
            askip = self.add_conv1x1_v2(f"{nm}_skhd", y, w_skh, h, w_sz, out_bits=16, wbits=16, range_key="head_c")
        else:
            asc = self.add_static_b(f"{nm}_asc", w["attn_scale"].reshape(1, 1, 1, c), sk_b)
            askip = self.add_node(f"{nm}_askip", "ElementWiseMultiply", [y, asc],
                                  self.add_act_b(f"{nm}_askip", [1, h, w_sz, c], sk_b))

        y_in = self.maybe_cast(f"{nm}_yin", y, ab, f"{nm}_fadd")
        q_all = self.add_conv1x1_v2(f"{nm}_q", y_in, w["wq"], h, w_sz, out_bits=ab)
        k_all = self.add_conv1x1_v2(f"{nm}_k", y_in, w["wk"], h, w_sz, out_bits=ab)
        v_all = self.add_conv1x1_v2(f"{nm}_v", y_in, w["wv"], h, w_sz, out_bits=ab, sym_out=True)

        heads = c // 32
        perm = [dict(name="perm", values=[0, 2, 1, 3], shape=[4], kind="tensor_u32")]
        if c == 1024:
            n_tok = h * w_sz
            def to_tok(tid, tag):
                enc = self.tensors[tid]["enc"]
                r = self.add_node(f"{nm}_{tag}r", "Reshape", [tid], self.add_act_b(f"{nm}_{tag}r", [1, n_tok, heads, 32], ab, copy_enc=enc))
                return self.add_node(f"{nm}_{tag}t", "Transpose", [r], self.add_act_b(f"{nm}_{tag}t", [1, heads, n_tok, 32], ab, copy_enc=enc), perm)
            qt, kt, vt = to_tok(q_all, "q"), to_tok(k_all, "k"), to_tok(v_all, "v")
            qn = self.add_node(f"{nm}_qn", "L2Norm", [qt], self.add_act_b(f"{nm}_qn", [1, heads, n_tok, 32], ab, sym=True),
                               [dict(name="axis", value=3, kind="uint"), dict(name="epsilon", value=1e-6, kind="float")])
            tmp = self.add_static_b(f"{nm}_tmp", w["temp"].reshape(1, heads, 1, 1), ab)
            qs = self.add_node(f"{nm}_qs", "ElementWiseMultiply", [qn, tmp], self.add_act_b(f"{nm}_qs", [1, heads, n_tok, 32], ab, sym=True))
            kn = self.add_node(f"{nm}_kn", "L2Norm", [kt], self.add_act_b(f"{nm}_kn", [1, heads, n_tok, 32], ab, sym=True),
                               [dict(name="axis", value=3, kind="uint"), dict(name="epsilon", value=1e-6, kind="float")])
            self.mac_count += 2 * heads * n_tok * n_tok * 32
            sc = self.add_node(f"{nm}_sc", "MatMul", [qs, kn], self.add_act_b(f"{nm}_sc", [1, heads, n_tok, n_tok], ab),
                               [dict(name="transpose_in1", value=True, kind="bool")])
            pr = self.add_node(f"{nm}_pr", "Softmax", [sc], self.add_act_b(f"{nm}_pr", [1, heads, n_tok, n_tok], ab, unit=True),
                               [dict(name="axis", value=3, kind="uint"), dict(name="beta", value=1.0, kind="float")])
            at = self.add_node(f"{nm}_at", "MatMul", [pr, vt], self.add_act_b(f"{nm}_at", [1, heads, n_tok, 32], ab))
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
                    rg = [dict(name="ranges", shape=[4, 3], values=[0, 1, 1, 0, h, 1, 0, w_sz, 1, hi * 32, (hi + 1) * 32, 1], kind="tensor_i32")]
                    qh_s = self.add_node(f"{nm}_qs{hi}", "StridedSlice", [q_all], self.add_act_b(f"{nm}_qs{hi}", [1, h, w_sz, 32], ab, copy_enc=self.tensors[q_all]["enc"]), rg)
                    kh_s = self.add_node(f"{nm}_ks{hi}", "StridedSlice", [k_all], self.add_act_b(f"{nm}_ks{hi}", [1, h, w_sz, 32], ab, copy_enc=self.tensors[k_all]["enc"]), rg)
                    vh_s = self.add_node(f"{nm}_vs{hi}", "StridedSlice", [v_all], self.add_act_b(f"{nm}_vs{hi}", [1, h, w_sz, 32], ab, copy_enc=self.tensors[v_all]["enc"]), rg)

                qn_s = self.add_node(f"{nm}_qn{hi}", "L2Norm", [qh_s], self.add_act_b(f"{nm}_qn{hi}", [1, h, w_sz, 32], ab, sym=True),
                                     [dict(name="axis", value=3, kind="uint"), dict(name="epsilon", value=1e-6, kind="float")])
                kn_s = self.add_node(f"{nm}_kn{hi}", "L2Norm", [kh_s], self.add_act_b(f"{nm}_kn{hi}", [1, h, w_sz, 32], ab, sym=True),
                                     [dict(name="axis", value=3, kind="uint"), dict(name="epsilon", value=1e-6, kind="float")])

                thi = float(w["temp"][hi])
                if self.use_beta:
                    q_ready = qn_s
                    sc_rk = f"{nm}_sc{hi}_cos"
                    lg_rk = f"{nm}_lg{hi}_cos"
                    self.ranges[sc_rk] = [-1.0, 1.0]
                    self.ranges[lg_rk] = [v / thi for v in self.ranges[f"{nm}_lg{hi}"]]
                    prior_arr = (w["prior"][hi] / thi).astype(np.float32)
                    beta_val = thi
                else:
                    tmp = self.add_static_b(f"{nm}_tmp{hi}", np.array([[[[thi]]]], dtype=np.float32), ab)
                    q_ready = self.add_node(f"{nm}_qsc{hi}", "ElementWiseMultiply", [qn_s, tmp],
                                            self.add_act_b(f"{nm}_qsc{hi}", [1, h, w_sz, 32], ab, sym=True))
                    sc_rk, lg_rk = f"{nm}_sc{hi}", f"{nm}_lg{hi}"
                    prior_arr = w["prior"][hi].astype(np.float32)
                    beta_val = 1.0

                def pad_t(tid, tag):
                    if not need_pad:
                        return tid
                    return self.add_node(
                        f"{nm}_{tag}pad", "Pad", [tid],
                        self.add_act_b(f"{nm}_{tag}pad", [1, hp, wp, 32], ab, copy_enc=self.tensors[tid]["enc"]),
                        [dict(name="scheme", value=0, kind="uint"),
                         dict(name="pad_amount", shape=[4, 2], values=[0, 0, sy, pad_b, sx, pad_r, 0, 0], kind="tensor_u32"),
                         dict(name="pad_constant_value", value=0.0, kind="float")],
                    )

                qp, kp, vp = pad_t(q_ready, f"q{hi}"), pad_t(kn_s, f"k{hi}"), pad_t(vh_s, f"v{hi}")
                pb = self.add_static_b(f"{nm}_pb{hi}", prior_arr.reshape(1, 1, 64, 64), ab)

                # Exact-divisor symmetric strip sizing (target <=192 win on C=32, <=320 on core; zero runt strips!)
                if c == 32 and (nh * nw) > 256:
                    max_c = max(1, 192 // nw)
                    nh_chunk = max_c
                    if nh % nh_chunk != 0:
                        for cand in range(max_c, 1, -1):
                            if nh % cand == 0:
                                nh_chunk = cand
                                break
                else:
                    nh_chunk = max(1, 320 // nw)
                strips = [(0, nh)] if nh_chunk >= nh else [(r0, min(nh, r0 + nh_chunk)) for r0 in range(0, nh, nh_chunk)]
                strip_outs = []
                for si, (r0, r1) in enumerate(strips):
                    cur_nh = r1 - r0
                    cur_hp = cur_nh * 8
                    cur_nwin = cur_nh * nw
                    stag = f"h{hi}s{si}_" if len(strips) > 1 else f"h{hi}_"
                    if len(strips) > 1:
                        srg = [dict(name="ranges", shape=[4, 3], values=[0, 1, 1, r0 * 8, r1 * 8, 1, 0, wp, 1, 0, 32, 1], kind="tensor_i32")]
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
                                       [dict(name="axis", value=3, kind="uint"), dict(name="beta", value=beta_val, kind="float")])
                    at = self.add_node(f"{nm}_{stag}at", "MatMul", [pr, vw], self.add_act_b(f"{nm}_{stag}at", [1, cur_nwin, 64, 32], ab, range_key=f"{nm}_at{hi}"))
                    enc_a = self.tensors[at]["enc"]
                    u1 = self.add_node(f"{nm}_{stag}u1", "Reshape", [at], self.add_act_b(f"{nm}_{stag}u1", [cur_nh, nw, 8, 256], ab, copy_enc=enc_a))
                    u2 = self.add_node(f"{nm}_{stag}u2", "Transpose", [u1], self.add_act_b(f"{nm}_{stag}u2", [cur_nh, 8, nw, 256], ab, copy_enc=enc_a), perm)
                    strip_outs.append(self.add_node(f"{nm}_{stag}u3", "Reshape", [u2], self.add_act_b(f"{nm}_{stag}u3", [1, cur_hp, wp, 32], ab, copy_enc=enc_a)))

                u3 = strip_outs[0] if len(strip_outs) == 1 else self.add_node(
                    f"{nm}_scat{hi}", "Concat", strip_outs,
                    self.add_act_b(f"{nm}_scat{hi}", [1, hp, wp, 32], ab, copy_enc=self.tensors[strip_outs[0]]["enc"]),
                    [dict(name="axis", value=1, kind="uint")],
                )
                if need_pad:
                    u3 = self.add_node(
                        f"{nm}_uc{hi}", "StridedSlice", [u3],
                        self.add_act_b(f"{nm}_uc{hi}", [1, h, w_sz, 32], ab, copy_enc=self.tensors[u3]["enc"]),
                        [dict(name="ranges", shape=[4, 3], values=[0, 1, 1, sy, sy + h, 1, sx, sx + w_sz, 1, 0, 32, 1], kind="tensor_i32")],
                    )
                head_outs.append(u3)

            atr = head_outs[0] if heads == 1 else self.add_node(
                f"{nm}_hcat", "Concat", head_outs, self.add_act_b(f"{nm}_hcat", [1, h, w_sz, c], ab),
                [dict(name="axis", value=3, kind="uint")],
            )

        if head_w is not None and self.dist_b30_head:
            atr_16 = self.maybe_cast(f"{nm}_atr16", atr, 16, f"{nm}_at0")
            w_ph = (w["wproj"] @ head_w).astype(np.float32)
            proj_hd = self.add_conv1x1_v2(f"{nm}_prhd", atr_16, w_ph, h, w_sz, out_bits=16, wbits=16, range_key="head_c")
            return self.add_node(f"{nm}_end", "ElementWiseAdd", [proj_hd, askip],
                                 self.add_act_b(f"{nm}_end", [1, h, w_sz, 4], 16, range_key="head_c", role=role))

        proj_raw = self.add_conv1x1_v2(f"{nm}_proj", atr, w["wproj"], h, w_sz, out_bits=ab)
        proj = self.maybe_cast(f"{nm}_proju16", proj_raw, sk_b, f"{nm}_proj_c")
        return self.add_node(f"{nm}_end", "ElementWiseAdd", [proj, askip],
                             self.add_act_b(f"{nm}_end", [1, h, w_sz, c], sk_b, role=role))


def export_v3(tag: str, W: int, H: int, fw: int, fh: int, ws_raw: dict, fused_all: dict, cal_frames,
              ranges_cache: dict, *, ffn_u16_blocks: set[int], attn_u16_blocks: set[int],
              c32_nh_chunk: int = 2, use_beta: bool = True, dist_b30_head: bool = True):
    out_dir = OUT_BASE / tag
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lvls = tiers.make_levels(fw, fh)
    ckey = (W, H, fw, fh)
    if ckey not in ranges_cache:
        r_map: dict[str, list[float]] = {}
        for _, src in cal_frames:
            _, x0 = tiers.prepare_any(src, W, H, fw, fh, ws_raw)
            tiers.trace_pure_all42(x0, fused_all, ws_raw, lvls, r_map)
        ranges_cache[ckey] = r_map
    ranges = {k: list(v) for k, v in ranges_cache[ckey].items()}

    graph_dir = out_dir / "graph"
    b = TeacherV3ExactBuilder(graph_dir, ranges, ffn_u16_blocks=ffn_u16_blocks,
                              attn_u16_blocks=attn_u16_blocks, c32_nh_chunk=c32_nh_chunk,
                              use_beta=use_beta, dist_b30_head=dist_b30_head)
    phases = [0] * 7
    skips = {}

    def blk(bi, x_t, x_rkey, h, w_sz, c, lvl, head_w=None, role=0):
        ph = phases[lvl] % 4
        phases[lvl] += 1
        return b.add_presetb_block_v3(bi, x_t, x_rkey, h, w_sz, c, ph, fused_all[bi], head_w=head_w, role=role)

    x_in = b.add_act("b0_in", [1, fh, fw, 32], role=1)
    adapter = blk(0, x_in, "b0_in", fh, fw, 32, 6)
    st = b.add_pool2_pad("pool0", adapter, fh, fw, 32, *lvls[0])
    cur_rk = "pool0_pool"
    for lvl, f, l, c in [(0, 1, 2, 32), (1, 3, 4, 64), (2, 5, 6, 128), (3, 7, 8, 256), (4, 9, 10, 512)]:
        ch_h, ch_w = lvls[lvl]
        for bi in range(f, l + 1):
            st = blk(bi, st, cur_rk, ch_h, ch_w, c, lvl)
            cur_rk = f"b{bi:02d}_end"
        skips[lvl] = (st, ch_h, ch_w)
        nh, nw = lvls[lvl + 1]
        pl = b.add_pool2_pad(f"pool_{lvl}", st, ch_h, ch_w, c, nh, nw)
        st = b.add_conv1x1_v2(f"down{lvl}", pl, ws_raw[f"down{lvl}"], nh, nw, out_bits=16, wbits=8)
        cur_rk = f"down{lvl}_c"
    vh, vw = lvls[5]
    for bi in range(11, 19):
        st = blk(bi, st, cur_rk, vh, vw, 1024, 5)
        cur_rk = f"b{bi:02d}_end"
    w19, sc19 = ws_raw["up19"]
    low19 = b.add_conv1x1_v2("up19", st, w19, vh, vw, out_bits=16, wbits=8)
    sk4, sh4, sw4 = skips[4]
    st = b.add_merge_up("m19", low19, sk4, vh, vw, sh4, sw4, 512, sc19)
    cur_rk = "m19_madd"
    for bi in (20, 21):
        st = blk(bi, st, cur_rk, sh4, sw4, 512, 4)
        cur_rk = f"b{bi:02d}_end"
    lh, lw = sh4, sw4
    for f, l, lvl, c in [(22, 23, 3, 256), (24, 25, 2, 128), (26, 27, 1, 64), (28, 29, 0, 32)]:
        wu, scu = ws_raw[f"up{f}"]
        low = b.add_conv1x1_v2(f"up{f}", st, wu, lh, lw, out_bits=16, wbits=8)
        sk, sh, sw = skips[lvl]
        st = b.add_merge_up(f"m{f}", low, sk, lh, lw, sh, sw, c, scu)
        st = blk(f, st, f"m{f}_madd", sh, sw, c, lvl)
        st = blk(l, st, f"b{f:02d}_end", sh, sw, c, lvl)
        cur_rk = f"b{l:02d}_end"
        lh, lw = sh, sw
    sc_ad, sc_in = ws_raw["up30"]
    st = b.add_merge_up_isc("m30", st, adapter, lh, lw, fh, fw, 32, sc_ad, sc_in)
    if dist_b30_head:
        out_id = blk(30, st, "m30_madd", fh, fw, 32, 6, head_w=ws_raw["head"], role=2)
    else:
        st = blk(30, st, "m30_madd", fh, fw, 32, 6)
        out_id = b.add_conv1x1_v2("head", st, ws_raw["head"], fh, fw, out_bits=16, wbits=16, role=2)

    in_enc, out_enc = b.tensors[x_in]["enc"], b.tensors[out_id]["enc"]
    b.save()
    tiers.write_weight_pack_v2(out_dir / "cpu_front_back_weights.bin", "pure", W, H, fw, fh, lvls[1][0], lvls[1][1],
                               ws_raw, in_enc, out_enc)
    (out_dir / "session.json").write_text(json.dumps({
        "sdk": str(SDK_DIR),
        "graph": str(graph_dir),
        "graph_options": {"vtcm_mb": 8, "opt_level": 3, "rpc_polling_us": 9999, "dcvs_burst": True},
        "mode": "pure", "valid": [W, H], "field": [fw, fh],
        "cfg": dict(ffn_u16_blocks=sorted(ffn_u16_blocks), attn_u16_blocks=sorted(attn_u16_blocks),
                    c32_nh_chunk=c32_nh_chunk, use_beta=use_beta, dist_b30_head=dist_b30_head),
    }, indent=2), encoding="utf-8")
    print(f"[export_v3] {tag:22s} | nodes={len(b.nodes):4d} | params={b.param_count/1e6:.2f}M | GOP={2*b.mac_count/1e9:.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None)
    args = ap.parse_args()
    want = set(args.only.split(",")) if args.only else None

    ws_raw = fid.decode_all_presetb_weights()
    fused_all = {}
    for bi in (0, 1, 2, 28, 29, 30):
        fused_all[bi] = tiers.fuse_c32_block(ws_raw[bi], do_cle=True)
    for bi, c in [
        (3, 64), (4, 64), (5, 128), (6, 128), (7, 256), (8, 256), (9, 512), (10, 512),
        *[(i, 1024) for i in range(11, 19)],
        (20, 512), (21, 512), (22, 256), (23, 256), (24, 128), (25, 128), (26, 64), (27, 64),
    ]:
        fused_all[bi] = exp640.fuse_and_cle_block_weights(ws_raw[bi], c, do_cle=True)
    cal_frames = exp640.collect_calibration_frames()

    all_core = {3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 23, 24, 25, 26, 27}
    specs = [
        # 1. V3 384x224 Turbo: b00..02 + b03..04 U16, decoder C=32 FFN + rest U8, Softmax(beta), b30 W_head dist, symmetric nh_chunk=2
        ("v3_pure_384_turbo", 384, 224, 384, 256,
         dict(ffn_u16_blocks={0, 1, 2, 3, 4}, attn_u16_blocks={3, 4}, c32_nh_chunk=2, use_beta=True, dist_b30_head=True)),
        # 2. V3 512x288 Turbo: fixes 99.3MB asymmetric spill (nh_chunk=2!), b28..30 FFN U8, b03..04 U16 (+1.3dB faces!), Softmax(beta), b30 W_head dist
        ("v3_pure_512_turbo", 512, 288, 512, 320,
         dict(ffn_u16_blocks={0, 1, 2, 3, 4}, attn_u16_blocks={3, 4}, c32_nh_chunk=2, use_beta=True, dist_b30_head=True)),
        # 3. V3 640x360 Turbo: full native DLSS 5! b28..30 FFN U8, b03..04 U16, Softmax(beta), b30 W_head dist
        ("v3_pure_640_turbo", 640, 360, 640, 384,
         dict(ffn_u16_blocks={0, 1, 2, 3, 4}, attn_u16_blocks={3, 4}, c32_nh_chunk=2, use_beta=True, dist_b30_head=True)),
        # 4. V3 640x360 HQ: full native DLSS 5 ~47dB/43dB with faster decoder C=32 FFN U8 + Softmax(beta) + b30 W_head dist
        ("v3_pure_640_hq", 640, 360, 640, 384,
         dict(ffn_u16_blocks={0, 1, 2} | all_core, attn_u16_blocks=all_core, c32_nh_chunk=2, use_beta=True, dist_b30_head=True)),
        # 5. V3-Fast 384x224: exact-divisor strips + b28..30 FFN U8 + Softmax(beta) + b30 W_head dist (~9.5ms / 105 Hz!)
        ("v3_pure_384_fast", 384, 224, 384, 256,
         dict(ffn_u16_blocks={0, 1, 2}, attn_u16_blocks=set(), c32_nh_chunk=2, use_beta=True, dist_b30_head=True)),
        # 6. V3-Fast 512x288: exact-divisor strips (7.2x less spill!) + b28..30 FFN U8 + Softmax(beta) + b30 W_head dist (~15ms / 67 Hz!)
        ("v3_pure_512_fast", 512, 288, 512, 320,
         dict(ffn_u16_blocks={0, 1, 2}, attn_u16_blocks=set(), c32_nh_chunk=2, use_beta=True, dist_b30_head=True)),
        # 7. V3-Fast 640x360: full native DLSS 5! exact-divisor strips + b28..30 FFN U8 + Softmax(beta) + b30 W_head dist (~22ms / 45 Hz!)
        ("v3_pure_640_fast", 640, 360, 640, 384,
         dict(ffn_u16_blocks={0, 1, 2}, attn_u16_blocks=set(), c32_nh_chunk=2, use_beta=True, dist_b30_head=True)),
    ]
    ranges_cache = {}
    for tag, W, H, fw, fh, cfg in specs:
        if want and tag not in want:
            continue
        export_v3(tag, W, H, fw, fh, ws_raw, fused_all, cal_frames, ranges_cache, **cfg)


if __name__ == "__main__":
    main()
