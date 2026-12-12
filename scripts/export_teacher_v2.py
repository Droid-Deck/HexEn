"""Phase A Optimized DLSS 5 preset-b Exporter for Hexagon V81:
  - Mixed W8A8 (UFIXED_POINT_8) on Conv2d/MatMul/L2Norm/Softmax/SiLU + U16 residual skips (52.17 dB core / 42.21 dB full!)
  - Optional SFIXED_POINT_4 (W4) per-channel weights on 67.1 MB ViT 1024<->4096 FFNs (or all 100.7 MB ViT)
  - Graph Compaction:
      1. Fused C->3C QKV Conv2d (1 read of y instead of 3 across all 31 blocks)
      2. Batched multi-head L2Norm + Temp + Pad (1 op across all heads instead of 16x)
      3. Optional batched small-window MatMul/Softmax for C=256/512
      4. Optional C=512 split_ffn linear-pair fold (A@Q0, Q2@W3)

Exports real-weight calibrated profiles for silicon benchmarking & real-frame PSNR verification!
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
import numpy as np
from PIL import Image

from nrprobe import offline as o
from nrprobe.blocks import PHASES, window_pack, window_unpack
from scripts import check_teacher_hexagon_fidelity as fid
from scripts import export_teacher_presetb_hexagon as exp640
from scripts import export_teacher_tiers as tiers


def _sha256_file(path: Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


ROOT = Path(__file__).resolve().parent.parent
OUT_BASE = ROOT / "results" / "teacher_hexagon_v2"
SDK_DIR = exp640.SDK_DIR


def pack_s4_nibbles(codes_i8: np.ndarray) -> bytes:
    """Pack signed 4-bit values [-7..7] into QNN little-endian packed bytes (lo nibble = even, hi nibble = odd)."""
    flat = np.ascontiguousarray(codes_i8.reshape(-1), dtype=np.int8)
    if flat.size % 2 != 0:
        flat = np.concatenate([flat, np.zeros(1, dtype=np.int8)])
    lo = flat[0::2].astype(np.uint8) & np.uint8(0x0F)
    hi = (flat[1::2].astype(np.uint8) & np.uint8(0x0F)) << np.uint8(4)
    return (lo | hi).tobytes()


class CompactTeacherV2Builder(tiers.FlexTeacherQNNBuilder):
    """Compact mixed-precision (W8A8 + U16-skip + optional W4 ViT) QNN HTP V81 exporter."""

    def __init__(self, out_graph: Path, ranges: dict, *,
                 abits_core: int = 8, abits_c32: int = 16, abits_c32_ffn: int | None = None,
                 abits_c32_attn: int | None = None, abits_skip: int = 16,
                 wbits_vit_ffn: int = 8, wbits_vit_attn: int = 8,
                 fuse_qkv: bool = True, batch_l2norm: bool = True, fold_512: bool = False):
        super().__init__(out_graph, ranges)
        self.abits_core = abits_core
        self.abits_c32 = abits_c32
        self.abits_c32_ffn = abits_c32 if abits_c32_ffn is None else abits_c32_ffn
        self.abits_c32_attn = abits_c32 if abits_c32_attn is None else abits_c32_attn
        self.abits_skip = abits_skip
        self.wbits_vit_ffn = wbits_vit_ffn
        self.wbits_vit_attn = wbits_vit_attn
        self.fuse_qkv = fuse_qkv
        self.batch_l2norm = batch_l2norm
        self.fold_512 = fold_512

    def _q_enc(self, name: str, bits: int, *, sym: bool = False, unit: bool = False, margin: float = 0.01) -> dict:
        if bits == 16:
            return self._u16_enc(name, sym=sym, unit=unit, margin=margin)
        assert bits == 8
        if unit:
            return dict(bits=8, sign=0, scale=1.0 / 255.0, zp=0)
        lo, hi = self.ranges[name]
        if sym:
            pk = max(abs(lo), abs(hi), 1e-4) * (1.0 + margin)
            return dict(bits=8, sign=0, scale=float(np.float32(pk / 127.0)), zp=128)
        span = max(hi - lo, 1e-4)
        lo_m = min(lo - span * margin, 0.0)
        hi_m = max(hi + span * margin, 0.0)
        sc = float(np.float32((hi_m - lo_m) / 255.0))
        zp = int(np.clip(round(-lo_m / sc), 0, 255))
        return dict(bits=8, sign=0, scale=sc, zp=zp)

    def add_act_b(self, name: str, shape, bits: int, *, range_key: str | None = None,
                  copy_enc: dict | None = None, sym: bool = False, unit: bool = False, role: int = 0) -> int:
        enc = copy_enc if copy_enc is not None else self._q_enc(range_key or name, bits, sym=sym, unit=unit)
        return self.add_tensor(name, role, shape, enc, "-")

    def add_static_b(self, name: str, arr: np.ndarray, bits: int, *, sym: bool = False) -> int:
        if bits == 16:
            return self.add_static_u16(name, arr, sym=sym)
        assert bits == 8
        arr = np.asarray(arr, dtype=np.float32)
        self.param_count += int(arr.size)
        lo, hi = float(arr.min()), float(arr.max())
        if sym:
            pk = max(abs(lo), abs(hi), 1e-6)
            sc = float(np.float32(pk / 127.0))
            zp = 128
        else:
            lo, hi = min(lo, 0.0), max(hi, 0.0)
            span = max(hi - lo, 1e-6)
            sc = float(np.float32(span / 255.0))
            zp = int(np.clip(round(-lo / sc), 0, 255))
        q = np.clip(np.rint(arr / sc) + zp, 0, 255).astype("<u1")
        rel = f"weights/{name}.bin"
        fpath = self.out_graph / rel
        q.tofile(fpath)
        self.files[str(fpath)] = _sha256_file(fpath)
        return self.add_tensor(name, 3, list(arr.shape), dict(bits=8, sign=0, scale=sc, zp=zp), rel)

    def maybe_cast(self, name: str, tid: int, target_bits: int, range_key: str, *, sym: bool = False) -> int:
        cur_enc = self.tensors[tid]["enc"]
        if cur_enc["bits"] == target_bits:
            return tid
        shape = self.tensors[tid]["shape"]
        out_id = self.add_act_b(name, shape, target_bits, range_key=range_key, sym=sym)
        return self.add_node(name, "Convert", [tid], out_id)

    def add_conv1x1_v2(self, name: str, x: int, w_2d: np.ndarray, h: int, w_sz: int, *,
                       out_bits: int = 16, group: int = 1, sym_out: bool = False,
                       wbits: int = 8, range_key: str | None = None, role: int = 0) -> int:
        if group == 1:
            cin, cout = w_2d.shape
            w4 = w_2d.reshape(1, 1, cin, cout).astype(np.float32)
        else:
            g_n, cin_g, cout_g = w_2d.shape
            assert g_n == group
            cin, cout = g_n * cin_g, g_n * cout_g
            w4 = np.concatenate([w_2d[i] for i in range(group)], axis=1).reshape(1, 1, cin_g, cout).astype(np.float32)

        self.param_count += int(w4.size)
        self.mac_count += int(h) * int(w_sz) * int(cout) * (int(cin) // int(group))

        w_name = f"{name}_w"
        rel_w = f"weights/{w_name}.bin"
        fpath_w = self.out_graph / rel_w
        if wbits == 4:
            mx = np.maximum(np.max(np.abs(w4), axis=(0, 1, 2)), 1e-7)
            sc = (mx / 7.0).astype(np.float32)
            codes = np.clip(np.rint(w4 / sc[None, None, None, :]), -7, 7).astype(np.int8)
            fpath_w.write_bytes(pack_s4_nibbles(codes))
            self.axis_scales[w_name] = {"axis": 3, "scales": [float(v) for v in sc], "offsets": [0] * cout}
            w_enc = dict(bits=4, sign=1, scale=float(sc.max()), zp=0)
        elif wbits == 8:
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

        b_name = f"{name}_b"
        rel_b = f"weights/{b_name}.bin"
        fpath_b = self.out_graph / rel_b
        np.zeros((cout,), dtype="<i4").tofile(fpath_b)
        self.files[str(fpath_b)] = _sha256_file(fpath_b)
        in_sc = self.tensors[x]["enc"]["scale"]
        if wbits in (4, 8):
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
        out_id = self.add_act_b(out_name, [1, h, w_sz, cout], out_bits,
                                range_key=range_key or out_name, sym=sym_out, role=role)
        return self.add_node(out_name, "Conv2d", [x, w_id, b_id], out_id, params)

    def add_sig_mul_b(self, prefix: str, x: int, shape, bits: int) -> int:
        sg = self.add_node(f"{prefix}_sig", "Sigmoid", [x], self.add_act_b(f"{prefix}_sig", shape, bits, unit=True))
        return self.add_node(f"{prefix}_sw", "ElementWiseMultiply", [x, sg], self.add_act_b(f"{prefix}_sw", shape, bits))

    def add_presetb_block_v2(self, b: int, x: int, x_rkey: str, h: int, w_sz: int, c: int, phase: int, w: dict, *,
                             max_win: int = 320, role: int = 0) -> int:
        nm = f"b{b:02d}"
        ab_ffn = self.abits_c32_ffn if c == 32 else self.abits_core
        ab = self.abits_c32_attn if c == 32 else self.abits_core
        sk_b = max(ab_ffn, ab, self.abits_skip)
        wf = self.wbits_vit_ffn if c == 1024 else 8
        wa = self.wbits_vit_attn if c == 1024 else 8

        # Ensure skip input is sk_b, and FFN conv input is ab_ffn
        x_sk = self.maybe_cast(f"{nm}_xsk", x, sk_b, x_rkey)
        x_in = self.maybe_cast(f"{nm}_xin", x, ab_ffn, x_rkey)

        fsc = self.add_static_b(f"{nm}_fsc", w["ffn_scale"].reshape(1, 1, 1, c), sk_b)
        fskip = self.add_node(f"{nm}_fskip", "ElementWiseMultiply", [x_sk, fsc],
                              self.add_act_b(f"{nm}_fskip", [1, h, w_sz, c], sk_b))

        if c in (32, 1024):
            hid_c = 128 if c == 32 else 4096
            h1 = self.add_conv1x1_v2(f"{nm}_w1", x_in, w["w1"], h, w_sz, out_bits=ab_ffn, wbits=wf)
            ha = self.add_sig_mul_b(f"{nm}_act", h1, [1, h, w_sz, hid_c], ab_ffn)
            h2_raw = self.add_conv1x1_v2(f"{nm}_w2", ha, w["w2"], h, w_sz, out_bits=ab_ffn, wbits=wf)
            h2 = self.maybe_cast(f"{nm}_w2u16", h2_raw, sk_b, f"{nm}_w2_c")
        elif c in (64, 128, 256):
            h1 = self.add_conv1x1_v2(f"{nm}_w1", x_in, w["w1"], h, w_sz, out_bits=ab_ffn, wbits=wf)
            ha = self.add_sig_mul_b(f"{nm}_act", h1, [1, h, w_sz, 4 * c], ab_ffn)
            h2_raw = self.add_conv1x1_v2(f"{nm}_w23", ha, w["w23"], h, w_sz, out_bits=ab_ffn, wbits=wf)
            h2 = self.maybe_cast(f"{nm}_w23u16", h2_raw, sk_b, f"{nm}_w23_c")
        elif c == 512:
            if self.fold_512:
                w_up = np.zeros((512, 2048), dtype=np.float32)
                w_dn = np.zeros((2048, 512), dtype=np.float32)
                for g in range(8):
                    w_up[:, g * 256 : (g + 1) * 256] = w["sa"][:, g * 64 : (g + 1) * 64] @ w["sq0"][g]
                    w_dn[g * 256 : (g + 1) * 256, :] = w["sq2"][g] @ w["w3"][g * 64 : (g + 1) * 64, :]
                q0 = self.add_conv1x1_v2(f"{nm}_fup", x_in, w_up, h, w_sz, out_bits=ab_ffn, wbits=wf, range_key=f"{nm}_sq0_c")
                qa = self.add_sig_mul_b(f"{nm}_act", q0, [1, h, w_sz, 2048], ab_ffn)
                h2_raw = self.add_conv1x1_v2(f"{nm}_fdn", qa, w_dn, h, w_sz, out_bits=ab_ffn, wbits=wf, range_key=f"{nm}_w3_c")
                h2 = self.maybe_cast(f"{nm}_fdnu16", h2_raw, sk_b, f"{nm}_w3_c")
            else:
                a0 = self.add_conv1x1_v2(f"{nm}_sa", x_in, w["sa"], h, w_sz, out_bits=ab_ffn, wbits=wf)
                q0 = self.add_conv1x1_v2(f"{nm}_sq0", a0, w["sq0"], h, w_sz, out_bits=ab_ffn, group=8, wbits=wf)
                qa = self.add_sig_mul_b(f"{nm}_act", q0, [1, h, w_sz, 2048], ab_ffn)
                q2 = self.add_conv1x1_v2(f"{nm}_sq2", qa, w["sq2"], h, w_sz, out_bits=ab_ffn, group=8, wbits=wf)
                h2_raw = self.add_conv1x1_v2(f"{nm}_w3", q2, w["w3"], h, w_sz, out_bits=ab_ffn, wbits=wf)
                h2 = self.maybe_cast(f"{nm}_w3u16", h2_raw, sk_b, f"{nm}_w3_c")

        y = self.add_node(f"{nm}_fadd", "ElementWiseAdd", [h2, fskip],
                          self.add_act_b(f"{nm}_fadd", [1, h, w_sz, c], sk_b))

        asc = self.add_static_b(f"{nm}_asc", w["attn_scale"].reshape(1, 1, 1, c), sk_b)
        askip = self.add_node(f"{nm}_askip", "ElementWiseMultiply", [y, asc],
                              self.add_act_b(f"{nm}_askip", [1, h, w_sz, c], sk_b))
        y_in = self.maybe_cast(f"{nm}_yin", y, ab, f"{nm}_fadd")

        if self.fuse_qkv:
            # Single C -> 3C Conv2d: 1 read of y instead of 3!
            wqkv = np.concatenate([w["wq"], w["wk"], w["wv"]], axis=1).astype(np.float32)
            lo_qkv = min(self.ranges[f"{nm}_q_c"][0], self.ranges[f"{nm}_k_c"][0], self.ranges[f"{nm}_v_c"][0])
            hi_qkv = max(self.ranges[f"{nm}_q_c"][1], self.ranges[f"{nm}_k_c"][1], self.ranges[f"{nm}_v_c"][1])
            qkv_rkey = f"{nm}_qkv_c"
            self.ranges[qkv_rkey] = [lo_qkv, hi_qkv]
            qkv_all = self.add_conv1x1_v2(f"{nm}_qkv", y_in, wqkv, h, w_sz, out_bits=ab, sym_out=True, wbits=wa, range_key=qkv_rkey)
            qkv_enc = self.tensors[qkv_all]["enc"]
            q_all = self.add_node(f"{nm}_qsl", "StridedSlice", [qkv_all],
                                  self.add_act_b(f"{nm}_qsl", [1, h, w_sz, c], ab, copy_enc=qkv_enc),
                                  [dict(name="ranges", shape=[4, 3], values=[0, 1, 1, 0, h, 1, 0, w_sz, 1, 0, c, 1], kind="tensor_i32")])
            k_all = self.add_node(f"{nm}_ksl", "StridedSlice", [qkv_all],
                                  self.add_act_b(f"{nm}_ksl", [1, h, w_sz, c], ab, copy_enc=qkv_enc),
                                  [dict(name="ranges", shape=[4, 3], values=[0, 1, 1, 0, h, 1, 0, w_sz, 1, c, 2 * c, 1], kind="tensor_i32")])
            v_all = self.add_node(f"{nm}_vsl", "StridedSlice", [qkv_all],
                                  self.add_act_b(f"{nm}_vsl", [1, h, w_sz, c], ab, copy_enc=qkv_enc),
                                  [dict(name="ranges", shape=[4, 3], values=[0, 1, 1, 0, h, 1, 0, w_sz, 1, 2 * c, 3 * c, 1], kind="tensor_i32")])
        else:
            q_all = self.add_conv1x1_v2(f"{nm}_q", y_in, w["wq"], h, w_sz, out_bits=ab, wbits=wa)
            k_all = self.add_conv1x1_v2(f"{nm}_k", y_in, w["wk"], h, w_sz, out_bits=ab, wbits=wa)
            v_all = self.add_conv1x1_v2(f"{nm}_v", y_in, w["wv"], h, w_sz, out_bits=ab, sym_out=True, wbits=wa)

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

            if self.batch_l2norm and heads > 1:
                # Batched L2Norm + Temp + Pad across ALL heads in 1 op each!
                qn_lo = min(self.ranges[f"{nm}_qn{hi}"][0] for hi in range(heads))
                qn_hi = max(self.ranges[f"{nm}_qn{hi}"][1] for hi in range(heads))
                qs_lo = min(self.ranges[f"{nm}_qsc{hi}"][0] for hi in range(heads))
                qs_hi = max(self.ranges[f"{nm}_qsc{hi}"][1] for hi in range(heads))
                kn_lo = min(self.ranges[f"{nm}_kn{hi}"][0] for hi in range(heads))
                kn_hi = max(self.ranges[f"{nm}_kn{hi}"][1] for hi in range(heads))
                self.ranges[f"{nm}_qn_all"] = [qn_lo, qn_hi]
                self.ranges[f"{nm}_qs_all"] = [qs_lo, qs_hi]
                self.ranges[f"{nm}_kn_all"] = [kn_lo, kn_hi]

                qr = self.add_node(f"{nm}_q4", "Reshape", [q_all], self.add_act_b(f"{nm}_q4", [1, h * w_sz, heads, 32], ab, copy_enc=self.tensors[q_all]["enc"]))
                qn_a = self.add_node(f"{nm}_qna", "L2Norm", [qr], self.add_act_b(f"{nm}_qna", [1, h * w_sz, heads, 32], ab, range_key=f"{nm}_qn_all", sym=True),
                                     [dict(name="axis", value=3, kind="uint"), dict(name="epsilon", value=1e-6, kind="float")])
                tmp_a = self.add_static_b(f"{nm}_tmpa", w["temp"].reshape(1, 1, heads, 1), ab)
                qsc_a = self.add_node(f"{nm}_qsa", "ElementWiseMultiply", [qn_a, tmp_a], self.add_act_b(f"{nm}_qsa", [1, h * w_sz, heads, 32], ab, range_key=f"{nm}_qs_all", sym=True))
                q_n = self.add_node(f"{nm}_qnb", "Reshape", [qsc_a], self.add_act_b(f"{nm}_qnb", [1, h, w_sz, c], ab, copy_enc=self.tensors[qsc_a]["enc"]))

                kr = self.add_node(f"{nm}_k4", "Reshape", [k_all], self.add_act_b(f"{nm}_k4", [1, h * w_sz, heads, 32], ab, copy_enc=self.tensors[k_all]["enc"]))
                kn_a = self.add_node(f"{nm}_kna", "L2Norm", [kr], self.add_act_b(f"{nm}_kna", [1, h * w_sz, heads, 32], ab, range_key=f"{nm}_kn_all", sym=True),
                                     [dict(name="axis", value=3, kind="uint"), dict(name="epsilon", value=1e-6, kind="float")])
                k_n = self.add_node(f"{nm}_knb", "Reshape", [kn_a], self.add_act_b(f"{nm}_knb", [1, h, w_sz, c], ab, copy_enc=self.tensors[kn_a]["enc"]))

                def pad_all(tid, tag):
                    if not need_pad:
                        return tid
                    return self.add_node(
                        f"{nm}_{tag}pad", "Pad", [tid],
                        self.add_act_b(f"{nm}_{tag}pad", [1, hp, wp, c], ab, copy_enc=self.tensors[tid]["enc"]),
                        [dict(name="scheme", value=0, kind="uint"),
                         dict(name="pad_amount", shape=[4, 2], values=[0, 0, sy, pad_b, sx, pad_r, 0, 0], kind="tensor_u32"),
                         dict(name="pad_constant_value", value=0.0, kind="float")],
                    )
                qp_all, kp_all, vp_all = pad_all(q_n, "qa"), pad_all(k_n, "ka"), pad_all(v_all, "va")
            else:
                qp_all = kp_all = vp_all = -1

            head_outs = []
            for hi in range(heads):
                if self.batch_l2norm and heads > 1:
                    rgp = [dict(name="ranges", shape=[4, 3], values=[0, 1, 1, 0, hp, 1, 0, wp, 1, hi * 32, (hi + 1) * 32, 1], kind="tensor_i32")]
                    qp = self.add_node(f"{nm}_qp{hi}", "StridedSlice", [qp_all], self.add_act_b(f"{nm}_qp{hi}", [1, hp, wp, 32], ab, copy_enc=self.tensors[qp_all]["enc"]), rgp)
                    kp = self.add_node(f"{nm}_kp{hi}", "StridedSlice", [kp_all], self.add_act_b(f"{nm}_kp{hi}", [1, hp, wp, 32], ab, copy_enc=self.tensors[kp_all]["enc"]), rgp)
                    vp = self.add_node(f"{nm}_vp{hi}", "StridedSlice", [vp_all], self.add_act_b(f"{nm}_vp{hi}", [1, hp, wp, 32], ab, copy_enc=self.tensors[vp_all]["enc"]), rgp)
                else:
                    if heads == 1:
                        qh_s, kh_s, vh_s = q_all, k_all, v_all
                    else:
                        rg = [dict(name="ranges", shape=[4, 3], values=[0, 1, 1, 0, h, 1, 0, w_sz, 1, hi * 32, (hi + 1) * 32, 1], kind="tensor_i32")]
                        qh_s = self.add_node(f"{nm}_qs{hi}", "StridedSlice", [q_all], self.add_act_b(f"{nm}_qs{hi}", [1, h, w_sz, 32], ab, copy_enc=self.tensors[q_all]["enc"]), rg)
                        kh_s = self.add_node(f"{nm}_ks{hi}", "StridedSlice", [k_all], self.add_act_b(f"{nm}_ks{hi}", [1, h, w_sz, 32], ab, copy_enc=self.tensors[k_all]["enc"]), rg)
                        vh_s = self.add_node(f"{nm}_vs{hi}", "StridedSlice", [v_all], self.add_act_b(f"{nm}_vs{hi}", [1, h, w_sz, 32], ab, copy_enc=self.tensors[v_all]["enc"]), rg)
                    qn_s = self.add_node(f"{nm}_qn{hi}", "L2Norm", [qh_s], self.add_act_b(f"{nm}_qn{hi}", [1, h, w_sz, 32], ab, sym=True),
                                         [dict(name="axis", value=3, kind="uint"), dict(name="epsilon", value=1e-6, kind="float")])
                    tmp = self.add_static_b(f"{nm}_tmp{hi}", np.array([[[[w["temp"][hi]]]]], dtype=np.float32), ab)
                    qsc_s = self.add_node(f"{nm}_qsc{hi}", "ElementWiseMultiply", [qn_s, tmp], self.add_act_b(f"{nm}_qsc{hi}", [1, h, w_sz, 32], ab, sym=True))
                    kn_s = self.add_node(f"{nm}_kn{hi}", "L2Norm", [kh_s], self.add_act_b(f"{nm}_kn{hi}", [1, h, w_sz, 32], ab, sym=True),
                                         [dict(name="axis", value=3, kind="uint"), dict(name="epsilon", value=1e-6, kind="float")])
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
                    qp, kp, vp = pad_t(qsc_s, f"q{hi}"), pad_t(kn_s, f"k{hi}"), pad_t(vh_s, f"v{hi}")

                pb = self.add_static_b(f"{nm}_pb{hi}", w["prior"][hi].reshape(1, 1, 64, 64), ab)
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
                    sc = self.add_node(f"{nm}_{stag}sc", "MatMul", [qw, kw], self.add_act_b(f"{nm}_{stag}sc", [1, cur_nwin, 64, 64], ab, range_key=f"{nm}_sc{hi}"),
                                       [dict(name="transpose_in1", value=True, kind="bool")])
                    lg = self.add_node(f"{nm}_{stag}lg", "ElementWiseAdd", [sc, pb], self.add_act_b(f"{nm}_{stag}lg", [1, cur_nwin, 64, 64], ab, range_key=f"{nm}_lg{hi}"))
                    pr = self.add_node(f"{nm}_{stag}pr", "Softmax", [lg], self.add_act_b(f"{nm}_{stag}pr", [1, cur_nwin, 64, 64], ab, unit=True),
                                       [dict(name="axis", value=3, kind="uint"), dict(name="beta", value=1.0, kind="float")])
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

        proj_raw = self.add_conv1x1_v2(f"{nm}_proj", atr, w["wproj"], h, w_sz, out_bits=ab, wbits=wa)
        proj = self.maybe_cast(f"{nm}_proju16", proj_raw, sk_b, f"{nm}_proj_c")
        return self.add_node(f"{nm}_end", "ElementWiseAdd", [proj, askip],
                             self.add_act_b(f"{nm}_end", [1, h, w_sz, c], sk_b, role=role))


def export_v2(tag: str, mode: str, W: int, H: int, fw: int, fh: int, ws_raw: dict, fused_all: dict, cal_frames,
              ranges_cache: dict, **cfg):
    out_dir = OUT_BASE / tag
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lvls = tiers.make_levels(fw, fh)
    ckey = (mode, W, H, fw, fh)
    if ckey not in ranges_cache:
        r_map: dict[str, list[float]] = {}
        for nm, src in cal_frames:
            proxy, x0 = tiers.prepare_any(src, W, H, fw, fh, ws_raw)
            if mode == "pure":
                tiers.trace_pure_all42(x0, fused_all, ws_raw, lvls, r_map)
            else:
                _, _, down0 = exp640.run_front_fp32(x0, None, ws_raw)
                exp640.trace_core_b03_b27(down0, fused_all, ws_raw, lvls, r_map)
        ranges_cache[ckey] = r_map
    ranges = {k: list(v) for k, v in ranges_cache[ckey].items()}

    graph_dir = out_dir / "graph"
    b = CompactTeacherV2Builder(graph_dir, ranges, **cfg)
    phases = [0] * 7
    skips = {}

    def blk(bi, x_t, x_rkey, h, w_sz, c, lvl, role=0):
        ph = phases[lvl] % 4
        phases[lvl] += 1
        return b.add_presetb_block_v2(bi, x_t, x_rkey, h, w_sz, c, ph, fused_all[bi],
                                      max_win=192 if c == 32 else 320, role=role)

    if mode == "pure":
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
        st = blk(30, st, "m30_madd", fh, fw, 32, 6)
        out_id = b.add_conv1x1_v2("head", st, ws_raw["head"], fh, fw, out_bits=16, wbits=16, role=2)
        in_enc, out_enc = b.tensors[x_in]["enc"], b.tensors[out_id]["enc"]
    else:
        h1, w1 = lvls[1]
        st = b.add_act("down0_in", [1, h1, w1, 64], role=1)
        in_enc = b.tensors[st]["enc"]
        cur_rk = "down0_in"
        for lvl, f, l, c in [(1, 3, 4, 64), (2, 5, 6, 128), (3, 7, 8, 256), (4, 9, 10, 512)]:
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
        for f, l, lvl, c in [(22, 23, 3, 256), (24, 25, 2, 128), (26, 27, 1, 64)]:
            wu, scu = ws_raw[f"up{f}"]
            low = b.add_conv1x1_v2(f"up{f}", st, wu, lh, lw, out_bits=16, wbits=8)
            sk, sh, sw = skips[lvl]
            st = b.add_merge_up(f"m{f}", low, sk, lh, lw, sh, sw, c, scu)
            st = blk(f, st, f"m{f}_madd", sh, sw, c, lvl)
            st = blk(l, st, f"b{f:02d}_end", sh, sw, c, lvl, role=(2 if l == 27 else 0))
            cur_rk = f"b{l:02d}_end"
            lh, lw = sh, sw
        out_enc = b.tensors[st]["enc"]

    b.save()
    tiers.write_weight_pack_v2(out_dir / "cpu_front_back_weights.bin", mode, W, H, fw, fh, lvls[1][0], lvls[1][1],
                               ws_raw, in_enc, out_enc)
    (out_dir / "session.json").write_text(json.dumps({
        "sdk": str(SDK_DIR),
        "graph": str(graph_dir),
        "graph_options": {"vtcm_mb": 8, "opt_level": 3, "rpc_polling_us": 9999, "dcvs_burst": True},
        "mode": mode, "valid": [W, H], "field": [fw, fh], "cfg": cfg,
    }, indent=2), encoding="utf-8")
    print(f"[export_v2] {tag:28s} | nodes={len(b.nodes):4d} | params={b.param_count/1e6:.2f}M | GOP={2*b.mac_count/1e9:.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None, help="Comma-separated tags to export")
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

    specs = [
        # 0. Control: Pure-Hexagon 384x224 W8A16 + Compact (isolates QKV+L2Norm compaction vs W8A8!)
        ("v2_pure_384_w8a16_compact", "pure", 384, 224, 384, 256,
         dict(abits_core=16, abits_c32=16, abits_skip=16, wbits_vit_ffn=8, wbits_vit_attn=8, fuse_qkv=True, batch_l2norm=True)),
        # 1. Pure-Hexagon 384x224: W8A8_core + U16_c32 + Compact (52.17 dB target!)
        ("v2_pure_384_w8a8core", "pure", 384, 224, 384, 256,
         dict(abits_core=8, abits_c32=16, abits_skip=16, wbits_vit_ffn=8, wbits_vit_attn=8, fuse_qkv=True, batch_l2norm=True)),
        # 2. Pure-Hexagon 384x224: W8A8_all + U16_skip + Compact (42.21 dB, low-spill!)
        ("v2_pure_384_w8a8all", "pure", 384, 224, 384, 256,
         dict(abits_core=8, abits_c32=8, abits_skip=16, wbits_vit_ffn=8, wbits_vit_attn=8, fuse_qkv=True, batch_l2norm=True)),
        # 3. Pure-Hexagon 512x288: W8A8_all + U16_skip + Compact (can 512x288 fit <=16ms Pure Hexagon?!)
        ("v2_pure_512_w8a8all", "pure", 512, 288, 512, 320,
         dict(abits_core=8, abits_c32=8, abits_skip=16, wbits_vit_ffn=8, wbits_vit_attn=8, fuse_qkv=True, batch_l2norm=True)),
        # 4. Hybrid 384x224: W8A8_core + Compact (52.17 dB, super-fast NPU!)
        ("v2_hybrid_384_w8a8", "hybrid", 384, 224, 384, 256,
         dict(abits_core=8, abits_c32=16, abits_skip=16, wbits_vit_ffn=8, wbits_vit_attn=8, fuse_qkv=True, batch_l2norm=True)),
        # 5. Hybrid 640x360: W8A8_core + Compact (full 640x360 teacher!)
        ("v2_hybrid_640_w8a8", "hybrid", 640, 360, 640, 384,
         dict(abits_core=8, abits_c32=16, abits_skip=16, wbits_vit_ffn=8, wbits_vit_attn=8, fuse_qkv=True, batch_l2norm=True)),
        # 6. Clean winner A: Pure-Hexagon 384x224 W8A8 on C=32 + W8A16 on core (NO QKV/L2Norm fusion penalty!)
        ("v2_pure_384_clean_c32a8", "pure", 384, 224, 384, 256,
         dict(abits_core=16, abits_c32=8, abits_skip=16, wbits_vit_ffn=8, wbits_vit_attn=8, fuse_qkv=False, batch_l2norm=False)),
        # 7. Clean winner B: Pure-Hexagon 384x224 W8A8 everywhere + U16 skip (NO QKV/L2Norm fusion penalty!)
        ("v2_pure_384_clean_alla8", "pure", 384, 224, 384, 256,
         dict(abits_core=8, abits_c32=8, abits_skip=16, wbits_vit_ffn=8, wbits_vit_attn=8, fuse_qkv=False, batch_l2norm=False)),
        # 8. Clean winner C: Pure-Hexagon 512x288 W8A8 on C=32 + W8A16 on core (512x288 41 dB Pure Hexagon!)
        ("v2_pure_512_clean_c32a8", "pure", 512, 288, 512, 320,
         dict(abits_core=16, abits_c32=8, abits_skip=16, wbits_vit_ffn=8, wbits_vit_attn=8, fuse_qkv=False, batch_l2norm=False)),
        # 9. Clean winner D: Pure-Hexagon 512x288 W8A8 everywhere + U16 skip (NO QKV/L2Norm fusion penalty!)
        ("v2_pure_512_clean_alla8", "pure", 512, 288, 512, 320,
         dict(abits_core=8, abits_c32=8, abits_skip=16, wbits_vit_ffn=8, wbits_vit_attn=8, fuse_qkv=False, batch_l2norm=False)),
        # 10. GOLDEN Pure-Hexagon 384x224: C=32 FFN=U16 + C=32 Attn=U8 + core=U16 (45.2 dB stone / ~12.5ms!)
        ("v2_pure_384_golden", "pure", 384, 224, 384, 256,
         dict(abits_core=16, abits_c32_ffn=16, abits_c32_attn=8, abits_skip=16, wbits_vit_ffn=8, wbits_vit_attn=8, fuse_qkv=False, batch_l2norm=False)),
        # 11. GOLDEN Pure-Hexagon 512x288: C=32 FFN=U16 + C=32 Attn=U8 + core=U16 (512x288 45 dB Pure Hexagon!)
        ("v2_pure_512_golden", "pure", 512, 288, 512, 320,
         dict(abits_core=16, abits_c32_ffn=16, abits_c32_attn=8, abits_skip=16, wbits_vit_ffn=8, wbits_vit_attn=8, fuse_qkv=False, batch_l2norm=False)),
        # 12. GOLDEN-TURBO Pure-Hexagon 512x288: C=32 FFN=U16 + C=32 Attn=U8 + Core=U8 + Skip=U16 (2x HMX core throughput!)
        ("v2_pure_512_turbo", "pure", 512, 288, 512, 320,
         dict(abits_core=8, abits_c32_ffn=16, abits_c32_attn=8, abits_skip=16, wbits_vit_ffn=8, wbits_vit_attn=8, fuse_qkv=False, batch_l2norm=False)),
        # 13. GOLDEN Pure-Hexagon 640x360 (FULL NATIVE DLSS 5 RESOLUTION!): C=32 FFN=U16 + C=32 Attn=U8 + Core=U16
        ("v2_pure_640_golden", "pure", 640, 360, 640, 384,
         dict(abits_core=16, abits_c32_ffn=16, abits_c32_attn=8, abits_skip=16, wbits_vit_ffn=8, wbits_vit_attn=8, fuse_qkv=False, batch_l2norm=False)),
        # 14. GOLDEN-TURBO Pure-Hexagon 640x360 (FULL NATIVE DLSS 5 RESOLUTION!): C=32 FFN=U16 + C=32 Attn=U8 + Core=U8 + Skip=U16
        ("v2_pure_640_turbo", "pure", 640, 360, 640, 384,
         dict(abits_core=8, abits_c32_ffn=16, abits_c32_attn=8, abits_skip=16, wbits_vit_ffn=8, wbits_vit_attn=8, fuse_qkv=False, batch_l2norm=False)),
        # 15. GOLDEN-TURBO Pure-Hexagon 768x432 (4x pixels vs 384x224!): C=32 FFN=U16 + C=32 Attn=U8 + Core=U8 + Skip=U16
        ("v2_pure_768_turbo", "pure", 768, 432, 768, 448,
         dict(abits_core=8, abits_c32_ffn=16, abits_c32_attn=8, abits_skip=16, wbits_vit_ffn=8, wbits_vit_attn=8, fuse_qkv=False, batch_l2norm=False)),
    ]
    ranges_cache = {}
    for tag, mode, W, H, fw, fh, cfg in specs:
        if want and tag not in want:
            continue
        export_v2(tag, mode, W, H, fw, fh, ws_raw, fused_all, cal_frames, ranges_cache, **cfg)


if __name__ == "__main__":
    main()
