"""Logical HWC block reference. Native packed storage is handled by weights.py.

faithful: literal E4M3/half/F13 schedule, slow and validated at primitive level.
working: restored cubic activation with remaining deployment approximations.
deploy: retained historical sigmoid approximation, explicit opt-in.
"""
from dataclasses import dataclass, asdict
import numpy as np
from . import numerics as n

PHASES = ((0, 0), (4, 4), (4, 0), (0, 4))


@dataclass(frozen=True)
class NumericsPolicy:
    """Controlled restorations; native operator categories include intrinsic half steps.

    half_boundaries adds half rounding at the remaining operator boundaries.
    f13_gemm includes seeded accumulation and the native split-K schedule.
    These are interacting numerical categories, not additive error components.
    """
    publications: bool = False
    cubic_silu: bool = False
    native_normalization: bool = False
    native_softmax: bool = False
    half_boundaries: bool = False
    f13_gemm: bool = False

    @classmethod
    def faithful(cls):
        return cls(**dict.fromkeys(cls.__dataclass_fields__, True))


@dataclass
class Spec:
    channels: int = 32
    height: int = 8
    width: int = 8
    phase: int = 0
    global_attention: bool = False

    def __post_init__(self):
        if self.channels not in (32, 64, 128, 256, 1024):
            raise ValueError("implemented representatives: 32/64/128/256 window or 1024 global")
        if self.global_attention != (self.channels == 1024):
            raise ValueError("1024 channels belongs to global ViT, others to window attention")
        if min(self.height, self.width) < 1 or self.phase not in range(4):
            raise ValueError("invalid geometry/phase")

    @property
    def shape(self):
        return (self.height, self.width, self.channels)


def synthetic_weights(s, seed=3108):
    rng, c = np.random.default_rng(seed), s.channels
    def matrix(k, out):
        return n.publish(rng.normal(0, 0.12 / np.sqrt(k), (k, out)))
    w = {"qkv": matrix(c, 3*c), "projection": matrix(c, c),
         "ffn_scale": np.ones(c, np.float32), "attn_scale": np.ones(c, np.float32),
         "temperature": np.full(c//32, 2.0, np.float32)}
    if c in (32, 1024):
        hidden = 128 if c == 32 else 4096
        w.update(w1=matrix(c, hidden), w2=matrix(hidden, c))
    else:
        for e in range(c//32):
            w[f"w1_{e}"] = matrix(c, 128)
            w[f"w2_{e}"] = matrix(128, 32)
        w["w3"] = matrix(c, c)
    if not s.global_attention:
        w["prior"] = n.h(rng.normal(0, 0.03, (c//32, 64, 64)))
    return w


def window_pack(x, s):
    sy, sx = PHASES[s.phase][1], PHASES[s.phase][0]
    nh, nw = (s.height+sy+7)//8, (s.width+sx+7)//8
    pad = ((sy, nh*8-s.height-sy), (sx, nw*8-s.width-sx)) + ((0, 0),)*(x.ndim-2)
    y = np.pad(x, pad)
    tail = x.shape[2:]
    return y.reshape(nh, 8, nw, 8, *tail).transpose(0, 2, 1, 3, *range(4, 4+len(tail))).reshape(nh*nw, 64, *tail)


def window_unpack(x, s):
    sx, sy = PHASES[s.phase]
    nh, nw = (s.height+sy+7)//8, (s.width+sx+7)//8
    y = x.reshape(nh, nw, 8, 8, s.channels).transpose(0, 2, 1, 3, 4).reshape(nh*8, nw*8, s.channels)
    return y[sy:sy+s.height, sx:sx+s.width]


def physical_order():
    return np.array(sorted(range(64), key=lambda t: (t//32)*32 + ((t%8)//4)*16 + ((t//8)%4)*4 + t%4))


def reference(x, w, s, mode="working", ffn_skip=None, policy=None, trace=None, projection_arithmetic=None):
    from .projection_math import checked_modes,fp32_gemm_half
    projection_arithmetic=checked_modes(projection_arithmetic)
    if projection_arithmetic and (s.channels!=32 or mode!='faithful' or policy is not None):
        raise ValueError('projection diagnostic requires the C32 faithful schedule candidate')
    p = policy if policy is not None else (NumericsPolicy.faithful() if mode=='faithful' else NumericsPolicy(cubic_silu=mode=='working'))
    if mode not in ("faithful", "deploy", "working") or tuple(x.shape) != s.shape:
        raise ValueError("invalid reference mode or input shape")
    c, heads = s.channels, s.channels//32
    if ffn_skip is not None and tuple(ffn_skip.shape)!=s.shape:
        raise ValueError('raw f16 FFN skip shape mismatch')
    rnd = n.h if p.half_boundaries else lambda v: v
    pub = n.publish if p.publications else rnd
    x = pub(np.asarray(x, np.float32))
    def capture(name, value):
        if trace is not None: trace[name]=np.asarray(value).copy()
        return value
    capture('input_published',x)
    def mm(a, b, seed=0.0, partition=0, name=None):
        if projection_arithmetic.get(name)=='fp32':return fp32_gemm_half(a,b,seed)
        return n.gemm(a, b, seed, partition) if p.f13_gemm else rnd(a @ b + seed)
    def act(v):
        return n.silu(v) if p.cubic_silu else rnd(v / (1 + np.exp(-v)))
    skip_source=x if ffn_skip is None else n.h(ffn_skip)
    skip = rnd(skip_source * w["ffn_scale"])
    if c in (32, 1024):
        hidden = pub(capture('ffn_activation',act(capture('ffn_expand',mm(x, w["w1"],name='ffn_expand')))))
        capture('ffn_hidden_published',hidden)
        y = mm(hidden, w["w2"], skip, 1024 if s.global_attention else 0,name='ffn_contract')
    else:
        paths=[]
        for e in range(c//32):
            expanded=capture(f'ffn_expand_{e}',mm(x,w[f'w1_{e}']))
            activated=capture(f'ffn_activation_{e}',act(expanded))
            published=capture(f'ffn_hidden_published_{e}',pub(activated))
            contracted=capture(f'ffn_contract_{e}',mm(published,w[f'w2_{e}']))
            paths.append(capture(f'ffn_path_published_{e}',pub(contracted)))
        y = mm(np.concatenate(paths, axis=-1), w["w3"], skip)
    capture('ffn_raw',y)
    yq = pub(y)
    capture('ffn_published',yq)
    raw_qkv = mm(yq, w["qkv"], partition=512 if s.global_attention else 0,name='qkv_projection').reshape(s.height, s.width, heads, 3, 32)
    capture('projected_qkv',raw_qkv)
    # Zero padding occurs AFTER projection/normalization. No cyclic roll or mask.
    q, k, v = (raw_qkv[..., i, :] for i in range(3))
    scale = w["temperature"].reshape(1, 1, heads, 1)
    if p.native_normalization:
        q = n.normalize(q, scale, s.global_attention, publication=p.publications)
        k = n.normalize(k, global_attention=s.global_attention, query=False, publication=p.publications)
        v = pub(v)
    else:
        q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12) * scale
        k = k / np.maximum(np.linalg.norm(k, axis=-1, keepdims=True), 1e-12)
        if s.global_attention:
            q = q * np.float32(np.sqrt(32))
        q,k,v = (pub(z) for z in (q,k,v))
    normalized = np.stack((q, k, v), axis=-2)
    capture('normalized_qkv',normalized)
    if s.global_attention:
        tokens = s.height*s.width
        q, k, v = (z.reshape(1, tokens, heads, 32).transpose(0, 2, 1, 3) for z in (q, k, v))
        if p.native_softmax:
            pad = (-tokens) % 64
            k, v = (np.pad(z, ((0,0),(0,0),(0,pad),(0,0))) for z in (k,v))
        prior = 0
    else:
        q, k, v = (window_pack(z, s).transpose(0, 2, 1, 3) for z in (q, k, v))
        order = physical_order() if p.native_softmax else np.arange(64)
        k, v = k[..., order, :], v[..., order, :]
        prior = w["prior"][..., order]
    scores = mm(q, k.swapaxes(-1, -2), prior)
    capture('scores',scores)
    if p.native_softmax:
        exp = n.exp_weight(scores, s.global_attention)
        if s.global_attention:
            total = np.zeros(exp.shape[:-1], np.float32)
            for base in range(0, exp.shape[-1], 64):
                total = n.h(total + n.sum64(exp[..., base:base+64]))
            total = n.h(total - n.h(n.exp_weight(0, True) * pad))
            probability = pub(exp)
            attended = pub(n.h(mm(probability, v) * n.h(1/total)[..., None]))
        else:
            probability = pub(n.h(exp * n.h(1/n.sum64(exp))[..., None]))
            attended = pub(mm(probability, v))
    else:
        exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probability = pub(exp / exp.sum(axis=-1, keepdims=True))
        attended = pub(mm(probability, v))
    capture('probability',probability)
    attended = attended.transpose(0, 2, 1, 3).reshape(-1, attended.shape[-2], c)
    attended = attended.reshape(s.shape) if s.global_attention else window_unpack(attended, s)
    capture('attended',attended)
    attn_skip = y if c == 32 else yq
    seed = rnd(attn_skip * w["attn_scale"])
    raw = mm(attended, w["projection"], seed, 256 if s.global_attention else 0,name='output_projection')
    capture('raw_output',raw)
    output=capture('output',pub(raw))
    return {"ffn_raw": y, "ffn_published": yq, "normalized_qkv": normalized,
            "attended": attended, "raw_output": raw, "output": output}


def geometry(width, height):
    def align(v, a): return (v+a-1)//a*a
    def field_align(v):
        reductions = 0
        for level in range(6):
            half = align((v+1)//2, 4)
            reductions += int(half < v) + int(level == 0 and half % 8 != 0)
            v = half
        return 1 << reductions
    if min(width, height) < 1:
        raise ValueError("positive dimensions required")
    aw, ah = field_align(width), field_align(height)
    fw, fh = max(320, align(width, aw)), max(320, align(height, ah))
    if fw % (4*aw) == fh % (4*ah) == 0:
        fw += aw
    levels, w, h = [], fw, fh
    for _ in range(6):
        w, h = align((w+1)//2, 4), align((h+1)//2, 4)
        levels.append([w, h])
    if any(v % 8 for v in levels[0]):
        raise ValueError("upstream refuses this tiny size due to decoder crop")
    return {"valid": [width, height], "field": [fw, fh], "levels": levels}
