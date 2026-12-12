"""Readable NumPy transcription of pinned numeric.h/reference.cpp.

Values live in float32/64 containers; explicit h()/publish() define the grids.
This is a slow validation path, never a throughput prediction for Qualcomm.
"""
from functools import lru_cache
import struct
from pathlib import Path
import numpy as np


def h(x):
    with np.errstate(over="ignore", invalid="ignore"):
        return np.asarray(x).astype(np.float16).astype(np.float32)


def decode(codes):
    c = np.asarray(codes, dtype=np.uint8)
    e, m = (c.astype(np.int32) >> 3) & 15, c & 7
    v = np.where(e == 0, m * 2.0**-9, (1 + m / 8.0) * np.exp2(e - 7))
    v = np.where((c & 127) == 127, 0.0, v)
    return np.copysign(v, np.where(c & 128, -1.0, 1.0)).astype(np.float32)


@lru_cache(None)
def encode_table():
    bits = np.arange(65536, dtype=np.uint16)
    with np.errstate(invalid='ignore'):
        x = bits.view(np.float16).astype(np.float32)
    grid = decode(np.arange(127, dtype=np.uint8)).astype(np.float64)
    with np.errstate(invalid='ignore'):
        a = np.minimum(np.abs(x.astype(np.float64)), 448)
    pos = np.searchsorted(grid, a).clip(0, 126)
    lo = np.maximum(pos - 1, 0)
    dl, dh = a - grid[lo], grid[pos] - a
    out = np.where((dl < dh) | ((dl == dh) & ((lo & 1) == 0)), lo, pos)
    out = out.astype(np.uint8) | ((bits >> 8) & 128).astype(np.uint8)
    out[np.isnan(x)] = 0
    return out


def encode(x):
    with np.errstate(over="ignore", invalid="ignore"):
        bits = np.asarray(x).astype(np.float16).view(np.uint16)
    return encode_table()[bits]


def publish(x):
    return decode(encode(x))


def silu(x):
    # Fused multiply/add is evaluated in f64 before a single half rounding.
    original = h(x).astype(np.float64)
    bounded = np.clip(original, -4, 4)
    p = h(-0.055908203125 * np.abs(bounded) + 0.447265625)
    p = h(bounded * p.astype(np.float64) + 0.89453125)
    return h(original * p)


def exp_weight(x, global_attention=False):
    x = h(x).astype(np.float64)
    if global_attention:
        a, b = float(h(0.08953946828842163)), float(h(1.7093614339828491))
        affine = np.clip(h(x * a + b), 1.439453125, 1.9775390625)
        bits = affine.astype(np.float16).view(np.uint16)
        out = ((bits.astype(np.uint32) << 4) + 0x4000) & 65535
    else:
        affine = np.clip(h(x * 0.044921875 + 1.30078125), 1.03125, 1.5693359375)
        bits = affine.astype(np.float16).view(np.uint16)
        out = ((bits.astype(np.uint32) << 5) ^ 0x8000) & 65535
    return out.astype(np.uint16).view(np.float16).astype(np.float32)


def exponent(x, minimum):
    # Match source's exponent of a subnormal (clamped, not frexp's normalized exponent).
    bits = np.abs(np.asarray(x, dtype=np.float32)).view(np.uint32)
    return np.maximum(((bits >> 23) & 255).astype(np.int32) - 127, minimum)


def fdpa(a, b, accumulator=0.0):
    """16 E4M3 products along last axis, with broadcast incoming accumulator."""
    a, b = np.broadcast_arrays(np.asarray(a, np.float64), np.asarray(b, np.float64))
    acc = np.broadcast_to(np.asarray(accumulator, np.float64), a.shape[:-1])
    e = np.where((a != 0) & (b != 0), exponent(a, -6) + exponent(b, -6), -21)
    maximum = np.maximum(np.max(e, axis=-1), np.where(acc != 0, exponent(acc, -14), -21))
    scale = np.exp2(13 - maximum)
    with np.errstate(invalid="ignore", over="ignore"):
        units = np.trunc(acc * scale) + np.sum(np.trunc(a * b * scale[..., None]), axis=-1)
        result = h(units / scale)
    return np.where(np.isfinite(acc), result, acc).astype(np.float32)


def gemm(a, b, initial=0.0, partition=0):
    """Seeded FP8 GEMM, two F13 groups per k32, optional native split-K.

    Natural channel order is valid after weight K unswizzle: it stays within
    each 16-product group. Chunking bounds temporary memory, not K reassociation.
    """
    a, b = np.asarray(a), np.asarray(b)
    if a.shape[-1] != b.shape[-2] or a.shape[-1] % 16:
        raise ValueError("reference GEMM requires matching K divisible by 16")
    if partition and (partition%16 or a.shape[-1]%partition):
        raise ValueError('split-K partition must divide K and be a multiple of 16')
    batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    a = np.broadcast_to(a, batch + a.shape[-2:])
    b = np.broadcast_to(b, batch + b.shape[-2:])
    shape = batch + (a.shape[-2], b.shape[-1])
    seed = np.broadcast_to(h(initial), shape)
    out = np.empty(shape, np.float32)
    for row in range(0, shape[-2], 32):
        for col in range(0, shape[-1], 32):
            acc = seed[..., row:row+32, col:col+32].copy()
            total = None
            for k in range(0, a.shape[-1], 16):
                aa = a[..., row:row+32, k:k+16][..., :, None, :]
                bb = b[..., k:k+16, col:col+32].swapaxes(-1, -2)[..., None, :, :]
                acc = fdpa(aa, bb, acc)
                if partition and (k + 16) % partition == 0:
                    total = acc.copy() if total is None else h(total + acc)
                    acc = np.zeros_like(acc)
            out[..., row:row+32, col:col+32] = total if partition else acc
    return out


def normalize(x, scale=1, global_attention=False, query=True, publication=True):
    x = h(x)
    high = h(x[..., 16:] * x[..., 16:])
    if global_attention:
        low = x[..., :16] * x[..., :16]  # f32 low square as in shader
        r = h(low + high)
    else:
        r = h(x[..., :16].astype(np.float64)**2 + high)
    for stride in (8, 4, 2, 1):
        r = h(r[..., :stride] + r[..., stride:2*stride])
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = h(1 / np.sqrt(r))
        v = h(x * inv)
        if global_attention and query:
            v = h(v * h(np.sqrt(32)))
        result=h(v * h(scale))
        return publish(result) if publication else result


def sum64(e):
    """Input keys must already be in physical 4x4-tile order."""
    t = []
    for key in range(8):
        b = [h(e[..., key+j] + e[..., key+j+8]) for j in (0, 16, 32, 48)]
        t.append(h(h(h(b[0] + b[1]) + b[2]) + b[3]))
    even = h(h(h(t[0] + t[2]) + t[4]) + t[6])
    odd = h(h(h(t[1] + t[3]) + t[5]) + t[7])
    return h(even + odd)


def fixture_sections(path):
    raw = Path(path).read_bytes()
    if raw[:8] != b"NRNUM001":
        raise ValueError("not the pinned numerical fixture")
    count, = struct.unpack_from("<I", raw, 8)
    sections, pos = {}, 12
    for _ in range(count):
        tag, length = struct.unpack_from("<4sI", raw, pos)
        sections[tag.decode()] = raw[pos+8:pos+8+length]
        pos += 8 + length
    if pos != len(raw):
        raise ValueError("unexpected fixture trailing bytes")
    return sections
