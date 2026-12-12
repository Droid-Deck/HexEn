"""Opt-in exact lane-vectorized sum64, confined to the retained lookup tail."""
from types import SimpleNamespace
from .numerics import h
from . import numerics as original_n
from .tail_e4_lookup import make_tail as make_lookup_tail, clone


def sum64_lanes(e):
    """Same physical-key order and half-rounding tree; eight lanes together."""
    b = [h(e[..., j:j+8] + e[..., j+8:j+16]) for j in (0, 16, 32, 48)]
    t = h(h(h(b[0] + b[1]) + b[2]) + b[3])
    even = h(h(h(t[..., 0] + t[..., 2]) + t[..., 4]) + t[..., 6])
    odd = h(h(h(t[..., 1] + t[..., 3]) + t[..., 5]) + t[..., 7])
    return h(even + odd)


def make_tail(original_tail):
    baseline = make_lookup_tail(original_tail)
    numeric = SimpleNamespace(**vars(baseline.numeric))
    numeric.sum64 = sum64_lanes
    attention = clone(baseline.attention, n=numeric)
    offline = SimpleNamespace(**vars(baseline.tail.__globals__['o']))
    offline.attention = attention
    tail = clone(baseline.tail, o=offline)
    proof = dict(lookup=baseline.proof,only_numeric_binding='sum64',
        original_sum64_unchanged=baseline.numeric.sum64 is original_n.sum64,
        attention_code_identical=attention.__code__ is baseline.attention.__code__,
        tail_code_identical=tail.__code__ is baseline.tail.__code__,
        h_identity=h is original_n.h,original_h_calls=63,vector_h_calls=14,
        tree='For each key k=0..7, four H(e[k+j]+e[k+j+8]) for j0,16,32,48; H(H(H(b0+b1)+b2)+b3). Same H(H(H(t0+t2)+t4)+t6), odd1,3,5,7, then H(even+odd).')
    assert all(proof[k] for k in ['original_sum64_unchanged','attention_code_identical','tail_code_identical','h_identity'])
    return SimpleNamespace(tail=tail,attention=attention,numeric=numeric,table=baseline.table,proof=proof)
