"""Diagnostic dense-projection arithmetic; never changes the default schedule."""
import numpy as np
from . import numerics as n

PROJECTIONS=('ffn_expand','ffn_contract','qkv_projection','output_projection')

def checked_modes(modes):
    modes=dict(modes or {})
    if set(modes)-set(PROJECTIONS) or any(v not in ('f13','fp32') for v in modes.values()):
        raise ValueError('only the four named C32 projections accept f13/fp32')
    return modes

def fp32_gemm_half(a,b,initial=0.):
    """Ascending K F32 FMA, seed rounded to half, one final half-RNE.

    Float64 computes the exact multiply-add for finite E4 operands and half seed
    in this experiment's range, then rounds once to F32 after EACH product.
    This deliberately does not use BLAS/reassociate or round between K16 groups.
    """
    a=np.asarray(a,np.float32);b=np.asarray(b,np.float32)
    if a.ndim<2 or b.ndim!=2 or a.shape[-1]!=b.shape[0]:raise ValueError('dense shapes')
    outshape=(*a.shape[:-1],b.shape[1]);seed=np.broadcast_to(n.h(initial),outshape)
    flat=a.reshape(-1,a.shape[-1]);out=np.empty((len(flat),b.shape[1]),np.float32)
    seeds=seed.reshape(out.shape)
    for start in range(0,len(flat),2048):
        acc=seeds[start:start+2048].copy()
        for k in range(b.shape[0]):
            acc=(acc.astype(np.float64)+flat[start:start+2048,k,None].astype(np.float64)*b[k,None,:].astype(np.float64)).astype(np.float32)
        out[start:start+2048]=n.h(acc)
    return out.reshape(outshape)

def representation_metrics(actual,expected):
    from .runtime import metrics
    a=np.asarray(actual,np.float32);b=np.asarray(expected,np.float32)
    result=metrics(a,b)
    result.update(bitwise_mismatch_fraction=float(np.mean(a.view(np.uint32)!=b.view(np.uint32))),
        half_representation_changed_fraction=float(np.mean(n.h(a).astype(np.float16).view(np.uint16)!=n.h(b).astype(np.float16).view(np.uint16))),
        e4_representation_changed_fraction=float(np.mean(n.encode(a)!=n.encode(b))))
    return result
