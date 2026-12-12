"""Independent references for native unseeded GEMM and post-seed publication."""
import numpy as np
from . import numerics as n
from .projection_math import representation_metrics

def scalar_gemm(a,b,seed=0.,half_each=False):
    a=np.asarray(a,np.float32);b=np.asarray(b,np.float32);out=np.empty((len(a),b.shape[1]),np.float32)
    initial=np.broadcast_to(np.asarray(seed,np.float32),out.shape)
    for start in range(0,len(a),2048):
        acc=initial[start:start+2048].copy()
        for k in range(a.shape[1]):
            v=acc.astype(np.float64)+a[start:start+2048,k,None].astype(np.float64)*b[k,None,:].astype(np.float64)
            acc=n.h(v) if half_each else v.astype(np.float32)
        out[start:start+2048]=acc
    return out

def metrics(actual,expected):
    a=np.asarray(actual,np.float32);b=np.asarray(expected,np.float32);valid=np.isfinite(a)&np.isfinite(b)
    if valid.all():return representation_metrics(a,b)
    subset=representation_metrics(a[valid],b[valid]) if valid.any() else None
    result=dict(finite=False,finite_subset_metrics=subset,rmse=None,reference_rms=None,normalized_rmse=None,max_abs=None,
        bitwise_mismatch_fraction=float(np.mean(a.view(np.uint32)!=b.view(np.uint32))),
        e4_representation_changed_fraction=float(np.mean(n.encode(a)!=n.encode(b))))
    result.update(all_elements_finite=False,finite_compared_count=int(valid.sum()),total_count=a.size,
        nonfinite_pattern_mismatches=int(np.count_nonzero((np.isnan(a)!=np.isnan(b))|(np.isposinf(a)!=np.isposinf(b))|(np.isneginf(a)!=np.isneginf(b)))))
    return result

def publish(raw,kind):
    with np.errstate(all='ignore'):return n.publish(n.silu(raw)) if kind=='expand' else n.publish(raw)
