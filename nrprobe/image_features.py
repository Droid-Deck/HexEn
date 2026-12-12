"""First-frame image traversal of the pinned preset-B early encoder.

Uses the recovered packed FP16 lift and PCG/Box-Muller features. Noise
transcendentals and working-body MatMuls are deployment approximations.
No native preset-B boundary validation is implied by this traversal.
"""
import numpy as np
from . import numerics as n
from .blocks import Spec,reference
from .weights import matrix,prior,decode_block

def gaussian(height,width,seed):
    y,x=np.indices((height,width),dtype=np.uint32)
    def pcg(v):
        v=(v>>((v>>28)+np.uint32(4)))^v
        return v*np.uint32(0x108EF2D9)
    with np.errstate(over='ignore'):
        base=(x*np.uint32(0x8DA6B343))^(np.uint32(seed)*np.uint32(0x9E3779B9))^(y*np.uint32(0xD8163841))^np.uint32(0x243F6A88)
        t=pcg(base);h=(t>>np.uint32(22))^t
        def u(a,b):
            t=pcg(h*np.uint32(a)+np.uint32(b))
            return (((t>>np.uint32(30))^(t>>np.uint32(8)))+np.uint32(1)).astype(np.float32)*np.float32(2**-24)
        a,b,c,d=u(0x2C9277B5,0xAC564B05),u(0xFA6DC5F9,0x4712A88E),u(0xCAA5B80D,0x21DD796B),u(0x83232C31,0x3463E0AC)
    ra=np.sqrt(np.float32(-2)*np.log(a));rc=np.sqrt(np.float32(-2)*np.log(c))
    b=b*np.float32(2*np.pi);d=d*np.float32(2*np.pi)
    return n.h(np.stack((ra*np.cos(b),ra*np.sin(b),rc*np.cos(d)),axis=-1))

def decode_lift(raw):
    """nr_graph.cpp's measured packed-half addressing, not a raw reshape."""
    ch=np.arange(32)[:,None];k=np.arange(16)[None,:]
    off=(ch//16)*256+32*(ch%8)+8*((k%8)//2)+4*((ch//8)%2)+(k%2)+2*(k//8)
    assert np.unique(off).size==512
    return np.frombuffer(raw,dtype='<f2',count=512,offset=8208)[off].astype(np.float32).T

def lift(rgb,raw,seed=3108,noise=1.,constant=.125):
    rgb=n.h(np.asarray(rgb,np.float32));height,width=rgb.shape[:2]
    f=np.zeros((height,width,16),np.float32)
    f[...,:3]=n.h(gaussian(height,width,seed)*np.float32(noise));f[...,3]=n.h(constant)
    colour=n.h(n.h(rgb-np.float32(.5))*np.float32(.125))
    f[...,4:7]=colour;f[...,7:10]=colour  # recovered first-frame/no-motion path
    f[...,13:15]=-1  # style/tone/structure zero, automatic masks disabled
    return n.h(f@decode_lift(raw)),f

def c32_weights(raw):
    # Equal-width and downsample records share the body; downsample tail follows.
    half=lambda offset,count:np.frombuffer(raw,'<f2',count,offset).astype(np.float32)
    return dict(w1=matrix(raw,0,32,128),w2=matrix(raw,4096,128,32),
                ffn_scale=half(8208,32),qkv=matrix(raw,8288,32,96),prior=prior(raw,11360,1),
                temperature=np.frombuffer(raw,'<f4',1,19552).copy(),
                projection=matrix(raw,19568,32,32),attn_scale=half(20592,32))

def pool2(raw,publish=False):
    raw=n.h(raw)
    h,w,c=raw.shape
    if h%2 or w%2: raise ValueError('pool expects even working extent')
    a=n.h(raw[0::2,0::2]+raw[0::2,1::2]);b=n.h(raw[1::2,0::2]+raw[1::2,1::2])
    result=n.h(n.h(a+b)*np.float32(.25))
    return n.publish(result) if publish else result

def early_encoder(rgb,assets,deeper=False):
    """Return inputs to b0 and, optionally, b3 with all b0/b1/b2 predecessors."""
    lifted,features=lift(rgb,assets.tensor(0));w0=decode_block(assets,0,'pre')
    states={'features16':features,'block0_input':lifted}
    if deeper:
        s0=Spec(32,*lifted.shape[:2]);r0=reference(lifted,w0,s0,'working')
        b1=pool2(r0['raw_output']);s1=Spec(32,*b1.shape[:2])
        r1=reference(b1,c32_weights(assets.tensor(1)),s1,'working')
        s2=Spec(32,*b1.shape[:2],1);r2=reference(r1['output'],c32_weights(assets.tensor(2)),s2,'working')
        pooled=pool2(r2['raw_output'],publish=True)
        projection=matrix(assets.tensor(2),20656,32,64)
        b3=n.publish(pooled@projection)
        states.update(block1_input=b1,block2_input=r1['output'],block3_input=b3)
    return states

def stats(x):
    a=np.asarray(x);v=a.astype(np.float64)
    return dict(shape=list(a.shape),dtype=str(a.dtype),finite=bool(np.isfinite(a).all()),
        min=float(v.min()),max=float(v.max()),mean=float(v.mean()),std=float(v.std()),
        percentiles=dict(zip(('p01','p50','p99','p999'),np.percentile(v,[1,50,99,99.9]).tolist())),
        abs_gt_448_count=int(np.count_nonzero(np.abs(v)>448)),zero_fraction=float(np.mean(v==0)))
