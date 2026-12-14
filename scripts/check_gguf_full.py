"""Independent diagnostic using the original stock operator list in NumPy."""
import argparse
from collections import Counter
import json

import numpy as np

from scripts.gguf_full import GRIDS, compare, gx, save_json
from scripts.run_universal_overlay import resolve_default_bundle


def replay(root, x, quantize=False):
    tensors=[line.split() for line in (root/"tensors.txt").read_text().splitlines()]
    ops=json.loads((root/"graph.json").read_bytes())
    axes=json.loads((root/"axis_scales.json").read_bytes())
    uses=Counter(i for o in ops for i in o["inputs"])
    def shape(t):
        return tuple(map(int,t[7:-1]))
    values={0:x.reshape(shape(tensors[0]))}

    def tensor(i):
        if i in values:
            return values[i]
        t=tensors[i]
        if t[1]!="3" or t[-1]!=f"weights/{t[0]}.bin" or not t[0].replace("_","").isalnum():
            raise ValueError("Unexpected static parameter")
        dtype=("<i" if t[3]=="1" else "<u")+str(max(1,int(t[2])//8))
        raw=np.fromfile(root/t[-1],dtype).reshape(shape(t))
        s=np.array(axes[t[0]]["scales"],np.float32) if t[0] in axes else float(t[4])
        return (raw.astype(np.float32)-int(t[5]))*s

    for op in ops:
        kind=op["type"]
        args=[tensor(i) for i in op["inputs"]]
        a=args[0]
        p={v["name"]:v.get("value",v.get("values")) for v in op["params"]}
        out,=op["outputs"]
        dest=tensors[out]
        expected=shape(dest)
        if kind=="Conv2d":
            groups=p.get("group",1)
            w=args[1][0,0].astype(np.float16).astype(np.float32)
            if groups==1:
                y=a@w
            else:
                y=np.concatenate([v@m for v,m in zip(np.split(a,groups,-1),np.split(w,groups,-1))],-1)
            y+=args[2]
        elif kind=="Reshape":
            y=a.reshape(expected)
        elif kind=="Transpose":
            y=a.transpose(p["perm"])
        elif kind=="Pad":
            y=np.pad(a,np.reshape(p["pad_amount"],(-1,2)))
        elif kind=="StridedSlice":
            y=a[tuple(slice(*s) for s in np.reshape(p["ranges"],(-1,3)))]
        elif kind=="Softmax":
            z=np.exp((a-a.max(axis=-1,keepdims=True))*p["beta"])
            y=z/z.sum(axis=-1,keepdims=True)
        elif kind=="MatMul":
            y=a@(args[1].swapaxes(-1,-2) if p.get("transpose_in1") else args[1])
        elif kind=="Concat":
            y=np.concatenate(args,axis=p["axis"])
        elif kind=="L2Norm":
            y=a/np.maximum(np.linalg.norm(a,axis=p["axis"],keepdims=True),p["epsilon"])
        elif kind=="ElementWiseAdd":
            y=a+args[1]
        elif kind=="ElementWiseMultiply":
            y=a*args[1]
        elif kind=="Gelu":
            y=0.5*a*(1+np.tanh(0.79788456*a*(1+0.044715*a*a)))
        elif kind=="Sigmoid":
            y=1/(1+np.exp(-np.clip(a,-80,80)))
        elif kind=="Convert":
            y=a
        elif kind=="PoolAvg2d":
            y=(a[:,::2,::2]+a[:,1::2,::2]+a[:,::2,1::2]+a[:,1::2,1::2])*0.25
        elif kind=="ResizeNearestNeighbor":
            y=a.repeat(2,1).repeat(2,2)
        else:
            raise ValueError(kind)
        if y.shape!=expected:
            raise ValueError(f"{op['name']} produced {y.shape} instead of {expected}")
        if quantize:
            scale,zp=float(dest[4]),int(dest[5])
            y=(np.clip(np.rint(y/scale)+zp,0,2**int(dest[2])-1)-zp)*scale
        values[out]=y
        for i in op["inputs"]:
            uses[i]-=1
            if not uses[i]:
                values.pop(i,None)
    return y.reshape(-1,4)


def check(preset,width,emulate):
    base=gx.OUT/f"full-{preset}-{width}"
    bundle=resolve_default_bundle("unified_preseta" if preset=="a" else "unified")
    def load(suffix):
        return np.fromfile(base.with_name(base.name+"-"+suffix+".f32"),"<f4")
    x=load("input")
    root=bundle/f"graphs/g_{width}"
    measured=load("cpu").reshape(-1,4)
    qnn=load("qnn").reshape(-1,4)
    report={}
    for rounded in ([False,True] if emulate else [False]):
        ref=replay(root,x,rounded)
        label="rounded" if rounded else "float"
        report[label]=dict(ggml=compare(measured,ref),qnn=compare(qnn,ref))
        for backend,d in report[label].items():
            print(preset,width,label,backend,"RMSE",round(d["rmse"],6),
                  "correlations",np.round(d["correlation"],5),flush=True)
    save_json(base.with_suffix(".check.json"),report)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--width",type=int,choices=tuple(GRIDS),default=320)
    ap.add_argument("--rounded",action="store_true",help="Also estimate the effects of activation rounding")
    args=ap.parse_args()
    for preset in "ab":
        check(preset,args.width,args.rounded)
