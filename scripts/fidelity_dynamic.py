"""Private signed schedules for the two entry consumers and the last merge."""
from copy import deepcopy
import numpy as np

from scripts.fidelity_c32 import attrs,shape,encoding,require,symmetric,encode,digest


def pool_contract(g):
    start=g.op["b00_end"]
    pool=g.op["pool0_pool"]
    raw=start["outputs"][0]
    p=attrs(pool)
    require(pool["type"]=="PoolAvg2d" and pool["inputs"]==[raw] and p["filter_size"]==p["stride"]==[2,2]
            and not any(p["pad_amount"]) and not p["count_pad_for_edges"],"Unknown pool semantics")
    consumers=[n for n in g.uses[raw] if n!=pool]
    if len(consumers)>1:
        # A512 already splits the decoder merge. Each raw slice must
        # publish a disjoint portion to the same adapter scale.
        _,h,w,c=shape(g.ts[raw])
        start=0
        coeff=set()
        for n in consumers:
            require(n["type"]=="StridedSlice" and n["inputs"]==[raw],"Unknown raw skip use")
            out,=n["outputs"]
            stop=start+shape(g.ts[out])[1]
            require(attrs(n)["ranges"]==[0,1,1,start,stop,1,0,w,1,0,c,1]
                    and encoding(g.ts[out])==encoding(g.ts[raw]),"Changed shortcut tile")
            mul,=g.uses[out]
            require(mul["type"]=="ElementWiseMultiply" and mul["inputs"][0]==out,
                    "Unknown tiled merge")
            coeff.add(mul["inputs"][1])
            start=stop
        require(start==h and len(coeff)==1,"Tiled adapter coverage or scales changed")
        return raw,raw,pool,None
    other,=consumers
    published=raw
    if other["type"]=="Convert":
        published=other["outputs"][0]
        other,=g.uses[published]
    require(other["type"]=="ElementWiseMultiply" and other["inputs"][0]==published,
            "Unexpected shortcut")
    return raw,published,pool,other


def d4(g):
    """Split the post-projection, raw add and pool into the same nonoverlapping strips.
    Keep the full raw adapter, including the original Convert in B.
    """
    g.index()
    raw,_,pool,_=pool_contract(g)
    join=g.op["b00_scat0"]
    end=g.op["b00_end"]
    ptr=join["outputs"][0]
    proj,=g.uses[ptr]
    require(join["type"]=="Concat" and attrs(join)["axis"]==1 and
            proj["type"]=="Conv2d" and proj["inputs"][0]==ptr,"Unsupported entry layout")
    g.matrix(proj)
    out=proj["outputs"][0]
    path=[proj]
    if out not in end["inputs"]:
        cast,=g.uses[out]
        require(cast["type"]=="Convert","Unexpected post projection")
        path.append(cast)
        out=cast["outputs"][0]
    require(end["inputs"][0]==out and g.uses[out]==[end],"Extra consumer")
    skip=end["inputs"][1]
    _,height,width,c=shape(g.ts[raw])
    require(height%2==width%2==0 and c==32,"Unsupported D4 extent")
    slices=[]
    full=[]
    half=[]
    offset=0
    for i,strip in enumerate(join["inputs"]):
        _,h,w,d=shape(g.ts[strip])
        require(w==width and d==c and h%8==0 and encoding(g.ts[strip])==encoding(g.ts[ptr]),
                "Partial cell or unexpected encoding")
        tag=f"d4_{i}_"
        def tile(label,t,small=False):
            return g.new(tag+label,t,(1,h//2,w//2,32) if small else (1,h,w,32))
        y=strip
        for n in path:
            dest=tile(n["name"],n["outputs"][0])
            slices.append(dict(n,name=tag+n["name"],inputs=[y,*n["inputs"][1:]],outputs=[dest]))
            y=dest
        r=tile("res",skip)
        ranges=[0,1,1,offset,offset+h,1,0,w,1,0,32,1]
        slices.append(dict(name=tag+"res",type="StridedSlice",inputs=[skip],outputs=[r],
            params=[dict(name="ranges",shape=[4,3],values=ranges,kind="tensor_i32")]))
        total=tile("raw",raw)
        low=tile("avg",pool["outputs"][0],True)
        slices.extend([dict(end,name=tag+"raw",inputs=[y,r],outputs=[total]),
                       dict(pool,name=tag+"avg",inputs=[total],outputs=[low])])
        full.append(total)
        half.append(low)
        offset+=h
    require(offset==height,"Incomplete raw adapter")
    slices.extend([dict(join,name="d4_publish",inputs=full,outputs=[raw]),
                   dict(join,name="d4_pool",inputs=half,outputs=pool["outputs"])])
    g.nodes=[part for n in g.nodes for part in
             (slices if n is join else [] if n in [end,pool,*path] else [n])]
    return dict(pool="D4",tiles=len(full),height=height,raw_adapter=True,attention_evaluations=1)


def adapter(g,mode):
    """Use T in both FFN paths and inverse T in both decoder contributions."""
    g.index()
    _,pub,pool,skip=pool_contract(g)
    require(skip is not None,"Tiled decoder compensation requires a separate adapter transform")
    merge,=g.uses[skip["outputs"][0]]
    up=g.producer[merge["inputs"][0]]
    dec=g.producer[up["inputs"][0]]
    require(merge["type"]=="ElementWiseAdd" and merge["inputs"][1]==skip["outputs"][0] and
            up["type"]=="ResizeNearestNeighbor" and dec["type"]=="ElementWiseAdd" and
            g.uses[dec["outputs"][0]]==[up] and g.uses[up["outputs"][0]]==[merge],
            "Decoder side consumer")
    proj,res=[g.producer[i] for i in dec["inputs"]]
    fskip,w1=sorted(g.uses[merge["outputs"][0]],key=lambda n:n["type"],reverse=True)
    require(fskip["type"]==res["type"]=="ElementWiseMultiply" and
            all(g.uses[n["outputs"][0]]==[dec] for n in (proj,res)),"Extra decoder path")
    scale=g.weight(skip["inputs"][1]).reshape(32)
    require(mode in ("M1","M2") and np.isfinite(scale).all(),"Invalid scale")
    t=scale if mode=="M1" else np.where((abs(scale)>=.5)&(abs(scale)<=2.),scale,1.)
    condition=float(abs(t).max()/max(1e-12,abs(t).min()))
    require(min(abs(t))>=1/32 and condition<128,"Ill-conditioned inverse")
    def constant(node,factor):
        old=node["inputs"][1]
        arr=g.weight(old)*factor
        bits=int(g.ts[old][2])
        low=min(float(arr.min()),0.)
        high=max(float(arr.max()),0.)
        quantum=max(1e-12,(high-low)/(2**bits-1))
        z=round(-low/quantum)
        buf=np.clip(np.rint(arr/quantum)+z,0,2**bits-1).astype("<u"+str(bits//8))
        node["inputs"][1]=g.static(node["name"]+"_scaled",buf,bits,quantum,None,False,z)
    def replace(n,m):
        return g.projection(n["name"]+"_scaled",n,n["inputs"][0],m,int(g.ts[n["inputs"][1]][2]),
                            n["outputs"][0])
    swaps={proj["name"]:replace(proj,g.matrix(proj)/t),
           w1["name"]:replace(w1,t[:,None]*g.matrix(w1))}
    constant(res,1/t)
    constant(fskip,t)
    if mode=="M1":
        merge["inputs"][1]=pub
    else:
        constant(skip,1/t)
    # Conservative frozen-range control. Both signs of T are legal.
    from scripts.fidelity_c32 import bound
    for op in [res,proj,dec,up,merge]+([skip] if mode=="M2" else []):
        output=g.ts[op["outputs"][0]]
        encode(output,symmetric(int(output[2]),bound(output)/min(abs(t))))
    g.nodes=[swaps.get(n["name"],n) for n in g.nodes if not (mode=="M1" and n is skip)]
    return dict(adapter=mode,condition=condition,minimum=float(min(abs(t))),maximum=float(max(abs(t))),
                changed=int((t!=1).sum()),scale_sha=digest(t),removed_multiply=mode=="M1",
                common_boundary=w1["outputs"][0],pool_unchanged=pool["name"])


def apply(g,spec):
    result=[]
    if spec.adapter!="M0":
        result.append(adapter(g,spec.adapter))
    if spec.pooling=="D4":
        result.append(d4(g))
    return result
