"""Exact Preset A interior scheduling experiments on exported U16 graph copies."""
from collections import defaultdict
import math

from scripts.fidelity_c32 import attrs, shape, dims
from scripts.tune_npu_strips import require


def channels(ts,index):
    return shape(ts[index])[-1]


def split_heads(nodes,ts,widths):
    """One Split per complete set of channel slices. Keep the original tensor IDs."""
    groups=defaultdict(list)
    for node in nodes:
        if node["type"]=="StridedSlice":
            idx,=node["inputs"]
            if channels(ts,idx) in widths and channels(ts,node["outputs"][0])==32:
                groups[idx].append(node)
    require(groups,"No head groups")
    replacements={}
    for idx,ops in groups.items():
        src=ts[idx]
        batch,h,w,c=shape(src)
        require(batch==1 and src[2:4]==["16","0"] and len(ops)*32==c,"Unexpected split source")
        outs=[]
        for i,op in enumerate(ops):
            out,=op["outputs"]
            require(attrs(op)["ranges"]==[0,1,1,0,h,1,0,w,1,32*i,32*(i+1),1] and
                    shape(ts[out])==(1,h,w,32) and src[2:6]==ts[out][2:6],"Noncontiguous or requantizing head")
            outs.append(out)
            replacements[op["name"]]=[]
        replacements[ops[0]["name"]]=[dict(name=ops[0]["name"]+"_split",type="Split",inputs=[idx],
            outputs=outs,params=[dict(name="axis",kind="uint",value=3),
            dict(name="split_index",kind="tensor_u32",shape=[len(outs)-1],values=list(range(32,c,32)))])]
    nodes[:]=[o for n in nodes for o in replacements.get(n["name"],[n])]


def late_skip(nodes,ts,widths):
    """Delay residual multiplication until the add. Keep every operator unchanged."""
    uses=defaultdict(list)
    for op in nodes:
        for i in op["inputs"]:
            uses[i].append(op)
    for n in list(nodes):
        if n["name"].endswith(("_fskip","_askip")) and channels(ts,n["outputs"][0]) in widths:
            out,=n["outputs"]
            require(n["type"]=="ElementWiseMultiply" and len(uses[out])==1 and
                    uses[out][0]["type"]=="ElementWiseAdd","Unexpected residual path")
            nodes.remove(n)
            nodes.insert(nodes.index(uses[out][0]),n)


def movement(nodes,ts):
    """Logical operator I/O and peak live bytes in serialized graph order, excluding static weights."""
    sizes=[math.prod(shape(t))*int(t[2])//8 if t[1]!="3" else 0 for t in ts]
    writes=defaultdict(int)
    reads=defaultdict(int)
    last={i:k for k,n in enumerate(nodes) for i in n["inputs"]}
    born={i for n in nodes for i in n["outputs"]}
    live=sum(sizes[i] for i in last if i not in born)
    peak=live
    for k,n in enumerate(nodes):
        write=sum(sizes[i] for i in n["outputs"])
        writes[n["type"]]+=write
        reads[n["type"]]+=sum(sizes[i] for i in n["inputs"])
        live+=write
        peak=max(peak,live)
        live-=sum(sizes[i] for i in set(n["inputs"]) if last[i]==k)
    return dict(nodes=len(nodes),peak=peak,reads=dict(reads),writes=dict(writes))


def joint_pack(nodes,ts,src,limit):
    """Commute zero-preserving pointwise Q/K/V with a common window permutation."""
    by_name={n["name"]:n for n in nodes}
    def out(op):
        i,=op["outputs"]
        return i
    def emit(name,template,inputs,reference,dimensions):
        desc=ts[reference].copy()
        desc[0]=name
        dims(desc,dimensions)
        ts.append(desc)
        new.append(dict(template,name=name,inputs=inputs,outputs=[len(ts)-1]))
        return len(ts)-1
    count=0
    for op in list(nodes):
        if not op["name"].endswith("_qw0"):
            continue
        prefix=op["name"].split("_")[0]+"_"
        def get(key):
            return by_name[prefix+key]
        x=out(get("fadd"))
        batch,h,w,c=shape(ts[x])
        target=shape(ts[out(get("qr2"))])
        require(batch==1 and c in (256,512) and target==(1,target[1],64,c),"Wrong packed input")
        if target[1]*64>limit*h*w:
            continue
        new=[]
        cur=x
        steps=["r1","t1","r2"]
        if prefix+"qpad" in by_name:
            steps.insert(0,"pad")
        for suffix in steps:
            template=get("q"+suffix)
            if suffix=="pad":
                require(template["type"]=="Pad" and attrs(template)["pad_constant_value"]==0,
                        "Not a zero extension")
            for tag in "kv":
                other=get(tag+suffix)
                require(template["type"]==other["type"] and attrs(template)==attrs(other)
                        and shape(ts[out(template)])==shape(ts[out(other)]),"Unmatched QKV phase")
            cur=emit(prefix+"common_"+suffix,template,[cur],x,shape(ts[out(template)]))
        for tag in "qkv":
            conv=get(tag+"_c")
            source,weight,bias=conv["inputs"]
            p=attrs(conv)
            require(source==x and conv["type"]=="Conv2d" and shape(ts[weight])[:2]==(1,1)
                    and p["stride"]==[1,1] and not any(p["pad_amount"]) and ts[bias][5]=="0"
                    and not any((src/ts[bias][-1]).read_bytes()),"Projection must map zero to zero")
            dst=out(get(tag+"r2"))
            if tag=="v":
                require(ts[dst][2:6]==ts[out(conv)][2:6],"V scale changed")
                new.append(dict(conv,inputs=[cur,weight,bias],outputs=[dst]))
                continue
            packed=emit(prefix+tag+"_packed",conv,[cur,weight,bias],out(conv),target)
            norm=get(tag+"n4")
            require(norm["type"]=="L2Norm" and attrs(norm)["axis"]==3
                    and shape(ts[out(norm)])==(1,h*w,c//32,32) and ts[out(norm)][2:6]==ts[dst][2:6],
                    "Unexpected per-head normalization")
            d=(1,target[1]*64,c//32,32)
            packed=emit(prefix+tag+"_heads",get(tag+"4r"),[packed],out(conv),d)
            packed=emit(prefix+tag+"_norm",norm,[packed],dst,d)
            new.append(dict(get(tag+"nr"),inputs=[packed],outputs=[dst]))
        start=nodes.index(get("q_c"))
        end=nodes.index(op)
        require(start<end,"QKV already rewritten")
        nodes[start:end]=new
        count+=1
    require(count,"No eligible QKV packing")


def shuffle(nodes,ts,widths):
    """DCR order encodes the two 8x8 spatial coordinates ahead of channels."""
    rewritten=[]
    i=0
    count=0
    while i<len(nodes):
        a=nodes[i]
        if (a["type"]=="Reshape" and i+2<len(nodes) and nodes[i+1]["type"]=="Transpose" and
                nodes[i+2]["type"]=="Reshape" and channels(ts,a["inputs"][0]) in widths and
                a["name"].endswith(("_qr1","_kr1","_vr1","_u1"))):
            b,d=nodes[i+1:i+3]
            x,y=a["inputs"][0],d["outputs"][0]
            require(b["inputs"]==a["outputs"] and d["inputs"]==b["outputs"] and
                    attrs(b)["perm"]==[0,2,1,3] and ts[x][2:6]==ts[y][2:6],"Unexpected permutation")
            inverse=a["name"].endswith("_u1")
            flat,spatial=(x,y) if inverse else (y,x)
            batch,h,w,c=shape(ts[spatial])
            require(batch==1 and h%8==w%8==0 and shape(ts[flat])==(1,h*w//64,64,c)
                    and shape(ts[a["outputs"][0]])==((h//8,w//8,8,8*c) if inverse else
                                                      (h//8,8,w//8,8*c)),"Unexpected window layout")
            t=ts[a["outputs"][0]]
            dims(t,(1,h//8,w//8,64*c))
            op=dict(type="DepthToSpace" if inverse else "SpaceToDepth",
                    params=[dict(name="block_size",kind="tensor_u32",shape=[2],values=[8,8]),
                            dict(name="mode",kind="uint",value=0)])
            rewritten.extend([a,dict(d,inputs=a["outputs"],**op)] if inverse else
                             [dict(a,**op),dict(d,inputs=a["outputs"])])
            count+=1
            i+=3
        else:
            rewritten.append(a)
            i+=1
    require(count>0,"No window permutations")
    nodes[:]=rewritten


def shared_unpack(nodes,ts):
    """Move the four-head C128 concat before the identical spatial permutations."""
    by_name={n["name"]:n for n in nodes}
    for cat in list(nodes):
        if not cat["name"].endswith("_hcat") or len(cat["inputs"])!=4:
            continue
        p=cat["name"].split("_")[0]+"_"
        joined,=cat["outputs"]
        require(attrs(cat)["axis"]==3 and channels(ts,joined)==128,"Unexpected C128 join")
        new=[]
        def append(label,template,inputs,dimensions):
            desc=ts[joined].copy()
            desc[0]=p+"common_"+label
            dims(desc,dimensions)
            ts.append(desc)
            new.append(dict(template,name=desc[0],inputs=inputs,outputs=[len(ts)-1]))
            return len(ts)-1
        old=set()
        heads=[]
        crop=by_name.get(p+"uc0")
        for i,external in enumerate(cat["inputs"]):
            key=p+f"h{i}_"
            chain=[by_name[key+name] for name in ("u1","u2","u3")]
            if crop:
                chain.append(by_name[p+"uc"+str(i)])
                require(attrs(chain[-1])==attrs(crop),"Mismatched crop")
            tid=by_name[key+"at"]["outputs"][0]
            heads.append(tid)
            for n in chain:
                require(n["inputs"]==[tid] and ts[tid][2:6]==ts[n["outputs"][0]][2:6],"Head conversion")
                tid=n["outputs"][0]
                old.add(n["name"])
            require(tid==external and attrs(chain[1])["perm"]==[0,2,1,3],"Unexpected head unpack")
        _,h,w,_=shape(ts[chain[2]["outputs"][0]])
        y=append("cat",cat,heads,(1,h*w//64,64,128))
        y=append("rows",chain[0],[y],(h//8,w//8,8,1024))
        y=append("transpose",chain[1],[y],(h//8,8,w//8,1024))
        if crop:
            y=append("spatial",chain[2],[y],(1,h,w,128))
            ranges=attrs(crop)["ranges"][:]
            ranges[10]=128
            new.append(dict(crop,inputs=[y],outputs=[joined],
                params=[dict(name="ranges",shape=[4,3],kind="tensor_i32",values=ranges)]))
        else:
            new.append(dict(chain[2],inputs=[y],outputs=[joined]))
        nodes[:]=[n for n in nodes if n["name"] not in old]
        j=nodes.index(cat)
        nodes[j:j+1]=new


def gathered_scores(nodes,ts,widths):
    """Flatten independent (head,window) pairs on axis 1. Keep each head's original prior and softmax."""
    by_name={n["name"]:n for n in nodes}
    count=0
    for first in list(nodes):
        if not first["name"].endswith("_qw0"):
            continue
        source=first["inputs"][0]
        batch,nwin,tokens,c=shape(ts[source])
        if c not in widths:
            continue
        heads=c//32
        require(batch==1 and tokens==64 and c%32==0 and heads*nwin<=384,"Invalid head group")
        prefix=first["name"].split("_")[0]+"_"
        drop=set()
        new=[]

        def emit(label,ty,inputs,proto,d,params=None):
            name=prefix+"group_"+label
            desc=ts[proto].copy()
            desc[0]=name
            dims(desc,d)
            ts.append(desc)
            new.append(dict(name=name,type=ty,inputs=inputs,outputs=[len(ts)-1],params=params or []))
            return len(ts)-1

        inputs=[]
        scores=[by_name[prefix+"sc"+str(i)] for i in range(heads)]
        ids=[o["outputs"][0] for o in scores]
        for tag in ("q","k"):
            src=by_name[prefix+tag+"w0"]["inputs"][0]
            require(shape(ts[src])==(1,nwin,64,c),"Mismatched packed QK")
            for h,score in enumerate(scores):
                sl=by_name[prefix+tag+"w"+str(h)]
                require(sl["inputs"]==[src] and sl["outputs"]==[score["inputs"][int(tag=="k")]]
                        and attrs(sl)["ranges"]==[0,1,1,0,nwin,1,0,64,1,h*32,h*32+32,1]
                        and ts[sl["outputs"][0]][2:6]==ts[src][2:6],"Unexpected head extraction")
                drop.add(sl["name"])
            r=emit(tag+"r","Reshape",[src],src,(1,nwin*64,heads,32))
            t=emit(tag+"t","Transpose",[r],src,(1,heads,nwin*64,32),
                   [dict(name="perm",shape=[4],kind="tensor_u32",values=[0,2,1,3])])
            inputs.append(emit(tag+"w","Reshape",[t],src,(1,heads*nwin,64,32)))
        for o,tid in zip(scores,ids):
            require(o["type"]=="MatMul" and attrs(o)==dict(transpose_in1=True)
                    and ts[tid][2:6]==ts[ids[0]][2:6] and shape(ts[tid])==(1,nwin,64,64),
                    "Different score encoding")
            drop.add(o["name"])
        raw=emit("scores","MatMul",inputs,ids[0],(1,heads*nwin,64,64),scores[0]["params"])
        new.append(dict(name=prefix+"group_scores_split",type="Split",inputs=[raw],outputs=ids,
                        params=[dict(name="axis",kind="uint",value=1),
                                dict(name="split_index",kind="tensor_u32",shape=[heads-1],
                                     values=[h*nwin for h in range(1,heads)])]))
        j=nodes.index(first)
        nodes[j:]=new+[o for o in nodes[j:] if o["name"] not in drop]
        count+=1
    require(count,"No grouped heads")


def transform(nodes,ts,spec,src):
    for name in spec.split("+"):
        widths={"all":(128,256,512,1024),"deep":(256,512),"mid":(128,),"global":(1024,)}
        if name=="base":
            continue
        op,group=name.split("-")
        if op=="scores":
            gathered_scores(nodes,ts,{"wide":(512,),"low":(256,),"deep":(256,512)}[group])
        elif op=="shuffle":
            shuffle(nodes,ts,(32,) if group=="mid" else widths[group])
        elif op=="join" and group=="mid":
            shared_unpack(nodes,ts)
        elif op=="pack":
            joint_pack(nodes,ts,src,{"all":4,"tight":1.25}[group])
        elif op=="split":
            split_heads(nodes,ts,widths[group])
        elif op=="late":
            late_skip(nodes,ts,widths[group])
        else:
            raise ValueError(name)
