"""Keep complete U16 FFN, attention and residual paths local to each window strip."""
from copy import deepcopy
from scripts.fidelity_c32 import attrs, dims, shape
from scripts import tune_npu_strips as q

require=q.require


def borders(height,rows,phase):
    """Map padded rows to disjoint source spans. Both ends stay on the 2x resize grid."""
    require(phase in (0,4) and height%8==0 and all(type(x) is int and x>0 for x in rows)
            and 8*sum(rows)==height+2*phase,"Invalid padded height")
    result=[]
    start=0
    for size in rows:
        end=start+8*size
        y=max(start-phase,0)
        stop=min(end-phase,height)
        require(0<=y<stop<=height and y%2==stop%2==0,"Unaligned resize")
        result.append((y,stop,max(phase-start,0),max(end-phase-height,0)))
        start=end
    return result


def body(nodes,ts,block,first,padding):
    if block=="b70":
        start=next(i+1 for i,n in enumerate(nodes) if n["name"]=="b69_end")
    else:
        start=next(i for i,n in enumerate(nodes) if n["name"]==block+"_fskip")
    ops=nodes[start:first]
    if block=="b70" and ops[0]["name"].startswith("b70_tile0_"):
        # Undo only the existing, uniform A512 merge tiling in a private graph.
        tiles=next(i for i,n in enumerate(ops) if n["name"]=="b70_fadd")
        require(tiles==18*11 and ops[tiles]["type"]=="Concat","Unexpected A512 merge")
        source=ops[:11]
        for k in range(18):
            group=ops[11*k:11*k+11]
            for a,b in zip(source,group):
                require(a["type"]==b["type"] and
                        ts[a["outputs"][0]][2:]==ts[b["outputs"][0]][2:] and
                        a["name"].replace("_tile0_",f"_tile{16*k}_")==b["name"],
                        "Nonuniform merge descriptor")
            for i,factor in enumerate((2,1)):
                a,b=source[i],group[i]
                ranges=attrs(a)["ranges"].copy()
                ranges[3:5]=[k*16//factor,(k+1)*16//factor]
                require(attrs(b)["ranges"]==ranges and a["inputs"]==b["inputs"],"Bad resize extent")
            mapping={a["outputs"][0]:b["outputs"][0] for a,b in zip(source,group)}
            for a,b in zip(source[2:],group[2:]):
                require(a["params"]==b["params"] and [mapping.get(i,i) for i in a["inputs"]]==b["inputs"],
                        "Merge data changed")
            require(ops[tiles]["inputs"][k]==group[-1]["outputs"][0],"Bad tile order")
        m={o["outputs"][0]:o["inputs"][0] for o in source[:2]}
        head=[dict(n,inputs=[m.get(i,i) for i in n["inputs"]]) for n in source[2:]]
        head[-1]["outputs"]=ops[tiles]["outputs"]
        ops=head+ops[tiles+1:]
    if padding:
        require([n["type"] for n in ops[-3:]]==["Pad"]*3 and all(
            attrs(n)==dict(scheme=0,pad_amount=padding,pad_constant_value=0)
            for n in ops[-3:]),"Unexpected phase")
        ops=ops[:-3]
    return start,ops


def pool_before_join(nodes,ts):
    """Preserve the skip output while pooling even, disjoint b04 spans separately."""
    i=next(i for i,n in enumerate(nodes) if n["name"]=="b04_end")
    join,pool=nodes[i:i+2]
    require(join["type"]=="Concat" and attrs(join)=={"axis":1} and pool["inputs"]==join["outputs"]
            and pool["type"]=="PoolAvg2d" and attrs(pool)==dict(filter_size=[2,2],stride=[2,2],
            pad_amount=[0]*4,count_pad_for_edges=False),"Expected a nonoverlapping b04 pool")
    out,=pool["outputs"]
    raw,=join["outputs"]
    partial=[]
    outputs=[]
    for j,t in enumerate(join["inputs"]):
        b,h,w,c=shape(ts[t])
        require(h%2==w%2==0 and ts[t][2:6]==ts[raw][2:6],"Pool pair crosses a seam or conversion")
        descriptor=ts[out].copy()
        descriptor[0]=f"b04_pooled{j}"
        descriptor[1]="0"
        dims(descriptor,(b,h//2,w//2,c))
        outputs.append(len(ts))
        ts.append(descriptor)
        partial.append(dict(pool,name=descriptor[0],inputs=[t],outputs=[outputs[-1]]))
    nodes[i+1:i+2]=partial+[dict(join,name=pool["name"],inputs=outputs,outputs=[out])]


def stream(nodes,ts,block,step=0):
    require(block in ("b00","b01","b02","b03","b04","b66","b67","b68","b69","b70"),"Expected C32 block")
    if step:
        q.reschedule(nodes,ts,block,step)
    first,end,rows,columns=q.inspect_block(nodes,ts,block)
    decoder=block=="b70"
    padded=nodes[first-1]["type"]=="Pad"
    padding=attrs(nodes[first-1])["pad_amount"] if padded else None
    phase,left=(padding[2],padding[4]) if padded else (0,0)
    require(left in (0,4) and (not padded or padding==[0,0,phase,phase,left,left,0,0]),
            "Asymmetric padding")
    start,head=body(nodes,ts,block,first,padding)
    tail=nodes[end+1:end+3+int(padded)]
    concat=nodes[end]
    require(concat["type"]=="Concat" and attrs(concat)["axis"]==1 and
            tail[-1]["name"]==block+"_end" and tail[-1]["type"]=="ElementWiseAdd",
            "Expected residual output")
    output,=tail[-1]["outputs"]
    batch,h,w,c=shape(ts[output])
    require((batch,c)==(1,4 if decoder else 32) and w+2*left==8*columns,"Bad field")
    inputs={}
    produced=set()
    for op in head+tail[-2:]:
        kind=op["type"]
        if kind=="Conv2d":
            p=attrs(op)
            require(shape(ts[op["inputs"][1]])[:2]==(1,1) and p["stride"]==[1,1]
                    and not any(p["pad_amount"]),"Non-pointwise projection")
        elif kind=="ResizeNearestNeighbor":
            require(decoder and op is head[0] and
                    attrs(op)==dict(align_corners=False,half_pixel_centers=False),"Bad expansion")
        elif kind=="L2Norm":
            require(attrs(op)["axis"]==3,"L2 crosses tiles")
        else:
            require(kind in ("ElementWiseMultiply","ElementWiseAdd","Sigmoid"),"Unexpected FFN operator")
        if op in head:
            for i in op["inputs"]:
                if i not in produced and ts[i][1]!="3":
                    factor=2 if kind=="ResizeNearestNeighbor" else 1
                    require(shape(ts[i])==(1,h//factor,w//factor,32),"Bad strip input")
                    inputs[i]=factor
        produced.update(op["outputs"])
    require(len(inputs)==1+int(decoder),"Missing source")
    slices=nodes[first:first+3]
    sources=[op["inputs"][0] for op in slices] if not padded else [op["inputs"][0] for op in nodes[first-3:first]]
    require(set(sources)<=produced,"Unbound QKV")
    if padded:
        require(attrs(tail[0])["ranges"]==[0,1,1,phase,h+phase,1,left,w+left,1,0,32,1],"Unexpected crop")
    new=[]
    pieces=[]
    for k,(y,stop,top,bottom) in enumerate(borders(h,rows,phase)):
        prefix=f"{block}_stream{k}_"
        local={}
        def emit(label,proto,op,ins,dimensions):
            t=ts[proto].copy()
            t[0],t[1],t[-1]=prefix+label,"0","-"
            dims(t,dimensions)
            ts.append(t)
            new.append(dict(op,name=t[0],inputs=ins,outputs=[len(ts)-1]))
            return len(ts)-1

        def pointwise(op):
            out,=op["outputs"]
            local[out]=emit(op["name"],out,op,[local.get(i,i) for i in op["inputs"]],
                            (1,stop-y,w,shape(ts[out])[-1]))

        def crop(label,i,a,b,left,width):
            ranges=[0,1,1,a,b,1,left,left+width,1,0,32,1]
            op=dict(type="StridedSlice",params=[dict(name="ranges",shape=[4,3],values=ranges,kind="tensor_i32")])
            return emit(label,i,op,[i],(1,b-a,width,32))

        for i,f in inputs.items():
            local[i]=crop("in"+str(i),i,y//f,stop//f,0,w//f)
        for op in head:
            pointwise(op)
        segment=nodes[first+k*len(q.OPS):first+(k+1)*len(q.OPS)]
        for idx,(sl,i) in enumerate(zip(segment[:3],sources)):
            ptr=local[i]
            dst,=sl["outputs"]
            require(ts[dst][2:6]==ts[i][2:6],"Requantizing slice")
            if padded:
                pad=deepcopy(nodes[first-3+idx])
                param,=[p for p in pad["params"] if p["name"]=="pad_amount"]
                param["values"]=[0,0,top,bottom,left,left,0,0]
                ptr=emit("pad"+str(idx),dst,pad,[ptr],shape(ts[dst]))
            require(shape(ts[ptr])==shape(ts[dst]),"Bad packed band")
            local[dst]=ptr
        for op in segment[3:]:
            new.append(dict(op,inputs=[local.get(i,i) for i in op["inputs"]]))
        last,=segment[-1]["outputs"]
        require(last==concat["inputs"][k] and ts[last][2:6]==ts[concat["outputs"][0]][2:6],
                "Unexpected attention output conversion")
        local[tail[-2]["inputs"][0]]=crop("crop",last,top,top+stop-y,left,w) if padded else last
        for op in tail[-2:]:
            pointwise(op)
        pieces.append(local[output])
    new.append(dict(name=block+"_end",type="Concat",inputs=pieces,outputs=[output],
                    params=[dict(name="axis",value=1,kind="uint")]))
    nodes[start:end+3+int(padded)]=new
