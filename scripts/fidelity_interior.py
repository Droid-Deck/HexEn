"""Exact row partition of unpacked independent C64 heads, with fixed U16 conversions."""
from copy import deepcopy
from pathlib import Path
import argparse
from scripts import fidelity_control as c, fidelity_c32 as graph
from scripts.fidelity_control import q,CLIFF
from scripts.profile_npu_attention import emit


def split_head(g,b,h,step):
    # Split only the packing and products. Feed each slice from the
    # original normalized/padded tensors and concatenate before any crop.
    prefix=f"{b}_h{h}_"
    i=next(j for j,n in enumerate(g.nodes) if n["name"]==prefix+"qr1")
    ops=g.nodes[i:i+len(q.OPS)-3]
    original=ops[-1]["outputs"][0]
    batch,height,width,channels=graph.shape(g.ts[original])
    q.require(batch==1 and height%8==width%8==0 and channels==32,"Unsupported single head")
    inputs=[ops[j]["inputs"][0] for j in (0,3,6)]
    q.require(len(set(inputs))==3 and all(graph.shape(g.ts[t])==(1,height,width,32) for t in inputs),
              "Unexpected QKV source")
    for n,suffix,typ,dims in zip(ops,q.OPS[3:],q.TYPES[3:],q.layout(height//8,width//8)[3:]):
        tid,=n["outputs"]
        q.require(n["name"]==prefix+suffix and n["type"]==typ and graph.shape(g.ts[tid])==tuple(dims)
                  and g.ts[tid][1:3]==["0","16"],"Unsupported window lowering")
        if typ=="Softmax":
            q.require(graph.attrs(n)["axis"]==3,"Cross-window softmax")
        if typ=="Transpose":
            q.require(graph.attrs(n)["perm"]==[0,2,1,3],"Unknown order")
        if typ=="ElementWiseAdd":
            prior=g.ts[n["inputs"][1]]
            q.require(prior[1]=="3" and graph.shape(prior)==(1,1,64,64),"Prior is not broadcastable")
        if tid!=original:
            q.require(all(o in ops for o in g.uses[tid]),"Intermediate side consumer")
    new=[]
    outputs=[]
    start=0
    for index,rows in enumerate(q.partition(height//8,step)):
        q.require(rows*(width//8)<=384,"Oversized window strip")
        label=f"{b}_h{h}s{index}_"
        ids={}
        shapes=q.layout(rows,width//8)
        for n,tid in enumerate(inputs):
            ranges=[0,1,1,8*start,8*(start+rows),1,0,width,1,0,32,1]
            name=label+q.OPS[n]
            ids[tid]=g.new(name,tid,shapes[n])
            new.append(dict(name=name,type="StridedSlice",inputs=[tid],outputs=[ids[tid]],
                params=[dict(name="ranges",shape=[4,3],values=ranges,kind="tensor_i32")]))
        for n,op in enumerate(ops,3):
            name=label+q.OPS[n]
            tid=op["outputs"][0]
            ids[tid]=g.new(name,tid,shapes[n])
            new.append(dict(op,name=name,inputs=[ids.get(t,t) for t in op["inputs"]],outputs=[ids[tid]]))
        outputs.append(ids[original])
        start+=rows
    q.require(start*8==height,"Gap in recombined head")
    new.append(dict(name=prefix+"u3",type="Concat",inputs=outputs,outputs=[original],
                    params=[dict(name="axis",kind="uint",value=1)]))
    g.nodes[i:i+len(ops)]=new


def compact(g):
    # The existing strip tuner appends replacement descriptors. Old IDs are
    # no longer referenced and may share their names with the live outputs.
    used=sorted({i for n in g.nodes for i in n["inputs"]+n["outputs"]})
    remap={i:k for k,i in enumerate(used)}
    for n in g.nodes:
        for key in ("inputs","outputs"):
            n[key]=[remap[i] for i in n[key]]
    g.ts=[g.ts[i] for i in used]
    g.index()


def apply(g,b,step):
    out=g.op[b+"_end"]["outputs"][0]
    width=graph.shape(g.ts[out])[-1]
    if width==32:
        q.reschedule(g.nodes,g.ts,b,step)
        compact(g)
    else:
        q.require(width==64,"Expected two 32-channel heads")
        for h in (0,1):
            split_head(g,b,h,step)
        g.index()


def blocks(g,channels):
    return [o["name"].split("_")[0] for o in g.nodes if o["name"].endswith("_end")
            and o["name"].startswith("b") and o["name"]!="b00_end"
            and graph.shape(g.ts[o["outputs"][0]])[-1]==channels]


def test():
    src=c.bundle("a")/"graphs/g_640"
    cfg=c.plan("a",640,2)
    proto=cfg["graphs"][0]
    cfg.update(graphs=[],context_options={"weight_sharing":False},share_mode="same_name")
    exe,env,lib=c.tools()
    k=c.key([q.digest(Path(__file__)),c.graph_key(src),cfg,proto,c.identity(exe,lib)])
    home=CLIFF/"partitions"/k[:20]
    home.mkdir(parents=True,exist_ok=True)
    if not c.ready(home,k):
        g=graph.Graph(src)
        for b in ("b01","b02","b05","b06"):
            for step in (0,6,4):
                s=deepcopy(g)
                if step:
                    apply(s,b,step)
                name=b+"_r"+str(step)
                dst=home/"graphs"/name
                if not (dst/"axis_scales.json").exists():
                    emit(src,dst,[n for n in s.nodes if n["name"].startswith(b+"_")],s.ts)
                cfg["graphs"].append(dict(proto,name=name,graph="graphs/"+name))
        q.save(home/"session.json",cfg)
        receipt=c.compile_context(home,cfg,exe,env)
        q.save(home/"receipt.json",dict(key=k,session_sha=q.digest(home/"session.json"),**receipt))
    with c.device():
        for i in range(3):
            q.invoke(exe,home,["--bench-multi","32"],home/f"trial{i}.log",env)
            results=q.read(home/"bench.json")
            q.save(home/f"trial{i}.json",results)
            print({n:(round(r["qnn_ms"]["median"],3),r["out_sha256"][:6])
                   for n,r in results["graphs"].items()},flush=True)


if __name__=="__main__":
    test()
