"""Signed stem swaps and fixed-input head ablations. Never time these cuts as whole graphs."""
import argparse
from pathlib import Path
import tempfile
import numpy as np

from scripts import fidelity_control as c, fidelity_search as search, fidelity_taps as taps
from scripts import fidelity_c32 as graph, fidelity_numbers as metrics, fidelity_reference as ref
from scripts import fidelity_validate as val
from scripts.fidelity_dynamic import pool_contract
from scripts.fidelity_control import q,HOME


def boundaries(g):
    raw,published,pool,other=pool_contract(g)
    pool_id=pool["outputs"][0]
    last=next(n for n in g.nodes if n["type"]=="ElementWiseAdd" and g.ts[n["outputs"][0]][1]=="2")
    block=last["name"].split("_")[0]
    return g.ts[pool_id][0],g.ts[published][0],block


def emit(g,src,dst,mode,split,final):
    used={n["name"] for n in g.nodes}
    names=set(split)
    if mode=="stem":
        names.update(["b00_qn0","b00_kn0","b00_end","b00_askip"])
        names.update(n["name"] for n in g.nodes if n["name"].startswith("b00_") and n["type"]=="Softmax")
    for t in g.ts:
        if mode=="stem":
            if t[1]=="2":
                t[1]="0"
            if t[0] in names:
                t[1]="2"
        elif mode=="body" and t[0] in names:
            t[1]="1"
        elif mode=="head" and t[0]==final+"_fadd":
            t[1]="1"
        if t[1]=="3":
            t[-1]=Path(c.os.path.relpath(src/t[-1],dst)).as_posix()
    g.nodes=[n for n in g.nodes if all(g.ts[i][1]!="1" for i in n["outputs"])]
    dst.mkdir(exist_ok=True,parents=True)
    g.src=dst
    g.write()
    ins=[t[0] for t in g.ts if t[1]=="1"]
    if mode=="body":
        q.require(set(ins)==names,"Trunk has extra consumers or a missing skip")
    if mode=="head":
        q.require(ins==[final+"_fadd"],"Extra terminal consumer")
    return dict(inputs=ins,outputs=[t[0] for t in g.ts if t[1]=="2"])


def compile_group(f,w,homes):
    source=c.bundle(f)
    exe,env,lib=c.tools()
    name=f"g_{w}"
    tags={k:c.graph_key(p/"graphs"/name) for k,p in homes.items()}
    token=c.key([tags,c.plan(f,w),c.identity(exe,lib),q.digest(Path(__file__))])
    d=HOME/"branches"/(f+str(w))/token[:20]
    d.mkdir(parents=True,exist_ok=True)
    if c.ready(d,token):
        return d,q.read(d/"cuts.json")
    cfg=c.plan(f,w)
    proto=cfg["graphs"][0]
    cfg.update(graphs=[],context_options={"weight_sharing":False},share_mode="same_name")
    pool,shortcut,last=boundaries(graph.Graph(source/"graphs"/name))
    cuts={}
    for tag,home in homes.items():
        mode=tag.split("_")[0]
        src=home/"graphs"/name
        g=graph.Graph(src)
        cuts[tag]=emit(g,src,d/"graphs"/tag,mode,[pool,shortcut],last)
        cfg["graphs"].append(dict(proto,name=tag,graph="graphs/"+tag))
    q.save(d/"session.json",cfg)
    q.save(d/"cuts.json",cuts)
    print("compiling swaps",f,list(cuts),flush=True)
    receipt=c.compile_context(d,cfg,exe,env)
    q.save(d/"receipt.json",dict(key=token,session_sha=q.digest(d/"session.json"),**receipt))
    return d,cuts


def run(f,w,frames):
    stock=c.bundle(f)
    def lookup(t):
        home=val.existing(t)
        q.require(home,"Missing trial: "+t.label)
        return home
    homes={"stem_stock":stock,"stem_v4":lookup(search.Trial(f,w,("b00",))),"body":stock,"head_V0":stock}
    for v in ("V1","V2","V3","V4","V5"):
        home=val.existing(search.Trial(f,w,terminal=v))
        if home:
            homes["head_"+v]=home
    d,cuts=compile_group(f,w,homes)
    captured=taps.capture(f,w,frames,"validation")
    receipt=q.read(captured/"receipt.json")
    q.require(all(receipt["matching"]),"Tap mismatch prevents attribution")
    g=graph.Graph(stock/"graphs"/f"g_{w}")
    pool,shortcut,last=boundaries(g)
    root=d/c.key([receipt["key"],q.digest(taps.binary(True))])[:20]
    root.mkdir(exist_ok=True)
    def path(tag,i,name):
        return root/f"{tag}_{i}_{name}.out"
    def play(tag,input_fn,outtag=None):
        spec=cuts[tag]
        rows=[{"in":{n:str(input_fn(i,n)) for n in spec["inputs"]},
               "out":{n:str(path(outtag or tag,i,n)) for n in spec["outputs"]}} for i in range(len(frames))]
        taps.replay(d,tag,root/(outtag or tag),rows)
    result=dict(stem={},body={},head={},inputs=receipt["inputs"])
    for tag in ("stem_stock","stem_v4"):
        play(tag,lambda i,n:captured/f"reset-{i}.input")
    for name in cuts["stem_stock"]["outputs"]:
        checks=[]
        for i in range(len(frames)):
            a=path("stem_stock",i,name)
            b=path("stem_v4",i,name)
            q.require(q.digest(a)==q.digest(captured/f"{i}-{name}.out"),"Stem cut changed stock "+name)
            checks.append(q.digest(a)==q.digest(b))
        result["stem"][name]=checks
        if name.endswith("_pr") or name in ("b00_qn0","b00_kn0"):
            q.require(all(checks),"Q/K or probabilities changed")
    out=last+"_end"
    bits,scale,zp=graph.encoding(g.ts[g.id[out]])
    def raw(file):
        return np.fromfile(file,"<u2").reshape(-1,4)
    for tag,altered in (("none",set()),("pool",{pool}),("shortcut",{shortcut}),("both",{pool,shortcut})):
        play("body",lambda i,n:path("stem_v4" if n in altered else "stem_stock",i,n),tag)
        scores=[metrics.tensor(raw(captured/f"reset-{i}.raw"),raw(path(tag,i,out)),encoding=(bits,scale,zp))
                for i in range(len(frames))]
        result["body"][tag]=scores
        print(f,"swap",tag,[s["mismatch"] for s in scores],flush=True)
    for tag in (t for t in cuts if t.startswith("head_")):
        play(tag,lambda i,n:captured/f"{i}-{n}.out")
        scores=[]
        for i in range(len(frames)):
            site,pad,y,a=ref.operands(captured,g,last,i)
            v=ref.windows(y@site["w"],pad)
            target=ref.raster(a@v,pad,*y.shape[:2])@site["m"]+y@g.matrix(g.op[last+"_skhd_c"])
            pred=raw(path(tag,i,out))
            scores.append(dict(stock=metrics.tensor(raw(captured/f"reset-{i}.raw"),pred),
               fp64=metrics.tensor(target.reshape(-1,4),(pred.astype(float)-zp)*scale)))
        result["head"][tag]=scores
        print(f,tag,"FP64 RMS",scores[0]["fp64"]["rms"],flush=True)
    result["round_trip"]=all(x["mismatch"]==0 for x in result["body"]["none"]) and all(
        x["stock"]["mismatch"]==0 for x in result["head"]["head_V0"])
    q.save(root/"swaps.json",result)
    q.require(result["round_trip"],"Cut round trip changed stock, diagnostics only")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames-list",type=Path,required=True)
    p.add_argument("--families",nargs="+",default=list("ba"))
    p.add_argument("--grid",type=int,default=384)
    args=p.parse_args()
    data=taps.player.split(args.frames_list)
    taps.player.validate_split(data)
    for f in args.families:
        run(f,args.grid,next(iter(data["validation"].values()))[:2])
