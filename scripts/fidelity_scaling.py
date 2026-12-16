"""Repeatable O2 stage probes and single-axis controls for interior A blocks."""
import argparse
from copy import deepcopy
from pathlib import Path
from statistics import median

from scripts import fidelity_control as c
from scripts.fidelity_control import q, CLIFF
from scripts.fidelity_cliff import control
from scripts.profile_npu_attention import emit


def blocks(ns,ts,axes):
    for b in ("b01","b02","b05","b06","b09","b10"):
        ops=[o for o in ns if o["name"].startswith(b+"_")]
        n=next(i for i,o in enumerate(ops) if o["name"]==b+"_fadd")+1
        yield b+"_ffn",ops[:n],ts
        yield b+"_attention",ops[n:],ts
        yield b+"_full",ops,ts
        if axes and b in ("b01","b05","b09"):
            # Pure pointwise paths only. Same weights and encodings at every size.
            old=ts[ops[n-1]["outputs"][0]]
            target={"b01":(144,256),"b05":(72,128),"b09":(36,64)}[b]
            q.require(all(o["type"] in ("Conv2d","Sigmoid","ElementWiseMultiply","ElementWiseAdd")
                          for o in ops[:n]),"Only pure pointwise paths")
            for o in ops[:n]:
                if o["type"]=="Conv2d":
                    q.require(ts[o["inputs"][1]][7:9]==["1","1"],"Unexpected spatial convolution")
            for label,dim in (("height",8),("width",9)):
                new=deepcopy(ts)
                for tid in {i for op in ops[:n] for i in op["inputs"]+op["outputs"]}:
                    if ts[tid][1]!="3":
                        q.require(ts[tid][7:10]==old[7:10],"Unequal geometries")
                        new[tid][dim]=str(target[dim-8])
                yield b+"_"+label,ops[:n],new


def detail(label,w,runs=24):
    src=c.bundle("a") if w in (512,640) else control(label)
    if src is None:
        print("pending",label)
        return
    graph=src/"graphs"/f"g_{w}"
    cfg=q.read(src/"session.json")
    proto,=[g for g in cfg["graphs"] if g["name"]==graph.name]
    proto["graph_options"]["opt_level"]=2
    cfg.update(graphs=[],bench_chains=[],context_options={"weight_sharing":False},share_mode="same_name")
    exe,env,lib=c.tools()
    key=c.key([proto,cfg,c.identity(exe,lib),c.graph_key(graph),q.digest(Path(__file__))])
    root=CLIFF/"blocks"/label
    home=root/key[:20]
    home.mkdir(parents=True,exist_ok=True)
    if not c.ready(home,key):
        ns,ts=q.load_graph(graph)
        for name,ops,tensors in blocks(ns,ts,w==640):
            dst=home/"graphs"/name
            if not (dst/"axis_scales.json").exists():
                emit(graph,dst,ops,tensors)
            cfg["graphs"].append(dict(proto,name=name,graph="graphs/"+name))
        q.save(home/"session.json",cfg)
        receipt=c.compile_context(home,cfg,exe,env)
        q.save(home/"receipt.json",dict(key=key,session_sha=q.digest(home/"session.json"),**receipt))
    path=home/f"timings-{runs}.json"
    if not path.is_file():
        rows={}
        with c.device():
            for trial in range(3):
                q.invoke(exe,home,["--bench-multi",str(runs)],home/f"run{trial}.log",env)
                data=q.read(home/"bench.json")
                q.require(data["fixed_power_applied"] and data["zero_copy_ion"],"Missing benchmark controls")
                for name,s in data["graphs"].items():
                    rows.setdefault(name,[]).append(s)
        q.save(path,dict(key=key,runs=runs,rows=rows))
    r=q.read(path)
    q.save(root/"current.json",r)
    print(label,{k:round(median(x["qnn_ms"]["median"] for x in v),3) for k,v in r["rows"].items()},flush=True)


if __name__=="__main__":
    for name,w in (("a640-o2",640),("a512-o2",512),("a544x306-o2",544),("a576x324-o2",576),("a608x342-o2",608)):
        detail(name,w)
