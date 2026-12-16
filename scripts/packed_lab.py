"""Signed O3 interior screen and complete-network builds. No installed assets are modified."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
import tempfile

from scripts import fidelity_control as c, gap_graphs as g, packed_ops as ops
from scripts.fidelity_control import q

ROOT=g.ROOT/"packed"
HEIGHT={448:256,512:288}
BANDS=("enc128","enc256","enc512","global","dec512","dec256","dec128")


def source(w):
    stock,src=g.source(HEIGHT[w])
    if w==448:
        stock=g.path(256,"grid_whole_200004")
        src=stock/"graphs"/"g_448"
    cfg=q.read(stock/"session.json")
    proto,=cfg["graphs"]
    q.require(proto["graph_options"]==dict(opt_level=3,dlbc=True),"Expected O3 and DLBC")
    return stock,src,cfg


def graph(w,spec):
    stock,src,cfg=source(w)
    nodes,ts=q.load_graph(src)
    a=next(i+1 for i,n in enumerate(nodes) if n["name"]=="b08_end")
    b=next(i+1 for i,n in enumerate(nodes) if n["name"]=="b61_end")
    core=nodes[a:b]
    interior=[s for s in spec.split("+") if not s.startswith(("stream","half","pool"))]
    ops.transform(core,ts,"+".join(interior) or "base",src)
    nodes[a:b]=core
    for mode in spec.split("+"):
        if mode.startswith("half-"):
            from scripts.packed_stream import stream
            step=int(mode.split("-")[1])
            for i in (1,2,3,4,66,67,68,69):
                stream(nodes,ts,f"b{i:02}",step)
        if mode=="pool":
            from scripts.packed_stream import pool_before_join
            pool_before_join(nodes,ts)
        if mode.startswith("stream"):
            from scripts.packed_stream import stream
            _,ends,rows=mode.split("-")
            q.require(ends in ("both","in","out") and len(rows)==2 and rows.isdigit(),"Unknown streaming mode")
            if ends!="out":
                stream(nodes,ts,"b00",int(rows[0]))
            if ends!="in":
                stream(nodes,ts,"b70",int(rows[1]))
    q.require(len(nodes)<8000,"O3 node budget exceeded")
    return src,cfg,nodes,ts


def pieces(nodes,ts,kind):
    if kind=="half":
        parts=g.segment(nodes,ts,(0,4,65,69))
        return {"enc":parts[1],"dec":parts[3]}
    if kind=="chain":
        return {f"part{i}":part for i,part in enumerate(g.segment(nodes,ts,(8,61)))}
    if kind=="edges":
        a,b,c=g.segment(nodes,ts,(0,69))
        return {"entry":a,"exit":c}
    if kind=="bands":
        return dict(zip(BANDS,g.segment(nodes,ts,(8,14,22,30,38,47,55,61))[1:-1],strict=True))
    if kind=="core":
        return {"core":g.segment(nodes,ts,(8,61))[1]}
    if kind=="full":
        return {f"g_{ts[0][9]}":g.segment(nodes,ts,())[0]}
    raise ValueError(kind)


def build(w,spec,kind,sdk):
    src,cfg,nodes,ts=graph(w,spec)
    exe,env,lib=sdk
    parts=pieces(nodes,ts,kind)
    proto,=cfg["graphs"]
    cfg["graphs"]=[dict(proto,name=name,graph="graphs/"+name) for name in parts]
    base=c.graph_key(src)
    token=c.key([base,spec,kind,c.identity(exe,lib),cfg,nodes,ts])
    parent=ROOT/str(w)/kind/spec
    parent.mkdir(parents=True,exist_ok=True)
    d=parent/token[:20]
    if not c.ready(d,token):
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            work=Path(tmp)
            axes=q.read(src/"axis_scales.json")
            stats={}
            for name,(region,roles) in parts.items():
                io=g.emit(src,work/"graphs"/name,region,ts,roles,axes)
                q.require(kind=="chain" or len(io["outputs"])==1,"Incomplete hash coverage")
                stats[name]=dict(**io,movement=ops.movement(region,ts))
            q.save(work/"session.json",cfg)
            q.save(work/"contract.json",dict(base=base,regions=stats,mode=spec,width=w))
            print("Compile",w,kind,spec,len(nodes),flush=True)
            try:
                receipt=c.compile_context(work,cfg,exe,env)
            except Exception:
                c.shutil.copyfile(work/"compile.log",parent/"error.log")
                raise
            q.save(work/"receipt.json",dict(key=token,session_sha=q.digest(work/"session.json"),**receipt))
            if d.exists():
                d.rename(parent/f"invalid-{c.time.time_ns()}")
            work.rename(d)
    q.save(parent/"index.json",dict(key=token))
    print("Ready",w,kind,spec,flush=True)
    return d


def locate(w,spec,kind):
    parent=ROOT/str(w)/kind/spec
    key=q.read(parent/"index.json")["key"]
    d=parent/key[:20]
    q.require(c.ready(d,key),"Missing context or stale receipt")
    return d


def pattern(w,spec,kind,d,sdk):
    exe,env,_=sdk
    samples=[]
    with c.device():
        for n in range(3):
            q.invoke(exe,d,["--bench-multi","32"],d/f"round-{n}.log",env)
            r=q.read(d/"bench.json")
            q.require(r["fixed_power_applied"] and r["zero_copy_ion"] and r["runs"]==32,"Invalid timing")
            samples.append(r["graphs"])
    results={}
    for k in samples[0]:
        values=[s[k] for s in samples]
        hashes={a["out_sha256"] for a in values}
        q.require(len(hashes)==1,"Unstable output")
        results[k]=dict(ms=median(a["qnn_ms"]["median"] for a in values),
                        p95=median(a["qnn_ms"]["p95"] for a in values),sha=hashes.pop(),
                        spill=values[0]["compiled_htp"]["spill_fill_buffer_bytes"])
    q.save(d/"timings.json",dict(results=results,samples=samples))
    print("Timed",w,kind,spec,[round(a["ms"],3) for a in results.values()],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind",choices=("core","bands","edges","full","chain","half"))
    p.add_argument("specs",nargs="+")
    p.add_argument("--widths",type=int,choices=HEIGHT,nargs="+",default=list(HEIGHT))
    p.add_argument("--jobs",type=int,choices=range(1,9),default=3)
    a=p.parse_args()
    sdk=c.tools()
    def one(item):
        w,spec=item
        try:
            d=build(w,spec,a.kind,sdk)
            if a.kind not in ("full","chain"):
                pattern(w,spec,a.kind,d,sdk)
        except Exception as err:
            print("Failed",w,spec,repr(err),flush=True)
            return item
    with ThreadPoolExecutor(a.jobs) as pool:
        failures=list(filter(None,pool.map(one,dict.fromkeys((w,s) for s in a.specs for w in a.widths))))
    q.require(not failures,str(failures))


if __name__=="__main__":
    main()
