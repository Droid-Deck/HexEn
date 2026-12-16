"""Profile A448 and A512 window schedules on the same six O3 stage boundaries."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
import argparse
import tempfile

from scripts import fidelity_control as c, fidelity_interior as interior, gap_graphs as g, gap_plan
from scripts.fidelity_c32 import Graph
from scripts.fidelity_control import q

ROOT=g.ROOT/"realtime"
# Stage IDs are zero-based in the seven-graph schedule. Keep the core whole.
GROUPS={"outer":(0,6),"half":(1,5),"middle":(2,4)}


def options(height,group):
    if group=="outer":
        return (0,2,3,4,5,6) if height==256 else (0,2,3,4,5)
    if group=="middle":
        return (0,3,4,5,6,7) if height==256 else (0,3,4,5,6,7,8)
    return (0,3,4,5,6,7,8,9)


def retune(model,steps):
    """Six independent row limits for b00, b01-04, b05-08 and their decoder counterparts."""
    q.require(len(steps)==6 and all(type(n) is int and 0<=n<=9 for n in steps),"Bad row limits")
    for (start,end),step in zip(((0,0),(1,4),(5,8),(62,65),(66,69),(70,70)),steps):
        if step:
            for i in range(start,end+1):
                b=f"b{i:02}"
                if i in (0,70):
                    q.reschedule(model.nodes,model.ts,b,step)
                    interior.compact(model)
                else:
                    interior.apply(model,b,step)


def stage_graphs(src,home,cfg,height,group):
    proto,=cfg["graphs"]
    q.require(proto["graph_options"]=={"dlbc":True,"opt_level":3},"Expected stock O3 options")
    cfg["graphs"]=[]
    axes=q.read(src/"axis_scales.json")
    reference={}
    for rows in options(height,group):
        model=Graph(src)
        indexes=GROUPS[group]
        retune(model,[rows if i in indexes else 0 for i in (0,1,2,4,5,6)])
        parts=g.segment(model.nodes,model.ts,gap_plan.PARTS["light"])
        for i in indexes:
            name=f"s{i}_r{rows}"
            ops,roles=parts[i]
            q.require(len(ops)<8000,"Excessive O3 node count")
            edges=[model.ts[t] for t,k in roles.items() if k in ("1","2")]
            q.require(reference.setdefault(i,edges)==edges,"Changed cut contract")
            info=g.emit(src,home/"graphs"/name,ops,model.ts,roles,axes)
            q.require(len(info["outputs"])==1,"Bench hash must cover the entire output")
            cfg["graphs"].append(dict(proto,name=name,graph="graphs/"+name))


def rank(samples):
    result={}
    for name in samples[0]:
        stage,limit=name.split("_r")
        values=[s[name] for s in samples]
        hashes={s[stage+"_r0"]["out_sha256"] for s in samples}
        hashes.update(v["out_sha256"] for v in values)
        result.setdefault(stage,[]).append(dict(rows=int(limit),exact=len(hashes)==1,
            ms=median(v["qnn_ms"]["median"] for v in values),
            p95=median(v["qnn_ms"]["p95"] for v in values),
            spill=values[0]["compiled_htp"]["spill_fill_buffer_bytes"]))
    return result


def profile(height,group,sdk):
    exe,env,lib=sdk
    width=g.REALTIME[height]
    src=c.bundle("a")/"graphs"/f"g_{width}"
    cfg=c.plan("a",width)
    stamp=c.key([height,group,cfg,c.graph_key(src),gap_plan.PARTS["light"],c.identity(exe,lib),
                 [q.digest(Path(f)) for f in (__file__,g.__file__,q.__file__,interior.__file__)]])
    parent=ROOT/f"{width}-{group}"
    d=parent/stamp[:20]
    parent.mkdir(parents=True,exist_ok=True)
    if not c.ready(d,stamp):
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            trial=Path(tmp)
            stage_graphs(src,trial,cfg,height,group)
            q.save(trial/"session.json",cfg)
            print("Compile",width,group,len(cfg["graphs"]),flush=True)
            try:
                receipt=c.compile_context(trial,cfg,exe,env)
            except Exception:
                c.shutil.copyfile(trial/"compile.log",parent/"error.log")
                raise
            q.save(trial/"receipt.json",dict(key=stamp,session_sha=q.digest(trial/"session.json"),**receipt))
            if d.exists():
                d.rename(parent/f"invalid-{c.time.time_ns()}")
            trial.rename(d)
    if not (d/"scores.json").exists():
        samples=[]
        with c.device():
            for n in range(3):
                q.invoke(exe,d,["--bench-multi","32"],d/f"bench-{n}.log",env)
                row=q.read(d/"bench.json")
                q.require(row["fixed_power_applied"] and row["zero_copy_ion"] and row["runs"]==32,
                          "Inconsistent V81 settings")
                samples.append(row["graphs"])
        q.save(d/"scores.json",dict(key=stamp,samples=samples,stages=rank(samples)))
    scores=q.read(d/"scores.json")
    q.require(scores["key"]==stamp,"Stale stage benchmark")
    q.save(parent/"current.json",dict(key=stamp,stages=scores["stages"]))
    for stage,rows in scores["stages"].items():
        print(width,stage,[(r["rows"],round(r["ms"],3),r["exact"]) for r in rows],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,choices=range(1,7),default=3)
    args=parser.parse_args()
    sdk=c.tools()
    with ThreadPoolExecutor(args.jobs) as pool:
        jobs=[pool.submit(profile,h,k,sdk) for k in ("half","outer","middle") for h in g.REALTIME]
        for job in jobs:
            job.result()
