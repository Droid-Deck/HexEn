"""Single-context ablation. Change only publication of an existing tensor, without a graph cut."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
import argparse
import tempfile

from scripts import gap_graphs as g, gap_replay as timing, fidelity_taps as taps
from scripts.fidelity_control import q, key, compile_context, ready, device, tools, identity


def expose(height,tensor,sdk):
    exe,env,lib=sdk
    base,src=g.source(height)
    cfg=q.read(base/"session.json")
    name=cfg["graphs"][0]["name"]
    k=key([q.digest(Path(__file__)),g.c.graph_key(src),cfg,tensor,identity(exe,lib)])
    home=g.ROOT/"exposure"/f"{height}-{tensor}"/k[:20]
    if not ready(home,k):
        ns,ts=q.load_graph(src)
        ops,roles=g.segment(ns,ts,())[0]
        idx,=[i for i,t in enumerate(ts) if t[0]==tensor]
        q.require(roles[idx]=="0" and ts[idx][2]=="16","Only internal U16 taps")
        roles[idx]="2"
        g.emit(src,home/"graphs"/name,ops,ts,roles,q.read(src/"axis_scales.json"))
        q.save(home/"session.json",cfg)
        print("expose",height,tensor,flush=True)
        receipt=compile_context(home,cfg,exe,env)
        q.save(home/"receipt.json",dict(key=k,session_sha=q.digest(home/"session.json"),**receipt))
    return home


def study(height,frames,sdk):
    exe,env,lib=sdk
    base,src=g.source(height)
    group={"stock":base}
    # Same-sized early value with a shorter lifetime versus the late skip.
    for tensor in ("b00_end","b00_fadd"):
        group[tensor]=expose(height,tensor,sdk)
    folder,refs=timing.inputs(height,frames)
    checks={}
    for tensor,home in group.items():
        if tensor=="stock":
            continue
        with tempfile.TemporaryDirectory(dir=home) as tmp:
            ios=[{"in":{"b0_in":str(folder/f"{i}.input")},
                  "out":{"b70_end":f"{i}.raw",tensor:"boundary.raw"}} for i in range(len(frames))]
            taps.replay(home,src.name,Path(tmp),ios)
            checks[tensor]=[q.digest(Path(tmp)/f"{i}.raw")==digest for i,digest in enumerate(refs["raw"])]
    times={n:[] for n in group}
    with device(),tempfile.TemporaryDirectory(dir=g.ROOT) as tmp:
        # No benchmark reports in the stock folder.
        for n,home in group.items():
            d=Path(tmp)/n
            (d/"context").mkdir(parents=True)
            g.c.shutil.copyfile(home/"context/context.bin",d/"context/context.bin")
            cfg=q.read(home/"session.json")
            cfg["graphs"][0]["graph"]=str(home/"graphs"/src.name)
            q.save(d/"session.json",cfg)
        for i in range(4):
            for n in q.order(list(group),i):
                row=q.measure(exe,env,Path(tmp)/n,src.name,20,i,None)
                times[n].append(row["median_ms"])
    report=dict(checks=checks,times=times,medians={n:median(v) for n,v in times.items()},
                input_key=refs["key"],sources={n:q.read(d/"receipt.json")["key"] for n,d in group.items()})
    q.save(g.ROOT/"exposure"/f"{height}.json",report)
    print(height,checks,report["medians"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames-list",required=True,type=Path)
    args=p.parse_args()
    data=timing.player.split(args.frames_list)
    timing.player.validate_split(data)
    sdk=tools()
    tasks=[(h,t) for h in (328,360) for t in ("b00_end","b00_fadd")]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda spec:expose(*spec,sdk),tasks))
    for h in (328,360):
        study(h,next(iter(data["validation"].values())),sdk)
