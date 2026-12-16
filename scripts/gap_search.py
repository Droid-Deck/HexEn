"""Choose and replay independent A448/A512 row limits. Never install the result."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

from scripts import gap_graphs as g, gap_grid as grid, gap_plan, gap_replay, gap_validate
from scripts.fidelity_control import q


def select(stages):
    """Use stock for near ties. Treat fragment timings as proposals only."""
    picks=[]
    for label in ("s0","s1","s2","s4","s5","s6"):
        rows=stages[label]
        base,=[v for v in rows if v["rows"]==0]
        q.require(base["exact"] and base["ms"]>0,"Unstable stock stage")
        eligible=[r for r in rows if r["exact"] and r["ms"]>0 and r["p95"]<=base["p95"]]
        best=min(eligible,key=lambda row:(row["ms"],row["spill"],row["rows"]))
        picks.append(best["rows"] if best["ms"]<base["ms"]*.995 else 0)
    return "".join(map(str,picks))


def proposal(width):
    stages={}
    keys={}
    for group in grid.GROUPS:
        parent=grid.ROOT/f"{width}-{group}"
        report=q.read(parent/"current.json")
        key=report["key"]
        q.require(g.c.ready(parent/key[:20],key) and
                  q.read(parent/key[:20]/"scores.json")["stages"]==report["stages"],"Stale stage results")
        keys[group]=key
        stages.update(report["stages"])
    steps=select(stages)
    q.save(grid.ROOT/f"proposal-{width}.json",dict(steps=steps,keys=keys,stages=stages))
    return steps


def build(height,layout,steps,sdk):
    mode=f"grid_{layout}_{steps}"
    gap_plan.assign(mode)
    return g.build(height,mode,sdk)


def check(height,modes,frames):
    result=gap_replay.run(height,modes,frames,24,4)
    stock=g.source(height)[0]
    def spill(path):
        return sum(v["spill_fill_buffer_bytes"] for v in q.read(path/"compile.json")["compiled_htp"].values())
    stats={}
    for m in modes:
        verdict=gap_validate.gate(dict(control=result["samples"]["stock"],trial=result["samples"][m]),
                                  spill(stock),spill(g.path(height,m)))
        if not (result["arms"]["stock"]["exact"] and result["arms"][m]["exact"]):
            verdict["rejected"].append("Output changed")
        stats[m]=verdict
        print(height,m,round(verdict["speedup_pct"],2),verdict["rejected"],flush=True)
    q.save(grid.ROOT/f"timing-{result['key'][:20]}.json",dict(key=result["key"],modes=stats))


def search(width,layouts,sdk,frames,deadline,jobs):
    height,=[h for h,w in g.REALTIME.items() if width==w]
    while not all((grid.ROOT/f"{width}-{name}"/"current.json").is_file() for name in grid.GROUPS):
        q.require(time.monotonic()<deadline,"Run scripts.gap_grid first")
        time.sleep(10)
    steps=proposal(width)
    print("Proposed",width,steps,flush=True)
    if steps=="000000":
        print("No stage won",width,flush=True)
        return
    with ThreadPoolExecutor(jobs) as pool:
        builds={layout:pool.submit(build,height,layout,steps,sdk) for layout in layouts}
        while not g.cliff.control(g.SOURCES[height]):
            q.require(time.monotonic()<deadline,"Missing stock control")
            time.sleep(10)
        # The full graph can take much longer to finalize than the partitions.
        for group in ([k for k in layouts if k!="whole"],[k for k in layouts if k=="whole"]):
            if group:
                for k in group:
                    builds[k].result()
                check(height,[f"grid_{k}_{steps}" for k in group],frames)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames-list",required=True,type=Path)
    p.add_argument("--widths",nargs="+",choices=list(g.REALTIME.values()),type=int,default=list(g.REALTIME.values()))
    p.add_argument("--layouts",nargs="+",choices=["whole","light","sides","shallow","back","outer"],
                   default=["whole","light","sides","shallow","back","outer"])
    p.add_argument("--wait",type=int,default=0)
    p.add_argument("--jobs-per-width",type=int,choices=(1,2,3,4),default=3)
    args=p.parse_args()
    data=gap_replay.player.split(args.frames_list)
    gap_replay.player.validate_split(data)
    frames=next(iter(data["validation"].values()))
    sdk=g.c.tools()
    end=time.monotonic()+args.wait
    with ThreadPoolExecutor(2) as pool:
        tasks=[pool.submit(search,w,list(dict.fromkeys(args.layouts)),sdk,frames,end,args.jobs_per_width)
               for w in dict.fromkeys(args.widths)]
        for t in tasks:
            t.result()
