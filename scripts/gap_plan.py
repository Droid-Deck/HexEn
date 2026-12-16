"""Additional partitions and shortest measured path through a fixed Preset A graph."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from pathlib import Path
from statistics import median
import time

from scripts import gap_graphs as g
from scripts.fidelity_control import q,tools

PARTS={
    "pairs":(0,2,4,6,8,14,38,55,61,63,65,67,69),
    "singles":(0,1,2,3,4,5,6,7,8,14,38,55,61,62,63,64,65,66,67,68,69),
    "middle":(0,4,8,14,38,55,61,65,69),
    "light":(0,4,8,61,65,69),
    "shallow":(0,4,65,69),
    "deep":(0,8,61,69),
    "sides":(0,4,8,69),
    "late":(0,61,65,69),
    "front":(0,4,69),
    "back":(0,65,69),
    "down":(0,8,69),
    "up":(0,61,69),
    "depth":(0,2,4,8,22,47,61,65,67,69),
    "center":(0,4,8,38,61,65,69),
    "links":(2,6,14,55,63,67),
    "neck":(0,4,8,14,55,61,65,69),
    "ends":(4,8,14,55,61,65),
}


def assign(mode):
    if mode.startswith(("tune_","grid_")):
        assign(mode.split("_")[1])
        return
    if mode in PARTS:
        g.CUTS[mode]=PARTS[mode]
    elif mode.startswith("path_"):
        cuts=tuple(int(b) for b in mode.split("_")[1:])
        q.require(mode=="path_"+"_".join(map(str,cuts)) and sorted(set(cuts))==list(cuts)
                  and min(cuts)>=0 and max(cuts)<70 and 39 not in cuts,"Invalid cut sequence")
        g.CUTS[mode]=cuts
    q.require(mode in g.CUTS,"Unrecognized partition")


def search(entries):
    """Every edge is a whole timed stage with live outputs. Estimates require a joint rerun."""
    costs=defaultdict(list)
    for cuts,stages in entries:
        limits=(-1,*cuts,70)
        q.require(len(limits)==len(stages)+1,"Wrong number of stage costs")
        for a,b,ms in zip(limits,limits[1:],stages):
            q.require(-1<=a<b<=70 and ms>0,"Invalid span")
            costs[a,b].append(ms)
    best={-1:(0.,())}
    for a,b in sorted(costs):
        if a in best:
            cost,path=best[a]
            choice=(cost+median(costs[a,b]),path+(b,))
            best[b]=min(choice,best[b]) if b in best else choice
    q.require(70 in best,"No complete chain")
    return best[70][0],best[70][1][:-1]


def select(height):
    entries=[]
    stamp=None
    for p in sorted((g.ROOT/"timing").glob("*/results.json")):
        row=q.read(p)
        if row["meta"]["height"]!=height:
            continue
        for name,r in row["arms"].items():
            if name=="stock" or name.endswith("-copy") or not r["exact"]:
                continue
            parent=g.path(height,name)
            if not parent or q.read(parent/"receipt.json")["binary_sha"]!=row["meta"]["contexts"][name]:
                continue
            meta=q.read(parent/"contract.json")["meta"]
            if not meta["cuts"] or meta["plan"]:
                continue
            signature=(meta["base"],row["meta"]["inputs"]["files"],row["meta"]["identity"])
            if stamp is None:
                stamp=signature
            if stamp==signature:
                stages=[median(sample["stages"][f"part{i}"]["median"] for sample in row["samples"][name])
                    for i in range(len(meta["cuts"])+1)]
                entries.append((tuple(meta["cuts"]),stages))
    cost,cuts=search(entries)
    mode=next((k for k,v in {**g.CUTS,**PARTS}.items() if v==cuts),"path_"+"_".join(map(str,cuts)))
    print(height,mode,cuts,round(cost,3),"ms estimate only",flush=True)
    return mode


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("labels",nargs="+")
    p.add_argument("--jobs",type=int,choices=range(1,9),default=2)
    p.add_argument("--wait",type=int,default=0)
    a=p.parse_args()
    sdk=tools()
    def task(label):
        h,m=label.split("-")
        h=int(h)
        start=time.monotonic()
        while h not in g.REALTIME and not (g.CLIFF/"controls"/g.SOURCES[h]/"index.json").exists():
            q.require(time.monotonic()-start<a.wait,"Control not ready")
            time.sleep(15)
        if m=="select":
            m=select(h)
        assign(m)
        g.build(h,m,sdk)
    def run(label):
        try:
            task(label)
        except Exception as e:
            print("failed",label,repr(e),flush=True)
            return label
    with ThreadPoolExecutor(a.jobs) as pool:
        failures=list(filter(None,pool.map(run,dict.fromkeys(a.labels))))
    q.require(not failures,"Failed partitions: "+str(failures))


if __name__=="__main__":
    main()
