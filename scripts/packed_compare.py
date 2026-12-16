"""Matched player inputs, registered handoff costs and history checks for the packed study."""
import argparse
from pathlib import Path
import time

from scripts import gap_replay, gap_ladder, gap_screen, gap_validate
from scripts.packed_lab import ROOT, HEIGHT, q, g, c, locate, source


def check(width,specs,kind,data):
    height=HEIGHT[width]
    base,src,_=source(width)
    frames=next(iter(data["validation"].values()))
    candidates={"stock":base}
    key=c.graph_key(src)
    for spec in specs:
        d=locate(width,spec,kind)
        info=q.read(d/"contract.json")
        q.require(info["base"]==key and info["width"]==width and info["mode"]==spec,"Stale parent")
        if kind=="chain" and len(specs)==1:
            candidates["shared"]=d
            candidates["shared-copy"]=d
        else:
            candidates[spec]=d
    raw=gap_replay.compare_contexts(height,candidates,frames,32,6,ROOT/"timing")
    result=dict(key=raw["key"],width=width,kind=kind,arms={},checks={})
    for name,d in candidates.items():
        if name=="stock":
            continue
        row=gap_validate.gate(dict(control=raw["samples"]["stock"],trial=raw["samples"][name]),
                              gap_ladder.spill(base),gap_ladder.spill(d))
        if not raw["arms"][name]["exact"]:
            row["rejected"].append("Changed U16 output")
        if kind=="chain":
            row.update(stages=raw["arms"][name]["stages"],copy_ms=raw["arms"][name]["transfer"],
                       bytes_read=raw["arms"][name]["bytes"])
        result["arms"][name]=row
    if kind=="full":
        fastest=min(result["arms"],key=lambda k:result["arms"][k]["stats"]["trial"]["median"])
        for name,row in result["arms"].items():
            if name==fastest or not row["rejected"]:
                d=candidates[name]
                descriptor=q.read(d/"contract.json")["regions"][src.name]
                reference=g.source(height)[0]
                status=gap_screen.isolated_check(width,reference,d,name,descriptor["nodes"],data)
                result["checks"][name]=status
                if status["tier"]!="byte-matched":
                    row["rejected"].append("History mismatch")
    for name,row in result["arms"].items():
        print(width,name,round(row["speedup_pct"],3),row["rejected"],flush=True)
    q.save(ROOT/"timing"/raw["key"][:20]/"screen.json",result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind",choices=("chain","full"))
    p.add_argument("specs",nargs="+")
    p.add_argument("--frames-list",required=True,type=Path)
    p.add_argument("--wait",type=int,default=0)
    p.add_argument("--widths",nargs="+",type=int,choices=HEIGHT,default=list(HEIGHT))
    a=p.parse_args()
    data=gap_replay.player.split(a.frames_list)
    gap_replay.player.validate_split(data)
    pending=set(a.widths)
    deadline=time.monotonic()+a.wait
    while pending:
        for w in sorted(pending):
            if all((ROOT/str(w)/a.kind/s/"index.json").is_file() for s in a.specs):
                check(w,a.specs,a.kind,data)
                pending.remove(w)
        if pending:
            q.require(time.monotonic()<deadline,f"Contexts missing for {pending}")
            time.sleep(10)


if __name__=="__main__":
    main()
