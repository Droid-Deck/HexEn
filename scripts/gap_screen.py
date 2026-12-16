"""Repeat a matched multi-candidate A448/A512 comparison and check the fastest whole graph."""
import argparse
import shutil
import tempfile
import time
from pathlib import Path

from scripts import gap_graphs as g, gap_grid, gap_ladder, gap_replay as replay, gap_validate as validation
from scripts.fidelity_control import q
from scripts.fidelity_validate import assess


def qualify(height,trial):
    """Report every rejection and retain stock when none pass."""
    base=g.source(height)[0]
    budget=gap_ladder.spill(base)
    modes={}
    for label,arm in trial["arms"].items():
        if label=="stock":
            continue
        home=g.path(height,label)
        q.require(q.read(home/"receipt.json")["binary_sha"]==trial["meta"]["contexts"][label],
                  "Timing refers to another build")
        metrics=validation.gate(dict(control=trial["samples"]["stock"],trial=trial["samples"][label]),
                                budget,gap_ladder.spill(home))
        if not (arm["exact"] and trial["arms"]["stock"]["exact"]):
            metrics["rejected"].append("raw mismatch")
        modes[label]=metrics
    return modes


def player_check(height,mode,data):
    base,src=g.source(height)
    trial=g.path(height,mode)
    contract=q.read(trial/"contract.json")
    q.require(not contract["meta"]["cuts"] and contract["meta"]["base"]==g.c.graph_key(src),
              "Expected single O3 graph with original boundaries")
    return isolated_check(g.REALTIME[height],base,trial,mode,contract["stages"][src.name]["nodes"],data)


def isolated_check(width,base,trial,mode,nodes,data):
    meta=q.read(base/"unified_manifest.json")
    slot,=meta["graphs"]
    q.require(slot["name"]==f"g_{width}","Incorrect CPU boundary")
    slot.update(schedule=mode,nodes=nodes)
    with tempfile.TemporaryDirectory(dir=gap_grid.ROOT) as tmp:
        stage=Path(tmp)
        (stage/"context").mkdir()
        for file in ("context/context.bin","session.json","compile.json"):
            shutil.copyfile(trial/file,stage/file)
        for file in (slot["weights_file"],"cpu_front_back_weights.bin"):
            shutil.copyfile(base/file,stage/file)
        q.save(stage/"unified_manifest.json",meta)
        return assess("a",width,stage,data,replay.player.validate_split(data),crops=False)


def screen(height,labels,data):
    raw=replay.run(height,labels,next(iter(data["validation"].values())),32,6)
    stats=qualify(height,raw)
    ranked=sorted(labels,key=lambda m:stats[m]["stats"]["trial"]["median"])
    result=dict(key=raw["key"],width=g.REALTIME[height],arms=stats,checks={},candidate="stock")
    for name in ranked:
        row=stats[name]
        print(result["width"],name,round(row["speedup_pct"],3),row["rejected"],flush=True)
        if name==ranked[0] or not row["rejected"]:
            check=player_check(height,name,data)
            result["checks"][name]=check
            if check["tier"]!="byte-matched":
                row["rejected"].append("history mismatch")
        if not row["rejected"] and result["candidate"]=="stock":
            result["candidate"]=name
    q.save(gap_grid.ROOT/f"screen-{result['width']}.json",result)
    return result


def whole_modes(width,steps):
    modes=["tune_whole_4600","grid_whole_200002",
           "grid_whole_200004" if width==448 else "grid_whole_200003"]
    if steps!="000000":
        modes.insert(1,"grid_whole_"+steps)
    return list(dict.fromkeys(modes))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames-list",required=True,type=Path)
    p.add_argument("--wait",type=int,default=0)
    p.add_argument("--width",choices=g.REALTIME.values(),type=int)
    a=p.parse_args()
    data=replay.player.split(a.frames_list)
    replay.player.validate_split(data)
    pending={h:w for h,w in g.REALTIME.items() if a.width is None or w==a.width}
    deadline=time.monotonic()+a.wait
    while pending:
        for h,w in list(pending.items()):
            steps=q.read(gap_grid.ROOT/f"proposal-{w}.json")["steps"]
            modes=whole_modes(w,steps)
            if not all((g.ROOT/f"{h}-{name}"/"index.json").exists() for name in modes):
                continue
            screen(h,modes,data)
            del pending[h]
        if pending:
            q.require(time.monotonic()<deadline,f"Missing compiled candidates for {pending}")
            time.sleep(15)
