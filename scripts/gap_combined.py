"""Verify the private A448 plus five-stage A640 option without installing either change."""
import argparse
from pathlib import Path

from scripts import gap_grid, gap_ladder, gap_playback as playback, gap_screen, gap_validate as v
from scripts.fidelity_control import q
from scripts.gap_duel import FIVE

A448="grid_whole_200004"


def build(data):
    frames=next(iter(data["validation"].values()))
    samples=v.replay.run(256,[A448],frames,24,4)
    q.require(not gap_screen.qualify(256,samples)[A448]["rejected"],"A448 screen failed")
    q.require(gap_screen.player_check(256,A448,data)["tier"]=="byte-matched","A448 history changed")
    return gap_ladder.build(FIVE,{"g_448":v.g.path(256,A448)})


def locate():
    root=gap_grid.ROOT/"combined"/FIVE
    token=q.read(root/"index.json")["key"]
    trial=root/token[:20]
    q.require(v.c.ready(trial,token),"Unverified combined build")
    base=v.cliff.control("a-full")
    five=v.locate(FIVE)
    parts=v.match(base,five)
    original=q.read(five/"unified_manifest.json")
    changed=q.read(trial/"unified_manifest.json")
    q.require(q.read(five/"session.json")==q.read(trial/"session.json"),"Physical options changed")
    graphs=q.read(trial/"compile.json")
    q.require([g["name"] for g in graphs["graphs"]]==["g_320","g_384","g_448","g_512",*parts],
              "Compile order changed")
    target,=[g for g in original["graphs"] if g["name"]=="g_448"]
    source=v.g.path(256,A448)
    target.update(schedule=A448,nodes=q.read(source/"contract.json")["stages"]["g_448"]["nodes"])
    q.require(original==changed,"Unexpected grid or preset change")
    for slot in original["graphs"]:
        file=slot["weights_file"]
        q.require(q.digest(base/file)==q.digest(trial/file),"CPU weights changed")
    for row in graphs["graphs"]:
        label=row["name"]
        ref=source if label=="g_448" else five
        q.require(v.c.graph_key(ref/"graphs"/label)==v.c.graph_key(trial/"graphs"/label)
                  or (label=="g_448" and same_graph(ref/"graphs"/label,trial/"graphs"/label)),
                  "Unexpected tensor change")
    stock=q.read(base/"compile.json")["compiled_htp"]
    htp=graphs["compiled_htp"]
    for label in ("g_320","g_384","g_448","g_512"):
        q.require(htp[label]["spill_fill_buffer_bytes"]<=stock[label]["spill_fill_buffer_bytes"],
                  f"{label} exceeds stock spill budget")
    q.require(sum(htp[n]["spill_fill_buffer_bytes"] for n in parts)<=stock["g_640"]["spill_fill_buffer_bytes"],
              "A640 exceeds stock spill budget")
    return base,trial


def same_graph(src,dst):
    """A448 weight references change from relative parent references to local files."""
    def normalized(d):
        nodes,ts=q.load_graph(d)
        for t in ts:
            if t[-1]!="-":
                t[-1]=q.digest(d/t[-1])
        return nodes,ts,q.read(d/"axis_scales.json")
    return normalized(src)==normalized(dst)


def artifacts(base,trial,exe,dataset):
    return [dataset,v.c.fingerprint(base),v.c.fingerprint(trial),q.digest(exe),q.digest(v.player.binary())]


def verify(data):
    dataset=v.player.validate_split(data)
    base,trial=locate()
    exe=v.build_overlay()
    key=v.c.key([*artifacts(base,trial,exe,dataset),v.val.platform(),q.digest(Path(__file__))])
    root=trial.parent
    result=dict(key=key,dataset=dataset,checks={},renders={},verified=False)
    for width in v.c.WIDTHS:
        for split in (("validation","final") if width in (448,640) else ("validation",)):
            check=v.val.assess("a",width,trial,data,dataset,split=split,crops=False)
            q.require(check["tier"]=="byte-matched","History changed")
            result["checks"][f"{width}-{split}"]=check
            print(width,split,check["tier"],flush=True)
    for split in ("validation","final"):
        for scene,seq in data[split].items():
            pair=[v.batch(home,seq,exe,v.c.tools()[1],root) for home in (base,trial)]
            hashes=[{k:r["hashes"] for k,r in p.items()} for p in pair]
            q.require(hashes[0]==hashes[1] and len(hashes[0])==12,"Display mismatch")
            result["renders"][split+"-"+scene]=hashes[0]
    perf=playback.measure(base,trial,exe,data,root,key)
    result["stats"]=perf["stats"]
    result["rejected"]=[name for name,row in perf["stats"].items() if ("448" in name or "640" in name)
                        and (row["wins"]<3 or row["reduction_pct"]<1
                             or row["trial"]["qnn"]["p95"]>row["control"]["qnn"]["p95"])]
    result["verified"]=not result["rejected"]
    q.save(root/"verification.json",result)
    print("Combined",result["verified"],result["rejected"],flush=True)


def command():
    base,trial=locate()
    record=q.read(trial.parent/"verification.json")
    perf=q.read(trial.parent/"playback.json")
    q.require(record["verified"] and record["key"]==perf["key"] and len(perf["rounds"])==4 and
              playback.compare(perf["rounds"])==record["stats"] and
              playback.matches(record["key"],artifacts(base,trial,v.build_overlay(),record["dataset"]),
                               v.val.platform(),q.digest(Path(__file__))),"Missing or stale combined evidence")
    print(r".\HexEn.ps1 --config",trial.relative_to(v.c.ROOT),"--preset 1x_448 --attention stock --no-prefs --no-auto-preset")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("confirm","verify","launch-command"))
    parser.add_argument("--frames-list",type=Path)
    a=parser.parse_args()
    if a.action!="launch-command":
        if not a.frames_list:
            parser.error("--frames-list required")
        data=v.player.split(a.frames_list)
        v.player.validate_split(data)
        if a.action=="confirm":
            build(data)
        verify(data)
    command()
