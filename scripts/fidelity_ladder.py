"""Rebuild only timing and parity finalists in production order. Never install a trial."""
from pathlib import Path
import argparse
import shutil
import tempfile
from types import SimpleNamespace

from scripts import fidelity_control as c, fidelity_validate as val, fidelity_bands as bands
from scripts import fidelity_replay, verify_preseta_ladder as ladder
from scripts.fidelity_control import q,HOME
from scripts.fidelity_search import Trial
from scripts.fidelity_cliff import control


def rank(timing,quality):
    arms=timing["arms"]
    trials={}
    for label,arm in arms.items():
        trials["stock" if label=="control" else label]=dict(
            exact=label=="control" or quality[label]["tier"]=="byte-matched",
            rounds=arm["samples"],spill_bytes=arm["htp"]["spill_fill_buffer_bytes"])
    winner=q.rank(trials)
    return dict(winner=winner,trials=trials)


def build(base,single,spec,tools):
    exe,env,lib=tools
    label=f"g_{spec.grid}"
    cfg=q.read(base/"session.json")
    k=c.key([c.fingerprint(base),q.read(single/"receipt.json"),c.identity(exe,lib),q.digest(Path(__file__))])
    root=HOME/"ladders"/k[:20]
    d=root/"bundle"
    if not c.ready(d,k):
        root.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            new=Path(tmp)/"candidate"
            new.mkdir()
            q.save(new/"session.json",cfg)
            manifest=q.read(base/"unified_manifest.json")
            changed,=q.read(single/"unified_manifest.json")["graphs"]
            for i,g in enumerate(manifest["graphs"]):
                origin=base
                if g["name"]==label:
                    q.require(all(g[kk]==changed[kk] for kk in
                        ("name","valid","field","in_scale","out_scale","in_zp","out_zp")),
                        "Input or output encodings changed")
                    origin=single
                    manifest["graphs"][i]=changed
                shutil.copytree(origin/"graphs"/g["name"],new/"graphs"/g["name"])
                shutil.copy2(base/g["weights_file"],new/g["weights_file"])
            shutil.copy2(base/"cpu_front_back_weights.bin",new/"cpu_front_back_weights.bin")
            q.save(new/"unified_manifest.json",manifest)
            print("Rebuilding in full production order",spec.label,flush=True)
            receipt=c.compile_context(new,cfg,exe,env)
            q.save(new/"receipt.json",dict(key=k,session_sha=q.digest(new/"session.json"),**receipt))
            if d.exists():
                d.rename(root/f"stale-{c.time.time_ns()}")
            new.rename(d)
    return d


def confirm(spec,data,dataset,runs=24,rounds=4):
    f,w=spec.family,spec.grid
    full=control(f+"-full")
    single=val.existing(spec)
    q.require(full and single,"Complete the fresh control and candidate first")
    check=val.validate_trial(spec,single,data,dataset,runs,rounds)
    decision=rank(q.read(c.CLIFF/"measure"/check["timing"][:20]/"timing.json"),{"trial":check["quality"]})
    parent=single.parent
    q.save(parent/"isolated-rank.json",decision)
    if decision["winner"]=="stock":
        print("Not a finalist",spec.label,decision["trials"]["trial"]["rejected"],flush=True)
        return
    candidate=build(full,single,spec,c.tools())
    out=candidate.parent
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        frames=Path(tmp)/"frames.txt"
        frames.write_text("".join(str(p)+"\n" for p in next(iter(data["validation"].values()))),encoding="utf8")
        args=SimpleNamespace(sdk_htp=True,frames_list=frames,report=out/"ladder.json",runs=runs,rounds=rounds)
        with c.device():
            ladder.compare_ladders(args,{"control":full,"stock":candidate},"preset-"+f,sequence=True)
    arms={"control":full,"trial":candidate}
    reports={}
    for grid in c.WIDTHS:
        control_quality=val.assess(f,grid,full,data,dataset,crops=False)
        test=val.assess(f,grid,candidate,data,dataset,crops=False)
        q.require(control_quality["tier"]==test["tier"]=="byte-matched","Player parity failed")
        reports[str(grid)]=dict(control=control_quality,trial=test)
    timing=val.cliff.time_set(f,w,arms,runs,rounds)
    verdict=rank(timing,{"trial":reports[str(w)]["trial"]})
    verdict["grids"]=reports
    if verdict["winner"]=="trial":
        verdict["locked"]=val.assess(f,w,candidate,data,dataset,split="final",crops=False)
        if verdict["locked"]["tier"]!="byte-matched":
            verdict["winner"]="stock"
        verdict["rotating"]=fidelity_replay.pair(f,w,arms,next(iter(data["validation"].values())),runs,rounds)
        if not verdict["rotating"]["parity"]:
            verdict["winner"]="stock"
    verdict["deployment"]=False
    q.save(out/"verification.json",verdict)
    print("Provisional full-ladder decision",verdict["winner"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames-list",type=Path,required=True)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--schedule",default="c64r6")
    group.add_argument("--d4-384",action="store_true",help="Test the A384 two-consumer finalist")
    a=p.parse_args()
    data=val.player.split(a.frames_list)
    spec=Trial("a",384,pooling="D4") if a.d4_384 else Trial("a",640,schedule=a.schedule)
    dataset=val.player.validate_split(data)
    if not val.existing(spec):
        from scripts.fidelity_search import compile_trials
        compile_trials([spec],1)
    confirm(spec,data,dataset)
