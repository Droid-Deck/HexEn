"""Verify matched fresh ladders against the installed player without touching installed bundles."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import tempfile
import time
from scripts import fidelity_control as c, fidelity_cliff as cliff, fidelity_validate as val
from scripts import verify_preseta_ladder as ladder
from scripts.fidelity_control import q,CLIFF


def check(f,data,dataset,rounds=2,runs=12):
    folder=cliff.control(f+"-full")
    q.require(folder is not None,"Missing fresh production ladder")
    production=c.bundle(f)
    k=c.key([c.fingerprint(production),c.fingerprint(folder),dataset,rounds,runs,
             q.digest(Path(ladder.__file__)),q.digest(val.player.binary()),val.platform()])
    root=CLIFF/"ladders"/k[:20]
    root.mkdir(parents=True,exist_ok=True)
    path=root/"matrix.json"
    if not path.exists() or len(q.read(path)["rounds"])!=rounds:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            frames=Path(tmp)/"validation.txt"
            frames.write_text("".join(str(p)+"\n" for p in next(iter(data["validation"].values()))),encoding="utf8")
            args=SimpleNamespace(sdk_htp=True,frames_list=frames,report=path,runs=runs,rounds=rounds)
            with c.device():
                ladder.compare_ladders(args,{"control":production,"stock":folder},"preset-"+f,sequence=True)
    results={}
    for w in c.WIDTHS:
        r=val.assess(f,w,folder,data,dataset,crops=False)
        results[w]=r
        print(f,w,"full ladder",r["tier"],flush=True)
    q.save(CLIFF/f"{f}-matrix.json",dict(key=k,results=results,ladder=q.read(path)))
    q.require(all(r["tier"]=="byte-matched" for r in results.values()),"Fresh ladder changed output")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames-list",type=Path,required=True)
    p.add_argument("--wait",type=int,default=0)
    p.add_argument("--families",nargs="+",default=list("ba"),choices=list("ab"))
    args=p.parse_args()
    data=val.player.split(args.frames_list)
    dataset=val.player.validate_split(data)
    for family in args.families:
        start=time.monotonic()
        while not (CLIFF/"controls"/(family+"-full")/"index.json").exists() and time.monotonic()-start<args.wait:
            time.sleep(30)
        check(family,data,dataset)
