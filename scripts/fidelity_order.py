"""Confirm an A640-first build with stock registration order and all chained presets."""
import argparse
from pathlib import Path
import tempfile
from types import SimpleNamespace

from scripts import fidelity_control as c, fidelity_cliff as cliff, fidelity_validate as val
from scripts import verify_preseta_ladder as ladder
from scripts.fidelity_control import q, CLIFF


def confirm(data,dataset,runs=20,rounds=4):
    stock,reverse=cliff.control("a-full"),cliff.control("a-reverse")
    q.require(stock and reverse,"Build both full ladders first")
    cfg=q.read(stock/"session.json")
    other=q.read(reverse/"session.json")
    other["graphs"].reverse()
    q.require(cfg==other,"Order test requires matched flags")
    for g in cfg["graphs"]:
        q.require(c.graph_key(stock/"graphs"/g["name"])==c.graph_key(reverse/"graphs"/g["name"]),
                  "Graph mismatch in order test")
    token=c.key([c.fingerprint(stock),c.fingerprint(reverse),dataset,val.platform(),
                 q.digest(val.player.binary()),q.digest(Path(__file__)),runs,rounds])
    root=CLIFF/"order"/token[:20]
    root.mkdir(exist_ok=True,parents=True)
    result=root/"results.json"
    if not result.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            work=Path(tmp)
            # Reuse the measured reverse compilation verbatim. Only reset
            # runtime registration order so the two arms differ in one way.
            candidate=work/"candidate"
            c.shutil.copytree(reverse,candidate)
            q.save(candidate/"session.json",cfg)
            path=work/"validation.txt"
            path.write_text("".join(str(p)+"\n" for p in next(iter(data["validation"].values()))),encoding="utf8")
            args=SimpleNamespace(sdk_htp=True,frames_list=path,report=root/"matrix.json",runs=runs,rounds=rounds)
            with c.device():
                report=ladder.compare_ladders(args,{"control":stock,"stock":candidate},"preset-a",sequence=True)
            perf={}
            for tag,pair in report["ms"].items():
                a,b=pair["control"],pair["stock"]
                perf[tag]=dict(control=a["median"],reversed=b["median"],change_pct=100*(b["median"]/a["median"]-1),
                               p95_change_pct=100*(b["p95"]/a["p95"]-1),wins=sum(
                                   r["stock"][tag]["median"]<r["control"][tag]["median"] for r in report["rounds"]))
            validation={w:val.assess("a",w,candidate,data,dataset,crops=False) for w in c.WIDTHS}
            q.require(all(row["tier"]=="byte-matched" for row in validation.values()),"Reverse changed the player")
            gated=perf["1x_640"]
            locked=None
            if gated["change_pct"]<=-1 and gated["wins"]*4>=3*rounds and gated["p95_change_pct"]<=0:
                locked=val.assess("a",640,candidate,data,dataset,split="final",crops=False)
            q.save(result,dict(key=token,perf=perf,validation=validation,locked=locked,installed=False))
    q.save(CLIFF/"order.json",q.read(result))
    print(q.read(result)["perf"]["1x_640"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames-list",type=Path,required=True)
    args=p.parse_args()
    data=val.player.split(args.frames_list)
    confirm(data,val.player.validate_split(data))
