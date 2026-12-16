"""A640 surgical diagnostic controls, independently of the attention masks."""
from pathlib import Path
import argparse
from scripts import fidelity_search as search, fidelity_validate as val
from scripts.fidelity_control import q,CLIFF


def experiments():
    return [search.Trial("a",640,schedule=s) for s in ("half","middle","bands")]


def run(data,dataset,jobs,runs=20,rounds=4,strips=False):
    tasks=([search.Trial("a",640,schedule=s) for s in ("c64r6","c64r4","c32r4","c64r6-shift")]
           if strips else experiments())
    homes=search.compile_trials(tasks,jobs)
    records={}
    for spec,home in zip(tasks,homes):
        if home:
            try:
                records[spec.schedule]=val.validate_trial(spec,home,data,dataset,runs,rounds)
            except Exception as error:
                records[spec.schedule]=dict(error=repr(error))
                print("control failed",spec.label,repr(error),flush=True)
        else:
            records[spec.schedule]=dict(error="compile failed")
        q.save(CLIFF/("head-strips.json" if strips else "interior.json"),records)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames-list",type=Path,required=True)
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--strips",action="store_true")
    args=p.parse_args()
    data=val.player.split(args.frames_list)
    run(data,val.player.validate_split(data),args.jobs,strips=args.strips)
