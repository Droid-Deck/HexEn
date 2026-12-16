"""Resumable, private HexEn experiments. No install, import, upload or training step."""
import argparse
from dataclasses import asdict,replace
from pathlib import Path

from scripts import fidelity_control as c, fidelity_cliff as cliff, fidelity_search as search
from scripts import fidelity_validate as val, fidelity_numbers as metrics
from scripts.fidelity_search import Trial
from scripts.fidelity_control import q,HOME

PRESETS=("numerical","quick","c32","cliff","dynamic","fidelity-first")
CONFIG=c.ROOT/"scripts"/"fidelity_v1.json"


def options(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("preset",choices=(*PRESETS,"report","baseline","validate","bands","extra","windows","branches","offline","replay"))
    p.add_argument("--config",type=Path,default=CONFIG)
    p.add_argument("--frames-list",type=Path,help="Private 2880x1800 BGRA split JSON or sequential frame list")
    p.add_argument("--families",nargs="+",choices=("a","b"))
    p.add_argument("--grids",nargs="+",type=int,choices=c.WIDTHS)
    p.add_argument("--blocks",nargs="+",help="Single-site V4 filters such as b00 b01")
    p.add_argument("--mask",type=Path,help="Replay a saved trial.json (recheck constituent gates)")
    p.add_argument("--formula",choices=[f"V{i}" for i in range(6)])
    p.add_argument("--precision",type=int,choices=[0,8,16])
    p.add_argument("--mix-bits",type=int,choices=(0,16),default=0)
    p.add_argument("--width",type=int,choices=[4,8,16,32])
    p.add_argument("--schedule",help="installed, e3d4 or an A640 band control")
    for name in ("runs","rounds","jobs","limit","seed","count"):
        p.add_argument("--"+name,type=int)
    p.add_argument("--retry",action="store_true")
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--resume",action="store_true",help="Default. Resume by content hash")
    args=p.parse_args(argv)
    cfg=q.read(args.config)
    q.require(cfg["schema"]==1,"Unknown experiment schema")
    settings={**cfg["defaults"],**cfg["presets"].get(args.preset,{})}
    for k,value in settings.items():
        if getattr(args,k,None) is None:
            setattr(args,k,value)
    q.require(args.runs>=10 and args.rounds>=2 and args.rounds%2==0 and 1<=args.jobs<=8
              and args.count>0 and args.limit>=0,"Invalid run settings")
    q.require(set(args.grids)<=set(c.WIDTHS) and set(args.families)<={"a","b"},"Invalid targets")
    return args


def group_masks(sites,final):
    interior=sites[1:]
    q.require(len(interior)%2==0,"Check actual half-grid symmetry")
    half=len(interior)//2
    return list(dict.fromkeys(tuple(s) for s in (
        interior[:half],interior[half:],interior,sites+[final]) if len(s)>1))


def members(spec):
    common=replace(spec,mask=(),terminal="V0",width=4,adapter="M0",pooling="D0",mix_bits=0)
    out=[replace(common,mask=(b,)) for b in spec.mask]
    if spec.terminal!="V0":
        out.append(replace(common,terminal=spec.terminal,width=spec.width,mix_bits=spec.mix_bits))
    if spec.adapter!="M0":
        out.append(replace(common,adapter=spec.adapter,precision=0,radius=0))
    if spec.pooling!="D0":
        out.append(replace(common,pooling=spec.pooling,precision=0,radius=0))
    return out


def admissible(spec,evidence,dataset):
    parts=members(spec)
    if len(parts)<2:
        return True
    tiers=set()
    for part in parts:
        r=evidence.get(part)
        if not r:
            return False
        m=r["quality"]
        if m["dataset"]!=dataset or m["split"]!="validation" or m["policy"]!=metrics.POLICY_VERSION:
            return False
        tiers.add(m["tier"])
    return len(tiers)==1 and tiers<={"byte-matched","near"}


def extras(f,w):
    yield Trial(f,w,pooling="D4")
    for m in ("M1","M2"):
        yield Trial(f,w,adapter=m)
    for width in (8,16,32):
        yield Trial(f,w,terminal="V2",width=width)
    yield Trial(f,w,terminal="V4",precision=8)
    if f=="b":
        for v in ("V2","V3","V4"):
            yield Trial(f,w,terminal=v,mix_bits=16)


def plan(args):
    singles=[]
    groups=[]
    for w in args.grids:
        for f in args.families:
            info=search.description(f,w)
            final=info["final"]
            sites=info["regular"]
            candidates=list(search.discover(f,w,args.preset=="quick"))
            if args.preset=="c32":
                candidates=[s for s in candidates if s.terminal in ("V0","V4")]
            if args.preset in ("baseline","cliff","bands"):
                candidates=[]
            if args.preset=="extra":
                candidates=list(extras(f,w))
            if args.blocks:
                selected=[b for b in args.blocks if b in [*sites,final]]
                candidates=[Trial(f,w,(b,)) if b!=final else Trial(f,w,terminal="V4") for b in selected]
            if args.formula:
                candidates=[Trial(f,w,terminal=args.formula)]
            for t in candidates:
                singles.append(replace(t,precision=args.precision if args.precision is not None else t.precision,
                                       width=args.width or t.width,schedule=args.schedule or t.schedule,mix_bits=args.mix_bits or t.mix_bits))
            if args.preset in ("c32","dynamic","fidelity-first") and not (args.blocks or args.formula):
                for mask in group_masks(sites,final):
                    groups.append(Trial(f,w,tuple(b for b in mask if b!=final),
                                        "V4" if final in mask else "V0"))
    if args.mask:
        spec=q.read(args.mask)
        spec=spec.get("spec",spec)
        replay=Trial(**dict(spec,mask=tuple(spec["mask"])))
        replay.validate()
        q.require(replay.family in args.families and replay.grid in args.grids,"Include the saved target")
        return (members(replay),[replay]) if len(members(replay))>1 else ([replay],[])
    return list(dict.fromkeys(singles)),list(dict.fromkeys(groups))


def work(specs,args,data,dataset,evidence,errors):
    items=[s for s in specs if s not in evidence]
    if args.limit:
        items=items[:max(0,args.limit-len(evidence))]
    if args.preset=="validate":
        homes=[val.existing(s) for s in items]
    else:
        homes=search.compile_trials(items,args.jobs,args.retry)
    for spec,home in zip(items,homes):
        if not home:
            errors.append([spec.label,"No accepted compile receipt"])
            continue
        try:
            evidence[spec]=val.validate_trial(spec,home,data,dataset,args.runs,args.rounds)
        except Exception as error:
            errors.append([spec.label,repr(error)])


def run(args):
    from scripts import fidelity_report
    if args.preset=="report":
        return fidelity_report.report()
    if args.preset=="windows":
        from scripts import fidelity_windows
        return print("32 signed independent MatMul probes") if args.dry_run else fidelity_windows.run(args.seed,args.runs)
    singles,groups=plan(args) if args.preset not in ("replay","branches","offline") else ([],[])
    specs=singles+groups
    for t in specs:
        t.validate()
    count=len(specs)
    print("Individual + conditional candidates",len(singles),len(groups))
    for t in specs:
        print(t.label)
    print("Uncached candidate planning estimate only (excludes controls/taps):",
          round(count*.48,1),"GiB,",round(sum(10 if x.family=="a" else 4 for x in specs)/args.jobs,1),
          "minutes at 384. Larger grids can take hours.")
    if args.dry_run:
        return
    if not args.frames_list and args.preset not in ("baseline","cliff"):
        raise ValueError("Supply --frames-list for real gameplay fidelity")
    data=val.player.split(args.frames_list) if args.frames_list else None
    dataset=val.player.validate_split(data) if data else None
    HOME.mkdir(parents=True,exist_ok=True)
    evidence={}
    errors=[]
    tests=dict(proofs=metrics.proofs(args.seed),controls=metrics.controls(),policy=metrics.POLICY_VERSION,
               thresholds=metrics.LIMITS,floor=metrics.FLOOR,dataset=dataset,seed=args.seed)
    q.save(HOME/"gates.json",tests)
    c.installed()
    tools=c.tools()
    if args.preset=="replay":
        from scripts import fidelity_replay
        return fidelity_replay.controls(data,args.grids,args.runs,args.rounds)
    if args.preset in ("branches","offline"):
        from scripts import fidelity_branches,fidelity_offline
        for w in args.grids:
            for f in args.families:
                frames=next(iter(data["validation"].values()))[:args.count]
                if args.preset=="branches":
                    fidelity_branches.run(f,w,frames)
                else:
                    fidelity_offline.controls(f,w,frames,args.seed)
        return
    if args.preset=="cliff":
        from scripts import fidelity_stages, fidelity_probe, fidelity_scaling, fidelity_interior
        c.controls(args.jobs)
        for f in args.families:
            cliff.sweep(f,args.shapes)
        cliff.measure(args.runs,args.rounds)
        fidelity_probe.profile()
        fidelity_stages.cuts(min(2,args.jobs))
        for label in ("a512-o2","a640-o2",*("a"+s+"-o2" for s in args.shapes)):
            fidelity_scaling.detail(label,int(label[1:4]),args.runs)
        fidelity_interior.test()
        fidelity_report.cliff()
        if args.preset=="cliff" and not data:
            return
    if args.preset in ("cliff","bands"):
        from scripts import fidelity_bands
        from scripts import fidelity_replay
        if args.preset=="cliff":
            from scripts import fidelity_order, fidelity_matrix
            for family in args.families:
                fidelity_matrix.check(family,data,dataset)
            fidelity_order.confirm(data,dataset)
        fidelity_replay.controls(data,args.grids,args.runs,args.rounds)
        fidelity_bands.run(data,dataset,args.jobs,args.runs,args.rounds)
        fidelity_bands.run(data,dataset,args.jobs,args.runs,args.rounds,strips=True)
        return fidelity_report.report()
    for f in args.families:
        for w in args.grids:
            info=search.description(f,w)
            q.save(HOME/f"inventory-{f}{w}.json",info)
            opt=2 if f=="a" and w>=640 else 3
            c.build(f"{f}{w}-o{opt}",f,w,opt,False,*tools)
            if data:
                from scripts import fidelity_sensitivity
                fidelity_sensitivity.run(f,w,data)
                for bundle in (c.bundle(f),val.fresh(f,w)):
                    r=val.assess(f,w,bundle,data,dataset,crops=False)
                    q.require(r["tier"]=="byte-matched","Stock repeat failed")
                if args.preset in ("numerical","quick","dynamic","fidelity-first") and not args.mask:
                    from scripts.fidelity_reference import study
                    try:
                        study(f,w,data,args.count)
                    except Exception as err:
                        errors.append([f+str(w)+" local reference",repr(err)])
    work(singles,args,data,dataset,evidence,errors)
    allowed=[s for s in groups if admissible(s,evidence,dataset)]
    work(allowed,args,data,dataset,evidence,errors)
    for spec in allowed:
        row=evidence.get(spec)
        if row and row["quality"]["tier"] not in ("byte-matched","near"):
            variants=[replace(spec,mask=tuple(b for b in spec.mask if b!=removed)) for removed in spec.mask]
            work([s for s in variants if admissible(s,evidence,dataset)],args,data,dataset,evidence,errors)
    if args.preset in ("dynamic","fidelity-first") and not (args.blocks or args.formula or args.mask):
        from scripts import fidelity_windows
        try:
            fidelity_windows.run(args.seed,args.runs)
        except Exception as error:
            errors.append(["window contracts",repr(error)])
        more=[s for w in args.grids for f in args.families for s in extras(f,w)]
        work(more,args,data,dataset,evidence,errors)
        joint=[replace(t,adapter=m) for t in singles for m in ("M1","M2") if t.terminal!="V0" or t.mask]
        work([s for s in joint if admissible(s,evidence,dataset)],args,data,dataset,evidence,errors)
    if args.preset in ("numerical","quick","dynamic","fidelity-first") and not (args.mask or args.formula or args.blocks):
        from scripts import fidelity_branches,fidelity_offline
        for w in args.grids:
            for f in args.families:
                label=f+str(w)
                frames=next(iter(data["validation"].values()))[:args.count]
                try:
                    fidelity_offline.controls(f,w,frames,args.seed)
                except Exception as error:
                    errors.append([label+" recovered reference",repr(error)])
                if Trial(f,w,("b00",)) in evidence:
                    try:
                        fidelity_branches.run(f,w,frames)
                    except Exception as error:
                        errors.append([label+" isolation",repr(error)])
    if args.preset=="fidelity-first" and "a" in args.families and 640 in args.grids:
        # Independent stock-only branch. Partial results above survive any
        # failed sizing controls or unavailable counters on this device.
        import copy
        independent=copy.copy(args)
        independent.preset="cliff"
        independent.grids=[512,640]
        independent.runs=24
        try:
            run(independent)
        except Exception as error:
            errors.append(["A640 scaling",repr(error)])
    q.save(HOME/f"{args.preset}-run.json",dict(version=1,tests=tests,errors=errors,
          evidence=[dict(spec=asdict(s),result=r) for s,r in evidence.items()],
          blocked=[asdict(s) for s in groups if s not in allowed],training=False,install=False))
    fidelity_report.report()
    if errors:
        print("Incomplete trials",errors)
        raise SystemExit(1)


if __name__=="__main__":
    run(options())
