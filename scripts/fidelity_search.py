"""Content addressed local candidates for the signed V81 fidelity study."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass,asdict
from functools import lru_cache
from pathlib import Path
import tempfile
import time

from scripts import fidelity_control as c, fidelity_c32 as transform
from scripts.attention_modes import stage
from scripts.fidelity_control import q, bundle, HOME, key

TRIALS=HOME/"trials"


@dataclass(frozen=True)
class Trial:
    family: str
    grid: int
    mask: tuple=()
    terminal: str="V0"
    strategy: str="native"
    width: int=4
    batch: int=1
    precision: int=0
    radius: float=0
    schedule: str="installed"
    adapter: str="M0"
    pooling: str="D0"
    mix_bits: int=0

    @property
    def label(self):
        return "_".join([self.family+str(self.grid),*self.mask,self.terminal,self.strategy,
                         str(self.width),str(self.batch),str(self.precision),self.adapter,self.pooling,self.schedule])+("_mix16" if self.mix_bits else "")

    def validate(self):
        r=q.require
        r(self.family in ("a","b") and self.grid in c.WIDTHS,"Missing stock grid")
        r(self.terminal in ("V0","V1","V2","V3","V4","V5"),"Unknown formula")
        r(self.width in (4,8,16,32) and self.precision in (0,8,16) and self.radius>=0,"Invalid encoding")
        r(len(set(self.mask))==len(self.mask),"Duplicate fold")
        r(self.strategy=="native" and self.batch==1,"Only native batch-one supported in the signed graph")
        r(self.terminal in ("V1","V2","V3") or self.width==4,"Padding is for narrow heads only")
        r(self.mix_bits==0 or (self.mix_bits==16 and self.family=="b" and self.terminal in ("V2","V3","V4")),
          "Only the B final value product can widen")
        r(self.pooling in ("D0","D4") and self.adapter in ("M0","M1","M2"),"Unknown adapter or pooling")
        if self.schedule!="installed":
            q.require(isinstance(self.schedule,str),"Unknown strip schedule")
            parse_schedule(self)


def parse_schedule(spec):
    import re
    if spec.schedule in ("c64r6","c64r4","c64r6-shift","c32r4"):
        q.require(spec.family=="a" and spec.grid==640,"Interior strip control requires A640")
        return dict(heads=spec.schedule)
    if spec.schedule in ("half","middle","bands"):
        q.require(spec.family=="a" and spec.grid==640,"Interior band control is specific to A640")
        levels={"half":{32:64},"middle":{64:48,128:24},"bands":{32:64,64:48,128:24}}
        return dict(interior=levels[spec.schedule])
    match=re.fullmatch(r"e([1-9])d([1-9])",spec.schedule)
    q.require(match is not None,"Bad schedule")
    target=spec.family+str(spec.grid)
    q.require(target in q.TARGETS,"Grid has no tuner contract")
    return q.plans(target,[tuple(map(int,match.groups()))])[spec.schedule]


@lru_cache(maxsize=10)
def description(f,w):
    src=bundle(f)/"graphs"/f"g_{w}"
    g=transform.Graph(src)
    sites=g.inventory()
    final,=[b for b,s in sites.items() if s.get("final")]
    regular=[b for b,s in sites.items() if s["eligible"] and not s["final"]]
    return dict(sites=sites,final=final,regular=regular,graph=c.graph_key(src))


def discover(f,w,quick=False):
    regular=description(f,w)["regular"]
    for b in regular[:2]:
        yield Trial(f,w,(b,))
    for v in ("V2","V3","V4"):
        yield Trial(f,w,terminal=v)
    if not quick:
        for v in ("V1","V5"):
            yield Trial(f,w,terminal=v)
        for b in regular[2:]:
            yield Trial(f,w,(b,))


def token(spec,identity):
    spec.validate()
    desc=description(spec.family,spec.grid)
    q.require(set(spec.mask)<=set(desc["regular"]),"Ineligible or final site in ordinary mask")
    base=q.read(c.CLIFF/("installed-"+spec.family)/"baseline.json")
    q.require(desc["graph"]==base["meta"]["graph_hashes"][str(spec.grid)],"Stock changed, repeat controls")
    fields=asdict(spec)
    if not spec.mix_bits:
        fields.pop("mix_bits")
    parts=[3,base["key"],desc,identity,fields,q.digest(Path(transform.__file__))]
    if spec.mix_bits:
        from scripts import fidelity_precision
        parts.append(q.digest(Path(fidelity_precision.__file__)))
    if spec.pooling!="D0" or spec.adapter!="M0":
        from scripts import fidelity_dynamic
        parts.append(q.digest(Path(fidelity_dynamic.__file__)))
    if spec.schedule!="installed":
        from scripts import npu_ffn
        parts.extend([parse_schedule(spec),q.digest(Path(q.__file__)),q.digest(Path(npu_ffn.__file__))])
        if "heads" in parse_schedule(spec):
            from scripts import fidelity_interior
            parts.append(q.digest(Path(fidelity_interior.__file__)))
    return key(parts)


def build(spec,tools,identity,retry=False):
    exe,env,lib=tools
    f,w=spec.family,spec.grid
    desc=description(f,w)
    k=token(spec,identity)
    path=TRIALS/k[:20]
    path.mkdir(exist_ok=True,parents=True)
    home=path/"bundle"
    state=path/"trial.json"
    if c.ready(home,k):
        return home
    if state.exists() and q.read(state).get("status")=="failed" and not retry:
        return None
    rec=dict(key=k,spec=asdict(spec),status="building",changes=[],identity=identity)
    q.save(state,rec)
    print("building",spec.label,flush=True)
    try:
        with tempfile.TemporaryDirectory(dir=path) as temp:
            d=Path(temp)/"trial"
            stage(bundle(f),d,"stock",[str(w)],lib)
            src=d/"graphs"/f"g_{w}"
            q.require(desc["graph"]==c.graph_key(src),"Unexpected staged graph")
            graph=transform.Graph(src)
            if spec.schedule!="installed":
                plan=parse_schedule(spec)
                if "heads" in plan:
                    from scripts import fidelity_interior as interior
                    treatment=plan["heads"]
                    if treatment.startswith("c64"):
                        for b in interior.blocks(graph,64):
                            interior.apply(graph,b,4 if treatment=="c64r4" else 6)
                    if treatment=="c32r4" or treatment.endswith("-shift"):
                        for b in interior.blocks(graph,32):
                            if treatment=="c32r4" or b in ("b02","b04","b67","b69"):
                                interior.apply(graph,b,4)
                elif "interior" in plan:
                    from scripts import npu_ffn
                    for i in range(1,70):
                        b=f"b{i:02}"
                        if b+"_end" in graph.id:
                            channels=transform.shape(graph.ts[graph.id[b+"_end"]])[-1]
                            if channels in plan["interior"]:
                                npu_ffn.tile(graph.nodes,graph.ts,b,plan["interior"][channels],interior=True)
                else:
                    q.apply_plan(graph.nodes,graph.ts,plan,src)
                from scripts.fidelity_interior import compact
                compact(graph)
                rec["changes"].append(dict(schedule=spec.schedule))
            targets=[(b,"V4") for b in spec.mask]
            if spec.terminal!="V0":
                targets.append((desc["final"],spec.terminal))
            for b,v in targets:
                wide=spec.mix_bits and b==desc["final"]
                if wide:
                    from scripts import fidelity_precision
                    graph.index()
                    before=graph.site(b)
                rec["changes"].append(graph.rewrite(b,v,spec.width,spec.precision,spec.radius))
                if wide:
                    rec["changes"].append(fidelity_precision.widen(graph,before,v))
            if spec.pooling!="D0" or spec.adapter!="M0":
                from scripts.fidelity_dynamic import apply
                rec["changes"].extend(apply(graph,spec))
            manifest=q.read(d/"unified_manifest.json")
            manifest["graphs"][0]["nodes"]=graph.write()
            q.save(d/"unified_manifest.json",manifest)
            rec["graph"]=c.graph_key(src)
            cfg=q.read(d/"session.json")
            try:
                receipt=c.compile_context(d,cfg,exe,env)
            except Exception:
                if (d/"compile.log").exists():
                    c.shutil.copyfile(d/"compile.log",path/"failure.log")
                raise
            q.save(d/"receipt.json",dict(key=k,session_sha=q.digest(d/"session.json"),**receipt))
            if home.exists():
                home.rename(path/f"stale-{time.time_ns()}")
            d.rename(home)
        rec["status"]="compiled"
        q.save(state,rec)
        print("compiled",spec.label,flush=True)
        return home
    except Exception as err:
        rec.update(status="failed",error=repr(err))
        q.save(state,rec)
        raise


def compile_trials(specs,jobs,retry=False):
    tools=c.tools()
    identity=c.identity(tools[0],tools[2])
    def work(spec):
        try:
            return build(spec,tools,identity,retry)
        except Exception as err:
            print("failed",spec.label,repr(err),flush=True)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(work,specs))


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs",type=int,default=2,choices=range(1,9))
    p.add_argument("--quick",action="store_true")
    p.add_argument("--retry",action="store_true")
    args=p.parse_args()
    specs=[s for pair in zip(discover("b",384,args.quick),discover("a",384,args.quick)) for s in pair]
    specs+=list(discover("a",384,args.quick))[len(specs)//2:]
    compile_trials(specs,args.jobs,args.retry)
