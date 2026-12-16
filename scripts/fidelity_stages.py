"""Independent, non-additive stage timings on the signed backend."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import statistics

from scripts import fidelity_control as c
from scripts.fidelity_control import q,CLIFF
from scripts.profile_npu_attention import prefix,emit


def sections(nodes,f):
    bounds=(("entry",0),("half_in",4),("mid_in",12),("packed_in",30),("global_vit",38),
            ("packed_out",56),("mid_out",65),("half_out",69),("exit",70)) if f=="a" else (
            ("entry",0),("half_in",2),("mid_in",6),("packed_in",10),("global_vit",18),
            ("packed_out",22),("mid_out",27),("half_out",29),("exit",30))
    idx={n["name"]:i for i,n in enumerate(nodes)}
    start=0
    for name,end in bounds:
        stop=idx[f"b{end:02}_end"]+1
        group=nodes[start:stop]
        yield name,prefix(group,group[-1]["outputs"][0])
        start=stop


def run_stage(f,width,opt,runs=20):
    from scripts.fidelity_cliff import shape
    source=c.bundle(f)
    src=source/"graphs"/f"g_{width}"
    exe,env,lib=c.tools()
    cfg=c.plan(f,width,opt)
    graph=cfg["graphs"][0]
    cfg.update(graphs=[],context_options={"weight_sharing":False},share_mode="same_name")
    k=c.key([c.graph_key(src),cfg,graph,c.identity(exe,lib),q.digest(Path(__file__)),q.digest(Path(emit.__code__.co_filename))])
    label=f"{f}{width}-o{opt}"
    root=CLIFF/"stages"/label
    path=root/k[:20]
    path.mkdir(parents=True,exist_ok=True)
    if not c.ready(path,k):
        nodes,ts=q.load_graph(src)
        for name,group in sections(nodes,f):
            dest=path/"graphs"/name
            if not (dest/"axis_scales.json").exists():
                emit(src,dest,group,ts)
            cfg["graphs"].append(dict(graph,name=name,graph="graphs/"+name))
        q.save(path/"session.json",cfg)
        print("stage compile",label,flush=True)
        receipt=c.compile_context(path,cfg,exe,env)
        q.save(path/"receipt.json",dict(key=k,session_sha=q.digest(path/"session.json"),**receipt))
    out=path/f"timing-{runs}.json"
    if not out.exists():
        result={}
        with c.device():
            for i in range(3):
                q.invoke(exe,path,["--bench-multi",str(runs)],path/f"timing-{i}.log",env)
                data=q.read(path/"bench.json")
                q.require(data["fixed_power_applied"] and data["zero_copy_ion"],"Invalid timing conditions")
                for name,g in data["graphs"].items():
                    result.setdefault(name,[]).append(g)
        q.save(out,dict(key=k,runs=runs,stages=result))
    r=q.read(out)
    q.save(root/"current.json",r)
    print(label,{n:round(statistics.median(g["qnn_ms"]["median"] for g in rows),3)
                 for n,rows in r["stages"].items()},flush=True)


def cuts(jobs=2):
    specs=[("a",512,2),("a",640,2),("a",512,3),("b",512,3),("b",640,3)]
    def task(spec):
        try:
            run_stage(*spec)
        except Exception as err:
            print("stage failed",spec,repr(err),flush=True)
            return spec
    with ThreadPoolExecutor(jobs) as pool:
        failures=list(filter(None,pool.map(task,specs)))
    q.require(not failures,"Stage failures: "+str(failures))


def report():
    from scripts.fidelity_report import cliff
    cliff()


if __name__=="__main__":
    cuts()
