"""Stock-only V81 scaling study, independent of the C32 optimizer."""
import argparse
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

from scripts import fidelity_control as c
from scripts.fidelity_control import q, CLIFF, bundle, device
from scripts.npu_ffn import liveness


def control(label):
    parent=CLIFF/"controls"/label
    if not (parent/"index.json").is_file():
        return None
    idx=q.read(parent/"index.json")
    path=parent/idx["path"]
    return path if c.ready(path,idx["key"]) else None


def shape(src):
    ns,ts=q.load_graph(src)
    blocks={}
    for op in ns:
        name=op["name"]
        b=name.split("_")[0]
        if b.startswith("b") and b[1:].isdigit() and op["type"]=="MatMul":
            dims=list(map(int,ts[op["inputs"][0]][7:-1]))
            x,y=dims[-2:]
            if any(p.get("name")=="transpose_in1" and p["value"] for p in op["params"]):
                row=blocks.setdefault(b,dict(score_elements=0,groups=[],tokens=x,head_dim=y))
                batch=1
                for d in dims[:-2]:
                    batch*=d
                row["score_elements"]+=batch*x*x
                row["groups"].append(batch)
    end="b70" if any(x["name"]=="b70_end" for x in ns) else "b30"
    return dict(nodes=len(ns),field=list(map(int,ts[0][8:10]))[::-1],blocks=blocks,
                peak=liveness(ns,ts,end)["peak"]["graph"],
                tokens=sum(sum(v["groups"])*v["tokens"] for v in blocks.values()),
                scores=sum(v["score_elements"] for v in blocks.values()))


def intermediate(f,width,height):
    """Diagnostic export in a dedicated process. Keep the player grid table unchanged."""
    from scripts import convert_dlss5_weights as convert
    from scripts import export_teacher_v35_preseta as pa
    rk=str(width)
    require=q.require
    require(f in "ab" and 512<=width<=640 and width%8==0 and 288<=height<=368,"Invalid shape")
    padded=(height+7)//8*8
    opt=2 if f=="a" else 3
    label=f"{f}{width}x{height}-o{opt}"
    parent=CLIFF/"controls"/label
    parent.mkdir(parents=True,exist_ok=True)
    exe,env,lib=c.tools()
    source=bundle(f)
    m=q.read(source/"unified_manifest.json")
    assets=c.ROOT/"assets"/Path(m["provenance"]["source_path"]).name
    token=c.key([label,m["provenance"],c.identity(exe,lib),q.digest(Path(__file__)),
                 q.digest(Path(convert.__file__)),q.digest(Path(pa.__file__)),q.digest(Path(q.__file__))])
    home=parent/token[:20]
    if c.ready(home,token):
        q.save(parent/"index.json",dict(key=token,path=home.name))
        return
    # Scope experimental shapes to this export process only. Never expose
    # an uncompiled diagnostic grid to the player.
    from unittest.mock import patch
    presets=[dict(id="1x_"+rk,label=label,short=label,res=f"{width}x{height}",
                  is_2x=False,pass1="g_"+rk,pass2="")]
    builder=pa.TeacherV35PresetABuilder
    def make(*args,**kwargs):
        kwargs.update(c32_strip_max_win=384,c64_strip_max_win=384)
        return builder(*args,**kwargs)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        d=Path(tmp)/"trial"
        with patch.dict(convert.RES_SPECS,{rk:(width,height,width,padded)}), \
             patch.object(convert,"build_presets_for_graphs",return_value=presets), \
             patch.object(pa,"TeacherV35PresetABuilder",make):
            convert.export_unified_bundle(assets,d,[rk],lib,preset="preset-"+f,wbits_512=8,tuned_strips=False)
        cfg=q.read(d/"session.json")
        cfg["graphs"][0]["graph_options"]["opt_level"]=opt
        q.save(d/"session.json",cfg)
        s=shape(d/"graphs"/("g_"+rk))
        require(opt==2 or s["nodes"]<8000,"O3 node budget")
        q.save(d/"shape.json",s)
        receipt=c.compile_context(d,cfg,exe,env)
        q.save(d/"receipt.json",dict(key=token,session_sha=q.digest(d/"session.json"),**receipt))
        if home.exists():
            home.rename(parent/("invalid-"+str(c.time.time_ns())))
        d.rename(home)
    q.save(parent/"index.json",dict(key=token,path=home.name))


def sweep(f,shapes):
    for spec in shapes:
        w,h=map(int,spec.split("x"))
        cmd=[sys.executable,"-B","-u","-m","scripts.fidelity_cliff","export","--family",f,"--shapes",spec]
        p=subprocess.run(cmd,cwd=c.ROOT)
        q.save(CLIFF/(f+spec+".json"),dict(returncode=p.returncode,requested=[w,h],field=[w,(h+7)//8*8]))


def time_set(f,width,homes,runs,rounds):
    exe,env,lib=c.tools()
    graph=f"g_{width}"
    sources={name:c.fingerprint(path)["context/context.bin"] if name=="installed" else
             q.read(path/"receipt.json")["binary_sha"] for name,path in homes.items()}
    token=c.key([c.identity(exe,lib),sources,graph,runs,rounds,q.digest(Path(__file__))])
    folder=CLIFF/"measure"/token[:20]
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/"timing.json"
    if path.exists():
        record=q.read(path)
        if record["key"]==token and record.get("complete"):
            return record
    record=dict(key=token,source=sources,grid=f+str(width),arms={},runs=runs,rounds=rounds,
                warmup=10,profile=False,thermal=None,complete=False)
    with device(),tempfile.TemporaryDirectory(dir=folder) as tmp:
        for label,home in homes.items():
            work=Path(tmp)/label
            (work/"context").mkdir(parents=True)
            cfg=q.read(home/"session.json")
            cfg["graphs"]=[g for g in cfg["graphs"] if g["name"]==graph]
            cfg["graphs"][0]["graph"]=str(home/"graphs"/graph)
            cfg["bench_chains"]=[]
            q.save(work/"session.json",cfg)
            # Read the same compiled binary, registering only the measured grid.
            shutil=c.shutil
            shutil.copyfile(home/"context/context.bin",work/"context/context.bin")
            info=q.read(home/"compile.json")
            meta=next(g for g in info["graphs"] if g["name"]==graph)
            record["arms"][label]=dict(order=[g["name"] for g in info["graphs"]],
                flags=meta["graph_options"],htp=info["compiled_htp"][graph],compile_ms=meta["finalize_ms"],
                peak_bytes=q.read(home/"receipt.json")["peak_working_bytes"] if label!="installed" else None,
                samples=[],geometry=shape(home/"graphs"/graph))
        for i in range(rounds):
            for label in q.order(list(homes),i):
                work=Path(tmp)/label
                r=q.measure(exe,env,work,graph,runs,i,None)
                record["arms"][label]["samples"].append(r)
                q.save(path,record)
    for row in record["arms"].values():
        times=[v["median_ms"] for v in row["samples"]]
        row["median"]=statistics.median(times)
        row["p95"]=statistics.median(v["p95_ms"] for v in row["samples"])
        row["range"]=[min(times),max(times)]
        w,h=row["geometry"]["field"]
        row["ms_per_mp"]=row["median"]*1e6/(w*h)
    record["pattern_equal"]=len({v["pattern_sha256"] for row in record["arms"].values() for v in row["samples"]})==1
    record["complete"]=True
    q.save(path,record)
    return record


def measure(runs,rounds):
    result=[]
    for f in "ab":
        for width in (512,640,384,320,448):
            choices=[f+"-full",f+"-reverse",f+str(width)+"-o2",f+str(width)+"-o3"]
            homes={"installed":bundle(f)}
            for label in choices:
                h=control(label)
                if h:
                    homes[label]=h
            if len(homes)>1:
                result.append(time_set(f,width,homes,runs,rounds))
    for p in sorted((CLIFF/"controls").glob("*x*-o*")):
        h=control(p.name)
        if h:
            result.append(time_set(p.name[0],int(p.name[1:].split("x")[0]),{p.name:h},runs,rounds))
    q.save(CLIFF/"paired.json",result)
    for row in result:
        print(row["grid"],{k:round(v["median"],3) for k,v in row["arms"].items()},row["pattern_equal"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["controls","sweep","export","measure","profile","report","cuts"])
    p.add_argument("--jobs",type=int,default=2,choices=range(1,9))
    p.add_argument("--family",choices=["a","b"],default="a")
    p.add_argument("--shapes",nargs="+",default=["544x306","576x324","608x342"])
    p.add_argument("--runs",type=int,default=24)
    p.add_argument("--rounds",type=int,default=4)
    args=p.parse_args()
    if args.rounds<2 or args.rounds%2 or args.runs<10:
        p.error("Require paired rounds and at least 10 timed calls")
    if args.action=="controls":
        c.controls(args.jobs)
    elif args.action=="sweep":
        sweep(args.family,args.shapes)
    elif args.action=="export":
        intermediate(args.family,*map(int,args.shapes[0].split("x")))
    elif args.action=="measure":
        measure(args.runs,args.rounds)
    elif args.action=="profile":
        from scripts.fidelity_probe import profile
        profile()
    else:
        from scripts import fidelity_stages
        getattr(fidelity_stages,args.action)()


if __name__=="__main__":
    main()
