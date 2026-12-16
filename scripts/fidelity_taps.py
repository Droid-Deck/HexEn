"""Expose local reference operands on private copies. Never time a tapped graph."""
import argparse
from pathlib import Path
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

from scripts import fidelity_control as c, fidelity_c32 as graph, fidelity_player as player
from scripts.fidelity_control import q,HOME
from scripts.fidelity_probe import binary
from scripts.attention_modes import stage


def points(g):
    inventory=g.inventory()
    final,=[b for b,s in inventory.items() if s.get("final")]
    merge="m"+final[1:]
    end=70 if final=="b70" else 30
    ids=set()
    for b,s in inventory.items():
        if s["eligible"]:
            site=g.site(b)
            ids.update([site["x"],*site["v"]["outputs"],*site["proj"]["outputs"],*site["end"]["inputs"],
                        *site["end"]["outputs"],site["proj"]["inputs"][0]])
            for n in site["products"]:
                ids.add(g.op[n]["inputs"][0])
            for part in ("_qn0","_kn0"):
                ids.update(g.op[b+part]["outputs"])
    for n in ("pool0_pool",merge+"_smul",merge+"_up",merge+"_madd",f"b{end-1}_end",
              "b38_end" if end==70 else "b18_end"):
        if n in g.op:
            ids.update(g.op[n]["outputs"])
        else:
            parts=[op for op in g.nodes if op["name"].endswith("_"+n)]
            q.require(parts and n.startswith(merge+"_"),"Missing merge operand "+n)
            for op in parts:
                ids.update(op["outputs"])
    if merge+"_smul" in g.op:
        ids.add(g.op[merge+"_smul"]["inputs"][0])
    else:
        from scripts.fidelity_dynamic import pool_contract
        raw,published,_,_=pool_contract(g)
        ids.update([raw,published])
    return {g.ts[i][0] for i in ids}


def probe_bundle(f,w):
    exe,env,lib=c.tools()
    src=c.bundle(f)
    name=f"g_{w}"
    g=graph.Graph(src/"graphs"/name)
    taps=points(g)
    k=c.key([c.identity(exe,lib),c.graph_key(g.src),sorted(taps),c.plan(f,w),2])
    path=HOME/"taps"/(f+str(w))/k[:20]
    path.mkdir(parents=True,exist_ok=True)
    d=path/"tap"
    if not c.ready(d,k):
        with tempfile.TemporaryDirectory(dir=path) as temp:
            b=Path(temp)/"trial"
            stage(src,b,"stock",[str(w)],lib)
            ts=g.ts
            for t in ts:
                if t[0] in taps:
                    q.require(t[1] in ("0","2"),"Invalid tap")
                    t[1]="2"
            (b/"graphs"/name/"tensors.txt").write_text("".join(" ".join(t)+"\n" for t in ts),encoding="utf8")
            print("tapping",f,w,len(taps),flush=True)
            try:
                receipt=c.compile_context(b,q.read(b/"session.json"),exe,env)
            except Exception:
                c.shutil.copyfile(b/"compile.log",path/"failure.log")
                raise
            q.save(b/"receipt.json",dict(key=k,session_sha=q.digest(b/"session.json"),**receipt))
            if d.exists():
                d.rename(path/f"invalid-{c.time.time_ns()}")
            b.rename(d)
    return d


def replay(d,name,working,ios):
    working.mkdir(parents=True,exist_ok=True)
    q.save(working/"io.json",dict(frames=ios))
    exe=binary(True)
    env=c.tools()[1]
    with c.device(),(working/"run.log").open("w") as log:
        result=subprocess.run([exe,d,name,"1",working/"report.json",working/"io.json"],cwd=c.ROOT,env=env,
                               timeout=300,stdout=log,stderr=subprocess.STDOUT)
    q.require(not result.returncode,(working/"run.log").read_text(errors="replace")[-500:])
    return q.read(working/"report.json")


def capture(f,w,frames,split):
    d=probe_bundle(f,w)
    name=f"g_{w}"
    g=graph.Graph(d/"graphs"/name)
    out,=[t[0] for t in graph.Graph(c.bundle(f)/"graphs"/name).ts if t[1]=="2"]
    inp,=[t[0] for t in g.ts if t[1]=="1"]
    inputs=[q.digest(p) for p in frames]
    k=c.key([inputs,q.digest(binary(True)),q.digest(binary()),q.digest(d/"context/context.bin"),
             q.digest(c.bundle(f)/"context/context.bin"),split])
    directory=d.parent/k[:20]
    directory.mkdir(exist_ok=True)
    receipt=directory/"receipt.json"
    if receipt.exists():
        r=q.read(receipt)
        if r["key"]==k and all((directory/p).exists() and q.digest(directory/p)==v for p,v in r["hashes"].items()):
            return directory
    player.execute(directory,c.bundle(f),w,frames,("reset",))
    ios=[{"in":{inp:f"reset-{i}.input"},"out":{t[0]:f"{i}-{t[0]}.out" for t in g.ts if t[1]=="2"}}
         for i in range(len(frames))]
    replay(d,name,directory,ios)
    hashes={p.name:q.digest(p) for p in directory.glob("*.out")}
    matches=[hashes[f"{i}-{out}.out"]==q.digest(directory/f"reset-{i}.raw") for i in range(len(ios))]
    print("tapped vs clean",f,w,split,matches,flush=True)
    q.save(receipt,dict(key=k,matching=matches,hashes=hashes,split=split,inputs=inputs))
    return directory


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames-list",type=Path,required=True)
    p.add_argument("--families",nargs="+",default=["b","a"])
    p.add_argument("--grid",type=int,default=384)
    p.add_argument("--count",type=int,default=2)
    args=p.parse_args()
    data=player.split(args.frames_list)
    player.validate_split(data)
    binary(True)
    def one(f):
        for split in ("calibration","validation"):
            capture(f,args.grid,next(iter(data[split].values()))[:args.count],split)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(one,args.families))


if __name__=="__main__":
    main()
