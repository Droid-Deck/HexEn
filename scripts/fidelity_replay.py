"""Time clean untapped graphs with rotating player-lifted inputs and matched per-frame hashes."""
import argparse
from pathlib import Path
import statistics
import subprocess
import tempfile

from scripts import fidelity_cliff as cliff, fidelity_control as c, fidelity_player as player
from scripts.fidelity_control import q,CLIFF,HOME


def pair(f,w,homes,frames,runs=20,rounds=4):
    name=f"g_{w}"
    exe=player.binary(True)
    _,env,lib=c.tools()
    q.require(rounds>=2 and rounds%2==0 and len(frames)<=runs<=100,"Invalid replay schedule")
    stock=c.bundle(f)
    source={k:[q.digest(v/"context/context.bin"),q.digest(v/"session.json")] for k,v in homes.items()}
    metadata=dict(source=source,frames=[q.digest(p) for p in frames],preset=f,grid=w,rounds=rounds,
                  runs=runs,warmup=10,profile=False,executable=q.digest(exe),renderer=q.digest(player.binary()),
                  stock=q.digest(stock/"context/context.bin"),runtime=c.identity(exe,lib))
    k=c.key(metadata)
    d=HOME/"rotating"/k[:20]
    d.mkdir(exist_ok=True,parents=True)
    path=d/"timing.json"
    if path.exists() and q.read(path)["key"]==k:
        return q.read(path)
    rows={n:[] for n in homes}
    with tempfile.TemporaryDirectory(dir=d) as tmp:
        t=Path(tmp)
        player.execute(t,stock,w,frames,("reset",))
        inp,=[r[0] for r in q.load_graph(stock/"graphs"/name)[1] if r[1]=="1"]
        metadata["input"]=[q.digest(t/f"reset-{i}.input") for i in range(len(frames))]
        metadata["raw"]=[q.digest(t/f"reset-{i}.raw") for i in range(len(frames))]
        q.require(len(set(metadata["input"]))==len(frames),"Expected distinct neural inputs")
        q.save(t/"io.json",dict(timed=True,frames=[{"in":{inp:f"reset-{i}.input"}} for i in range(len(frames))]))
        with c.device():
            for i in range(rounds):
                for arm in q.order(list(homes),i):
                    output=t/"out.json"
                    subprocess.run([exe,homes[arm],name,str(runs),output,t/"io.json"],check=True,
                                   cwd=c.ROOT,env=env,timeout=240)
                    record=q.read(output)
                    q.require(record["ion"] and len(record["times"])==runs,"Invalid replay")
                    rows[arm].append(record)
    arms={}
    for arm,values in rows.items():
        times=[r["qnn_ms"]["median"] for r in values]
        arms[arm]=dict(median=statistics.median(times),p95=statistics.median(r["qnn_ms"]["p95"] for r in values),
                       low=min(times),high=max(times),samples=values)
    out=dict(key=k,meta=metadata,arms=arms,parity=len({tuple(r["frames"]) for vs in rows.values() for r in vs})==1)
    q.save(path,out)
    return out


def controls(data,grids=(512,640,384),runs=20,rounds=4):
    result={}
    for w in grids:
        for f in "ab":
            homes={"installed":c.bundle(f)}
            for tag in (f+"-full",f+"-reverse",f+str(w)+"-o2",f+str(w)+"-o3"):
                candidate=cliff.control(tag)
                if candidate:
                    homes[tag]=candidate
            if len(homes)>1:
                trial=pair(f,w,homes,next(iter(data["validation"].values())),runs,rounds)
                result[f+str(w)]=trial
                print(f,w,trial["parity"],{k:round(v["median"],3) for k,v in trial["arms"].items()},flush=True)
                q.save(CLIFF/"rotating.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames-list",required=True,type=Path)
    p.add_argument("--grids",nargs="+",type=int,default=[512,640,384])
    args=p.parse_args()
    data=player.split(args.frames_list)
    player.validate_split(data)
    controls(data,args.grids)
