"""Check the first affected blocks with and without taps, using deterministic inputs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import numpy as np

from scripts import packed_lab as lab, fidelity_taps as taps
from scripts.fidelity_control import q

POINTS={
    "b09":["fadd","h0_at","h1_at","h2_at","h3_at","hcat","proj_c","end"],
    "b15":["fadd","qr2","kr2","vr2","sc0","pr0","at0","acat","proj_c","end"],
}


POINTS["b10"]=POINTS["b09"]
POINTS["b04"]=["b04_end","pool_0_pool","down0_c","b05_fadd","b05_end"]


def packed_valid(h,w,amount):
    """Return the real spatial positions in [1,nwin,64] order."""
    mask=np.pad(np.ones((h,w),bool),[amount[2:4],amount[4:6]])
    ph,pw=mask.shape
    return mask.reshape(ph//8,8,pw//8,8).transpose(0,2,1,3).reshape(1,-1,64)


def audit(w,b,sdk,pooled=False):
    names=POINTS[b] if b=="b04" else [b+"_"+s for s in POINTS[b]]
    candidate={"b15":"pack-all","b04":"half-0"}.get(b,"join-mid")
    if pooled:
        q.require(b=="b04","Only b04 supports this control")
        candidate+="+pool"
    base=lab.ROOT/str(w)/"probe"/(b+"-pool" if pooled else b)
    base.mkdir(parents=True,exist_ok=True)
    report=dict(width=w,block=b,candidate=candidate,taps={},diff={})
    arrays={}
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        work=Path(tmp)
        graphs=[]
        calls=[]
        for label,mode in (("stock","base"),("trial",candidate)):
            src,cfg,nodes,ts=lab.graph(w,mode)
            if b=="b04":
                region,roles=lab.g.segment(nodes,ts,(3,5))[1]
            else:
                region,roles=lab.g.segment(nodes,ts,(8,9,10,14,15))[{"b09":1,"b10":2,"b15":4}[b]]
            if b=="b15" and label=="stock":
                pad=next(n for n in region if n["name"]=="b15_qpad")
                _,h,w0,_=lab.ops.shape(ts[pad["inputs"][0]])
                mask=packed_valid(h,w0,lab.ops.attrs(pad)["pad_amount"])
            for tapped in (False,True):
                graph=label+("_tapped" if tapped else "")
                io={i:("2" if tapped and ts[i][0] in names else role) for i,role in roles.items()}
                info=lab.g.emit(src,work/"graphs"/graph,region,ts,io,q.read(src/"axis_scales.json"))
                source,=info["inputs"]
                q.require(set(info["outputs"])==set(names if tapped else ([names[0],names[-1]] if b=="b04" else names[-1:])),"Missing common boundary")
                sig=[(ts[i][0],ts[i][2:]) for i in io if io[i] in ("1","2")]
                if label=="stock":
                    if tapped:
                        stock=sorted(sig)
                    size=info["inputs"][source]
                elif tapped:
                    q.require(sorted(sig)==stock,"Boundary encoding changed")
                graphs.append(dict(cfg["graphs"][0],graph="graphs/"+graph,name=graph))
                calls.append((graph,source,info["outputs"]))
        cfg["graphs"]=graphs
        q.save(work/"session.json",cfg)
        lab.c.compile_context(work,cfg,*sdk[:2])
        pattern=(np.arange(size,dtype=np.uint32)*131).astype(np.uint8)
        pattern.tofile(work/"pattern.bin")
        for graph,source,outputs in calls:
            directory=work/graph
            row={"in":{source:str(work/"pattern.bin")},"out":{name:name+".raw" for name in outputs}}
            taps.replay(work,graph,directory,[row])
            for name,expected in outputs.items():
                buf=np.fromfile(directory/(name+".raw"),"<u2")
                q.require(buf.nbytes==expected,"Truncated tap")
                arrays[graph,name]=buf
        for label in ("stock","trial"):
            report["taps"][label]=all(np.array_equal(arrays[label,k],arrays[label+"_tapped",k])
                                      for k in names if (label,k) in arrays)
        for name in names:
            diff=np.abs(arrays["stock_tapped",name].astype(np.int32)-arrays["trial_tapped",name])
            report["diff"][name]=dict(count=int(np.count_nonzero(diff)),max=int(diff.max()),total=diff.size)
            if b=="b15" and name.endswith(("qr2","kr2","vr2")):
                values=diff.reshape(*mask.shape,-1)
                report["diff"][name].update(real=int(np.count_nonzero(values[mask])),
                                            padded=int(np.count_nonzero(values[~mask])))
        report["untapped_equal"]=bool(np.array_equal(arrays["stock",names[-1]],arrays["trial",names[-1]]))
    q.save(base/"audit.json",report)
    print(w,b,report["taps"],report["untapped_equal"],[(k,r["count"],r["max"]) for k,r in report["diff"].items()],flush=True)


def inspect_chain(w,frames):
    """Reuse compiled stage outputs, without changing graph visibility or timing them."""
    from scripts import gap_replay
    folder,ref=gap_replay.inputs(lab.HEIGHT[w],frames)
    report={}
    with tempfile.TemporaryDirectory(dir=lab.ROOT) as tmp:
        modes=["base","stream-both-22+split-deep","half-0+stream-both-22+split-all"]
        for extra in ("half-0+pool+stream-both-22+split-all","half-0+pool"):
            if (lab.ROOT/str(w)/"chain"/extra/"index.json").exists():
                modes.append(extra)
        for mode in modes:
            d=lab.locate(w,mode,"chain")
            work=Path(tmp)/mode
            available={"b0_in":[folder/f"{i}.input" for i in range(len(frames))]}
            diffs={}
            for name,desc in q.read(d/"contract.json")["regions"].items():
                rows=[]
                for i in range(len(frames)):
                    rows.append({"in":{key:str(available[key][i]) for key in desc["inputs"]},
                                 "out":{key:f"{i}-{key}.raw" for key in desc["outputs"]}})
                taps.replay(d,name,work,rows)
                for key,size in desc["outputs"].items():
                    available[key]=[work/row["out"][key] for row in rows]
                    q.require(all(p.stat().st_size==size for p in available[key]),"Truncated chain")
                    if mode!="base":
                        mismatch=[]
                        for src,dst in zip(stock[key],available[key]):
                            diff=np.abs(np.fromfile(src,"<u2").astype(np.int32)-np.fromfile(dst,"<u2"))
                            mismatch.append(dict(count=int(np.count_nonzero(diff)),max=int(diff.max())))
                        diffs[key]=mismatch
            if mode=="base":
                stock=available
                q.require([q.digest(p) for p in stock["b70_end"]]==ref["raw"],"Chain control is not exact")
            else:
                report[mode]=diffs
                print(w,mode,{k:sum(d["count"] for d in rows) for k,rows in diffs.items()},flush=True)
    q.save(lab.ROOT/str(w)/"chain-audit.json",report)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chain-frames",type=Path)
    parser.add_argument("--pool",action="store_true",help="Check pooling the b04 strips before joining")
    args=parser.parse_args()
    if args.pool:
        sdk=lab.c.tools()
        for width in lab.HEIGHT:
            audit(width,"b04",sdk,True)
    elif args.chain_frames:
        from scripts import fidelity_player
        data=fidelity_player.split(args.chain_frames)
        fidelity_player.validate_split(data)
        for width in lab.HEIGHT:
            inspect_chain(width,next(iter(data["validation"].values())))
    else:
        sdk=lab.c.tools()
        with ThreadPoolExecutor(2) as pool:
            for job in [pool.submit(audit,w,b,sdk) for w in lab.HEIGHT for b in POINTS]:
                job.result()
