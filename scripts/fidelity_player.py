"""Private 1x comparison through the actual player, including the applied history weight."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from scripts import fidelity_control as c, fidelity_numbers as metrics
from scripts.fidelity_probe import binary
from scripts.run_universal_overlay import build_overlay
from scripts.tune_pipeline import synthetic
from scripts.fidelity_control import q

MODES=("reset","fixed","evolving")
SUFFIXES=("input","raw","edit","alpha","history","proxy","bgra")


def split(path):
    """One headerless list per sequence, or a calibration/validation/final split file."""
    if path.suffix==".json":
        data=q.read(path)
        return {k:{name:[(path.parent/v).resolve() for v in files] for name,files in scenes.items()}
                for k,scenes in data.items()}
    import re
    scenes={}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            frame=(path.parent/line.strip()).resolve()
            scenes.setdefault(re.sub(r"_f\d+$","",frame.stem),[]).append(frame)
    values=list(scenes.values())
    q.require(len(values)>=3,"Provide separate calibration, validation and final scenes")
    return {"calibration":{"c0":values[0]},"validation":{"v0":values[1]},
            "final":{"f"+str(i):v for i,v in enumerate(values[2:])}}


def validate_split(data):
    q.require(set(data)=={"calibration","validation","final"},"Three scene splits required")
    used=set()
    for scenes in data.values():
        q.require(bool(scenes),"Empty split")
        for name,frames in scenes.items():
            q.require(name.isascii() and name.isalnum() and len(frames)>=2,"Invalid scene")
            hashes={q.digest(p) for p in frames if p.stat().st_size==2880*1800*4}
            q.require(all(p.stat().st_size==2880*1800*4 for p in frames) and not used.intersection(hashes),
                      "Wrong frame size or overlapping scenes")
            used.update(hashes)
    return c.key({k:{s:[q.digest(p) for p in v] for s,v in scenes.items()} for k,scenes in data.items()})


def execute(home,bundle,width,frames,modes=MODES,reference=None,plain=False,seed=0):
    home.mkdir(parents=True,exist_ok=True)
    jobs=[]
    for mode in modes:
        items=[]
        for i,p in enumerate(frames):
            stem=home/f"{mode}-{i}"
            row=dict(in_bgra=str(p),out_bgra=str(stem)+".bgra")
            if not plain:
                row["trace"]=str(stem)
            if mode=="fixed" and reference and i:
                row["previous"]=str(reference/f"evolving-{i-1}")
            items.append(row)
        jobs.append(dict(name=mode,preset=f"1x_{width}",frames=items,native_mode=True,boost=1.,
                         reset_temporal_per_frame=mode=="reset",temporal=.0 if mode=="reset" else .30))
    spec=home/"batch.json"
    q.save(spec,dict(jobs=jobs,report_json=str(home/"batch-report.json")))
    exe=build_overlay() if plain else binary()
    env=c.tools()[1]
    with c.device(),(home/"render.log").open("w") as log:
        r=subprocess.run([exe,"--config",bundle,"--threads","8","--render-batch",spec],
                         cwd=c.ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=300)
    if r.returncode:
        raise RuntimeError((home/"render.log").read_text(errors="replace")[-600:])
    return q.read(home/"batch-report.json")["jobs"]


def rgb(p):
    return np.memmap(p,dtype=np.uint8,mode="r",shape=(1800,2880,4))[:,:,2::-1]


def trace(stem,info):
    w,h=info["field"]
    vw,vh=info["valid"]
    raw=np.fromfile(stem.with_suffix(".raw"),"<u2").reshape(h,w,4)
    decoded=(raw[:vh,:vw].astype(np.float32)-info["out_zp"])*info["out_scale"]
    proxy=np.fromfile(stem.with_suffix(".proxy"),"<f4").reshape(vh,vw,3)
    logit=decoded[:,:,3]
    return dict(raw=raw,logit=logit,sigmoid=1/(1+np.exp(-np.clip(logit,-80,80))),
                pre=proxy+.25*decoded[:,:,:3],alpha=np.fromfile(stem.with_suffix(".alpha"),"<f4").reshape(vh,vw),
                edit=np.fromfile(stem.with_suffix(".edit"),"<f4").reshape(vh,vw,3),
                history=bool(stem.with_suffix(".history").read_bytes()[0]))


def crop(home,source,a,b):
    from PIL import Image
    err=np.abs(b.astype(np.int16)-a).mean(2)
    # Pick a region by integrated error, not a single outlier.
    y,x=np.unravel_index(err.reshape(30,60,48,60).mean((1,3)).argmax(),(30,48))
    y=min(1544,max(0,60*y-98))
    x=min(2624,max(0,60*x-98))
    selection=np.s_[y:y+256,x:x+256]
    left,right=a[selection],b[selection]
    diff=np.clip(128+16*(right.astype(np.int16)-left),0,255).astype(np.uint8)
    Image.fromarray(np.concatenate([source[selection],left,right,diff],axis=1)).save(home/"worst.png")
    return [int(x),int(y)]


def compare(f,width,candidate,frames,output,scene="v0",verify=False,private_crops=False,gameplay=False):
    source=c.bundle(f)
    info=next(g for g in q.read(source/"unified_manifest.json")["graphs"] if g["name"]==f"g_{width}")
    cand=next(g for g in q.read(candidate/"unified_manifest.json")["graphs"] if g["name"]==info["name"])
    q.require(all(cand[k]==info[k] for k in ("field","valid","out_scale","out_zp","in_scale","in_zp")),
              "Comparisons require matching boundaries")
    output.mkdir(parents=True,exist_ok=True)
    result=dict(scene=scene,preset=f,grid=width,metrics=metrics.METRIC_VERSION,policy=metrics.POLICY_VERSION,
                games=gameplay,frames=[],visual="unverified",high_precision="local reference only")
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        root=Path(tmp)
        a,b=root/"stock",root/"candidate"
        base=execute(a,source,width,frames,("reset","evolving"))
        if verify:
            normal=execute(root/"normal",source,width,frames,("reset","evolving"),plain=True)
            result["tap_parity"]=all(q.digest(p)==q.digest(root/"normal"/p.name) for p in a.glob("*.bgra"))
            q.require(result["tap_parity"],"Diagnostic renderer changed the output")
        execute(b,candidate,width,frames,reference=a)
        raw_exact=history_exact=True
        worst=-1
        for mode in MODES:
            prev=None
            for i,path in enumerate(frames):
                sa=a/f"{'evolving' if mode=='fixed' else mode}-{i}"
                sb=b/f"{mode}-{i}"
                match={x:q.digest(sa.with_suffix("."+x))==q.digest(sb.with_suffix("."+x)) for x in SUFFIXES}
                q.require(match["input"] and match["proxy"],"Player inputs changed")
                raw_exact &= match["raw"]
                history_exact &= match["alpha"] and match["edit"] and match["history"] and match["bgra"]
                ref=trace(sa,info)
                test=trace(sb,info)
                control,trial=rgb(sa.with_suffix(".bgra")),rgb(sb.with_suffix(".bgra"))
                source_pixels=rgb(path)
                if match["bgra"] and not private_crops and prev is None:
                    image=dict(mismatch=0,max=0,mae=0.,psnr=None,relative=0.,temporal=0. if i else None)
                else:
                    if i and prev is None:
                        last=rgb(frames[i-1])
                        prev=(last.mean(axis=-1,dtype=np.float32),0.)
                        del last
                    image,prev=metrics.image(source_pixels,control,trial,prev)
                stats=metrics.tensor(ref["raw"],test["raw"],encoding=(16,info["out_scale"],info["out_zp"]))
                info_delta={k:float(np.max(np.abs(ref[k]-test[k]))) for k in ("logit","sigmoid","pre","alpha","edit")}
                score=image["mae"]+(image["temporal"] or 0.)
                if score>worst:
                    worst=score
                    result["worst"]=[mode,i]
                    if private_crops:
                        result["crop"]=crop(output,source_pixels,control,trial)
                result["frames"].append(dict(mode=mode,index=i,match=match,image=image,raw=stats,maxima=info_delta,
                                      history=[ref["history"],test["history"]],
                                      hashes=[q.digest(sa.with_suffix(".raw")),q.digest(sb.with_suffix(".raw")),
                                              q.digest(sa.with_suffix(".bgra")),q.digest(sb.with_suffix(".bgra"))]))
                del control,trial,source_pixels
        result["screen"]=metrics.screen([r["image"] for r in result["frames"]],raw_exact,history_exact)
        result["exact"]=raw_exact and history_exact
        # Independent repeat noise was zero. Bound the temporal channel by
        # one raw LSB, the logistic Lipschitz constant and the actual gain.
        quantum=info["out_scale"]
        limits=dict(logit=quantum+2e-6,sigmoid=.25*quantum+2e-6,alpha=.30*.25*quantum+2e-6)
        result["history_limits"]=limits
        result["history_ok"]=all(r["history"][0]==r["history"][1] and
            all(r["maxima"][k]<=v for k,v in limits.items()) for r in result["frames"])
        result["raw_mismatch"]=sum(r["raw"]["mismatch"] for r in result["frames"] if r["mode"]=="reset")
        result["image_mismatch"]=sum(r["image"]["mismatch"] for r in result["frames"])
        q.save(output/"numbers.json",result)
        return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames-list",type=Path)
    p.add_argument("--families",nargs="+",default=list("ba"))
    p.add_argument("--grids",nargs="+",type=int,default=[384,512,640,320,448])
    args=p.parse_args()
    root=c.HOME/"numbers"
    root.mkdir(parents=True,exist_ok=True)
    q.save(root/"policy.json",dict(schema=metrics.POLICY_VERSION,limits=metrics.LIMITS,
        floor=metrics.FLOOR,controls=metrics.controls(),proofs=metrics.proofs(),logit_gate="require exact pending calibration"))
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        if args.frames_list:
            data=split(args.frames_list)
            validate_split(data)
            frames=next(iter(data["validation"].values()))
        else:
            frames=synthetic(Path(tmp),46,False)[:4]
        for width in args.grids:
            for f in args.families:
                d=root/f"{f}{width}"
                result=compare(f,width,c.bundle(f),frames,d,verify=True,gameplay=bool(args.frames_list))
                print(f,width,result["screen"],result["tap_parity"],flush=True)
                q.require(result["exact"],"Stock failed repeatability")


if __name__=="__main__":
    main()
