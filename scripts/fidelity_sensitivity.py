"""Calibration-only degradation controls. Never adjust limits to admit a measured candidate."""
from pathlib import Path
import argparse
import tempfile
import numpy as np
from scripts import fidelity_numbers as metrics, fidelity_control as c, fidelity_player as player
from scripts.fidelity_control import q,HOME


def run(f,w,data):
    frames=next(iter(data["calibration"].values()))[:2]
    source=c.bundle(f)
    info,=[r for r in q.read(source/"unified_manifest.json")["graphs"] if r["res_key"]==str(w)]
    step=info["out_scale"]
    k=c.key([q.digest(p) for p in frames]+[w,f,metrics.POLICY_VERSION,q.digest(Path(__file__)),
             q.digest(player.binary()),q.digest(source/"context/context.bin")])
    root=HOME/"sensitivity"/k[:20]
    root.mkdir(exist_ok=True,parents=True)
    path=root/"calibration.json"
    if path.exists() and q.read(path)["key"]==k:
        return q.read(path)
    record=dict(key=k,grid=w,preset=f,policy=metrics.POLICY_VERSION,split="calibration",tests={})
    with tempfile.TemporaryDirectory(dir=root) as directory:
        tmp=Path(directory)
        player.execute(tmp,source,w,frames,("evolving",))
        # Sample a native-resolution central patch without resampling.
        roi=np.s_[516:1284,928:1952]
        for mode in ("repeat","attenuate","alternate","seam"):
            rows=[]
            prev=None
            for i,frame in enumerate(frames):
                a=player.rgb(frame)[roi].copy()
                b=player.rgb(tmp/f"evolving-{i}.bgra")[roi].copy()
                y=b.astype(np.int16)
                if mode=="attenuate":
                    y=np.rint((a+y)/2.)
                elif mode=="alternate":
                    y+=1 if i%2 else -1
                elif mode=="seam":
                    y[:,::8]+=4
                score,prev=metrics.image(a,b,np.clip(y,0,255).astype(np.uint8),prev)
                rows.append(score)
            label=metrics.screen(rows,mode=="repeat",mode=="repeat")
            record["tests"][mode]=dict(label=label,rows=rows)
            q.require(label==("byte-matched" if mode=="repeat" else "rejected"),"Calibration failed "+mode)
        trace=player.trace(tmp/"evolving-1",info)
        q.require(trace["history"],"Second frame never used history")
        changed=trace["logit"]+.1
        perturbed=1/(1+np.exp(-np.clip(changed,-80,80)))
        difference=float(abs(perturbed-trace["sigmoid"]).max())
        record["tests"]["logit"]=dict(delta=.1,limit=step+2e-6,weight_change=difference,
            weight_limit=.25*step+2e-6,applied_alpha_limit=.075*step+2e-6,applied_alpha_peak=float(trace["alpha"].max()),
            gate="one raw step, logistic derivative bound, temporal gain 0.30",applied_injection=False)
        q.require(difference>.25*step+2e-6 and .1>step+2e-6,"Insensitive temporal control")
    q.save(path,record)
    print(f,w,"calibration controls passed",flush=True)
    return record


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames-list",type=Path,required=True)
    a=p.parse_args()
    d=player.split(a.frames_list)
    player.validate_split(d)
    for width in (384,512,640,320,448):
        for family in "ab":
            run(family,width,d)
