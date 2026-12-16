"""Second reference, using local recovered weights and the existing offline publication model."""
from pathlib import Path
import argparse
import tempfile

import numpy as np
from PIL import Image

from scripts import fidelity_control as c, fidelity_player as player, fidelity_search as search
from scripts import fidelity_validate as validation, check_attention_fidelity as offline
from scripts.fidelity_control import q,HOME
from scripts.fidelity_numbers import tensor


def controls(f,w,frames,seed):
    if f=="a":
        from scripts.export_teacher_v35_preseta import PRESETA_MODEL_DEFAULT, decode_all_preseta_weights
        source,load=PRESETA_MODEL_DEFAULT,decode_all_preseta_weights
    else:
        source,load=offline.o.MODEL,offline.decode_all_presetb_weights
    bundle=c.bundle(f)
    manifest=q.read(bundle/"unified_manifest.json")
    q.require(offline.o.sha(source/"manifest.json")==manifest["provenance"]["manifest_sha256"],
              "Missing matching local extracted weights")
    info,=[g for g in manifest["graphs"] if g["name"]==f"g_{w}"]
    width,h=info["field"]
    q.require(info["valid"]==info["field"] and width==w,"Only unpadded grids supported")
    meta=dict(preset=f,grid=w,seed=seed,provenance=manifest["provenance"]["manifest_sha256"],
              matrix=q.digest(bundle/info["weights_file"]),frames=[q.digest(p) for p in frames],
              implementation=[q.digest(Path(m.__file__)) for m in (offline,offline.o,offline.n)],
              scope="bilinear proxy reset, recovered weights, offline FP16 and publication rules, no player history")
    root=HOME/"offline"/c.key(meta)[:20]
    root.mkdir(exist_ok=True,parents=True)
    weights=None
    matrix=np.fromfile(bundle/info["weights_file"],"<f4",count=512,offset=52).reshape(16,32)
    inputs=[]
    for index,file in enumerate(frames):
        p=root/f"{index}.in"
        inputs.append(p)
        if (root/f"{index}.ready").exists():
            continue
        if weights is None:
            weights=load()
        im=Image.frombytes("RGB",(2880,1800),file.read_bytes(),"raw","BGRX")
        proxy=np.asarray(im.resize((w,h),Image.Resampling.BILINEAR),np.float32)/255
        _,feats=offline.lift(proxy,weights["b0_raw_tensor"],seed=seed,constant=1.)
        feats[...,11:13]=1
        raw=offline.head(feats,weights,"preset-"+f)
        q.require(np.isfinite(raw).all(),"Reference failed")
        raw.astype("<f4").tofile(root/f"{index}.head")
        proxy.tofile(root/f"{index}.rgb")
        z=np.rint((feats@matrix)/info["in_scale"])+info["in_zp"]
        np.clip(z,0,65535).astype("<u2").tofile(p)
        q.save(root/f"{index}.ready",dict(input=q.digest(p),output=q.digest(root/f"{index}.head"),
                                           proxy=q.digest(root/f"{index}.rgb")))
        print("offline reference",f,w,index,flush=True)
    del weights
    for index,p in enumerate(inputs):
        receipt=q.read(root/f"{index}.ready")
        q.require(receipt==dict(input=q.digest(p),output=q.digest(root/f"{index}.head"),
                               proxy=q.digest(root/f"{index}.rgb")),"Invalid offline cache")
    exe,env,lib=c.tools()
    homes={"stock":bundle}
    for spec in search.discover(f,w):
        home=validation.existing(spec)
        if home:
            homes[spec.label]=home
    results=dict(meta=meta,scores={})
    for name,home in homes.items():
        token=c.key([meta,q.digest(home/"context/context.bin"),c.identity(exe,lib)])
        path=root/(token[:20]+".json")
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                with c.device():
                    outs=offline.infer(exe,env,home,info["name"],inputs,Path(tmp)/"out",Path(tmp))
                scores=[]
                for i,out in enumerate(outs):
                    raw=np.fromfile(root/f"{i}.head","<f4").reshape(h,w,4)
                    proxy=np.fromfile(root/f"{i}.rgb","<f4").reshape(h,w,3)
                    deployed=np.fromfile(out,"<u2").reshape(h,w,4)
                    pred=(deployed.astype(np.float32)-info["out_zp"])*info["out_scale"]
                    a,b=[offline.o.compose(proxy,y)[1] for y in (raw,pred)]
                    mse=np.mean(np.square(a-b,dtype=np.float64))
                    scores.append(dict(proxy_psnr=float(-10*np.log10(max(mse,1e-20))),raw=tensor(raw,pred)))
                q.save(path,dict(key=token,frames=scores))
        results["scores"][name]=q.read(path)
        q.save(root/"scores.json",results)
        print(f,name,[round(r["proxy_psnr"],3) for r in results["scores"][name]["frames"]],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames-list",type=Path,required=True)
    p.add_argument("--grid",type=int,default=384)
    p.add_argument("--count",type=int,default=2)
    p.add_argument("--families",nargs="+",default=["b","a"])
    args=p.parse_args()
    data=player.split(args.frames_list)
    player.validate_split(data)
    for f in args.families:
        controls(f,args.grid,next(iter(data["validation"].values()))[:args.count],3108)
