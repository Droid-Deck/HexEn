"""Developer-only paired replay diagnostics. Never install or retain rendered frames."""
import argparse
import math
from pathlib import Path
import subprocess
import tempfile
from statistics import mean

from scripts import tune_npu_strips as q


def raw_errors(control, trial, count, info):
    """Raw U16 deltas including the independent temporal output."""
    import numpy as np
    errors = []
    for j in range(count):
        def load(folder):
            return np.fromfile(folder/f"{j}.out","<u2").reshape(-1,4).astype(np.int32)
        errors.append(np.abs(load(control)-load(trial)))
    d = np.concatenate(errors)
    return dict(differing=np.count_nonzero(d,axis=0).tolist(),peak=d.max(axis=0).tolist(),
                p999=np.percentile(d,99.9,axis=0).tolist(),
                decoded_mae=(d.mean(axis=0)*info["out_scale"]).tolist())


def image_metrics(ref, test, previous=None):
    """BGR byte error, nonoverlapping 8x8 luma SSIM, temporal error and tone tails."""
    import numpy as np
    if ref.shape!=test.shape or ref.ndim!=3 or ref.shape[2]!=3:
        raise ValueError("Expected equal BGR frames")
    h,w,_ = ref.shape
    if h%8 or w%8:
        raise ValueError("Expected complete SSIM blocks")
    def luma(x):
        return x[:,:,0]*np.float32(.0722)+x[:,:,1]*np.float32(.7152)+x[:,:,2]*np.float32(.2126)
    def avg(x):
        return x.reshape(h//8,8,w//8,8).mean(axis=(1,3),dtype=np.float64)
    a,b = luma(ref),luma(test)
    x,y = avg(a),avg(b)
    c1,c2 = (255*.01)**2,(255*.03)**2
    ssim = ((2*x*y+c1)*(2*(avg(a*b)-x*y)+c2) /
            ((x*x+y*y+c1)*(avg(a*a)+avg(b*b)-x*x-y*y+c2)))
    d = test.astype(np.int16)-ref.astype(np.int16)
    mse = float(np.mean(d.astype(np.float32)**2))
    err = b-a
    def tail(mask):
        return float(np.abs(err[mask]).mean()) if mask.any() else None
    result = dict(exact=not np.any(d),max_abs=int(np.abs(d).max()),mse=mse,
                  p99_abs=float(np.percentile(np.abs(d),99)),
                  mae_bgr=np.abs(d).mean(axis=(0,1)).tolist(),ssim=float(ssim.mean()),
                  shadow_mae=tail(a<32),highlight_mae=tail(a>223))
    if previous is not None:
        last,old = previous
        result["temporal_mae"] = float(np.abs(err-old).mean())
        result["stationary_mae"] = tail(np.abs(a-last)<1)
        result["moving_mae"] = tail(np.abs(a-last)>16)
    return result,(a,err)


def compare(bundle, home, frames_list, preset, env, latency):
    import numpy as np
    from scripts.run_universal_overlay import build_overlay
    exe = build_overlay()
    sources = [(frames_list.parent/s.strip()).resolve(strict=True) for s in
               frames_list.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    q.require(len(sources)>=2 and all(p.stat().st_size==2880*1800*4 for p in sources),"Bad replay inputs")
    outputs = []
    with tempfile.TemporaryDirectory(dir=home.parent) as tmp:
        root = Path(tmp)
        for arm,config in enumerate((bundle,home)):
            files = [root/f"{arm}_{i}.bgra" for i in range(len(sources))]
            outputs.append(files)
            spec = root/"jobs.json"
            frames = [dict(in_bgra=str(s),out_bgra=str(t)) for s,t in zip(sources,files)]
            q.save(spec,dict(jobs=[dict(name=preset,preset=preset,frames=frames,temporal=.30,
                                       native_mode=True,temporal_reprojection=True,local_motion=True,
                                       async_cadence_fps=60,npu_latency_ms=latency,
                                       reset_temporal_per_frame=False)]))
            subprocess.run([exe,"--config",config,"--threads","8","--render-batch",spec],
                           env=env,cwd=q.ROOT,stdout=subprocess.DEVNULL,check=True,timeout=300)
        metrics = []
        previous = None
        for pair in zip(*outputs):
            a,b = [np.fromfile(p,"u1").reshape(1800,2880,4)[:,:,:3] for p in pair]
            row,previous = image_metrics(a,b,previous)
            metrics.append(row)
    mse = mean(r["mse"] for r in metrics)
    return dict(preset=preset,frames=metrics,exact=all(r["exact"] for r in metrics),
                psnr_db=10*math.log10(255**2/mse) if mse else None,
                mean_ssim=mean(r["ssim"] for r in metrics),latency_ms=latency)


def main():
    from nrprobe.dependency_check import resolve_runtime_sdk,sdk_htp_environment
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("record",type=Path,help="Compiled QNN build record.json")
    ap.add_argument("--frames-list",type=Path,required=True)
    ap.add_argument("--latency",type=float,required=True)
    args = ap.parse_args()
    record = q.read(args.record)
    target = record["spec"]["target"]
    bundle = q.ROOT/f"models/dlss5_preset{target[0]}_unified"
    home = args.record.resolve().parent/"ctx"
    info = q.graph_info(bundle,target)
    lib = resolve_runtime_sdk(bundle_dir=bundle)[0]
    env = sdk_htp_environment(lib)
    from scripts.convert_dlss5_weights import ensure_unified_compiler
    from scripts.distill import compiler_key
    key = compiler_key(q.source_key(bundle,info,lib),ensure_unified_compiler(lib))
    q.require(record["status"]=="compiled" and record["spec"]["source"]==key and
              q.read(home/"receipt.json")==q.receipt(home,key,record["spec"]["variant"]),
              "Stale or changed compilation")
    # Separate, temporary runtime binding. Never mark a raw mismatch as a winner.
    with tempfile.TemporaryDirectory(dir=home.parent) as folder:
        import shutil,os
        work = Path(folder)
        (work/"context").mkdir()
        for name in ("context/context.bin","session.json"):
            shutil.copyfile(home/name,work/name)
        manifest = q.read(bundle/"unified_manifest.json")
        info["weights_file"] = Path(os.path.relpath(bundle/info["weights_file"],work)).as_posix()
        manifest.update(graphs=[info],presets=q.standalone_presets(manifest,info["name"]))
        manifest["default_preset"] = manifest["presets"][0]["id"]
        q.save(work/"unified_manifest.json",manifest)
        results = [compare(bundle,work,args.frames_list,p["id"],env,args.latency*(1+p["is_2x"]))
                   for p in manifest["presets"]]
        q.save(home.parent/"quality.json",results)
        for row in results:
            print(row["preset"],row["exact"],row["psnr_db"],row["mean_ssim"])


if __name__=="__main__":
    main()
