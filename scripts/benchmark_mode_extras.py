"""Supplement the uniform player history with current Async and Studio measurements."""
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from scripts.benchmark_mode_history import HOME, player, c, q
from scripts.tune_pipeline import synthetic


def execute(exe,env,bundle,args):
    with c.device():
        run = subprocess.run([exe,"--config",bundle,"--threads","8",*args],cwd=c.ROOT,env=env,
                             capture_output=True,timeout=240)
    if run.returncode:
        raise RuntimeError(str(run.stderr[-450:]))


def studio(exe,env,family,folder,frames):
    bundle = c.ROOT/"results"/("teacher_hexagon_v35_preseta" if family=="a" else "teacher_hexagon_v35")
    bundle /= "v35_preseta_4k_ref_ladder" if family=="a" else "v35_4k_ref_ladder"
    if not (bundle/"unified_manifest.json").exists():
        return
    out = HOME/f"studio-{family}.json"
    model = q.digest(bundle/"context/context.bin")
    jobs = []
    for p in q.read(bundle/"unified_manifest.json")["presets"]:
        jobs.append(dict(name=p["id"],preset=p["id"],native_mode=True,boost=1.,temporal=0.,
                         reset_temporal_per_frame=True,
                         frames=[dict(in_bgra=str(f),out_bgra=os.devnull) for f in frames]))
    spec,report = folder/"spec.json",folder/"report.json"
    q.save(spec,dict(width=3840,height=2160,jobs=jobs,report_json=str(report)))
    execute(exe,env,bundle,["--render-batch",spec])
    rows = {}
    for j,p in zip(q.read(report)["jobs"],jobs,strict=True):
        q.require(j["working_preset"]==p["preset"] and len(j["frames"])==len(frames),"Studio fallback")
        block=j["frames"][1:]
        q.require(all(r["npu_calls"]>0 and r["processing_ms"]>=r["qnn_ms"]>0 for r in block),"No inference")
        rows[j["name"]]=dict(qnn=[r["qnn_ms"] for r in block],processing=[r["processing_ms"] for r in block],
                             calls=block[0]["npu_calls"])
    q.save(out,dict(model=model,player=q.digest(exe),rows=rows))
    print("Studio",family,len(rows),flush=True)


def measure_async(exe,env,family,listing,report):
    bundle = c.bundle(family)
    out = HOME/f"async-{family}.json"
    identity = dict(model=q.digest(bundle/"context/context.bin"),player=q.digest(exe),
                    script=q.digest(Path(__file__)))
    record = q.read(out) if out.exists() else {}
    rows = record.get("rows",{}) if record.get("identity")==identity else {}
    presets = q.read(bundle/"unified_manifest.json")["presets"]
    for i,p in enumerate(presets):
        for motion in ([False,True] if i%2==0 else [True,False]):
            key = p["id"] + ("/local" if motion else "/global")
            if key in rows:
                continue
            args = ["--bench-sustained-replay",listing,"--preset",p["id"],"--async","--native",
                    "--boost","1","--session-log",report,"--session-seconds","3","--warmup-seconds","1",
                    "--replay-hz","60","--no-synth-pan","--max-npu-hz","0","--temporal-reprojection",
                    "--local-motion" if motion else "--no-local-motion","--no-npu-deadline"]
            execute(exe,env,bundle,args)
            raw = q.read(report)
            report.unlink()
            cfg,m = raw["config"],raw["overall"]
            q.require(cfg["preset"]==p["id"] and not cfg["sync_mode"] and cfg["local_motion"]==motion
                      and not cfg["foveated_preset"] and m["overlay_presents_ok"]>0,"Invalid Async run")
            rows[key]=dict(fresh=m["fresh_corrections_per_s"],age=m["correction_age_p95_ms"],
                           suppressed=100*m["suppressed_edits"]/m["overlay_presents_ok"],qnn=m["qnn_ms_med"])
            q.save(out,dict(identity=identity,rows=rows))
            print(family,key,rows[key]["fresh"],flush=True)


def main():
    HOME.mkdir(parents=True,exist_ok=True)
    exe,env=player("source"),c.tools()[1]
    with tempfile.TemporaryDirectory(dir=HOME) as tmp:
        folder=Path(tmp)
        frames=synthetic(folder,23,False)
        listing=folder/"frames.txt"
        listing.write_text("\n".join(map(str,frames)),encoding="utf8")
        for family in "ba":
            measure_async(exe,env,family,listing,folder/"session.json")
        images=[]
        for frame in frames[:5]:
            rgb=np.fromfile(frame,dtype=np.uint8).reshape(1800,2880,4)
            image=folder/("studio-"+frame.name)
            rgb[np.arange(2160)[:,None]*1800//2160,np.arange(3840)*2880//3840].tofile(image)
            images.append(image)
        for family in "ba":
            studio(exe,env,family,folder,images)


if __name__=="__main__":
    main()
