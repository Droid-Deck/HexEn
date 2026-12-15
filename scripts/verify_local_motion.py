"""Compare global and local Async display warps against known independent motion."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from nrprobe.dependency_check import resolve_runtime_sdk, sdk_htp_environment
from scripts.run_universal_overlay import ROOT, build_overlay, resolve_default_bundle
from scripts.tune_npu_strips import digest, save
from scripts.verify_qnn_motion import frame, W, H


def region_error(source, output, reference, box, shift):
    x, y, w, h = box
    dx, dy = shift
    area = np.s_[y+dy:y+dy+h, x+dx:x+dx+w, :3]
    edit = frame(output)[area].astype(np.int16) - frame(source)[area]
    return float(np.mean(np.abs(edit - reference[y:y+h, x:x+w])))


def run_case(exe, bundle, env, preset, background, foreground, camera, motion, work, native=False):
    # The two regions translate independently. Score away from the newly
    # exposed edges so their ground truth is an exact translation of edit 0.
    bg, fg = frame(background), frame(foreground)
    inputs = []
    for i in range(3):
        arr = np.roll(bg, (i*camera[1], i*camera[0]), axis=(0,1))
        left, top = 800+i*motion[0], 400+i*motion[1]
        arr[top:top+960,left:left+1280] = fg[400:1360,800:2080]
        path = work / f"input{i}.bgra"
        arr.tofile(path)
        inputs.append(path)
    inputs.append(foreground)
    jobs = []
    for name in ("reference", "global", "local", "local_only"):
        paths = inputs[:1] if name == "reference" else inputs
        jobs.append(dict(name=name, preset=preset, temporal=0., temporal_reprojection=name!="local_only",
                         native_mode=native, local_motion=name in ("local", "local_only"), source_fps=60,
                         async_cadence_fps=0 if name=="reference" else 15, npu_latency_ms=14,
                         frames=[dict(in_bgra=str(p), out_bgra=str(work/f"{name}{i}.bgra"))
                                 for i,p in enumerate(paths)]))
    spec, report = work/"jobs.json", work/"stats.json"
    save(spec, dict(jobs=jobs, report_json=str(report)))
    subprocess.run([exe,"--config",bundle,"--threads","8","--render-batch",spec],
                   cwd=ROOT,env=env,check=True,timeout=240,stdout=subprocess.DEVNULL)
    reference = frame(work/"reference0.bgra")[:,:,:3].astype(np.int16)-frame(inputs[0])[:,:,:3]
    result = dict(camera=camera, motion=motion, background=digest(background))
    _, global_job, local_job, standalone = json.loads(report.read_bytes())["jobs"]
    # At zero history strength, only the display warp can change the image.
    # The overlay checkbox must work without the separate reprojection flag.
    for a, b in zip(local_job["frames"], standalone["frames"], strict=True):
        if any(a[k] != b[k] for k in ("out_fnv64", "local_blocks", "npu_calls", "suppressed_edit")):
            raise ValueError("Display alignment depended on temporal reprojection")
    for job in (global_job, local_job):
        name, rows = job["name"], job["frames"]
        if [r["edit_src_idx"] for r in rows] != [-1,0,0,0]:
            raise ValueError("Unexpected correction cadence")
        if rows[0]["local_blocks"] or rows[3]["local_blocks"] or (name == "global" and any(r["local_blocks"] for r in rows)):
            raise ValueError("Unexpected local warp on startup, cut or global-only frame")
        if not rows[3]["suppressed_edit"] or digest(work/f"{name}3.bgra") != digest(foreground):
            raise ValueError("Old scene survived a cut")
        scores = []
        for i in (1,2):
            if rows[i]["suppressed_edit"]:
                raise ValueError("Unexpected suppression on moving content")
            out = work/f"{name}{i}.bgra"
            def score(box, step):
                return region_error(inputs[i], out, reference, box, (step[0]*i,step[1]*i))
            scores.append(dict(foreground=score((928,528,1024,704),motion),
                               background=score((160,320,448,1088),camera),
                               blocks=rows[i]["local_blocks"], ms=rows[i]["local_motion_ms"]))
        result[name] = dict(scores=scores,calls=sum(r["npu_calls"] for r in rows))
    if result["global"]["calls"] != result["local"]["calls"]:
        raise ValueError("Local display warp changed the inference count")
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames-list",type=Path,default=ROOT/"results/npu_main/unique.txt")
    ap.add_argument("--config",type=Path)
    ap.add_argument("--preset",default="1x_512")
    ap.add_argument("--native", action="store_true", help="Test RGB-JBU composition instead of bilinear")
    ap.add_argument("--report",type=Path,default=ROOT/"results/local_motion/report.json")
    args=ap.parse_args()
    paths=[(args.frames_list.parent/s.strip()).resolve(strict=True) for s in
           args.frames_list.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    if len(paths)<2 or any(p.stat().st_size!=W*H*4 for p in (paths[0],paths[-1])) or digest(paths[0])==digest(paths[-1]):
        ap.error("Select two different local 2880x1800 BGRA frames")
    bundle=args.config.resolve() if args.config else resolve_default_bundle("unified")
    exe=build_overlay()
    env=sdk_htp_environment(resolve_runtime_sdk()[0])
    args.report.parent.mkdir(exist_ok=True,parents=True)
    data=dict(preset=args.preset,native=args.native,cases=[])
    for bg,fg in ((paths[0],paths[-1]),(paths[-1],paths[0])):
        for camera,motion in [((0,0),(20,12)),((16,0),(-8,8)),((-16,8),(0,0))]:
            with tempfile.TemporaryDirectory(dir=args.report.parent) as tmp:
                item=run_case(exe,bundle,env,args.preset,bg,fg,camera,motion,Path(tmp).resolve(),args.native)
            data["cases"].append(item)
            save(args.report,data)
            print(camera,motion,[(round(g["foreground"],3),round(l["foreground"],3),l["blocks"],round(l["ms"],3))
                  for g,l in zip(item["global"]["scores"],item["local"]["scores"])],flush=True)
    if not any(score["blocks"] for case in data["cases"] for score in case["local"]["scores"]):
        raise ValueError("No local matches found across the six motion cases")
    for region in ("foreground", "background"):
        means = {mode: float(np.mean([score[region] for case in data["cases"]
                                      for score in case[mode]["scores"]]))
                 for mode in ("global", "local")}
        data[region + "_mae"] = means
        print(f"{region} mean absolute edit error: global {means['global']:.4f}, local {means['local']:.4f}")
    save(args.report, data)


if __name__ == "__main__":
    main()
