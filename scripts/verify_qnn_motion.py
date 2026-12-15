"""Compare temporal edits on translated local BGRA frames. Retain only metrics and hashes."""
import argparse
from pathlib import Path
import json
import subprocess
import tempfile

import numpy as np

from nrprobe.dependency_check import resolve_runtime_sdk, sdk_htp_environment
from scripts.run_universal_overlay import ROOT, build_overlay, resolve_default_bundle
from scripts.tune_npu_strips import digest, save

W, H = 2880, 1800


def frame(path):
    return np.memmap(path, dtype=np.uint8, mode="r", shape=(H, W, 4))


def variation(inputs, outputs, dx, dy):
    """Mean absolute change of the edit in moving coordinates, excluding exposed edges."""
    padx, pady = max(128, abs(dx)), max(96, abs(dy))
    previous = None
    total = count = 0
    for src, dst in zip(inputs, outputs, strict=True):
        edit = frame(dst)[:, :, :3].astype(np.int16) - frame(src)[:, :, :3]
        if previous is not None:
            delta = edit[pady:H-pady, padx:W-padx] - previous[pady-dy:H-pady-dy, padx-dx:W-padx-dx]
            total += int(np.abs(delta).sum())
            count += delta.size
        previous = edit
    return total / count


def check_case(bundle, preset, source, cut, dx, dy, steps, programs, env, work):
    src = frame(source)
    inputs = []
    for i in range(steps):
        path = work / f"pan{i}.bgra"
        np.roll(src, (i*dy, i*dx), axis=(0, 1)).tofile(path)
        inputs.append(path)
    result = {"step": [dx, dy], "scene": digest(source), "frames": steps}
    for label, exe in programs.items():
        rendered = work / label
        rendered.mkdir()
        jobs = []
        for mode in ("fresh", "default", "aligned"):
            frames = [cut] if mode == "fresh" else [*inputs, cut]
            jobs.append(dict(name=mode, preset=preset, temporal=.30, native_mode=False,
                             temporal_reprojection=mode == "aligned", reset_temporal_per_frame=mode == "fresh",
                             frames=[dict(in_bgra=str(p), out_bgra=str(rendered/f"{mode}{i}.bgra"))
                                     for i,p in enumerate(frames)]))
        spec = work / "jobs.json"
        save(spec, {"jobs": jobs})
        subprocess.run([exe, "--config", bundle, "--threads", "8", "--render-batch", spec],
                       cwd=ROOT, env=env, timeout=240, check=True, stdout=subprocess.DEVNULL)
        metrics = {}
        for mode in ("default", "aligned"):
            outputs = [rendered/f"{mode}{i}.bgra" for i in range(steps)]
            metrics[mode] = round(variation(inputs, outputs, dx, dy), 6)
            metrics[mode+"_hashes"] = [digest(p) for p in outputs]
        metrics["clean_cut"] = digest(rendered/f"aligned{steps}.bgra") == digest(rendered/"fresh0.bgra")
        result[label] = metrics
    if "before" in programs:
        result["default_identical"] = result["before"]["default_hashes"] == result["current"]["default_hashes"]
    return result


def check_async(bundle, preset, source, cut, dx, dy, steps, exe, env, work):
    """Real QNN outputs, deterministic one- and two-tick old edits at 60 Hz."""
    paths = []
    src = frame(source)
    for i in range(steps):
        path = work / f"pan{i}.bgra"
        np.roll(src, (i*dy, i*dx), axis=(0, 1)).tofile(path)
        paths.append(path)
    paths += [cut, cut]
    jobs = []
    for name in ("default", "aligned"):
        jobs.append(dict(name=name, preset=preset, temporal=.30, native_mode=False,
                         async_cadence_fps=30, source_fps=60, npu_latency_ms=14,
                         temporal_reprojection=name == "aligned", reset_temporal_per_frame=False,
                         frames=[dict(in_bgra=str(p), out_bgra=str(work/f"{name}{i}.bgra"))
                                 for i, p in enumerate(paths)]))
    spec = work / "jobs.json"
    report = work / "report.json"
    save(spec, dict(jobs=jobs, report_json=str(report)))
    subprocess.run([exe, "--config", bundle, "--threads", "8", "--render-batch", spec],
                   cwd=ROOT, env=env, timeout=240, check=True, stdout=subprocess.DEVNULL)
    measured = json.loads(report.read_bytes())["jobs"]
    result = dict(step=[dx, dy], scene=digest(source), frames=steps)
    for job in measured:
        name, rows = job["name"], job["frames"]
        outputs = [work/f"{name}{i}.bgra" for i in range(len(paths))]
        expected = [-1] + [2 * ((i-1)//2) for i in range(1, len(paths))]
        if [row["edit_src_idx"] for row in rows] != expected:
            raise ValueError("Unexpected simulated source timing")
        if digest(outputs[0]) != digest(paths[0]):
            raise ValueError("An edit was displayed before it was ready")
        result[name] = dict(
            variation=round(variation(paths[1:steps], outputs[1:steps], dx, dy), 6),
            pan_suppressions=sum(row["suppressed_edit"] for row in rows[1:steps]),
            calls=sum(row["npu_calls"] for row in rows),
            cut_raw=digest(outputs[steps]) == digest(cut),
            cut_suppressed=rows[steps]["suppressed_edit"],
            recovered=not rows[-1]["suppressed_edit"] and digest(outputs[-1]) != digest(cut))
    a = result["aligned"]
    result["passed"] = (a["cut_raw"] and a["cut_suppressed"] and a["recovered"]
                        and a["calls"] == result["default"]["calls"] and not a["pan_suppressions"])
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames-list", type=Path, default=ROOT/"results/npu_main/unique.txt",
                    help="First and last entries must be two different local 2880 by 1800 BGRA scenes")
    ap.add_argument("--config", type=Path)
    ap.add_argument("--preset", default="1x_384")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--before", type=Path, help="Optional trusted previous local overlay executable")
    ap.add_argument("--report", type=Path, default=ROOT/"results/qnn_sessions/motion.json")
    ap.add_argument("--async-display", action="store_true",
                    help="Simulate 30 Hz corrections on 60 Hz source frames, including a hard cut")
    args = ap.parse_args()
    if args.async_display and (args.before or args.steps % 2):
        ap.error("Async display requires an even number of steps and uses the current executable")
    if not 3 <= args.steps <= 20:
        ap.error("Select 3 to 20 frames per pan")
    bundle = args.config.resolve() if args.config else resolve_default_bundle("unified")
    paths = [args.frames_list.parent / p.strip() for p in
             args.frames_list.read_text(encoding="utf-8-sig").splitlines() if p.strip()]
    if len(paths) < 2 or any(p.stat().st_size != W*H*4 for p in (paths[0], paths[-1])) or digest(paths[0]) == digest(paths[-1]):
        ap.error("Select a list with two distinct 2880 by 1800 BGRA scenes")
    programs = {"current": build_overlay()}
    if args.before:
        programs["before"] = args.before.resolve(strict=True)
    env = sdk_htp_environment(resolve_runtime_sdk()[0])
    args.report.parent.mkdir(exist_ok=True, parents=True)
    report = dict(bundle=bundle.name, preset=args.preset, cases=[], async_display=args.async_display)
    for source, cut, sign in [(paths[0], paths[-1], 1), (paths[-1], paths[0], -1)]:
        pans = [(16,0), (32,-16), (44,36)] if args.async_display else [(16,0), (104,-56), (88,72)]
        for x,y in pans:
            with tempfile.TemporaryDirectory(dir=args.report.parent) as tmp:
                if args.async_display:
                    case = check_async(bundle, args.preset, source.resolve(), cut.resolve(), sign*x, sign*y,
                                       args.steps, programs["current"], env, Path(tmp).resolve())
                    report["cases"].append(case)
                    save(args.report, report)
                    print(case["step"], case["default"], case["aligned"], flush=True)
                    continue
                case = check_case(bundle, args.preset, source.resolve(), cut.resolve(), sign*x, sign*y,
                                  args.steps, programs, env, Path(tmp).resolve())
            report["cases"].append(case)
            save(args.report, report)
            print(case["step"], {k: (case[k]["default"],case[k]["aligned"],case[k]["clean_cut"])
                                 for k in programs}, flush=True)
    if args.async_display:
        return int(any(not c["passed"] for c in report["cases"]))
    return int(any(not c["current"]["clean_cut"] or not c.get("default_identical", True) for c in report["cases"]))


if __name__ == "__main__":
    raise SystemExit(main())
