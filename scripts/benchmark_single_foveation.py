"""Measure Sync 1x grid choices through the player. Persist metrics only."""
import argparse
import os
from collections import defaultdict
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from scripts import fidelity_control as c
from scripts.fidelity_player import split, validate_split
from scripts.fidelity_control import q
from scripts.run_universal_overlay import build_overlay


def choices():
    for width in (320, 384, 448, 512):
        yield str(width), width, None, width, 60
    for width in (448, 512):
        for grid in ("step", "384", "320"):
            target = width - 64 if grid == "step" else int(grid)
            yield f"{width}-{grid}", width, grid, target, 60
        center = 45 if width == 448 else 40
        yield f"{width}-320@{center}", width, "320", 320, center


def run(exe, env, root, frames, order, keep):
    jobs, targets = [], {}
    for key, width, grid, target, center in order:
        items = [dict(in_bgra=str(path), out_bgra=str(root/f"{key}-{i}.bgra") if keep else os.devnull)
                 for i, path in enumerate(frames)]
        jobs.append(dict(name=key, preset=f"1x_{width}", frames=items, native_mode=True,
                         temporal=0.30, temporal_reprojection=True, reset_temporal_per_frame=False,
                         foveation=dict(enabled=bool(grid), single=grid or "step",
                                        width=center, height=center)))
        targets[key] = (f"1x_{target}", bool(grid))
    spec, report = root/"jobs.json", root/"report.json"
    q.save(spec, dict(jobs=jobs, report_json=str(report)))
    with (root/"player.log").open("w") as log:
        result = subprocess.run([exe, "--config", c.bundle("a"), "--threads", "8", "--render-batch", spec],
                                cwd=c.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=300)
    if result.returncode:
        raise RuntimeError((root/"player.log").read_text(errors="replace")[-700:])
    results = q.read(report)["jobs"]
    check_jobs(results, targets, len(frames))
    return results


def check_jobs(results, targets, count):
    q.require([j["name"] for j in results] == list(targets), "Unexpected job order")
    for j in results:
        target, enabled = targets[j["name"]]
        q.require(j["working_preset"] == target and
                  bool(j["protected_center"]) == j["foveation"]["enabled"] == enabled, "Unexpected grid fallback")
        q.require(len(j["frames"]) == count and all(
            f["npu_calls"] == 1 and f["processing_ms"] >= f["qnn_ms"] > 0 for f in j["frames"]),
            "Cached or missing dispatch")


def difference(root, key, ref, count):
    # Same central 40% by 40% on every arm. Use signed RGB differences so
    # temporal error compares changes relative to the full grid's changes.
    def read(name, i):
        return np.fromfile(root/f"{name}-{i}.bgra", np.uint8).reshape(1800, 2880, 4)[:, :, :3]

    def regions(delta):
        absolute = np.abs(delta)
        center = absolute[540:1260, 864:2016]
        return [float(center.mean()), float((absolute.sum()-center.sum())/(absolute.size-center.size))]

    spatial, temporal = [], []
    previous = None
    for i in range(count):
        delta = np.subtract(read(key, i), read(ref, i), dtype=np.int16)
        spatial.append(regions(delta))
        if previous is not None:
            temporal.append(regions(delta-previous))
        previous = delta
    return np.mean(spatial, axis=0).tolist() + np.mean(temporal, axis=0).tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames-list", type=Path, required=True)
    p.add_argument("--sweep", action="store_true", help="Check 320 center sizes on calibration only")
    args = p.parse_args()
    data = split(args.frames_list)
    fingerprint = validate_split(data)
    exe, env = build_overlay(), c.tools()[1]
    arms = list(choices())
    sample = next(iter(data["validation"].values()))
    sequence = [sample[i % len(sample)] for i in range(28)]
    timing, spans, quality = defaultdict(list), {}, {}
    dest = c.HOME/"single_foveation"
    dest.mkdir(parents=True, exist_ok=True)
    with c.device():
        if args.sweep:
            frames = next(iter(data["calibration"].values()))[:6]
            for width in (448, 512):
                order = [("320", 320, None, 320, 60), (str(width), width, None, width, 60)]
                order.extend((f"{width}-320@{size}", width, "320", 320, size) for size in range(20, 61, 5))
                with tempfile.TemporaryDirectory(dir=dest) as tmp:
                    root = Path(tmp)
                    run(exe, env, root, frames, order, True)
                    for key, *_ in order:
                        if key == str(width):
                            continue
                        m = difference(root, key, str(width), len(frames))
                        quality[f"{width}/{key}"] = m
                        print(width, key, np.round(m, 3), flush=True)
            q.save(dest/"center_sweep.json", dict(frames=fingerprint, player=q.digest(exe), mae=quality))
            return
        for r in range(4):
            order = arms if r % 2 == 0 else arms[::-1]
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                for job in run(exe, env, Path(tmp), sequence, order, False):
                    key = job["name"]
                    spans[key] = job["protected_center"]
                    timing[key].extend([[f["qnn_ms"], f["processing_ms"]] for f in job["frames"][8:]])
            print("Timing round", r+1, flush=True)
        for name, frames in data["final"].items():
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                root = Path(tmp)
                jobs = run(exe, env, root, frames, arms, True)
                hashes = {j["name"]: [f["out_fnv64"] for f in j["frames"]] for j in jobs}
                q.require(hashes["448-step"] == hashes["448-384"], "Legacy map changed")
                quality[name] = {f"{width}/{key}": difference(root, key, str(width), len(frames))
                                 for width in (448, 512) for key, *_ in arms
                                 if key.startswith(f"{width}-") or key in ("320", "384")}
    summary = {k: np.percentile(v, (50, 95), axis=0).round(3).tolist() for k, v in timing.items()}
    mean = {k: np.mean([s[k] for s in quality.values()], axis=0).round(4).tolist()
            for k in next(iter(quality.values()))}
    q.save(dest/"metrics.json", dict(player=q.digest(exe), frames=fingerprint, spans=spans,
           milliseconds=timing, p50_p95_qnn_processing=summary, scenes=quality,
           mean_mae_center_outer_change_center_outer=mean))
    for k, v in summary.items():
        print(k, spans[k], v)
    for k, v in mean.items():
        print(k, v)


if __name__ == "__main__":
    main()
