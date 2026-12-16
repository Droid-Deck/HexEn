"""Compare display-only pan policies with identical completed edits and fixed source indices."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from scripts import tune_pipeline as tuner
from scripts.run_universal_overlay import build_overlay, resolve_runtime_sdk, sdk_htp_environment


def summarize(job):
    timeline = [frame["edit_src_idx"] for frame in job["frames"]]
    counts = sum(i >= 0 for i in timeline)
    scores = job["pan_comparison"]
    if not counts or set(scores) != {"off", "guarded", *tuner.PAN_MODES}:
        raise ValueError("Missing completed edits or comparison modes")
    for name, row in scores.items():
        if row["samples"] != len(timeline):
            raise ValueError("Incomplete reference comparison")
        row["error"] = .5 * row["center"] + .25 * (row["rim"] + row["temporal"])
        row["reject"] = row["rejected"] / counts
        if not 0 <= row["weight_sum"] <= row["recovered"] <= counts:
            raise ValueError(f"Invalid weights for {name}")
        if row["recovered"] + row["rejected"] != scores["off"]["rejected"]:
            raise ValueError("Recovery changed initially accepted frames")
    for normal, blended in (("legacy", "blend"), ("scaled", "combined"), ("scaled", "guarded")):
        if scores[normal]["rejected"] != scores[blended]["rejected"]:
            raise ValueError("Confidence weighting changed acceptance")
    return dict(preset=job["preset"], grid=job["working_preset"], timeline=timeline,
                ready=counts, modes=scores)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, default=tuner.ROOT/"models/dlss5_presetb_unified")
    ap.add_argument("--seeds", type=int, nargs="+", default=[91, 108, 133])
    ap.add_argument("--normal", action="store_true", help="Use ordinary motion in place of high-contrast stress")
    ap.add_argument("--hz", type=int, default=120)
    args = ap.parse_args()
    if not 30 <= args.hz <= 240:
        ap.error("--hz must be in 30..240")
    exe = build_overlay()
    sdk, _ = resolve_runtime_sdk(bundle_dir=args.bundle)
    env = sdk_htp_environment(sdk)
    tuner.HOME.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=tuner.HOME, prefix="fixed-"))
    print(out.relative_to(tuner.ROOT), flush=True)

    def launch(cmd):
        with (out/"last.log").open("w") as log:
            subprocess.run([exe, "--config", args.bundle.resolve(), *cmd], cwd=tuner.ROOT, env=env,
                           timeout=240, check=True, stdout=log, stderr=subprocess.STDOUT)

    results = []
    for seed in args.seeds:
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            work = Path(tmp)
            config = argparse.Namespace(seed=seed, frames_list=None, stress=not args.normal,
                                        reference="2x_512", native=True, boost=1.35)
            listing, reference = tuner.prepare(work, config, launch)
            inputs = [dict(in_bgra=p) for p in listing.read_text(encoding="utf8").splitlines()]
            jobs = []
            # Fixed simulated latencies isolate fidelity. They are not device timings.
            for preset, latency in (("2x_384_512", 21), ("2x_384", 16)):
                jobs.append(dict(name=preset, preset=preset, boost=config.boost, native_mode=True,
                                 temporal=.30, reset_temporal_per_frame=False, local_motion=True,
                                 source_fps=args.hz, async_cadence_fps=args.hz, npu_latency_ms=latency,
                                 pan_reference=str(reference), frames=inputs,
                                 foveation=dict(enabled=True, pair="first", width=45, height=45)))
            spec, report = work/"spec.json", work/"report.json"
            spec.write_text(json.dumps(dict(jobs=jobs, report_json=str(report))),encoding="utf8")
            launch(["--render-batch",spec,"--threads","8"])
            measured = json.loads(report.read_bytes())["jobs"]
            if [j["working_preset"] for j in measured] != ["2x_320_512","2x_320_384"]:
                raise ValueError("First-pass sampling did not select the expected grids")
            for job in measured:
                row = summarize(job)
                results.append(dict(seed=seed, hz=args.hz, stress=config.stress, **row))
                print(seed, row["grid"], {k:round(v["error"],3) for k,v in row["modes"].items()}, flush=True)
        (out/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf8")


if __name__ == "__main__":
    main()
