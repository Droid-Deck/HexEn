"""Fixed, isolated GGML experiments. No device substitution or runtime promotion."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import tempfile

import numpy as np


def candidates(backend, rows):
    variants = {}
    if rows <= 8192:
        variants["fixed"] = dict(mode="flash", allocator="static")
    variants.update({
        "reuse": dict(mode="flash"),
        "plain": dict(mode="plain"),
        "silu": dict(mode="flash", activation="silu"),
        "batch": dict(mode="batch", activation="silu"),
    })
    if backend != "cpu":
        for label, change in (
            ("hvx-attention", dict(fa=1)),
            ("hvx-matmul", dict(mm=1)),
            ("four-hvx", dict(hvx=4)),
            ("unfused", dict(fusion=0)),
            ("balanced", dict(power="balanced")),
        ):
            variants[label] = {**variants["batch"], **change}
    return variants


def summarize(records, backend):
    trial = records[0]["trials"][0]
    summary = {key:trial[key] for key in ("buffer_bytes","nodes","gathers")}
    if backend == "plan":
        ops = records[0]["ops"]
        summary.update(operations=len(ops), counts=dict(Counter(op["op"] for op in ops)))
        return summary
    for key in ("resident","with_transfers"):
        summary[key] = {
            stat:statistics.median(r["trials"][0][key][stat] for r in records)
            for stat in ("median_us","p95_us")
        }
    summary["max_abs_error"] = max(r["comparison"]["max_abs_error"] for r in records)
    return summary


def reference_file(folder, raw, x, stage, width):
    identity = hashlib.sha256(f"{stage}/{width}/ref-v1".encode())
    identity.update(raw)
    identity.update(x.astype("<f4").tobytes())
    return folder / f"check-{identity.hexdigest()}.f32"


def sweep(app, raw, x, backend, stage, width, rounds, expected):
    folder = app.gx.OUT
    check = reference_file(folder, raw, x, stage, width)
    if backend == "cpu" and expected is None:
        expected = app.stage_reference(x, app.unpack_stage(raw, stage), width).astype("<f4")
        if not np.isfinite(expected).all():
            raise ValueError("Invalid diagnostic reference")
        if check.exists():
            app.compare_output(expected, np.fromfile(check,"<f4").reshape(x.shape))
        else:
            with check.open("xb") as f:
                f.write(expected.tobytes())
    if backend == "hexagon" and expected is None:
        if not check.exists() or check.stat().st_size != x.size*4:
            raise ValueError("Missing matching reference. Run the same sweep with --diagnostic cpu first.")
        expected = np.fromfile(check,"<f4").reshape(x.shape)
    if expected is not None and (expected.shape != x.shape or not np.isfinite(expected).all()):
        raise ValueError("Invalid sweep reference")

    variants = candidates(backend, len(x))
    rounds = 1 if backend == "plan" else rounds
    samples = {name:[] for name in variants}
    failed, summary = {}, {}
    document = dict(backend=backend, stage=stage, rows=len(x), width=width, rounds=rounds,
                    variants=variants, samples=samples, rejected=failed, summary=summary,
                    input_sha256=hashlib.sha256(x.astype("<f4").tobytes()).hexdigest(),
                    model_sha256=hashlib.sha256(raw).hexdigest())
    if expected is not None:
        document["reference_sha256"] = hashlib.sha256(expected.astype("<f4").tobytes()).hexdigest()
    with tempfile.NamedTemporaryFile(dir=folder, prefix=f"tune_{stage}_{backend}_",
                                     suffix=".json",delete=False) as f:
        report = Path(f.name)
    print("Report", report, flush=True)

    def save():
        temp = report.with_suffix(".tmp")
        temp.write_text(json.dumps(document, indent=2, allow_nan=False),encoding="utf-8")
        temp.replace(report)

    def measure(name, trace=False):
        result, output = app.run(raw, x, backend, stage=stage, width=width, trace=trace, **variants[name])
        if expected is not None:
            result["comparison"] = app.compare_output(output, expected)
        return result

    for n in range(rounds):
        names = list(variants)
        start = n % len(names)
        names = names[start:] + names[:start]
        for name in names if n%2 == 0 else reversed(names):
            if name in failed:
                continue
            try:
                samples[name].append(measure(name))
                current = summarize(samples[name], backend)
                if len(samples[name]) == rounds:
                    summary[name] = current
                detail = (f"{current['operations']} planned ops" if backend=="plan" else
                          f"{current['with_transfers']['median_us']:.1f} us incl. transfers")
                print(f"{n+1}/{rounds} {name:15} {current['buffer_bytes']:9} B   {detail}",flush=True)
            except PermissionError as exc:
                document["blocked"] = str(exc)
                raise
            except (RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                failed[name] = str(exc)
                print("Rejected", name, exc, flush=True)
            finally:
                save()
    if not summary:
        raise RuntimeError("No valid configuration. See the sweep report.")
    if backend != "plan":
        winner = min(summary, key=lambda name:summary[name]["with_transfers"]["median_us"])
        document["lowest_median"] = winner
        print("Lowest checked transfer-inclusive median",winner)
        save()
        if backend == "hexagon":
            # Keep verbose logging out of timing samples. Some signed versions
            # do not expose the upstream planner's execute-op detail.
            try:
                document["device_trace"] = measure(winner, trace=True)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                document["trace_error"] = str(exc)
                print("Trace unavailable",exc)
            save()
    return report
