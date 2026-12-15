"""Unattended full-network HTP sweep. Never changes game or power settings."""
import argparse
from contextlib import contextmanager
from datetime import datetime
import hashlib
from html import escape
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts import gguf_full as full

gx = full.gx
BASE = "HMX batch"
# One signed device per process. Keep FP32 lowering disabled for both presets.
CANDIDATES = {
    BASE: ("batch", 2),
    "HVX batch": ("batch", 1),
    "HMX heads": ("flash", 2),
    "Explicit C32": ("plain", 2),
    "Bias + softmax": ("bias", 2),
}
PEAK_LIMIT = 0.01
ERRORS = (OSError, RuntimeError, ValueError, subprocess.SubprocessError)


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def fingerprint(cases, runs, backend):
    # Invalidate a partial run if any graph, fixture metadata, runner or settings changed.
    src = Path(__file__).resolve().parent
    files = [src/n for n in ("gguf_autotune.py", "gguf_full.py", "probe_geniex.py", "gguf_swin.py")]
    files.extend(gx.ROOT/"native"/n for n in ("geniex_ggml_probe.cpp","ggml_network.hpp","ggml_swin_block.hpp"))
    files.extend(gx.OUT/f"full-{p}-{w}.json" for p,w in cases)
    version = [backend,runs,cases,[(f.name,gx.sha(f) if f.is_file() else None) for f in files]]
    return hashlib.sha256(json.dumps(version).encode()).hexdigest()


def explain(exc):
    detail = str(exc).strip().splitlines()
    # Omit SDK startup messages containing machine-local paths from summaries.
    return (detail[-1] if detail else type(exc).__name__)[:220]


def timed(label, preset, width, backend, runs, baseline=None, profile=False):
    layout,fa = CANDIDATES[label]
    outputs = {}
    result = full.benchmark(preset,width,backend,runs,fa=fa,attention=layout,
                            profile=profile,outputs=outputs)
    trial = result["trials"][0]
    row = dict(qnn=result["existing_qnn_ms"]["median"],nodes=trial["nodes"],
               model=result["model_sha256"],input=result["input_sha256"],
               reference=result["reference_sha256"])
    if backend=="plan":
        row.update(ops=sum(result["operations"].values()),status="planned")
        return row,None
    y = outputs[0]
    metrics = result["vs_qnn"]
    row.update(rgb=metrics["rgb_feature_rmse"],temporal=metrics["temporal_sigmoid_mae"])
    if profile:
        row["profile"] = result["profile"]
    else:
        row.update(trial["resident_ms"])
    delta = full.compare(y,baseline)["max_abs"] if baseline is not None else 0.
    row.update(peak=delta,status="checked" if delta<PEAK_LIMIT else "rejected")
    return row,y


def same_fixture(row, base):
    return all(row[k]==base[k] for k in ("model","input","reference"))


def ranked(rows):
    return sorted((label for label,row in rows.items() if row["status"]=="checked"),
                  key=lambda name: rows[name]["median"])


def run_grid(preset,width,backend,runs,grid,save,folder):
    rows = grid["trials"] = {}
    baseline = None
    for label in CANDIDATES:
        save(label)
        try:
            row,y = timed(label,preset,width,backend,runs,baseline)
            if label==BASE:
                baseline = y
            elif not same_fixture(row,rows[BASE]):
                raise ValueError("Fixture changed during test")
            rows[label] = row
        except PermissionError:
            raise
        except ERRORS as exc:
            rows[label] = dict(status="failed",reason=explain(exc))
            if label==BASE:
                raise
        save(label)
    if backend=="plan":
        grid["status"] = "planned" if all(r["status"]=="planned" for r in rows.values()) else "partial"
        return

    # Confirm a speedup in reverse order against a fresh baseline on the same input.
    best = ranked(rows)[0]
    grid["winner"] = BASE
    if best!=BASE:
        repeat = grid["confirmation"] = {}
        for label in (best,BASE):
            save("Confirm "+label)
            try:
                row,_ = timed(label,preset,width,backend,max(10,runs),baseline)
                if not same_fixture(row,rows[BASE]):
                    raise ValueError("Fixture changed during confirmation")
                repeat[label] = row
            except PermissionError:
                raise
            except ERRORS as exc:
                repeat[label] = dict(status="failed",reason=explain(exc))
        if all(r["status"]=="checked" for r in repeat.values()):
            if repeat[best]["median"] < repeat[BASE]["median"] and repeat[best]["p95"] <= repeat[BASE]["p95"]:
                grid["winner"] = best
        else:
            grid["warning"] = "Confirmation failed. No change recommended."
    profiles = grid["profiles"] = {}
    for label in dict.fromkeys((BASE,grid["winner"])):
        save("Profile "+label)
        try:
            row,_ = timed(label,preset,width,backend,1,baseline,profile=True)
            if row["status"]!="checked" or not same_fixture(row,rows[BASE]):
                raise ValueError("Profile output differs from baseline")
            prof = row["profile"]
            if not prof["op_usec"]:
                raise ValueError("No individual kernel counters")
            name = f"{preset}{width}-{label.replace(' ','-')}.json"
            full.save_json(folder/name,prof)
            profiles[label] = dict(file=name,ms={k:v/(1000*prof["submissions"]) for k,v in prof["op_usec"].items()})
        except PermissionError:
            raise
        except ERRORS as exc:
            profiles[label] = dict(reason=explain(exc))
    grid["status"] = "complete"


def number(v,places=2):
    return "-" if v is None else f"{v:.{places}f}"


def performance_gap(grid):
    """Use confirmed latencies when available. Counters are a separate diagnostic."""
    best = grid["winner"]
    row = grid.get("confirmation", {}).get(best)
    if not row or row["status"] != "checked":
        row = grid["trials"][best]
    qnn = row["qnn"]
    if not qnn or qnn <= 0:
        return None
    ms = grid.get("profiles", {}).get(best, {}).get("ms", {})
    result = dict(median=row["median"], p95=row["p95"], qnn=qnn, multiple=row["median"] / qnn)
    # Only flash configurations have complete attention accounting by op name.
    if ms.get("FLASH_ATTN_EXT") and best in (BASE, "HMX heads", "HVX batch"):
        result["non_flash_ms"] = sum(t for op, t in ms.items() if op != "FLASH_ATTN_EXT")
        result["matmul_ms"] = sum(t for op, t in ms.items() if op.startswith("MUL_MAT"))
    return result


def summary(data):
    yield f"HexEn {data['backend']} | {data['status']} | {data['progress']} | {data['updated']}"
    if data.get("error"):
        yield data["error"]
    for case,g in data["grids"].items():
        if g.get("error"):
            yield case+" "+g["error"]
        elif "winner" in g:
            gap = performance_gap(g)
            if not gap:
                yield case+" missing QNN timing"
                continue
            yield (f"{case}  {g['winner']} {gap['median']:.2f} ms, p95 {gap['p95']:.2f} ms  "
                   f"{gap['multiple']:.2f}x saved QNN time ({gap['qnn']:.2f} ms)")
            if "non_flash_ms" in gap:
                yield (f"  Separate profile excluding flash {gap['non_flash_ms']:.2f} ms, "
                       f"including {gap['matmul_ms']:.2f} ms of matrix kernels")
        else:
            yield case+" "+g["status"]


def dashboard(data):
    parts = ['<!doctype html><meta charset="utf-8"><title>HexEn | GGML sweep</title>',
             '<style>body{background:#12191f;color:#e1e9f2;font:16px system-ui;margin:4% auto;width:94%;max-width:1100px}'
             'h1,h2,b{color:#73e8cf}table{width:100%;border-collapse:collapse}td,th{padding:7px;border-bottom:1px solid #394752;text-align:right}'
             'th:first-child,td:first-child{text-align:left}pre{white-space:pre-wrap}p,th{color:#b4c5d5}</style>']
    if data["status"]=="running":
        parts.append('<meta http-equiv="refresh" content="10">')
    parts += ["<h1>HexEn · GGML sweep</h1>","<pre>"+escape("\n".join(summary(data)))+"</pre>",
              "<p>Experimental only. No settings applied. Times are resident milliseconds. "
              "QNN times are historical. Profile sums exclude batch totals and can differ from elapsed time. "
              "Peak compares with the original HTP output. RGB RMSE and temporal sigmoid MAE compare with QNN.</p>"]
    for case,g in data["grids"].items():
        parts.append(f"<h2>{escape(case)}</h2>")
        if g.get("warning"):
            parts.append(escape(g["warning"]))
        parts.append("<table><tr><th>Configuration</th><th>Result</th><th>Median</th><th>p95</th>"
                     "<th>Peak</th><th>RGB</th><th>Temporal</th></tr>")
        for group,prefix in (("trials",""),("confirmation","Repeat ")):
            for label,r in g.get(group,{}).items():
                status=r.get("reason",r["status"])
                if "ops" in r:
                    status=f"{r['ops']} planned ops"
                title=escape(prefix+label)
                if label==g.get("winner"):
                    title=f"<b>{title}</b>"
                values=[number(r.get(k),places) for k,places in (("median",2),("p95",2),("peak",6),("rgb",6),("temporal",6))]
                parts.append("<tr><td>"+"</td><td>".join([title,escape(status),*values])+"</td></tr>")
        parts.append("</table>")
        for label,p in g.get("profiles",{}).items():
            top=sorted(p.get("ms",{}).items(),key=lambda kv:-kv[1])[:5]
            text=p.get("reason") or " · ".join(f"{k} {v:.2f} ms" for k,v in top)
            parts.append(f"<p>{escape(label)} · {escape(text)}</p>")
    return "\n".join(parts)


@contextmanager
def lock_run(root):
    import msvcrt
    with (root/"worker.lock").open("a+b") as file:
        file.seek(0)
        try:
            msvcrt.locking(file.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            yield False
        else:
            yield True  # Windows releases this lock even on abnormal process exit.


def run(root,cases,backend,runs,fresh):
    signature = fingerprint(cases,runs,backend)
    latest = root/"latest.json"
    old = json.loads(latest.read_bytes()) if latest.is_file() and not fresh else {}
    if old.get("signature")==signature and old.get("status")!="complete":
        data=old
        data.pop("error",None)
    else:
        data=dict(id=datetime.now().strftime("%Y%m%d-%H%M%S-%f"),signature=signature,
                  backend=backend,runs=runs,grids={},revision=gx.PLAN_REV if backend=="plan" else gx.REV)
    folder=root/data["id"]
    folder.mkdir(exist_ok=True)
    data.update(status="running",pid=os.getpid())

    def save(progress):
        if data.get("progress")!=progress:
            print(progress,flush=True)
        data.update(progress=progress,updated=stamp())
        full.save_json(folder/"report.json",data)
        full.save_json(latest,data)
        temp=root/"dashboard.tmp"
        temp.write_text(dashboard(data),encoding="utf-8")
        temp.replace(root/"latest.html")

    save("Checking prepared fixtures")
    try:
        for i,(preset,width) in enumerate(cases,1):
            case=f"{preset.upper()}{width}"
            if data["grids"].get(case,{}).get("status") in ("complete","planned"):
                continue
            grid=data["grids"][case]=dict(status="running")
            def update(step):
                save(f"{i}/{len(cases)} {case} {step}")
            try:
                run_grid(preset,width,backend,runs,grid,update,folder)
            except PermissionError:
                raise
            except ERRORS as exc:
                grid.update(status="failed",error=explain(exc))
            update(grid["status"])
    except BaseException as exc:
        data.update(status="stopped",error=explain(exc))
        save("Rerun to resume")
        raise

    ok = all(g["status"] in ("complete","planned") for g in data["grids"].values())
    data["status"]="complete" if ok else "partial"
    save("Finished" if ok else "Rerun to retry incomplete grids")
    print("\n".join(summary(data)),flush=True)
    return 0 if ok else 1


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--foreground",action="store_true",help="Wait for completion in this terminal")
    ap.add_argument("--status",action="store_true",help="Print the latest summary without starting a job")
    ap.add_argument("--fresh",action="store_true",help="Start a new report instead of resuming")
    ap.add_argument("--plan",action="store_true",help="Separate host-only planning test")
    ap.add_argument("--width",nargs="+",type=int,choices=full.GRIDS,default=[512,320,384,448,640])
    ap.add_argument("--runs",type=int,default=5)
    args=ap.parse_args(argv)
    if not 1<=args.runs<=100:
        ap.error("Choose 1 to 100 timed calls per candidate")
    backend="plan" if args.plan else "hexagon"
    root=gx.OUT/"tuning"/backend
    root.mkdir(exist_ok=True,parents=True)
    latest=root/"latest.json"
    print("Dashboard",root/"latest.html",flush=True)
    with lock_run(root) as acquired:
        if args.status or not acquired:
            if not acquired:
                print("A sweep is already running.")
            if latest.is_file():
                data=json.loads(latest.read_bytes())
                if acquired and data["status"]=="running":
                    data["status"]="interrupted, rerun to resume"
                print("\n".join(summary(data)))
            else:
                print("No checkpoints yet.")
            return 0
        if args.foreground:
            cases=[(p,w) for w in dict.fromkeys(args.width) for p in "ab"]
            return run(root,cases,backend,args.runs,args.fresh)

    # Launch directly in the caller's Windows account. No service or startup
    # registration. The worker obtains its own process-lifetime lock.
    command=[sys.executable,"-B","-u","-m","scripts.gguf_autotune","--foreground",
             "--runs",str(args.runs),"--width",*map(str,args.width)]
    if args.fresh:
        command.append("--fresh")
    if args.plan:
        command.append("--plan")
    log=root/"worker.log"
    previous=latest.stat().st_mtime_ns if latest.exists() else None
    with log.open("ab") as stream:
        child=subprocess.Popen(command,cwd=gx.ROOT,stdin=subprocess.DEVNULL,stdout=stream,
                               stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    # Wait only for a checkpoint or early failure, never for the full sweep.
    for _ in range(60):
        if child.poll() is not None:
            print("Sweep exited. See",log)
            return child.returncode
        # The venv redirector can have a different PID from the Python worker.
        if latest.exists() and latest.stat().st_mtime_ns!=previous:
            state=json.loads(latest.read_bytes())
            print(f"Background sweep {state['status']} (PID {state['pid']}).")
            return 0
        time.sleep(.1)
    print(f"Waiting for first checkpoint. See {log} for startup errors.")
    return 0


if __name__=="__main__":
    try:
        sys.exit(main())
    except ERRORS as exc:
        sys.exit("[GGUF tune] "+explain(exc))
