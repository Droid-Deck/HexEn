"""Run isolated Preset A FFN and Swin attention comparisons on Windows ARM64."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

from scripts import probe_geniex as gx
from scripts.ggml_preseta import attention_payload, benchmark_qnn, payload
from scripts.run_universal_overlay import resolve_default_bundle
from scripts.tune_npu_strips import save

# Each FFN receives identical weights and two input bands. Attention starts at
# the normalized, window-packed Q/K/V boundary and returns packed 64x32 windows.
CASES = {
    "ffn_split": ("split","sigmoid-mul","early","fp16"),
    "ffn_late": ("whole","sigmoid-mul","late","fp16"),
    "ffn_early": ("whole","sigmoid-mul","early","fp16"),
    "ffn_silu": ("whole","silu","early","fp16"),
    "attn_plain": ("whole","silu","attention","plain"),
    "attn_masked": ("whole","silu","attention","masked"),
    "attn_blocked": ("whole","silu","attention","blocked"),
    "attn_flat": ("whole","silu","attention","flat"),
    "attn_batch": ("whole","silu","attention","batch"),
    "attn_flash": ("whole","silu","attention","flash"),
}


def run_case(backend, exe, folder, env, name, rows, buf):
    schedule, activation, kind, variant = CASES[name]
    # These inputs change on every transfer. Repacking leaf K/V as immutable
    # tiled weights corrupts the second and subsequent raw uploads.
    if kind=="attention" and backend!="cpu":
        env = dict(env, GGML_HEXAGON_RT_REPACK="0")
    cmd = [exe,folder,backend,schedule,str(rows),"f16",activation,kind,variant]
    p = subprocess.run(cmd,cwd=gx.OUT,env=env,input=buf,capture_output=True,timeout=120)
    err = p.stderr.decode(errors="replace")
    if "Failed to open SCManager" in err:
        raise PermissionError("GGML Hexagon driver discovery denied. Run in a desktop PowerShell session.")
    try:
        report = json.loads(p.stdout)
    except ValueError as exc:
        raise RuntimeError(f"{backend} {name} exited {p.returncode}. {err[-250:]}") from exc
    if report["backend"] != backend or (backend=="hexagon" and report.get("registry")!="HTP"):
        raise RuntimeError("Backend substitution")
    trial = report["trials"][-1]
    if not trial["supported"]:
        return {"unsupported":[k for k,v in trial["operations"].items() if not v]}
    if p.returncode==2 and trial.get("smoke_pass") is False and kind=="attention":
        return {"rejected":"peak error","max_abs_error":trial["max_abs_error"],
                "resident":trial["resident"],"with_transfers":trial["with_transfers"]}
    if p.returncode:
        raise RuntimeError(f"{name} failed with code {p.returncode}, max error {trial.get('max_abs_error')}")
    if backend=="plan":
        ops=gx.planned_ops(err)
        if "running in stub mode" not in err or not trial.get("simulated") or not ops:
            raise RuntimeError("Unconfirmed simulator output")
        return {"operations":[op for op in ops if kind=="attention" or op["op"]!="SOFT_MAX"]}
    if not trial.get("smoke_pass"):
        raise RuntimeError("Missing numerical check")
    return {k:trial[k] for k in ("resident","with_transfers","rmse","max_abs_error")}


def aggregate(samples):
    rejected = [r for r in samples if "rejected" in r]
    if rejected:
        return dict(rejected="peak error",max_abs_error=max(r["max_abs_error"] for r in rejected),
                    resident={metric:statistics.median(r["resident"][metric] for r in samples)
                              for metric in ("median_us","p95_us")})
    if "unsupported" in samples[0]:
        return samples[0]
    ret = {}
    for field in ("resident","with_transfers"):
        ret[field] = {metric:statistics.median(s[field][metric] for s in samples)
                      for metric in ("median_us","p95_us")}
    for metric in ("rmse","max_abs_error"):
        ret[metric] = max(s[metric] for s in samples)
    return ret


def compare_block(bundle, rounds, rows=4096):
    """Complete A512 B00 including both residuals, FFN, QKV and output projection."""
    from scripts import gguf_swin as swin
    from scripts.tune_npu_strips import order
    import numpy as np
    raw = swin.export_block(bundle)
    x = np.random.default_rng(312).normal(0,0.05,(rows,32)).astype("<f4")
    ref = swin.reference(x,*swin.unpack(raw))
    records = {k:[] for k in ("batch","flash","plain")}
    for i in range(rounds):
        for mode in order(list(records),i):
            report,y = swin.run(raw,x,"hexagon",mode,activation="silu")
            trial = report["trials"][0]
            records[mode].append({k:trial[k] for k in ("resident","with_transfers")} |
                                 swin.compare_output(y,ref))
    return dict(ggml={m:aggregate(samples) for m,samples in records.items()},
                qnn=benchmark_qnn(bundle,rows,gx.OUT,"block",rounds))


def benchmark(args):
    gx.OUT.mkdir(exist_ok=True,parents=True)
    if args.fetch:
        gx.fetch()
    gx.check_runtime(gx.RUNTIME)
    bundle = resolve_default_bundle("unified_preseta")
    exe = gx.build()
    env = gx.environment(args,args.backend)
    if args.plan:
        planner = gx.plan_runtime(args.fetch)
        plan_exe = gx.build(True)
        plan_env = gx.environment(args,"plan")
    report = dict(utc=datetime.now(timezone.utc).isoformat(), geniex=gx.VERSION, revision=gx.REV,
                  backend=args.backend, cpu_threads=4 if args.backend=="cpu" else None,
                  scheduler=gx.PLAN_REV if args.plan else None, rounds=args.rounds, iterations=50,
                  input="local BGRA" if args.frame else "seeded stress",
                  controls={k:v for k,v in (plan_env if args.plan else env).items() if k.startswith("GGML_HEXAGON_")},
                  attention_rt_repack=0 if args.backend!="cpu" else None,
                  qnn_input="patterned U16" if args.qnn else None, sizes={})
    with tempfile.NamedTemporaryFile(dir=gx.OUT,prefix=f"bench_{args.backend}_",suffix=".json",delete=False) as f:
        path=Path(f.name)
    print("Report",path,flush=True)
    print(f"{args.backend}   {args.rounds} rounds x 50 calls, microseconds. QNN uses patterned U16 inputs.",flush=True)
    try:
        for rows in args.rows:
            entry={"samples":{}, "summary":{}, "plans":{}, "qnn":{}}
            report["sizes"][rows]=entry
            cases = [name for name in CASES if args.kernel=="all" or name.startswith(args.kernel+"_")]
            sources={}
            if args.kernel!="attn":
                sources["ffn"]=payload(bundle,rows,args.frame,False,gx.OUT)
            if args.kernel!="ffn":
                sources["attn"]=attention_payload(bundle,rows,args.frame,gx.OUT)
            for n in range(args.rounds):
                order = cases[n%len(cases):]+cases[:n%len(cases)]
                if n%2:
                    order.reverse()
                for name in order:
                    buf=sources[name.split("_")[0]]
                    result=run_case(args.backend,exe,gx.RUNTIME,env,name,rows,buf)
                    entry["samples"].setdefault(name,[]).append(result)
                save(path,report)
            for name in cases:
                s=entry["summary"][name]=aggregate(entry["samples"][name])
                if "rejected" in s:
                    print(rows,name,"rejected",s,flush=True)
                elif "unsupported" in s:
                    print(rows,name,"unsupported",s["unsupported"])
                else:
                    print(f"{rows:5} {name:13} resident {s['resident']['median_us']:8.1f}  p95 {s['resident']['p95_us']:8.1f}"
                          f"  with I/O {s['with_transfers']['median_us']:8.1f}  max error {s['max_abs_error']:.3g}",flush=True)
                if args.plan:
                    entry["plans"][name]=run_case("plan",plan_exe,planner,plan_env,name,rows,sources[name.split("_")[0]])
            if args.qnn:
                for kernel in sources:
                    samples=benchmark_qnn(bundle,rows,gx.OUT,"attention" if kernel=="attn" else "ffn",args.rounds)
                    entry["qnn"][kernel]={"rounds":samples, **{k:statistics.median(s[k] for s in samples) for k in samples[0]}}
                    print(f"{rows:5} QNN {kernel:9} resident {entry['qnn'][kernel]['median_us']:8.1f}"
                          f"  p95 {entry['qnn'][kernel]['p95_us']:8.1f}",flush=True)
            save(path,report)
        if args.block:
            report["block"] = compare_block(bundle,args.rounds)
            print("A512 4096-row block",report["block"],flush=True)
        report["complete"]=True
    except Exception as exc:
        report["error"]=str(exc)
        report["complete"]=False
        raise
    finally:
        save(path,report)
    return path


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend",choices=("cpu","hexagon"),default="cpu")
    ap.add_argument("--kernel",choices=("all","ffn","attn"),default="all")
    ap.add_argument("--rows",nargs="+",type=int,default=[512,4096,8192])
    ap.add_argument("--frame",type=Path,help="One local 2880x1800 BGRA file")
    ap.add_argument("--rounds",type=int,default=3)
    ap.add_argument("--plan",action="store_true",help="Also inspect the upstream V81 host scheduler")
    ap.add_argument("--block",action="store_true",help="Also time the 4096-row A512 block on HTP and QNN")
    ap.add_argument("--qnn",action="store_true",help="Benchmark the isolated U16 shapes on the real NPU")
    ap.add_argument("--fetch",action="store_true",help="Allow fetching missing pinned packages")
    ap.add_argument("--fa",type=int,choices=(1,2,3),default=2,help="FlashAttention preference, 1 HVX, 2 FP16 HMX, 3 integer where eligible")
    ap.add_argument("--fa-split",type=int,choices=(0,1),default=1)
    ap.add_argument("--hvx",type=int,choices=range(0,9),default=8)
    ap.add_argument("--vtcm-mib",type=int,choices=(0,4,6,8),default=8)
    ap.add_argument("--power",choices=gx.POWERS,default="burst")
    args=ap.parse_args()
    unit = 64 if args.kernel=="attn" else 512
    if any(x<unit or x>8192 or x%unit for x in args.rows) or len(set(args.rows))!=len(args.rows):
        ap.error("Use distinct bands up to 8192, multiples of 64 for attention or 512 otherwise")
    if args.rounds<1:
        ap.error("At least one round is required")
    if args.block and args.backend!="hexagon":
        ap.error("--block requires --backend hexagon")
    benchmark(args)


if __name__=="__main__":
    try:
        main()
    except (OSError,RuntimeError,ValueError,subprocess.SubprocessError) as exc:
        sys.exit(f"[GGML benchmark] {exc}")
