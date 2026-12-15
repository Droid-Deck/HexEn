"""Standalone full-grid GGML benchmark. Only --prepare opens a QNN bundle."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from scripts import probe_geniex as gx

GRIDS = {320:192,384:224,448:256,512:288,640:360}


def save_json(path, value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def prepare(preset,width,frame):
    from nrprobe.dependency_check import resolve_runtime_sdk, sdk_htp_environment
    from scripts.convert_dlss5_weights import ensure_unified_compiler
    from scripts.run_universal_overlay import resolve_default_bundle
    from scripts.export_gguf_network import export
    from scripts.tune_npu_strips import features, infer

    bundle=resolve_default_bundle("unified_preseta" if preset=="a" else "unified")
    manifest=json.loads((bundle/"unified_manifest.json").read_bytes())
    info,=[g for g in manifest["graphs"] if g["name"]==f"g_{width}"]
    if info["field"]!=[width,GRIDS[width]] or info["in_bits"]!=16 or info["out_bits"]!=16:
        raise ValueError("Unexpected grid or I/O precision")
    bench=json.loads((bundle/"bench.json").read_bytes())
    lib,_=resolve_runtime_sdk(bundle_dir=bundle)
    exe=ensure_unified_compiler(lib)
    prefix=f"full-{preset}-{width}"
    model=gx.OUT/(prefix+".gguf")
    with tempfile.TemporaryDirectory(dir=gx.OUT) as work:
        tmp=Path(work)
        listing=None
        if frame:
            listing=tmp/"frame.txt"
            listing.write_text(str(frame.resolve(strict=True)),encoding="utf-8")
        for data in features(bundle,info,listing):
            pass
        inp=tmp/"input.u16"
        inp.write_bytes(data)
        infer(exe,sdk_htp_environment(lib),bundle,info,[inp],tmp/"oracle")
        result=(tmp/"oracle/0.out").read_bytes()
        def decode(raw,side):
            return ((np.frombuffer(raw,"<u2").astype(np.float32)-info[side+"_zp"])*info[side+"_scale"]).astype("<f4")
        x,y=decode(data,"in"),decode(result,"out")
        if not np.isfinite(y).all() or np.ptp(y)==0:
            raise ValueError("Invalid QNN output")
        # A freshly generated export must be identical before reusing any cached file.
        candidate=tmp/"model.gguf"
        export(bundle,preset,width,candidate)
        digest=gx.sha(candidate)
        if model.exists():
            if gx.sha(model)!=digest:
                raise FileExistsError(f"Preserve the previous {model.name} before exporting a different build")
        else:
            candidate.rename(model)
        xi,yi=(gx.OUT/f"{prefix}-{key}.f32" for key in ("input","qnn"))
        x.tofile(xi)
        y.tofile(yi)
        timings=bench["graphs"][info["name"]]["qnn_ms"]
        meta=dict(preset=preset,width=width,height=GRIDS[width],model_sha256=digest,
                  input_sha256=gx.sha(xi),reference_sha256=gx.sha(yi),
                  fixture="local-frame" if frame else "seed-3108",
                  existing_qnn_ms={k:timings[k] for k in ("median","p95")},qnn_runs=bench["runs"])
        save_json(gx.OUT/(prefix+".json"),meta)
        print(prefix,"QNN reference OK, saved median",round(timings["median"],3),"ms",flush=True)


def compare(y, ref):
    if y.shape!=ref.shape or y.ndim!=2 or y.shape[1]!=4 or not (np.isfinite(y).all() and np.isfinite(ref).all()):
        raise ValueError("Invalid four-channel result")
    err=y.astype(np.float64)-ref
    if not np.all(np.ptp(y,axis=0)>0) or not np.all(np.ptp(ref,axis=0)>0):
        raise RuntimeError("Constant output channel")
    def temporal(values):
        return 1/(1+np.exp(-np.clip(values[:,3].astype(np.float64),-80,80)))
    return dict(temporal_sigmoid_mae=float(np.mean(np.abs(temporal(y)-temporal(ref)))),
                rmse=float(np.sqrt(np.mean(err**2))),max_abs=float(np.abs(err).max()),
                rgb_feature_rmse=float(np.sqrt(np.mean(err[:,:3]**2))),
                per_channel_rmse=np.sqrt(np.mean(err**2,axis=0)).tolist(),
                reference_std=np.std(ref.astype(np.float64),axis=0).tolist(),
                correlation=[float(np.corrcoef(y[:,i],ref[:,i])[0,1]) for i in range(4)])


def planned_volume(stderr):
    """Sum logical op outputs, including aliases. This is not measured DRAM traffic."""
    sizes={"f32":4,"f16":2,"i32":4}
    volume=Counter()
    missing=0
    for line in stderr.splitlines():
        if " execute-op " not in line:
            continue
        fields=line.split(" execute-op ",1)[1].split("|")
        try:
            dims=fields[2].split(" -> ")[1].split(" x ")
            types=fields[3].split(" -> ")[1].split(" x ")
            amount=sum(math.prod(map(int,d.split(":")))*sizes[t] for d,t in zip(dims,types,strict=True))
            volume[fields[0]]+=amount
        except (IndexError,KeyError,ValueError):
            missing+=1
    return dict(output_bytes=sum(volume.values()),by_op=dict(volume),unparsed_ops=missing)


def aggregate_profile(stderr):
    from scripts.gguf_swin import device_profile
    rows=device_profile(stderr)
    # The backend reports batch totals in addition to its individual operations.
    totals=Counter()
    counts=Counter()
    for row in rows:
        if row["op"]!="OPBATCH":
            totals[row["op"]]+=row["usec"]
            counts[row["op"]]+=1
    return dict(op_usec=dict(totals.most_common()),op_count=dict(counts),
                batch_records=sum(r["op"]=="OPBATCH" for r in rows),
                selected=gx.planned_ops(stderr),submissions=2)


def benchmark(preset,width,backend,runs,*,lower=0,profile=False,outputs=None,fa=2,attention="batch"):
    if attention not in {"batch","flash","plain","bias","direct","group","half","scale","strided","pack","combined","selective"} or fa not in (1,2,3):
        raise ValueError("Unknown attention configuration")
    prefix=f"full-{preset}-{width}"
    model=gx.OUT/(prefix+".gguf")
    xi,yi=(gx.OUT/f"{prefix}-{key}.f32" for key in ("input","qnn"))
    data=json.loads((gx.OUT/(prefix+".json")).read_bytes())
    pixels=width*GRIDS[width]
    if (data["preset"]!=preset or data["width"]!=width or data["height"]!=GRIDS[width] or
            xi.stat().st_size!=pixels*128 or yi.stat().st_size!=pixels*16 or
            model.stat().st_size>512<<20 or gx.sha(model)!=data["model_sha256"] or
            gx.sha(xi)!=data["input_sha256"] or gx.sha(yi)!=data["reference_sha256"]):
        raise ValueError("Mismatched model or QNN fixtures. Run --prepare.")
    plan=backend=="plan"
    folder=gx.plan_runtime(False) if plan else gx.RUNTIME
    if not plan:
        gx.check_runtime(folder,htp_only=backend=="hexagon")
    env=gx.environment(argparse.Namespace(fa=fa,fa_split=1,hvx=8,vtcm_mib=8,power="burst"),backend)
    if backend!="cpu":
        env["GGML_HEXAGON_OPLOWER"]=str(lower)
    if profile:
        if backend!="hexagon" or runs!=1:
            raise ValueError("Profile only in a separate single-run Hexagon process")
        env.update(GGML_HEXAGON_PROFILE="1",GGML_HEXAGON_VERBOSE="2")
    command=[gx.build(plan),folder,backend,"whole",str(width),"f16","silu","network",attention,str(runs),model]
    with xi.open("rb") as stream:
        p=subprocess.run(command,stdin=stream,cwd=gx.OUT,capture_output=True,env=env,timeout=600)
    err=p.stderr.decode(errors="replace")
    if "Failed to open SCManager" in err:
        raise PermissionError("Windows denied Hexagon driver discovery. No CPU or QNN fallback.")
    line,_,out=p.stdout.partition(b"\n")
    if not line and "nonfinite output" in err:
        raise RuntimeError("Nonfinite network output")
    if not line:
        raise RuntimeError(f"Network process exited {p.returncode}. {err[-450:]}")
    report=json.loads(line)
    if report["backend"]!=backend or (backend!="cpu" and report["registry"]!="HTP"):
        raise RuntimeError("Unexpected device registry")
    trial=report["trials"][0]
    if trial["unsupported"] or p.returncode:
        raise RuntimeError(f"Rejected nodes {trial['unsupported'][:5]}, exit {p.returncode}")
    if (trial["kernel"]!="hexen-full-"+preset or trial["width"]!=width or trial["height"]!=GRIDS[width]
            or trial["blocks"]!={"a":70,"b":30}[preset] or trial["dispatches"]!=1):
        raise RuntimeError("Unexpected graph extent")
    if trial.get("attention","batch")!=attention:
        raise RuntimeError("Unexpected attention layout")
    report.update(data)
    report["attention"]=attention
    report["revision"]=gx.PLAN_REV if plan else gx.REV
    if backend!="cpu":
        report["requested_lowering"]=lower
        report["requested_fa"]=fa
    if plan:
        report["logical_outputs"]=planned_volume(err)
        ops=gx.planned_ops(err)
        if not ops or not trial.get("simulated") or out or "running in stub mode" not in err:
            raise RuntimeError("Unconfirmed planner run")
        report["operations"]=dict(Counter(o["op"] for o in ops))
    else:
        if trial.get("simulated") or "running in stub mode" in err or len(out)!=pixels*16:
            raise RuntimeError("Missing numerical result or simulated execution")
        y=np.frombuffer(out,"<f4").reshape(-1,4)
        report["vs_qnn"]=compare(y,np.fromfile(yi,"<f4").reshape(-1,4))
        if backend=="cpu" and attention=="batch":
            y.tofile(gx.OUT/f"{prefix}-cpu.f32")
        if outputs is not None:
            outputs[lower]=y.copy()
        if profile:
            # Discard any timings polluted by per-op logging.
            trial.pop("resident_ms",None)
            report["profile"]=aggregate_profile(err)
        elif backend=="hexagon":
            report["qnn_over_ggml_latency"]=data["existing_qnn_ms"]["median"]/trial["resident_ms"]["median"]
    return report


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset",choices=("a","b","both"),default="both")
    ap.add_argument("--width",type=int,nargs="+",choices=tuple(GRIDS),default=list(GRIDS))
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument("--prepare",action="store_true",help="Export and generate QNN reference files offline")
    mode.add_argument("--diagnostic",choices=("cpu","plan"))
    ap.add_argument("--frame",type=Path,help="Optional local 2880x1800 BGRA frame for --prepare")
    ap.add_argument("--runs",type=int,default=25)
    ap.add_argument("--compare-lowering",action="store_true",
                    help="Compare existing settings against internal FP16 lowering on HTP or planner")
    ap.add_argument("--profile",action="store_true",
                    help="Add a separate per-op device profile after each timed test")
    args=ap.parse_args(argv)
    if args.profile and (args.diagnostic or args.prepare):
        ap.error("--profile requires the signed Hexagon device")
    if args.compare_lowering and (args.prepare or args.diagnostic=="cpu"):
        ap.error("--compare-lowering requires Hexagon or the host planner")
    if not 1<=args.runs<=500 or (args.frame and not args.prepare):
        ap.error("Use 1 to 500 runs and supply --frame only during --prepare")
    gx.OUT.mkdir(parents=True,exist_ok=True)
    cases=[(p,w) for w in args.width for p in ("ab" if args.preset=="both" else args.preset)]
    if args.prepare:
        for p,w in cases:
            prepare(p,w,args.frame)
        return
    backend=args.diagnostic or "hexagon"
    with tempfile.NamedTemporaryFile(prefix="compare_"+backend+"_",suffix=".json",dir=gx.OUT,delete=False) as f:
        report=Path(f.name)
    print("Report",report,flush=True)
    data=dict(backend=backend,measurements=[],failures={})
    for preset,width in cases:
        outputs={}
        for lower in ((0,1) if args.compare_lowering else (0,)):
            case=f"{preset.upper()}{width}"+(f" lower={lower}" if args.compare_lowering else "")
            try:
                item=benchmark(preset,width,backend,args.runs,lower=lower,outputs=outputs if args.compare_lowering else None)
                data["measurements"].append(item)
                baseline=item["existing_qnn_ms"]["median"]
                trial=item["trials"][0]
                if backend=="plan":
                    sizes=item["logical_outputs"]
                    detail=(f"{sum(item['operations'].values())} planned operations, "
                            f"{sizes['output_bytes']/2**20:.1f} MiB logical outputs, {sizes['unparsed_ops']} unparsed")
                else:
                    t=trial["resident_ms"]
                    stats=item["vs_qnn"]
                    detail=(f"{backend} median {t['median']:.3f} ms p95 {t['p95']:.3f} ms, "
                            f"RGB feature RMSE {stats['rgb_feature_rmse']:.5g}, "
                            f"temporal sigmoid MAE {stats['temporal_sigmoid_mae']:.5g}")
                    if backend=="hexagon":
                        detail+=f", QNN/GGML time ratio {item['qnn_over_ggml_latency']:.3f}"
                if lower and 0 in outputs and 1 in outputs:
                    delta=compare(outputs[1],outputs[0])
                    item["lowered_vs_baseline"]=delta
                    detail+=f", peak change vs baseline {delta['max_abs']:.6g}"
                print(f"{case}  existing QNN {baseline:.3f} ms  {detail}",flush=True)
                if args.profile:
                    save_json(report,data)
                    counters=benchmark(preset,width,backend,1,lower=lower,profile=True)["profile"]
                    item["profile"]=counters
                    top=list(counters["op_usec"].items())[:5]
                    if top:
                        print("  Device totals over two separate profiled submissions (us)",
                              ", ".join(f"{key} {value}" for key,value in top),flush=True)
                    else:
                        print("  No individual device counters were emitted.",flush=True)
            except PermissionError as exc:
                data["failures"][case]=str(exc)
                raise
            except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
                data["failures"][case]=str(exc)
                print(case,exc,flush=True)
            finally:
                save_json(report,data)
    if data["failures"]:
        raise RuntimeError("Some configurations failed. See comparison report.")


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
        sys.exit(f"[GGUF] {exc}")
