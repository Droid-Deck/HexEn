import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from .blocks import Spec, synthetic_weights, reference, geometry
from .runtime import benchmark, metrics, feed_for


def save(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False))


def main():
    p=argparse.ArgumentParser(description="310.8.0 representative-block feasibility harness")
    sub=p.add_subparsers(dest="command",required=True)
    probes=sub.add_parser("probes"); probes.add_argument("--out",default="exports/probes")
    probes.add_argument("--dtype",choices=["fp16","fp32"],default="fp32")
    exp=sub.add_parser("export")
    for name,default in [("channels",32),("height",8),("width",8),("phase",0)]: exp.add_argument("--"+name,type=int,default=default)
    exp.add_argument("--global-attention",action="store_true")
    exp.add_argument("--dtype",choices=["fp16","fp32"],default="fp32")
    exp.add_argument("--out",default="exports/block.onnx")
    exp.add_argument("--weights",help="decoded NPZ from import-weights; absent means deterministic synthetic")
    exp.add_argument("--intermediates",action="store_true")
    exp.add_argument("--lowering",choices=['reshape','gather'],default='reshape')
    exp.add_argument("--dense-layout",choices=['hwc','flat'],help='independent of window lowering; omitted preserves previous coupled default')
    exp.add_argument("--silu",choices=['sigmoid','cubic'],default='cubic')
    exp.add_argument("--qkv-layout",choices=['joint','split'],default='joint')
    exp.add_argument("--attention-chunk",type=int,default=0,help="split independent window batches inside one graph; never tiles the network")
    bench=sub.add_parser("bench"); bench.add_argument("model")
    bench.add_argument("--backend",choices=["cpu","gpu","htp"],required=True)
    bench.add_argument("--out",required=True)
    bench.add_argument("--runs",type=int,default=30); bench.add_argument("--warmup",type=int,default=5)
    bench.add_argument("--seconds",type=float,default=0)
    bench.add_argument("--ep-library"); bench.add_argument("--backend-path")
    bench.add_argument("--options",default="{}",help="JSON QNN provider options")
    bench.add_argument("--input",help="named NPZ input arrays")
    check=sub.add_parser("validate")
    check.add_argument("model");check.add_argument("--faithful",action="store_true")
    check.add_argument("--out",default="results/validation.json")
    cmp=sub.add_parser("compare");cmp.add_argument("actual");cmp.add_argument("expected");cmp.add_argument("--out",default="results/comparison.json")
    cmp.add_argument("--image-peak",type=float)
    geo=sub.add_parser("geometry");geo.add_argument("width",type=int);geo.add_argument("height",type=int)
    imp=sub.add_parser("import-weights");imp.add_argument("directory");imp.add_argument("--manifest-sha256",required=True)
    imp.add_argument("--declared-version",choices=["310.8.0"],required=True);imp.add_argument("--block",type=int,required=True);imp.add_argument("--out",required=True)
    direct=sub.add_parser("direct-qnn");direct.add_argument("model");direct.add_argument("--sdk",required=True)
    direct.add_argument("--backend",choices=["gpu","htp"],required=True);direct.add_argument("--target",required=True)
    direct.add_argument("--backend-library",required=True);direct.add_argument("--out",required=True)
    direct.add_argument("--converter-python"); direct.add_argument("--model-library")
    args=p.parse_args()
    try:
        run_command(args)
    except ModuleNotFoundError as exc:
        if exc.name not in {"onnx", "onnxruntime", "onnxruntime_qnn", "psutil"}:
            raise
        p.error(f"{args.command} requires optional package {exc.name}. "
                "Install the research dependencies with python -m pip install '.[dev]'")


def run_command(args):
    if args.command=="probes":
        from .export import export_probes
        print('\n'.join(str(p) for p in export_probes(args.out,args.dtype)))
    elif args.command=="export":
        from .export import export_block
        s=Spec(args.channels,args.height,args.width,args.phase,args.global_attention)
        if args.weights:
            w=dict(np.load(args.weights,allow_pickle=False)); source="imported:"+str(Path(args.weights).resolve())
        else: w,source=synthetic_weights(s),"synthetic_seed_3108"
        if args.attention_chunk<0: raise ValueError('positive attention chunk required')
        export_block(s,w,args.out,args.dtype,args.intermediates,source,args.lowering,args.attention_chunk,
                     dense_layout=args.dense_layout,silu_kind=args.silu,qkv_layout=args.qkv_layout)
        np.savez_compressed(Path(args.out).with_suffix('.weights.npz'),**w)
        save(Path(args.out).with_suffix('.spec.json'),asdict(s))
        print(args.out)
    elif args.command=="bench":
        r=benchmark(args.model,args.backend,args.out,args.runs,args.warmup,args.seconds,
                    feed=dict(np.load(args.input)) if args.input else None,
                    library=args.ep_library,backend_path=args.backend_path,options=json.loads(args.options))
        brief={k:r[k] for k in ("status","backend","error","session_creation_ms","runs") if k in r}
        if 'latency_ms' in r: brief['latency_ms']={k:v for k,v in r['latency_ms'].items() if k!='samples'}
        print(json.dumps(brief))
        if r['status']!='measured': raise SystemExit(2)
    elif args.command=="validate":
        from .runtime import session
        path=Path(args.model);s=Spec(**json.loads(path.with_suffix('.spec.json').read_text()))
        w=dict(np.load(path.with_suffix('.weights.npz')))
        feed=feed_for(path)
        cpu,_=session(path,"cpu");actual=dict(zip([o.name for o in cpu.get_outputs()],cpu.run(None,feed)))
        import onnx
        metadata={p.key:p.value for p in onnx.load(path).metadata_props}
        silu=json.loads(metadata.get('silu_kind','"sigmoid"'))
        expected=reference(feed['input'].astype(np.float32),w,s,'working' if silu=='cubic' else 'deploy')
        report={"onnx_vs_numpy_deployment":{key:metrics(v,expected[key]) for key,v in actual.items()},
                "native_model_parity_tested":False,"weight_source":"see ONNX metadata"}
        if args.faithful:
            if s.height*s.width>256: raise ValueError("faithful Python reference limited to <=256 tokens; choose a small validation shape")
            faithful=reference(feed['input'],w,s,'faithful')
            report["deployment_vs_faithful_synthetic_or_imported_block"]={key:metrics(v,faithful[key]) for key,v in actual.items()}
            np.savez_compressed(path.with_suffix('.faithful.npz'),**faithful)
        save(args.out,report);print(json.dumps(report,indent=2))
    elif args.command=="compare":
        actual,expected=np.load(args.actual),np.load(args.expected)
        if set(actual.files)!=set(expected.files): raise ValueError("intermediate tensor names differ; refusing incomplete comparison")
        r={key:metrics(actual[key],expected[key],args.image_peak) for key in actual.files};save(args.out,r);print(json.dumps(r,indent=2))
    elif args.command=="geometry": print(json.dumps(geometry(args.width,args.height),indent=2))
    elif args.command=="import-weights":
        from .weights import load_block
        w=load_block(args.directory,args.manifest_sha256,args.declared_version,args.block)
        Path(args.out).parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(args.out,**w)
    elif args.command=="direct-qnn":
        from .direct import run
        run(args)


if __name__=="__main__": main()
