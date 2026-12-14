"""Experimental GGUF v3 runner for Preset A C32 blocks on Hexagon."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import struct
import subprocess
import sys
import statistics
import tempfile

import numpy as np

from scripts import probe_geniex as gx

MODEL = gx.OUT / "preseta-b00.gguf"
ENCODER = gx.OUT / "preseta-encoder1.gguf"
SHIFTS = {"b01.":(0,0), "b02.":(4,4), "b03.":(0,4), "b04.":(4,0)}
# Storage is output-major. GGUF dimensions are innermost first.
LAYOUT = {
    "ffn.scale": (1,32,"<f4"), "ffn.up": (128,32,"<f2"), "ffn.down": (32,128,"<f2"),
    "attn.scale": (1,32,"<f4"), "attn.q": (32,32,"<f2"), "attn.k": (32,32,"<f2"),
    "attn.v": (32,32,"<f2"), "attn.out": (32,32,"<f2"),
    "attn.bias": (64,64,"<f4"), "attn.mask": (64,64,"<f2"),
}


def text(s):
    encoded=s.encode("ascii")
    return struct.pack("<Q",len(encoded))+encoded


def schema(stage):
    if stage=="b00":
        return "hexen-swin-b00", ("",)
    if stage=="encoder1":
        return "hexen-swin-enc1", tuple(SHIFTS)
    raise ValueError("Unknown stage")


def layout(prefixes):
    return {prefix+k:v for prefix in prefixes for k,v in LAYOUT.items()}


def metadata(stage, scalars):
    arch,prefixes=schema(stage)
    data=bytearray(struct.pack("<4sIQQ",b"GGUF",3,len(LAYOUT)*len(prefixes),1+2*len(prefixes)))
    data+=text("general.architecture")+struct.pack("<I",8)+text(arch)
    for prefix in prefixes:
        for key in ("beta","epsilon"):
            data+=text("hexen."+prefix+key)+struct.pack("<I",6)
            scalars[prefix,key]=len(data)
            data+=bytes(4)
    return data


def header(beta, eps):
    return make_header("b00", {("","beta"):beta, ("","epsilon"):eps})


def make_header(stage,values):
    fields={}
    data=metadata(stage,fields)
    for key,pos in fields.items():
        struct.pack_into("<f",data,pos,values[key])
    offsets={}
    size=0
    for name,(n,width,dtype) in layout(schema(stage)[1]).items():
        offsets[name]=size
        data+=text(name)+struct.pack("<IQQIQ",2,width,n,int(dtype=="<f2"),size)
        size=(size+n*width*np.dtype(dtype).itemsize+31)//32*32
    data+=bytes(-len(data)%32)
    return bytes(data),offsets,size


def unpack(raw):
    return unpack_stage(raw,"b00")[0]


def unpack_stage(raw,stage):
    _,prefixes=schema(stage)
    fields={}
    if len(raw)<len(metadata(stage,fields)):
        raise ValueError("Short GGUF")
    values={key:struct.unpack_from("<f",raw,pos)[0] for key,pos in fields.items()}
    hdr,offsets,size=make_header(stage,values)
    if len(raw)!=len(hdr)+size or not raw.startswith(hdr):
        raise ValueError("Invalid HexEn block GGUF")
    weights={k:np.frombuffer(raw,dtype,n*d,len(hdr)+offsets[k]).reshape(n,d)
             for k,(n,d,dtype) in layout(prefixes).items()}
    if not all(np.isfinite(x).all() for x in weights.values()):
        raise ValueError("Nonfinite weight")
    blocks=[]
    for prefix in prefixes:
        beta,eps=values[prefix,"beta"],values[prefix,"epsilon"]
        if not 0<beta<=100 or not 0<eps<1:
            raise ValueError("Invalid attention parameters")
        w={k:weights[prefix+k] for k in LAYOUT}
        if not np.array_equal((beta*w["attn.bias"]).astype("<f2"),w["attn.mask"]):
            raise ValueError("Inconsistent positional prior")
        blocks.append((w,beta,eps))
    return blocks


def export_block(bundle,stage="b00"):
    # Only conversion needs the existing local calibration and static tensor files.
    from scripts.ggml_preseta import load_block,weights,decode
    _,_,_,axes,_=load_block(bundle)
    root=bundle/"graphs/g_512"
    ts={t[0]:t for t in (s.split() for s in (root/"tensors.txt").read_text().splitlines())}
    graph={op["name"]:op for op in json.loads((root/"graph.json").read_bytes())}
    def param(op,key):
        return next(p["value"] for p in graph[op]["params"] if p["name"]==key)
    def projection(name,width,channels):
        key=f"{block}_{name}_w"
        if any((root/f"weights/{block}_{name}_b.bin").read_bytes()):
            raise ValueError("Expected bias-free projection")
        return weights(ts[key],axes,{key:(root/f"weights/{key}.bin").read_bytes()},width,channels)
    def u16(name):
        return decode(np.fromfile(root/f"weights/{name}.bin","<u2"),ts[name])
    _,prefixes=schema(stage)
    arrays,values={},{}
    for prefix in prefixes:
        block=prefix.rstrip(".") or "b00"
        dy,dx=SHIFTS.get(prefix,(0,0))
        for ch in "qkv":
            pad=graph.get(block+f"_{ch}0pad")
            actual=next(p["values"] for p in pad["params"] if p["name"]=="pad_amount") if pad else [0]*8
            if actual!=[0,0,dy,dy,dx,dx,0,0]:
                raise ValueError("Unexpected encoder shift")
        beta=param(f"{block}_h0s0_pr","beta")
        eps=param(f"{block}_qn0","epsilon")
        if eps!=param(f"{block}_kn0","epsilon"):
            raise ValueError("Different Q and K normalization epsilons")
        prior=u16(f"{block}_pb0").reshape(64,64)
        tensors={"ffn.scale":u16(f"{block}_fsc"),"ffn.up":projection("w1",32,128),
                 "ffn.down":projection("w2",128,32),"attn.scale":u16(f"{block}_asc"),
                 "attn.out":projection("proj",32,32),"attn.bias":prior,"attn.mask":beta*prior}
        tensors.update({"attn."+k:projection(k,32,32) for k in "qkv"})
        values[prefix,"beta"],values[prefix,"epsilon"]=beta,eps
        arrays.update({prefix+k:v for k,v in tensors.items()})
    hdr,offsets,size=make_header(stage,values)
    specs=layout(prefixes)
    body=bytearray(size)
    for name,arr in arrays.items():
        n,w,dt=specs[name]
        part=arr.reshape(n,w).astype(dt).tobytes()
        body[offsets[name]:offsets[name]+len(part)]=part
    raw=hdr+body
    unpack_stage(raw,stage)
    return raw


def reference(x, tensors, beta, eps):
    # Diagnostics only. The Hexagon launch does not call this function.
    w={k:v.astype(np.float64) for k,v in tensors.items()}
    a=x.astype(np.float64)
    h=a@w["ffn.up"].T
    y=(h/(1+np.exp(-h)))@w["ffn.down"].T + a*w["ffn.scale"]
    def project(name):
        z=(y@w["attn."+name].T).reshape(-1,64,32)
        if name!="v":
            z=z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),eps)
        return z.astype("<f2").astype(np.float64) if name!="q" else z
    q,k,v=(project(name) for name in "qkv")
    logits=beta*(q@k.swapaxes(-1,-2)+w["attn.bias"])
    s=np.exp(logits-logits.max(axis=-1,keepdims=True))
    attn=(s/s.sum(axis=-1,keepdims=True))@v
    return attn.reshape(-1,32)@w["attn.out"].T + y*w["attn.scale"]


def pack(image):
    h,w,c=image.shape
    return image.reshape(h//8,8,w//8,8,c).transpose(0,2,1,3,4).reshape(-1,c)


def raster(x,width):
    return x.reshape(-1,width//8,8,8,32).transpose(0,2,1,3,4).reshape(-1,width,32)


def stage_reference(x,blocks,width):
    if len(blocks)==1:
        return reference(x,*blocks[0])
    image=raster(x,width)
    h,w=image.shape[:2]
    for (dy,dx),block in zip(SHIFTS.values(),blocks,strict=True):
        padded=np.pad(image,((dy,dy),(dx,dx),(0,0)))
        result=reference(pack(padded),*block)
        image=raster(result,padded.shape[1])[dy:dy+h,dx:dx+w]
    return pack(image)


def device_profile(stderr):
    """Parse per-op counters without copying arbitrary driver log text into reports."""
    rows=[]
    for line in stderr.splitlines():
        _,sep,body=line.partition(" profile-op ")
        if not sep:
            continue
        op=body.partition("|")[0]
        counters=re.search(r"\|usec (\d+) cycles (\d+)",body)
        if counters and re.fullmatch(r"[A-Z0-9_+.-]+",op):
            rows.append(dict(op=op,usec=int(counters[1]),cycles=int(counters[2])))
    return rows


def run(raw,x,backend,mode,fa=2,*,stage="b00",width=64,allocator="reuse",
        activation="sigmoid-mul",mm=2,hvx=8,fusion=1,power="burst",trace=False):
    if backend not in {"cpu","hexagon","plan"} or mode not in {"plain","flash","batch"}:
        raise ValueError("Unknown backend or graph")
    blocks=unpack_stage(raw,stage)
    if allocator not in ("static","reuse") or activation not in ("sigmoid-mul","silu"):
        raise ValueError("Unknown allocation or activation")
    if stage=="encoder1" and (not 8<=width<=256 or width%8 or len(x)%(width*8) or len(x)//width>144):
        raise ValueError("Expected complete encoder windows up to 256x144")
    limit=36864 if allocator=="reuse" and stage=="encoder1" else 8192
    if x.ndim!=2 or x.shape[1]!=32 or len(x)%64 or not 64<=len(x)<=limit or not np.isfinite(x).all():
        raise ValueError("Invalid 64x32 window count for stage or allocator")
    plan=backend=="plan"
    folder=gx.plan_runtime(False) if plan else gx.RUNTIME
    if not plan:
        gx.check_runtime(folder,htp_only=backend=='hexagon')
    env=gx.environment(argparse.Namespace(fa=fa,fa_split=1,hvx=hvx,vtcm_mib=8,power=power),backend)
    if backend!="cpu":
        env.update(GGML_HEXAGON_MM_SELECT=str(mm),GGML_HEXAGON_OPFUSION=str(fusion))
    if trace:
        if backend!="hexagon":
            raise ValueError("Device traces require Hexagon")
        env.update(GGML_HEXAGON_VERBOSE="2",GGML_HEXAGON_PROFILE="1")
    cmd=[gx.build(plan),folder,backend,"trace" if trace else "whole",str(len(x)),"f16",activation,
         "gguf-reuse" if allocator=="reuse" else "gguf",mode,str(width)]
    p=subprocess.run(cmd,input=struct.pack("<I",len(raw))+raw+x.astype("<f4").tobytes(),
                     cwd=gx.OUT,capture_output=True,timeout=120,env=env)
    err=p.stderr.decode(errors="replace")
    if "Failed to open SCManager" in err:
        reason=re.search(r"Failed to open SCManager\. Error: (\d+)",err)
        code=f" (Windows error {reason[1]})" if reason else ""
        raise PermissionError(f"Hexagon driver discovery failed{code}. No fallback was attempted.")
    line,_,out=p.stdout.partition(b"\n")
    if not line:
        raise RuntimeError(f"Device run exited {p.returncode}. {err[-350:]}")
    report=json.loads(line)
    if report["backend"]!=backend or (backend!="cpu" and report["registry"]!="HTP"):
        raise RuntimeError("Unexpected device registry")
    trial=report["trials"][0]
    if trial["unsupported"] or p.returncode:
        raise RuntimeError(f"Graph rejected before completion. Unsupported nodes {trial['unsupported']}")
    report["gguf_sha256"]=hashlib.sha256(raw).hexdigest()
    report["stage"]=stage
    report["width"]=width if stage=="encoder1" else None
    report["requested"]={k:v for k,v in env.items() if k.startswith("GGML_HEXAGON_")}
    report["revision"]=gx.PLAN_REV if plan else gx.REV
    if plan:
        report["ops"]=gx.planned_ops(err)
        if "running in stub mode" not in err or not trial["simulated"] or not report["ops"] or out:
            raise RuntimeError("Unconfirmed planner run")
        return report,None
    if trial.get("simulated") or "running in stub mode" in err or len(out)!=x.size*4:
        raise RuntimeError("Missing numerical output or simulated execution")
    if trace:
        report["ops"]=gx.planned_ops(err)
        report["profile"]=device_profile(err)
    result=np.frombuffer(out,"<f4").reshape(x.shape)
    if not np.isfinite(result).all():
        raise RuntimeError("Nonfinite output")
    if backend=="cpu":
        report.update(compare_output(result,stage_reference(x,blocks,width)))
    return report,result


def compare_output(values, expected):
    if expected.shape != values.shape or not np.isfinite(expected).all():
        raise ValueError("Invalid reference band")
    delta=values.astype(np.float64)-expected
    metrics={"max_abs_error":float(np.max(np.abs(delta))),"rmse":float(np.sqrt(np.mean(delta**2)))}
    if not np.isfinite(delta).all() or metrics["max_abs_error"]>=0.01:
        raise RuntimeError(f"Output failed the 0.01 peak-error smoke check: {metrics}")
    return metrics


def benchmark(raw, x, backend, fa, rounds, expected=None, **options):
    """Alternate graph order and keep per-round timing and validation data."""
    records = {"plain": [], "flash": []}
    for n in range(rounds):
        for mode in (("plain","flash") if n%2==0 else ("flash","plain")):
            result, output = run(raw,x,backend,mode,fa,**options)
            if expected is not None:
                result["comparison"]=compare_output(output,expected)
            records[mode].append(result)
    summary = {}
    for mode, group in records.items():
        if backend=="plan":
            summary[mode] = group[0]["ops"]
            continue
        summary[mode] = {kind:{key:statistics.median(d["trials"][0][kind][key] for d in group)
                              for key in ("median_us","p95_us")} for kind in ("resident","with_transfers")}
        if expected is not None:
            summary[mode]["reference_max_abs_error"]=max(d["comparison"]["max_abs_error"] for d in group)
        if backend=="cpu":
            summary[mode]["max_abs_error"] = max(d["max_abs_error"] for d in group)
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=gx.OUT,prefix=f"gguf_{backend}_",
                                     suffix=".json",delete=False) as f:
        json.dump({"backend":backend,"rows":len(x),"fa":fa,"rounds":rounds,
                   "summary":summary,"samples":records}, f, indent=2, allow_nan=False)
    print(json.dumps(summary,indent=2))
    print("Report",f.name)


def main():
    if "--full" in sys.argv[1:]:
        from scripts.gguf_full import main as full
        return full([s for s in sys.argv[1:] if s!="--full"])
    ap=argparse.ArgumentParser(description=__doc__,epilog="Use --full --help for complete A/B networks.")
    ap.add_argument("--export",action="store_true",help="Export the local stage once, with no inference")
    ap.add_argument("--model",type=Path)
    ap.add_argument("--stage",choices=("b00","encoder1"),default="b00")
    ap.add_argument("--width",type=int,default=64,help="Encoder crop width in pixels")
    ap.add_argument("--allocator",choices=("static","reuse"),default="reuse")
    ap.add_argument("--activation",choices=("sigmoid-mul","silu"),default="sigmoid-mul")
    ap.add_argument("--diagnostic",choices=("cpu","plan"),help="Explicit isolated diagnostic. Default execution requires HTP.")
    selection=ap.add_mutually_exclusive_group()
    selection.add_argument("--tune",action="store_true",help="Sweep checked graph and device configurations")
    selection.add_argument("--trace",action="store_true",help="One untimed verbose hardware submission")
    selection.add_argument("--benchmark",action="store_true",help="Compare explicit and flash graphs")
    ap.add_argument("--rounds",type=int,default=5)
    ap.add_argument("--rows",type=int,default=4096)
    ap.add_argument("--attention",choices=("flash","plain","batch"),default="flash")
    ap.add_argument("--fa",type=int,choices=(1,2),default=2,help="1 HVX, 2 prefer FP16 HMX")
    ap.add_argument("--mm",type=int,choices=(1,2),default=2,help="1 HVX, 2 prefer FP16 HMX")
    ap.add_argument("--hvx",type=int,choices=range(1,9),default=8)
    ap.add_argument("--fusion",type=int,choices=(0,1),default=1)
    ap.add_argument("--power",choices=gx.POWERS,default="burst")
    ap.add_argument("--input",type=Path,help="Window-packed little-endian FP32 input features")
    ap.add_argument("--reference",type=Path,help="Check results against a previously generated FP32 output band")
    ap.add_argument("--output",type=Path,help="New raw FP32 feature output file")
    args=ap.parse_args()
    model=ENCODER if args.stage=="encoder1" else MODEL
    args.model=args.model or model
    options=dict(stage=args.stage,width=args.width,allocator=args.allocator,activation=args.activation,
                 mm=args.mm,hvx=args.hvx,fusion=args.fusion,power=args.power,trace=args.trace)
    gx.OUT.mkdir(exist_ok=True,parents=True)
    if args.export:
        from scripts.run_universal_overlay import resolve_default_bundle
        if args.diagnostic or args.benchmark or args.tune or args.trace or args.input or args.output or args.reference or args.model!=model:
            ap.error("Use --export with just --stage")
        raw=export_block(resolve_default_bundle("unified_preseta"),args.stage)
        if not model.exists():
            with model.open("xb") as f:
                f.write(raw)
        elif model.read_bytes()!=raw:
            raise FileExistsError("Local export differs. Preserve or relocate the previous GGUF first.")
        print("Local model",model,len(raw),"bytes")
        return
    if args.rows%64 or not 64<=args.rows<=36864:
        ap.error("--rows must be a multiple of 64 between 64 and 36864")
    if args.stage=="encoder1" and (not 8<=args.width<=256 or args.width%8 or args.rows%(args.width*8) or args.rows//args.width>144):
        ap.error("Expected complete encoder windows up to 256x144")
    if args.allocator=="static" and args.rows>8192:
        ap.error("Use the reuse allocator above 8192 positions")
    if args.stage=="b00" and args.rows>8192:
        ap.error("Block 0 supports up to 8192 rows")
    if args.diagnostic=="plan" and args.output:
        ap.error("The scheduler produces no feature output")
    if not args.model.is_file():
        ap.error("Missing block model. Run --gguf --export first.")
    if args.model.stat().st_size>1024**2:
        ap.error("Wrong block model size")
    if args.input:
        if args.input.stat().st_size!=args.rows*32*4:
            ap.error("Incorrect feature band size")
        x=np.fromfile(args.input,"<f4").reshape(-1,32)
    else:
        x=np.random.default_rng(3108).uniform(-0.5,0.5,(args.rows,32)).astype("<f4")
    expected=None
    if args.reference:
        if args.diagnostic=="plan" or args.reference.stat().st_size!=args.rows*32*4:
            ap.error("--reference needs a numerical backend and a matching feature band")
        expected=np.fromfile(args.reference,"<f4").reshape(x.shape)
    backend=args.diagnostic or "hexagon"
    raw=args.model.read_bytes()
    if args.tune:
        if (args.allocator,args.activation,args.attention,args.fa,args.mm,args.hvx,args.fusion,args.power)!=(
                "reuse","sigmoid-mul","flash",2,2,8,1,"burst"):
            ap.error("--tune selects fixed profiles. Omit individual kernel overrides.")
        if args.output or args.rounds<1:
            ap.error("--tune needs positive rounds and no output tensor path")
        from scripts.gguf_tune import sweep
        sweep(sys.modules[__name__],raw,x,backend,args.stage,args.width,args.rounds,expected)
        return
    if args.benchmark:
        if args.output or args.rounds<1:
            ap.error("--benchmark needs positive rounds and no output tensor path")
        return benchmark(raw,x,backend,args.fa,1 if backend=="plan" else args.rounds,expected,**options)
    report,y=run(raw,x,backend,args.attention,args.fa,**options)
    if expected is not None:
        report["comparison"]=compare_output(y,expected)
    if args.output:
        with args.output.open("xb") as f:
            f.write(y.tobytes())
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    try:
        main()
    except (OSError,RuntimeError,ValueError,subprocess.SubprocessError) as exc:
        sys.exit(f"[GGUF] {exc}")
