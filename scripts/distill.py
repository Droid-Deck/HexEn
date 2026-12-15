"""Shared, developer-only experiment records for the strip and GGUF tuners."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
import platform
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def hashes(paths):
    result = {}
    for p in paths:
        with p.open("rb") as f:
            result[p.name] = hashlib.file_digest(f, "sha256").hexdigest()
    return result


def device():
    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    from nrprobe.dependency_check import _driver_store_root, _scan_registry_driver_class, GUID_COMPUTE_ACCEL_CLASS
    root = _driver_store_root()
    drivers = sorted([*root.glob("qcnspmcdm*/HTP/QnnHtpV81StubDrv.dll"),
                      *root.glob("qcnspmcdm*/libcdsprpc.dll")])
    versions = _scan_registry_driver_class(GUID_COMPUTE_ACCEL_CLASS, ("hexagon", "qualcomm"))
    return dict(cpu=cpu, os=platform.version(), drivers=[hashes([p]) for p in drivers],
                npu=sorted(d["version"] for d in versions))


class Store:
    """Atomic per-candidate checkpoints. Include fixtures and run settings in the key."""
    def __init__(self, root, common):
        self.root = Path(root)
        self.common = common

    def record(self, variant):
        spec = dict(self.common, variant=variant)
        key = identity(spec)
        path = self.root/key/"record.json"
        if path.exists():
            data = json.loads(path.read_bytes())
            if identity(data["spec"]) != key:
                raise ValueError("Cache identity mismatch")
            return data
        return dict(spec=spec, key=key, status="pending", rounds=[])

    def save(self, row):
        if identity(row["spec"]) != row["key"]:
            raise ValueError("Changed candidate identity")
        folder = self.root/row["key"]
        folder.mkdir(parents=True, exist_ok=True)
        row["updated"] = datetime.now(timezone.utc).isoformat()
        tmp = folder/"record.tmp"
        tmp.write_text(json.dumps(row, indent=2, allow_nan=False)+"\n", encoding="utf8")
        tmp.replace(folder/"record.json")

    def fail(self, row, exc):
        row.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        self.save(row)


class HostPeak:
    """Sample process peak working set. No dependency on psutil for ordinary users."""
    def __enter__(self):
        self.peak = None
        self.worker = None
        try:
            import psutil
        except ImportError:
            return self
        import threading
        self.stop = threading.Event()
        def sample():
            parent = psutil.Process()
            while not self.stop.wait(.25):
                try:
                    for child in parent.children():
                        if child.name().lower() in ("teacher_v35_unified_bench.exe","geniex_ggml_probe.exe"):
                            info = child.memory_info()
                            self.peak = max(self.peak or 0,getattr(info,"peak_wset",info.rss))
                except (OSError,psutil.Error):
                    continue
        self.worker = threading.Thread(target=sample,daemon=True)
        self.worker.start()
        return self

    def __exit__(self,*exc):
        if self.worker:
            self.stop.set()
            self.worker.join()


def compiler_key(source, exe):
    return identity([source, hashes([exe]+[ROOT/"scripts"/name for name in
                     ("npu_windows.py","npu_ffn.py","tune_npu_strips.py")])])


def build_trial(root, target, bundle, key, plan, exe, env):
    from scripts import tune_npu_strips as q
    cache = Store(root/target/"build",dict(backend="qnn", source=key, target=target))
    row = cache.record(plan)
    home = cache.root/row["key"]
    if row["status"] == "failed":
        raise RuntimeError(row["reason"])
    try:
        if row["status"]=="compiled":
            info = q.compile_trial(bundle,target,home/"ctx",key,plan,exe,env)
            info["compile_peak_bytes"] = row["info"].get("compile_peak_bytes")
        else:
            with HostPeak() as peak:
                info = q.compile_trial(bundle,target,home/"ctx",key,plan,exe,env)
            # With --jobs > 1 this includes the largest concurrent child.
            info["compile_peak_bytes"] = peak.peak
        row.update(status="compiled", info=info)
        cache.save(row)
        return home/"ctx",info
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        cache.fail(row,exc)
        raise

# Unknown quantities stay unknown. Supply measured rates in operations/s or bytes/s.
PROFILES = {v: dict(arch=v, vtcm=None, alignment=None, reserve=None, rates={})
            for v in ("v73","v75","v79","v81","v85")}
PROFILES["v81"].update(vtcm=8<<20, alignment=128, reserve=2<<20, hvx_threads=8,
                       hmx_tile=32, qnn=("W4A16","W8A8","W8A16"),
                       ggml=("F16","F32","Q8_0"), operators="check each node on device")


def estimate(nodes, tensors, profile, *, detail=False):
    """Logical export-order intervals and aligned storage, not observed DMA or fusion."""
    from math import prod
    from collections import Counter, defaultdict
    if not profile.get("alignment"):
        raise ValueError("Supply a device alignment before estimating storage")
    align = profile["alignment"]
    dims = [tuple(map(int,t[7:-1])) for t in tensors]
    size = [((prod(d)*int(t[2])+7)//8+align-1)//align*align for d,t in zip(dims,tensors)]
    consumers = defaultdict(list)
    for j,n in enumerate(nodes):
        for i in n["inputs"]:
            consumers[i].append(j)
    live = {i:-1 for i,t in enumerate(tensors) if t[1]=="1"}
    regions = defaultdict(Counter)
    peak, allocated, pool = sum(size[i] for i in live),0,Counter()
    intervals = []
    limit = None if profile["vtcm"] is None else profile["vtcm"]-profile["reserve"]
    for j,n in enumerate(nodes):
        inputs, outputs, kind = n["inputs"],n["outputs"],n["type"]
        if any(i not in live and tensors[i][1]!="3" for i in inputs):
            raise ValueError("Unbound input in "+n["name"])
        region = regions[n["name"].split("_")[0]]
        read = sum(size[i] for i in inputs)
        write = sum(size[i] for i in outputs)
        weights = sum(size[i] for i in inputs if tensors[i][1]=="3")
        if kind == "StridedSlice":
            read = write
        gather = kind in ("Transpose","StridedSlice","Concat","Pad","Gather","Convert")
        view = kind == "Reshape"
        hmx = kind in ("Conv2d","MatMul")
        k = dims[inputs[0]][-1]
        work = sum(prod(dims[i]) for i in outputs)
        # Softmax and normalization costs are operation proxies only.
        ops = work*(2*k if hmx else {"Softmax":5,"L2Norm":4,"Sigmoid":4,"Gelu":6}.get(kind,1))
        scratch = profile.get("scratch",0)
        working = 2*(read+write-weights)+weights+scratch
        region.update(dispatches=1, read=0 if view else read, write=0 if view else write,
                      layout=read+write if gather else 0, aliasable=write if view else 0,
                      materialized=0 if view else write, static_read=weights,
                      halo=max(0,write-read) if kind=="Pad" else 0,
                      hmx=ops if hmx else 0, hvx=0 if hmx or view or gather else ops,
                      aligned_hmx=ops if hmx and k%profile.get("hmx_tile",32)==0 else 0,
                      risk_ops=int(limit is not None and working>limit))
        region["double_buffer_peak"] = max(region["double_buffer_peak"],working)
        for i in outputs:
            if i in live:
                raise ValueError("Duplicate producer")
            live[i] = j
            if pool[size[i]]:
                pool[size[i]] -= 1
            else:
                allocated += size[i]
        current = sum(size[i] for i in live)
        peak = max(peak,current)
        region["live_peak"] = max(region["live_peak"],current)
        for i in set(inputs):
            if i in live and consumers[i][-1]==j:
                begin = live.pop(i)
                if begin>=0:
                    pool[size[i]] += 1
                if detail:
                    intervals.append(dict(name=tensors[i][0],shape=dims[i],bytes=size[i],
                                          producer=begin,consumers=consumers[i],last=j))
    if any(tensors[i][1]!="2" for i in live):
        raise ValueError("Unexpected live intermediate")
    if detail:
        intervals.extend(dict(name=tensors[i][0],shape=dims[i],bytes=size[i],producer=start,
                              consumers=[],last=len(nodes)) for i,start in live.items())
    total = sum(regions.values(),Counter())
    traffic = total["read"]+total["write"]
    unique = sum(size[i] for i in consumers if tensors[i][1]=="3")
    rates = profile.get("rates",{})
    bound = None
    if all(rates.get(k,0)>0 for k in ("hmx","hvx","ddr")):
        bound = 1000*max(total["hmx"]/rates["hmx"],total["hvx"]/rates["hvx"],traffic/rates["ddr"])
    return dict(peak=peak, pool_bytes=allocated, static_bytes=unique,
                weight_reuse=total["static_read"]/max(1,unique),traffic=traffic,
                layout=total["layout"], risk_ops=total["risk_ops"],dispatches=len(nodes),
                intensity=(total["hmx"]+total["hvx"])/max(1,traffic), bound_ms=bound,
                regions=regions,intervals=intervals)

def beam(records, width):
    """Prefer measured latency while retaining distinct layouts, even missed gates."""
    ranked = sorted((r for r in records if r.get("median_ms") and r.get("exact")),
                    key=lambda r:r["median_ms"])
    selected, seen = [], set()
    for r in ranked:
        layout = identity(r["spec"]["variant"].get("windows",{}))
        if layout not in seen:
            selected.append(r)
            seen.add(layout)
    return (selected+[r for r in ranked if r not in selected])[:width]


def qnn_seeds(decoder):
    return [{"windows":{"b00":mode,decoder:mode}} for mode in ("field","strip")]


def neighbors(seed, decoder, heights, width):
    """Coordinates and pair interactions around a measured point."""
    for block in ("b00",decoder):
        if block in seed.get("windows",{}):
            yield dict(seed,windows={block:seed["windows"][block]})
        if not seed:
            continue  # already covered in the original strip-only sweep
        for step in (heights[block]-1, heights[block]+1, 384//(width//8+(block!="b00"))):
            if step>0 and step != heights[block] and step*(width//8+(block!="b00"))<=384:
                yield dict(seed,**{block:step})
    if decoder=="b30":
        for rows in (16,24,32):
            yield dict(seed,ffn=dict(tiles={decoder:rows},merge=True))
        yield dict(seed,ffn=dict(early_skip=True))
    else:
        yield dict(seed,ffn=dict(tiles={"b00":16}))


def shortlist(plans, seen, src, profile, count):
    from scripts import tune_npu_strips as q
    from copy import deepcopy
    nodes,tensors = q.load_graph(src)
    checked = set(seen)
    scores = []
    for plan in plans:
        key = identity(plan)
        if key in checked:
            continue
        checked.add(key)
        n,t = deepcopy(nodes), deepcopy(tensors)
        q.apply_plan(n,t,plan,src)
        stats = estimate(n,t,profile)
        cost = stats["traffic"]+stats["risk_ops"]*profile["alignment"]*4096+len(n)*16384
        scores.append((cost,key,plan))
    return [item[2] for item in sorted(scores)[:count]]


def evidence(base, row):
    """Summarize paired latency changes independently of the existing gates."""
    from statistics import median
    from math import comb
    def latency(r):
        return r["median_ms"] if "median_ms" in r else r["timing"]["median"]
    diffs = [100*(1-latency(b)/latency(a)) for a,b in zip(base,row,strict=True)]
    center = median(diffs)
    wins = sum(x>0 for x in diffs)
    n = len(diffs)
    return dict(pairs=n,wins=wins,median_pct=center,min_pct=min(diffs),
                mad_pct=median(abs(x-center) for x in diffs),
                sign_tail=sum(comb(n,i) for i in range(wins,n+1))/2**n)


def paired(store, rows, count, run, rank):
    """One checkpoint per arm. Restore a partial reversed round without redoing work."""
    from scripts.tune_npu_strips import order
    for i in range(count):
        for name in order(list(rows),i):
            row = rows[name]
            if len(row["rounds"]) > i or row["status"]=="failed":
                continue
            try:
                row["rounds"].append(run(name,i))
            except (RuntimeError, OSError, subprocess.SubprocessError, ValueError) as exc:
                if name=="stock" or isinstance(exc,PermissionError):
                    raise
                store.fail(row,exc)
                continue
            store.save(row)
    valid = {k:r for k,r in rows.items() if r["status"]!="failed"}
    pick = rank(valid)
    for name,row in valid.items():
        if name!="stock" and row.get("median_ms") is not None:
            row["paired"] = evidence(valid["stock"]["rounds"],row["rounds"])
        row["status"] = "control" if name=="stock" else "rejected" if row.get("rejected") else "screened"
        store.save(row)
    return pick


def qnn_round(args,target,bundle,info,key,plans,exe,env,common):
    from scripts import tune_npu_strips as q
    from scripts.benchmark_sustained_session import TelemetrySampler, sample_system_telemetry_once
    import tempfile
    from concurrent.futures import ThreadPoolExecutor
    group = dict(common, cohort=plans)
    store = Store(args.output/target/"runs",group)
    rows = {"stock":store.record({}), **{identity(p)[:12]:store.record(p) for p in plans}}
    if all(r["status"]!="pending" for r in rows.values()):
        for label,row in rows.items():
            if row["status"]=="failed":
                continue
            plan = row["spec"]["variant"]
            cache = Store(args.output/target/"build",dict(backend="qnn",source=key,target=target))
            home = cache.root/cache.record(plan)["key"]/"ctx"
            q.require(q.read(home/"receipt.json")==q.receipt(home,key,plan),
                      "Changed compilation, refusing to reuse timings")
        return rows
    paths = {}
    def compile_one(label):
        row = rows[label]
        if row["status"]=="failed":
            return
        plan = row["spec"]["variant"]
        try:
            path,stats = build_trial(args.output,target,bundle,key,plan,exe,env)
            src = path/"graph" if plan else bundle/"graphs"/info["name"]
            stats["cost"] = estimate(*q.load_graph(src),common["profile"])
            paths[label] = path
            row.update(stats)
            store.save(row)
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
            if label=="stock":
                raise
            store.fail(row,exc)
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(compile_one,rows))
    with tempfile.TemporaryDirectory(dir=store.root) as tmp:
        folder = Path(tmp)
        inputs = []
        for j,b in enumerate(q.features(bundle,info,args.frames_list)):
            path = folder/f"{j}.in"
            path.write_bytes(b)
            inputs.append(path)
        expected = q.infer(exe,env,bundle,info,inputs,folder/"installed")
        for name,row in rows.items():
            if name not in paths:
                continue
            try:
                actual = q.infer(exe,env,paths[name],info,inputs,folder/name)
                row.update(exact=actual==expected, installed=expected, output=actual)
                if not row["exact"]:
                    row.update(status="pending" if args.time_rejected else "rejected",
                               rejected=["raw output mismatch"],track="approximate")
                    from scripts.distill_quality import raw_errors
                    row["error"] = raw_errors(folder/"installed",folder/name,len(inputs),info)
                    if name=="stock":
                        raise RuntimeError("Control differs from installed output")
                store.save(row)
            except (RuntimeError,ValueError,OSError,subprocess.SubprocessError) as exc:
                if name=="stock":
                    raise
                store.fail(row,exc)
    active = {k:r for k,r in rows.items() if "exact" in r and (r["exact"] or args.time_rejected) and r["status"]!="failed"}
    available = sample_system_telemetry_once().get("power_mw",{})
    sampler = TelemetrySampler() if any(k in available for k in ("NPU","SOC")) else None
    def timed(label,i):
        with HostPeak() as peak:
            sample = q.measure(exe,env,paths[label],info["name"],args.runs,i,sampler)
        sample["host_peak_bytes"] = peak.peak
        return sample
    try:
        if sampler:
            sampler.start()
            sampler.wait_for_first_sample()
        paired(store,active,args.rounds,timed,q.rank)
    finally:
        if sampler:
            sampler.stop()
    return rows


def qnn_search(args,target):
    from scripts import tune_npu_strips as q
    from scripts.convert_dlss5_weights import ensure_unified_compiler
    from nrprobe.dependency_check import resolve_runtime_sdk,sdk_htp_environment
    _,width,decoder = q.TARGETS[target]
    bundle = ROOT/f"models/dlss5_preset{target[0]}_unified"
    info = q.graph_info(bundle,target)
    lib = resolve_runtime_sdk(bundle_dir=bundle)[0]
    exe = ensure_unified_compiler(lib)
    env = sdk_htp_environment(lib)
    key = compiler_key(q.source_key(bundle,info,lib),exe)
    fixtures = []
    if args.frames_list:
        fixtures = [q.digest(args.frames_list.parent/line.strip()) for line in
                    args.frames_list.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    common = dict(backend="qnn",target=target, passes=1,source=key,device=device(),
                  profile=PROFILES["v81"],runtime=lib.parents[1].name,fixtures=fixtures,
                  evaluator=hashes([Path(__file__),Path(__file__).with_name("distill_quality.py")]),
                  runs=args.runs,rounds=args.rounds,time_rejected=args.time_rejected,
                  schedule=info.get("schedule"),precision="installed",track="exact")
    seeds = qnn_seeds(decoder)
    if args.seed:
        seeds = q.read(args.seed)
    def canonical(plan):
        # Strip heights are absolute. An installed height is an identity rewrite.
        return {k:v for k,v in plan.items() if
                (k not in info["strips"] or q.partition(sum(info["strips"][k]),v)!=info["strips"][k])
                and (k not in ("windows","ffn") or v)}
    seeds = [canonical(p) for p in seeds]
    seeds = list({identity(p):p for p in seeds if p}.values())
    plans = seeds[:min(args.budget,args.batch)]
    seen = {identity({})}
    history = []
    while plans:
        rows = qnn_round(args,target,bundle,info,key,plans,exe,env,common)
        for label,row in rows.items():
            print(target,row["spec"]["variant"],row["status"],row.get("median_ms"),
                  row.get("p95_ms"),row.get("spill_bytes"),row.get("rejected",row.get("reason")),flush=True)
            if args.verify_render and row["status"]=="screened":
                verify_screened(args,bundle,info,key,env,target,label,row,rows,common,plans)
            history.append(row)
        seen.update(map(identity,plans))
        left = args.budget-len(seen)+1
        if left<=0:
            break
        candidates = [p for p in seeds if identity(p) not in seen]
        # Isolate the unshifted path when a combined rewrite failed exactness.
        for row in rows.values():
            variant = row["spec"]["variant"]
            layouts = variant.get("windows",{})
            if row.get("exact") is False and len(layouts)>1 and "b00" in layouts:
                candidates.append({"windows":{"b00":layouts["b00"]}})
        for r in beam(history,args.beam):
            p = r["spec"]["variant"]
            heights = {k:max(v) for k,v in r["rows"].items()}
            candidates.extend(neighbors(p,decoder,heights,width))
        pending = [canonical(p) for p in candidates]
        pending = [p for p in pending if identity(p) not in seen]
        isolated = [p for p in pending if list(p.get("windows",{}))==["b00"] and len(p)==1]
        priority = list({identity(p):p for p in isolated}.values())[:min(left,args.batch)]
        remaining = min(left,args.batch)-len(priority)
        plans = priority + (shortlist(pending,seen.union(map(identity,priority)),bundle/"graphs"/info["name"],
                                      common["profile"],remaining) if remaining else [])
    return history

def verify_screened(args,bundle,info,key,env,target,label,row,rows,common,plans):
    """Use the existing single-graph gate. Keep unverified manifests out of the cache."""
    from scripts import tune_npu_strips as q
    build = Store(args.output/target/"build",dict(backend="qnn",source=key,target=target))
    home = build.root/build.record(row["spec"]["variant"])["key"]/"ctx"
    store = Store(args.output/target/"runs",dict(common,cohort=plans))
    if row.get("render",{}).get("exact"):
        return
    manifest = home/"unified_manifest.json"
    existed = manifest.exists()
    report = dict(timing_pick=label,complete=True,trials=rows,graph=info["name"])
    q.stage_winner(bundle,home,report)
    digest = q.digest(manifest)
    try:
        result = q.verify_rendered_winner(bundle,home,args.frames_list,env)
        row["render"] = result
        if not result["exact"]:
            row["status"] = "rejected"
            row["rejected"].append("render mismatch")
        else:
            print("Isolated trial passed rendering",home,flush=True)
        store.save(row)
    finally:
        if not existed and not row.get("render",{}).get("exact") and q.digest(manifest)==digest:
            manifest.unlink()


def ggml_plans():
    from scripts.gguf_autotune import CANDIDATES
    for label in ("HMX heads","Bias + softmax"):
        mode,fa = CANDIDATES[label]
        yield dict(attention=mode,fa=fa)
    for mode in ("direct","group","scale","strided","pack","half"):
        yield dict(attention=mode,fa=2)
    yield dict(attention="direct",fa=3)
    for mode in ("combined","selective"):
        yield dict(attention=mode,fa=2)


def ggml_search(args,target):
    from scripts import gguf_autotune as gg
    import numpy as np
    gx = gg.gx
    p,w = target[0],int(target[1:])
    name = f"full-{p}-{w}"
    gx.check_runtime(gx.RUNTIME,htp_only=True)
    files = [gx.OUT/(name+s) for s in (".gguf",".json","-input.f32","-qnn.f32")]
    files += [gx.build(),Path(__file__),Path(gg.full.__file__),Path(gg.__file__),Path(gx.__file__)]
    plans = list(ggml_plans())
    if args.seed:
        plans = json.loads(args.seed.read_bytes())
    plans = list({identity(v):v for v in plans if v!={"attention":"batch","fa":2}}.values())[:args.budget]
    if any(set(v)!={"attention","fa"} for v in plans):
        raise ValueError("GGML seeds require attention and fa only")
    store = Store(args.output/target/"ggml",dict(backend="hexagon",target=target,
                  profile=PROFILES["v81"],device=device(),passes=1,version=gx.VERSION,revision=gx.REV,
                  binaries=gx.FILES,files=hashes(files),runs=args.runs,rounds=args.rounds,
                  cohort=plans,lower=0,track="experimental"))
    rows = {"stock":store.record(dict(attention="batch",fa=2))}
    rows.update({plan["attention"]+str(plan["fa"]):store.record(plan) for plan in plans})
    if all(row["status"]!="pending" for row in rows.values()):
        return rows
    reference = store.root/rows["stock"]["key"]/"control.f32"
    def run(label,index):
        variant = rows[label]["spec"]["variant"]
        outputs = {}
        with HostPeak() as peak:
            report = gg.full.benchmark(p,w,"hexagon",args.runs,outputs=outputs,**variant)
        y = outputs[0]
        arm = report["trials"][0]
        if label=="stock" and index==0:
            reference.parent.mkdir(exist_ok=True,parents=True)
            y.tofile(reference)
            rows[label]["sha256"] = gx.sha(reference)
        if gx.sha(reference)!=rows["stock"]["sha256"]:
            raise ValueError("Changed reference output")
        ref = np.fromfile(reference,"<f4").reshape(-1,4)
        err = gg.full.compare(y,ref)
        err["p99_abs"] = np.percentile(np.abs(y-ref),99,axis=0).tolist()
        err["bit_exact"] = y.tobytes()==ref.tobytes()
        rows[label]["geometry"] = arm["geometry"]
        print(target,label,index,arm["resident_ms"],err["max_abs"],flush=True)
        return dict(timing=arm["resident_ms"],host_peak_bytes=peak.peak,error=err,qnn=report["vs_qnn"],
                    **{k:arm[k] for k in ("input_ms","output_ms","setup_ms","nodes","intermediate_bytes","persistent_bytes")})

    def rank(active):
        from statistics import median
        control = active["stock"]["rounds"]
        for label,row in active.items():
            samples = row["rounds"]
            row["median_ms"] = median(r["timing"]["median"] for r in samples)
            row["p95_ms"] = median(r["timing"]["p95"] for r in samples)
            row["exact"] = all(r["error"]["bit_exact"] for r in samples)
            row["rejected"] = reasons = []
            if max(r["error"]["max_abs"] for r in samples)>=gg.PEAK_LIMIT:
                reasons.append("peak error")
            if label=="stock":
                continue
            wins = sum(a["timing"]["median"]<b["timing"]["median"] for a,b in zip(samples,control))
            if wins*4<len(samples)*3 or row["median_ms"]>0.99*active["stock"]["median_ms"]:
                reasons.append("no consistent 1% gain")
            if row["p95_ms"]>active["stock"]["p95_ms"]:
                reasons.append("higher p95")
    paired(store,rows,args.rounds,run,rank)
    for label,row in rows.items():
        print(target,label,row["status"],row.get("median_ms"),row.get("rejected",row.get("reason")),flush=True)
    return rows


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("backend",choices=("qnn","ggml"))
    ap.add_argument("--target",nargs="+",default=["b512","b640","a512"])
    ap.add_argument("--budget",type=int,default=3,help="Challengers per target")
    ap.add_argument("--batch",type=int,default=2,help="QNN candidates per alternating group")
    ap.add_argument("--jobs",type=int,default=1)
    ap.add_argument("--beam",type=int,default=2)
    ap.add_argument("--rounds",type=int,default=4)
    ap.add_argument("--runs",type=int)
    ap.add_argument("--seed",type=Path,help="JSON list of backend plans, without measurements")
    ap.add_argument("--frames-list",type=Path)
    ap.add_argument("--verify-render",action="store_true",help="Render exact QNN timing picks in isolation")
    ap.add_argument("--time-rejected",action="store_true",help="Also time approximate QNN results, always reject")
    ap.add_argument("--output",type=Path,default=ROOT/"results/distill")
    args = ap.parse_args(argv)
    if args.runs is None:
        args.runs = 48 if args.backend=="qnn" else 6
    if min(args.batch,args.budget,args.jobs,args.beam,args.runs)<1 or args.rounds<2 or args.rounds%2:
        ap.error("Use positive budgets and an even number of alternating rounds")
    if args.verify_render and (args.backend!="qnn" or not args.frames_list):
        ap.error("--verify-render requires QNN and --frames-list")
    args.output = args.output.resolve()
    if args.output.is_relative_to(ROOT/"models"):
        ap.error("Keep experiments outside installed models")
    from scripts.gguf_autotune import lock_run
    args.output.mkdir(parents=True,exist_ok=True)
    with lock_run(args.output) as locked:
        if not locked:
            ap.error("Another search is already using this output")
        dispatch(args,ap)


def dispatch(args,ap):
    for target in dict.fromkeys(args.target):
        if args.backend=="qnn":
            if target not in ("b512","b640","a512","b384","b448","a640"):
                ap.error("Unsupported QNN target")
            qnn_search(args,target)
        else:
            if target not in {p+str(w) for p in "ab" for w in (320,384,448,512,640)}:
                ap.error("Unsupported GGUF grid")
            ggml_search(args,target)


if __name__=="__main__":
    main()
