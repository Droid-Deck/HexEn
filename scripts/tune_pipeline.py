"""Calibrate HexEn with actual Sync/Async delivery, fidelity and power measurements."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import itertools
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "results" / "pipeline"
FIRST = ("first", "balanced", "dense")
BOTH = ("both", "mixed", "fast")


@dataclass(frozen=True)
class Arm:
    preset: str
    mode: str
    pair: str = "off"
    center: int = 60
    threads: int = 8
    motion: bool = False
    cap: int = 0
    deadline: int = 0

    def label(self):
        opts = [self.preset, self.mode, self.pair]
        if self.pair != "off":
            opts.append(str(self.center))
        if self.motion:
            opts.append("local")
        if self.cap:
            opts.append(f"cap{self.cap}")
        if self.deadline:
            opts.append(f"deadline{self.deadline}")
        return "-".join(opts + [f"{self.threads}t"])


def candidates(manifest, args):
    """Filter unsupported grid and execution combinations before loading QNN."""
    presets = {p["id"]: p for p in manifest["presets"] if not p.get("tile_ref")}
    graphs = {g["name"]: g["valid"] for g in manifest["graphs"]}
    singles = [graphs[p["pass1"]] for p in presets.values() if not p["is_2x"]]

    def leg(graph, steps, dense=False):
        w, h = graphs[graph]
        for step in range(steps):
            small = [(x,y) for x,y in singles if x < w and y < h]
            if not small:
                return False
            x,y = max(small, key=lambda g: g[0]*g[1])
            if dense and (step or x*5 < w*4 or y*5 < h*4):
                a,b = graphs[graph]
                return 4*x >= 3*a and 4*y >= 3*b
            if x*5 < w*4 or y*5 < h*4:
                return False
            w,h = x,y
        return True

    for pid in args.presets:
        if pid not in presets:
            raise ValueError(f"Missing real-time preset: {pid}")
        p = presets[pid]
        for mode in (["sync", "async"] if args.mode == "both" else [args.mode]):
            sync = mode == "sync"
            for pair in args.strategies:
                if pair != "off":
                    if p["is_2x"] == (pair == "single") or (not sync and pair not in FIRST):
                        continue
                    if not leg(p["pass1"], 1 if pair in ("single", "first", "both") else 2, pair == "dense"):
                        continue
                    if pair in BOTH and not leg(p["pass2"], 2 if pair == "fast" else 1):
                        continue
                for center,threads,motion,cap,deadline in itertools.product(
                        [60] if pair=="off" else args.centers, args.threads,
                        [False] if sync else {"on":[True],"off":[False],"both":[False,True]}[args.motion],
                        [0] if sync else args.caps, args.deadlines if sync else [0]):
                    if pair=="dense" and center>65:
                        continue
                    yield Arm(pid,mode,pair,center,threads,motion,cap,deadline)


def synthetic(folder, seed, stress):
    """An independently moving foreground, shadows, thin edges and a reversing pan."""
    import numpy as np
    rng = np.random.default_rng(seed)

    def texture(h, w):
        a = np.empty((h,w,4), np.uint8)
        a[:,:,:3] = 0
        a[:,:,3] = 255
        for k,level in ([(96,84),(24,84),(8,84)] if stress else [(192,145),(64,72),(12,34)]):
            tile = rng.integers(0,level,(h//k+1,w//k+1,3),dtype=np.uint8)
            a[:,:,:3] += tile.repeat(k,0).repeat(k,1)[:h,:w]
        if not stress:
            for axis in (0, 1):
                for shift in (1, 2, 4, 8):
                    a[:] = (a.astype(np.uint16) + np.roll(a, shift, axis)) // 2
        return a

    back = texture(1800,3200)
    back[840:1350,::39,:3] = 235
    back[:720,:,:3] //= 2
    obj = texture(612,712)
    files = []
    for i in range(24):
        x = (6 if stress else 3)*i
        frame = back[:,x:x+2880].copy()
        left = 935+x if seed%2 else 1130+x//2
        frame[535:1147,left:left+712] = obj
        f = folder/f"frame{i}.bgra"
        frame.tofile(f)
        files.append(f)
    return files + files[-2:0:-1]


def prepare(folder, args, launch):
    import numpy as np
    if args.frames_list:
        base = args.frames_list.resolve()
        frames = [(base.parent/line.strip()).resolve() for line in
                  base.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    else:
        frames = synthetic(folder,args.seed,args.stress)
    if not 2 <= len(frames) <= 96 or any(p.stat().st_size != 2880*1800*4 for p in frames):
        raise ValueError("Supply 2 to 96 raw 2880x1800 BGRA frames")
    listing = folder/"frames.txt"
    listing.write_text("\n".join(map(str,frames)),encoding="utf8")
    outputs = {p:folder/f"out{i}.bgra" for i,p in enumerate(dict.fromkeys(frames))}
    spec = folder/"reference.json"
    spec.write_text(json.dumps({"jobs":[dict(preset=args.reference,boost=args.boost,
        native_mode=args.native,temporal=0,frames=[dict(in_bgra=str(p),out_bgra=str(q))
                                                 for p,q in outputs.items()])]}),encoding="utf8")
    launch(["--render-batch",spec,"--threads","8"])
    pixels = {}
    for src,f in outputs.items():
        pixels[src] = np.fromfile(f,dtype=np.uint8).reshape(1800,2880,4)[10::20,10::20,:3].tobytes()
        f.unlink()
    reference = folder/"reference.bgra"
    reference.write_bytes(b"".join(pixels[p] for p in frames))
    return listing,reference


def measure(arm, args, listing, reference, launch, sampler):
    from scripts.benchmark_sustained_session import correction_energy
    report = listing.parent/"session.json"
    cmd = ["--bench-sustained-replay",listing,"--replay-reference",reference,
           "--preset",arm.preset,"--threads",str(arm.threads),"--"+arm.mode,
           "--native" if args.native else "--fast","--boost",str(args.boost),
           "--session-log",report,"--session-seconds",str(args.seconds),
           "--warmup-seconds",str(args.warmup),"--replay-hz",str(args.hz),"--no-synth-pan",
           "--replay-foveation",arm.pair,"--replay-center",str(arm.center),
           "--max-npu-hz",str(arm.cap),"--local-motion" if arm.motion else "--no-local-motion"]
    if args.pan_recovery:
        cmd.append("--replay-pan-recovery")
    if args.reproject:
        cmd.append("--temporal-reprojection")
    cmd += ["--npu-deadline-hz",str(arm.deadline)] if arm.deadline else ["--no-npu-deadline"]
    launch(cmd)
    data = json.loads(report.read_bytes())
    report.unlink()
    cfg,metrics = data["config"],data["overall"]
    if (cfg["preset"] != arm.preset or cfg["sync_mode"] != (arm.mode=="sync")
            or not math.isclose(cfg["boost"],args.boost,abs_tol=1e-6)
            or cfg["foveation"]["pair"]!=("off" if arm.pair=="single" else arm.pair)
            or cfg["local_motion"]!=arm.motion or cfg["npu_deadline_hz"]!=arm.deadline
            or bool(cfg["foveated_preset"]) != (arm.pair!="off")
            or cfg["max_npu_hz"]!=arm.cap or cfg["temporal_reprojection"]!=args.reproject
            or cfg["native_mode"]!=args.native or cfg["foveation"]["width"]!=arm.center
            or data["fidelity"]["samples"]!=metrics["overlay_presents_ok"]):
        raise ValueError("Replay settings or sample counts differed from request")
    if bool((data.get("async_handoff") or {}).get("pan_recovery")) != args.pan_recovery:
        raise ValueError("Replay pan recovery setting changed")
    rails = correction_energy(data,sampler.snapshot_samples())["rails"]
    ac = (data.get("power_source") or {}).get("ac_line_status", 255)
    if any(r.get("ac") is not None and r["ac"] != ac for r in rails.values()):
        raise ValueError("Power source changed during measurement")
    return dict(arm=asdict(arm), key=data["pipeline_key"], work=cfg["foveated_preset"] or arm.preset,
                ac=ac, rejection_counts=data["live_stages_ms"]["rejections"],
                fps=metrics["game_fps_avg"],fresh=metrics["fresh_corrections_per_s"],
                age=metrics["correction_age_p95_ms"],qnn=metrics["qnn_ms_med"],
                reject=metrics["suppressed_edits"]/metrics["overlay_presents_ok"],
                cpu=data["process_cpu"]["ms_per_fresh_effect"],rails=rails,**data["fidelity"])


def summarize(runs, args):
    """Only rank comparable power measurements. No missing value becomes a zero."""
    groups = {}
    for run in runs:
        groups.setdefault(Arm(**run["arm"]),[]).append(run)
    if len({(r["key"],r["ac"]) for r in runs})!=1:
        raise ValueError("Model, runtime or AC state changed during calibration")
    def comparable(rail):
        src = {(r["rails"].get(rail) or {}).get("source") for r in runs}
        return len(src)==1 and None not in src
    rail = next((k for k in (["SOC","NPU"] if args.rail=="auto" else [args.rail]) if comparable(k)),None)
    rows = []
    for arm,group in groups.items():
        keys = ["fps","age","fresh","reject","qnn","center","rim","temporal","cpu"]
        if any(not r["fresh"] or not r["cpu"] or not r["age"] for r in group):
            continue
        if not all(math.isfinite(r[k]) and r[k] >= 0 for r in group for k in keys):
            raise ValueError("Invalid measurements")
        row = {k: statistics.median(r[k] for r in group) for k in keys}
        row.update(arm=asdict(arm),work=group[0]["work"],rounds=len(group),rail=rail,
                   mj=statistics.median(r["rails"][rail]["gross_mj_per_fresh"] for r in group) if rail else None)
        # A fixed error region prevents a smaller protected area from gaming the metric.
        row["error"] = .50*row["center"] + .25*row["rim"] + .25*row["temporal"]
        row["eligible"] = all(r["age"]<=args.max_age and r["fresh"]>=args.min_fresh
                              and r["reject"]<=args.max_reject and r["fps"]>=args.min_fps for r in group)
        rows.append(row)
    good = [r for r in rows if r["eligible"]]
    if good:
        limit = min(r["error"] for r in good)+args.tolerance
        for r in rows:
            r["eligible"] &= r["error"]<=limit
        good = [r for r in rows if r["eligible"]]
    for r in rows:
        def relative(k):
            return r[k]/max(.001,min(x[k] for x in good))
        r["score"]=None
        if r["eligible"]:
            r["score"] = (.40*relative("error") + .20*relative("age") + .10*relative("cpu")
                          + .10*max(x["fresh"] for x in good)/r["fresh"]
                          + (.20*relative("mj") if rail else 0))
    return sorted(rows,key=lambda r:(not r["eligible"],r["score"] or 0,r["error"]))


def tiered_rows(runs, args):
    """Rank the primary target first. A stricter age tier gets its own fidelity gate."""
    rows = summarize(runs, args)
    if not rows or not rows[0]["eligible"]:
        return rows
    selected = {Arm(**r["arm"]) for r in rows if r["eligible"]}
    for budget in args.fallback_age:
        tier = summarize(runs, argparse.Namespace(**{**vars(args), "max_age": budget}))
        for row in tier:
            arm = Arm(**row["arm"])
            if row["eligible"] and arm not in selected:
                row["fallback_age"] = budget
                rows.append(row)
                selected.add(arm)
    return ([r for r in rows if r["eligible"]] +
            [r for r in rows if Arm(**r["arm"]) not in selected])


def install(report, home=HOME):
    """Install only measured choices. Manual preferences stay separate."""
    key, ac, settings = report["key"], report["ac"], report["settings"]
    if not (isinstance(key,str) and key.isascii() and key.isdigit() and len(key)<=20 and ac in (0,1)):
        raise ValueError("Missing calibration identity or power source")
    if settings.get("pan_recovery"):
        raise ValueError("Pan recovery is a replay experiment and cannot be installed")
    if settings["seconds"] < 6 or settings["rounds"] < 2:
        raise ValueError("Installation requires at least two rounds of six seconds or longer")
    rows = []
    for row in report["rows"]:
        if row["eligible"] and row["rounds"] == settings["rounds"]:
            if not row["rail"]:
                raise ValueError("No common power rail. Repeat with longer sampling windows")
            rows.append(dict(asdict(Arm(**row["arm"])), age=row["age"]))
    if not 1 <= len(rows) <= 256:
        raise ValueError("Installation requires 1 to 256 qualified configurations")
    profile = dict(version=1, key=key, ac=ac, rows=rows,
                   **{k:settings[k] for k in ("boost","native","reproject","max_age","max_reject","hz")})
    home.mkdir(parents=True, exist_ok=True)
    destination = home/f"{key}.json"
    with tempfile.TemporaryDirectory(dir=home) as tmp:
        draft = Path(tmp)/"profile"
        draft.write_text(json.dumps(profile, indent=2, allow_nan=False),encoding="utf8")
        if destination.exists():
            backup = Path(tmp)/"backup"
            backup.write_bytes(destination.read_bytes())
            backup.replace(destination.with_suffix(".json.bak"))
        draft.replace(destination)
    print(f"Installed {destination.name}. Restart HexEn and enable Auto in Tools.")


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle",type=Path,default=ROOT/"models/dlss5_presetb_unified")
    p.add_argument("--reference",default="2x_512")
    p.add_argument("--presets",nargs="+",default=["2x_384_512","2x_512"])
    p.add_argument("--mode",choices=["sync","async","both"],default="async")
    p.add_argument("--strategies",nargs="+",choices=["off","single",*FIRST,*BOTH],default=["off","balanced"])
    p.add_argument("--centers",nargs="+",type=int,default=[60])
    p.add_argument("--threads",nargs="+",type=int,default=[8])
    p.add_argument("--motion",choices=["on","off","both"],default="on")
    p.add_argument("--caps",nargs="+",type=int,default=[0])
    p.add_argument("--deadlines",nargs="+",type=int,default=[60])
    p.add_argument("--hz",type=int,default=120)
    p.add_argument("--boost",type=float,default=1.)
    p.add_argument("--native",action="store_true")
    p.add_argument("--reproject",action="store_true")
    p.add_argument("--frames-list",type=Path)
    p.add_argument("--pan-recovery", action="store_true", help="Replay-only pan verification experiment with Local motion")
    p.add_argument("--stress",action="store_true",help="Pan over hard random edges to exercise cut rejection")
    p.add_argument("--seed",type=int,default=25)
    p.add_argument("--rounds",type=int,default=2)
    p.add_argument("--seconds",type=int,default=11)
    p.add_argument("--warmup",type=int,default=2)
    p.add_argument("--max-age",type=float,default=65.)
    p.add_argument("--fallback-age", type=float, nargs="+", default=[],
                   help="Optional descending p95 age budgets. Rank lower fidelity tiers separately.")
    p.add_argument("--min-fresh",type=float,default=30.)
    p.add_argument("--min-fps",type=float)
    p.add_argument("--max-reject",type=float,default=.05)
    p.add_argument("--tolerance",type=float,default=.25)
    p.add_argument("--rail",choices=["auto","NPU","SOC"],default="auto")
    action = p.add_mutually_exclusive_group()
    action.add_argument("--install",action="store_true",help="Use qualified measurements in Auto after restarting")
    action.add_argument("--install-report",type=Path,help="Install a previously validated report.json")
    action.add_argument("--list",action="store_true")
    return p


def main():
    args=parser().parse_args()
    if args.pan_recovery and (args.install or args.install_report or args.mode!="async" or args.motion!="on"):
        raise ValueError("Pan recovery requires Async Local motion and cannot be installed")
    if args.install_report:
        install(json.loads(args.install_report.read_bytes()))
        return
    if args.min_fps is None:
        args.min_fps=args.hz*.95
    if (not (0<args.max_age<=500 and 0<=args.max_reject<=1 and 0<args.min_fps<=args.hz
             and 0<args.min_fresh<=args.hz and 0<=args.tolerance<=255)
            or args.rounds<1 or args.seconds<2 or not 1<=args.warmup<=60 or not 15<=args.hz<=240
            or not .25<=args.boost<=3 or any(not 20<=s<=75 for s in args.centers)
            or any(not 4<=t<=8 for t in args.threads) or any(not 0<=v<=240 for v in args.caps)
            or any(d and not 15<=d<=240 for d in args.deadlines)):
        raise ValueError("Invalid search bounds")
    if any(not 0 < b < a for a,b in zip([args.max_age, *args.fallback_age], args.fallback_age)):
        raise ValueError("Fallback ages must decrease below the primary budget")
    args.bundle=args.bundle.resolve()
    manifest=json.loads((args.bundle/"unified_manifest.json").read_bytes())
    if args.reference not in {p["id"] for p in manifest["presets"] if not p.get("tile_ref")}:
        raise ValueError("Reference must name a real-time preset in this bundle")
    arms=list(dict.fromkeys(candidates(manifest,args)))
    if not arms:
        raise ValueError("No compatible configurations")
    if args.list:
        for a in arms:
            print(a.label())
        return
    from scripts.run_universal_overlay import build_overlay, resolve_runtime_sdk, sdk_htp_environment
    from scripts.benchmark_sustained_session import TelemetrySampler
    exe=build_overlay()
    sdk,_=resolve_runtime_sdk()
    env=sdk_htp_environment(sdk) if sdk else None
    HOME.mkdir(exist_ok=True,parents=True)
    folder=Path(tempfile.mkdtemp(prefix="run-",dir=HOME))
    print(f"{folder.relative_to(ROOT)}: {len(arms)} candidates x {args.rounds} rounds",flush=True)
    def launch(cmd):
        with (folder/"last.log").open("w") as log:
            subprocess.run([exe,"--config",args.bundle,*cmd],cwd=ROOT,check=True,env=env,
                           timeout=max(180,args.warmup+args.seconds+45),stdout=log,stderr=subprocess.STDOUT)
    sampler=TelemetrySampler(native_exe=exe)
    runs=[]
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        listing,ref=prepare(Path(tmp),args,launch)
        sampler.start()
        try:
            sampler.wait_for_first_sample()
            for n in range(args.rounds):
                for arm in (arms if n%2==0 else reversed(arms)):
                    r=measure(arm,args,listing,ref,launch,sampler)
                    runs.append(r)
                    (folder/"runs.json").write_text(json.dumps(runs,indent=2,allow_nan=False))
                    print(arm.label(),round(r["fresh"],2),round(r["age"],2),
                          {k:int(v["gross_mj_per_fresh"]) for k,v in r["rails"].items()},flush=True)
        finally:
            sampler.stop()
    rows=tiered_rows(runs,args)
    report=dict(key=runs[0]["key"],ac=runs[0]["ac"],rows=rows,
                settings={k:v for k,v in vars(args).items() if k not in ("bundle","frames_list")})
    (folder/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    if not rows or not rows[0]["eligible"]:
        print("No eligible result")
        return 2
    for row in rows:
        energy = f"{row['mj']:.1f} mJ" if row["rail"] else "energy unavailable"
        status = f"fallback {row['fallback_age']:g} ms" if "fallback_age" in row else (
            "pass" if row["eligible"] else "excluded")
        print(Arm(**row["arm"]).label(), status,
              f"{row['fresh']:.2f} fresh/s, p95 {row['age']:.2f} ms, error {row['error']:.3f}, {energy}")
    print("Best measured configuration:",Arm(**rows[0]["arm"]).label(),rows[0]["rail"] or "energy unavailable")
    if args.install:
        install(report)


if __name__=="__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"Calibration failed. {exc}")
