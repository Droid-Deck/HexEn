"""Private V81 control builds. Never write to the installed ladder."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import time

from scripts import tune_npu_strips as q
from scripts.verify_preseta_ladder import fingerprint, validate
from nrprobe.dependency_check import resolve_runtime_sdk, sdk_htp_environment
from scripts.convert_dlss5_weights import ensure_unified_compiler

ROOT = q.ROOT
HOME = ROOT/"results"/"fidelity_v1"
CLIFF = HOME/"cliff"
WIDTHS = (320,384,448,512,640)


def bundle(f):
    return ROOT/"models"/f"dlss5_preset{f}_unified"


def key(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()


@contextmanager
def device():
    """One interprocess timing lane shared by all fidelity subcommands."""
    HOME.mkdir(parents=True,exist_ok=True)
    with (HOME/"device.lock").open("a+b") as fp:
        if os.name=="nt":
            import msvcrt
            fp.seek(0)
            while True:
                try:
                    msvcrt.locking(fp.fileno(),msvcrt.LK_NBLCK,1)
                    break
                except OSError:
                    time.sleep(2)
        else:
            import fcntl
            fcntl.flock(fp,fcntl.LOCK_EX)
        yield


def tools():
    lib=resolve_runtime_sdk()[0]
    q.require(lib is not None, "QAIRT SDK required")
    return ensure_unified_compiler(lib),sdk_htp_environment(lib),lib


def identity(exe,lib):
    return dict(compiler=q.digest(exe),runtime={p.name:q.digest(p) for p in
                (lib/"QnnHtp.dll",lib/"QnnSystem.dll")},sdk=lib.parents[1].name,
                os=platform.version(), arch=platform.machine(), cpu=platform.processor())


def graph_key(src):
    paths=[src/"graph.json",src/"tensors.txt",src/"axis_scales.json"]
    paths.extend(sorted({src/t[-1] for t in q.load_graph(src)[1] if t[-1]!="-"}))
    return key([q.digest(p) for p in paths])


def installed(runs=24):
    exe,env,lib=tools()
    for f in "ba":
        source=bundle(f)
        validate(source,"stock","preset-"+f)
        meta=dict(runtime=identity(exe,lib),bundle=fingerprint(source),runs=runs,
                  graph_hashes={w:graph_key(source/"graphs"/f"g_{w}") for w in WIDTHS})
        home=CLIFF/f"installed-{f}"
        home.mkdir(parents=True,exist_ok=True)
        path=home/"baseline.json"
        if path.exists() and q.read(path)["key"]==key(meta):
            continue
        with device(),tempfile.TemporaryDirectory(dir=home) as tmp:
            work=Path(tmp)
            cfg=q.read(source/"session.json")
            cfg["bench_chains"]=[]
            for g in cfg["graphs"]:
                g["graph"]=str(source/"graphs"/g["name"])
            q.save(work/"session.json",cfg)
            (work/"context").mkdir()
            shutil.copyfile(source/"context/context.bin",work/"context/context.bin")
            q.invoke(exe,work,["--bench-multi",str(runs)],home/"baseline.log",env)
            data=q.read(work/"bench.json")
            q.require(data["fixed_power_applied"] and data["zero_copy_ion"],"missing power or ION")
            q.save(path,dict(key=key(meta),meta=meta,graphs=data["graphs"],config=q.read(source/"session.json")["graph_options"]))
            print(f,[(n,round(g["qnn_ms"]["median"],3)) for n,g in data["graphs"].items()],flush=True)


def plan(f,width=None,opt=None,reverse=False):
    cfg=q.read(bundle(f)/"session.json")
    if width:
        cfg["graphs"]=[g for g in cfg["graphs"] if g["name"]==f"g_{width}"]
        q.require(len(cfg["graphs"])==1,"unknown grid")
        cfg["bench_chains"]=[]
        if opt:
            q.require(not (f=="a" and width>=640 and opt!=2), "A640 requires O2")
            cfg["graphs"][0]["graph_options"]["opt_level"]=opt
    if reverse:
        cfg["graphs"].reverse()
    return cfg


def compile_context(home, cfg, exe, env, timeout=12600):
    start=time.monotonic()
    with (home/"compile.log").open("w") as log:
        with subprocess.Popen([exe,home,"--compile-multi"],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT) as p:
            peak=0
            while p.poll() is None:
                if os.name=="nt":
                    import ctypes as c
                    # PROCESS_MEMORY_COUNTERS starts with two DWORDs and eight SIZE_Ts.
                    buf=c.create_string_buffer(8+8*c.sizeof(c.c_size_t))
                    if c.windll.psapi.GetProcessMemoryInfo(c.c_void_p(int(p._handle)),buf,len(buf)):
                        peak=max(peak,c.c_size_t.from_buffer(buf,8).value)
                if time.monotonic()-start>timeout:
                    p.kill()
                    raise TimeoutError("compile timeout")
                time.sleep(.5)
            q.require(not p.returncode,f"compile failed ({p.returncode})")
    data=q.read(home/"compile.json")
    q.require([g["name"] for g in data["graphs"]]==[g["name"] for g in cfg["graphs"]],"compile order changed")
    for g in cfg["graphs"]:
        actual=data["compiled_htp"][g["name"]]
        expected=g["graph_options"]
        q.require(actual["optimization_level"]==expected["opt_level"] and
                  bool(actual["dlbc"])==expected["dlbc"] and actual["hvx_threads"]==8,"compiler settings mismatch")
    return dict(seconds=time.monotonic()-start,peak_working_bytes=peak or None,
                binary_sha=q.digest(home/"context/context.bin"),compiled_sha=q.digest(home/"compile.json"))


def ready(home,token):
    receipt=home/"receipt.json"
    if not receipt.is_file():
        return False
    r=q.read(receipt)
    return r["key"]==token and all((home/p).is_file() and q.digest(home/p)==r[k] for p,k in
        (("context/context.bin","binary_sha"),("compile.json","compiled_sha"),("session.json","session_sha")))


def build(label,f,width,opt,reverse,exe,env,lib):
    from scripts.attention_modes import stage
    src=bundle(f)
    cfg=plan(f,width,opt,reverse)
    ident=q.read(CLIFF/f"installed-{f}"/"baseline.json")
    token=key([ident["key"],label,cfg,identity(exe,lib)])
    parent=CLIFF/"controls"/label
    home=parent/token[:20]
    if not ready(home,token):
        parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            d=Path(tmp)/"bundle"
            stage(src,d,"stock",[str(width)] if width else None,lib)
            q.save(d/"session.json",cfg)
            for g in cfg["graphs"]:
                w=g["name"][2:]
                q.require(graph_key(d/"graphs"/g["name"])==ident["meta"]["graph_hashes"][w],"control graph differs")
            print("compiling",label,flush=True)
            receipt=compile_context(d,cfg,exe,env)
            q.save(d/"receipt.json",dict(key=token,session_sha=q.digest(d/"session.json"),**receipt))
            if home.exists():
                home.rename(parent/f"invalid-{time.time_ns()}")
            d.rename(home)
    q.save(parent/"index.json",dict(key=token,path=home.name))
    print("ready",label,flush=True)


def controls(jobs):
    installed()
    exe,env,lib=tools()
    jobspec=[(f+"-full",f,None,None,False) for f in "ab"]+[("a-reverse","a",None,None,True)]
    jobspec.extend((f"{f}{w}-o{o}",f,w,o,False) for f,w,o in [
        ("a",640,2),("a",512,2),("a",512,3),("a",384,3),("b",384,3),("b",512,3),("b",640,3)])
    def launch(spec):
        try:
            build(*spec,exe,env,lib)
        except Exception as error:
            print("failed",spec[0],repr(error),flush=True)
            return spec[0]
    with ThreadPoolExecutor(jobs) as pool:
        failures=list(filter(None,pool.map(launch,jobspec)))
    q.require(not failures, "Failed trials: "+str(failures))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,choices=range(1,9),default=2)
    parser.add_argument("--installed",action="store_true")
    args=parser.parse_args()
    installed() if args.installed else controls(args.jobs)
