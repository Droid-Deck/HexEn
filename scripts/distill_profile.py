"""Build a developer-only QNN profiling probe. No deployment or package changes."""
import argparse
from pathlib import Path
from statistics import median
import subprocess

from scripts.tune_npu_strips import ROOT, read, require


def main():
    from nrprobe.dependency_check import resolve_runtime_sdk, sdk_htp_environment
    from scripts.run_universal_overlay import COMPILER
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target",nargs="+",default=["b512","b640","a512"])
    ap.add_argument("--runs",type=int,default=12)
    ap.add_argument("--output",type=Path,default=ROOT/"results/distill/device")
    args = ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    sdk = resolve_runtime_sdk()[0]
    exe = args.output/"distill_profile.exe"
    src = ROOT/"native"
    subprocess.run([COMPILER,"-std=c++17","-O3","-static","-municode","-Wl,--stack,8388608",
                    "-march=armv8.6-a+fp16+dotprod+i8mm","-D_WIN32_WINNT=0x0A00",
                    f"-ffile-prefix-map={ROOT}=.",f"-I{sdk.parents[1]/'include/QNN'}",
                    f"-I{src/'third_party'}",f"-I{src}",src/"distill_profile.cpp","-o",exe,
                    "-lbcrypt","-lversion","-ladvapi32"],check=True)
    for target in args.target:
        require(target[0] in "ab" and target[1:].isdigit(),"Unknown target")
        bundle = ROOT/f"models/dlss5_preset{target[0]}_unified"
        report = args.output/f"{target}.json"
        graph = "g_"+target[1:]
        subprocess.run([exe,bundle,graph,str(args.runs),report],check=True,
                       timeout=120,env=sdk_htp_environment(sdk))
        result = read(report)
        samples = result["runs"]
        print(target,{k:median(r[k] for r in samples) for k in ("blocking_ms","submit_ms","wait_ms")
                      if all(k in r for r in samples)},result.get("async_error",""))
        for kind in (3001,3002,3003,3004,3012):
            values = [e["value"] for r in samples for e in r["events"] if e["type"]==kind]
            if values:
                print(kind,median(values))


if __name__=="__main__":
    main()
