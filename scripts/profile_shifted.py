"""Screen shifted decoder schedules on their original quantized QKV-to-crop region."""
import argparse
from copy import deepcopy
from pathlib import Path
from statistics import median
import tempfile

from scripts import tune_npu_strips as q, npu_windows, distill
from scripts.profile_npu_attention import compile_group


def mixes(block, heights, step):
    """Trade two narrow runs for wider strips, preserving both original borders."""
    a, b = heights[0], heights[-1]
    total = sum(heights[1:-1])
    plans = []
    for wide in (a,step+1):
        left = total - wide*2
        if left <= 0 or left%step or wide <= step:
            continue
        narrow = [step]*(left//step)
        for offset in (0,len(narrow),len(narrow)//2):
            middle = narrow[:offset]+[wide,wide]+narrow[offset:]
            new = [a,*middle,b]
            plan = {block:new}
            if new!=heights and plan not in plans:
                plans.append(plan)
        if plans:
            break
    return plans


def main():
    from scripts.convert_dlss5_weights import ensure_unified_compiler
    from nrprobe.dependency_check import resolve_runtime_sdk, sdk_htp_environment
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target",choices=("b512","b640","a512"),default="b512")
    parser.add_argument("--mix",type=int,help="Write mixed-height seeds around an interior row count and exit")
    parser.add_argument("--runs",type=int,default=120)
    parser.add_argument("--rounds",type=int,default=4)
    parser.add_argument("--output",type=Path,default=q.ROOT/"results/shifted")
    args = parser.parse_args()
    q.require(args.rounds>=2 and args.rounds%2==0 and args.runs>0,"Use paired rounds")
    target = args.target
    block = q.TARGETS[target][2]
    bundle = q.ROOT/f"models/dlss5_preset{target[0]}_unified"
    info = q.graph_info(bundle,target)
    src = bundle/"graphs"/info["name"]
    nodes,tensors = q.load_graph(src)
    _,_,rows,width = q.inspect_block(nodes,tensors,block)
    plans = npu_windows.interior_plans(block,rows,width)
    root = args.output.resolve()/target
    if args.mix is not None:
        q.require(f"middle{args.mix}" in plans, "Choose an interior step in this grid's search")
        seeds = mixes(block,rows,args.mix)
        q.require(seeds and all(max(p[block])*width<=384 for p in seeds),"No legal mixed schedules")
        root.mkdir(parents=True,exist_ok=True)
        q.save(root/"mix.json",seeds)
        print(root/"mix.json",len(seeds),"plans")
        return
    lib = resolve_runtime_sdk(bundle_dir=bundle)[0]
    exe = ensure_unified_compiler(lib)
    env = sdk_htp_environment(lib)
    key = distill.compiler_key(q.source_key(bundle,info,lib),exe)
    cache = distill.Store(root,dict(source=key,backend="qnn",device=distill.device(),
                          harness=q.digest(Path(__file__)),runs=args.runs,rounds=args.rounds))
    trials = {}
    for name,plan in plans.items():
        row = cache.record(plan)
        home = root/row["key"]
        if row["status"]=="pending" and not row.get("binary"):
            n,t = deepcopy(nodes),deepcopy(tensors)
            q.apply_plan(n,t,plan,src)
            start = next(i for i,x in enumerate(n) if x["name"]==block+"_q_c")
            end = next(i for i,x in enumerate(n) if x["name"]==block+"_uc0")
            region = n[start:end+1]
            # A killed compiler has no receipt. Retry in a new directory.
            home.mkdir(parents=True,exist_ok=True)
            folder = Path(tempfile.mkdtemp(dir=home))
            compile_group(exe,env,bundle,src,folder,{"shift":region},t,folder)
            row.update(folder=folder.name, nodes=len(region),
                       binary=q.digest(folder/"context/context.bin"),
                       spill=q.read(folder/"compile.json")["compiled_htp"]["shift"]["spill_fill_buffer_bytes"])
            cache.save(row)
        q.require(q.digest(home/row["folder"]/"context/context.bin")==row["binary"],"Changed region binary")
        trials[name] = row
    for i in range(args.rounds):
        for name in q.order(list(plans),i):
            row = trials[name]
            if len(row["rounds"])<=i:
                home = root/row["key"]/row["folder"]
                row["rounds"].append(q.measure(exe,env,home,"shift",args.runs,i,None))
                cache.save(row)
    expected = {r["pattern_sha256"] for r in trials["control"]["rounds"]}
    q.require(len(expected)==1,"Unstable control")
    for name,row in trials.items():
        samples = row["rounds"]
        row.update(median_ms=median(x["median_ms"] for x in samples),
                   p95_ms=median(x["p95_ms"] for x in samples),
                   pattern_match=expected=={x["pattern_sha256"] for x in samples},status="profiled")
        cache.save(row)
        print(name,row["nodes"],row["spill"],row["median_ms"],row["p95_ms"],row["pattern_match"])
    q.save(root/"regions.json",trials)


if __name__=="__main__":
    main()
