"""Signed independent C4 window tests. A group occupies the n_win axis, never the head batch."""
from pathlib import Path
import argparse
import numpy as np
from scripts import fidelity_control as c, fidelity_taps as taps
from scripts.fidelity_control import q,HOME


def fixtures(bits,group,width,seed=3108):
    q.require(group in (1,2,4,8) and width in (4,8,16,32) and bits in (8,16),"Invalid window axes")
    rng=np.random.default_rng(seed)
    top=2**bits-1
    zp=1<<(bits-1)
    dtype="<u"+str(bits//8)
    a=rng.multinomial(top,[1/64]*64,size=(group,64)).astype(dtype)
    b=np.full((group,64,width),zp,dtype=dtype)
    b[:,:,:4]=rng.integers(0,top+1,(group,64,4),dtype=dtype)
    yield "random",a,b
    for i in range(group):
        altered=a.copy()
        altered[i]=np.eye(64,dtype=dtype)*top
        yield f"a{i}",altered,b
        altered=b.copy()
        altered[i,:,:4]=zp
        yield f"b{i}",a,altered
    # Real-zero tail, including the nonzero stored zero point.
    b=b.copy()
    b[-1]=zp
    b[:,0:4]=zp
    yield "tail",a,b


def make(home,bits,group,width):
    home.mkdir(exist_ok=True,parents=True)
    zp=1<<(bits-1)
    ab=1/(2**bits-1)
    vb=1/(zp-1)
    text=(f"prob 1 {bits} 0 {ab} 0 4 1 {group} 64 64 -\n"
          f"value 1 {bits} 0 {vb} {zp} 4 1 {group} 64 {width} -\n"
          f"result 2 {bits} 0 {vb} {zp} 4 1 {group} 64 {width} -\n")
    (home/"tensors.txt").write_text(text,encoding="utf8")
    q.save(home/"graph.json",[dict(name="mix",type="MatMul",inputs=[0,1],outputs=[2],params=[])])
    q.save(home/"axis_scales.json",{})


def check(home,name,bits,group,width,seed):
    root=home/"checks"/name
    root.mkdir(exist_ok=True,parents=True)
    frames=[]
    cases=list(fixtures(bits,group,width,seed))
    for tag,a,b in cases:
        a.tofile(root/(tag+".a"))
        b.tofile(root/(tag+".b"))
        frames.append({"in":{"prob":tag+".a","value":tag+".b"},"out":{"result":tag+".out"}})
    taps.replay(home,name,root,frames)
    worst=0
    zp=1<<(bits-1)
    isolated=True
    padding=True
    for tag,a,b in cases:
        y=np.fromfile(root/(tag+".out"),"<u"+str(bits//8)).reshape(b.shape)
        expected=np.stack([a[i].astype(float)@(b[i].astype(float)-zp)/(2**bits-1)+zp for i in range(group)])
        worst=max(worst,float(abs(expected-y).max()))
        padding&=bool(np.all(y[:,:,4:]==zp))
        if tag=="random":
            base=y
        elif tag=="tail":
            padding&=bool(np.all(y[-1]==zp))
        else:
            idx=int(tag[1:])
            keep=np.arange(group)!=idx
            isolated&=np.array_equal(y[keep],base[keep]) and bool(np.any(y[idx]!=base[idx]))
    return dict(group=group,padded=width,bits=bits,useful_macs=group*64*64*4,
                submitted_macs=group*64*64*width,bytes_io=group*64*(64+2*width)*bits//8,
                isolated=isolated,zero_padding=padding,max_lsb=worst,kernel=None,physical_tile=None)


def packed_cpu():
    from scripts.run_universal_overlay import COMPILER
    from subprocess import run
    source=c.ROOT/"native/fidelity_windows.cpp"
    target=HOME/"windows"/q.digest(source)[:20]
    target.mkdir(exist_ok=True,parents=True)
    exe=target/"packed.exe"
    if not exe.exists():
        run([COMPILER,"-std=c++17","-O3","-static",source,"-o",exe],check=True)
    result=run([exe],check=True,text=True,capture_output=True)
    (target/"cpu.txt").write_text(result.stdout,encoding="utf8")
    print(result.stdout,flush=True)


def run(seed=3108,runs=50):
    packed_cpu()
    exe,env,lib=c.tools()
    contracts={f"u{bits}_n{g}_c{w}":(bits,g,w) for bits in (8,16) for g in (1,2,4,8) for w in (4,8,16,32)}
    cfg=c.plan("a",384)
    proto=cfg["graphs"][0]
    cfg.update(graphs=[],context_options={"weight_sharing":False},share_mode="same_name")
    key=c.key([c.identity(exe,lib),contracts,cfg,proto,q.digest(Path(__file__))])
    home=HOME/"windows"/key[:20]
    if not c.ready(home,key):
        for name,args in contracts.items():
            make(home/"graphs"/name,*args)
            cfg["graphs"].append(dict(proto,name=name,graph="graphs/"+name))
        q.save(home/"session.json",cfg)
        receipt=c.compile_context(home,cfg,exe,env)
        q.save(home/"receipt.json",dict(key=key,session_sha=q.digest(home/"session.json"),**receipt))
    with c.device():
        q.invoke(exe,home,["--bench-multi",str(runs)],home/"timing.log",env)
        bench=q.read(home/"bench.json")
        q.require(bench["zero_copy_ion"] and bench["fixed_power_applied"],"Replay missing device controls")
    rows={}
    for name,args in contracts.items():
        try:
            rows[name]=dict(**check(home,name,*args,seed),qnn_ms=bench["graphs"][name]["qnn_ms"])
            print(name,rows[name]["isolated"],round(rows[name]["max_lsb"],3),flush=True)
        except Exception as error:
            rows[name]=dict(error=repr(error))
        q.save(home/"windows.json",dict(seed=seed,runs=runs,key=key,rows=rows))
    q.require(all(r.get("isolated") and r.get("zero_padding") for r in rows.values()),"Window isolation failed")


if __name__=="__main__":
    run()
