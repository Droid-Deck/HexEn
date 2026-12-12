"""Bounded global11..18 recovered-schedule diagnostic, not full-model parity."""
from pathlib import Path
import time,json
import numpy as np
from . import offline as o,numerics as n
from .blocks import reference,Spec
from .quality import OUT as QUALITY,write,digest,Recorder
ROOT=o.ROOT;OUT=ROOT/'results/capture_reference'
SELECTION={'photos':['camera','chelsea'],'game':'stk_night_whole','case_order':['deploy','recovered','htp8','htp16'],'reason':'Existing complete night proxy, selected from prior results before new arithmetic replay; no recalibration.'}

def case_path(scene,case):return QUALITY/scene/case if scene in ('camera','chelsea') else QUALITY/'games'/scene/case

def replay(scene,case,stop=18):
    source=case_path(scene,case);folder=OUT/'bottleneck'/scene/case;folder.mkdir(parents=True,exist_ok=True)
    a=o.StageView(o.MODEL,'preset-b');state=np.load(source/'down4.npy');start=time.perf_counter()
    write(folder/'contract.json',dict(selection=SELECTION,scene=scene,case=case,source=str(source),source_sha256=o.sha(source/'down4.npy'),input_shape=list(state.shape),schedule='blocks.reference faithful: seeded F13; FFN contract split1024; QKV split512; output projection split256; native normalization/exp/half reductions and E4 points',still_approximate='Input originates in frozen approximate encoder. Eight opaque attention payloads remain ignored pending separate investigation; no NVIDIA parity. Frozen decoder remains BLAS.',code_sha256={str(p.relative_to(ROOT)):o.sha(p) for p in [Path(__file__),ROOT/'nrprobe/blocks.py',ROOT/'nrprobe/numerics.py',ROOT/'nrprobe/offline.py']}))
    timings=[]
    for b in range(11,stop+1):
        target=folder/f'b{b:02d}.npz'
        if target.exists():state=np.load(target)['output'];continue
        w=o.decode(a,b,1024);trace={};before=time.perf_counter()
        result=reference(state,w,Spec(1024,state.shape[0],state.shape[1],global_attention=True),'faithful',trace=trace)
        np.savez(target,**trace);state=result['output'];timings.append(dict(block=b,seconds=time.perf_counter()-before,output_sha256=digest(state)));write(folder/'new_timings.json',timings)
        print(scene,case,b,timings[-1]['seconds'],flush=True)
    if stop==18:np.save(folder/'bottleneck.npy',state);write(folder/'complete.json',dict(seconds=time.perf_counter()-start,output_sha256=digest(state),scope='Global11..18 recovered schedule only'))
    return state

def decoder(scene,case,state,folder):
    """Replay the same frozen decoder with saved encoder skips/adapter."""
    input_hash=digest(state);source=case_path(scene,case);folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);a=o.StageView(o.MODEL,'preset-b');proxy=np.load(source/'input_proxy.npy');size=[proxy.shape[1],proxy.shape[0]];r=Recorder(folder,size)
    skip={l:np.load(source/f'b{b:02d}_P.npy') for l,b in enumerate((2,4,6,8,10))};adapter=np.load(source/'b00_P.npy');phases=[2]*5
    def block(b,x,c,l,kind='standard',raw=None):
        p=phases[l]%4;phases[l]+=1;pub,y=o.block(x,o.decode(a,b,c,kind),p,raw);r.put(f'b{b:02d}_raw',y,l);r.put(f'b{b:02d}_P',pub,l,'E4');return pub,y
    rec=a.tensor(19);low=o.mm(state,o.matrix(rec,0,1024,512));state,raw=o.merge(low,skip[4],o.half(rec,1024*512,512));r.put('b19_P',state,4,'E4')
    for b in (20,21):state,raw=block(b,state,512,4)
    for first,last,l,c in [(22,23,3,256),(24,25,2,128),(26,27,1,64),(28,29,0,32)]:
        rec=a.tensor(first);layout=o.layout(c,'up');low=o.mm(state,o.matrix(rec,layout['up'],2*c,c));state,raw=o.merge(low,skip[l],o.half(rec,layout['transition'],c));state,raw=block(first,state,c,l,'up',raw if c==32 else None);state,raw=block(last,state,c,l)
    rec=a.tensor(30);layout=o.layout(32,'post');state,raw=o.merge(state,adapter,o.half(rec,layout['adapter_scale'],32),o.half(rec,layout['input_scale'],32));state,raw=o.block(state,o.decode(a,30,32,'post'),1,raw)
    head=o.mm(raw,o.head_matrix(rec));np.save(folder/'head.npy',head);rgb,image=o.compose(proxy,head);np.save(folder/'raw_rgb.npy',rgb);np.save(folder/'display_rgb.npy',image)
    from PIL import Image
    Image.fromarray(np.rint(image*255).astype('uint8')).save(folder/'output.png');write(folder/'complete.json',dict(head_sha256=digest(head),raw_rgb_sha256=digest(rgb),source=str(source),input_bottleneck_sha256=input_hash,decoder='Frozen BLAS/half/E4 decoder; all encoder skip tensors and adapter come from same saved case'))
