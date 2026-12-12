"""Audited diagnostic runner with explicit boundaries and FFN substitutions.

Reuses frozen offline arithmetic. Timings here are diagnostic CPU timings only.
"""
from pathlib import Path
import hashlib,json,time
import numpy as np
from PIL import Image
from . import offline as o
from . import numerics as n
from .image_features import lift,decode_lift
from .quant_ffn import metric

ROOT=o.ROOT;OUT=ROOT/'results/image_quality'
def write(path,value):Path(path).write_text(json.dumps(value,indent=2),encoding='utf-8')
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def difference(ref,x):
    result=metric(ref,x);result.update(changed_e4_fraction=float(np.mean(n.encode(ref)!=n.encode(x))),half_changed_fraction=float(np.mean(n.h(ref).view(np.uint32)!=n.h(x).view(np.uint32))))
    return result
def prepare(path,size):
    if isinstance(size,int):return o.prepare(path,size)
    width,height=map(int,size)
    if min(width,height)<33:raise ValueError('minimum valid axis33')
    image=Image.open(path).convert('RGB').resize((width,height),Image.Resampling.LANCZOS);proxy=np.asarray(image,np.float32)/255;g=o.geometry(width,height);fw,fh=g['field']
    def indices(valid,field):
        p=np.arange(field);p=np.where(p<valid,p,2*valid-p-2);p=p%(2*valid);return np.where(p<valid,p,2*valid-1-p)
    return proxy,proxy[indices(height,fh)[:,None],indices(width,fw)[None,:]],g
def regions(shape,size,level):
    width,height=(size,size) if isinstance(size,int) else size
    factor=1 if level==6 else 2**(level+1);hh=min(shape[0],(height+factor-1)//factor);ww=min(shape[1],(width+factor-1)//factor)
    m=np.zeros(shape[:2],bool);m[:hh,:ww]=True
    return m

class Recorder:
    def __init__(self,path,size,reference_paths=()):
        self.path=Path(path);self.path.mkdir(parents=True,exist_ok=True);self.size=size;self.refs=[Path(p) for p in reference_paths];self.rows=[]
    def put(self,name,x,level=6,domain='raw',save=True):
        x=np.asarray(x,np.float32);mask=regions(x.shape,self.size,level);row=dict(name=name,shape=list(x.shape),level=level,domain=domain,sha256=digest(x),finite=bool(np.isfinite(x).all()),min=float(x.min()),max=float(x.max()),mean=float(x.mean(dtype=np.float64)),rms=float(np.sqrt(np.mean(x.astype(np.float64)**2))),clipping_fraction=float(np.mean(np.abs(x)>448)),valid_spatial=[int(mask[:,0].sum()),int(mask[0].sum())],comparisons={})
        if not row['finite']:raise FloatingPointError(name)
        for refpath in self.refs:
            p=refpath/(name+'.npy')
            if not p.exists():continue
            ref=np.load(p,mmap_mode='r');assert ref.shape==x.shape
            row['comparisons'][refpath.name]=dict(full=difference(ref,x),valid=difference(ref[mask],x[mask]),padding=None if mask.all() else difference(ref[~mask],x[~mask]))
        if save:np.save(self.path/(name+'.npy'),x)
        self.rows.append(row);write(self.path/'stages.json',self.rows)

def inputs(scene,size=128):
    source=ROOT/f'assets/offline-scenes/{scene}.png';proxy,padded,g=prepare(source,size)
    a=o.StageView(o.MODEL,'preset-b');_,f=lift(padded,a.tensor(0),constant=1);f[...,11:13]=1
    x=n.h(f@decode_lift(a.tensor(0)))
    return source,proxy,x,g

def run_case(scene,case,ffn=None,size=128,patch=None,source=None,output=None,reference_paths=None):
    path=Path(output) if output else OUT/scene/case
    if (path/'complete.json').exists():return path
    if source is None:source,proxy,x,g=inputs(scene,size)
    else:
        source=Path(source);proxy,padded,g=prepare(source,size);a=o.StageView(o.MODEL,'preset-b');_,f=lift(padded,a.tensor(0),constant=1);f[...,11:13]=1;x=n.h(f@decode_lift(a.tensor(0)))
    a=o.StageView(o.MODEL,'preset-b');r=Recorder(path,size,reference_paths or []);phases=[0]*7;patch=patch or {}
    r.put('input',x);np.save(path/'input_proxy.npy',proxy)
    Image.fromarray(np.rint(proxy*255).astype('uint8')).save(path/'input.png')
    provenance=dict(case=case,scene=scene,source=str(source.resolve()),source_sha256=o.sha(source),input_tensor_sha256=digest(x),proxy_sha256=digest(proxy),model_manifest_sha256=o.sha(o.MODEL/'manifest.json'),descriptor_sha256=o.sha(o.DESCRIPTOR),code={str(p.relative_to(ROOT)):o.sha(p) for p in [Path(__file__),ROOT/'nrprobe/offline.py',ROOT/'nrprobe/numerics.py',ROOT/'nrprobe/weights.py',ROOT/'nrprobe/image_features.py',ROOT/'nrprobe/blocks.py']},geometry=g,controls=dict(reset=True,history=None,motion=None,depth=None,seed=3108,noise=1,constant=1,style=0,tone=1,structure=1,skin=-1,other=-1,auto_mask=False),ffn_sha256=None if ffn is None else digest(ffn),patches={k:(str(v) if isinstance(v,(Path,str)) else 'callable') for k,v in patch.items()},raw_comparison_domain='F32 containers of actual tensors before clipping/display; head F16 values in F32, corrections are centered proxy units',remaining_math='Frozen offline FP32 BLAS GEMMs + recovered half/E4 and nonlinearities; not full seeded-F13 model arithmetic')
    write(path/'provenance.json',provenance)
    start=time.perf_counter()
    def put(name,value,level=6,domain='raw'):
        if name in patch:value=np.load(patch[name]) if isinstance(patch[name],(str,Path)) else patch[name](value)
        r.put(name,value,level,domain);return value
    def execute(b,state,c,level,kind='standard',raw=None):
        w=o.decode(a,b,c,kind);phase=phases[level]%4;phases[level]+=1
        y=np.asarray(ffn,np.float32).reshape(state.shape) if b==0 and ffn is not None else o.ffn(state,w,raw)
        y=put(f'b{b:02d}_ffn_raw',y,level)
        # Publication passed into QKV is independently visible.
        put(f'b{b:02d}_ffn_P',n.publish(y),level,'E4')
        if b==0:
            qkv=o.mm(n.publish(y),w['qkv']).reshape(*y.shape[:2],c//32,3,32)
            put('b00_qkv',qkv.reshape(*y.shape[:2],3*c),level)
            q=n.normalize(qkv[...,0,:],w['temperature'].reshape(1,1,c//32,1));k=n.normalize(qkv[...,1,:],query=False);v=n.publish(qkv[...,2,:])
            put('b00_normalized',np.stack((q,k,v),axis=-2).reshape(*y.shape[:2],3*c),level,'E4')
        attended=put(f'b{b:02d}_attention_P',o.attention(y,w,phase,c==1024),level,'E4')
        seed=put(f'b{b:02d}_attention_seed',n.h((y if c==32 else n.publish(y))*w['attn_scale']),level)
        final=put(f'b{b:02d}_raw',o.mm(attended,w['projection'],seed),level)
        published=put(f'b{b:02d}_P',n.publish(final),level,'E4')
        return published,final
    adapter,raw=execute(0,n.publish(x),32,6,'pre',x)
    state=put('pool0',o.pool(raw,g['levels'][0]),0,'E4');skips={}
    for level,(first,last,c) in enumerate([(1,2,32),(3,4,64),(5,6,128),(7,8,256),(9,10,512)]):
        for b in range(first,last+1):state,raw=execute(b,state,c,level)
        skips[level]=state
        pooled=o.pool(raw,g['levels'][level+1]);rec=a.tensor(last,4 if c==512 else 0)
        state=put(f'down{level}',n.publish(o.mm(pooled,o.matrix(rec,0 if c==512 else o.layout(c)['end'],c,c*2))),level+1,'E4')
    for b in range(11,19):state,raw=execute(b,state,1024,5)
    rec=a.tensor(19);low=o.mm(state,o.matrix(rec,0,1024,512));state,raw=o.merge(low,skips[4],o.half(rec,1024*512,512))
    state=put('b19_P',state,4,'E4');put('b19_raw',raw,4)
    for b in range(20,22):state,raw=execute(b,state,512,4)
    for first,last,level,c in [(22,23,3,256),(24,25,2,128),(26,27,1,64),(28,29,0,32)]:
        rec=a.tensor(first);l=o.layout(c,'up');low=o.mm(state,o.matrix(rec,l['up'],2*c,c));state,raw=o.merge(low,skips[level],o.half(rec,l['transition'],c))
        state,raw=execute(first,state,c,level,'up',raw if c==32 else None)
        state,raw=execute(last,state,c,level)
    rec=a.tensor(30);l=o.layout(32,'post');state,raw=o.merge(state,adapter,o.half(rec,l['adapter_scale'],32),o.half(rec,l['input_scale'],32));state,raw=execute(30,state,32,6,'post',raw)
    head=put('head',o.mm(raw,o.head_matrix(rec)));unclipped,display=o.compose(proxy,head)
    put('raw_rgb',unclipped);np.save(path/'display_rgb.npy',display)
    Image.fromarray(np.rint(display*255).astype('uint8')).save(path/'output.png')
    write(path/'complete.json',dict(seconds=time.perf_counter()-start,case=case,stages=len(r.rows),output_sha256=o.sha(path/'output.png'),head_sha256=digest(head),raw_rgb_sha256=digest(unclipped),input_tensor_sha256=digest(x),claims=dict(full_execution=True,native_parity=False,visual_acceptance=False,temporal_acceptance=False)))
    print(scene,case,'complete',flush=True);return path

def recovered_ffn(x,w):
    flat=x.reshape(-1,32)
    return n.gemm(n.publish(n.silu(n.gemm(n.publish(flat),w['w1']))),w['w2'],n.h(flat*w['ffn_scale'])).reshape(x.shape)
