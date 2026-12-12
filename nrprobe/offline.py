"""Inspectable preset-B reset-frame reconstruction; NOT NVIDIA parity.

Dense and attention matmuls deliberately use FP32 BLAS plus half rounding,
instead of the recovered seeded F13/split-K instruction schedule. All E4,
cubic, normalization, exponential and half reduction boundaries are retained.
New packed layouts are transcribed from pinned RDNA3 nr_graph.cpp aa392284.
"""
from pathlib import Path
import hashlib, json, time
from types import SimpleNamespace
import numpy as np
from PIL import Image
from . import numerics as n
from .assets import StageView
from .weights import matrix, prior
from .image_features import lift, stats
from .blocks import geometry, Spec, window_pack, window_unpack, physical_order

ROOT=Path(__file__).resolve().parents[1]
MODEL=ROOT/'assets/3109-16-preset-b-CC_SMALL'
DESCRIPTOR=ROOT/'upstream/DLSSNR-RDNA3/linux/package/model-tools/descriptor-small.json'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def half(raw,offset,count): return np.frombuffer(raw,'<f2',count,offset).astype(np.float32)
def full(raw,offset,count): return np.frombuffer(raw,'<f4',count,offset).copy()
def codes(raw,index):
    v=np.frombuffer(raw,np.uint8)[index]
    return n.decode(np.where((v&127)==127,0,v).astype(np.uint8))

def layout(c,kind='standard'):
    if kind=='pre': return dict(ffn=9232,qkv=9312,prior=12384,temp=20576,proj=20592,attn=21616,end=21680)
    if kind=='post': return dict(ffn=8208,input_scale=8272,adapter_scale=8336,qkv=8400,prior=11472,temp=19664,proj=19680,attn=20704,head=20784,end=21808)
    e=c//32; total=e*c*128+e*128*32+(c*c if c>32 else 0)
    if kind=='up':
        ffn=total+2*c*c+(16 if c==32 else 0); transition=ffn+2*c+(16 if c==32 else 0)
        d=dict(up=total,ffn=ffn,transition=transition,qkv=transition+2*c)
    else: d=dict(ffn=total+16,qkv=total+32+2*c)
    d['prior']=d['qkv']+3*c*c;d['temp']=d['prior']+(c//32)*8192
    d['proj']=d['temp']+max(16,c//8);d['attn']=d['proj']+c*c;d['end']=d['attn']+2*c
    return d

def vit_qkv(raw):
    r=np.arange(1024,dtype=np.int64)[None,:];k=np.arange(1024,dtype=np.int64)[:,None]
    b=(k&1)|((k>>1&1)<<4)|((k>>2&1)<<5)|((k>>3&1)<<1)|((k>>4&1)<<2)|(r&1)<<6|((r>>1&1)<<7)|((r>>2&1)<<8)|((r>>3&1)<<3)|((r>>4&1)<<9)
    tile=(r>>5)|((k>>5)<<5)
    # Each decoder produces K,N; reinterleave Q/K/V PER HEAD for the consumer.
    parts=[codes(raw,128+(3*tile+i)*1024+b) for i in range(3)]
    return np.stack([z.reshape(1024,32,32) for z in parts],axis=2).reshape(1024,3072)

def split_ffn(raw):
    # Deliberately does not use the obsolete two-512x512 interpretation.
    r=np.arange(64)[None,:];k=np.arange(512)[:,None]
    a=[];q0=[];q2=[]
    for g in range(8):
        ix=(k&1)|((k>>1&1)<<4)|((k>>2&1)<<5)|((k>>3&1)<<1)|((k>>4&1)<<2)|((k>>5&1)<<14)|((k>>6&1)<<15)|((k>>7&1)<<16)|((k>>8&1)<<17)|((r&1)<<3)|((r>>1&1)<<6)|((r>>2&1)<<7)|((r>>3&1)<<8)|((r>>4&1)<<9)|((r>>5&1)<<10)|((g&1)<<11)|((g>>1&1)<<12)|((g>>2&1)<<13)
        a.append(codes(raw,ix))
        r0=np.arange(64)[:,None];j=np.arange(256)[None,:]
        ix=262144+g*16384+((r0&1)<<1|(r0>>1&1)|((r0>>2&1)<<4)|((r0>>3&1)<<5)|((r0>>4&1)<<2)|((r0>>5&1)<<13)|((j&1)<<6)|((j>>1&1)<<3)|((j>>2&1)<<9)|((j>>3&1)<<7)|((j>>4&1)<<8)|((j>>5&1)<<10)|((j>>6&1)<<11)|((j>>7&1)<<12))
        q0.append(codes(raw,ix))
        j=np.arange(256)[:,None];r2=np.arange(64)[None,:]
        ix=393216+g*16384+((j&1)|((j>>1&1)<<1)|((j>>2&1)<<2)|((j>>3&1)<<4)|((j>>4&1)<<5)|((j>>5&1)<<11)|((j>>6&1)<<12)|((j>>7&1)<<13)|((r2&1)<<6)|((r2>>1&1)<<7)|((r2>>2&1)<<8)|((r2>>3&1)<<3)|((r2>>4&1)<<9)|((r2>>5&1)<<10))
        q2.append(codes(raw,ix))
    return a,q0,q2

def decode(a,b,c,kind='standard'):
    raw=a.tensor(b)
    if c==1024:
        contract=a.tensor(b,1);q=a.tensor(b,2);p=a.tensor(b,4)
        return dict(w1=matrix(raw,0,c,4096),w2=matrix(contract,0,4096,c),ffn_scale=half(contract,c*4096,c),qkv=vit_qkv(q),temperature=full(q,0,32),projection=matrix(p,0,c,c),attn_scale=half(p,c*c,c))
    if c==512:
        aa,q0,q2=split_ffn(raw);p=a.tensor(b,1);q=a.tensor(b,2);out=a.tensor(b,3)
        return dict(split_a=aa,split_q0=q0,split_q2=q2,w3=matrix(p,0,c,c),ffn_scale=half(p,c*c,c),qkv=matrix(q,0,c,3*c),prior=prior(q,3*c*c,16),temperature=full(q,3*c*c+16*8192,16),projection=matrix(out,0,c,c),attn_scale=half(out,c*c,c))
    l=layout(c,kind);e=c//32;offset=e*c*128
    w=dict(ffn_scale=half(raw,l['ffn'],c),qkv=matrix(raw,l['qkv'],c,3*c),prior=prior(raw,l['prior'],e),temperature=full(raw,l['temp'],e),projection=matrix(raw,l['proj'],c,c),attn_scale=half(raw,l['attn'],c))
    if c==32: w.update(w1=matrix(raw,0,c,128),w2=matrix(raw,4096,128,c))
    else:
        w['experts']=[(matrix(raw,i*c*128,c,128),matrix(raw,offset+i*4096,128,32)) for i in range(e)]
        w['w3']=matrix(raw,offset+e*4096,c,c)
    return w

def mm(x,w,seed=0): return n.h(x@w+seed)
def ffn(x,w,raw=None):
    x=n.publish(x);skip=n.h((x if raw is None else raw)*w['ffn_scale'])
    if 'w1' in w: return mm(n.publish(n.silu(mm(x,w['w1']))),w['w2'],skip)
    if 'experts' in w:
        paths=[n.publish(mm(n.publish(n.silu(mm(x,a))),b)) for a,b in w['experts']]
    else:
        paths=[n.publish(mm(n.publish(n.silu(mm(n.publish(mm(x,a)),q0))),q2)) for a,q0,q2 in zip(w['split_a'],w['split_q0'],w['split_q2'])]
    return mm(np.concatenate(paths,axis=-1),w['w3'],skip)

def attention(y,w,phase,global_mode=False):
    h,wd,c=y.shape;heads=c//32
    projected=mm(n.publish(y),w['qkv']).reshape(h,wd,heads,3,32)
    q=n.normalize(projected[...,0,:],w['temperature'].reshape(1,1,heads,1),global_mode)
    k=n.normalize(projected[...,1,:],global_attention=global_mode,query=False);v=n.publish(projected[...,2,:])
    if global_mode:
        tokens=h*wd;pad=(-tokens)%64
        q,k,v=[z.reshape(1,tokens,heads,32).transpose(0,2,1,3) for z in (q,k,v)]
        k,v=[np.pad(z,((0,0),(0,0),(0,pad),(0,0))) for z in (k,v)];bias=0
    else:
        s=SimpleNamespace(channels=c,height=h,width=wd,phase=phase)
        q,k,v=[window_pack(z,s).transpose(0,2,1,3) for z in (q,k,v)]
        order=physical_order();k,v=k[...,order,:],v[...,order,:];bias=w['prior'][...,order]
    out=np.empty_like(q)
    # Bound score/exp/probability allocations independently of image dimensions.
    for start in range(0,len(q),8):
        scores=mm(q[start:start+8],k[start:start+8].swapaxes(-1,-2),bias)
        exp=n.exp_weight(scores,global_mode)
        if global_mode:
            total=np.zeros(exp.shape[:-1],np.float32)
            for off in range(0,exp.shape[-1],64):total=n.h(total+n.sum64(exp[...,off:off+64]))
            total=n.h(total-n.h(n.exp_weight(0,True)*pad))
            attended=n.publish(n.h(mm(n.publish(exp),v[start:start+8])*n.h(1/total)[...,None]))
        else:
            prob=n.publish(n.h(exp*n.h(1/n.sum64(exp))[...,None]))
            attended=n.publish(mm(prob,v[start:start+8]))
        out[start:start+8]=attended
    out=out.transpose(0,2,1,3).reshape(-1,out.shape[-2],c)
    return out.reshape(h,wd,c) if global_mode else window_unpack(out,s)

def block(x,w,phase=0,raw=None):
    y=ffn(x,w,raw);attended=attention(y,w,phase,x.shape[-1]==1024)
    seed=n.h((y if x.shape[-1]==32 else n.publish(y))*w['attn_scale'])
    final=mm(attended,w['projection'],seed)
    return n.publish(final),final

def pool(raw,shape):
    ow,oh=shape;h,w,c=raw.shape
    out=np.zeros((oh,ow,c),np.float32);hh,ww=h//2,w//2
    a=n.h(raw[:hh*2:2,:ww*2:2]+raw[:hh*2:2,1:ww*2:2]);b=n.h(raw[1:hh*2:2,:ww*2:2]+raw[1:hh*2:2,1:ww*2:2])
    out[:hh,:ww]=n.h(n.h(a+b)*np.float32(.25))
    return n.publish(out)

def merge(low,skip,scale,input_scale=None):
    h,w=skip.shape[:2];up=np.repeat(np.repeat(low,2,0),2,1)[:h,:w]
    if input_scale is not None:up=n.h(up*input_scale)
    # One half rounding of the FMA; float64 ensures exact FP16 products here.
    raw=n.h(skip.astype(np.float64)*scale.astype(np.float64)+up.astype(np.float64))
    return n.publish(raw),raw

def prepare(path,size=33,seed=3108):
    if size<33:raise ValueError('pinned graph requires at least 33')
    # Explicit resize for this experiment; input is already an LDR sRGB proxy.
    im=Image.open(path).convert('RGB').resize((size,size),Image.Resampling.LANCZOS)
    proxy=np.asarray(im,np.float32)/255;g=geometry(size,size);fw,fh=g['field']
    def indices(valid,field):
        p=np.arange(field);p=np.where(p<valid,p,2*valid-p-2)
        p=p%(2*valid);return np.where(p<valid,p,2*valid-1-p)
    padded=proxy[indices(size,fh)[:,None],indices(size,fw)[None,:]]
    return proxy,padded,g

def head_matrix(raw):
    k=np.arange(32)[:,None];o=np.arange(16)[None,:]
    ix=(k//16)*256+32*(o%8)+8*((k%8)//2)+4*(o//8)+k%2+2*((k%16)//8)
    return half(raw,20784,512)[ix][:,:4]

def compose(proxy,head):
    """Pinned reset epilogue: F32 FMA, clipping and toward-zero half store."""
    height,width=proxy.shape[:2]
    center=(proxy.astype(np.float64)*.125-.0625).astype(np.float32)
    inner=(head[:height,:width,:3].astype(np.float64)*.03125+center.astype(np.float64)).astype(np.float32)
    raw=(inner*8+np.float32(.5)).astype(np.float32)
    value=np.clip(raw,0,1);rounded=value.astype(np.float16);bits=rounded.view(np.uint16)
    # Nonnegative finite values only: subtract one half ULP if RNE rounded up.
    truncated=(bits-(rounded.astype(np.float32)>value).astype(np.uint16)).view(np.float16).astype(np.float32)
    return raw,truncated

def inventory(a,out):
    desc=json.loads(DESCRIPTOR.read_text());entries=[]
    for b in desc['blocks']:
        for l in b['layers']:
            entries.append(dict(block=b['index'],layer=l['index'],type=l['type'],input_slots=l.get('input_slots',[]),operator_trace=l.get('operator_trace',[]),status='implemented from pinned reconstruction; not independently NVIDIA validated'))
    report=dict(identity=a.report,descriptor_sha256=sha(DESCRIPTOR),descriptor=desc,operations=entries,
        uncertainties=['Preset B arithmetic is borrowed from the recovered A/B kernel families, not established native B parity.','ViT layer3 scalar records are present, recorded below; pinned graph treats these as parameterless attention and does not consume the scalar. Its semantic role remains uncertain.','Input lift/control convention remains a reconstruction assumption; default constant=1, tone=1, structure=1, style=0, masks=-1; automatic mask estimator is disabled.'],
        unused_scalar_records={f'block{b}.layer3':half(a.tensor(b,3),0,1).tolist() for b in range(11,19)},
        external_input_contract=dict(mode='reset; no history/motion/depth',proxy='RGB sRGB code values [0,1], no HDR exposure codec',constant=1,noise=1,style=0,tone=1,structure=1,skin=-1,other=-1,seed=3108,padding='single reflected integer source coordinate followed by nearest MIRRORED_REPEAT sampler, from pinned nrvk.hpp'),
        approximations=['All GEMMs/QK/PV: FP32 BLAS sum, one half round; post-added rounded residual. No seeded F13 or split-K.','PCG hash exact; Gaussian transcendentals NumPy F32, not GPU intrinsic bit parity.','Input lift and head: FP32 BLAS, half output, not native instruction schedule.','Composition: recovered F32 epilogue FMAs, clip [0,1], toward-zero half store, no temporal blend; PNG RNE 8-bit.'])
    (out/'inventory.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report

def run(path,out,size=33,stop_after=None,ffn_override=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);a=StageView(MODEL,'preset-b');inventory(a,out)
    provenance=dict(source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'nrprobe/numerics.py',ROOT/'nrprobe/weights.py',ROOT/'nrprobe/image_features.py',ROOT/'nrprobe/blocks.py']},input_sha256=sha(path),size=size,manifest_sha256=sha(MODEL/'manifest.json'),descriptor_sha256=sha(DESCRIPTOR),block0_ffn_override=None if ffn_override is None else sha(ffn_override))
    (out/'execution_provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    proxy,padded,g=prepare(path,size);np.save(out/'input_proxy.npy',proxy);Image.fromarray(np.rint(proxy*255).astype('uint8')).save(out/'input.png')
    x,features=lift(padded,a.tensor(0),constant=1.)
    # Explicit selected control values in the pinned live feature slots.
    features[...,11:13]=1
    from .image_features import decode_lift
    x=n.h(features@decode_lift(a.tensor(0)));np.save(out/'block0_input.npy',x)
    summaries=[];phases=[0]*7;skips={};stage_start=time.perf_counter()
    external_ffn=None if ffn_override is None else np.load(ffn_override).reshape(x.shape)
    def save(b,pub,raw):
        nonlocal stage_start
        entry=dict(block=b,seconds=time.perf_counter()-stage_start,raw=stats(raw),published=stats(pub),sha256=hashlib.sha256(raw.tobytes()).hexdigest())
        summaries.append(entry);(out/'stages.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8');print(json.dumps(dict(block=b,seconds=entry['seconds'],rms=float(np.sqrt(np.mean(raw.astype(float)**2))))),flush=True)
        stage_start=time.perf_counter()
        if not np.isfinite(raw).all():raise FloatingPointError(f'nonfinite block {b}')
    def execute(b,x,c,level,kind='standard',raw=None):
        p=phases[level]%4;phases[level]+=1
        w=decode(a,b,c,kind)
        if b==0 and external_ffn is not None:
            y=external_ffn;attended=attention(y,w,p);r=mm(attended,w['projection'],n.h(y*w['attn_scale']));pub=n.publish(r)
        else:pub,r=block(x,w,p,raw)
        save(b,pub,r);return pub,r
    adapter,raw=execute(0,n.publish(x),32,6,'pre',x)
    np.save(out/'block0_raw.npy',raw)
    if stop_after==0:return
    state=pool(raw,g['levels'][0])
    for level,(first,last,c) in enumerate([(1,2,32),(3,4,64),(5,6,128),(7,8,256),(9,10,512)]):
        for b in range(first,last+1):state,raw=execute(b,state,c,level)
        skips[level]=state
        pooled=pool(raw,g['levels'][level+1]);rec=a.tensor(last,4 if c==512 else 0)
        state=n.publish(mm(pooled,matrix(rec,0 if c==512 else layout(c)['end'],c,c*2)))
        np.savez(out/f'encoder-{level}.npz',state=state,skip=skips[level])
    for b in range(11,19):state,raw=execute(b,state,1024,5)
    np.save(out/'bottleneck.npy',state)
    rec=a.tensor(19);low=mm(state,matrix(rec,0,1024,512))
    state,raw=merge(low,skips[4],half(rec,1024*512,512));save(19,state,raw)
    for b in range(20,22):state,raw=execute(b,state,512,4)
    for first,last,level,c in [(22,23,3,256),(24,25,2,128),(26,27,1,64),(28,29,0,32)]:
        rec=a.tensor(first);l=layout(c,'up');low=mm(state,matrix(rec,l['up'],2*c,c))
        state,raw=merge(low,skips[level],half(rec,l['transition'],c))
        state,raw=execute(first,state,c,level,'up',raw if c==32 else None)
        state,raw=execute(last,state,c,level)
        np.savez(out/f'decoder-{level}.npz',state=state)
    rec=a.tensor(30);l=layout(32,'post');state,raw=merge(state,adapter,half(rec,l['adapter_scale'],32),half(rec,l['input_scale'],32))
    state,raw=execute(30,state,32,6,'post',raw)
    head=mm(raw,head_matrix(rec));np.save(out/'raw_head.npy',head)
    composed,image=compose(proxy,head);np.save(out/'unclipped_rgb.npy',composed)
    np.save(out/'display_rgb.npy',image)
    Image.fromarray(np.rint(image*255).astype('uint8')).save(out/'output.png')
    import psutil
    memory=psutil.Process().memory_info()
    (out/'memory.json').write_text(json.dumps(dict(working_set_bytes=memory.rss,process_peak_working_set_bytes=getattr(memory,'peak_wset',None),scope='Peak for this Python process; includes model bytes and NumPy, not checkpoint disk space.'),indent=2),encoding='utf-8')
    (out/'run.json').write_text(json.dumps(dict(input=str(Path(path).resolve()),input_sha256=sha(path),geometry=g,complete=True,checkpoints='stage transition tensors; input lift, b0 raw, bottleneck, head',block0_ffn_override=None if ffn_override is None else dict(path=str(Path(ffn_override).resolve()),sha256=sha(ffn_override),scope='Previously executed contiguous adapted HTP FFN raw output; remainder uses offline reference. Not a timing run.'),claims=dict(full_execution=True,reconstruction_agreement=False,nvidia_agreement=False,visual_temporal_acceptance=False),clip_fraction=float(np.mean((composed<0)|(composed>1))),blend_scale=half(a.tensor(30,0,'blend_scale'),0,1).tolist()),indent=2),encoding='utf-8')
