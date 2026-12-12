"""Resident C32 experiment. F32 storage represents half/E4 values explicitly.

No cross-API sharing. The optional shared-tile dataflow is inspired by the MIT
ggml OpenCL floating GEMM, not its precision, dispatch or exact tile geometry.
"""
from pathlib import Path
import time
import numpy as np
import wgpu
from . import numerics as n
from .blocks import PHASES,physical_order

ROOT=Path(__file__).resolve().parents[1]
BASE=(ROOT/'shaders/qkv_normalize_pack.wgsl').read_text()
MATH=BASE[BASE.index('fn half_round'):BASE.index('@compute')]
F13='''
fn exponent(x:f32, lo:i32)->i32 {return max(i32((bitcast<u32>(x)>>23u)&255u)-127,lo);}
fn dot16(a:array<f32,16>,b:array<f32,16>,acc:f32)->f32 {
 var e=-21;if (acc!=0.0) {e=exponent(acc,-14);}
 for(var j=0u;j<16u;j++) {if(a[j]!=0.0 && b[j]!=0.0) {e=max(e,exponent(a[j],-6)+exponent(b[j],-6));}}
 let scale=bitcast<f32>(u32(13-e+127)<<23u);
 var units=i32(trunc(acc*scale));
 for(var j=0u;j<16u;j++) {units+=i32(trunc((a[j]*b[j])*scale));}
 return half_round(f32(units)/scale);
}
'''

def power_status():
    """Read-only Windows power snapshot; no power configuration changes."""
    import ctypes
    class Power(ctypes.Structure):
        _fields_=[('ACLineStatus',ctypes.c_ubyte),('BatteryFlag',ctypes.c_ubyte),('BatteryLifePercent',ctypes.c_ubyte),('SystemStatusFlag',ctypes.c_ubyte),('BatteryLifeTime',ctypes.c_uint32),('BatteryFullLifeTime',ctypes.c_uint32)]
    value=Power()
    try:
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(value)):
            return {name:int(getattr(value,name)) for name,_ in value._fields_}
    except AttributeError:
        pass
    return {'unavailable':True}

def dense_source(tiled=False):
    header=MATH+F13+'''
struct P {m:u32,n:u32,k:u32,seeded:u32};
@group(0) @binding(0) var<storage,read> a:array<f32>;
@group(0) @binding(1) var<storage,read> b:array<f32>;
@group(0) @binding(2) var<storage,read> seed:array<f32>;
@group(0) @binding(3) var<storage,read> scale:array<f32>;
@group(0) @binding(4) var<storage,read_write> out:array<f32>;
@group(0) @binding(5) var<uniform> p:P;
'''
    if not tiled:
        return header+'''
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid:vec3<u32>) {
 let i=gid.x+gid.y*4194304u;if(i>=p.m*p.n){return;}let row=i/p.n;let col=i%p.n;
 var acc=0.0;if(p.seeded!=0u){acc=half_round(seed[i]*scale[col]);}
 for(var base=0u;base<p.k;base+=16u) {
  var aa:array<f32,16>;var bb:array<f32,16>;
  for(var j=0u;j<16u;j++){aa[j]=a[row*p.k+base+j];bb[j]=b[(base+j)*p.n+col];}
  acc=dot16(aa,bb,acc);
 }out[i]=acc;
}
'''
    return header+'''
// Cooperative operand tiles, barrier, private accumulation, barrier/reuse.
// Narrow 8x32 output tile / K16 preserves the reconstruction's F13 grouping.
var<workgroup> atile:array<f32,128>;
var<workgroup> btile:array<f32,512>;
@compute @workgroup_size(32,8)
fn main(@builtin(local_invocation_id) lid:vec3<u32>,@builtin(workgroup_id) wid:vec3<u32>) {
 let row=wid.y*8u+lid.y;let col=wid.x*32u+lid.x;let li=lid.y*32u+lid.x;
 var acc=0.0;if(p.seeded!=0u && row<p.m && col<p.n){acc=half_round(seed[row*p.n+col]*scale[col]);}
 for(var base=0u;base<p.k;base+=16u){
  if(li<128u){let r=wid.y*8u+li/16u;var v=0.0;if(r<p.m){v=a[r*p.k+base+li%16u];}atile[li]=v;}
  for(var i=li;i<512u;i+=256u){let c=wid.x*32u+i%32u;var v=0.0;if(c<p.n){v=b[(base+i/32u)*p.n+c];}btile[i]=v;}
  workgroupBarrier();
  var aa:array<f32,16>;var bb:array<f32,16>;
  for(var j=0u;j<16u;j++){aa[j]=atile[lid.y*16u+j];bb[j]=btile[j*32u+lid.x];}
  acc=dot16(aa,bb,acc);workgroupBarrier();
 }if(row<p.m && col<p.n){out[row*p.n+col]=acc;}
}
'''

ELEMENT=MATH+'''
struct P {count:u32,kind:u32,pad0:u32,pad1:u32};
@group(0) @binding(0) var<storage,read> inp:array<f32>;
@group(0) @binding(1) var<storage,read_write> out:array<f32>;
@group(0) @binding(2) var<storage,read> lut:array<f32>;
@group(0) @binding(3) var<uniform> p:P;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid:vec3<u32>) {
 let i=gid.x+gid.y*4194304u;if(i>=p.count){return;}var v=inp[i];
 // LUT inputs are already exact half values; pack is only an index conversion.
 if(p.kind==1u){v=lut[pack2x16float(vec2<f32>(v,0.0))&65535u];}
 out[i]=publish(v);
}
'''

ATTENTION=MATH+F13+'''
struct P {width:u32,height:u32,heads:u32,wx:u32,sx:u32,sy:u32,tokens:u32,pad:u32};
@group(0) @binding(0) var<storage,read> inp:array<f32>;
@group(0) @binding(1) var<storage,read> aux:array<f32>;
@group(0) @binding(2) var<storage,read_write> out:array<f32>;
@group(0) @binding(3) var<storage,read> order:array<u32>;
@group(0) @binding(4) var<uniform> p:P;
@compute @workgroup_size(128)
fn qkt(@builtin(global_invocation_id) gid:vec3<u32>) {
 let i=gid.x;if(i>=p.tokens*64u){return;}
 let key=i%64u;let query=(i/64u)%64u;let wh=i/4096u;let head=wh%p.heads;
 var acc=half_round(aux[head*4096u+query*64u+order[key]]);
 for(var base=0u;base<32u;base+=16u){
  var a:array<f32,16>;var b:array<f32,16>;
  for(var j=0u;j<16u;j++) {a[j]=inp[(wh*64u+query)*32u+base+j];b[j]=inp[p.tokens*32u+(wh*64u+order[key])*32u+base+j];}
  acc=dot16(a,b,acc);
 }out[i]=acc;
}
@compute @workgroup_size(128)
fn pv(@builtin(global_invocation_id) gid:vec3<u32>) {
 let i=gid.x;if(i>=p.tokens*32u){return;}let c=i%32u;let query=(i/32u)%64u;let wh=i/2048u;
 var acc=0.0;
 for(var base=0u;base<64u;base+=16u){
  var a:array<f32,16>;var b:array<f32,16>;
  for(var j=0u;j<16u;j++){a[j]=inp[(wh*64u+query)*64u+base+j];b[j]=aux[2u*p.tokens*32u+(wh*64u+order[base+j])*32u+c];}
  acc=dot16(a,b,acc);
 }out[i]=publish(acc);
}
@compute @workgroup_size(128)
fn unpack(@builtin(global_invocation_id) gid:vec3<u32>){
 let i=gid.x;if(i>=p.width*p.height*p.heads*32u){return;}
 let c=i%(p.heads*32u);let pixel=i/(p.heads*32u);let x=pixel%p.width+p.sx;let y=pixel/p.width+p.sy;
 let window=(y/8u)*p.wx+x/8u;let wh=window*p.heads+c/32u;let token=(y%8u)*8u+x%8u;
 out[i]=inp[(wh*64u+token)*32u+c%32u];
}
'''

SOFTMAX=MATH+'''
@group(0) @binding(0) var<storage,read> inp:array<f32>;
@group(0) @binding(1) var<storage,read> lut:array<f32>;
@group(0) @binding(2) var<storage,read_write> out:array<f32>;
var<workgroup> e:array<f32,64>;
var<workgroup> t:array<f32,8>;
var<workgroup> reciprocal:f32;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) k:u32,@builtin(workgroup_id) wid:vec3<u32>){
 let i=(wid.x+wid.y*32768u)*64u+k;
 if(wid.x+wid.y*32768u>=arrayLength(&inp)/64u){return;}
 e[k]=lut[pack2x16float(vec2<f32>(inp[i],0.0))&65535u];workgroupBarrier();
 if(k<8u){t[k]=half_round(half_round(half_round(half_round(e[k]+e[k+8u])+half_round(e[k+16u]+e[k+24u]))+half_round(e[k+32u]+e[k+40u]))+half_round(e[k+48u]+e[k+56u]));}
 workgroupBarrier();
 if(k==0u){let even=half_round(half_round(half_round(t[0]+t[2])+t[4])+t[6]);let odd=half_round(half_round(half_round(t[1]+t[3])+t[5])+t[7]);reciprocal=half_round(1.0/half_round(even+odd));}
 workgroupBarrier();out[i]=publish(half_round(e[k]*reciprocal));
}
'''

CONSUMER=MATH+'''
struct P {count:u32,width:u32,height:u32,pad:u32};
@group(0) @binding(0) var<storage,read> inp:array<f32>;
@group(0) @binding(1) var<storage,read_write> out:array<f32>;
@group(0) @binding(2) var<uniform> p:P;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid:vec3<u32>){
 let i=gid.x;if(i>=p.count){return;}
 let c=i%32u;let pixel=i/32u;let x=(pixel%(p.width/2u))*2u;let y=(pixel/(p.width/2u))*2u;
 let base=(y*p.width+x)*32u+c;
 let a=half_round(inp[base]+inp[base+32u]);
 let b=half_round(inp[base+p.width*32u]+inp[base+p.width*32u+32u]);
 out[i]=half_round(half_round(a+b)*0.25);
}
'''

class ResidentC32:
    def __init__(self,device,s,weights,inputs,tiled=False,raw_skip=False):
        if s.channels!=32:raise ValueError('resident implementation is C32 only')
        self.device=device;self.s=s;self.tiled=tiled;self.buffers={};self.sizes={};self.steps=[]
        self.timings={'buffer_creation_with_initial_upload_host_ms':0.,'shader_module_creation_host_ms':0.,'pipeline_creation_host_ms':0.}
        self.raw_skip=raw_skip
        bu=wgpu.BufferUsage
        def buf(name,size=None,data=None,uniform=False):
            start=time.perf_counter()
            usage=bu.UNIFORM if uniform else bu.STORAGE|bu.COPY_SRC|bu.COPY_DST
            b=device.create_buffer_with_data(data=np.ascontiguousarray(data),usage=usage) if data is not None else device.create_buffer(size=size,usage=usage)
            self.buffers[name]=b;self.sizes[name]=b.size
            self.timings['buffer_creation_with_initial_upload_host_ms']+=(time.perf_counter()-start)*1000
            return b
        self.buf=buf
        self.ring=[buf(f'input_{i}',data=np.asarray(x,np.float32)) for i,x in enumerate(inputs)]
        for key,value in weights.items():buf(key,data=np.asarray(value,np.float32))
        with np.errstate(all='ignore'):
            half=np.arange(65536,dtype=np.uint16).view(np.float16).astype(np.float32)
            silu=n.silu(half);exp=n.exp_weight(half)
        buf('silu_lut',data=silu);buf('exp_lut',data=exp)
        buf('order',data=physical_order().astype(np.uint32));buf('zero',data=np.zeros(32,np.float32))
        sx,sy=PHASES[s.phase];wx=(s.width+sx+7)//8;wy=(s.height+sy+7)//8;tokens=wx*wy*64
        self.tokens=tokens;pixels=s.width*s.height
        pooled=(s.height//2)*(s.width//2)*32
        for name,count in dict(x=pixels*32,expand=pixels*128,hidden=pixels*128,ffn_raw=pixels*32,ffn_published=pixels*32,projected_qkv=pixels*96,packed=3*tokens*32,scores=tokens*64,probability=tokens*64,pv=tokens*32,attended=pixels*32,raw_output=pixels*32,output=pixels*32,consumer=pooled).items():buf(name,size=count*4)
        geom=buf('geometry',data=np.array([s.width,s.height,1,wx,sx,sy,tokens,0],np.uint32),uniform=True)
        start=time.perf_counter()
        self.modules={key:device.create_shader_module(code=code) for key,code in dict(dense=dense_source(tiled),element=ELEMENT,attention=ATTENTION,softmax=SOFTMAX,consumer=CONSUMER,normalize=BASE).items()}
        self.timings['shader_module_creation_host_ms']=(time.perf_counter()-start)*1000
        def step(name,module,bindings,dispatch,entry='main',constants=None):
            start=time.perf_counter()
            pipeline=device.create_compute_pipeline(layout='auto',compute={'module':self.modules[module],'entry_point':entry,**({'constants':constants} if constants else {})})
            self.timings['pipeline_creation_host_ms']+=(time.perf_counter()-start)*1000
            layout=pipeline.get_bind_group_layout(0)
            bind=device.create_bind_group(layout=layout,entries=[{'binding':i,'resource':{'buffer':b}} for i,b in bindings.items()])
            value=(name,pipeline,bind,dispatch);self.steps.append(value);return value
        self.step=step
        def element(name,inp,out,count,kind=0):
            par=buf(name+'_params',data=np.array([count,kind,0,0],np.uint32),uniform=True)
            groups=(count+127)//128
            return step(name,'element',{0:self.buffers[inp],1:self.buffers[out],2:self.buffers['silu_lut'],3:par},(min(groups,32768),(groups+32767)//32768,1))
        self.producers=[]
        for i,b in enumerate(self.ring):
            v=element(f'producer_{i}',f'input_{i}','x',pixels*32);self.steps.pop();self.producers.append(v)
        def dense(name,inp,weight,out,k,nn,seed=None,scale=None):
            par=buf(name+'_params',data=np.array([pixels,nn,k,int(seed is not None)],np.uint32),uniform=True)
            groups=(pixels*nn+127)//128
            dispatch=((nn+31)//32,(pixels+7)//8,1) if tiled else (min(groups,32768),(groups+32767)//32768,1)
            step(name,'dense',{0:self.buffers[inp],1:self.buffers[weight],2:self.buffers[seed or 'zero'],3:self.buffers[scale or 'zero'],4:self.buffers[out],5:par},dispatch)
        dense('ffn_expand','x','w1','expand',32,128)
        element('cubic_publication','expand','hidden',pixels*128,1)
        dense('ffn_contract','hidden','w2','ffn_raw',128,32,'input_0' if raw_skip else 'x','ffn_scale')
        self.contract_ring=[]
        if raw_skip:
            _,pipeline,_,_=self.steps[-1]
            for b in self.ring:
                self.contract_ring.append(device.create_bind_group(layout=pipeline.get_bind_group_layout(0),entries=[{'binding':i,'resource':{'buffer':v}} for i,v in enumerate((self.buffers['hidden'],self.buffers['w2'],b,self.buffers['ffn_scale'],self.buffers['ffn_raw'],self.buffers['ffn_contract_params']))]))
        element('ffn_publication','ffn_raw','ffn_published',pixels*32)
        dense('qkv_projection','ffn_published','qkv','projected_qkv',32,96)
        step('normalize_pack','normalize',{0:self.buffers['projected_qkv'],1:self.buffers['packed'],2:self.buffers['temperature'],3:geom},((tokens+3)//4,1,1),constants={'native_schedule':True})
        step('qkt','attention',{0:self.buffers['packed'],1:self.buffers['prior'],2:self.buffers['scores'],3:self.buffers['order'],4:geom},((tokens*64+127)//128,1,1),'qkt')
        step('softmax_publication','softmax',{0:self.buffers['scores'],1:self.buffers['exp_lut'],2:self.buffers['probability']},(min(tokens,32768),(tokens+32767)//32768,1))
        step('pv_publication','attention',{0:self.buffers['probability'],1:self.buffers['packed'],2:self.buffers['pv'],3:self.buffers['order'],4:geom},((tokens*32+127)//128,1,1),'pv')
        # Auto layouts omit genuinely unused declarations for each entry point.
        step('window_unpack','attention',{0:self.buffers['pv'],2:self.buffers['attended'],4:geom},((pixels*32+127)//128,1,1),'unpack')
        dense('output_projection','attended','projection','raw_output',32,32,'ffn_raw','attn_scale')
        element('output_publication','raw_output','output',pixels*32)
        par=buf('consumer_params',data=np.array([pooled,s.width,s.height,0],np.uint32),uniform=True)
        step('consumer_pool2_half','consumer',{0:self.buffers['raw_output'],1:self.buffers['consumer'],2:par},((pooled+127)//128,1,1))

    def encode(self,queries,resolved,ring_index=0,stages=False,only=None,query_base=0):
        encoder=self.device.create_command_encoder()
        steps=[self.producers[ring_index%len(self.ring)],*self.steps]
        if self.raw_skip:
            steps=[(name,pipeline,self.contract_ring[ring_index%len(self.ring)] if name=='ffn_contract' else bind,dispatch) for name,pipeline,bind,dispatch in steps]
        if only is not None:steps=[v for v in steps if v[0]==only]
        if not stages:
            cp=encoder.begin_compute_pass(timestamp_writes={'query_set':queries,'beginning_of_pass_write_index':query_base,'end_of_pass_write_index':query_base+1})
            for _,pipeline,bind,dispatch in steps:cp.set_pipeline(pipeline);cp.set_bind_group(0,bind);cp.dispatch_workgroups(*dispatch)
            cp.end();count=2
        else:
            for i,(_,pipeline,bind,dispatch) in enumerate(steps):
                cp=encoder.begin_compute_pass(timestamp_writes={'query_set':queries,'beginning_of_pass_write_index':2*i,'end_of_pass_write_index':2*i+1})
                cp.set_pipeline(pipeline);cp.set_bind_group(0,bind);cp.dispatch_workgroups(*dispatch);cp.end()
            count=2*len(steps)
        encoder.resolve_query_set(queries,query_base,count,resolved,(query_base//2)*256)
        return encoder.finish()

    def read(self,name,shape=None):
        a=np.frombuffer(self.device.queue.read_buffer(self.buffers[name]),np.float32).copy()
        return a.reshape(shape) if shape is not None else a

def device_adreno():
    import wgpu.backends.wgpu_native
    from wgpu.backends.wgpu_native._ffi import lib
    a=next(a for a in wgpu.gpu.enumerate_adapters_sync() if 'Adreno' in a.info['device'] and a.info['backend_type']=='D3D12' and a.info['adapter_type']!='CPU')
    d=a.request_device_sync(required_features=['timestamp-query'],required_limits={'max-storage-buffer-binding-size':134217728,'max-buffer-size':268435456})
    return a,d,float(lib.wgpuQueueGetTimestampPeriod(d.queue._internal))

def distribution(values):
    a=np.asarray(values,float)
    return dict(mean=float(a.mean()),median=float(np.median(a)),p95=float(np.percentile(a,95)),min=float(a.min()),max=float(a.max()))

def measure_accounted(block,period,runs=10,seconds=0,rotating=False,stages=False,only=None):
    d=block.device;query=d.create_query_set(type='timestamp',count=32)
    resolved=d.create_buffer(size=256,usage=wgpu.BufferUsage.QUERY_RESOLVE|wgpu.BufferUsage.COPY_SRC)
    for _ in range(3):d.queue.submit([block.encode(query,resolved,only=only)]);d._poll_wait()
    gpu=[];encode=[];submit=[];read=[];other=[];stage=[]
    start=time.perf_counter()
    while len(gpu)<runs or time.perf_counter()-start<seconds:
        a=time.perf_counter();command=block.encode(query,resolved,len(gpu) if rotating else 0,stages,only);b=time.perf_counter()
        d.queue.submit([command]);d._poll_wait();c=time.perf_counter()
        count=28 if stages else 2
        ticks=np.frombuffer(d.queue.read_buffer(resolved,0,count*8),np.uint64).copy();e=time.perf_counter()
        pairs=(ticks[1::2]-ticks[::2]).astype(float)*period/1e6
        gpu.append(float(pairs.sum()));encode.append((b-a)*1000);submit.append((c-b)*1000);read.append((e-c)*1000)
        if stages:stage.append(pairs.tolist())
        other.append((time.perf_counter()-e)*1000)
    elapsed=time.perf_counter()-start
    total=elapsed*1000/len(gpu)
    result=dict(completed=len(gpu),elapsed_seconds=elapsed,elapsed_ms_per_block=total,blocks_per_second=len(gpu)/elapsed,
        gpu_ms=distribution(gpu),encoding_host_ms=distribution(encode),submit_completion_host_ms=distribution(submit),timestamp_retrieval_host_ms=distribution(read),other_host_ms=distribution(other),
        reconciliation_unattributed_ms_per_block=total-sum(np.mean(v) for v in (encode,submit,read,other)),
        ring_size=len(block.ring) if rotating else 1,scope='Producer E4 publication -> complete F13 C32 block -> actual next-stage half 2x2 spatial pool consumer; no tensor readback. Timestamp query retrieval is separately timed host overhead. Three warmups excluded.',
        samples=dict(gpu_ms=gpu,encoding_ms=encode,submit_completion_ms=submit,timestamp_retrieval_ms=read))
    if stages:
        names=['producer',*[s[0] for s in block.steps]]
        result['separate_pass_stage_gpu_ms']={name:distribution(np.array(stage)[:,i]) for i,name in enumerate(names)}
    return result

def measure(block,period,runs=10,seconds=0,rotating=False,stages=False,only=None):
    if stages or only is not None:
        return measure_accounted(block,period,runs,seconds,rotating,stages,only)
    d=block.device
    # Each completed block owns its query pair and aligned resolve slot. No
    # timestamp or tensor buffer is read by the CPU inside the production loop.
    capacity=2048
    query=d.create_query_set(type='timestamp',count=capacity*2)
    resolved=d.create_buffer(size=capacity*256,usage=wgpu.BufferUsage.QUERY_RESOLVE|wgpu.BufferUsage.COPY_SRC)
    warm=time.perf_counter()
    for _ in range(3):d.queue.submit([block.encode(query,resolved)]);d._poll_wait()
    warm=(time.perf_counter()-warm)*1000
    encoding=[];submit=[];other=[];count=0;start=time.perf_counter()
    while count<runs or time.perf_counter()-start<seconds:
        if count>=capacity:raise RuntimeError('timestamp capacity reached; reduce requested duration')
        a=time.perf_counter();command=block.encode(query,resolved,count if rotating else 0,query_base=2*count);b=time.perf_counter()
        d.queue.submit([command]);d._poll_wait();c=time.perf_counter()
        encoding.append((b-a)*1000);submit.append((c-b)*1000);count+=1
        other.append((time.perf_counter()-c)*1000)
    elapsed=time.perf_counter()-start
    a=time.perf_counter();raw=bytes(d.queue.read_buffer(resolved,0,(count-1)*256+16));read_ms=(time.perf_counter()-a)*1000
    ticks=np.ndarray((count,2),np.uint64,buffer=raw,strides=(256,8))
    gpu=(ticks[:,1]-ticks[:,0]).astype(float)*period/1e6
    result=dict(completed=count,elapsed_seconds=elapsed,elapsed_ms_per_block=elapsed*1000/count,blocks_per_second=count/elapsed,
        gpu_ms=distribution(gpu),encoding_host_ms=distribution(encoding),submit_completion_host_ms=distribution(submit),other_host_ms=distribution(other),
        timestamp_retrieval_host_ms=None,timestamp_batch_readback_outside_loop_ms=read_ms,warmup_excluded_ms=warm,
        reconciliation_unattributed_ms_per_block=elapsed*1000/count-sum(np.mean(v) for v in (encoding,submit,other)),
        ring_size=len(block.ring) if rotating else 1,scope='Producer E4 publication -> complete F13 C32 pre-block using raw-half FFN residual -> actual next-stage half 2x2 pool consumer of raw projection output. No CPU tensor math, uploads or readbacks inside loop. GPU timestamp resolve included in submit/completion; batch query readback after total timer. Three warmups excluded.',
        samples=dict(gpu_ms=gpu.tolist(),encoding_ms=encoding,submit_completion_ms=submit))
    resolved.destroy();query.destroy()
    return result
