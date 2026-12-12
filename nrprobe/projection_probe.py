"""Separate projection variants and monitored resident timing.

The original resident shaders/encode path remain the default. Variants share
buffers and change only selected dense pipelines; they never change attention.
"""
import copy,ctypes,hashlib,threading,time,uuid
import numpy as np
import wgpu
from .resident import dense_source,power_status,distribution
from .projection_math import PROJECTIONS

LAYOUTS={
 'ffn_expand':('x','w1','expand',None,None),
 'ffn_contract':('hidden','w2','ffn_raw','input_0','ffn_scale'),
 'qkv_projection':('ffn_published','qkv','projected_qkv',None,None),
 'output_projection':('attended','projection','raw_output','ffn_raw','attn_scale')}

def fp32_source():
    source=dense_source(False)
    source=source.replace('acc=dot16(aa,bb,acc);','for(var j=0u;j<16u;j++){acc=fma(aa[j],bb[j],acc);}')
    return source.replace('}out[i]=acc;','}out[i]=half_round(acc);')

def projection_variant(base,names,implementation='fp32'):
    if set(names)-set(PROJECTIONS) or base.tiled:raise ValueError('per-output C32 projection variants only')
    source=fp32_source() if implementation=='fp32' else unrolled_f13_source() if implementation=='f13_unrolled' else None
    if source is None:raise ValueError('unknown diagnostic implementation')
    variant=copy.copy(base);variant.steps=list(base.steps);variant.contract_ring=list(base.contract_ring)
    variant.projection_names=tuple(names);variant.implementation=implementation
    module=base.device.create_shader_module(code=source)
    pipeline=base.device.create_compute_pipeline(layout='auto',compute={'module':module,'entry_point':'main'})
    variant.shader_sha256=hashlib.sha256(source.encode()).hexdigest()
    layout=pipeline.get_bind_group_layout(0)
    def binding(name,seed_buffer=None):
        inp,weight,out,seed,scale=LAYOUTS[name]
        if name=='ffn_contract' and not base.raw_skip:seed='x'
        buffers=[base.buffers[inp],base.buffers[weight],seed_buffer or base.buffers[seed or 'zero'],base.buffers[scale or 'zero'],base.buffers[out],base.buffers[name+'_params']]
        return base.device.create_bind_group(layout=layout,entries=[{'binding':i,'resource':{'buffer':b}} for i,b in enumerate(buffers)])
    for i,(name,old_pipeline,old_bind,dispatch) in enumerate(variant.steps):
        if name in names:variant.steps[i]=(name,pipeline,binding(name),dispatch)
    if 'ffn_contract' in names and base.raw_skip:
        variant.contract_ring=[binding('ffn_contract',b) for b in base.ring]
    return variant

def unrolled_f13_source():
    """One schedule-preserving candidate: explicit scalar K16 products/exponents.

    Keep global loads, output ownership, seed, group order and half RNE. This
    removes private arrays/dynamic inner indexing and caches each exact product.
    """
    source=dense_source(False)
    start=source.index('  var aa:array<f32,16>;var bb:array<f32,16>;')
    end=source.index('  acc=dot16(aa,bb,acc);',start)+len('  acc=dot16(aa,bb,acc);')
    lines=['  var e=-21;if(acc!=0.0){e=exponent(acc,-14);}']
    for j in range(16):
        lines.extend([f'  let a{j}=a[row*p.k+base+{j}u];let b{j}=b[(base+{j}u)*p.n+col];let product{j}=a{j}*b{j};',
                      f'  if(a{j}!=0.0 && b{j}!=0.0){{e=max(e,exponent(a{j},-6)+exponent(b{j},-6));}}'])
    lines+=['  let factor=bitcast<f32>(u32(13-e+127)<<23u);','  var units=i32(trunc(acc*factor));']
    lines += [f'  units+=i32(trunc(product{j}*factor));' for j in range(16)]
    lines += ['  acc=half_round(f32(units)/factor);']
    return source[:start]+'\n'.join(lines)+source[end:]

def windows_power_mode():
    result={}
    try:
        lib=ctypes.WinDLL('powrprof');kernel=ctypes.WinDLL('kernel32')
        kernel.LocalFree.argtypes=[ctypes.c_void_p];kernel.LocalFree.restype=ctypes.c_void_p
        for name in ('PowerGetActiveScheme',):
            pointer=ctypes.c_void_p();fn=getattr(lib,name)
            fn.restype=ctypes.c_uint32
            fn.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_void_p)] if name=='PowerGetActiveScheme' else [ctypes.POINTER(ctypes.c_void_p)]
            status=fn(None,ctypes.byref(pointer)) if name=='PowerGetActiveScheme' else fn(ctypes.byref(pointer))
            if status==0:
                result[name]=str(uuid.UUID(bytes_le=ctypes.string_at(pointer,16)));kernel.LocalFree(pointer)
            else:result[name]={'error_code':int(status)}
        import winreg
        values={}
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes') as key:
            for name in ('ActivePowerScheme','ActiveOverlayAcPowerScheme','ActiveOverlayDcPowerScheme'):
                try:values[name]=winreg.QueryValueEx(key,name)[0]
                except OSError:pass
        result['registry']=values
    except (OSError,AttributeError) as exc:result['error']=str(exc)
    return result

class PowerMonitor:
    def __init__(self,interval=.5):
        self.interval=interval;self.records=[];self.phase='setup';self.start=time.perf_counter();self.stop=threading.Event();self.lock=threading.Lock()
    def sample(self):
        start=time.perf_counter();value=power_status()
        with self.lock:self.records.append(dict(seconds=start-self.start,phase=self.phase,poll_host_ms=(time.perf_counter()-start)*1000,**value))
    def mark(self,phase):self.phase=phase;self.sample()
    def __enter__(self):
        self.sample()
        def loop():
            while not self.stop.wait(self.interval):self.sample()
        self.thread=threading.Thread(target=loop,daemon=True);self.thread.start();return self
    def __exit__(self,*args):self.stop.set();self.thread.join();self.sample()
    def summary(self):
        selected=[x for x in self.records if x['phase'] in ('warmup','measurement','measurement_end')]
        return dict(interval_seconds=self.interval,records=self.records,
            confirmed_ac_throughout=bool(selected and all(x.get('ACLineStatus')==1 for x in selected)),
            sampled_ac_states=sorted(set(x.get('ACLineStatus',255) for x in selected)))

def timed(block,period,seconds=15,runs=20,rotating=False,only=None,warmup_seconds=2):
    """Same command encode as baseline; query/tensor readback after total timer.

    Four query pools avoid a fast diagnostic overflowing the original 2048
    sample capacity. Every operation is completion-waited before it is counted.
    """
    d=block.device;capacity=2048
    pools=[(d.create_query_set(type='timestamp',count=4096),d.create_buffer(size=capacity*256,usage=wgpu.BufferUsage.QUERY_RESOLVE|wgpu.BufferUsage.COPY_SRC)) for _ in range(4)]
    encoding=[];submit=[];other=[];count=0
    mode=windows_power_mode()
    with PowerMonitor() as power:
        power.mark('warmup');start=time.perf_counter();warm_count=0
        while warm_count<3 or time.perf_counter()-start<warmup_seconds:
            d.queue.submit([block.encode(*pools[0],ring_index=warm_count if rotating else 0,only=only)]);d._poll_wait();warm_count+=1
        warm_ms=(time.perf_counter()-start)*1000
        power.mark('measurement');start=time.perf_counter()
        while count<runs or time.perf_counter()-start<seconds:
            pool,slot=divmod(count,capacity)
            if pool>=len(pools):raise RuntimeError('8192 samples exceeded; reduce duration')
            a=time.perf_counter();command=block.encode(*pools[pool],ring_index=count if rotating else 0,only=only,query_base=2*slot);b=time.perf_counter()
            d.queue.submit([command]);d._poll_wait();c=time.perf_counter()
            encoding.append((b-a)*1000);submit.append((c-b)*1000);count+=1;other.append((time.perf_counter()-c)*1000)
        elapsed=time.perf_counter()-start;power.mark('measurement_end')
        power.mark('readback');started=time.perf_counter();gpu=[]
        for i,(queries,resolved) in enumerate(pools):
            used=min(capacity,max(0,count-i*capacity))
            if used:
                raw=bytes(d.queue.read_buffer(resolved,0,(used-1)*256+16));ticks=np.ndarray((used,2),np.uint64,buffer=raw,strides=(256,8))
                gpu.extend(((ticks[:,1]-ticks[:,0]).astype(float)*period/1e6).tolist())
            queries.destroy();resolved.destroy()
        read_ms=(time.perf_counter()-started)*1000
    return dict(completed=count,elapsed_seconds=elapsed,elapsed_ms_per_completed=elapsed*1000/count,
        gpu_ms=distribution(gpu),submit_completion_ms=distribution(submit),encoding_ms=distribution(encoding),other_ms=distribution(other),
        reconciliation_residual_ms=elapsed*1000/count-sum(np.mean(v) for v in (encoding,submit,other)),
        power=power.summary(),windows_power_mode=mode,warmup_ms=warm_ms,warmup_completed=warm_count,
        query_readback_outside_ms=read_ms,ring_size=len(block.ring) if rotating else 1,
        samples=dict(gpu_ms=gpu,submit_completion_ms=submit,encoding_ms=encoding),
        scope='GPU timestamp of original resident encode path; submit includes completion/resolve; total includes encode, submit/completion and loop work. No tensor math/uploads/readbacks inside measurement. Power polling runs every 0.5 seconds, identically for all variants.')
