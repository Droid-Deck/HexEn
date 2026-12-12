"""Reusable native HTP process and mechanically retained frozen CPU suffix."""
import os,json,time,struct,subprocess,uuid,hashlib,textwrap
from pathlib import Path
import numpy as np
from PIL import Image
from . import offline as o, numerics as n, quality as q
from .image_features import lift,decode_lift
ROOT=o.ROOT;OUT=ROOT/'results/htp_prefix'
FROZEN_QUALITY_SHA='3233581d246374251d5675ba8fef09be7dbb2935755ed9a864eccffbbb5a8173'
SHAPES=[(320,320,32),(160,160,32),(80,80,64)]

class PrefixSession:
    """One process/context set over a byte pipe. All three outputs copied to Python.

    Named-pipe input/output transport is measured separately from native hostfed
    execution. It is a real copy/transport boundary, not device shared memory.
    """
    def __init__(self,output,implementation='sequential',cache=None):
        self.out=Path(output).resolve();self.out.mkdir(parents=True,exist_ok=False)
        self.pipe_name=r'\\.\pipe\nrprobe-prefix-'+uuid.uuid4().hex
        self.config=dict(mode='load',implementation=implementation,cache=str(Path(cache or OUT/'cache_service').resolve()),exports=str(OUT/'exports'),sdk=str(ROOT/'tooling/sdk/qairt/2.51.40.260930/lib/aarch64-windows-msvc'),out=str(self.out/'native'),pipe=self.pipe_name)
        q.write(self.out/'config.json',self.config);self.log=(self.out/'native.log').open('wb');self.started=time.perf_counter()
        self.process=subprocess.Popen([str(ROOT/'native/htp_prefix.exe'),str(self.out/'config.json')],cwd=ROOT,stdout=self.log,stderr=subprocess.STDOUT,creationflags=0x08000000)
        deadline=time.perf_counter()+60
        while not (self.out/'native/ready.json').exists():
            if self.process.poll() is not None:raise RuntimeError(f'prefix load failed: {self.out}/native/result.json')
            if time.perf_counter()>deadline:self.process.terminate();raise TimeoutError('prefix startup')
            time.sleep(.02)
        self.pipe=open(self.pipe_name,'r+b',buffering=0);self.startup_seconds=time.perf_counter()-self.started;self.requests=[]
    def _write(self,data):
        view=memoryview(data).cast('B')
        while len(view):
            count=self.pipe.write(view)
            if not count:raise EOFError('prefix pipe write')
            view=view[count:]
    def _read(self,count):
        b=bytearray(count);view=memoryview(b)
        while len(view):
            got=self.pipe.readinto(view)
            if not got:raise EOFError('prefix pipe read')
            view=view[got:]
        return b
    def execute(self,x):
        x=np.ascontiguousarray(x,dtype='<f4').reshape(SHAPES[0]);start=time.perf_counter()
        self._write(struct.pack('<I',x.size));self._write(x);pack,api,deq,total=struct.unpack('<4d',self._read(32))
        values=[np.frombuffer(self._read(int(np.prod(shape))*4),dtype='<f4').reshape(shape).copy() for shape in SHAPES]
        row=dict(pack_ms=pack,api_completion_ms=api,dequant_ms=deq,native_complete_ms=total,python_request_response_seconds=time.perf_counter()-start)
        self.requests.append(row);return values,row
    def close(self):
        if not getattr(self,'pipe',None):return
        self._write(struct.pack('<I',0));self.pipe.close();self.pipe=None
        self.process.wait(timeout=30);self.log.close();q.write(self.out/'session.json',dict(startup_seconds=self.startup_seconds,requests=self.requests,config=self.config))
        if self.process.returncode:raise RuntimeError('prefix service failed')
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

def prepare(source,size):
    proxy,padded,g=q.prepare(source,size)
    if g['field']!=[320,320]:raise ValueError('Frozen prefix requires a 320x320 working field')
    a=o.StageView(o.MODEL,'preset-b');_,features=lift(padded,a.tensor(0),constant=1);features[...,11:13]=1
    x=n.h(features@decode_lift(a.tensor(0)))
    return proxy,x,g

def suffix_source():
    """Extract exact operator expressions from the locked runner, skip blocks0-2.

    No reimplementation of block math: the original execute helper and suffix
    statements are compiled unchanged, with timing calls between whole phases.
    Fail closed if the frozen source changes.
    """
    path=ROOT/'nrprobe/quality.py';source=path.read_text()
    if o.sha(path)!=FROZEN_QUALITY_SHA:raise RuntimeError('frozen downstream source changed')
    execute=textwrap.dedent(source[source.index('    def execute(b,'):source.index('    adapter,raw=execute(0,')])
    tail=textwrap.dedent(source[source.index('    for level,(first,last,c)'):source.index("    put('raw_rgb',unclipped)")])
    first="for level,(first,last,c) in enumerate([(1,2,32),(3,4,64),(5,6,128),(7,8,256),(9,10,512)]):\n"
    assert tail.count(first)==1;tail=tail.replace(first,first+'    if level==0:continue\n')
    tail=tail.replace('for b in range(11,19):',"phase_mark('remaining_encoder')\nfor b in range(11,19):")
    tail=tail.replace("rec=a.tensor(19);", "phase_mark('bottleneck')\nrec=a.tensor(19);")
    tail=tail.replace('head=put(\'head\',o.mm(raw,o.head_matrix(rec)));unclipped,display=o.compose(proxy,head)',"head=put('head',o.mm(raw,o.head_matrix(rec)))\nphase_mark('decoder_head')\nunclipped,display=o.compose(proxy,head)\nphase_mark('composition')")
    prelude="""phases=[2,0,0,0,0,0,1];ffn=None
def put(name,value,level=6,domain='raw'):
    r.put(name,value,level,domain);return value
"""
    instrument="""frozen_execute=execute
def execute(b,state,c,level,kind='standard',raw=None):
    start=time.perf_counter();result=frozen_execute(b,state,c,level,kind,raw)
    stages.append(dict(stage=b,shape=list(result[1].shape),backend='frozen CPU reference',seconds=time.perf_counter()-start));return result
adapter=n.publish(raw0);skips={0:n.publish(raw2)};state=n.publish(down)
"""
    body=prelude+execute+instrument+tail+'\nreturn head,unclipped,display\n'
    return 'def core(a,r,proxy,x,g,raw0,raw2,down,phase_mark,stages):\n'+textwrap.indent(body,'    ')

def replay(proxy,x,g,values,output,size):
    replay_started=time.perf_counter()
    out=Path(output);out.mkdir(parents=True,exist_ok=False);times={};stages=[];last=time.perf_counter()
    class TimedRecorder(q.Recorder):
        seconds=0
        def put(self,*args,**kwargs):
            t=time.perf_counter();super().put(*args,**kwargs);self.seconds+=time.perf_counter()-t
    r=TimedRecorder(out,size)
    def mark(name):
        nonlocal last
        current=time.perf_counter();times[name]=current-last;last=current
    namespace=dict(o=o,n=n,np=np,time=time);code=suffix_source();exec(compile(code,'<locked quality.py suffix>','exec'),namespace)
    (out/'executed_suffix.py').write_text(code)
    a=o.StageView(o.MODEL,'preset-b');last=time.perf_counter();start=last
    times['suffix_setup']=last-replay_started
    head,raw,display=namespace['core'](a,r,proxy,x,g,*values,mark,stages)
    t=time.perf_counter()
    for name,value in [('head',head),('raw_rgb',raw),('display_rgb',display),('input_proxy',proxy)]:np.save(out/(name+'.npy'),value)
    for name,value in zip(['block0_raw','block2_raw','down0_raw'],values):np.save(out/(name+'.npy'),value)
    Image.fromarray(np.rint(display*255).astype('uint8')).save(out/'output.png');Image.fromarray(np.rint(proxy*255).astype('uint8')).save(out/'input.png')
    times['final_output_write']=time.perf_counter()-t;times['suffix_core_wall']=time.perf_counter()-start;times['suffix_wall']=time.perf_counter()-replay_started;times['recorder_nested_seconds']=r.seconds
    q.write(out/'timing.json',times);q.write(out/'block_timing.json',stages)
    q.write(out/'complete.json',dict(frozen_quality_sha256=FROZEN_QUALITY_SHA,generated_suffix_sha256=hashlib.sha256(code.encode()).hexdigest(),head_sha256=q.digest(head),raw_rgb_sha256=q.digest(raw),times=times,native_parity=False,visual_acceptance=False,temporal_acceptance=False))
    return times
