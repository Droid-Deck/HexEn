"""Experimental five-output persistent extension; frozen default remains intact."""
import time,json,uuid,subprocess,struct,inspect,hashlib
from pathlib import Path
import numpy as np
from . import htp_prefix as frozen,offline as o
from .htp_encoder2 import OUT,write
ROOT=o.ROOT
class ExtendedSession(frozen.PrefixSession):
    def __init__(self,output):
        self.out=Path(output).resolve();self.out.mkdir(parents=True,exist_ok=False);self.pipe_name=r'\\.\pipe\nrprobe-encoder2-'+uuid.uuid4().hex
        graphs=[dict(name=name,folder=str(ROOT/f'results/htp_prefix/exports/{name}' if name in ['block0','encoder'] else OUT/'exports'/name),cache=str(OUT/'cache'/name)) for name in ['block0','encoder','c64_guarded_norm']]
        self.config=dict(mode='load',out=str(self.out/'native'),sdk=str(ROOT/'tooling/sdk/qairt/2.51.40.260930/lib/aarch64-windows-msvc'),graphs=graphs,pipe=self.pipe_name,service_job=dict(graphs=['block0','encoder','c64_guarded_norm']))
        write(self.out/'config.json',self.config);self.log=(self.out/'native.log').open('wb');started=time.perf_counter();self.process=subprocess.Popen([str(ROOT/'native/encoder2_prefix.exe'),str(self.out/'config.json')],cwd=ROOT,stdout=self.log,stderr=subprocess.STDOUT,creationflags=0x08000000)
        while not (self.out/'native/ready.json').exists():
            if self.process.poll() is not None:raise RuntimeError('extended prefix load failed; see native/result.json')
            if time.perf_counter()-started>60:self.process.terminate();raise TimeoutError('extended prefix load')
            time.sleep(.02)
        self.interfaces=json.loads((self.out/'native/ready.json').read_text())['outputs'];assert len(self.interfaces)==5
        self.pipe=open(self.pipe_name,'r+b',buffering=0);self.startup_seconds=time.perf_counter()-started;self.requests=[]
    def execute(self,x):
        x=np.ascontiguousarray(x,dtype='<f4').reshape(320,320,32);started=time.perf_counter();self._write(struct.pack('<I',x.size));self._write(x);pack,api,deq,total=struct.unpack('<4d',self._read(32));values=[]
        for s in self.interfaces:
            shape=s['shape'];assert shape[0]==1;values.append(np.frombuffer(self._read(int(np.prod(shape))*4),dtype='<f4').reshape(shape[1:]).copy())
        row=dict(pack_ms=pack,api_completion_ms=api,dequant_ms=deq,native_complete_ms=total,python_request_response_seconds=time.perf_counter()-started);self.requests.append(row);return values,row

def suffix_source():
    source=frozen.suffix_source()
    changes=[('raw0,raw2,down,phase_mark','raw0,raw2,down,raw4,down1,phase_mark'),('phases=[2,0,0,0,0,0,1]','phases=[2,2,0,0,0,0,1]'),('skips={0:n.publish(raw2)};state=n.publish(down)','skips={0:n.publish(raw2),1:n.publish(raw4)};state=n.publish(down1)'),('if level==0:continue','if level<=1:continue')]
    for a,b in changes:
        if source.count(a)!=1:raise RuntimeError('frozen suffix extraction target changed')
        source=source.replace(a,b)
    return source

# Reuse the frozen recorder/timing/output wrapper; only the mechanically
# extracted starting boundary and the five retained output names change.
_lock_path = ROOT / 'docs' / 'research' / 'locks' / 'htp-prefix-sources-lock.json'
if not _lock_path.is_file():
    _lock_path = ROOT / 'htp-prefix-sources-lock.json'
lock=json.loads(_lock_path.read_text())
assert o.sha(Path(frozen.__file__))==lock['sources']['nrprobe\\htp_prefix.py']['sha256']
wrapper=inspect.getsource(frozen.replay).replace('def replay(','def replay_extended(').replace("['block0_raw','block2_raw','down0_raw']","['block0_raw','block2_raw','down0_raw','block4_raw','down1_raw']")
namespace=dict(vars(frozen));namespace['suffix_source']=suffix_source
exec(compile(wrapper,'<frozen prefix replay wrapper, extended boundaries>','exec'),namespace)
replay=namespace['replay_extended']
