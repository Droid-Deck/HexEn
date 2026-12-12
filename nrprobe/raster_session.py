"""Explicit experimental raster candidate; never selected by the frozen default."""
import json,time,uuid,subprocess
from pathlib import Path
from .htp_prefix import PrefixSession
from .htp_encoder2 import write
ROOT=Path(__file__).resolve().parents[1]
class RasterSession(PrefixSession):
    def __init__(self,output,variant='candidate'):
        if variant not in ['candidate','baseline']:raise ValueError('explicit candidate or baseline required')
        self.out=Path(output).resolve();self.out.mkdir(parents=True,exist_ok=False);self.pipe_name=r'\\.\pipe\nrprobe-raster-'+uuid.uuid4().hex
        old=ROOT/'results/block0_investigation';folder=old/'exports/spatial_candidate' if variant=='candidate' else ROOT/'results/htp_prefix/exports/block0';cache=old/'cache'/('spatial_candidate' if variant=='candidate' else 'D0')
        graphs=[dict(name=variant,folder=str(folder),cache=str(cache),graph_options={}),dict(name='encoder',folder=str(ROOT/'results/htp_prefix/exports/encoder'),cache=str(old/'cache/encoder'),graph_options={})]
        self.config=dict(mode='load',out=str(self.out/'native'),sdk=str(ROOT/'tooling/sdk/qairt/2.51.40.260930/lib/aarch64-windows-msvc'),graphs=graphs,pipe=self.pipe_name,service_job=dict(graphs=[variant,'encoder']))
        write(self.out/'config.json',self.config);self.log=(self.out/'native.log').open('wb');self.started=time.perf_counter();self.process=subprocess.Popen([str(ROOT/'native/qnn_optimization_prefix.exe'),str(self.out/'config.json')],cwd=ROOT,stdout=self.log,stderr=subprocess.STDOUT,creationflags=0x08000000)
        while not (self.out/'native/ready.json').exists():
            if self.process.poll() is not None:raise RuntimeError('raster session load failed; inspect native/result.json')
            if time.perf_counter()-self.started>60:self.process.terminate();raise TimeoutError('raster session load')
            time.sleep(.02)
        interfaces=json.loads((self.out/'native/ready.json').read_text())['outputs']
        assert [s['shape'] for s in interfaces]==[[1,320,320,32],[1,160,160,32],[1,80,80,64]]
        self.pipe=open(self.pipe_name,'r+b',buffering=0);self.startup_seconds=time.perf_counter()-self.started;self.requests=[]
