"""Strict accelerator sessions, placement evidence and measured host-inclusive latency."""
import ctypes
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import statistics
import threading
import time
import numpy as np
import onnx
import onnxruntime as ort
import psutil

_dll_dirs = []
_registered = False


def is_arm_windows():
    if os.name != "nt": return False
    from ctypes import wintypes
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.IsWow64Process2.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_ushort), ctypes.POINTER(ctypes.c_ushort)]
    process, native = ctypes.c_ushort(), ctypes.c_ushort()
    ok = kernel.IsWow64Process2(kernel.GetCurrentProcess(),
                                              ctypes.byref(process), ctypes.byref(native))
    return bool(ok and native.value == 0xAA64)


def process_architecture():
    import struct
    import sys
    binary=Path(sys._base_executable).read_bytes()
    if binary[:2]!=b'MZ': return {'binary':str(sys._base_executable),'pe_machine':None}
    offset=struct.unpack_from('<I',binary,0x3c)[0]
    machine=struct.unpack_from('<H',binary,offset+4)[0]
    return {'binary':str(sys._base_executable),'pe_machine':hex(machine),
            'pe_architecture':{0x8664:'x64',0xaa64:'ARM64',0xa641:'ARM64EC'}.get(machine,'unknown')}


def register_qnn(library=None):
    global _registered
    import onnxruntime_qnn as qnn
    if library:
        path = Path(library).resolve()
    elif is_arm_windows() and process_architecture()['pe_architecture']=='x64':
        # 2.7.0 platform_loader chooses amd64 from platform.machine under emulation.
        path = Path(qnn.__file__).parent / "libs" / "arm64ec" / "onnxruntime_providers_qnn.dll"
    else:
        path = Path(qnn.get_library_path())
    if not path.is_file(): raise FileNotFoundError(path)
    if os.name == "nt":
        _dll_dirs.append(os.add_dll_directory(str(path.parent)))
        os.environ["PATH"] = str(path.parent) + os.pathsep + os.environ.get("PATH", "")
    if not _registered:
        ort.register_execution_provider_library("QNNExecutionProvider", str(path))
        _registered = True
    return path


def session(path, backend, profile_prefix=None, library=None, backend_path=None, options=None, allow_cpu=False, phase_callback=None, session_config=None, severity=2):
    so = ort.SessionOptions()
    so.log_severity_level = severity
    def phase(name):
        if phase_callback: phase_callback(name)
    for key,value in (session_config or {}).items(): so.add_session_config_entry(key,str(value))
    so.intra_op_num_threads = 4
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if profile_prefix:
        so.enable_profiling = True
        so.profile_file_prefix = str(profile_prefix)
    config = {"backend": backend, "cpu_fallback_disabled": backend != "cpu" and not allow_cpu}
    if backend == "cpu":
        return ort.InferenceSession(str(path),so,providers=["CPUExecutionProvider"]), config
    phase('provider_library_registration_start')
    lib = register_qnn(library)
    phase('provider_library_registration_complete')
    kind = ort.OrtHardwareDeviceType.NPU if backend == "htp" else ort.OrtHardwareDeviceType.GPU
    devices = [d for d in ort.get_ep_devices() if d.ep_name == "QNNExecutionProvider" and d.device.type == kind]
    if not devices: raise RuntimeError(f"no QNN {backend} device enumerated")
    phase('device_enumeration_complete')
    if not allow_cpu:
        so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    opts = dict(options or {})
    if backend == "htp":
        opts.setdefault("enable_htp_fp16_precision", "1")
        opts.setdefault("htp_performance_mode", "sustained_high_performance")
    if backend_path: opts["backend_path"] = str(Path(backend_path).resolve())
    so.add_provider_for_devices(devices,opts)
    config.update(library=str(lib), options=opts,
                  precision_actual="unknown: ORT profile identifies provider, not internal QNN arithmetic")
    phase('ort_session_construction_start')
    built=ort.InferenceSession(str(path),so)
    phase('ort_session_construction_complete')
    return built,config


def diagnose(path,backend,out):
    """Hybrid run ONLY for identifying rejected nodes; never used as timing evidence."""
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    result={'purpose':'placement diagnostic with CPU fallback allowed; not an accelerator-only benchmark',
            'backend':backend,'model':str(Path(path).resolve()),'cpu_fallback_disabled':False}
    try:
        opts={'dump_json_qnn_graph':'1','json_qnn_graph_dir':str(out),
              'enable_framework_op_trace':'1','framework_op_trace_dir':str(out)}
        s,config=session(path,backend,str(out/'diagnostic_profile'),options=opts,allow_cpu=True)
        s.run(None,feed_for(path))
        profile=s.end_profiling();events=json.loads(Path(profile).read_text())
        nodes=[{'name':e['name'],'op':e['args'].get('op_name'),'provider':e['args'].get('provider')}
               for e in events if e.get('cat')=='Node' and e.get('args',{}).get('provider')]
        result.update(status='diagnosed',nodes=nodes,
                      cpu_nodes=[n for n in nodes if n['provider']=='CPUExecutionProvider'],
                      qnn_partitions=[n for n in nodes if n['provider']=='QNNExecutionProvider'])
    except Exception as exc:
        result.update(status='failed',error=str(exc))
    (out/'placement.json').write_text(json.dumps(result,indent=2))
    return result


def feed_for(path, seed=3108):
    rng = np.random.default_rng(seed)
    model = onnx.load(path)
    constants = {v.name for v in model.graph.initializer}
    feed = {}
    for v in model.graph.input:
        if v.name in constants: continue
        t = v.type.tensor_type
        if any(not d.HasField("dim_value") for d in t.shape.dim):
            raise ValueError("static input shapes required")
        shape = [d.dim_value for d in t.shape.dim]
        feed[v.name] = rng.normal(0,0.2,shape).astype(np.float16 if t.elem_type == 10 else np.float32)
    return feed


def metrics(actual, expected, peak=None):
    a,b = np.asarray(actual,np.float64),np.asarray(expected,np.float64)
    if a.shape != b.shape: raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    finite = np.isfinite(a) & np.isfinite(b)
    if not np.all(finite):
        return {"finite":False,"nonfinite_count":int((~finite).sum())}
    error = np.abs(a-b)
    mse = float(np.mean((a-b)**2))
    result = {"finite":True,"max_abs":float(error.max(initial=0)),"mean_abs":float(error.mean()),
              "rmse":mse**0.5,"max_relative_floor_1e-6":float((error/np.maximum(np.abs(b),1e-6)).max(initial=0))}
    rms=float(np.sqrt(np.mean(b*b)))
    threshold=max(1e-6, rms*1e-3)
    eligible=np.abs(b)>=threshold
    relative=error[eligible]/np.abs(b[eligible])
    result.update(reference_rms=rms,normalized_rmse=mse**0.5/max(rms,1e-12),
        relative_policy='Exclude |reference| < max(1e-6, 0.001 * reference RMS); retain all elements in absolute metrics.',
        relative_threshold=threshold,relative_included_count=int(eligible.sum()),
        relative_excluded_fraction=float(1-eligible.mean()),
        relative_median=float(np.median(relative)) if relative.size else None,
        relative_p95=float(np.percentile(relative,95)) if relative.size else None,
        relative_max=float(relative.max()) if relative.size else None)
    result['signed_zero_mismatches']=int(np.count_nonzero((a==0)&(b==0)&(np.signbit(a)!=np.signbit(b))))
    aa,bb=np.asarray(actual),np.asarray(expected)
    result['bitwise_equal_same_dtype']=bool(aa.tobytes()==bb.tobytes()) if aa.dtype==bb.dtype else None
    if peak is not None:
        result["psnr_db"] = None if mse == 0 else float(10*np.log10(peak**2/mse))
    return result


def benchmark(path, backend, result_path, runs=30, warmup=5, seconds=0, feed=None, **kwargs):
    if runs < 1 or warmup < 0 or seconds < 0: raise ValueError("invalid run counts/duration")
    result_path = Path(result_path)
    result_path.parent.mkdir(parents=True,exist_ok=True)
    model = onnx.load(path)
    result = {"schema_version":1,"model":str(Path(path).resolve()),"model_sha256":__import__('hashlib').sha256(Path(path).read_bytes()).hexdigest(),
              "backend":backend,"metadata":{p.key:p.value for p in model.metadata_props},
              "declared_outputs":[o.name for o in model.graph.output],
              "diagnostic_outputs_exported":len(model.graph.output)>1,
              "python_architecture":platform.machine(),"python_binary":process_architecture(),"onnxruntime_version":ort.__version__,
              "timing_scope":"synchronous session.run: host submission + implicit copies + device + CPU output; excludes preprocessing/history/presentation",
              "transfer_ms":None,"device_only_ms":None,"transfer_reason":"not isolated by session.run; no zero-copy claim",
              "precision_actual":"unknown","requested_runs":runs,"requested_seconds":seconds}
    proc, peak = psutil.Process(), [psutil.Process().memory_info().rss]
    stop = threading.Event()
    def sample():
        while not stop.wait(.01): peak[0]=max(peak[0],proc.memory_info().rss)
    sampler = threading.Thread(target=sample,daemon=True)
    rss_before = proc.memory_info().rss
    sampler.start()
    sess = None
    try:
        start=time.perf_counter()
        sess, config = session(path,backend,str(result_path.with_suffix(''))+"_profile",**kwargs)
        result.update(config)
        result["session_creation_ms"]=(time.perf_counter()-start)*1000
        result["compilation_scope"]="session creation includes graph transform, backend finalize/compile and allocations; not a pure compiler timer"
        data=feed if feed is not None else feed_for(path)
        start=time.perf_counter()
        outputs=sess.run(None,data)
        result["first_run_ms"]=(time.perf_counter()-start)*1000
        warm=[]
        for _ in range(warmup):
            start=time.perf_counter(); sess.run(None,data); warm.append((time.perf_counter()-start)*1000)
        result["warmup_ms"]=warm
        profile=sess.end_profiling()
        events=json.loads(Path(profile).read_text())
        nodes=[e for e in events if e.get("cat")=="Node" and e.get("args",{}).get("provider")]
        providers=sorted({e["args"]["provider"] for e in nodes})
        unique={(e['name'],e['args']['provider'],e['args'].get('op_name')) for e in nodes}
        result["placement"]={"profile":profile,"providers":providers,
                              "nodes":[dict(name=name,provider=provider,op=op) for name,provider,op in sorted(unique)]}
        if backend!="cpu" and (not providers or any(p!="QNNExecutionProvider" for p in providers)):
            raise RuntimeError(f"accelerator-only placement not established: {providers}")
        result['ort_profiling_during_timed_runs']=False
        result['profiling_during_timed_runs']=str((kwargs.get('options') or {}).get('profiling_level','off'))!='off'
        start_all=time.perf_counter()
        samples=[]
        while len(samples)<runs or time.perf_counter()-start_all<seconds:
            start=time.perf_counter(); outputs=sess.run(None,data); samples.append((time.perf_counter()-start)*1000)
        result["latency_ms"]={"median":statistics.median(samples),"p95":float(np.percentile(samples,95)),
                               "min":min(samples),"max":max(samples),"samples":samples}
        result["sustained_elapsed_s"]=time.perf_counter()-start_all
        result["runs"]=len(samples)
        split=max(1,len(samples)//5)
        result['sustained_first_last_fifth_median_ms']={'first':statistics.median(samples[:split]),
                                                       'last':statistics.median(samples[-split:])}
        result['input_reuse']='same deterministic synthetic feature arrays unless --input supplied; no video quality measurement'
        if backend!="cpu":
            cpu,_=session(path,"cpu")
            ref=cpu.run(None,data)
            result["vs_cpu_same_approximation"]={o.name:metrics(a,b) for o,a,b in zip(sess.get_outputs(),outputs,ref)}
        result['output_validation']={'all_finite':all(bool(np.all(np.isfinite(v))) for v in outputs),
                                     'native_model_parity_tested':False}
        if not result['output_validation']['all_finite']:
            raise RuntimeError('nonfinite output; execution timing does not establish a valid numerical result')
        result["status"]="measured"
        np.savez_compressed(result_path.with_suffix('.outputs.npz'),**{o.name:v for o,v in zip(sess.get_outputs(),outputs)})
    except Exception as exc:
        result["status"]="failed"
        result["error"]={"type":type(exc).__name__,"message":str(exc)}
        result["failed_after_ms"]=(time.perf_counter()-start)*1000
        if sess is not None:
            try: result["failed_profile"]=sess.end_profiling()
            except Exception: pass
    finally:
        stop.set(); sampler.join()
        result["host_rss_bytes"]={"before":rss_before,"after":proc.memory_info().rss,"sampled_peak_10ms":peak[0]}
        result['host_rss_bytes']['scope']='entire process including compile and CPU comparison; not isolated device memory'
        result["device_memory_bytes"]=None
        result_path.write_text(json.dumps(result,indent=2,allow_nan=False))
    return result
