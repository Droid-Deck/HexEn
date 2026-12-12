"""SDK-backed QNN fallback experiment; never infers hardware limits from ORT rejection.

Uses the official converter, model library generator and qnn-net-run rather than
custom DSP op packages. A full QAIRT SDK and matching host compiler are required.
"""
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from .runtime import feed_for


def run(args):
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    sdk=Path(args.sdk).resolve();model=Path(args.model).resolve()
    target=args.target
    # Select the SDK tool directory explicitly; target DLL architecture must match net-run.
    tool_dir=sdk/'bin'/target
    converter=tool_dir/'qnn-onnx-converter'
    generator=tool_dir/'qnn-model-lib-generator'
    netrun=tool_dir/'qnn-net-run.exe'
    result={'status':'blocked','backend':args.backend,'sdk':str(sdk),'model':str(model),
            'target':target,'custom_op_packages':False,'steps':[],
            'timing_scope':'external tool wall time, never ORT-comparable steady-state latency'}
    try:
        if not sdk.is_dir(): raise FileNotFoundError(f'full QAIRT SDK missing: {sdk}')
        backend=Path(args.backend_library).resolve()
        if not backend.is_file(): raise FileNotFoundError(backend)
        python=args.converter_python or sys.executable
        library=Path(args.model_library).resolve() if args.model_library else None
        def execute(cmd,label):
            start=time.perf_counter()
            p=subprocess.run([str(x) for x in cmd],capture_output=True,timeout=300)
            (out/f'{label}.stdout.log').write_bytes(p.stdout);(out/f'{label}.stderr.log').write_bytes(p.stderr)
            result['steps'].append({'command':[str(x) for x in cmd],'returncode':p.returncode,
                                    'wall_ms':1000*(time.perf_counter()-start)})
            if p.returncode: raise RuntimeError(f'{label} failed; inspect logs')
        if library is None:
            if not converter.is_file() or not generator.is_file():
                raise FileNotFoundError(f'converter/model generator missing under {tool_dir}; choose installed SDK target')
            cpp=out/'model.cpp'
            execute([python,converter,'--input_network',model,'--output_path',cpp],'convert')
            # QNN generator target syntax differs from directory naming.
            target_map={'x86_64-windows-msvc':'windows-x86_64','aarch64-windows-msvc':'windows-aarch64',
                        'arm64x-windows-msvc':'windows-arm64x'}
            if target not in target_map: raise ValueError('unsupported Windows generator target; use --model-library')
            execute([python,generator,'-c',cpp,'-b',out/'model.bin','-o',out/'lib','-t',target_map[target]],'build')
            libs=list((out/'lib').rglob('*.dll'))
            if len(libs)!=1: raise RuntimeError('generated model DLL is ambiguous; retry with --model-library')
            library=libs[0]
        if not netrun.is_file(): raise FileNotFoundError(netrun)
        if not library.is_file(): raise FileNotFoundError(library)
        # Default net-run interface accepts float32 input files and converts internally.
        entries=[]
        for name,array in feed_for(model).items():
            raw=out/f'{name}.raw';array.astype(np.float32).tofile(raw)
            entries.append(f'{name}:={raw}')
        listing=out/'inputs.txt';listing.write_text(' '.join(entries)+'\n')
        execute([netrun,'--backend',backend,'--model',library,'--input_list',listing,
                 '--output_dir',out/'output','--profiling_level','detailed'],'net_run')
        result['status']='executed_requires_profile_analysis'
        result['precision_actual']='inspect SDK graph/profile; not established by command success'
    except Exception as exc:
        result['error']={'type':type(exc).__name__,'message':str(exc)}
    (out/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    if result['status']=='blocked': raise SystemExit(2)
