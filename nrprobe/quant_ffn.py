"""Native affine adaptation of the block-0 FFN, without E4 emulation.

All activations U8/U16 affine, weights S8 symmetric per tensor. Cubic retains
its real mathematical form; no half rounding or F13 seeded accumulation.
"""
import json,time
from pathlib import Path
import numpy as np
from . import numerics as n
from .offline import decode,MODEL,prepare,half
from .assets import StageView
from .image_features import lift,decode_lift,stats

OPS=[('expand','FullyConnected',['input','w1']),('clamp_lo','ElementWiseMaximum',['expand','lo']),('clamp','ElementWiseMinimum',['clamp_lo','hi']),('abs','ElementWiseAbs',['clamp']),('neg','ElementWiseMultiply',['abs','cneg']),('p0','ElementWiseAdd',['neg','ca']),('p1','ElementWiseMultiply',['clamp','p0']),('p2','ElementWiseAdd',['p1','cb']),('activation','ElementWiseMultiply',['expand','p2']),('contract','FullyConnected',['activation','w2']),('residual','ElementWiseMultiply',['input','skip_scale']),('output','ElementWiseAdd',['contract','residual'])]
def adapted(x,w,trace=False):
    v={'input':np.asarray(x,np.float32),'w1':w['w1'].T.copy(),'w2':w['w2'].T.copy(),'skip_scale':w['ffn_scale'][None,:], 'lo':np.array([[-4]],np.float32),'hi':np.array([[4]],np.float32),'cneg':np.array([[-.055908203125]],np.float32),'ca':np.array([[.447265625]],np.float32),'cb':np.array([[.89453125]],np.float32)}
    for name,op,ins in OPS:
        args=[v[k] for k in ins];v[name]=operation(op,args)
    return v if trace else v['output']
def operation(op,args):
    if op=='FullyConnected':return args[0]@args[1].T
    if op=='ElementWiseMaximum':return np.maximum(*args)
    if op=='ElementWiseMinimum':return np.minimum(*args)
    if op=='ElementWiseAbs':return np.abs(args[0])
    if op=='ElementWiseMultiply':return args[0]*args[1]
    if op=='ElementWiseAdd':return args[0]+args[1]
    raise ValueError(op)
def features(path,size=128):
    a=StageView(MODEL,'preset-b');proxy,padded,g=prepare(path,size)
    _,f=lift(padded,a.tensor(0),constant=1);f[...,11:13]=1
    return n.h(f@decode_lift(a.tensor(0))).reshape(-1,32)
def encoding(lo,hi,bits,signed=False):
    if signed:
        return dict(bits=8,signed=True,scale=float(max(abs(lo),abs(hi),1e-8)/127),zero_point=0,min=-127,max=127,granularity='per_tensor_symmetric')
    lo=min(0.,float(lo));hi=max(0.,float(hi));scale=np.float32(max(hi-lo,1e-8)/((1<<bits)-1))
    zp=int(np.clip(np.rint(-lo/scale),0,(1<<bits)-1))
    return dict(bits=bits,signed=False,scale=float(scale),zero_point=zp,min=0,max=(1<<bits)-1,granularity='per_tensor_affine')
def quant(x,e):
    return np.clip(np.rint(np.asarray(x,np.float64)/e['scale'])+e['zero_point'],e['min'],e['max']).astype(np.int8 if e['signed'] else np.uint16 if e['bits']==16 else np.uint8)
def dequant(q,e):return ((q.astype(np.float64)-e['zero_point'])*e['scale']).astype(np.float32)
def metric(a,b):
    a=np.asarray(a,np.float64);b=np.asarray(b,np.float64);err=b-a
    return dict(nrmse=float(np.sqrt(np.mean(err**2)/max(np.mean(a*a),1e-30))),rmse=float(np.sqrt(np.mean(err**2))),max_abs=float(np.max(np.abs(err))),bias=float(np.mean(err)))
def simulate(x,w,enc):
    floating=adapted(x,w,True);v={};saturation={};accumulators={}
    for key in ['input','w1','w2','skip_scale','lo','hi','cneg','ca','cb']:v[key]=quant(floating[key],enc[key])
    for key,op,ins in OPS:
        args=[dequant(v[k],enc[k]) for k in ins]
        if op=='FullyConnected':
            # FP64 matmul of integer values is exact for these shapes/ranges.
            ai=v[ins[0]].astype(np.float64)-enc[ins[0]]['zero_point'];bi=v[ins[1]].astype(np.float64)-enc[ins[1]]['zero_point']
            acc=ai@bi.T;accumulators[key]=dict(min=int(acc.min()),max=int(acc.max()),fits_int32=bool(np.max(np.abs(acc))<=2**31-1),model='exact integer dot, affine dequant then output RNE; HTP accumulator not observable')
            z=acc*(enc[ins[0]]['scale']*enc[ins[1]]['scale'])
        else:z=operation(op,args)
        e=enc[key];unclipped=np.rint(np.asarray(z,np.float64)/e['scale'])+e['zero_point'];saturation[key]=dict(clipped_fraction=float(np.mean((unclipped<e['min'])|(unclipped>e['max']))),endpoint_fraction=float(np.mean((unclipped<=e['min'])|(unclipped>=e['max']))))
        v[key]=quant(z,e)
    return dequant(v['output'],enc['output']),saturation,accumulators

def export(folder,x,w,enc,rows=102400,activation_only=False):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);v=adapted(x[:rows],w,True);ids={};tensor_lines=[];ops=[]
    names=['input','w1','w2','skip_scale','lo','hi','cneg','ca','cb']+[o[0] for o in OPS]
    selected=OPS
    if activation_only:
        names=['expand','lo','hi','cneg','ca','cb']+[o[0] for o in OPS[1:9]];selected=OPS[1:9]
    for key in names:
        e=enc[key];role=1 if key==('expand' if activation_only else 'input') else 2 if key==('activation' if activation_only else 'output') else 3 if key in ['w1','w2','skip_scale','lo','hi','cneg','ca','cb'] else 0
        a=v[key];dims=list(a.shape);file=key+'.bin' if role in (1,3) else '-'
        if role in (1,3):quant(a,e).tofile(folder/file)
        ids[key]=len(ids);tensor_lines.append(' '.join(map(str,[key,role,e['bits'],int(e['signed']),e['scale'],e['zero_point'],len(dims),*dims,file])))
    for key,op,ins in selected:ops.append(' '.join(map(str,[key,op,len(ins),*[ids[k] for k in ins],ids[key]])))
    (folder/'tensors.txt').write_text('\n'.join(tensor_lines)+'\n');(folder/'ops.txt').write_text('\n'.join(ops)+'\n');(folder/'encodings.json').write_text(json.dumps(enc,indent=2),encoding='utf-8')

def prepare_experiment(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);a=StageView(MODEL,'preset-b');w=decode(a,0,32,'pre');np.savez(root/'weights.npz',**w)
    corpus=Path(__file__).resolve().parents[1]/'assets/offline-scenes';records=json.loads((corpus/'provenance.json').read_text());ranges={};feature_inputs={}
    for scene in records:
        name=scene['scene'];x=features(corpus/f'{name}.png');feature_inputs[name]=x;np.save(root/(name+'_input.npy'),x)
        if scene['split']!='calibration':continue
        t=adapted(x,w,True)
        for key,value in t.items():
            lo,hi=float(value.min()),float(value.max());old=ranges.get(key,(lo,hi));ranges[key]=min(lo,old[0]),max(hi,old[1])
        print('calibrated',name,flush=True)
    for bits in (16,8):
        enc={key:encoding(lo,hi,bits,key in ('w1','w2')) for key,(lo,hi) in ranges.items()};base=root/f'a{bits}';base.mkdir(exist_ok=True)
        x=feature_inputs['chelsea'];export(base/'full',x,w,enc);export(base/'activation_only',x,w,enc,activation_only=True)
        report={}
        for name in ('chelsea','camera'):
            x=feature_inputs[name];floating=adapted(x,w);sim,sat,acc=simulate(x,w,enc);np.save(base/f'{name}_adapted.npy',floating);np.save(base/f'{name}_sim.npy',sim)
            report[name]=dict(adapted_to_simulation=metric(floating,sim),saturation=sat,accumulators=acc)
        (base/'simulation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print('exported',bits,flush=True)
    (root/'calibration.json').write_text(json.dumps(dict(scenes=records,ranges=ranges,geometry='128x128 resized proxy, recovered320x320 field',source='complete reference input preparation and packed FP16 encoder lift',limits='two calibration and two disjoint evaluation photos; preliminary feasibility, not representative game/sequence calibration',contract='native quantized raw input feeds BOTH expansion and residual scaling; no E4 publication. INT dot simulation, unseeded requantized contract then residual add; cubic real form preserved, all half rounding removed'),indent=2),encoding='utf-8')
