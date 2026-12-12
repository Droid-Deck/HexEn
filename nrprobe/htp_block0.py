"""Version1 explicit affine attention-tail candidate, no recovered-parity claim."""
import json
from pathlib import Path
import numpy as np
from . import offline as o
from .quant_ffn import encoding,quant,dequant,metric
ROOT=o.ROOT;OUT=ROOT/'results/htp_block0';BITS=16

def tensor_param(name,values,shape=None,signed=False):return dict(name=name,kind='tensor_i32' if signed else 'tensor_u32',values=np.asarray(values).reshape(-1).tolist(),shape=shape or [len(values)])
def scalar(name,value,kind='uint'):return dict(name=name,kind=kind,value=value)
def operation(kind,args,params):
    p={x['name']:x.get('value',x.get('values')) for x in params}
    if kind=='Convert':return args[0]
    if kind=='Reshape':return args[0].reshape(p['shape'])
    if kind=='Transpose':return args[0].transpose(p['perm'])
    if kind=='StridedSlice':return args[0][tuple(slice(a,b,c) for a,b,c in np.array(p['ranges']).reshape(-1,3))]
    if kind=='L2Norm':return args[0]/np.maximum(np.sqrt(np.sum(args[0]*args[0],axis=-1,keepdims=True)),np.float32(1e-8))
    if kind=='MatMul':return args[0]@(args[1].swapaxes(-1,-2) if p.get('transpose_in1') else args[1])
    if kind=='Softmax':
        x=args[0]-args[0].max(-1,keepdims=True);e=np.exp(x);return e/e.sum(-1,keepdims=True)
    if kind=='ElementWiseMultiply':return args[0]*args[1]
    if kind=='ElementWiseAdd':return args[0]+args[1]
    raise ValueError(kind)

def graph(y,w):
    v={'output':np.asarray(y,np.float32).reshape(1,320,320,32),'qkv_weight':w['qkv'].copy(),'projection_weight':w['projection'].copy(),'temperature':w['temperature'].reshape(1,1,1,1),'prior':w['prior'].reshape(1,1,64,64),'attention_scale':w['attn_scale'].reshape(1,1,1,32)};nodes=[]
    def add(name,kind,inputs,shape=None,params=()):
        ps=list(params);calc=ps+([dict(name='shape',value=shape)] if kind=='Reshape' else []);v[name]=operation(kind,[v[k] for k in inputs],calc);assert shape is None or list(v[name].shape)==shape
        nodes.append(dict(name=name,type=kind,inputs=inputs,outputs=[name],params=ps));return name
    add('interface_u16','Convert',['output'])
    add('projected_qkv','MatMul',['interface_u16','qkv_weight'])
    add('pack_shape','Reshape',['projected_qkv'],[40,8,40,768]);add('pack_transpose','Transpose',['pack_shape'],params=[tensor_param('perm',[0,2,1,3])]);add('packed_qkv','Reshape',['pack_transpose'],[1600,1,64,96])
    for i,k in enumerate(('q','k','v')):add(k,'StridedSlice',['packed_qkv'],params=[tensor_param('ranges',[[0,1600,1],[0,1,1],[0,64,1],[32*i,32*(i+1),1]],[4,3],True)])
    add('q_normal','L2Norm',['q'],params=[scalar('axis',3),scalar('epsilon',1e-8,'float')]);add('k_normal','L2Norm',['k'],params=[scalar('axis',3),scalar('epsilon',1e-8,'float')]);add('q_scaled','ElementWiseMultiply',['q_normal','temperature'])
    add('scores','MatMul',['q_scaled','k_normal'],params=[scalar('transpose_in1',True,'bool')]);add('biased_scores','ElementWiseAdd',['scores','prior']);add('probability','Softmax',['biased_scores'],params=[scalar('axis',3),scalar('beta',1.,'float')]);add('context','MatMul',['probability','v'])
    add('unpack_shape','Reshape',['context'],[40,40,8,256]);add('unpack_transpose','Transpose',['unpack_shape'],params=[tensor_param('perm',[0,2,1,3])]);add('attended','Reshape',['unpack_transpose'],[1,320,320,32]);add('projection','MatMul',['attended','projection_weight']);add('attention_residual','ElementWiseMultiply',['interface_u16','attention_scale']);add('block_raw','ElementWiseAdd',['projection','attention_residual'])
    return v,nodes

def independent_tail(y,w):
    """Direct raster-window oracle, independent of graph reshape/transpose program."""
    y=np.asarray(y,np.float32).reshape(320,320,32);p=y@w['qkv'];p=p.reshape(320,320,3,32);z=np.empty_like(y)
    # Window batches in spatial-raster order; no recovered physical-key permutation.
    for row in range(0,320,8):
        windows=np.stack([p[row:row+8,col:col+8].reshape(64,3,32) for col in range(0,320,8)])
        q,k,v=(windows[...,i,:] for i in range(3));q=q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-8)*w['temperature'][0];k=k/np.maximum(np.linalg.norm(k,axis=-1,keepdims=True),1e-8)
        scores=q@k.swapaxes(-1,-2)+w['prior'][0];e=np.exp(scores-scores.max(-1,keepdims=True));a=(e/e.sum(-1,keepdims=True))@v
        for col in range(40):z[row:row+8,col*8:col*8+8]=a[col].reshape(8,8,32)
    return z@w['projection']+y*w['attn_scale']

def encodings(ranges,nodes,bits=16):
    e={k:encoding(lo,hi,bits,k in ('qkv_weight','projection_weight')) for k,(lo,hi) in ranges.items()};e['output']=json.loads((ROOT/'results/quant_ffn/a8/full/encodings.json').read_text())['output']
    for k in ('q_normal','k_normal'):e[k]=encoding(-1,1,bits)
    e['probability']=encoding(0,1,bits)
    e['interface_u16']=dict(e['output'],bits=16,scale=float(np.float32(e['output']['scale']/257)),zero_point=e['output']['zero_point']*257,min=0,max=65535)
    # Installed HTP U16 x U16 MatMul requires matrix-B offset -32768.
    # V inherits this QKV encoding through the slice/layout views.
    peak=max(abs(ranges['projected_qkv'][0]),abs(ranges['projected_qkv'][1]));e['projected_qkv']=dict(encoding(-peak,peak,16),zero_point=32768,scale=float(np.float32(peak/32767)))
    for n in nodes:
        if n['type'] in ('Reshape','Transpose','StridedSlice'):e[n['name']]=e[n['inputs'][0]].copy()
    return e

def simulate(y,w,enc):
    floating,nodes=graph(y,w);v={k:dequant(quant(floating[k],enc[k]),enc[k]) for k in ('output','qkv_weight','projection_weight','temperature','prior','attention_scale')};clip={}
    for node in nodes:
        name=node['name'];params=node['params']+([dict(name='shape',value=list(floating[name].shape))] if node['type']=='Reshape' else []);z=operation(node['type'],[v[k] for k in node['inputs']],params);e=enc[name];q=np.rint(z.astype(np.float64)/e['scale'])+e['zero_point'];clip[name]=float(np.mean((q<e['min'])|(q>e['max'])));v[name]=dequant(quant(z,e),e)
    return v,clip

def export(folder,y,w,enc,joined=False,diagnostic=False,x=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False);v,nodes=graph(y,w);specs=[];ids={};lines=[];ops=[]
    if joined:
        base=ROOT/'results/quant_ffn/a8/nhwc';assert x is not None
        for line in (base/'tensors.txt').read_text().splitlines():
            f=line.split();name=f[0];role=int(f[1]);file=f[-1];e=dict(bits=int(f[2]),signed=bool(int(f[3])),scale=float(f[4]),zero_point=int(f[5]),min=0,max=255)
            if name=='output':f[1]='2' if diagnostic else '0'
            if role in (1,3):
                data=quant(np.asarray(x).reshape(1,320,320,32),e).tobytes() if role==1 else (base/file).read_bytes();(folder/file).write_bytes(data)
            ids[name]=len(ids);lines.append(' '.join(f));specs.append(dict(name=name,shape=list(map(int,f[7:-1])),encoding=e,role=int(f[1])))
        for line in (base/'ops.txt').read_text().splitlines():
            f=line.split();count=int(f[2]);ops.append(dict(name='ffn_'+f[0],type=f[1],inputs=list(map(int,f[3:3+count])),outputs=[int(f[3+count])],params=[]))
    for name,z in v.items():
        if name in ids:continue
        e=enc[name];role=1 if name=='output' else 3 if name in ('qkv_weight','projection_weight','temperature','prior','attention_scale') else 2 if name=='block_raw' or diagnostic and name in ('projected_qkv','q_normal','probability','context','projection') else 0
        file=name+'.bin' if role in (1,3) else '-'
        if role in (1,3):quant(z,e).tofile(folder/file)
        ids[name]=len(ids);lines.append(' '.join(map(str,[name,role,e['bits'],int(e['signed']),e['scale'],e['zero_point'],z.ndim,*z.shape,file])));specs.append(dict(name=name,shape=list(z.shape),encoding=e,role=role))
    for node in nodes:ops.append(dict(**{k:v for k,v in node.items() if k not in ('inputs','outputs')},inputs=[ids[k] for k in node['inputs']],outputs=[ids[k] for k in node['outputs']]))
    (folder/'tensors.txt').write_text('\n'.join(lines)+'\n');(folder/'ops.txt').write_text('');(folder/'graph.json').write_text(json.dumps(ops,indent=2));(folder/'specs.json').write_text(json.dumps(specs,indent=2));np.asarray(x if joined else y,np.float32).tofile(folder/'input.f32')
    return specs
