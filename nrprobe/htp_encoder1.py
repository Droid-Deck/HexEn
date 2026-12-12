"""Adapted pool0 + C32 blocks1/2 + pool/down candidate. No recovered parity."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from . import offline as o
from . import htp_block0 as b0
from .quant_ffn import encoding,quant,dequant,adapted,operation as elementwise
ROOT=o.ROOT;OUT=ROOT/'results/htp_encoder1'

def pool(x):
    n,h,w,c=x.shape
    return x.reshape(n,h//2,2,w//2,2,c).mean((2,4),dtype=np.float32)

def operation(kind,args,params,shape=None):
    if kind=='PoolAvg2d':return pool(args[0])
    if kind=='Pad':
        p=next(p for p in params if p['name']=='pad_amount');return np.pad(args[0],np.array(p['values']).reshape(-1,2))
    if kind in ('ElementWiseMaximum','ElementWiseMinimum','ElementWiseAbs'):return elementwise(kind,args)
    if kind=='Reshape':return args[0].reshape(shape)
    return b0.operation(kind,args,params)

def weights():
    a=o.StageView(o.MODEL,'preset-b');w={i:o.decode(a,i,32) for i in (1,2)};w['down']=o.matrix(a.tensor(2),o.layout(32)['end'],32,64)
    return w

def graph(raw,w,layout='v1'):
    if layout not in ('v1','prepad','guarded'):raise ValueError(layout)
    v={'input':np.asarray(raw,np.float32).reshape(1,320,320,32)};nodes=[];static=set()
    def const(name,x):v[name]=np.asarray(x,np.float32);static.add(name);return name
    def add(name,kind,inputs,params=(),shape=None):
        v[name]=operation(kind,[v[k] for k in inputs],params,shape);nodes.append(dict(name=name,type=kind,inputs=inputs,outputs=[name],params=list(params)));return name
    def avg(name,x):return add(name,'PoolAvg2d',[x],[b0.tensor_param('filter_size',[2,2]),b0.tensor_param('stride',[2,2]),b0.tensor_param('pad_amount',[0,0,0,0],[2,2]),b0.scalar('count_pad_for_edges',False,'bool'),b0.scalar('rounding_mode',0)])
    state=avg('pool0','input')
    for block,shift in ((1,0),(2,4)):
        p=f'b{block}_';ww=w[block]
        for name,key,shape in [('w1','w1',None),('w2','w2',None),('ffn_scale','ffn_scale',(1,1,1,32)),('qkv_weight','qkv',None),('projection_weight','projection',None),('temperature','temperature',(1,1,1,1)),('prior','prior',(1,1,64,64)),('attention_scale','attn_scale',(1,1,1,32))]:const(p+name,ww[key] if shape is None else ww[key].reshape(shape))
        for k,value in [('lo',-4),('hi',4),('cneg',-.055908203125),('ca',.447265625),('cb',.89453125)]:const(p+k,np.array([[[[value]]]],np.float32))
        ex=add(p+'expand','MatMul',[state,p+'w1']);lo=add(p+'clamp_lo','ElementWiseMaximum',[ex,p+'lo']);cl=add(p+'clamp','ElementWiseMinimum',[lo,p+'hi']);ab=add(p+'abs','ElementWiseAbs',[cl]);neg=add(p+'neg','ElementWiseMultiply',[ab,p+'cneg']);a=add(p+'p0','ElementWiseAdd',[neg,p+'ca']);a=add(p+'p1','ElementWiseMultiply',[cl,a]);a=add(p+'p2','ElementWiseAdd',[a,p+'cb']);a=add(p+'activation','ElementWiseMultiply',[ex,a]);contract=add(p+'contract','MatMul',[a,p+'w2']);res=add(p+'ffn_residual','ElementWiseMultiply',[state,p+'ffn_scale']);ffn=add(p+'ffn','ElementWiseAdd',[contract,res]);projection_input=ffn
        if shift and layout in ('prepad','guarded'):projection_input=add(p+'padded_ffn','Pad',[ffn],[b0.scalar('scheme',0),b0.tensor_param('pad_amount',[[0,0],[shift,shift],[shift,shift],[0,0]],[4,2]),b0.scalar('pad_constant_value',0.,'float')])
        qkv=add(p+'projected_qkv','MatMul',[projection_input,p+'qkv_weight'])
        extent=160+shift*2;windows=extent//8;count=windows**2
        if shift and layout=='guarded':
            guard=np.zeros((1,extent,extent,1),np.float32);guard[:,shift:shift+160,shift:shift+160]=1;const(p+'padding_guard',guard);qkv=add(p+'guarded_qkv','ElementWiseMultiply',[qkv,p+'padding_guard'])
        if shift and layout=='v1':qkv=add(p+'padded_qkv','Pad',[qkv],[b0.scalar('scheme',0),b0.tensor_param('pad_amount',[[0,0],[shift,shift],[shift,shift],[0,0]],[4,2]),b0.scalar('pad_constant_value',0.,'float')])
        shaped=add(p+'pack_shape','Reshape',[qkv],shape=[windows,8,windows,768]);tr=add(p+'pack_transpose','Transpose',[shaped],[b0.tensor_param('perm',[0,2,1,3])]);packed=add(p+'packed_qkv','Reshape',[tr],shape=[count,1,64,96])
        for i,k in enumerate(('q','k','v')):add(p+k,'StridedSlice',[packed],[b0.tensor_param('ranges',[[0,count,1],[0,1,1],[0,64,1],[32*i,32*(i+1),1]],[4,3],True)])
        q=add(p+'q_normal','L2Norm',[p+'q'],[b0.scalar('axis',3),b0.scalar('epsilon',1e-8,'float')]);k=add(p+'k_normal','L2Norm',[p+'k'],[b0.scalar('axis',3),b0.scalar('epsilon',1e-8,'float')]);q=add(p+'q_scaled','ElementWiseMultiply',[q,p+'temperature']);score=add(p+'scores','MatMul',[q,k],[b0.scalar('transpose_in1',True,'bool')]);score=add(p+'biased_scores','ElementWiseAdd',[score,p+'prior']);prob=add(p+'probability','Softmax',[score],[b0.scalar('axis',3),b0.scalar('beta',1.,'float')]);ctx=add(p+'context','MatMul',[prob,p+'v']);sh=add(p+'unpack_shape','Reshape',[ctx],shape=[windows,windows,8,256]);tr=add(p+'unpack_transpose','Transpose',[sh],[b0.tensor_param('perm',[0,2,1,3])]);att=add(p+'unpacked','Reshape',[tr],shape=[1,extent,extent,32])
        if shift:att=add(p+'attended','StridedSlice',[att],[b0.tensor_param('ranges',[[0,1,1],[shift,160+shift,1],[shift,160+shift,1],[0,32,1]],[4,3],True)])
        projection=add(p+'projection','MatMul',[att,p+'projection_weight']);res=add(p+'attention_residual','ElementWiseMultiply',[ffn,p+'attention_scale']);state=add(p+'raw','ElementWiseAdd',[projection,res])
    pooled=avg('pool1',state);const('down_weight',w['down']);add('down_raw','MatMul',[pooled,'down_weight'])
    return v,nodes,static

def independent_tail(y,w,shift):
    """Raster oracle normalizes before zero padding, independent of graph packing."""
    h,wd,c=y.shape;qkv=(y@w['qkv']).reshape(h,wd,3,32);q,k,val=(qkv[...,i,:] for i in range(3));q=q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-8)*w['temperature'][0];k=k/np.maximum(np.linalg.norm(k,axis=-1,keepdims=True),1e-8)
    arrays=[np.pad(z,((shift,shift),(shift,shift),(0,0))) for z in (q,k,val)];extent=h+2*shift;result=np.empty((extent,extent,32),np.float32)
    for row in range(0,extent,8):
        qw,kw,vw=[np.stack([z[row:row+8,col:col+8].reshape(64,32) for col in range(0,extent,8)]) for z in arrays];score=qw@kw.swapaxes(-1,-2)+w['prior'][0];e=np.exp(score-score.max(-1,keepdims=True));context=(e/e.sum(-1,keepdims=True))@vw
        for col in range(extent//8):result[row:row+8,col*8:col*8+8]=context[col].reshape(8,8,32)
    return result[shift:shift+h,shift:shift+wd]@w['projection']+y*w['attn_scale']

def independent(raw,w):
    raw=np.asarray(raw).reshape(320,320,32);x=(raw[0::2,0::2]+raw[0::2,1::2]+raw[1::2,0::2]+raw[1::2,1::2])*.25
    for block,shift in ((1,0),(2,4)):
        ffn=adapted(x.reshape(-1,32),w[block]).reshape(x.shape);x=independent_tail(ffn,w[block],shift)
    down=((x[0::2,0::2]+x[0::2,1::2]+x[1::2,0::2]+x[1::2,1::2])*.25)@w['down']
    return x,down

def make_encodings(ranges,nodes,static):
    enc={k:encoding(lo,hi,16,k.endswith(('_w1','_w2','_qkv_weight','_projection_weight')) or k=='down_weight') for k,(lo,hi) in ranges.items()};enc['input']=json.loads((ROOT/'results/htp_block0/tail_encodings_v3_a16.json').read_text())['block_raw']
    for block in (1,2):
        p=f'b{block}_';lo,hi=ranges[p+'projected_qkv'];peak=max(abs(lo),abs(hi));enc[p+'projected_qkv']=dict(encoding(-peak,peak,16),zero_point=32768,scale=float(np.float32(peak/32767)))
        for k in ('q_normal','k_normal'):enc[p+k]=encoding(-1,1,16)
        enc[p+'probability']=encoding(0,1,16)
    for node in nodes:
        if node['type'] in ('Reshape','Transpose','StridedSlice','Pad'):enc[node['name']]=enc[node['inputs'][0]].copy()
    return enc

def simulate(raw,w,enc):
    floating,nodes,static=graph(raw,w);v={k:dequant(quant(floating[k],enc[k]),enc[k]) for k in static|{'input'}};clips={}
    for node in nodes:
        key=node['name'];z=operation(node['type'],[v[k] for k in node['inputs']],node['params'],floating[key].shape);e=enc[key];q=np.rint(z.astype(np.float64)/e['scale'])+e['zero_point'];clips[key]=float(np.mean((q<e['min'])|(q>e['max'])));v[key]=dequant(quant(z,e),e)
    return v,clips

def export(folder,raw,w,enc,diagnostic=False,select=None,layout='v1',extra_outputs=()):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False);v,nodes,static=graph(raw,w,layout)
    outputs={'b2_raw','down_raw'};extra={'pool0','b1_ffn','b1_raw','b2_ffn','b2_q_normal','b2_probability','b2_unpacked','pool1'}
    if diagnostic:outputs|=extra
    outputs|=set(extra_outputs)
    if select:
        # Small separately validated sections, with real simulated preceding inputs.
        names,inputs,outputs=select;nodes=[n for n in nodes if n['name'] in names];used=set(inputs)|set(outputs)|{k for n in nodes for k in n['inputs']}|{n['name'] for n in nodes};v={k:z for k,z in v.items() if k in used};static &= used
    else:inputs={'input'}
    ids={};specs=[];lines=[]
    for key,z in v.items():
        role=1 if key in inputs else 2 if key in outputs else 3 if key in static else 0;e=enc[key];file=key+'.bin' if role in (1,3) else '-'
        if role in (1,3):quant(z,e).tofile(folder/file)
        ids[key]=len(ids);lines.append(' '.join(map(str,[key,role,e['bits'],int(e['signed']),e['scale'],e['zero_point'],z.ndim,*z.shape,file])));specs.append(dict(name=key,role=role,shape=list(z.shape),encoding=e))
    ops=[dict(name=n['name'],type=n['type'],inputs=[ids[k] for k in n['inputs']],outputs=[ids[n['name']]],params=n['params']) for n in nodes]
    (folder/'tensors.txt').write_text('\n'.join(lines)+'\n');(folder/'ops.txt').write_text('');(folder/'graph.json').write_text(json.dumps(ops,indent=2));(folder/'specs.json').write_text(json.dumps(specs,indent=2))
    if inputs=={'input'}:v['input'].astype(np.float32).tofile(folder/'input.f32')
    return specs
