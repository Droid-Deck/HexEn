"""Bounded C64 expert encoder adaptation and shape-correct frozen C32 exports.

All new code is separate from the frozen prefix/reference implementations.
"""
from pathlib import Path
from collections import Counter
import json,copy,hashlib,shutil
import numpy as np
from . import offline as o,htp_block0 as b0,htp_encoder1 as e1
from .quant_ffn import quant,dequant,encoding,metric
ROOT=o.ROOT;OUT=ROOT/'results/htp_encoder2_scaling'
def write(p,x):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n')
def cubic(x):
    z=np.clip(x,-4,4);return x*(z*(np.abs(z)*np.float32(-.055908203125)+np.float32(.447265625))+np.float32(.89453125))
def weights():
    a=o.StageView(o.MODEL,'preset-b');w={b:o.decode(a,b,64) for b in [3,4]};w['down']=o.matrix(a.tensor(4),o.layout(64)['end'],64,128);return w
def op(kind,args,params,shape=None):
    if kind=='Concat':return np.concatenate(args,axis=next(p['value'] for p in params if p['name']=='axis'))
    return e1.operation(kind,args,params,shape)

def graph(x,w,normalization_guard=False):
    """Two explicit 64→128→32 expert paths, concatenate, learned64→64 mix."""
    v={'input':np.asarray(x,np.float32).reshape(1,80,80,64)};nodes=[];static=set()
    def const(name,z):v[name]=np.asarray(z,np.float32);static.add(name);return name
    def add(name,kind,inputs,params=(),shape=None):
        v[name]=op(kind,[v[k] for k in inputs],params,shape);nodes.append(dict(name=name,type=kind,inputs=inputs,outputs=[name],params=list(params)));return name
    state='input'
    for block,shift in [(3,0),(4,4)]:
        p=f'b{block}_';ww=w[block]
        for name,key,shape in [('ffn_scale','ffn_scale',(1,1,1,64)),('mix_weight','w3',None),('qkv_weight','qkv',None),('projection_weight','projection',None),('temperature','temperature',(1,2,1,1)),('prior','prior',(1,2,64,64)),('attention_scale','attn_scale',(1,1,1,64))]:const(p+name,ww[key] if shape is None else ww[key].reshape(shape))
        for name,value in [('lo',-4),('hi',4),('cneg',-.055908203125),('ca',.447265625),('cb',.89453125)]:const(p+name,np.array([[[[value]]]],np.float32))
        experts=[]
        for i,(a,b) in enumerate(ww['experts']):
            k=p+f'e{i}_';const(k+'w1',a);const(k+'w2',b);z=add(k+'expand','MatMul',[state,k+'w1']);cl=add(k+'clamp_lo','ElementWiseMaximum',[z,p+'lo']);cl=add(k+'clamp','ElementWiseMinimum',[cl,p+'hi']);ab=add(k+'abs','ElementWiseAbs',[cl]);t=add(k+'neg','ElementWiseMultiply',[ab,p+'cneg']);t=add(k+'p0','ElementWiseAdd',[t,p+'ca']);t=add(k+'p1','ElementWiseMultiply',[cl,t]);t=add(k+'p2','ElementWiseAdd',[t,p+'cb']);t=add(k+'activation','ElementWiseMultiply',[z,t]);experts.append(add(k+'contract','MatMul',[t,k+'w2']))
        cat=add(p+'experts','Concat',experts,[b0.scalar('axis',3)]);mixed=add(p+'mixed','MatMul',[cat,p+'mix_weight']);res=add(p+'ffn_residual','ElementWiseMultiply',[state,p+'ffn_scale']);ffn=add(p+'ffn','ElementWiseAdd',[mixed,res]);projection_input=ffn
        if shift:projection_input=add(p+'padded_ffn','Pad',[ffn],[b0.scalar('scheme',0),b0.tensor_param('pad_amount',[[0,0],[4,4],[4,4],[0,0]],[4,2]),b0.scalar('pad_constant_value',0.,'float')])
        qkv=add(p+'projected_qkv','MatMul',[projection_input,p+'qkv_weight']);extent=80+2*shift;nh=extent//8;count=nh*nh
        if shift:
            guard=np.zeros((1,extent,extent,1),np.float32);guard[:,4:84,4:84]=1;const(p+'padding_guard',guard);qkv=add(p+'guarded_qkv','ElementWiseMultiply',[qkv,p+'padding_guard'])
        z=add(p+'pack_shape','Reshape',[qkv],shape=[nh,8,nh,1536]);z=add(p+'pack_transpose','Transpose',[z],[b0.tensor_param('perm',[0,2,1,3])]);z=add(p+'token_heads','Reshape',[z],shape=[count,64,2,96]);z=add(p+'packed_qkv','Transpose',[z],[b0.tensor_param('perm',[0,2,1,3])])
        for i,k in enumerate(['q','k','v']):add(p+k,'StridedSlice',[z],[b0.tensor_param('ranges',[[0,count,1],[0,2,1],[0,64,1],[32*i,32*(i+1),1]],[4,3],True)])
        guarded=shift and normalization_guard
        q=add(p+('q_normal_before_guard' if guarded else 'q_normal'),'L2Norm',[p+'q'],[b0.scalar('axis',3),b0.scalar('epsilon',1e-8,'float')]);k=add(p+('k_normal_before_guard' if guarded else 'k_normal'),'L2Norm',[p+'k'],[b0.scalar('axis',3),b0.scalar('epsilon',1e-8,'float')])
        if guarded:
            mask=guard.reshape(nh,8,nh,8,1).transpose(0,2,1,3,4).reshape(count,1,64,1);const(p+'normalization_guard',mask)
            q=add(p+'q_normal','ElementWiseMultiply',[q,p+'normalization_guard']);k=add(p+'k_normal','ElementWiseMultiply',[k,p+'normalization_guard'])
        q=add(p+'q_scaled','ElementWiseMultiply',[q,p+'temperature']);score=add(p+'scores','MatMul',[q,k],[b0.scalar('transpose_in1',True,'bool')]);score=add(p+'biased_scores','ElementWiseAdd',[score,p+'prior']);prob=add(p+'probability','Softmax',[score],[b0.scalar('axis',3),b0.scalar('beta',1.,'float')]);z=add(p+'context','MatMul',[prob,p+'v']);z=add(p+'context_tokens','Transpose',[z],[b0.tensor_param('perm',[0,2,1,3])]);z=add(p+'unpack_shape','Reshape',[z],shape=[nh,nh,8,512]);z=add(p+'unpack_transpose','Transpose',[z],[b0.tensor_param('perm',[0,2,1,3])]);z=add(p+'unpacked','Reshape',[z],shape=[1,extent,extent,64])
        if shift:z=add(p+'attended','StridedSlice',[z],[b0.tensor_param('ranges',[[0,1,1],[4,84,1],[4,84,1],[0,64,1]],[4,3],True)])
        z=add(p+'projection','MatMul',[z,p+'projection_weight']);res=add(p+'attention_residual','ElementWiseMultiply',[ffn,p+'attention_scale']);state=add(p+'raw','ElementWiseAdd',[z,res])
    z=add('pool1','PoolAvg2d',[state],[b0.tensor_param('filter_size',[2,2]),b0.tensor_param('stride',[2,2]),b0.tensor_param('pad_amount',[0,0,0,0],[2,2]),b0.scalar('count_pad_for_edges',False,'bool'),b0.scalar('rounding_mode',0)]);const('down_weight',w['down']);add('down_raw','MatMul',[z,'down_weight']);return v,nodes,static

def independent_attention(y,w,phase):
    """Raster loops and per-head arrays, independent of graph packing."""
    h,wd,c=y.shape;heads=c//32;shift=4 if phase==1 else 0
    projected=(y@w['qkv']).reshape(h,wd,heads,3,32);a=[projected[...,i,:] for i in range(3)]
    a[0]=a[0]/np.maximum(np.linalg.norm(a[0],axis=-1,keepdims=True),1e-8)*w['temperature'].reshape(1,1,heads,1);a[1]=a[1]/np.maximum(np.linalg.norm(a[1],axis=-1,keepdims=True),1e-8)
    a=[np.pad(z,((shift,shift),(shift,shift),(0,0),(0,0))) for z in a];hh,ww=a[0].shape[:2];out=np.empty((hh,ww,c),np.float32)
    for row in range(0,hh,8):
        q,k,v=[np.stack([z[row:row+8,col:col+8].reshape(64,heads,32).transpose(1,0,2) for col in range(0,ww,8)]) for z in a]
        scores=q@k.swapaxes(-1,-2)+w['prior'][None];p=np.exp(scores-scores.max(-1,keepdims=True));z=(p/p.sum(-1,keepdims=True))@v
        for j in range(ww//8):out[row:row+8,j*8:j*8+8]=z[j].transpose(1,0,2).reshape(8,8,c)
    return out[shift:shift+h,shift:shift+wd]@w['projection']+y*w['attn_scale']
def independent(x,w):
    state=np.asarray(x,np.float32).reshape(80,80,64)
    for b,phase in [(3,0),(4,1)]:
        ww=w[b];paths=[cubic(state@a)@bb for a,bb in ww['experts']];y=np.concatenate(paths,-1)@ww['w3']+state*ww['ffn_scale'];state=independent_attention(y,ww,phase)
    return state,e1.pool(state[None])[0]@w['down']

def make_encodings(ranges,nodes,static):
    enc={k:encoding(lo,hi,16,k.endswith(('_w1','_w2','_mix_weight','_qkv_weight','_projection_weight')) or k=='down_weight') for k,(lo,hi) in ranges.items()}
    enc['input']=json.loads((ROOT/'results/htp_encoder1/encodings_guarded.json').read_text())['down_raw']
    for b in [3,4]:
        p=f'b{b}_';peak=max(abs(x) for x in ranges[p+'projected_qkv']);enc[p+'projected_qkv']=dict(encoding(-peak,peak,16),scale=float(np.float32(peak/32767)),zero_point=32768)
        if b==4:enc[p+'guarded_qkv']=enc[p+'projected_qkv'].copy()
        for k in ['q_normal','k_normal']:enc[p+k]=encoding(-1,1,16)
        enc[p+'probability']=encoding(0,1,16)
    for node in nodes:
        if node['type'] in ['Reshape','Transpose','StridedSlice','Pad']:enc[node['name']]=enc[node['inputs'][0]].copy()
    return enc

def export(folder,v,nodes,static,enc,outputs,diagnostic=()):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False);ids={};specs=[];lines=[];outputs=set(outputs)|set(diagnostic)
    for name,z in v.items():
        e=enc[name];role=1 if name=='input' else 2 if name in outputs else 3 if name in static else 0;file=name+'.bin' if role in [1,3] else '-'
        if role in [1,3]:quant(z,e).tofile(folder/file)
        ids[name]=len(specs);specs.append(dict(name=name,role=role,shape=list(z.shape),encoding=e));lines.append(' '.join(map(str,[name,role,e['bits'],int(e['signed']),e['scale'],e['zero_point'],z.ndim,*z.shape,file])))
    write(folder/'graph.json',[dict(n,inputs=[ids[k] for k in n['inputs']],outputs=[ids[k] for k in n['outputs']]) for n in nodes]);write(folder/'specs.json',specs);(folder/'tensors.txt').write_text('\n'.join(lines)+'\n');(folder/'ops.txt').write_text('');v['input'].astype('<f4').tofile(folder/'input.f32');identity(folder)
def identity(folder):
    files={str(p.resolve()):o.sha(p) for p in Path(folder).iterdir() if p.is_file() and p.name not in ['identity.json','input.bin','input.f32']}
    old=json.loads((ROOT/'results/htp_prefix/exports/block0/identity.json').read_text());files.update({p:h for p,h in old['files'].items() if '/assets/' in p.replace('\\','/')})
    write(Path(folder)/'identity.json',dict(schema=1,files=files,options=dict(backend='HTP only',layout='contiguous NHWC, explicit head/window permutations',graph_config='QNN defaults'),interfaces=[s for s in json.loads((Path(folder)/'specs.json').read_text()) if s['role'] in [1,2]]))

class Program:
    def __init__(self,folder):
        self.folder=Path(folder);self.specs=json.loads((self.folder/'specs.json').read_text());self.nodes=json.loads((self.folder/'graph.json').read_text());self.static={}
        for s,line in zip(self.specs,(self.folder/'tensors.txt').read_text().splitlines()):
            if s['role']==3:
                e=s['encoding'];dtype=np.int8 if e['signed'] else np.uint16 if e['bits']==16 else np.uint8;self.static[s['name']]=dequant(np.fromfile(self.folder/line.split()[-1],dtype),e).reshape(s['shape'])
    def run(self,x,quantized=True,static_override=None,capture=()):
        specs=self.specs;v={k:z for k,z in (static_override or self.static).items()};inp=next(s for s in specs if s['role']==1);x=np.asarray(x,np.float32).reshape(inp['shape']);v[inp['name']]=dequant(quant(x,inp['encoding']),inp['encoding']) if quantized else x;clips={};ranges={};keep=set(capture)|{s['name'] for s in specs if s['role']==2};uses=Counter(i for node in self.nodes for i in node['inputs'])
        for node in self.nodes:
            names=[specs[i]['name'] for i in node['inputs']];s=specs[node['outputs'][0]];name=s['name'];z=op(node['type'],[v[k] for k in names],node['params'],s['shape']);assert list(z.shape)==s['shape'],(name,z.shape,s['shape']);ranges[name]=[float(z.min()),float(z.max())]
            if quantized:
                e=s['encoding'];q=np.rint(z.astype(np.float64)/e['scale'])+e['zero_point'];clips[name]=float(np.mean((q<e['min'])|(q>e['max'])));z=dequant(quant(z,e),e)
            v[name]=z
            for i,k in zip(node['inputs'],names):
                uses[i]-=1
                if uses[i]==0 and k not in keep and k not in self.static:v.pop(k,None)
        return {k:v[k] for k in keep},clips,ranges

def resize_frozen(template,folder,field):
    """Regenerate only shape-dependent views/ranges and geometric guard bytes."""
    template=Path(template);folder=Path(folder);folder.mkdir(parents=True,exist_ok=False);ss=json.loads((template/'specs.json').read_text());old=copy.deepcopy(ss);nodes=json.loads((template/'graph.json').read_text());lines=(template/'tensors.txt').read_text().splitlines();h,w=field[1],field[0];ss[0]['shape']=[1,h,w,32];windows={}
    if any(s['name']=='pool0' for s in ss):
        guard=next(s for s in ss if s['name']=='b2_padding_guard');guard['shape']=[1,h//2+8,w//2+8,1]
    for node in nodes:
        inp=[ss[i]['shape'] for i in node['inputs']];out=ss[node['outputs'][0]];name=node['name'];kind=node['type'];p={j['name']:j for j in node['params']}
        if kind=='Reshape':
            if name.endswith('pack_shape') and not name.endswith('unpack_shape'):
                nh,nw=inp[0][1]//8,inp[0][2]//8;stem=name[:-len('pack_shape')];windows[stem]=(nh,nw);shape=[nh,8,nw,768]
            elif name.endswith('packed_qkv'):
                nh,nw=windows[name[:-len('packed_qkv')]];shape=[nh*nw,1,64,96]
            elif name.endswith('unpack_shape'):
                nh,nw=windows[name[:-len('unpack_shape')]];shape=[nh,nw,8,256]
            else:shape=[1,inp[0][0]*8,inp[0][2]*8,32]
        elif kind=='Transpose':shape=[inp[0][i] for i in p['perm']['values']]
        elif kind=='StridedSlice':
            rr=np.array(p['ranges']['values']).reshape(4,3);before=old[node['inputs'][0]]['shape']
            for axis in range(4):
                if rr[axis,1]==before[axis]:rr[axis,1]=inp[0][axis]
                elif rr[axis,0]==4 and rr[axis,1]==before[axis]-4:rr[axis,1]=inp[0][axis]-4
            p['ranges']['values']=rr.reshape(-1).tolist();shape=[len(range(*map(int,r))) for r in rr]
        elif kind=='PoolAvg2d':shape=[inp[0][0],inp[0][1]//2,inp[0][2]//2,inp[0][3]]
        elif kind=='Pad':shape=(np.asarray(inp[0])+np.array(p['pad_amount']['values']).reshape(4,2).sum(1)).tolist()
        elif kind=='MatMul':shape=list(np.broadcast_shapes(tuple(inp[0][:-2]),tuple(inp[1][:-2])))+[inp[0][-2],inp[1][-2] if p.get('transpose_in1',{}).get('value') else inp[1][-1]]
        else:shape=list(np.broadcast_shapes(*[tuple(s) for s in inp]))
        out['shape']=shape
    for i,(s,line) in enumerate(zip(ss,lines)):
        parts=line.split();parts[7:7+int(parts[6])]=list(map(str,s['shape']));lines[i]=' '.join(parts)
        if s['role']==3:
            if s['name']=='b2_padding_guard':
                z=np.zeros(s['shape'],np.float32);z[:,4:-4,4:-4]=1;quant(z,s['encoding']).tofile(folder/parts[-1])
            else:shutil.copy2(template/parts[-1],folder/parts[-1])
    (folder/'tensors.txt').write_text('\n'.join(lines)+'\n');(folder/'ops.txt').write_text('');write(folder/'specs.json',ss);write(folder/'graph.json',nodes);identity(folder)
    return ss
