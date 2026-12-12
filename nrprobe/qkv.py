"""Projected-QKV -> normalized, attention-ready channel-contiguous planes.

Boundary: input HWC where C=heads*3*32; output [3,windows*heads,64,32].
All variants retain post-normalization zero padding, no cyclic roll or mask.
"""
import json
from pathlib import Path
from dataclasses import asdict
import numpy as np
import onnx
from onnx import helper as H
from .export import Graph, partition
from .blocks import window_pack
from . import numerics as n

def reference(projected,s,temperature,native=False,epsilon=1e-12):
    raw=np.asarray(projected,np.float32).reshape(s.height,s.width,s.channels//32,3,32)
    q,k,v=(raw[...,i,:] for i in range(3))
    scale=np.asarray(temperature,np.float32).reshape(1,1,-1,1)
    if native:
        q=n.normalize(q,scale);k=n.normalize(k,query=False);v=n.publish(v)
    else:
        q=q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),epsilon)*scale
        k=k/np.maximum(np.linalg.norm(k,axis=-1,keepdims=True),epsilon)
    result=np.stack([window_pack(z,s).transpose(0,2,1,3) for z in (q,k,v)])
    return result.reshape(3,-1,64,32)

def extract_literal(parent,path,s):
    """Extract the actual serialized working block, not a hand-rebuilt baseline."""
    model=onnx.load(parent);metadata={p.key:p.value for p in model.metadata_props}
    categories=json.loads(metadata['node_categories']);layout=set(categories['layout_in'])
    endpoints=[n.output[0] for n in model.graph.node if n.name in layout and n.op_type=='Transpose'
               and any(a.name=='perm' and list(a.ints)==[0,2,1,3] for a in n.attribute)]
    if len(endpoints)!=3: raise ValueError('expected three attention-input boundary transposes')
    extracted=onnx.utils.Extractor(model).extract_model(['qkv_projection'],endpoints)
    for value in extracted.graph.input:
        if value.name=='qkv_projection':value.name='projected_qkv'
    for node in extracted.graph.node:
        for i,value in enumerate(node.input):
            if value=='qkv_projection':node.input[i]='projected_qkv'
    plane_shape=onnx.numpy_helper.from_array(np.array([1,-1,64,32],np.int64),'output_plane_shape')
    extracted.graph.initializer.append(plane_shape)
    for i,endpoint in enumerate(endpoints):
        extracted.graph.node.append(H.make_node('Reshape',[endpoint,'output_plane_shape'],[f'plane_{i}'],name=f'plane_{i}'))
    extracted.graph.node.append(H.make_node('Concat',[f'plane_{i}' for i in range(3)],['packed_qkv'],axis=0,name='packed_qkv'))
    original_shape=[d.dim_value for d in extracted.graph.output[0].type.tensor_type.shape.dim]
    shape=[3,original_shape[0]*original_shape[1],64,32]
    del extracted.graph.output[:]
    extracted.graph.output.append(H.make_tensor_value_info('packed_qkv',extracted.graph.input[0].type.tensor_type.elem_type,shape))
    H.set_model_props(extracted,{**metadata,'experiment':'literal_projected_qkv_subgraph','boundary':json.dumps(shape)})
    extracted=onnx.shape_inference.infer_shapes(extracted);onnx.checker.check_model(extracted,full_check=True)
    Path(path).parent.mkdir(parents=True,exist_ok=True);onnx.save(extracted,path)
    return extracted

def export(s,temperature,path,layout='window_first',dtype='fp32',identity=None):
    g=Graph(dtype);g.lowering='gather';heads=s.channels//32
    x=g.input('projected_qkv',[s.height,s.width,3*s.channels])
    x=g.reshape(x,[s.height,s.width,heads,3,32])
    sx,sy=__import__('nrprobe.blocks',fromlist=['PHASES']).PHASES[s.phase]
    windows=((s.height+sy+7)//8)*((s.width+sx+7)//8)
    if heads==1:
        x=g.reshape(x,[s.height,s.width,3,32])
        if layout=='window_first':
            x=g.op('Transpose',partition(g,x,s,(3,32)),perm=[2,0,1,3])
            qk=g.op('Gather',x,g.const([0,1],integer=True),axis=0)
            v=g.op('Gather',x,g.const([2],integer=True),axis=0)
            qk=g.reshape(g.norm(g.reshape(qk,[-1,32])),[2,windows,64,32])
            qk=g.op('Mul',qk,g.const(np.array([temperature[0],1],np.float32).reshape(2,1,1,1)))
            out=g.op('Concat',qk,v,axis=0,name='packed_qkv')
        elif layout=='token_first':
            qk=g.op('Gather',x,g.const([0,1],integer=True),axis=2)
            v=g.op('Gather',x,g.const([2],integer=True),axis=2)
            qk=g.reshape(g.norm(g.reshape(qk,[-1,32])),[s.height,s.width,2,32])
            qk=g.op('Mul',qk,g.const(np.array([temperature[0],1],np.float32).reshape(1,1,2,1)))
            x=g.op('Concat',qk,v,axis=2)
            out=g.op('Transpose',partition(g,x,s,(3,32)),perm=[2,0,1,3],name='packed_qkv')
        else:raise ValueError('unknown subgraph layout')
    elif layout=='window_first':
        x=partition(g,x,s,(heads,3,32))
        x=g.op('Transpose',x,perm=[3,0,2,1,4])
        qk=g.op('Gather',x,g.const([0,1],integer=True),axis=0)
        v=g.op('Gather',x,g.const([2],integer=True),axis=0)
        qk=g.reshape(g.norm(g.reshape(qk,[-1,32])),[2,windows,heads,64,32])
        scale=np.stack((temperature,np.ones(heads,np.float32))).reshape(2,1,heads,1,1)
        qk=g.op('Mul',qk,g.const(scale));out=g.op('Concat',qk,v,axis=0,name='packed_qkv')
    elif layout=='token_first':
        qk=g.op('Gather',x,g.const([0,1],integer=True),axis=3)
        v=g.op('Gather',x,g.const([2],integer=True),axis=3)
        qk=g.reshape(g.norm(g.reshape(qk,[-1,32])),[s.height,s.width,heads,2,32])
        scale=np.stack((temperature,np.ones(heads,np.float32)),axis=1).reshape(1,1,heads,2,1)
        x=g.op('Concat',g.op('Mul',qk,g.const(scale)),v,axis=3)
        x=partition(g,x,s,(heads,3,32))
        out=g.op('Transpose',x,perm=[3,0,2,1,4],name='packed_qkv')
    else: raise ValueError('unknown subgraph layout')
    if heads!=1:out=g.reshape(out,[3,windows*heads,64,32])
    return g.finish([(out,[3,windows*heads,64,32])],path,
                    {'spec':asdict(s),'layout':layout,'precision_requested':dtype,
                     'working_baseline':'cubic SiLU upstream; standard deployment normalization here',
                     'boundary':'input projected QKV HWC; output Q/K/V planes [3,windows*heads,64,32]'},identity=identity)
