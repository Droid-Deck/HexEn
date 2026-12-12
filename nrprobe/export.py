"""Static ONNX deployment approximations; deliberately no claim of FP8 parity."""
from pathlib import Path
import json
from dataclasses import asdict
import numpy as np
import onnx
from onnx import helper as H, numpy_helper as NH, TensorProto as T
from .blocks import PHASES
from . import UPSTREAM_COMMIT, MODEL_VERSION

APPROXIMATIONS = [
    "E4M3 activation publications removed; decoded E4M3 weights cast to graph dtype",
    "standard MatMul accumulation; residual added after MatMul, native seeded F13 and split-K removed",
    "standard sigmoid SiLU replaces native cubic SiLU and its half rounding schedule",
    "L2 normalization uses standard reduction and epsilon=1e-12 (FP32) or 6e-8 (FP16); native half reduction tree removed",
    "standard stable Softmax replaces bit exponential, physical reduction and E4M3 probabilities",
    "global normalization before PV replaces native unnormalized E4M3 exp/PV and padding correction",
    "logical HWC and natural tokens replace packed 4x4 storage; window zero padding retained without masking",
]


class Graph:
    def __init__(self, dtype="fp32"):
        self.dtype = np.float16 if dtype == "fp16" else np.float32
        self.type = T.FLOAT16 if dtype == "fp16" else T.FLOAT
        self.nodes, self.constants, self.inputs = [], [], []
        self.i = 0

    def const(self, value, name=None, integer=False):
        self.i += 1
        name = name or f"constant_{self.i}"
        array = np.asarray(value, dtype=np.int64 if integer else self.dtype)
        self.constants.append(NH.from_array(array, name))
        return name

    def input(self, name, shape):
        self.inputs.append(H.make_tensor_value_info(name, self.type, shape))
        return name

    def op(self, kind, *inputs, name=None, **attrs):
        self.i += 1
        name = name or f"{kind.lower()}_{self.i}"
        self.nodes.append(H.make_node(kind, list(inputs), [name], name=name, **attrs))
        return name

    def reshape(self, x, shape):
        return self.op("Reshape", x, self.const(shape, integer=True))

    def mm(self, x, weight, name):
        if getattr(self,'dense_layout','flat' if getattr(self,'lowering','reshape') == 'gather' else 'hwc') == 'flat':
            flat=self.reshape(x,[-1,weight.shape[0]])
            out=self.op("MatMul",flat,self.const(weight,name+"_weight"),name=name)
            return self.reshape(out,[self.spatial[0],self.spatial[1],weight.shape[1]])
        return self.op("MatMul", x, self.const(weight, name+"_weight"), name=name)

    def norm(self, x, scale=None):
        sq = self.op("Mul", x, x)
        sums = self.op("ReduceSum", sq, self.const([-1], integer=True), keepdims=1)
        length = self.op("Sqrt", sums)
        length = self.op("Max", length, self.const(1e-12 if self.dtype == np.float32 else 6e-8))
        result = self.op("Div", x, length)
        return result if scale is None else self.op("Mul", result, self.const(scale))

    def finish(self, outputs, path, metadata=None, identity=None):
        graph = H.make_graph(self.nodes, Path(path).stem, self.inputs,
                            [H.make_tensor_value_info(name, self.type, shape) for name, shape in outputs],
                            self.constants)
        model = H.make_model(graph, producer_name="nr3108-qnn-probe", opset_imports=[H.make_opsetid("", 18)])
        model.ir_version = 10
        H.set_model_props(model, {"model_version": MODEL_VERSION, "upstream_commit": UPSTREAM_COMMIT,
                                **{k: json.dumps(v) for k, v in (metadata or {}).items()},**(identity or {})})
        model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
        onnx.checker.check_model(model, full_check=True)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        onnx.save(model, path)
        return model


def partition(g, x, s, tail):
    sx, sy = PHASES[s.phase]
    nh, nw = (s.height+sy+7)//8, (s.width+sx+7)//8
    if getattr(g,'lowering','reshape') == 'gather':
        yy=(np.arange(nh)[:,None,None,None]*8+np.arange(8)[None,None,:,None]-sy)
        xx=(np.arange(nw)[None,:,None,None]*8+np.arange(8)[None,None,None,:]-sx)
        valid=(yy>=0)&(yy<s.height)&(xx>=0)&(xx<s.width)
        indices=np.where(valid,yy*s.width+xx+1,0).reshape(nh*nw,64)
        flat=g.reshape(x,[s.height*s.width]+list(tail))
        padded=g.op('Concat',g.const(np.zeros((1,)+tuple(tail))),flat,axis=0)
        return g.op('Gather',padded,g.const(indices,integer=True),axis=0)
    pads = [sy, sx] + [0]*len(tail) + [nh*8-s.height-sy, nw*8-s.width-sx] + [0]*len(tail)
    x = g.op("Pad", x, g.const(pads, integer=True), mode="constant")
    x = g.reshape(x, [nh, 8, nw, 8] + list(tail))
    x = g.op("Transpose", x, perm=[0, 2, 1, 3] + list(range(4, 4+len(tail))))
    return g.reshape(x, [nh*nw, 64] + list(tail))


def unpartition(g, x, s):
    sx, sy = PHASES[s.phase]
    nh, nw = (s.height+sy+7)//8, (s.width+sx+7)//8
    if getattr(g,'lowering','reshape') == 'gather':
        yy,xx=np.indices((s.height,s.width));yy=yy+sy;xx=xx+sx
        indices=((yy//8*nw+xx//8)*64+(yy%8)*8+xx%8).reshape(-1)
        flat=g.reshape(x,[nh*nw*64,s.channels])
        return g.reshape(g.op('Gather',flat,g.const(indices,integer=True),axis=0),s.shape)
    x = g.reshape(x, [nh, nw, 8, 8, s.channels])
    x = g.op("Transpose", x, perm=[0, 2, 1, 3, 4])
    x = g.reshape(x, [nh*8, nw*8, s.channels])
    return g.op("Slice", x, g.const([sy,sx], integer=True),
                g.const([sy+s.height,sx+s.width], integer=True), g.const([0,1], integer=True))


def export_block(s, w, path, dtype="fp32", intermediates=False, weight_source="synthetic",lowering="reshape",attention_chunk=0,identity=None,dense_layout=None,silu_kind="cubic",qkv_layout="joint"):
    g, c, heads = Graph(dtype), s.channels, s.channels//32
    g.lowering=lowering;g.spatial=(s.height,s.width)
    g.dense_layout=dense_layout or ('flat' if lowering=='gather' else 'hwc')
    if g.dense_layout not in ('flat','hwc') or lowering not in ('reshape','gather'):
        raise ValueError('invalid dense/window layout')
    groups={};start=0
    def mark(category):
        nonlocal start
        groups[category]=[node.name for node in g.nodes[start:]];start=len(g.nodes)
    x = g.input("input", s.shape)
    def half(v):
        if dtype=='fp16': return v
        return g.op('Cast',g.op('Cast',v,to=T.FLOAT16),to=T.FLOAT)
    def act(v):
        if silu_kind=='sigmoid': return g.op("Mul", v, g.op("Sigmoid", v))
        if silu_kind!='cubic': raise ValueError('unknown SiLU kind')
        original=half(v)
        bounded=g.op('Clip',original,g.const(-4),g.const(4))
        p=half(g.op('Add',g.op('Mul',g.const(-.055908203125),g.op('Abs',bounded)),g.const(.447265625)))
        p=half(g.op('Add',g.op('Mul',bounded,p),g.const(.89453125)))
        return half(g.op('Mul',original,p))
    if c in (32,1024):
        ffn = g.mm(act(g.mm(x,w["w1"],"ffn_expand")),w["w2"],"ffn_contract")
    else:
        paths = [g.mm(act(g.mm(x,w[f"w1_{e}"],f"expert_{e}_expand")),
                      w[f"w2_{e}"],f"expert_{e}_contract") for e in range(c//32)]
        ffn = g.mm(g.op("Concat", *paths, axis=-1), w["w3"], "ffn_w3")
    y = g.op("Add", ffn, g.op("Mul", x, g.const(w["ffn_scale"])), name="ffn_raw")
    mark('ffn')
    if qkv_layout=='joint':
        qkv = g.reshape(g.mm(y,w["qkv"],"qkv_projection"), [s.height,s.width,heads,3,32])
        mark('qkv_projection')
        q, k, v = [g.op("Gather",qkv,g.const(i,integer=True),axis=3) for i in range(3)]
    elif qkv_layout=='split':
        weight=w['qkv'].reshape(c,heads,3,32)
        q,k,v=[g.reshape(g.mm(y,weight[:,:,i,:].reshape(c,c),f'qkv_{i}_projection'),
                         [s.height,s.width,heads,32]) for i in range(3)]
        mark('qkv_projection')
    else: raise ValueError('invalid QKV layout')
    scale = w["temperature"].reshape(1,1,heads,1) * (np.sqrt(32) if s.global_attention else 1)
    q, k = g.norm(q,scale), g.norm(k)
    if intermediates:
        norm = g.op("Concat", *[g.op("Unsqueeze",a,g.const([3],integer=True)) for a in (q,k,v)],
                    axis=3, name="normalized_qkv")
    mark('normalization')
    if s.global_attention:
        q, k, v = [g.op("Transpose",g.reshape(a,[1,s.height*s.width,heads,32]),perm=[0,2,1,3]) for a in (q,k,v)]
    else:
        q, k, v = [g.op("Transpose",partition(g,a,s,(heads,32)),perm=[0,2,1,3]) for a in (q,k,v)]
    mark('layout_in')
    def attend(q,k,v,tag):
        score = g.op("MatMul",q,g.op("Transpose",k,perm=[0,1,3,2]),name="activation_qkt"+tag)
        if not s.global_attention:
            score = g.op("Add",score,g.const(w["prior"]))
        mark('qkt'+tag)
        p = g.op("Softmax",score,axis=-1)
        mark('softmax'+tag)
        result=g.op("MatMul",p,v,name="activation_pv"+tag)
        mark('pv'+tag)
        return result
    if attention_chunk and not s.global_attention:
        sx,sy=PHASES[s.phase]
        windows=((s.width+sx+7)//8)*((s.height+sy+7)//8)
        pieces=[]
        for start in range(0,windows,attention_chunk):
            stop=min(windows,start+attention_chunk)
            args=[g.op('Slice',tensor,g.const([start],integer=True),g.const([stop],integer=True),
                       g.const([0],integer=True)) for tensor in (q,k,v)]
            pieces.append(attend(*args,f'_{start}'))
        a=g.op('Concat',*pieces,axis=0)
    else:
        a=attend(q,k,v,'')
    a = g.op("Transpose",a,perm=[0,2,1,3])
    a = g.reshape(a, [s.height,s.width,c] if s.global_attention else [-1,64,c])
    if not s.global_attention:
        a = unpartition(g,a,s)
    a = g.op("Identity",a,name="attended")
    mark('layout_out')
    out = g.op("Add",g.mm(a,w["projection"],"output_projection"),
               g.op("Mul",y,g.const(w["attn_scale"])),name="output")
    mark('output_projection')
    outputs = [(out,s.shape)]
    if intermediates:
        outputs += [(y,s.shape),(norm,[s.height,s.width,heads,3,32]),(a,s.shape)]
    return g.finish(outputs,path,{"spec":asdict(s),"weight_source":weight_source,"lowering":lowering,
                                  "dense_layout":g.dense_layout,"node_categories":groups,
                                  "diagnostic_outputs":intermediates,
                                  "silu_kind":silu_kind,
                                  "qkv_layout":qkv_layout,
                                  "attention_window_batch_chunk":attention_chunk,
                                  "precision_requested":dtype,"approximations":[a for a in APPROXIMATIONS if silu_kind=='sigmoid' or not a.startswith('standard sigmoid')]},identity=identity)


def export_probes(directory, dtype="fp32"):
    directory = Path(directory)
    paths = []
    for name in ("qkt", "pv", "normalization", "reductions", "softmax", "shifted_window", "reflect_pad", "silu"):
        g = Graph(dtype)
        if name in ("qkt","pv"):
            qshape, bshape = ([1,2,64,32],[1,2,32,64]) if name == "qkt" else ([1,2,64,64],[1,2,64,32])
            a,b = g.input("a",qshape),g.input("b",bshape)
            y, shape = g.op("MatMul",a,b),[1,2,64,64 if name == "qkt" else 32]
        elif name == "normalization":
            shape=[1,2,64,32]
            y = g.norm(g.input("a",shape))
        elif name == "reductions":
            a = g.input("a",[1,2,64,32])
            axes = g.const([-1],integer=True)
            y = g.op("ReduceMean",g.op("ReduceSum",a,axes,keepdims=1),axes,keepdims=1)
            shape=[1,2,64,1]
        elif name == "softmax":
            shape=[1,2,64,64]
            y=g.op("Softmax",g.input("a",shape),axis=-1)
        elif name == "shifted_window":
            from .blocks import Spec
            s=Spec(32,12,20,1)
            y=partition(g,g.input("a",s.shape),s,(32,))
            shape=[6,64,32]
        elif name == "reflect_pad":
            y=g.op("Pad",g.input("a",[1,3,12,20]),g.const([0,0,0,0,0,0,4,4],integer=True),mode="reflect")
            shape=[1,3,16,24]
        else:
            shape=[1,64,128]
            a=g.input("a",shape)
            y=g.op("Mul",a,g.op("Sigmoid",a))
        path=directory/f"{name}_{dtype}.onnx"
        g.finish([(y,shape)],path,{"weight_source":"synthetic_inputs_no_weights","probe":name})
        paths.append(path)
    return paths
