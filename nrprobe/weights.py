"""Verified original stage loader and packed-fragment decode for three representatives.

Hash verification authenticates bytes against the supplied manifest, not NVIDIA
provenance. Caller must explicitly declare the model version and pin manifest hash.
No assets are fetched or substituted by this loader.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from .numerics import decode


def packed_index(k,n,N):
    ki,ni=k&31,n&127
    lane=((ni&7)<<2)|((ki&15)>>2)
    byte=((ni&15)>>3)*8+(ki>>4)*4+(ki&3)
    return (k>>5)*N*32+(n>>7)*4096+(ni>>6)*2048+((ni&63)>>4)*512+lane*16+byte


def inverse_input(k):
    return (k&~31)+(k&17)+((k&2)<<1)+((k&4)<<1)+((k&8)>>2)


def matrix(raw,offset,K,N):
    if K%32 or N%16: raise ValueError("invalid packed FP8 shape")
    if offset+K*N>len(raw): raise ValueError("packed matrix outside tensor")
    k=inverse_input(np.arange(K,dtype=np.int64))[:,None]
    col=np.arange(N,dtype=np.int64)[None,:]
    codes=np.frombuffer(raw,dtype=np.uint8)[offset+packed_index(k,col,N)]
    # Model::fp8MatrixBytes replaces either NaN code with positive zero.
    return decode(np.where((codes&127)==127,0,codes).astype(np.uint8))


def prior(raw,offset,heads):
    # nr_model.cpp relativeBias/loadRelativeBias: tiled physical Q/K then MMA fragment.
    t=np.arange(64)
    physical=(t//32)*32+((t%8)//4)*16+((t//8)%4)*4+t%4
    q,k=physical[:,None],physical[None,:]
    tile=(q//16)*4+k//16
    lane=((q&7)<<2)|((k&7)>>1)
    fragment=np.where(q&8,2,0)+(k&1)
    index=tile*256+lane*8+((k>>3)&1)*4+fragment
    halves=np.frombuffer(raw,dtype='<f2',count=heads*4096,offset=offset)
    return halves.reshape(heads,4096)[:,index].astype(np.float32)


class Assets:
    def __init__(self,directory,manifest_sha256,declared_version):
        if declared_version!='310.8.0': raise ValueError("only 310.8.0 supported")
        root=Path(directory).resolve()
        raw=(root/'manifest.json').read_bytes()
        if hashlib.sha256(raw).hexdigest()!=manifest_sha256.lower(): raise ValueError("manifest hash mismatch")
        m=json.loads(raw)
        if m['totals']['blockCount']!=71: raise ValueError("refusing a different network")
        for key in ('version','modelVersion','build'):
            if key in m and '310.9' in str(m[key]): raise ValueError("newer model refused")
        stages={}
        for s in m['stages']:
            path=(root/'model'/s['file']).resolve()
            if not path.is_relative_to(root/'model'): raise ValueError("stage path escapes model directory")
            data=path.read_bytes()
            if len(data)!=s['packedByteLength'] or hashlib.sha256(data).hexdigest()!=s['sha256']:
                raise ValueError(f"stage integrity failed: {s['id']}")
            if s['id'] in stages: raise ValueError("duplicate stage")
            stages[s['id']]=data
        self.tensors={}
        for t in m['tensors']:
            data=stages[t['stage']];start=t['stageOffset'];end=start+t['byteLength']
            if min(start,t['byteLength'])<0 or end>len(data): raise ValueError("tensor bounds")
            if t['name'] in self.tensors: raise ValueError("duplicate tensor")
            self.tensors[t['name']]=memoryview(data)[start:end]

    def tensor(self,block,layer=0): return self.tensors[f'block{block}.layer{layer}.layer']


def load_block(directory,manifest_sha256,declared_version,block):
    assets=Assets(directory,manifest_sha256,declared_version)
    if block not in (0,6,31): raise ValueError("supported original record layouts: blocks 0, 6, 31")
    return decode_block(assets,block,{0:'pre',6:'wide64',31:'vit'}[block])


def load_small_block(directory,manifest_sha256,block):
    from .assets import StageView
    if block not in (0,3,11):raise ValueError('preset B representatives: 0, 3, 11')
    assets=StageView(directory,'preset-b',manifest_sha256)
    return decode_block(assets,block,{0:'pre',3:'wide64',11:'vit'}[block])


def decode_block(assets,block,kind):
    def half(raw,offset,count): return np.frombuffer(raw,dtype='<f2',count=count,offset=offset).astype(np.float32)
    def full(raw,offset,count): return np.frombuffer(raw,dtype='<f4',count=count,offset=offset).copy()
    if kind=='vit':
        c=1024
        a,b,q,p=(assets.tensor(block,l) for l in (0,1,2,4))
        return {"w1":matrix(a,0,1024,4096),"w2":matrix(b,0,4096,1024),
                "ffn_scale":half(b,4096*1024,c),"qkv":matrix(q,128,c,c*3),
                "temperature":full(q,0,32),"projection":matrix(p,0,c,c),"attn_scale":half(p,c*c,c)}
    raw=assets.tensor(block)
    if kind=='pre':
        c=32;ffn,qkv,relative,scale,proj,attn=9232,9312,12384,20576,20592,21616
        w={"w1":matrix(raw,0,c,128),"w2":matrix(raw,4096,128,c)}
    else:
        c=64;e=c//32;expand=e*c*128
        ffn=expand+e*128*32+c*c+16;qkv=ffn+2*c+16
        relative=qkv+3*c*c;scale=relative+(c//32)*8192
        proj=scale+16;attn=proj+c*c
        w={}
        for i in range(e):
            w[f'w1_{i}']=matrix(raw,i*c*128,c,128)
            w[f'w2_{i}']=matrix(raw,expand+i*128*32,128,32)
        w['w3']=matrix(raw,expand+e*128*32,c,c)
    w.update(ffn_scale=half(raw,ffn,c),qkv=matrix(raw,qkv,c,3*c),
             prior=prior(raw,relative,c//32),temperature=full(raw,scale,c//32),
             projection=matrix(raw,proj,c,c),attn_scale=half(raw,attn,c))
    return w
