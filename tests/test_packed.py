"""Weight-free invariants for the O3 packed-interior and streaming studies."""
import unittest

import numpy as np

from scripts import packed_ops as ops, packed_stream as stream
from scripts.packed_audit import packed_valid


def tensor(name,dims,role=0):
    return [name,str(role),"16","0","0.125","32000","4",*map(str,dims),"-"]


def slices():
    ts=[tensor("source",(1,2,64,128),1)]
    nodes=[]
    for i in range(4):
        ts.append(tensor(f"head{i}",(1,2,64,32)))
        ranges=[0,1,1,0,2,1,0,64,1,i*32,i*32+32,1]
        nodes.append(dict(type="StridedSlice",name=f"slice{i}",inputs=[0],outputs=[i+1],
                          params=[dict(name="ranges",values=ranges)]))
    return nodes,ts


class PackedTests(unittest.TestCase):
    def test_split_contract(self):
        nodes,ts=slices()
        ops.split_heads(nodes,ts,(128,))
        self.assertEqual(len(nodes),1)
        self.assertEqual(nodes[0]["outputs"],[1,2,3,4])
        self.assertEqual(ops.attrs(nodes[0]),dict(axis=3,split_index=[32,64,96]))
        for variant in ("range","scale","missing"):
            nodes,ts=slices()
            if variant=="range":
                nodes[1]["params"][0]["values"][9]+=1
            elif variant=="scale":
                ts[2][4]="0.25"
            else:
                nodes.pop()
            with self.assertRaises(ValueError):
                ops.split_heads(nodes,ts,(128,))

    def test_stream_windows(self):
        for h,phase,rows in ((256,0,[2]*16),(256,4,[4]*8+[1]),(288,4,[2]*18+[1]),
                             (128,4,[9,8]),(144,0,[9,9])):
            x=np.arange(h)
            expected=np.pad(x,(phase,phase),constant_values=-1)
            parts=stream.borders(h,rows,phase)
            actual=np.concatenate([np.pad(x[a:b],(t,u),constant_values=-1) for a,b,t,u in parts])
            np.testing.assert_array_equal(actual,expected)
            for (a,b,t,u),size in zip(parts,rows):
                self.assertEqual(b-a+t+u,8*size)
                np.testing.assert_array_equal(np.repeat(x[::2][a//2:b//2],2),np.repeat(x[::2],2)[a:b])
        for args in [(256,[2],0),(256,[0,32],0),(256,[32],1)]:
            with self.assertRaises(ValueError):
                stream.borders(*args)

    def test_pool_before_join_is_even_and_keeps_skip(self):
        ts=[tensor("a",(1,68,224,32)),tensor("b",(1,60,224,32)),tensor("join",(1,128,224,32)),
            tensor("pool",(1,64,112,32))]
        join=dict(name="b04_end",type="Concat",params=[dict(name="axis",value=1)],inputs=[0,1],outputs=[2])
        attrs=dict(filter_size=[2,2],stride=[2,2],pad_amount=[0]*4,count_pad_for_edges=False)
        pool=dict(name="pool_0_pool",type="PoolAvg2d",inputs=[2],outputs=[3],
                  params=[dict(name=k,value=v) for k,v in attrs.items()])
        nodes=[join,pool]
        stream.pool_before_join(nodes,ts)
        self.assertEqual(nodes[0],join)
        self.assertEqual(nodes[-1]["outputs"],[3])
        self.assertEqual([ops.shape(ts[i])[1] for i in nodes[-1]["inputs"]],[34,30])
        ts[0][8]="67"
        with self.assertRaises(ValueError):
            stream.pool_before_join([join,pool],ts)

    def test_score_layout(self):
        # Independent head and window products in one batch-one MatMul.
        x=np.random.default_rng(71).normal(size=(1,3,64,8*32)).astype(np.float64)
        def group(a):
            return a.reshape(1,-1,8,32).transpose(0,2,1,3).reshape(1,24,64,32)
        y=x[...,::-1].copy()
        scores=group(x)@group(y).swapaxes(2,3)
        for i,block in enumerate(np.split(scores,8,axis=1)):
            s=slice(i*32,(i+1)*32)
            np.testing.assert_array_equal(block,x[...,s]@y[...,s].swapaxes(2,3))

    def test_window_mask(self):
        for h,w,amount in ((16,28,[0,0,0,0,0,4,0,0]),(20,32,[0,0,4,0,4,4,0,0])):
            actual=packed_valid(h,w,amount)
            self.assertEqual(int(actual.sum()),h*w)
            a,b=amount[2],amount[4]
            nx=(w+b+amount[5])//8
            for i,j in np.ndindex(actual.shape[1:]):
                y,x=8*(i//nx)+j//8,8*(i%nx)+j%8
                self.assertEqual(actual[0,i,j],a<=y<h+a and b<=x<w+b)

    def test_logical_bytes(self):
        nodes,ts=slices()
        before=ops.movement(nodes,ts)
        ops.split_heads(nodes,ts,(128,))
        after=ops.movement(nodes,ts)
        self.assertEqual(after["peak"],before["peak"])
        self.assertEqual(sum(after["writes"].values()),sum(before["writes"].values()))
        self.assertEqual(after["writes"]["Split"],2*2*64*128)
        self.assertEqual(before["reads"]["StridedSlice"],4*after["reads"]["Split"])
