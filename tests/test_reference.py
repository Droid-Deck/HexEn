import json
from pathlib import Path
import tempfile
import unittest
import warnings
import numpy as np
from nrprobe import numerics as n
from nrprobe.blocks import Spec,reference,synthetic_weights,geometry,window_pack,window_unpack
try:
    from nrprobe.export import export_block
    from nrprobe.runtime import session,metrics
except ImportError:
    export_block = None
    session = metrics = None
from nrprobe.weights import matrix,packed_index,inverse_input,prior,Assets

FIXTURE=Path('upstream/opendlss-nr/ports/browser-webgpu/web/fixtures/numerics.bin')


class Xorshift:
    def __init__(self,seed): self.x=seed
    def next(self):
        x=self.x;x^=(x<<13)&0xffffffff;x^=x>>17;x^=(x<<5)&0xffffffff
        self.x=x&0xffffffff;return self.x


class Numerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not FIXTURE.exists():
            raise unittest.SkipTest('optional upstream/opendlss-nr fixture not present in clean checkout')
        cls.sections=n.fixture_sections(FIXTURE)

    def test_all_half_publications(self):
        bits=np.arange(65536,dtype=np.uint16);half=bits.view(np.float16)
        finite=np.isfinite(half)
        with np.errstate(all='ignore'):
            np.testing.assert_array_equal(n.encode_table(),np.frombuffer(self.sections['E4EN'],np.uint8))
            np.testing.assert_array_equal(n.silu(half)[finite].astype(np.float16).view(np.uint16),
                                          np.frombuffer(self.sections['SILU'],'<u2')[finite])
            np.testing.assert_array_equal(n.exp_weight(half)[finite].astype(np.float16).view(np.uint16),
                                          np.frombuffer(self.sections['EXPW'],'<u2')[finite])

    def test_decode_and_signed_zero(self):
        np.testing.assert_array_equal(n.decode(np.arange(256,dtype=np.uint8)).view(np.uint32),
                                      np.frombuffer(self.sections['E4DE'],'<u4'))
        self.assertEqual(int(n.encode(-0.0)),128)
        self.assertEqual(int(n.encode(np.nan)),0)
        self.assertEqual(int(n.encode(np.inf)),126)

    def test_f13_fixture_all_16384_dots(self):
        expected=np.frombuffer(self.sections['FDP8'],'<u2')
        rng=Xorshift(0x85ebca6b)
        a,b,acc=[],[],[]
        for _ in expected:
            a.append([rng.next()&255 for _ in range(16)])
            b.append([rng.next()&255 for _ in range(16)])
            bits=rng.next()&65535
            if bits&0x7c00==0x7c00: bits&=0x7bff
            acc.append(bits)
        actual=n.fdpa(n.decode(a),n.decode(b),np.array(acc,dtype=np.uint16).view(np.float16))
        np.testing.assert_array_equal(actual.astype(np.float16).view(np.uint16),expected)


class GeometryAndWeights(unittest.TestCase):
    def test_native_geometry_examples(self):
        for valid,field,last in [((512,512),[576,512],[12,8]),((768,768),[832,768],[16,12]),
                                 ((644,768),[768,768],[12,12]),((1920,1080),[1920,1152],[32,20]),
                                 ((3840,2160),[3840,2176],[60,36])]:
            g=geometry(*valid);self.assertEqual(g['field'],field);self.assertEqual(g['levels'][5],last)
        with self.assertRaises(ValueError): geometry(1,1)

    def test_partition_edges_are_zero_and_roundtrip(self):
        for phase in range(4):
            s=Spec(32,12,20,phase)
            x=np.ones(s.shape,np.float32);packed=window_pack(x,s)
            self.assertTrue(np.any(packed==0))
            np.testing.assert_array_equal(window_unpack(packed,s),x)

    def test_packed_weights_inverse_and_bounds(self):
        # Fill original fragments with a distinguishable byte per logical matrix entry.
        K,N=64,128;k=np.arange(K)[:,None];cols=np.arange(N)[None,:]
        indices=packed_index(k,cols,N)
        self.assertEqual(len(np.unique(indices)),K*N)
        raw=np.arange(K*N,dtype=np.uint16).astype(np.uint8)
        decoded=matrix(raw.tobytes(),0,K,N)
        for j,col in [(0,0),(1,7),(14,75),(63,127)]:
            self.assertEqual(decoded[j,col],n.decode(raw[int(packed_index(inverse_input(j),col,N))]))
        with self.assertRaises(ValueError): matrix(b'\x00',0,32,32)

    def test_prior_fragment_layout(self):
        raw=np.arange(4096,dtype=np.uint16).astype(np.float16)
        p=prior(raw.tobytes(),0,1)
        self.assertEqual(p.shape,(1,64,64))
        # q=8 -> physical 4; k=4 -> physical 16 => tile 1, lane 16 => index 384.
        self.assertEqual(p[0,8,4],384)
        # m high half adds 2; n high half adds 4.
        self.assertEqual(p[0,16,0],2)
        self.assertEqual(p[0,0,16],4)


class Export(unittest.TestCase):
    @unittest.skipIf(export_block is None or session is None, "optional onnx/onnxruntime not installed")
    def test_export_against_independent_numpy_all_intermediates(self):
        rng=np.random.default_rng(3)
        for s in [Spec(32,8,12,1),Spec(64,8,8,2),Spec(1024,1,2,0,True)]:
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'block.onnx';w=synthetic_weights(s)
                export_block(s,w,path,intermediates=True)
                x=rng.normal(0,.2,s.shape).astype(np.float32)
                expected=reference(x,w,s,'working')
                self.assertTrue(all(v.dtype==np.float32 for v in expected.values()))
                sess,_=session(path,'cpu')
                for o,actual in zip(sess.get_outputs(),sess.run(None,{'input':x})):
                    np.testing.assert_allclose(actual,expected[o.name],atol=4e-6,rtol=2e-4,err_msg=o.name)

    @unittest.skipIf(export_block is None or session is None, "optional onnx/onnxruntime not installed")
    def test_equivalent_window_lowerings(self):
        s=Spec(64,12,20,1);w=synthetic_weights(s)
        x=np.random.default_rng(8).normal(0,.2,s.shape).astype(np.float32)
        expected=reference(x,w,s,'working')['output']
        with tempfile.TemporaryDirectory() as tmp:
            for lowering,chunk in [('gather',0),('reshape',2),('gather',2)]:
                path=Path(tmp)/f'{lowering}{chunk}.onnx'
                export_block(s,w,path,lowering=lowering,attention_chunk=chunk)
                sess,_=session(path,'cpu')
                np.testing.assert_allclose(sess.run(None,{'input':x})[0],expected,atol=4e-6,rtol=2e-4)

    def test_raw_half_skip_for_c32(self):
        s=Spec(32,1,1);w=synthetic_weights(s)
        for key in ('w1','w2','qkv','projection'): w[key][:]=0
        x=np.full(s.shape,.1,np.float32);raw=np.full(s.shape,.10004,np.float32)
        with np.errstate(all='ignore'):
            r=reference(x,w,s,'faithful',ffn_skip=raw)
        np.testing.assert_array_equal(r['ffn_raw'],n.h(raw))
        np.testing.assert_array_equal(r['raw_output'],n.h(raw))

    def test_oob_keys_stay_in_softmax(self):
        s=Spec(32,1,1,1);w=synthetic_weights(s)
        # one valid value among 64; uniform attention must dilute it, not mask padding.
        w['qkv'][:]=0;w['qkv'][:,64:]=np.eye(32);w['prior'][:]=0
        x=np.ones(s.shape,np.float32)
        r=reference(x,w,s)
        np.testing.assert_allclose(r['attended'],r['ffn_raw']/64,atol=1e-7)


if __name__=='__main__': unittest.main()
