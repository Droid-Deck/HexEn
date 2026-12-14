"""Projection layout and numerical-policy experiments."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from nrprobe.blocks import NumericsPolicy, Spec, reference, synthetic_weights
from nrprobe.image_features import decode_lift, lift, pool2

block_reference = reference
try:
    import onnxruntime as ort
except ImportError:
    ort = None
try:
    from nrprobe.export import export_block
except ImportError:
    export_block = None
try:
    from nrprobe import qkv
except ImportError:
    qkv = None


class QkvFocus(unittest.TestCase):
    @unittest.skipIf(ort is None or export_block is None or qkv is None, "optional onnx/onnxruntime not installed")
    def test_literal_and_contiguous_layouts_at_shifted_edges(self):
        rng=np.random.default_rng(28)
        with tempfile.TemporaryDirectory() as temp:
            for s in (Spec(32,9,13,1),Spec(64,9,13,3)):
                w=synthetic_weights(s);raw=rng.normal(0,.3,(s.height,s.width,3*s.channels)).astype(np.float32)
                expected=qkv.reference(raw,s,w['temperature'])
                parent=Path(temp)/'parent.onnx';export_block(s,w,parent)
                for layout in ('literal','token_first','window_first'):
                    path=Path(temp)/f'{layout}_{s.channels}.onnx'
                    model=qkv.extract_literal(parent,path,s) if layout=='literal' else qkv.export(s,w['temperature'],path,layout)
                    session=ort.InferenceSession(str(path),providers=['CPUExecutionProvider'])
                    actual=session.run(None,{'projected_qkv':raw})[0]
                    self.assertEqual(len(model.graph.output),1)
                    np.testing.assert_allclose(actual,expected,atol=8e-7,rtol=5e-5)

    @unittest.skipIf(ort is None or export_block is None, "optional onnx/onnxruntime not installed")
    def test_cubic_is_the_export_default_and_exact_schedule_remains_separate(self):
        s=Spec(32,2,3);w=synthetic_weights(s);x=np.ones(s.shape,np.float32)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'baseline.onnx';model=export_block(s,w,path)
            self.assertFalse(any(n.op_type=='Sigmoid' for n in model.graph.node))
            actual=ort.InferenceSession(str(path),providers=['CPUExecutionProvider']).run(None,{'input':x})[0]
            np.testing.assert_allclose(actual,block_reference(x,w,s,'working')['output'],atol=2e-6)
            self.assertFalse(np.array_equal(actual,block_reference(x,w,s,'deploy')['output']))
            self.assertFalse(np.array_equal(actual,block_reference(x,w,s,'faithful')['output']))

    @unittest.skipIf(qkv is None, "optional onnx not installed")
    def test_native_zero_padding_has_no_nan(self):
        s=Spec(64,3,5,1)
        actual=qkv.reference(np.zeros((3,5,192),np.float32),s,np.array([1,2],np.float32),native=True)
        self.assertTrue(np.isfinite(actual).all());self.assertEqual(np.count_nonzero(actual),0)

    def test_image_lift_uses_packed_half_map_and_current_colour_history(self):
        raw=bytearray(9232);raw[8208:9232]=np.arange(512,dtype='<f2').tobytes()
        decoded=decode_lift(raw)
        self.assertEqual(decoded[0,16],256);self.assertEqual(decoded[10,17],298);self.assertEqual(decoded[15,31],511)
        rgb=np.full((8,8,3),.7,np.float32)
        a,f=lift(rgb,raw,seed=1);b,g=lift(rgb,raw,seed=2)
        np.testing.assert_array_equal(f[...,4:7],f[...,7:10])
        np.testing.assert_array_equal(f[...,3:],g[...,3:]);self.assertFalse(np.array_equal(f[...,:3],g[...,:3]))
        self.assertTrue(np.isfinite(a).all());self.assertFalse(np.array_equal(a,b))

    def test_pool_rounds_raw_boundary_before_averaging(self):
        from nrprobe.numerics import h
        x=np.ones((2,2,1),np.float32);x[0,0,0]=1.0003
        # The raw half boundary removes this delta before the spatial reduction.
        np.testing.assert_array_equal(pool2(x),np.ones((1,1,1),np.float32))
        self.assertEqual(pool2(x).dtype,np.float32)


class ControlledExperiments(unittest.TestCase):
    @unittest.skipIf(ort is None or export_block is None, "optional onnx/onnxruntime not installed")
    def test_independent_layout_factors_and_no_diagnostic_nodes(self):
        s=Spec(32,9,13,1);w=synthetic_weights(s)
        x=np.random.default_rng(4).normal(0,.2,s.shape).astype(np.float32)
        expected=reference(x,w,s,'working')['output']
        with tempfile.TemporaryDirectory() as temp:
            for window in ('reshape','gather'):
                for dense in ('hwc','flat'):
                    path=Path(temp)/f'{window}_{dense}.onnx'
                    model=export_block(s,w,path,lowering=window,dense_layout=dense)
                    self.assertEqual([v.name for v in model.graph.output],['output'])
                    self.assertFalse(any(n.name=='normalized_qkv' or n.op_type=='Unsqueeze' for n in model.graph.node))
                    actual=ort.InferenceSession(str(path),providers=['CPUExecutionProvider']).run(None,{'input':x})[0]
                    np.testing.assert_allclose(actual,expected,atol=3e-7,rtol=3e-5)

    def test_policy_endpoints_and_publication_grids(self):
        from nrprobe import numerics as n
        s=Spec(32,3,5,1);w=synthetic_weights(s)
        x=np.random.default_rng(7).normal(0,.2,s.shape).astype(np.float32)
        for mode,policy in [('deploy',NumericsPolicy()),('faithful',NumericsPolicy.faithful())]:
            a=reference(x,w,s,mode);b=reference(x,w,s,policy=policy)
            for key in a: np.testing.assert_array_equal(a[key],b[key])
        p=reference(x,w,s,policy=NumericsPolicy(publications=True))
        for key in ('ffn_published','normalized_qkv','attended','output'):
            np.testing.assert_array_equal(p[key],n.publish(p[key]))
        # Restoring only a nonlinearity is a distinct intervention from publications.
        a=reference(x,w,s,policy=NumericsPolicy(cubic_silu=True))
        self.assertFalse(np.array_equal(a['ffn_raw'],reference(x,w,s,'deploy')['ffn_raw']))

    @unittest.skipIf(ort is None or export_block is None, "optional onnx/onnxruntime not installed")
    def test_cubic_onnx_restoration_against_policy(self):
        s=Spec(32,8,8);w=synthetic_weights(s)
        x=np.random.default_rng(9).normal(0,3,s.shape).astype(np.float32)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'cubic.onnx'
            model=export_block(s,w,path,silu_kind='cubic')
            self.assertTrue(any(node.op_type=='Cast' for node in model.graph.node))
            self.assertFalse(any(node.op_type=='Sigmoid' for node in model.graph.node))
            actual=ort.InferenceSession(str(path),providers=['CPUExecutionProvider']).run(None,{'input':x})[0]
            expected=reference(x,w,s,policy=NumericsPolicy(cubic_silu=True))['output']
            np.testing.assert_allclose(actual,expected,atol=3e-6,rtol=2e-5)

    @unittest.skipIf(ort is None or export_block is None, "optional onnx/onnxruntime not installed")
    def test_split_qkv_preserves_multihead_projection_order(self):
        s=Spec(64,7,9,1);w=synthetic_weights(s)
        x=np.random.default_rng(19).normal(0,.2,s.shape).astype(np.float32)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'split.onnx'
            export_block(s,w,path,intermediates=True,dense_layout='flat',qkv_layout='split')
            session=ort.InferenceSession(str(path),providers=['CPUExecutionProvider'])
            actual=session.run(None,{'input':x});expected=reference(x,w,s,'working')
            for output,value in zip(session.get_outputs(),actual):
                np.testing.assert_allclose(value,expected[output.name],atol=4e-7,rtol=3e-5)


if __name__ == "__main__":
    unittest.main()
