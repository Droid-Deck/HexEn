from pathlib import Path
import tempfile,unittest
import numpy as np
try:
    import onnxruntime as ort
except ImportError:
    ort = None
from nrprobe.blocks import Spec,synthetic_weights,reference as block_reference
try:
    from nrprobe.export import export_block
    from nrprobe import qkv
except ImportError:
    export_block = None
    qkv = None
from nrprobe.image_features import lift,decode_lift,pool2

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

if __name__=='__main__':unittest.main()
