import tempfile
from pathlib import Path
import unittest
import numpy as np
try:
    import onnxruntime as ort
except ImportError:
    ort = None
from nrprobe.blocks import Spec, NumericsPolicy, reference, synthetic_weights
try:
    from nrprobe.export import export_block
except ImportError:
    export_block = None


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


if __name__=='__main__': unittest.main()
