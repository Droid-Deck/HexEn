import unittest
import numpy as np
from nrprobe import numerics as n
from nrprobe.blocks import Spec,reference,synthetic_weights
from nrprobe.projection_math import fp32_gemm_half,representation_metrics,PROJECTIONS

class ProjectionArithmetic(unittest.TestCase):
    def test_seeded_small_terms_distinguish_f13_from_fp32(self):
        a=np.full((1,128),2**-8,np.float32);b=np.full((128,1),2**-8,np.float32)
        # Each product truncates to zero in seeded F13, but ordinary F32 keeps
        # the small contributions. Both retain a half-RNE operator output.
        exact=n.gemm(a,b,1.)
        diagnostic=fp32_gemm_half(a,b,1.)
        self.assertEqual(float(exact[0,0]),1.)
        self.assertEqual(float(diagnostic[0,0]),1.+2**-9)
        np.testing.assert_array_equal(diagnostic,n.h(diagnostic))
        m=representation_metrics(diagnostic,exact)
        self.assertEqual(m['half_representation_changed_fraction'],1.)
        self.assertEqual(m['e4_representation_changed_fraction'],0.)

    def test_switch_preserves_cubic_hidden_publication(self):
        s=Spec(32,8,8);w=synthetic_weights(s)
        x=n.publish(np.random.default_rng(4).normal(0,2,s.shape))
        trace={};reference(x,w,s,'faithful',ffn_skip=x,trace=trace,
                           projection_arithmetic={p:'fp32' for p in PROJECTIONS})
        expected=n.publish(n.silu(trace['ffn_expand']))
        np.testing.assert_array_equal(trace['ffn_hidden_published'].view(np.uint32),expected.view(np.uint32))
        for key in ('ffn_expand','ffn_raw','projected_qkv','raw_output'):
            np.testing.assert_array_equal(trace[key],n.h(trace[key]))

    def test_one_projection_switch_leaves_predecessors_unchanged(self):
        s=Spec(32,8,8);w=synthetic_weights(s);x=n.publish(np.random.default_rng(7).normal(0,1,s.shape))
        traces=[]
        for modes in (None,{}, {'output_projection':'fp32'}):
            trace={};reference(x,w,s,'faithful',trace=trace,projection_arithmetic=modes);traces.append(trace)
        for key in traces[0]:
            np.testing.assert_array_equal(traces[0][key].view(np.uint32),traces[1][key].view(np.uint32))
        for key in ('input_published','ffn_expand','ffn_hidden_published','ffn_raw','projected_qkv','scores','probability','attended'):
            np.testing.assert_array_equal(traces[0][key].view(np.uint32),traces[2][key].view(np.uint32))

    def test_switch_rejects_attention_and_other_reference_modes(self):
        s=Spec();w=synthetic_weights(s);x=np.zeros(s.shape,np.float32)
        with self.assertRaises(ValueError):reference(x,w,s,'faithful',projection_arithmetic={'qkt':'fp32'})
        with self.assertRaises(ValueError):reference(x,w,s,'working',projection_arithmetic={'ffn_expand':'fp32'})
        with self.assertRaises(ValueError):reference(x,w,s,'faithful',projection_arithmetic={'ffn_expand':'unknown'})

if __name__=='__main__':unittest.main()
