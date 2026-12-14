"""Numerical contracts for native projections, quantization and offline rendering."""

import unittest

import numpy as np

from nrprobe import numerics as n
from nrprobe.blocks import Spec, reference, synthetic_weights
from nrprobe.native_reference import metrics, publish, scalar_gemm
from nrprobe.offline import compose, geometry, merge, pool
from nrprobe.projection_math import PROJECTIONS, fp32_gemm_half, representation_metrics
from nrprobe.quant_ffn import dequant, encoding, quant


class NativeContracts(unittest.TestCase):
    def test_half_before_postseed_is_a_distinct_contract(self):
        a=np.array([[64,.125]],np.float32);b=np.array([[1],[.25]],np.float32);seed=np.float32(-64)
        product=scalar_gemm(a,b)
        self.assertEqual(float(product[0,0]),64.03125)
        opencl=n.h(product+seed);htp=n.h(n.h(product)+seed)
        self.assertEqual(float(opencl[0,0]),.03125)
        self.assertEqual(float(htp[0,0]),0.)
        self.assertNotEqual(float(publish(opencl,'contract')[0,0]),float(publish(htp,'contract')[0,0]))

    def test_expansion_keeps_cubic_and_publication(self):
        x=n.h(np.array([-8,-4,-1,-0.,0.,.5,1,4,8],np.float32))
        np.testing.assert_array_equal(publish(x,'expand').view(np.uint32),n.publish(n.silu(x)).view(np.uint32))

    def test_postseed_can_differ_from_seeded_float32(self):
        a=np.array([[448,-448]],np.float32);b=np.full((2,1),448,np.float32);seed=np.float32(2**-9)
        seeded=n.h(scalar_gemm(a,b,seed));postseed=n.h(scalar_gemm(a,b)+seed)
        self.assertEqual(float(seeded[0,0]),0.)
        self.assertEqual(float(postseed[0,0]),2**-9)

    def test_nonfinite_range_differences_are_not_hidden(self):
        a=np.array([np.inf,-np.inf,np.nan,1.],np.float32)
        good=metrics(a,a);self.assertEqual(good['nonfinite_pattern_mismatches'],0)
        changed=a.copy();changed[0]=65504
        result=metrics(changed,a)
        self.assertEqual(result['nonfinite_pattern_mismatches'],1)
        self.assertFalse(result['finite'])
        self.assertIsNone(result['max_abs'])
        self.assertIsNone(result['rmse'])

    def test_zero_numeric_error_does_not_imply_bitwise_or_publication_parity(self):
        result=metrics(np.array([0.],np.float32),np.array([-0.],np.float32))
        self.assertEqual(result['max_abs'],0.)
        self.assertEqual(result['rmse'],0.)
        self.assertFalse(result['bitwise_equal_same_dtype'])
        self.assertEqual(result['signed_zero_mismatches'],1)
        self.assertEqual(result['e4_representation_changed_fraction'],1.)


class OfflineBoundaries(unittest.TestCase):
    def test_reset_composition_preserves_unclipped_raw_and_half_truncation(self):
        proxy=np.full((1,1,3),1-2**-12,np.float32);head=np.zeros((1,1,4),np.float32)
        raw,display=compose(proxy,head)
        np.testing.assert_array_equal(raw,proxy)
        np.testing.assert_array_equal(display,np.float32(1-2**-11))
        head[...,:3]=4
        raw,display=compose(proxy,head)
        self.assertTrue(np.all(raw>1))
        np.testing.assert_array_equal(display,1)

    def test_minimum_geometry_keeps_padded_levels(self):
        g=geometry(33,33)
        self.assertEqual(g['field'],[320,320])
        self.assertEqual(g['levels'],[[160,160],[80,80],[40,40],[20,20],[12,12],[8,8]])
        x=np.ones((20,20,1),np.float32);p=pool(x,[12,12])
        np.testing.assert_array_equal(p[:10,:10],1)
        self.assertEqual(np.count_nonzero(p[10:]),0)
        self.assertEqual(np.count_nonzero(p[:,10:]),0)

    def test_merge_retains_raw_branch_before_e4(self):
        low=np.full((2,2,32),1.0625,np.float32);skip=np.ones((4,4,32),np.float32)
        pub,raw=merge(low,skip,np.full(32,.0009765625,np.float32))
        self.assertTrue(np.any(raw!=pub))
        np.testing.assert_array_equal(raw,n.h(1.0625+.0009765625))
        np.testing.assert_array_equal(pub,n.publish(raw))

    def test_native_quantization_rounds_ties_and_clips(self):
        e=encoding(-1,1,8);step=e['scale'];zp=e['zero_point']
        # Exact powers-of-two test avoids floating representation ambiguity.
        e.update(scale=.125,zero_point=128)
        x=np.array([-.1875,-.0625,.0625,.1875,-100,100],np.float32)
        np.testing.assert_array_equal(quant(x,e),[126,128,128,130,0,255])
        np.testing.assert_array_equal(dequant(quant(np.array([0,1],np.float32),e),e),[0,1])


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


if __name__ == "__main__":
    unittest.main()
