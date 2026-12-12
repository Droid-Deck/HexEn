import unittest
import numpy as np
from nrprobe import numerics as n
from nrprobe.native_reference import scalar_gemm,metrics,publish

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

if __name__=='__main__':unittest.main()
