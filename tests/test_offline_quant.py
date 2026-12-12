import unittest
import numpy as np
from nrprobe.offline import pool,merge,geometry,compose
from nrprobe.quant_ffn import encoding,quant,dequant
from nrprobe import numerics as n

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

if __name__=='__main__':unittest.main()
