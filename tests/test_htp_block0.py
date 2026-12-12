import unittest,json
from pathlib import Path
import numpy as np
from nrprobe.htp_block0 import operation,scalar,tensor_param
from nrprobe.quant_ffn import quant,dequant

class AdaptedBlockBoundaries(unittest.TestCase):
    def test_u8_to_u16_interface_keeps_all_256_codes(self):
        root=Path(__file__).resolve().parents[1];p=root/'results/htp_block0/tail_encodings_v3_a16.json'
        if not p.is_file(): self.skipTest('local results/htp_block0 artifact not present in clean checkout')
        e=json.loads(p.read_text());q=np.arange(256,dtype=np.uint8);x=dequant(q,e['output']);wide=quant(x,e['interface_u16']);np.testing.assert_array_equal(wide,np.arange(256,dtype=np.uint16)*257)
        np.testing.assert_allclose(dequant(wide,e['interface_u16']),x,rtol=1e-6,atol=1e-6)
    def test_layout_preserves_spatial_window_membership_and_inverse(self):
        # Four rows/cols of windows, channels contiguous. Coordinate impulses
        # expose crossing an eight-pixel window boundary or mixing channels.
        x=np.arange(16*16*3,dtype=np.float32).reshape(1,16,16,3);p=x.reshape(2,8,2,24).transpose(0,2,1,3).reshape(4,1,64,3)
        np.testing.assert_array_equal(p[1,0].reshape(8,8,3),x[0,:8,8:16]);np.testing.assert_array_equal(p.reshape(2,2,8,24).transpose(0,2,1,3).reshape(x.shape),x)
    def test_normalization_zero_is_finite_and_nonzero_vector_unit(self):
        x=np.zeros((1,1,2,32),np.float32);x[0,0,1,:2]=[3,4];y=operation('L2Norm',[x],[]);self.assertTrue(np.isfinite(y).all());np.testing.assert_array_equal(y[0,0,0],0);np.testing.assert_allclose(y[0,0,1,:2],[.6,.8])
    def test_softmax_uses_last_axis_and_retains_bias(self):
        z=np.array([[[[0,0,2]]]],np.float32);p=operation('Softmax',[z],[scalar('axis',3)]);np.testing.assert_allclose(p.sum(-1),1);self.assertGreater(float(p[0,0,0,2]),.75)
    def test_native_matmul_operand_encodings_match_driver_constraint(self):
        root=Path(__file__).resolve().parents[1];p=root/'results/htp_block0/tail_encodings_v3_a16.json'
        if not p.is_file(): self.skipTest('local results/htp_block0 artifact not present in clean checkout')
        e=json.loads(p.read_text());self.assertEqual(e['v']['zero_point'],32768);self.assertEqual(e['k_normal']['zero_point'],32768)

if __name__=='__main__':unittest.main()
