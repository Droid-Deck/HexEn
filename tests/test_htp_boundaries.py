"""Hexagon block-zero and first encoder stage contracts."""
import json
from pathlib import Path
import unittest

import numpy as np

from nrprobe.blocks import Spec, synthetic_weights, window_pack, window_unpack
from nrprobe.htp_block0 import operation as block_operation, scalar, tensor_param
from nrprobe.htp_encoder1 import independent_tail, operation as encoder_operation, pool
from nrprobe.quant_ffn import dequant, quant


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
        x=np.zeros((1,1,2,32),np.float32);x[0,0,1,:2]=[3,4];y=block_operation('L2Norm',[x],[]);self.assertTrue(np.isfinite(y).all());np.testing.assert_array_equal(y[0,0,0],0);np.testing.assert_allclose(y[0,0,1,:2],[.6,.8])
    def test_softmax_uses_last_axis_and_retains_bias(self):
        z=np.array([[[[0,0,2]]]],np.float32);p=block_operation('Softmax',[z],[scalar('axis',3)]);np.testing.assert_allclose(p.sum(-1),1);self.assertGreater(float(p[0,0,0,2]),.75)
    def test_native_matmul_operand_encodings_match_driver_constraint(self):
        root=Path(__file__).resolve().parents[1];p=root/'results/htp_block0/tail_encodings_v3_a16.json'
        if not p.is_file(): self.skipTest('local results/htp_block0 artifact not present in clean checkout')
        e=json.loads(p.read_text());self.assertEqual(e['v']['zero_point'],32768);self.assertEqual(e['k_normal']['zero_point'],32768)


class EncoderStageBoundaries(unittest.TestCase):
    def test_pool_preserves_channels_and_averages_exact_four_positions(self):
        x=np.arange(1*4*6*3,dtype=np.float32).reshape(1,4,6,3);actual=pool(x)
        for row in range(2):
            for col in range(3):np.testing.assert_array_equal(actual[0,row,col],x[0,row*2:row*2+2,col*2:col*2+2].mean((0,1)))
    def test_shift_padding_is_real_zero_not_repeated_border(self):
        x=np.ones((1,8,8,96),np.float32);params=[scalar('scheme',0),tensor_param('pad_amount',[[0,0],[4,4],[4,4],[0,0]],[4,2]),scalar('pad_constant_value',0.,'float')];y=encoder_operation('Pad',[x],params)
        np.testing.assert_array_equal(y[0,:4],0);np.testing.assert_array_equal(y[0,4:12,4:12],1);np.testing.assert_array_equal(y[0,12:],0)
        q=y.reshape(2,8,2,768).transpose(0,2,1,3).reshape(4,1,64,96)
        np.testing.assert_array_equal(q[0,0].reshape(8,8,96)[4:,4:],1);np.testing.assert_array_equal(q[0,0].reshape(8,8,96)[:4],0)
    def test_shifted_oracle_matches_existing_window_membership(self):
        rng=np.random.default_rng(17);x=rng.normal(0,.25,(8,8,32)).astype(np.float32);w=synthetic_weights(Spec(32,8,8),seed=8);qkv=(x@w['qkv']).reshape(8,8,3,32);q,k,v=(qkv[...,i,:] for i in range(3));q=q/np.linalg.norm(q,axis=-1,keepdims=True)*w['temperature'][0];k=k/np.linalg.norm(k,axis=-1,keepdims=True);s=Spec(32,8,8,phase=1)
        q,k,v=[window_pack(z,s) for z in (q,k,v)];scores=q@k.swapaxes(-1,-2)+w['prior'][0];ex=np.exp(scores-scores.max(-1,keepdims=True));context=(ex/ex.sum(-1,keepdims=True))@v;expected=window_unpack(context,s)@w['projection']+x*w['attn_scale'];np.testing.assert_allclose(independent_tail(x,w,4),expected,atol=1e-6,rtol=1e-5)
    def test_skip_and_down_shapes_are_distinct_contracts(self):
        skip=np.ones((1,160,160,32),np.float32);weights=np.ones((32,64),np.float32);down=pool(skip)@weights;self.assertEqual(skip.shape,(1,160,160,32));self.assertEqual(down.shape,(1,80,80,64));np.testing.assert_array_equal(down,32)
    def test_real_zero_padding_commutes_with_unbiased_projection(self):
        rng=np.random.default_rng(23);x=rng.normal(size=(1,8,8,32)).astype(np.float32);w=rng.normal(size=(32,96)).astype(np.float32);pad=((0,0),(4,4),(4,4),(0,0));np.testing.assert_allclose(np.pad(x@w,pad),np.pad(x,pad)@w,atol=1e-5,rtol=1e-5)
    def test_layout_variant_does_not_recalibrate_existing_tensors(self):
        root=Path(__file__).resolve().parents[1]/'results/htp_encoder1'
        if not (root/'encodings_v1.json').is_file(): self.skipTest('local results/htp_encoder1 artifact not present in clean checkout')
        old=json.loads((root/'encodings_v1.json').read_text());new=json.loads((root/'encodings_prepad.json').read_text());self.assertEqual(set(new)-set(old),{'b2_padded_ffn'});self.assertTrue(all(new[k]==v for k,v in old.items()));self.assertEqual(new['b2_padded_ffn'],old['b2_ffn'])
    def test_production_exports_preserve_both_required_outputs(self):
        root=Path(__file__).resolve().parents[1]/'results/htp_encoder1/exports'
        if not (root/'camera_stage_v1/specs.json').is_file(): self.skipTest('local results/htp_encoder1 artifact not present in clean checkout')
        for variant in ('camera_stage_v1','camera_prepad'):
            s=json.loads((root/variant/'specs.json').read_text());self.assertEqual([v['name'] for v in s if v['role']==1],['input']);self.assertEqual({v['name'] for v in s if v['role']==2},{'b2_raw','down_raw'})
    def test_native_guard_restores_consumed_zero_padding(self):
        root=Path(__file__).resolve().parents[1]/'results/htp_encoder1'
        if not (root/'guarded_numerical.json').is_file(): self.skipTest('local results/htp_encoder1 artifact not present in clean checkout')
        d=json.loads((root/'guarded_numerical.json').read_text())['camera_guarded_diagnostic'];self.assertGreater(d['b2_projected_qkv']['padded_max_abs'],0);self.assertEqual(d['b2_guarded_qkv']['padded_max_abs'],0);self.assertEqual(d['b2_q_normal']['padded_max_abs'],0);self.assertTrue(d['b2_raw']['diagnostic_vs_production_codes_equal']);self.assertTrue(d['down_raw']['diagnostic_vs_production_codes_equal'])
    def test_repaired_layout_retains_both_production_buffers(self):
        root=Path(__file__).resolve().parents[1]/'results/htp_encoder1/native'
        if not (root/'camera_stage_v1/output0.bin').is_file(): self.skipTest('local results/htp_encoder1 artifact not present in clean checkout')
        for scene in ('camera','chelsea','stk_night_whole'):
            for i in (0,1):self.assertEqual((root/(scene+'_stage_v1')/f'output{i}.bin').read_bytes(),(root/(scene+'_guarded')/f'output{i}.bin').read_bytes())


if __name__ == "__main__":
    unittest.main()
