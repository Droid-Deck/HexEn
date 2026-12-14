"""Capture provenance, image geometry and shared comparison scales."""
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from nrprobe.capture_compare import compare, sha
from nrprobe.quality import prepare, regions
# error_image lives in the gitignored scripts/archive/ research folder.
try:
    from scripts.quality_visuals import error_image
except ImportError:
    error_image = None


class CaptureDomains(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.p=Path(self.temp.name)
        np.save(self.p/'ref.npy',np.zeros((2,3,3),np.float32));np.ones((2,3,4),'<f4').tofile(self.p/'out.bin')
        self.r=dict(file='ref.npy',sha256=sha(self.p/'ref.npy'),width=3,height=2,channels=3,dtype='float32',domain='composed-image',color_space='sRGB-code',publication='clip01-rtz-half',request_sha256='a'*64,input_sha256='b'*64,controls={'DLSSNR.Reset':1},model_version='310.9.16.0',preset=2,feature16_file_sha256='d'*64)
        o=dict(file='out.bin',sha256=sha(self.p/'out.bin'),width=3,height=2,channels=4,dtype='float32',domain='native-composed-resource',color_space='sRGB-code',fresh_index=0,reset_evaluation_index=0,input_sha256='b'*64,controls_submitted={'DLSSNR.Reset':{'submitted':1,'consumption_demonstrated':False}})
        self.c=dict(status='capture_completed',category='compatibility-runtime',compatibility_note='UNIT TEST ONLY: no execution',request_sha256='a'*64,input_sha256='b'*64,request=dict(controls=self.r['controls'],model_version='310.9.16.0',preset=2),resource_contract={'publication':'unknown'},outputs=[o,copy.deepcopy(o)])
    def run_compare(self):
        for name,x in [('ref.json',self.r),('capture.json',self.c)]:(self.p/name).write_text(json.dumps(x))
        return compare(self.p/'ref.json',self.p/'capture.json')
    def test_interface_comparison_retains_category_and_uncertainty(self):
        a=self.run_compare();self.assertEqual(a['category'],'compatibility-runtime');self.assertEqual(a['outputs'][0]['rgb']['rmse'],1);self.assertTrue(a['repeatability'][0]['bitwise_equal']);self.assertFalse(a['native_numerical_parity_claimed'])
    def test_head_and_unclipped_rgb_rejected(self):
        for domain in ('model-head','unclipped-rgb'):
            self.r['domain']=domain
            with self.assertRaisesRegex(ValueError,'cannot be compared'):self.run_compare()
    def test_corrupt_output_rejected(self):
        (self.p/'out.bin').write_bytes(b'wrong')
        with self.assertRaisesRegex(ValueError,'SHA256'):self.run_compare()
    def test_request_mismatch_rejected(self):
        self.c['input_sha256']='c'*64
        with self.assertRaisesRegex(ValueError,'identity'):self.run_compare()
    def test_matched_label_without_features_rejected(self):
        self.c.update(category='matched-internal-input',nvidia_executed=True,model=dict(sha256='c'*64,version='310.9.16.0',authenticode=dict(valid=True,subject='NVIDIA')),core=dict(sha256='f'*64,authenticode=dict(valid=True,subject='NVIDIA')));self.c['request']['dll_sha256']='c'*64
        with self.assertRaisesRegex(ValueError,'captured native prepared'):self.run_compare()
    def test_incomplete_capture_rejected(self):
        self.c['status']='failed'
        with self.assertRaisesRegex(ValueError,'did not complete'):self.run_compare()
    def test_submitted_control_mismatch_rejected(self):
        self.c['outputs'][0]['controls_submitted']['DLSSNR.Reset']['submitted']=0
        with self.assertRaisesRegex(ValueError,'submitted control'):self.run_compare()


class QualityContract(unittest.TestCase):
    def test_rectangular_extension_preserves_square_arithmetic(self):
        buffer=io.BytesIO();a=np.arange(64*48*3,dtype=np.uint8).reshape(48,64,3);Image.fromarray(a).save(buffer,format='PNG');data=buffer.getvalue()
        p,x,g=prepare(io.BytesIO(data),33);p2,x2,g2=prepare(io.BytesIO(data),[33,33])
        np.testing.assert_array_equal(p,p2);np.testing.assert_array_equal(x,x2);self.assertEqual(g,g2)

    def test_rectangular_roi_projects_separate_axes(self):
        m=regions((160,160,32),[320,180],0)
        self.assertEqual(int(m.sum()),160*90);self.assertTrue(m[89,159]);self.assertFalse(m[90,0])

    @unittest.skipIf(error_image is None, "needs private scripts/archive research modules")
    def test_difference_scale_is_shared_not_per_image(self):
        ref=np.zeros((1,2,3),np.float32);x=np.full_like(ref,.01);large=x.copy();large[0,1]=.1
        first=np.asarray(error_image(ref,x));second=np.asarray(error_image(ref,large))
        np.testing.assert_array_equal(first[0,0],second[0,0]);self.assertEqual(int(second[0,1,0]),255)
        self.assertTrue(45<int(first[0,0,0])<60)


if __name__ == "__main__":
    unittest.main()
