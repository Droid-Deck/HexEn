import unittest,io
from pathlib import Path
import numpy as np
from PIL import Image
from nrprobe.quality import prepare,regions
from scripts.quality_visuals import error_image

class QualityContract(unittest.TestCase):
    def test_rectangular_extension_preserves_square_arithmetic(self):
        buffer=io.BytesIO();a=np.arange(64*48*3,dtype=np.uint8).reshape(48,64,3);Image.fromarray(a).save(buffer,format='PNG');data=buffer.getvalue()
        p,x,g=prepare(io.BytesIO(data),33);p2,x2,g2=prepare(io.BytesIO(data),[33,33])
        np.testing.assert_array_equal(p,p2);np.testing.assert_array_equal(x,x2);self.assertEqual(g,g2)

    def test_rectangular_roi_projects_separate_axes(self):
        m=regions((160,160,32),[320,180],0)
        self.assertEqual(int(m.sum()),160*90);self.assertTrue(m[89,159]);self.assertFalse(m[90,0])

    def test_difference_scale_is_shared_not_per_image(self):
        ref=np.zeros((1,2,3),np.float32);x=np.full_like(ref,.01);large=x.copy();large[0,1]=.1
        first=np.asarray(error_image(ref,x));second=np.asarray(error_image(ref,large))
        np.testing.assert_array_equal(first[0,0],second[0,0]);self.assertEqual(int(second[0,1,0]),255)
        self.assertTrue(45<int(first[0,0,0])<60)

if __name__=='__main__':unittest.main()
