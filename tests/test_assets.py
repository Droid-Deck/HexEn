import json
from pathlib import Path
import tempfile
import unittest
from nrprobe.assets import expected_sizes,validate


class AssetsTests(unittest.TestCase):
    def test_both_layout_schemas_close_on_actual_resource_payload_sizes(self):
        a,b=expected_sizes('preset-a'),expected_sizes('preset-b')
        self.assertEqual((len(a),sum(a.values())),(153,147683778))
        self.assertEqual((len(b),sum(b.values())),(77,113887490))
        self.assertEqual(b['block2.layer0.layer'],22720)
        self.assertEqual(b['block11.layer0.layer'],4194320)
        self.assertEqual(b['block30.layer0.blend_scale'],2)

    def test_wrong_resource_is_rejected_before_stage_files_are_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest={'totals':{'blockCount':31,'tensorCount':77},'tensors':[{}]*77,
                      'source':{'resource':'WEIGHTS_HT'}}
            (Path(tmp)/'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'resource/preset'):validate(tmp,'preset-b')

    def test_path_traversal_is_rejected_before_reading(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest={'totals':{'blockCount':31,'tensorCount':77},'tensors':[{}]*77,
                      'source':{'resource':'WEIGHTS_CC_SMALL_FP8'},
                      'stages':[{'id':str(i),'file':'../../outside.bin'} for i in range(11)]}
            (Path(tmp)/'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'unsafe stage path'):validate(tmp,'preset-b')


if __name__=='__main__':unittest.main()
