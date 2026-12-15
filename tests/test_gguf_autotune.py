"""Unattended GGML job control with deterministic, isolated fake measurements."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import gguf_autotune as tune


class AutoTuneTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def sample(self,label,preset,width,backend,runs,baseline=None,profile=False):
        row = dict(status="checked",model="m",input="x",reference="ref",
                   median=8 if label=="HVX batch" else 10,p95=10,peak=0,qnn=3)
        if profile:
            row["profile"]=dict(op_usec={"FLASH_ATTN_EXT":8000},submissions=2)
        return row, object()

    def grid(self, fn):
        result = {}
        with patch.object(tune,"timed",side_effect=fn):
            tune.run_grid("a",512,"hexagon",5,result,lambda msg: None,self.root)
        return result

    def test_reject_bad_samples_confirm_and_profile(self):
        def measure(label,*args,**kwargs):
            if label=="Explicit C32":
                raise RuntimeError("Nonfinite network output")
            row,y=self.sample(label,*args,**kwargs)
            if label=="HMX heads":
                row.update(status="rejected",median=1,peak=.04)
            return row,y
        g=self.grid(measure)
        self.assertEqual(g["winner"],"HVX batch")
        self.assertEqual(g["trials"]["Explicit C32"]["status"],"failed")
        self.assertEqual(g["profiles"][tune.BASE]["ms"]["FLASH_ATTN_EXT"],4.)
        self.assertEqual(list(g["confirmation"]),["HVX batch",tune.BASE])

    def test_repeat_tail_regression_keeps_baseline(self):
        def measure(label,preset,width,backend,runs,*args,**kwargs):
            row,y=self.sample(label,preset,width,backend,runs,*args,**kwargs)
            if label=="HVX batch" and runs>=10:
                row["p95"]=12
            return row,y
        self.assertEqual(self.grid(measure)["winner"],tune.BASE)

    def test_no_device_fallback(self):
        with patch.object(tune,"timed",side_effect=PermissionError("denied")) as invoke:
            with self.assertRaises(PermissionError):
                tune.run_grid("a",512,"hexagon",5,{},lambda msg: None,self.root)
            invoke.assert_called_once()
            self.assertEqual(invoke.call_args.args[3],"hexagon")

    def test_resume_skips_completed_grid_and_invalidates_changed_settings(self):
        cases=[("a",512),("b",512)]
        def measure(label,preset,*args,**kwargs):
            if preset=="b":
                raise PermissionError("denied")
            return self.sample(label,preset,*args,**kwargs)
        with patch.object(tune,"timed",side_effect=measure):
            with self.assertRaises(PermissionError):
                tune.run(self.root,cases,"hexagon",5,False)
        state=json.loads((self.root/"latest.json").read_bytes())
        self.assertEqual(state["status"],"stopped")
        with patch.object(tune,"timed",side_effect=self.sample) as calls:
            self.assertEqual(tune.run(self.root,cases,"hexagon",5,False),0)
            self.assertEqual({call.args[1] for call in calls.call_args_list},{"b"})
        done=json.loads((self.root/"latest.json").read_bytes())
        self.assertEqual(done["id"],state["id"])
        self.assertNotIn('http-equiv="refresh"',tune.dashboard(done))
        self.assertNotEqual(done["signature"],tune.fingerprint(cases,6,"hexagon"))
        self.assertEqual(done["status"],"complete")

    def test_confirmed_costs_and_missing_profile(self):
        g=self.grid(self.sample)
        g["confirmation"]["HVX batch"]["median"]=7.5
        ms=g["profiles"]["HVX batch"]["ms"]
        ms.update(MUL_MAT=2, MUL_MAT_NX=1.25, GET_ROWS=0.5)
        gap=tune.performance_gap(g)
        self.assertEqual(gap["multiple"],2.5)
        self.assertEqual(gap["non_flash_ms"],3.75)
        self.assertEqual(gap["matmul_ms"],3.25)
        g["profiles"].clear()
        self.assertNotIn("non_flash_ms",tune.performance_gap(g))
        g["confirmation"]["HVX batch"]["qnn"]=0
        self.assertIsNone(tune.performance_gap(g))

    def test_explicit_attention_does_not_credit_all_attention_to_flash(self):
        g=self.grid(self.sample)
        g["winner"]="Bias + softmax"
        g["profiles"][g["winner"]]={"ms":{"FLASH_ATTN_EXT":4,"SOFT_MAX":9}}
        self.assertNotIn("non_flash_ms",tune.performance_gap(g))

    def test_lock_blocks_duplicate_job(self):
        with tune.lock_run(self.root) as granted:
            self.assertTrue(granted)
            with tune.lock_run(self.root) as duplicate:
                self.assertFalse(duplicate)
        with tune.lock_run(self.root) as released:
            self.assertTrue(released)
