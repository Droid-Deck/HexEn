"""Synthetic schedules only. No DLLs or model weights required."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import distill as d, npu_windows, tune_npu_strips as q
from scripts.distill_quality import image_metrics, raw_errors
try:
    from test_tune_npu_strips import fixture
except ImportError:
    from tests.test_tune_npu_strips import fixture


def projection_fixture():
    nodes,t = fixture()
    def insert(name,kind,dims):
        t.append([name,kind,"16","0","0.25","13",str(len(dims)),*map(str,dims),"-"])
        return len(t)-1
    dims = (1,40,24,32)
    x = insert("features","1",dims)
    body = []
    for j,name in enumerate("qkv"):
        dst = insert(name+"proj","0",dims) if j<2 else j
        t[j][1] = "0"
        w = insert(name+"w","3",(1,1,32,32))
        b = insert(name+"b","3",(32,))
        body.append(dict(name="b00_"+name+"_c",type="Conv2d",inputs=[x,w,b],outputs=[dst],
                         params=[dict(name="stride",values=[1,1]),dict(name="group",value=1),
                                 dict(name="pad_amount",values=[0]*4)]))
    for j,name in enumerate("qk"):
        body.append(dict(name="b00_"+name+"n0",type="L2Norm",inputs=body[j]["outputs"],outputs=[j],
                         params=[dict(name="axis",value=3),dict(name="epsilon",value=1e-6)]))
    return body+nodes,t


class TestDistillation(unittest.TestCase):
    def test_mixed_schedule_keeps_border_strips(self):
        from scripts.profile_shifted import mixes
        plans = mixes("b30",[5]*7+[2],2)
        self.assertEqual(len(plans),3)
        self.assertEqual(len({tuple(p["b30"]) for p in plans}),3)
        for p in plans:
            rows = p["b30"]
            self.assertEqual((rows[0],rows[-1],sum(rows)),(5,2,37))
            self.assertEqual(rows.count(5),3)
            self.assertEqual(rows.count(2),11)

    def test_shifted_interior(self):
        n,t = fixture()
        for invalid in ([2,2],[1,4,0],[True,4],[5]):
            with self.assertRaises(ValueError):
                q.partition(5,invalid)
        plans = npu_windows.interior_plans("b00",[1]*5,3)
        self.assertEqual(plans["middle2"]["b00"],[1,2,1,1])
        q.reschedule(n,t,"b00",[1]*5)
        edges = [n[-1]["inputs"][i] for i in (0,-1)]
        npu_windows.restore_interior(n,t,"b00")
        self.assertEqual(n[-1]["inputs"][::2],edges)
        self.assertEqual(len(n[-1]["inputs"]),3)
        self.assertEqual(sum(op["type"]=="Softmax" for op in n),5)
        self.assertEqual(sum(op["type"]=="Transpose" for op in n),18)
        joined = next(op for op in n if op["name"]=="b00_interior_0")
        self.assertEqual(t[joined["outputs"][0]][7:11],["1","9","64","32"])
        d.estimate(n,t,d.PROFILES["v81"])

    def test_shared_pack(self):
        for mode,transposes in (("strip",4),("field",3),("spatial",8)):
            n,t = projection_fixture()
            q.apply_plan(n,t,{"windows":{"b00":mode}})
            self.assertEqual(sum(x["type"]=="Transpose" for x in n),transposes)
            self.assertEqual([t[x["outputs"][0]][7:11] for x in n if x["type"]=="Softmax"],
                             [["1","9","64","64"],["1","6","64","64"]])
            self.assertTrue(all(x["inputs"][1]==3 for x in n if x["type"]=="ElementWiseAdd"))
            stats = d.estimate(n,t,d.PROFILES["v81"],detail=True)
            self.assertGreater(stats["layout"],0)
            self.assertTrue(all(x["bytes"]%128==0 and x["producer"]<=x["last"]
                                for x in stats["intervals"]))
            npu_windows.verify(n,t,"b00",[3,2],3)

    def test_wrong_projection_or_norm_rejected(self):
        for j in (0,3):
            n,t = projection_fixture()
            if j:
                n[j]["params"][0]["value"] = 1
            else:
                n[j]["params"][0]["values"] = [2,2]
            with self.assertRaises(ValueError):
                q.apply_plan(n,t,{"windows":{"b00":"field"}})

    def test_cost_is_explicitly_uncalibrated(self):
        n,t = fixture()
        profile = d.PROFILES["v81"]
        stats = d.estimate(n,t,profile)
        self.assertIsNone(stats["bound_ms"])
        self.assertGreater(stats["weight_reuse"],1)
        self.assertGreater(stats["regions"]["b00"]["aliasable"],0)
        calibrated = dict(profile,rates=dict(hmx=1e20,hvx=1e20,ddr=1000))
        self.assertEqual(d.estimate(n,t,calibrated)["bound_ms"],stats["traffic"])
        with self.assertRaises(ValueError):
            d.estimate(n,t,d.PROFILES["v85"])

    def test_checkpoint_and_failure(self):
        with tempfile.TemporaryDirectory() as root:
            s = d.Store(root,dict(model="test",driver="1"))
            r = s.record({"a":1,"b":2})
            s.fail(r,ValueError("unsupported shape"))
            restored = s.record({"b":2,"a":1})
            self.assertEqual(restored,r)
            other = d.Store(root,dict(model="test",driver="2"))
            self.assertEqual(other.record(r["spec"]["variant"])["status"],"pending")
            path = Path(root)/r["key"]/"record.json"
            r["spec"]["driver"] = "3"
            path.write_text(json.dumps(r))
            with self.assertRaises(ValueError):
                s.record({"a":1,"b":2})

    def test_interruption_and_reverse_order(self):
        with tempfile.TemporaryDirectory() as root:
            s = d.Store(root,dict(model="test"))
            calls = []
            def rows():
                return {name:s.record(name) for name in ("stock","trial","broken")}
            def run(name,i):
                if name=="broken":
                    raise RuntimeError("bad input")
                if name=="trial" and len(calls)==1:
                    calls.append("interrupt")
                    raise KeyboardInterrupt
                calls.append(name)
                return {"duration":i}
            with self.assertRaises(KeyboardInterrupt):
                d.paired(s,rows(),2,run,lambda r:None)
            d.paired(s,rows(),2,run,lambda r:None)
            self.assertEqual(calls,["stock","interrupt","trial","trial","stock"])
            self.assertEqual(rows()["broken"]["status"],"failed")
            self.assertEqual(len(rows()["stock"]["rounds"]),2)

    def test_temporal_and_shadow_errors(self):
        x = np.zeros((8,8,3),np.uint8)
        y = x.copy()
        y[0,0] = 255
        reference,state = image_metrics(x,x)
        changed,_ = image_metrics(x,y,state)
        self.assertTrue(reference["exact"])
        self.assertLess(changed["ssim"],1)
        self.assertGreater(changed["shadow_mae"],0)
        self.assertGreater(changed["temporal_mae"],0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"trial").mkdir()
            np.array([2,3,4,5],"<u2").tofile(root/"0.out")
            np.array([2,3,4,65535],"<u2").tofile(root/"trial/0.out")
            stats = raw_errors(root,root/"trial",1,dict(out_scale=.5))
            self.assertEqual(stats["peak"],[0,0,0,65530])

    def test_mutable_attention_inputs_disable_repacking(self):
        from scripts.benchmark_ggml import run_case
        from unittest.mock import patch
        import subprocess
        report = dict(backend="hexagon",registry="HTP",trials=[dict(supported=True,
                      smoke_pass=True,resident={},with_transfers={},rmse=0,max_abs_error=0)])
        env = {"GGML_HEXAGON_RT_REPACK":"1"}
        with patch("scripts.benchmark_ggml.subprocess.run") as run:
            run.return_value = subprocess.CompletedProcess([],0,json.dumps(report).encode(),b"")
            run_case("hexagon","probe","folder",env,"attn_blocked",64,b"")
            self.assertEqual(run.call_args.kwargs["env"]["GGML_HEXAGON_RT_REPACK"],"0")
            self.assertEqual(env["GGML_HEXAGON_RT_REPACK"],"1")
            run_case("hexagon","probe","folder",env,"ffn_silu",512,b"")
            self.assertEqual(run.call_args.kwargs["env"],env)

    def test_paired_statistics(self):
        result = d.evidence([dict(median_ms=100)]*4,[dict(median_ms=t) for t in (99,98,98,97)])
        self.assertEqual(result["wins"],4)
        self.assertAlmostEqual(result["median_pct"],2)
        self.assertEqual(result["sign_tail"],1/16)
        with self.assertRaises(ValueError):
            d.evidence([dict(median_ms=1)],[])

    def test_beam_keeps_alternate_layout(self):
        candidates = [dict(exact=True,median_ms=i+1,spec=dict(variant=dict(windows={"b00":m})))
                      for i,m in enumerate(("strip","strip","field"))]
        self.assertEqual(d.beam(candidates,2),[candidates[0],candidates[2]])
        for p in d.neighbors({},"b70",dict(b00=4,b70=2),640):
            self.assertLessEqual(p.get("b00",1)*80,384)
            self.assertLessEqual(p.get("b70",1)*81,384)
