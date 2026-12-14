"""Full GGUF network safety checks and optional local graph smoke tests."""
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts import gguf_full as full
from scripts.export_gguf_network import Writer


class FullGraphTests(unittest.TestCase):
    def test_four_channels_are_not_interchangeable(self):
        ref=np.random.default_rng(12).normal(size=(48,4)).astype(np.float32)
        result=ref.copy()
        result[:,3]+=1
        stats=full.compare(result,ref)
        self.assertEqual(stats["rgb_feature_rmse"],0)
        self.assertGreater(stats["temporal_sigmoid_mae"],0.1)
        self.assertAlmostEqual(stats["rmse"],.5,places=6)
        for y in (ref[:-1],np.zeros_like(ref),ref*np.nan):
            with self.assertRaises((ValueError,RuntimeError)):
                full.compare(y,ref)

    def test_writer_rejects_nonfinite_and_repeated_parameters(self):
        stream=io.BytesIO()
        writer=Writer(stream)
        writer.put("bias",[1,2,3])
        self.assertEqual(stream.tell(),32)
        with self.assertRaises(ValueError):
            writer.put("bias",[1])
        with self.assertRaises(ValueError):
            writer.put("other",[np.inf])

    def fixture(self,root):
        meta=dict(preset="b",width=320,height=192,existing_qnn_ms=dict(median=6,p95=7))
        for key,suffix,size in (("model",".gguf",64),("input","-input.f32",320*192*128),
                                ("reference","-qnn.f32",320*192*16)):
            f=root/("full-b-320"+suffix)
            f.write_bytes(bytes(size))
            meta[key+"_sha256"]=full.gx.sha(f)
        (root/"full-b-320.json").write_text(json.dumps(meta))

    def test_changed_fixture_never_launches(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(full.gx,"OUT",Path(tmp)), \
                patch.object(full.subprocess,"run") as launch:
            self.fixture(Path(tmp))
            (Path(tmp)/"full-b-320.gguf").write_bytes(b"x"*64)
            with self.assertRaises(ValueError):
                full.benchmark("b",320,"hexagon",2)
            launch.assert_not_called()

    def test_driver_error_and_stub_never_become_hardware_numbers(self):
        trial=dict(kernel="hexen-full-b",blocks=30,dispatches=1,unsupported=[],width=320,height=192,
                   simulated=True)
        fake=dict(backend="hexagon",registry="HTP",trials=[trial])
        with tempfile.TemporaryDirectory() as tmp, patch.object(full.gx,"OUT",Path(tmp)), \
                patch.object(full.gx,"build",return_value="probe"), \
                patch.object(full.gx,"check_runtime") as verify, patch.object(full.subprocess,"run") as launch:
            self.fixture(Path(tmp))
            launch.return_value=subprocess.CompletedProcess([],1,b"",b"Failed to open SCManager. Error: 5")
            with self.assertRaises(PermissionError):
                full.benchmark("b",320,"hexagon",2)
            self.assertEqual(launch.call_count,1)
            verify.assert_called_once_with(full.gx.RUNTIME,htp_only=True)
            launch.return_value=subprocess.CompletedProcess([],0,json.dumps(fake).encode()+b"\n",b"running in stub mode")
            with self.assertRaises(RuntimeError):
                full.benchmark("b",320,"hexagon",2)
            for call in launch.call_args_list:
                self.assertEqual(call.args[0][2],"hexagon")

    def test_lowering_volume_includes_multi_output_nodes(self):
        trace="HTP0 execute-op MUL_MAT_NX|qkv|32:128 -> 32:128 x 32:128|f32 -> f16 x f32|flags 0\n"
        data=full.planned_volume(trace+"HTP0 execute-op INVALID|----")
        self.assertEqual(data["output_bytes"],32*128*6)
        self.assertEqual(data["unparsed_ops"],1)

    def test_profile_separates_batch_and_operation_totals(self):
        trace="\n".join([
            "HTP0 profile-op OPBATCH|n-ops 3|usec 55 cycles 140",
            "HTP0 profile-op MUL|a|usec 8 cycles 30",
            "HTP0 profile-op MUL|b|usec 12 cycles 40",
            "HTP0 profile-op MUL_MAT+ADD|c|usec 32 cycles 60"])
        p=full.aggregate_profile(trace)
        self.assertEqual(p["batch_records"],1)
        self.assertEqual(p["op_usec"],{"MUL":20,"MUL_MAT+ADD":32})
        self.assertEqual(p["op_count"]["MUL"],2)

    def test_profile_never_used_for_timing(self):
        trial=dict(kernel="hexen-full-b",blocks=30,dispatches=1,unsupported=[],width=320,height=192,
                   resident_ms={"median":17})
        fake=dict(backend="hexagon",registry="HTP",trials=[trial])
        with tempfile.TemporaryDirectory() as tmp, patch.object(full.gx,"OUT",Path(tmp)), \
                patch.object(full.gx,"build",return_value="probe"), \
                patch.object(full.gx,"check_runtime"), patch.object(full.subprocess,"run") as launch:
            self.fixture(Path(tmp))
            values=np.arange(320*192*4,dtype="<f4").tobytes()
            path=Path(tmp)/"full-b-320-qnn.f32"
            path.write_bytes(values)
            info=Path(tmp)/"full-b-320.json"
            meta=json.loads(info.read_bytes())
            meta["reference_sha256"]=full.gx.sha(path)
            full.save_json(info,meta)
            stdout=json.dumps(fake).encode()+b"\n"+values
            launch.return_value=subprocess.CompletedProcess([],0,stdout,b"HTP0 profile-op MUL|usec 6 cycles 7")
            result=full.benchmark("b",320,"hexagon",1,lower=1,profile=True)
            self.assertEqual(launch.call_args.kwargs["env"]["GGML_HEXAGON_OPLOWER"],"1")
            self.assertEqual(result["profile"]["op_usec"],{"MUL":6})
            self.assertNotIn("resident_ms",result["trials"][0])
            self.assertNotIn("qnn_over_ggml_latency",result)

    def test_local_complete_plans(self):
        if not (full.gx.OUT/"ggml_plan.exe").exists():
            self.skipTest("Optional upstream host planner unavailable")
        for preset,blocks in (("a",70),("b",30)):
            if not (full.gx.OUT/f"full-{preset}-320.json").is_file():
                self.skipTest("No local full-model fixtures")
            result=full.benchmark(preset,320,"plan",1)
            trial=result["trials"][0]
            self.assertEqual(trial["blocks"],blocks)
            self.assertFalse(trial["unsupported"])
            self.assertEqual(result["operations"]["FLASH_ATTN_EXT"],blocks)
            self.assertNotIn("resident_ms",trial)
            self.assertNotIn("qnn_over_ggml_latency",result)
