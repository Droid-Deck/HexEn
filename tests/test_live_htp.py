"""Regression tests for isolated V81 startup and per-child SDK selection."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from nrprobe.dependency_check import resolve_runtime_sdk, sdk_htp_environment
from scripts import check_dependencies as check
from scripts import run_universal_overlay as overlay


class GgmlPlannerTests(unittest.TestCase):
    def test_window_layout_and_temperature(self):
        import numpy as np
        from scripts.ggml_preseta import windows, attention_reference
        x = np.arange(4096*32).reshape(8,512,32)
        w = windows(x)
        self.assertEqual(w.shape, (64,64,32))
        np.testing.assert_array_equal(w[1], x[:,8:16].reshape(64,32))
        q = np.zeros((1,2,1))
        v = np.array([[[0.],[1.]]])
        bias = np.array([[0.,1.],[0.,1.]])
        result = attention_reference(q,q,v,bias,0.5)
        np.testing.assert_allclose(result, 1/(1+np.exp(-0.5)), rtol=1e-6)

    def test_gguf_format_rejects_malformed_and_stale_masks(self):
        from scripts.gguf_swin import header, unpack
        hdr, offsets, size = header(0.6, 1.e-6)
        self.assertEqual(len(hdr)%32,0)
        self.assertTrue(all(i%32==0 for i in offsets.values()))
        raw = hdr+bytes(size)
        weights, beta, eps = unpack(raw)
        self.assertEqual(weights["ffn.up"].shape,(128,32))
        self.assertAlmostEqual(beta,0.6)
        broken = bytearray(raw)
        broken[len(hdr)+offsets["attn.mask"]+1]=63
        for bad in (raw[:-1],b"WRNG"+raw[4:],broken):
            with self.assertRaises(ValueError):
                unpack(bad)

    def test_profile_is_separate_from_planner(self):
        from scripts.gguf_swin import device_profile
        lines=["HTP0 execute-op MUL|flags 0x0", "HTP0 profile-op MUL|flags 0|usec 6 cycles 103 start 1 mhz 3",
               "HTP0 profile-op bad line", "HTP0 profile-op OPBATCH|n-ops 1|usec 7 cycles 106 start 0"]
        self.assertEqual(device_profile("\n".join(lines)),[
            {"op":"MUL","usec":6,"cycles":103},{"op":"OPBATCH","usec":7,"cycles":106}])

    def test_encoder_schema_checks_every_block(self):
        from scripts import gguf_swin as app
        fields={(prefix,key):value for prefix in app.SHIFTS
                for key,value in (("beta",0.6),("epsilon",1.e-6))}
        hdr,offsets,size=app.make_header("encoder1",fields)
        raw=hdr+bytes(size)
        self.assertEqual(len(offsets),40)
        self.assertEqual(len(app.unpack_stage(raw,"encoder1")),4)
        with self.assertRaises(ValueError):
            app.unpack(raw)
        broken=bytearray(raw)
        broken[len(hdr)+offsets["b04.attn.mask"]+1]=63
        with self.assertRaises(ValueError):
            app.unpack_stage(broken,"encoder1")
        fields["b02.","beta"]=float("nan")
        with self.assertRaises(ValueError):
            app.unpack_stage(app.make_header("encoder1",fields)[0]+bytes(size),"encoder1")

    def test_encoder_shift_padding_and_crop(self):
        import numpy as np
        from scripts import gguf_swin as app
        x=np.arange(16*24*32).reshape(16,24,32)+1
        packed=app.pack(x)
        np.testing.assert_array_equal(app.raster(packed,24),x)
        seen=[]
        def check(windows,dy,dx):
            img=app.raster(windows,24+2*dx)
            np.testing.assert_array_equal(img,np.pad(x,((dy,dy),(dx,dx),(0,0))))
            seen.append(len(windows))
            return windows
        shifts=[(0,0),(4,4),(0,4),(4,0)]
        with patch.object(app,"reference",side_effect=check):
            np.testing.assert_array_equal(app.stage_reference(packed,shifts,24),packed)
        self.assertEqual(seen,[384,768,512,576])

    def test_tuner_reference_identity_and_hardware_isolation(self):
        import numpy as np
        from scripts import gguf_tune as tune, gguf_swin as app
        x=np.zeros((512,32),dtype="<f4")
        with tempfile.TemporaryDirectory() as tmp, patch.object(app.gx,"OUT",Path(tmp)), \
                patch.object(app,"run",side_effect=PermissionError("driver discovery denied")) as launch:
            target=tune.reference_file(Path(tmp),b"test",x,"encoder1",64)
            for params in ((b"other",x,"encoder1",64),(b"test",x+1,"encoder1",64),
                           (b"test",x,"encoder1",32),(b"test",x,"b00",64)):
                self.assertNotEqual(target,tune.reference_file(Path(tmp),*params))
            with self.assertRaises(ValueError):
                tune.sweep(app,b"test",x,"hexagon","encoder1",64,2,None)
            launch.assert_not_called()
            target.write_bytes(x.tobytes())
            with self.assertRaises(PermissionError):
                tune.sweep(app,b"test",x,"hexagon","encoder1",64,2,None)
            self.assertEqual(launch.call_count,1)
            self.assertEqual(launch.call_args.args[2],"hexagon")
            report=json.loads(next(Path(tmp).glob("tune*.json")).read_bytes())
            self.assertIn("blocked",report)
            self.assertNotIn("lowest_median",report)

    def test_tuner_excludes_incorrect_and_incomplete_profiles(self):
        import numpy as np
        from scripts import gguf_tune as tune, gguf_swin as app
        x=np.zeros((512,32),dtype="<f4")
        def run(raw,features,backend,mode,**kwargs):
            self.assertEqual(backend,"hexagon")
            times=dict(median_us=1 if mode=="plain" else 2,p95_us=5)
            trial=dict(resident=times,with_transfers=times,nodes=2,buffer_bytes=16,gathers=0)
            return {"trials":[trial]},features+int(mode=="plain")
        with tempfile.TemporaryDirectory() as tmp, patch.object(app.gx,"OUT",Path(tmp)), \
                patch.object(app,"run",side_effect=run), \
                patch.object(tune,"candidates",return_value={"bad":{"mode":"plain"},"ok":{"mode":"flash"}}):
            report=json.loads(tune.sweep(app,b"test",x,"hexagon","encoder1",64,2,x).read_bytes())
            self.assertIn("bad",report["rejected"])
            self.assertNotIn("bad",report["summary"])
            self.assertEqual(report["lowest_median"],"ok")
            self.assertEqual(len(report["samples"]["ok"]),2)
        self.assertNotIn("fixed",tune.candidates("hexagon",36864))

    def test_encoder_native_rectangular_windows_when_installed(self):
        import numpy as np
        from scripts import gguf_swin as app
        if not (app.ENCODER.is_file() and app.gx.RUNTIME.is_dir() and overlay.COMPILER.is_file()):
            self.skipTest("Optional local encoder GGUF and signed GenieX runtime required")
        x=np.random.default_rng(78).uniform(-.5,.5,(16*24,32)).astype("<f4")
        def check(mode,allocator):
            result,y=app.run(app.ENCODER.read_bytes(),x,"cpu",mode,stage="encoder1",width=24,
                             activation="silu",allocator=allocator)
            trial=result["trials"][0]
            self.assertEqual(trial["gathers"],4)
            self.assertEqual(trial["dispatches"],1)
            self.assertLess(result["max_abs_error"],.01)
            return y,trial["buffer_bytes"]
        first,fixed=check("flash","static")
        second,reused=check("flash","reuse")
        third,_=check("batch","reuse")
        self.assertLess(reused,fixed)
        np.testing.assert_array_equal(first,second)
        np.testing.assert_array_equal(first,third)

    def test_no_device_substitution_on_driver_error(self):
        import numpy as np
        from scripts import gguf_swin as app
        hdr,_,size=app.header(0.6,1.e-6)
        error=subprocess.CompletedProcess([],1,b"",b"Failed to open SCManager. Error: 5")
        with patch.object(app.gx,"check_runtime") as verify, patch.object(app.gx,"build",return_value="probe"), \
                patch.object(app.subprocess,"run",return_value=error) as launch:
            with self.assertRaises(PermissionError):
                app.run(hdr+bytes(size),np.zeros((64,32)),"hexagon","flash")
            verify.assert_called_once_with(app.gx.RUNTIME,htp_only=True)
            self.assertEqual(launch.call_count,1)
            self.assertEqual(launch.call_args.args[0][2],"hexagon")

    def test_reference_comparison_rejects_mismatch(self):
        import numpy as np
        from scripts.gguf_swin import compare_output
        x=np.zeros((64,32),dtype=np.float32)
        self.assertEqual(compare_output(x,x)["max_abs_error"],0)
        for changed in (x+0.02,x[:-1],x+np.nan):
            with self.assertRaises((RuntimeError,ValueError)):
                compare_output(x,changed)

    def test_benchmark_aggregates_same_statistics(self):
        from scripts.benchmark_ggml import aggregate
        def trial(ms):
            stats={"median_us":ms,"p95_us":ms+1}
            return dict(resident=stats,with_transfers=stats,rmse=0,max_abs_error=ms/1000)
        summary=aggregate([trial(4),trial(3),trial(10)])
        self.assertEqual(summary["resident"]["median_us"],4)
        self.assertEqual(summary["with_transfers"]["p95_us"],5)
        self.assertEqual(summary["max_abs_error"],0.01)

    def test_control_units_and_dispatch(self):
        from scripts import probe_geniex as gx
        from types import SimpleNamespace
        args = SimpleNamespace(backend="plan", mm=2, fusion=1, lower=0, hvx=4, vtcm_mib=8,
                               batch=16, queue=1, power="balanced", profile=False, verbose=False)
        flags = gx.settings(args)
        self.assertEqual(flags["GGML_HEXAGON_VTCM_SIZE"], "8M")
        self.assertEqual(flags["GGML_HEXAGON_OPLOWER"], "0")
        self.assertEqual(flags["GGML_HEXAGON_NHVX"], "4")
        self.assertEqual(gx.planned_ops("unrelated\nHTP0 execute-op MUL_MAT+ADD|x|hmx-tiled nhvx 4|flags 0x0"),
                         [{"op": "MUL_MAT+ADD", "plan": "hmx-tiled nhvx 4"}])
        args.backend = "cpu"
        self.assertEqual(gx.settings(args), {})

    def test_changed_runtime_rejected_before_loading(self):
        from scripts import probe_geniex as gx
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "ggml-base.dll").write_bytes(b"substituted")
            with self.assertRaises(ValueError):
                gx.check_runtime(base)


class LiveHtpTests(unittest.TestCase):
    def test_preseta_axis_dequant_and_layout(self):
        from scripts.ggml_preseta import weights, decode
        import numpy as np
        weight = "w 3 8 1 1 0 4 1 1 2 2 weights/w.bin".split()
        scales = {"w":{"axis":3,"scales":[0.5,2]}}
        raw = {"w":bytes([2,3,255,4])}
        np.testing.assert_array_equal(weights(weight,scales,raw,2,2), [[1,-0.5],[6,8]])
        scales["w"]["axis"] = 2
        with self.assertRaises(ValueError):
            weights(weight,scales,raw,2,2)
        np.testing.assert_array_equal(decode(np.array([1,4],dtype=np.uint16),
            "x 1 16 0 0.25 3".split()),[-0.5,0.25])

    @unittest.skipUnless(os.name == "nt", "Win32 tray")
    def test_tray_launch_uses_background_child(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as tmp:
            def launch(*args,**kw):
                self.assertEqual(kw["creationflags"],subprocess.CREATE_NO_WINDOW)
                kw["stdout"].write(b"[overlay] Hexagon V81 ready: graph=test\n")
                kw["stdout"].flush()
                return Mock(poll=lambda:None)
            with patch.object(overlay,"OUT_DIR",Path(tmp)), patch.object(subprocess,"Popen",side_effect=launch):
                self.assertEqual(overlay._start_tray(["overlay.exe","--tray"],None),0)

    @unittest.skipUnless(os.name == "nt", "Win32 tray")
    def test_tray_failure_returns_status(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as tmp, patch.object(overlay,"OUT_DIR",Path(tmp)), \
                patch.object(subprocess,"Popen",return_value=Mock(poll=lambda:1)):
            self.assertEqual(overlay._start_tray(["overlay.exe","--tray"],None),1)

    def test_native_fault_reports_stage_and_rpc_without_dumping_logs(self):
        lines = (
            "[rails] npu=0 soc=0\n[htp] load\n[htp] deviceCreate\n"
            "openSessionForPriority failed: status=0x80000406 uri=private\n"
            "Switching to user driver path\n"
        )
        device, rails = check._probe_results(-1073741819, lines)
        self.assertEqual(device.status, "error")
        self.assertEqual(device.detected, "deviceCreate")
        self.assertIn("0xC0000005", device.detail)
        self.assertIn("0x80000406", device.detail)
        self.assertNotIn("private", device.detail)
        self.assertEqual(rails.status, "warn")
        self.assertEqual(rails.detected, "unavailable")

    def test_success_requires_ready_and_clean_exit(self):
        self.assertEqual(check._probe_results(0, "[htp] release")[0].status, "error")
        self.assertEqual(check._probe_results(1, "[htp] ready")[0].status, "error")
        device, rails = check._probe_results(0, "[rails] npu=1 soc=0\n[htp] ready")
        self.assertEqual(device.status, "ok")
        self.assertEqual(rails.status, "warn")
        self.assertEqual(rails.detected, "NPU")

    def test_catalog_and_matching_sdk_are_required(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"ADSP_LIBRARY_PATH": "parent"}):
            root = Path(tmp)
            sdk = root / "2.53.0.261127"
            lib = sdk / "lib" / "aarch64-windows-msvc"
            skels = sdk / "lib" / "hexagon-v81" / "unsigned"
            lib.mkdir(parents=True)
            skels.mkdir(parents=True)
            for name in ("QnnHtp.dll", "QnnSystem.dll"):
                (lib / name).touch()
            (root / "session.json").write_text(json.dumps({"sdk": str(sdk)}), encoding="utf-8")
            with patch("nrprobe.dependency_check._discover_qairt_sdk_info", return_value=(None, None)) as discover:
                self.assertEqual(resolve_runtime_sdk(bundle_dir=root), (None, None))
                discover.assert_called_once_with(None)
            self.assertEqual(resolve_runtime_sdk(sdk, bundle_dir=root)[0], lib.resolve())
            os.environ["QAIRT_SDK_ROOT"] = str(sdk)
            (skels / "libQnnHtpV81Skel.so").touch()
            with self.assertRaisesRegex(FileNotFoundError, "cat"):
                sdk_htp_environment(lib)
            (skels / "libqnnhtpv81.cat").touch()
            with patch.object(overlay.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as run:
                self.assertEqual(overlay._run_overlay(["overlay"], root, True), 0)
                self.assertEqual(run.call_args.kwargs["env"]["QAIRT_SDK_ROOT"], str(lib.resolve()))
                self.assertEqual(run.call_args.kwargs["env"]["ADSP_LIBRARY_PATH"], str(skels.resolve()))
                self.assertEqual(os.environ["ADSP_LIBRARY_PATH"], "parent")
                self.assertEqual(overlay._run_overlay(["overlay"], root, False), 0)
                self.assertNotIn("ADSP_LIBRARY_PATH", run.call_args.kwargs["env"])

    def test_auto_runtime_uses_complete_sdk_and_preserves_explicit_choice(self):
        with patch.dict(os.environ, {}, clear=False), \
             patch.object(overlay, "resolve_runtime_sdk", return_value=(Path("trusted"), "2.53")), \
             patch.object(overlay, "sdk_htp_environment", return_value={"ADSP_LIBRARY_PATH": "trusted"}) as choose, \
             patch.object(overlay.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as run:
            os.environ.pop("ADSP_LIBRARY_PATH", None)
            self.assertEqual(overlay._run_overlay(["overlay"], Path("ignored"), None), 0)
            self.assertEqual(run.call_args.kwargs["env"]["ADSP_LIBRARY_PATH"], "trusted")
            self.assertNotIn("ADSP_LIBRARY_PATH", os.environ)
            choose.side_effect = FileNotFoundError("missing catalog")
            self.assertEqual(overlay._run_overlay(["overlay"], Path("."), None), 0)
            self.assertIsNone(run.call_args.kwargs["env"])
            self.assertEqual(overlay._run_overlay(["overlay"], Path("."), True), 1)
            self.assertEqual(run.call_count, 2)
            os.environ["ADSP_LIBRARY_PATH"] = "custom"
            self.assertEqual(overlay._run_overlay(["overlay"], Path("."), None), 0)
            self.assertIsNone(run.call_args.kwargs["env"])
            self.assertEqual(overlay._run_overlay(["overlay"], Path("."), False), 0)
            self.assertNotIn("ADSP_LIBRARY_PATH", run.call_args.kwargs["env"])
            self.assertEqual(os.environ["ADSP_LIBRARY_PATH"], "custom")

    def test_failed_probe_never_loads_bundle(self):
        with patch.object(check, "resolve_runtime_sdk", return_value=(Path("lib"), "version")), \
             patch.object(overlay, "build_overlay", return_value=Path("overlay.exe")), \
             patch.object(check.subprocess, "run", return_value=subprocess.CompletedProcess(
                 [], 1, stderr=b"[htp] deviceCreate\n")) as run:
            result = check.live_checks(bundle_dir="model")
            self.assertEqual(result[0].status, "error")
            self.assertEqual(run.call_count, 1)
            self.assertIn("--probe-htp", run.call_args.args[0])

    def test_audit_checks_both_power_transitions(self):
        def run(cmd, **kwargs):
            report = {"core_power_votes_accepted": True, "relax_restore_test": {
                "relax_ok": True, "restore_ok": False,
                "pre_relax_qnn_med_ms": 6.2, "post_restore_qnn_med_ms": 6.3}}
            Path(cmd[-1]).write_text(json.dumps(report), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0)

        with patch.object(check.subprocess, "run", side_effect=run):
            result = check._audit_bundle(Path("overlay.exe"), Path("bundle"), None)
            self.assertEqual(result.status, "error")
