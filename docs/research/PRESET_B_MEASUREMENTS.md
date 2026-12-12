# Preset B: real-weight follow-up

The installed **310.9.16.0 preset B** model is now extracted, structurally validated and used by the representative exports. The user explicitly authorized this newer target. The older synthetic baseline stays in [MEASUREMENTS.md](MEASUREMENTS.md).

The tested standard-operator exports still do **not** establish a useful full-network frame budget. One full-resolution C32 block body already exceeds 33.33 ms at the minimum padded field. No complete-model, image-quality or temporal-stability result is claimed.

The later [narrowed QKV experiment](QKV_FOCUS.md) makes cubic SiLU the working
baseline, configures the full SDK, tests image-derived inputs and implements a
standalone fused Adreno shader. Its kernel timing is a separate scope from the
whole-block measurements below. The previously missing SDK is no longer a blocker.

The subsequent [C32 experiments](C32_EXPERIMENTS.md) add direct NumPy/backend comparisons,
device profiles, independent dense/window layouts, FP16 trials, allocation checks
and one-category-at-a-time numerical restorations. The measurements below are
retained as the original real-weight baseline.

## Verified source assets

* Source: Portal RTX `bin/.trex/nvngx_dlssnr.dll`, file/product version **310.9.16.0**. The ARM64 copy has the same version and a different hash. Both candidates and search coverage are in [dll_discovery.json](results/dll_discovery.json). Protected Windows directories produced logged access errors; the discovered installed x64 DLL was readable.
* DLL SHA256: `2bc19bc09a7b89dd44f73e2ac0108fcc586e2154bdd0830f242f4f040e28789f`. This exactly matches the newer reconstruction's descriptor and extraction allowlist.
* Resource: `WEIGHTS_CC_SMALL_FP8`, SHA256 `f743e8eb320f42bc9bdc992ee2bf51f7bb7c8688ced4ecf5ce6807ec4eef7962`. 77 tensors, 31 indexed components, 11 stage files, **113,887,490 packed payload bytes** (108.61 MiB). All names, exact record lengths including alignment tails, stage hashes, paths, nonoverlapping contiguous ranges and totals are checked.
* Extraction uses static PE/resource parsing only. The DLL was not loaded or executed. The pinned public tools are [WebCuda extractor](https://github.com/SamG-Coder/OpenDLSS-NR-WebCuda/tree/e0b1c7feab41dc9801ebdaa5aaf9a3018d8356bc) and [RDNA3 reconstruction](https://github.com/mauri870/DLSSNR-RDNA3/tree/aa3922846437185fbc94eaf62243f2e00d323408). The latter documents and supplies the newer-model descriptor; community parity claims are not counted as local validation.
* The same DLL also supplied a separate `WEIGHTS_HT` extraction: 153 tensors, 71 components, 147,683,778 packed payload bytes. Its role as the old preset A follows the pinned source documentation. No independent comparison against a separate 310.8 DLL was possible here.
* [Packing checks](results/preset_b_packing.json) compare **13 full representative FP8 matrices** against an independent unpacker bit for bit. Twelve also match pinned published canonical-byte hashes; the QKV record additionally matches its published raw-record hash. The split C512 bodies and all auxiliary decoders are not exhaustively converted by this harness. All packed source records are integrity-checked.
* [Public references](results/public_reference_catalog.json) now include author-reported NVIDIA output images and sequence metric reports. They are useful future end-to-end references, but supply no matching native block-boundary tensors for the current block harness.

## Measured block paths

**Real preset-B weights; synthetic feature inputs.** All successful accelerator rows have CPU fallback disabled, QNN-only ORT placement profiles and finite output checks. Times include synchronous host submission, implicit transfers and returned CPU outputs. Profiling ends before timed steady-state runs. Internal operation/accumulator precision is unverified; requested graph dtype is separate.

| Body | Backend | Graph dtype | Session creation ms | Median ms | p95 ms | Evidence |
|---|---|---|---:|---:|---:|---|
| C32 block 0 body, 320x320 | htp | fp32 | 16651.6 | 53.845 | 62.531 | [544 runs](results/preset_b_sustained/full32_320_fp32_htp.json) |
| C32 block 0 body, 320x320 | gpu | fp32 | 4138.6 | 92.588 | 112.035 | [312 runs](results/preset_b_sustained/full32_320_fp32_gpu.json) |
| C32 block 0 body, 576x512 (512 working) | htp | fp32 | 68438.2 | 148.397 | 151.885 | [30 runs](results/preset_b/full32_512_working_fp32_htp.json) |
| C32 block 0 body, 576x512 (512 working) | gpu | fp32 | — | failed | — | [failure](results/preset_b/full32_512_working_fp32_gpu.json) |
| C64 block 3 body, 144x128, gather layout | htp | fp32 | 12278.0 | 14.097 | 15.510 | [30 runs](results/preset_b/wide64_fp32_htp.json) |
| C64 block 3 body, 144x128, gather layout | gpu | fp32 | 1002.2 | 28.528 | 31.097 | [30 runs](results/preset_b/wide64_fp32_gpu.json) |
| C1024 block 11 body, 96 tokens | htp | fp16 | 572.0 | 1.049 | 1.341 | [30 runs](results/preset_b/global1024_fp16_htp.json) |
| C1024 block 11 body, 96 tokens | gpu | fp16 | 1392.3 | 2.797 | 3.399 | [30 runs](results/preset_b/global1024_fp16_gpu.json) |

Session creation includes graph transformation, QNN finalization/compilation and allocations. A 320x320 field is the geometry floor, e.g. for a 256x256 valid image. The C32 body excludes the 16->32 input adapter, final head, reprojection, other blocks and presentation. The 96-token global row is one of eight ViT blocks. The larger GPU graph still fails finalization with code 6022.

## Numerical validation and remaining risk

| Real-weight body | ONNX vs NumPy deployment, maximum absolute error across intermediates | Deployment output vs scheduled reference candidate, maximum absolute error |
|---|---:|---:|
| 0 | 9.536743e-07 | 2.085470 |
| 3 | 1.370907e-06 | 1.256930 |
| 11 | 3.724498e-06 | 0.344056 |

These small-shape comparisons use synthetic block features. The large differences in the last column are material: the deployment graph removes FP8 publications/F13 seeded accumulation and replaces custom nonlinearities. The scheduled reference is the old arithmetic contract applied to the shared body as a **candidate**, not independently proven native-B parity. The deployment approximation is not ready for an image-quality claim. See the per-block JSON/logs for absolute, relative and intermediate errors.

An independent shape count gives approximately **75.22 GFLOPs at 512x512** and **555.26 GFLOPs at padded 1080p** for the newer topology, counting a multiply-add as two and excluding scalar nonlinearities. These are arithmetic estimates, not measured full-model throughput. The full-resolution bodies remain in the smaller model, so its reduced block count does not by itself solve this export path's bottleneck.

## Exact next commands

The extracted weights, exports and environment are available locally. Run from this repository:

```powershell
.\.venv\Scripts\python.exe scripts/extract_nr.py "C:\Program Files (x86)\Steam\steamapps\common\PortalRTX\bin\.trex\nvngx_dlssnr.dll" assets/3109-16-preset-b-CC_SMALL --preset preset-b --validate-existing
.\.venv\Scripts\python.exe scripts/verify_packing.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/export_preset_b.py
.\.venv\Scripts\python.exe scripts/matrix.py --models exports/preset_b --out results/preset_b-rerun --runs 30
.\.venv\Scripts\python.exe -m nrprobe.cli validate exports/preset_b_validation/block0.onnx --faithful --out results/next-preset-b-block0.json
```

Next engineering steps are to preserve and validate more of the native numerical schedule, obtain representative block inputs/native boundaries, and investigate the full-field export with a full QAIRT SDK/direct QNN path. Full graph assembly remains gated by these measured block results. The DLL/weights are no longer a missing asset. Calibrated quantization and game integration have not been started.
