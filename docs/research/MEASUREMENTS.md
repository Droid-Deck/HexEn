# Measurements — 2026-10-24

Historical synthetic-weight baseline. The follow-up extracted both models from
the installed DLL and measured the user-authorized newer preset B using real
weights. See [PRESET_B_MEASUREMENTS.md](PRESET_B_MEASUREMENTS.md). The original
weights are no longer a missing asset; the results below retain their original scope.

The tested standard-operator block exports do **not** demonstrate a practical full-network frame budget. Even the full-resolution C32 body at the minimum 320x320 padded field exceeds 33.33 ms on both backends. Full graph assembly is therefore deferred. This is an export/runtime-path result, not a claim that either accelerator is intrinsically incapable.

**All weights and inputs below are synthetic.** These are actual laptop measurements, not measurements of NVIDIA model quality or the complete graph. The global row is one of the eight ViT blocks, not the entire bottleneck stage.

| Experiment | Backend | Graph dtype requested | Session creation ms | Median ms | p95 ms | Evidence |
|---|---|---|---:|---:|---:|---|
| Full C32 body, minimum 320x320 field | htp | fp32 | 12950.8 | 69.630 | 70.084 | [30 runs](results/minimum_field/full32_320_fp32_htp.json) |
| Full C32 body, minimum 320x320 field | gpu | fp32 | 4004.2 | 88.519 | 90.075 | [30 runs](results/minimum_field/full32_320_fp32_gpu.json) |
| Full C32 body, 576x512 field † | htp | fp32 | 76367.3 | 205.736 | 212.029 | [30 runs](results/representatives/full32_fp32_htp.json) |
| Full C32 body, 576x512 field | gpu | fp32 | — | failed | — | [error](results/representatives/full32_fp32_gpu.json) |
| C64 body, 144x128, static gathers | htp | fp32 | 14489.9 | 13.267 | 13.545 | [2255 runs](results/sustained/wide64_gather_fp32_htp.json) |
| C64 body, 144x128, reshape windows † | gpu | fp32 | 1194.5 | 30.386 | 31.374 | [30 runs](results/representatives/wide64_fp32_gpu.json) |
| C1024 global body, 96 tokens | htp | fp16 | 486.2 | 0.892 | 1.002 | [32937 runs](results/sustained/global1024_fp16_htp.json) |
| C1024 global body, 96 tokens | gpu | fp16 | 1292.4 | 2.490 | 3.137 | [11210 runs](results/sustained/global1024_fp16_gpu.json) |

Times include host submission, implicit transfers, inference and returned CPU outputs. Session creation includes compilation/finalization and allocation; pure compiler time is not isolated. Actual internal precision remains unverified. † Exploratory measurements had ORT profiling enabled during timing; other rows ended profiling before steady-state timing. This distinction does not affect the observed order-of-magnitude frame-budget failure.

The 320x320 field is produced, for example, by a 256x256 valid image under the reconstructed geometry floor. There is no tested resolution that demonstrates the complete model meeting a useful frame budget.

## Sustained runs

| Body / backend | Duration s | Runs | First fifth median ms | Last fifth median ms |
|---|---:|---:|---:|---:|
| C64 body, 144x128, static gathers / htp | 30.02 | 2255 | 13.294 | 13.212 |
| C1024 global body, 96 tokens / htp | 30.01 | 32937 | 0.893 | 0.888 |
| C1024 global body, 96 tokens / gpu | 30.01 | 11210 | 2.498 | 2.476 |

These runs repeat one synthetic input. They establish sustained block execution only; no thermal/power telemetry or temporal image quality was measured.

## Placement, failures and corrections

* All **32/32 operation/backend/dtype combinations** completed with CPU fallback disabled and QNN-only ORT profiles. Tests cover QKᵀ and PV with both operands supplied at runtime, L2 normalization, reductions, softmax, window partitioning, reflection padding and SiLU.
* The original wide HTP export rejected nine reshape/transpose nodes (backend validation code 3110). [A separate hybrid diagnostic](results/diagnostic-wide64/placement.json) places those nine nodes on CPU and the rest in two QNN partitions. That diagnostic is not a timed accelerator-only result. Static positive-index gathers remove these rejected layouts; the corrected export has a QNN-only profile and is included above.
* GPU full-field exports at 576x512 fail QNN finalization with code 6022 in FP16 and FP32. The gather and 128-window-batch alternatives also fail. The 320x320 version compiles and runs. The cause remains unresolved; it is not an operator-capability verdict for all shapes.
* Full-field HTP FP16 experiments exceeded a 180-second process limit. No latency is assigned to them. A timeout covers session construction plus requested inference and does not supply an exact compiler time.
* The HTP/GPU success rows verify provider placement, not per-operation arithmetic precision. The HTP graph dump reports floating-point interface tensor types; that does not prove internal accumulator widths.
* A full QAIRT SDK/toolchain is absent. [Direct GPU](results/direct_gpu/result.json) and [direct HTP](results/direct_htp/result.json) preflights record this blocker. The direct-tool runner is implemented but unvalidated; no hardware-incapability claim is made from ORT behavior.

## Numerics and arithmetic estimates

Eleven automated tests pass. The pinned upstream fixture verifies all 65,536 half-to-E4M3 publications, all 256 FP8 decodes including signed zero, custom SiLU and window exponentials over all finite halves, and 16,384 F13 dot products. ONNX intermediate tensors match an independent NumPy implementation of the deployment algebra on small C32, C64 and C1024 shapes. Equivalent window lowerings and the raw-half C32 skip are tested. Deployment-versus-reconstruction-scheduled block errors are recorded in `results/validation*.json`; they are not native parity passes.

| Valid dimensions | Logical graph GFLOPs | Including attention padding GFLOPs |
|---|---:|---:|
| 512x512 | 138.739 | 140.058 |
| 768x768 | 296.592 | 298.347 |
| 1920x1080 | 1020.705 | 1023.986 |
| 3840x2160 | 3905.736 | 3913.237 |

The independent shape count agrees with the reconstruction's rounded 139 and 1,021 GFLOP figures. Multiply-add counts as two FLOPs; scalar nonlinear operations and kernel-specific matrix padding are excluded. Matrices plus attention priors occupy about 140.75 MiB before aux vectors/record padding, consistent with approximately 141 MiB. These are arithmetic/storage estimates, not measured latency or an extrapolation from NPU TOPS.

## Next commands and missing evidence

The existing environment and exports are ready. Run from this repository in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m nrprobe.cli bench exports/minimum_field/full32_320_fp32.onnx --backend htp --runs 30 --out results/next-minimum-htp.json
.\.venv\Scripts\python.exe -m nrprobe.cli bench exports/chunked/wide64_gather_fp32.onnx --backend htp --seconds 30 --out results/next-wide-htp.json
.\.venv\Scripts\python.exe scripts/diagnose.py exports/representatives/full32_fp32.onnx --backend gpu --out results/next-gpu-finalization
```

Next external requirements: the original **310.8.0** manifest/stage files and native block/temporal fixtures, plus a full matching QAIRT SDK and C++ compiler for the direct-QNN comparison. See [README](README.md) for exact import/export and direct-tool commands. A different model, ordinary INT8, synthetic image quality or guessed full-network FPS cannot close these gaps. Game history reprojection, capture, graphics transfers and presentation are outside the measured scope.
