# C32 follow-up experiments

Real extracted weights; synthetic feature inputs; shared-body arithmetic candidate, no captured native B fixtures or temporal quality evidence.

All successful accelerator runs disable CPU fallback and verify QNN-only placement. The FP32 layout variants use the same saved input NPZ (SHA-256 `1046697b90dab576c9385cb26ec0ae514c89055b9710b873f3cb108a5d0b322a`). FP16 inputs are casts of those values and compared separately. Performance graphs declare only `output`; all nodes are audited for reachability, and diagnostic concatenation/outputs are absent. Compilation is recorded separately. Latencies below use profiling disabled during timed runs.

| C32 320×320 export | HTP median / p95 ms | GPU median / p95 ms |
|---|---:|---:|
| reshape_hwc_fp32 | 53.37 / 59.68 | 90.52 / 101.13 |
| reshape_flat_fp32 | 50.23 / 56.92 | 92.34 / 108.34 |
| gather_hwc_fp32 | 54.38 / 61.88 | 82.99 / 100.44 |
| gather_flat_fp32 | 51.38 / 58.71 | 83.64 / 91.14 |
| reshape_hwc_fp16 | timeout | 80.22 / 95.73 |
| reshape_flat_fp16 | timeout | 62.09 / 71.86 |
| cubic_restore_fp32 | 55.06 / 58.41 | 99.84 / 108.10 |
| split_qkv_flat_fp32 | 52.50 / 57.64 | 89.09 / 105.25 |

These are 30-run synchronous host-inclusive samples, not device-only latency or a full frame. Small differences between layouts need sustained repetitions before being treated as a durable speedup. The preceding 30-second baseline remains in `PRESET_B_MEASUREMENTS.md`.

Best-layout 30-second follow-ups (same saved inputs; profiling disabled):

| Backend / export | Runs | Median / p95 ms |
|---|---:|---:|
| gpu / reshape_flat_fp16 | 470 | 62.26 / 74.50 |
| htp / reshape_flat_fp32 | 580 | 50.96 / 59.57 |

Even the best sustained result exceeds 33.33 ms for this one C32 body at the minimum 320×320 field. These exports therefore still do not justify a complete-model frame-budget claim. Native preset-B parity and temporal stability remain untested.

The tested FP32 dense/window layouts and split-QKV rewrite produced bitwise-identical final outputs within each backend on these tensors. FP16 HWC versus flat GPU outputs differ: max absolute difference 0.00488281. Equivalent real-arithmetic graphs can select different finite-precision execution paths.

## Direct error against the NumPy deployment reference

| Export / output | HTP max abs / RMSE | GPU max abs / RMSE |
|---|---:|---:|
| reshape_hwc_fp32 / output | 0.0429709 / 0.00144873 | 1.66893e-06 / 6.39113e-08 |
| reshape_flat_fp32 / output | 0.0429709 / 0.00144873 | 1.66893e-06 / 6.39113e-08 |
| gather_hwc_fp32 / output | 0.0429709 / 0.00144873 | 1.66893e-06 / 6.39113e-08 |
| gather_flat_fp32 / output | 0.0429709 / 0.00144873 | 1.66893e-06 / 6.39113e-08 |
| reshape_hwc_fp16 / output | unavailable | 0.00363374 / 0.000197301 |
| reshape_flat_fp16 / output | unavailable | 0.00356936 / 0.000176739 |
| cubic_restore_fp32 / output | 0.00841427 / 0.000397344 | 0.000204802 / 1.28622e-06 |
| split_qkv_flat_fp32 / output | 0.0429709 / 0.00144873 | 1.66893e-06 / 6.39113e-08 |
| block0 / output | 0.0119048 / 0.00142638 | 5.96046e-07 / 7.83294e-08 |
| block0 / ffn_raw | 0.0116985 / 0.00102181 | 4.76837e-07 / 6.70975e-08 |
| block0 / normalized_qkv | 0.0318884 / 0.0028066 | 9.53674e-07 / 1.17065e-07 |
| block0 / attended | 0.0122147 / 0.00222007 | 7.15256e-07 / 1.10443e-07 |
| block3 / output | 0.00912273 / 0.00110243 | 5.96046e-07 / 8.08407e-08 |
| block3 / ffn_raw | 0.00941467 / 0.000991045 | 4.76837e-07 / 5.93496e-08 |
| block3 / normalized_qkv | 0.00947225 / 0.00150393 | 1.43051e-06 / 1.60073e-07 |
| block3 / attended | 0.00690252 / 0.00151647 | 7.15256e-07 / 1.1123e-07 |
| block11 / output | 0.00838441 / 0.000952545 | 5.36442e-07 / 1.31922e-07 |
| block11 / ffn_raw | 0.00597671 / 0.000757078 | 6.85453e-07 / 1.01758e-07 |
| block11 / normalized_qkv | 0.0365517 / 0.00366948 | 8.58307e-06 / 7.79658e-07 |
| block11 / attended | 0.00458995 / 0.000982344 | 9.83477e-07 / 1.58852e-07 |

FP16 comparisons use FP32 NumPy arithmetic on the identical FP16 input values. The machine-readable results additionally compare each backend with CPU execution of the identical ONNX graph, which separates graph precision changes from backend differences. Relative errors use a 1e-6 denominator floor; large relative maxima near zero are not an image-quality metric. HTP requests `enable_htp_fp16_precision=1`; neither that option nor FP16 graph interfaces establish every internal arithmetic width.

## Device profiling and allocation experiment

**htp basic**: backend-reported timers (last 5 executions):
- Accelerator (execute) time: 51.904 ms
- RPC (execute) time: 52.690 ms
- QNN (execute) time: 55.065 ms
- QNN accelerator (execute) time: 52.003 ms

**htp detailed**: backend-reported timers (last 5 executions):
- Accelerator (execute) time: 49.488 ms
- RPC (execute) time: 241.884 ms
- QNN (execute) time: 243.162 ms
- QNN accelerator (execute) time: 241.153 ms

| Attributed category | Share of node cycles |
|---|---:|
| layouts_and_qkv_split | 40.65% |
| normalization | 37.50% |
| qkv_projection | 6.57% |
| qkt | 5.78% |
| pv | 4.02% |
| softmax | 3.97% |
| ffn | 1.01% |
| output_projection | 0.39% |
| input_output | 0.12% |

**gpu basic**: backend-reported timers (last 5 executions):
- QnnGraph_execute: 88.620 ms

**gpu detailed**: backend-reported timers (last 5 executions):
- QnnGraph_execute: 1130.801 ms

| Attributed category | Share of reported NODE times (US) |
|---|---:|
| layouts_and_qkv_split | 25.38% |
| ffn | 23.04% |
| qkt | 17.46% |
| pv | 14.23% |
| normalization | 8.23% |
| qkv_projection | 6.11% |
| output_projection | 3.92% |
| softmax | 1.62% |

The HTP trace attributes 78.15% of recorded node cycles to layouts/QKV splitting and normalization. The profile-guided split-QKV rewrite completed but did not materially improve latency. The basic 51.904 ms accelerator interval accounts for most of the baseline 53.37 ms host median; preallocating CPU outputs also produced no improvement in this experiment.

Cycle percentages attribute the profiled fused graph; they are not measurements of unprofiled category wall time. Layout includes Gather used to split Q/K/V. Native/backend timers are nested and must not be added. Detailed profiling can substantially inflate host latency, so its host timings are excluded from the performance table. QNN/RPC minus accelerator time includes runtime, waits, and instrumentation; this experiment does **not** label that difference as copies.

GPU profiling reports `QnnGraph_execute` and detailed per-node microsecond counters, but no separate whole-accelerator interval here. Its API interval includes runtime and instrumentation; summing node counters does not establish a pure device timer.

- htp: alternating ordinary `run` / preallocated CPU I/O binding medians 54.719 / 55.281 ms. Both still use CPU buffers and implicit transfers.
- gpu: alternating ordinary `run` / preallocated CPU I/O binding medians 87.772 / 89.289 ms. Both still use CPU buffers and implicit transfers.
- htp shared allocator probe: unavailable. No session allocator found for Device:[DeviceType:3 MemoryType:0 VendorId:20803 DeviceId:0 Alignment:0]
- gpu shared allocator probe: unavailable. No session allocator found for Device:[DeviceType:1 MemoryType:0 VendorId:20803 DeviceId:0 Alignment:0]

A pure transfer timer remains unavailable unless explicit copy or registered shared-memory binding is established. Device profiling provides the HTP accelerator interval independently, but does not establish graphics zero-copy interoperability. The installed Python/EP combination exposes no HOST_ACCESSIBLE descriptor, has no matching shared/session allocator through the tested Python routes, and rejects QNN environment allocator registration as unimplemented. The next transfer-isolation route is a C++ harness using the documented named session allocator, or the direct QAIRT runner; the previously inventoried machine has no configured C++ toolset or complete QAIRT SDK.

## Restoring numerical categories

Each intervention is tested alone and cumulatively at two input standard deviations (0.2 and 1.0), with aligned and shifted 8×8 windows. Values below are final-output RMSE against the shared arithmetic candidate.

| Restoration | aligned σ=.2 | shifted σ=.2 | aligned σ=1 | shifted σ=1 |
|---|---:|---:|---:|---:|
| baseline | 0.284025 | 0.274429 | 1.49123 | 1.47722 |
| only_publications | 0.2849 | 0.275882 | 1.48682 | 1.46323 |
| only_cubic_silu | 0.0297138 | 0.0276623 | 0.148139 | 0.149141 |
| only_native_normalization | 0.284023 | 0.274427 | 1.49123 | 1.47721 |
| only_native_softmax | 0.284427 | 0.27475 | 1.49326 | 1.47918 |
| only_half_boundaries | 0.284012 | 0.274419 | 1.49127 | 1.47728 |
| only_f13_gemm | 0.284578 | 0.274965 | 1.4942 | 1.48005 |
| cumulative_publications | 0.2849 | 0.275882 | 1.48682 | 1.46323 |
| cumulative_cubic_silu | 0.0139916 | 0.0145591 | 0.0908271 | 0.078199 |
| cumulative_native_normalization | 0.0137106 | 0.0143566 | 0.0908865 | 0.0783583 |
| cumulative_native_softmax | 0.00639866 | 0.00950004 | 0.0376794 | 0.0323099 |
| cumulative_half_boundaries | 0.00621975 | 0.00901865 | 0.0382587 | 0.02278 |
| cumulative_f13_gemm | 0 | 0 | 0 | 0 |

Single-category and cumulative interventions interact. Native normalization, SiLU, softmax and F13 categories include their intrinsic half steps; half_boundaries controls remaining explicit operator boundaries. F13-only on non-FP8 inputs is a diagnostic hybrid, not native arithmetic.

The cubic restoration ONNX export uses explicit half casts with ordinary Mul/Add; its FP32 operations can differ at half rounding ties from the source fused multiply-add schedule. Its CPU-vs-policy comparison is recorded separately, so exporting it does not claim exact reconstruction arithmetic. All-category closure is a controlled reference endpoint, not evidence of native NVIDIA preset-B parity.

## Reproduce

From this repository in PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts\c32_experiments.py prepare
.\.venv\Scripts\python.exe scripts\c32_experiments.py extra
.\.venv\Scripts\python.exe scripts\c32_experiments.py split
.\.venv\Scripts\python.exe scripts\c32_experiments.py ablate
.\.venv\Scripts\python.exe scripts\c32_experiments.py run
.\.venv\Scripts\python.exe scripts\c32_experiments.py worker --name reshape_flat_fp32 --backend htp --seconds 30
.\.venv\Scripts\python.exe scripts\c32_experiments.py worker --name reshape_flat_fp16 --backend gpu --seconds 30
.\.venv\Scripts\python.exe scripts\report_c32.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

`run` captures subprocess logs and imposes a 110-second limit per hardware job. It resumes completed jobs; remove the matching job entry to rerun a failure or timeout. Run on-device outside sandbox restrictions. Raw CSVs/NPZs remain local and are ignored by Git; the JSON summary preserves timers, cycle attribution, input/model hashes, errors, placement, samples and interventions.
