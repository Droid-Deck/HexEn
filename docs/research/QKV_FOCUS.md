# Narrowed QKV experiment — 310.9.16.0 preset B

Cubic SiLU is now the default block exporter, CLI and working reference. The exact half/F13/FP8 schedule remains `mode="faithful"`; the historical sigmoid approximation is explicit `mode="deploy"` / `--silu sigmoid`. The new workflow always uses cubic upstream features. Older measurements remain archived.

## Decision

Standard QNN layout rewrites do not deliver a large valid gain here. A fused Adreno kernel is a viable isolated alternative against the arithmetic candidate, requiring a subsequent resident, all-Adreno block experiment before frame-budget claims.

This is a subgraph result, with no complete-model, native preset-B or temporal-quality validation. No complete block is split between HTP and Adreno.

## Identical boundary and real-image inputs

`[320,320,96]` projected QKV enters; `[3,1600,64,32]` attention-ready planes leave. Channels remain the innermost dimension. Shifted-window zero padding stays unmasked. The literal path is extracted from the cubic working block; optimized alternatives are checked against independent NumPy.

All variants share the same projected tensor bytes per case. The literal standalone adapter adds terminal Reshapes and Concat to expose one common packed output. The full block originally consumes three separate Q/K/V tensors, so isolated timings include this adapter and cannot simply be subtracted from whole-block latency.

| Image-derived case | Lifted input std | Projected QKV range | Working-vs-schedule C32 RMSE (8×8) |
|---|---:|---:|---:|
| scene_resized | 0.3538 | -3.780 … 3.789 | 0.04019 |
| centre_crop | 0.3527 | -4.297 … 4.304 | 0.02548 |
| lower_left_crop | 0.3534 | -3.764 … 3.745 | 0.02108 |

These are three views of one pinned real game screenshot (resized scene and two crops), with a 256×256 valid image reflected to the minimum 320×320 field. They are not three captured video frames. The recovered packed FP16 lift, PCG features and explicit first-frame controls are recorded in preparation.json. History uses current colour because motion/history are absent. Noise transcendentals and preceding working bodies retain documented approximations; no native NVIDIA output images are used as block references.

The C64 block-3 input traverses the image lift, block 0 and its pool, block 1, block 2 with its shift, then pooling and the learned C32→C64 projection. Its statistics and small-block comparisons are recorded. The global bottleneck is outside this early-encoder traversal.

On the image-derived block-3 crop, working arithmetic versus the exact schedule candidate has RMSE **0.720**, max absolute error **5.614**. Thus restoring cubic SiLU alone does not close deeper numerical divergence. HTP/GPU additional max errors against the cubic working reference are 0.1257 / 3.147e-05. 

## ORT subgraph layouts

| Variant | HTP host median ms | GPU host median ms |
|---|---:|---:|
| literal_fp32 | 43.16 | 27.89 |
| token_first_fp32 | 75.29 | numerically_invalid |
| window_first_fp32 | 47.40 | numerically_invalid |
| window_first_fp16 | failed | numerically_invalid |

Thirty timed runs, profiling off, CPU fallback disabled and placement checked. Host timings include implicit input/output handling. The token-first representation normalizes flat contiguous rows and performs one combined window rearrangement. Window-first gathers the complete projected tensor once, then normalizes Q/K rows jointly. Neither improves HTP enough; GPU speed measurements for invalid outputs are excluded. The 0.02 max-absolute diagnostic gate is a backend correctness guard, not an image-quality acceptance threshold. The first rank-five packing experiment is retained separately in `results/qkv_focus`; the rank-four revision restores literal GPU placement.

## What finalized HTP execution actually contains

The official SDK optrace reader decoded the compiled schematic and QHAS data. This goes beyond the EP composition JSON. The optimized decoded graph has 35411 records, including tile/view/alias records rather than that many serial host launches. Selected lowered types:

| Lowered record type | Count |
|---|---:|
| q::Cast_fp32_to_fp16.tcm | 80 |
| q::Cast_fp16_to_fp32 | 600 |
| q::ForceFormat_Crouton | 1920 |
| q::ForceFormat_Flat | 80 |
| q::flat_to_vtcm | 6723 |
| q::flat_from_vtcm | 1160 |
| q::reduce_sum.fp16.tcm.crouton | 1920 |
| q::Recip.fp16.tcm | 1920 |
| q::Transpose_impl | 640 |

The interface uses FP32, while the lowered normalization path visibly uses FP16 and explicit conversions. Representative input/output shapes, tensor dtypes, format changes, QNN group associations and operation statistics are in `finalized_htp_inspection.json`. This is evidence for this subgraph, not a blanket precision claim about every model operation. QHAS logical traffic fields can alias/overlap and are not summed as physical DRAM traffic. Views such as `SlicePad_shape_inplace` are not automatically classified as copies. The trace backend is bundled QAIRT 2.51.0 and its decoder is SDK 2.51.40.

## Independent direct QAIRT comparison

The full user-supplied SDK downloaded successfully with GET after HEAD returned 403. It is pinned to 2.51.40.260930 and its archive SHA-256 in sdk_setup.json. Windows tools/libraries are local under `tooling/`; the converter uses an isolated pinned environment. ONNX→DLC conversion and native ARM64 `qnn-net-run` bypass ORT translation and require no C++ model-library compilation.

| SDK DLC variant | GPU backend API median ms | HTP accelerator median ms |
|---|---:|---:|
| literal_fp32 | 21.58 | 47.97 |
| token_first_fp32 | numerically_invalid | 84.55 |
| window_first_fp32 | numerically_invalid | 44.94 |

These are backend-reported basic-profile intervals, last 25 of 30 runs. GPU API time is not claimed as pure device time; HTP reports a separate accelerator interval. External command wall time, compilation and tensor-file IO are not presented as inference latency. The intervals are nested and not additive.

ORT controls load the same SDK-version backend DLLs (ARM64X for the emulated Python process), while native net-run uses the SDK ARM64 libraries. Input values and SDK versions are matched; graph construction, interface handling and backend configuration differ, so API-time differences do not establish pure ORT overhead. Both alternate GPU layouts also fail numerical checks after independent DLC translation. The failure is therefore not isolated to ORT translation, and bypassing ORT is not a demonstrated general fix.

| ORT with SDK 2.51.40 backend | Host median ms | Backend API median ms | HTP accelerator median ms |
|---|---:|---:|---:|
| literal_fp32_gpu | 39.71 | 26.39 | — |
| literal_fp32_htp | 63.32 | 42.36 | 37.59 |
| token_first_fp32_gpu | numerically_invalid | — | — |
| token_first_fp32_htp | 84.77 | 70.23 | 66.72 |

These controls enable basic provider profiling and are kept separate from the profiling-off layout table.

## Fused Adreno experiment

The WGSL compute shader runs on the physical Adreno X2-90 through D3D12. It reads projected QKV and writes one final packed allocation, with a workgroup reduction and no materialized normalized Q/K buffers. It supports standard FP32 math and an explicit half-reduction/E4M3-publication schedule candidate. Schedule mode stores decoded E4M3-grid values in FP32 buffers at this common boundary; it does not write native packed FP8 bytes or NVIDIA tinlayout storage.

| Shader case | GPU pass median / p95 ms | Submit + wait median ms | Reference max abs |
|---|---:|---:|---:|
| centre_crop_native | 5.762 / 6.425 | 6.372 | 0 |
| lower_left_crop_native | 4.283 / 4.926 | 5.240 | 0 |
| scene_resized | 2.620 / 2.772 | 3.346 | 2.3842e-07 |
| scene_resized_edge | 0.043 / 0.044 | 0.432 | 1.7881e-07 |
| scene_resized_native | 4.832 / 5.848 | 5.386 | 0 |
| scene_resized_native_edge | 0.057 / 0.071 | 0.248 | 0 |
| scene_resized_native_sustained | 1.168 / 2.206 | 1.672 | 0 |

The sustained schedule-candidate run contains **9854 dispatches** over **30.00 seconds**. Its final output matches the pinned arithmetic candidate bit for bit. The other two image cases and a shifted C64 multi-head/padding test also match bit for bit. This is not native preset-B validation. The short and sustained timings differ; both are retained rather than selecting only the fastest sample.

Warm CPU upload and readback host medians for the 39.3 MB boundary are **224.51 ms** and **5.34 ms** respectively; these are separate host API measurements, not pure DMA timers.

GPU timestamp periods are queried from wgpu-native; device pass time excludes upload/readback, pipeline creation and command encoding. The host timer covers queue submit and completion wait. The sustained loop reuses unchanged resident buffers, with no per-frame producer/consumer. This cache and timing scope differs from CPU-input/output QNN calls, so no end-to-end speedup ratio is inferred. The observed half-pack path did not retain the required RNE boundary; explicit IEEE half RNE and FP8 RNE logic are used in schedule mode. No custom Hexagon package, graphics interoperability or HTP/Adreno handoff was implemented.

## FP16 timeout classification

The original FP16 model bytes were tested again with persistent phase checkpoints, native verbose logging and context caching, in a bounded 180-second compile-only run. Registration and enumeration completed, graph composition completed, and native logging reached `FinalizeGraphs started`. No finalization completion, compiled context or first-inference marker appeared before termination. This is a QNN graph-finalization timeout. It supplies neither FP16 inference latency nor evidence that FP16 execution is unsupported. The old historical model remains distinct from the cubic working exports.

## Reproduce

Run from this repository; hardware commands require ordinary device access outside the sandbox.

```powershell
.\.venv\Scripts\python.exe scripts\configure_qairt.py
.\.venv\Scripts\python.exe scripts\qkv_focus.py prepare
.\.venv\Scripts\python.exe scripts\qkv_focus.py run
.\.venv\Scripts\python.exe scripts\qairt_qkv.py matrix
.\.venv\Scripts\python.exe scripts\phase_probe.py --timeout 180
.\.venv\Scripts\python.exe scripts\validate_image_b3.py
.\.venv\Scripts\python.exe scripts\adreno_qkv.py --native --edge-test
.\.venv\Scripts\python.exe scripts\adreno_qkv.py --native --seconds 30
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts\report_qkv_focus.py
```

For a fresh SDK directory use `configure_qairt.py --download --extract`; it verifies the pinned archive and refuses to overwrite an existing SDK. Create `tooling/converter-env` with Python 3.12 and install `requirements-converter-lock.txt` there. The main environment is pinned in `requirements-lock.txt`. The optrace was captured with `qkv_focus.py worker --model literal_fp32 --backend htp --profile optrace`, then decoded with SDK qnn-profile-viewer, QnnHtpOptraceProfilingReader.dll, the emitted schematic and events_qnn.log; commands and output files are recorded locally. Large decoded traces, model data and buffers are ignored by Git; compact JSON evidence remains reviewable.

Verification: **23 unit tests pass**. Numerical primitives, cubic defaults, layout equivalence, shifted boundaries, multi-head order, packed image lift, first-frame history and pooling boundaries are covered.
