# Quantized contiguous FFN on Hexagon

2026-10-26 · block0 extracted 310.9.16.0 preset-B weights · Snapdragon X2 Elite Extreme.

**A practical W8/A8 execution candidate is implemented:** both projections, the cubic and raw residual/scaling execute in one HTP section. It takes about 1 ms of accelerator time and 3 ms including native host boundary conversions and driver transfers at102400 rows. It remains a numerical adaptation with unaccepted quality error. W8/A16 compiles and runs, but is slower. The old E4-emulation branch and all prior baselines are unchanged.

## Exact scope and numerical changes

| Category | Recovered FFN | Adapted float / native quantized FFN |
|---|---|---|
| Expansion input | E4(raw lift) | Float raw lift; native affine U8/U16 on HTP |
| Residual source | Raw FP16 lift, before E4 | Same raw source, quantized natively; never substituted with recovered E4 tensor |
| Weights | Extracted E4 values decoded to real | Same topology/values; S8 symmetric per-tensor quantization for both projections |
| Accumulation | Seeded F13 K16 groups with half publication | Adapted float: ordinary FP32 dot, separate residual; simulation: exact integer dot then requantization; HTP internal accumulator width/order opaque |
| Activation | Half-rounded recovered cubic | Same real cubic form, no half intermediates, native requantization at submitted nodes |
| Residual scaling/add | h(raw×scale), seeded contraction | Native-quantized scale, multiply, requantize; separately requantized contraction + residual add |
| Final publication | Half raw plus separate E4 | Native affine output; host dequantization; downstream diagnostic explicitly applies recovered E4 for attention |

The retained mathematical activation is `x * (t * (.447265625 - .055908203125*abs(t)) + .89453125)`, `t=clip(x,-4,4)`. No ReLU, GELU, sigmoid or HardSwish replacement was made. The submitted full graph has12 operators: two MatMul, eight cubic operations, residual multiply and add. All intermediate tensors are NATIVE; only one input and one output are APP tensors.

## Calibration and four distinct references

Astronaut and coffee calibrate min/max ranges, including zero, at every submitted activation boundary. Chelsea and camera are disjoint held-out source photographs. Each is resized128×128 and lifted through the recovered packed FP16 encoder input preparation into the actual320×320 field. Noise is a model feature, not synthetic RGB or random calibration. Saved inputs match the full-network runner bitwise. This four-photo corpus remains preliminary and does not represent game sequences. Padded field and valid-ROI statistics are distinguished.

Activations are **unsigned affine U8 or U16**, weights **signed S8**, symmetric zero point0, code range−127..127 (−128 unused), per-tensor. Constants and the extracted residual-scale vector use the activation precision. QNN uses `(q + offset) * scale`, so offset is negative zero point. Input quantization uses F64 division/RNE/clipping in ARM64 NEON and matches the exported input codes byte-for-byte. Complete per-node ranges/scales/zero points, requested scales and their actual F32 submission values are retained in `a8/submitted_encodings.json` and `a16/submitted_encodings.json`. The simulator uses exact integer dot products and RNE affine requantization; its accumulator bounds fit signed32 on these scenes. QNN implementation arithmetic and extra compiler requantization are not presumed identical.

Four contracts remain separate: recovered seeded-F13/E4/half reference; adapted floating FFN; quantization simulation; actual HTP. Exact recovered FFN comparisons use4096 pixels, every fourth valid-ROI pixel in each scene. Full102400-row adapted/simulation/HTP comparisons are also retained. NRMSE values below share the4096-row sample; none are added.

| Scene | Precision | Recovered→adapted NRMSE | Adapted→simulation NRMSE | Simulation→HTP NRMSE | Recovered→HTP NRMSE |
|---|---|---:|---:|---:|---:|
| chelsea | W8/A16 | 0.028024 | 0.013855 | 0.000255 | 0.031669 |
| chelsea | W8/A8 | 0.028024 | 0.056796 | 0.009597 | 0.063441 |
| camera | W8/A16 | 0.022418 | 0.013162 | 0.000194 | 0.026378 |
| camera | W8/A8 | 0.022418 | 0.043158 | 0.007781 | 0.049051 |

Residual-only error, E4 code changes, full-field and ROI errors, biases, max errors, clipping and integer accumulator bounds are retained in [numerical.json](results/quant_ffn/numerical.json) and the two simulation reports. Rare expanded values exceed calibration range (about10⁻⁷ of values); downstream diagnostic decisions must not be inferred from clipping alone. The recovered-attention tail extraction matches the existing faithful complete block exactly on the checked real8×8 window before replacing its FFN.

| Scene | Precision | HTP FFN propagated through one recovered attention window: NRMSE vs recovered | Full image PSNR vs approximate offline baseline |
|---|---|---:|---:|
| chelsea | W8/A16 | 0.047855 | 46.850 dB |
| chelsea | W8/A8 | 0.061233 | 45.638 dB |
| camera | W8/A16 | 0.055298 | 28.441 dB |
| camera | W8/A8 | 0.050640 | 41.553 dB |

The complete downstream images feed the saved **actual HTP** FFN raw output into all remaining offline stages. They are numerical sensitivity experiments, not a timed CPU/NPU full pipeline. Their baseline uses approximate dense arithmetic, not fully recovered F13. A16 is closer in FFN metrics but is less close in the camera final image: precision does not predict monotonic final-image similarity through discrete E4/nonlinear stages. These two scenes establish neither visual acceptance nor native parity.

## Placement, graph representation and performance

Direct native ARM64 QAIRT/QNN `QnnHtp.dll` is the only loaded neural backend. Every submitted operation validates/adds successfully in the retained graph, both precisions finalize, and basic profiles report accelerator execution and8 HVX threads. There is no ORT translation, CPU/GPU operator fallback or intermediate APP publication. Real support is verified on this installed runtime/driver; it is not a general support or throughput claim.

The first flattened `[102400,C]` FullyConnected graph took about51 ms. NHWC `[1,320,320,C]` MatMul with transposed physical weight storage is mathematically equivalent and produces **byte-identical final quantized outputs** in both precision modes. `FullyConnected keep_dims=1` was rejected with QNN3110 by the installed driver; MatMul succeeded. No activation change was needed. The successful layouts report zero intermediate DDR spill/fill at finalization, compared with hundreds of MB in the flattened representation. These are compiler estimates, not measured bandwidth.

Steady profiles are OFF. Compile/context setup and first execute are excluded. Basic device profiles run afterward, five samples. Hostfed rows include input pack, driver copies/transfers, the complete accelerator section and output dequantization in each actual timed iteration. Power monitoring sampled AC throughout. Default power policy is retained; there is no graphics contention workload in these measurements.

| Precision | Calls | Pack median | API completion median | Dequant median | Complete median / p95 | Device excluding wait (5 profiled calls) | Finalize |
|---|---:|---:|---:|---:|---:|---:|---:|
| W8/A16 | 450 | 0.891 ms | 6.425 ms | 0.409 ms | 7.752 / 8.243 ms | 5.766 ms | 161.6 ms |
| W8/A8 | 1200 | 0.980 ms | 1.324 ms | 0.675 ms | 3.002 / 3.635 ms | 0.934 ms | 74.5 ms |

Component medians are not summed; complete timing is measured directly. Device profile times are a separate sample set and must not be subtracted from a median API time as a transfer estimate. Full timing distributions, backend/context setup, first execution and AC logs are in [performance.json](results/quant_ffn/performance.json) and the raw run directories.

| Precision | Flattened API median | NHWC prepacked API median | Isolated NHWC cubic API / device median |
|---|---:|---:|---:|
| W8/A16 | 50.843 ms | 6.845 ms | 9.811 / 7.706 ms |
| W8/A8 | 50.627 ms | 1.306 ms | 1.769 / 0.778 ms |

The isolated cubic has a wider client boundary128 channels; it is not a component time to subtract from the fused full section. The first flattened isolated A16 diagnostic completed steady calls but its detailed execute profile failed6006; its partial results are retained separately, not mixed into this table. The retained OpenCL FFN was about3.4 ms device /3.75–3.77 ms resident elapsed under its different numerical contract in FFN_FRAME_PIPELINE.md. That historical baseline is context, not a fresh controlled cross-backend speedup.

## Finalized operations and profiling limit

QNN emits a readable Python-pprint schematic for both successful NHWC graphs. `inspect_quant_graph.py` parses only literals and integer products with AST; it never executes emitted text. Before/after counts and representative input/output tensor shapes, types and quantization are in each `trace/inspection.json`. At eight spatial rows per partition, each graph has80 `q::ConvLayer_s1.opt` instances (two projections ×40 partitions). Both have format changes and explicit VTCM staging; no claim of zero materialization is made.

| Finalized evidence | A8 | A16 |
|---|---:|---:|
| `q::ConvLayer_s1.opt` | 80 | 80 |
| `q::TableLookup` | 240 | 0 |
| `q::Abs` | 0 | 160 |
| `q::ForceFormat_Flat` | 40 | 40 |
| `q::ForceFormat_Crouton` | 40 | 42 |
| `q::NullRequant_negative_b` | 0 | 160 |
| `q::addsub_op` | 40 | 360 |
| `q::mul_op` | 200 | 360 |
| `q::minimax_op` | 0 | 320 |

A8 uses lookup tables for parts of the cubic while A16 retains more abs/min/max/arithmetic/requantization. The two optimized projection families output QUInt8 / QUInt16 as requested; the compiler recenters S8 weight storage internally. Scales and zero points remain visible in the schematics; HMX instruction choice and accumulator precision are not observable from these artifacts. Partition counts are not source-operator counts or measured op durations.

**Detailed execution/optrace fails with QNN6006 (DMA execution error) in both quantized graphs**, while unprofiled and basic-profiled execution succeed. Finalization still emits the schematics. The official viewer rejects the serialized finalize-only log because it lacks valid execution events; there is no claimed successful optrace decode or per-op duration. Raw failure metadata/logs, contexts and finalize schematics are retained. No inference was retried to manufacture an optrace. The driver also emits nonfatal session-priority/option66 warnings before successful graph execution; these are not hidden or reclassified as CPU fallback.

## Reproduce and retained artifacts

```powershell
.venv/Scripts/python.exe scripts/prepare_quant_ffn.py
.venv/Scripts/python.exe scripts/export_quant_layout.py
.venv/Scripts/python.exe scripts/export_quant_layout.py camera
& './tooling/native_toolchain/llvm-mingw-20261020-ucrt-aarch64/bin/aarch64-w64-mingw32-clang++.exe' '-std=c++17' -O3 -static '-march=armv8.2-a+fp16' '-D_WIN32_WINNT=0x0A00' '-Itooling/sdk/qairt/2.51.40.260930/include/QNN' native/quant_ffn.cpp -o native/quant_ffn.exe
./native/quant_ffn.exe results/quant_ffn/a8/nhwc results/quant_ffn/reproduced_a8 tooling/sdk/qairt/2.51.40.260930/lib/aarch64-windows-msvc 1200 0 hostfed
./native/quant_ffn.exe results/quant_ffn/a16/nhwc results/quant_ffn/reproduced_a16 tooling/sdk/qairt/2.51.40.260930/lib/aarch64-windows-msvc 450 0 hostfed
.venv/Scripts/python.exe scripts/analyze_quant_ffn.py
.venv/Scripts/python.exe scripts/quant_downstream_images.py
.venv/Scripts/python.exe scripts/recompose_offline.py
```

Use separate new output directories, no simultaneous GPU/CPU reference workloads during performance runs, and AC power. Actual second-scene execution uses `a8/camera_nhwc` /`a16/camera_nhwc` as input folders. Raw `context.bin`, submitted_ops.csv, native outputs, timing/power/events and metadata remain under `results/quant_ffn/a*/hostfed_ac`, `camera_htp`, and `trace`. Profiles/diagnostics are separate from steady loops. The source lock includes code, compiler/runtime hashes, model identity, scene provenance, binary contexts, numerical evidence and images.

**Recommended next step:** obtain a matching native preset-B reset fixture for these exact input/size/control settings, then validate the complete baseline and A8-FFN variant against it. The full image path and useful compute candidate now make that comparison concrete. Do not expand backend or architecture work before that numerical/image gate. Nothing here establishes temporal acceptance, game integration, 1080p in30 ms or a claim based on advertised TOPS.
