# AC power and projection-arithmetic attribution

AC operation does not remove the measured bottleneck: the unchanged block remains about 24 ms GPU. Replacing only the four dense F13 projections with the tested ordinary FP32 accumulation removes roughly one third of complete-block GPU time, with measurable publication and downstream changes. Explicit emulation/lowering is a substantial cost, but the remaining ordinary matrix work also takes several milliseconds. This is not an architecture-wide F13 limit or a measurement of the best available matrix kernel.

Keep the validated F13 baseline as the default. The one schedule-preserving follow-up gives a modest complete-block gain and slows the output projection; retain it as an optional experiment. Do not advance to an encoder chain or infer full-network feasibility from a sub-16.67 ms GPU sample. Rendering and the other network stages would share the eventual budget.

## Reproduce

From the prototype directory, using the existing pinned `.venv`, real preset-B 310.9.16.0 block-0 weights and image-feature artifacts:

```powershell
.\.venv\Scripts\python.exe scripts/dot_arithmetic.py --out results/dot_arithmetic-repro
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The default runs the AC baseline, independent accuracy checks, conditional error attribution, isolated and complete timing, and the evidence-selected F13 follow-up with compiler inspection. Allow roughly 15 minutes. Existing complete-run directories are refused; choose another `--out` for a repeat. Phases can be resumed using `--phase baseline|accuracy|attribution|measure|optimized`. Retained current results are in `results/dot_arithmetic/`; identical-input tensors, terminal captures and exact WGSL are in ignored `exports/dot_arithmetic/`. Prior resident results remain separate.

Environment: Windows 10.0.28000.0, signed Adreno driver 32.0.172.2, wgpu Python 0.32.0 / native 29.0.1.1, Python 3.12.14 x64 emulation. Requirements, native-binary SHA-256, code hashes and shader hashes are retained. `nrprobe/resident.py` is unchanged from the pre-task snapshot, and default dense WGSL matches the prior export. The CPU reference adds an explicit opt-in projection switch; its default schedule is unchanged.

## Power and timing controls

All 68 timing intervals reported AC connected at every warm-up/measurement sample (1884 power records overall). Sampling runs every 0.5 seconds with explicit phase-boundary readings. Every interval retains readings, battery percentage, polling cost, phase and relative time. The active Windows base scheme was Balanced; the configured AC overlay was `ded574b5-45a0-4f42-8737-46345c09c238` (Best performance), and the DC overlay was the all-zero GUID. No settings or drivers were changed by this experiment.

The historical battery-observed record is not a controlled power-source comparison: warm-up, time of run and the configured AC/DC overlays differ. Therefore its modest difference from the confirmed-AC result is not a causal estimate of plugging in. What is established is that this block remains slow on AC. Clock/thermal causation is not claimed; no supported GPU clock/temperature telemetry was available.

Matched runs share buffers, shapes, dispatch geometry and telemetry. Each interval excludes at least two seconds of warm-up. Full-block variants run forward then reverse order, with repeated input and a preloaded changing-input ring of eight (100 MiB). Isolated pairs use A/B then B/A. GPU timestamps are nested in submit/completion; these columns must not be added. Total elapsed/completed includes encoding, submission/completion and loop work. Query resolve is included in submission; compilation, uploads and all query/tensor readback and validation captures occur outside production timing. Four preallocated query pools prevent sample-count overflow without reading inside the loop. Raw counts, timing samples and reconciliation residuals are retained.

## Unchanged baseline on AC

| Input | GPU mean / median / p95 ms | Submit mean ms | Encode mean ms | Elapsed/block ms |
| --- | --- | --- | --- | --- |
| repeated | 23.682 / 24.295 / 25.698 | 24.288 | 0.423 | 24.722 |
| ring 8 | 24.274 / 24.904 / 26.422 | 24.855 | 0.392 | 25.257 |

## Arithmetic contract

The diagnostic is **approximate relative to the schedule candidate**. It starts with the same half-rounded residual seed, traverses K in ascending order through the same K16 load groups, executes one F32 `fma(a[k], b[k], acc)` per product, and applies half-RNE once at the projection output. It removes the internal F13 exponent/max/truncation/integer accumulation and intermediate K16 half rounding. Final half rounding is retained, including the half-valued input to cubic lookup. Products of the tested E4 operands are exactly representable in F32; the independent reference computes each multiply-add in float64 and rounds to F32 after every term, without BLAS reassociation.

All other operations stay fixed: seeded residual bindings, cubic/custom-exp tables, hidden E4 publication, other half/E4 boundaries, normalization, physical key order, shifted padding, F13 QKᵀ/PV, output publication and half 2×2 pooling. Per-output ownership, layouts, bindings and dispatch grids are unchanged. Compiler lowering naturally differs; the measured difference is the cost of the tested emulation sequence including its lowering, not pure integer-ALU cost.

## Isolated projections: identical saved inputs

| Projection / shape | F13 GPU mean / median / p95 ms | FP32 GPU mean / median / p95 ms | Raw normalized RMSE | Actual publication changes |
| --- | --- | --- | --- | --- |
| ffn_expand / 102400×32 · 32×128 | 5.736 / 5.875 / 6.282 | 2.881 / 2.794 / 3.453 | 0.00024502 | 0.201% |
| ffn_contract / 102400×128 · 128×32 | 5.421 / 5.931 / 6.586 | 2.743 / 2.800 / 3.361 | 0.000594944 | 0.530% |
| qkv_projection / 102400×32 · 32×96 | 3.809 / 4.063 / 4.488 | 1.953 / 1.826 / 2.360 | 0.000284436 | 0.421% |
| output_projection / 102400×32 · 32×32 | 1.173 / 1.153 / 1.592 | 0.704 / 0.726 / 0.743 | 0.000348845 | 0.335% |

Raw outputs retain final half-RNE. Actual publication is cubic/half→E4 for expansion, E4 for contraction/output, and normalization/half→E4 for Q/K plus E4 for V. Directly encoding raw QKV to E4 is only an extra diagnostic, not a replacement for Q/K normalization.

| Projection | Raw RMSE / reference RMS / max abs | Raw bitwise / half changes | Published RMSE / reference RMS / normalized RMSE / max abs |
| --- | --- | --- | --- |
| ffn_expand | 3.55651e-05 / 0.145152 / 0.000732422 | 21.068% / 21.068% | 0.000363863 / 0.133043 / 0.00273492 / 0.0625 |
| ffn_contract | 0.000328326 / 0.551861 / 0.00585938 | 53.667% / 53.667% | 0.00317031 / 0.551681 / 0.00574664 / 0.25 |
| qkv_projection | 0.000194963 / 0.685436 / 0.00195312 | 28.982% / 28.982% | 0.00218179 / 0.694793 / 0.0031402 / 0.25 |
| output_projection | 0.00022865 / 0.655447 / 0.00390625 | 27.168% / 27.168% | 0.00268239 / 0.654686 / 0.00409722 / 0.5 |

All four full-size FP32 isolated outputs match the independent scalar-order reference bitwise. Inputs, weights and half-rounded seeds are saved with SHA-256. These tests hold predecessor inputs fixed; they contain no upstream altered-stage error. Restoration and diagnostic publication calculations are outside timing.
The isolated means sum to 16.139 ms for F13 and 8.281 ms for FP32, a 48.7% reduction. These sums are a comparison of isolated scopes, not an additive reconstruction of full-block timing. Residual FP32 cost includes the per-output matrix implementation, its remaining indexed temporaries/bounds checks and final half conversion; it does not isolate pure FMA throughput.

## Complete block: matched latency and error

| Variant (FP32 rows approximate) | Repeated GPU mean / median / p95 ms | Ring GPU mean / median / p95 ms | Ring submit / encode mean ms | Ring elapsed/block ms | Pool normalized RMSE / max abs | Output E4 changes |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 24.290 / 24.810 / 27.277 | 23.850 / 24.385 / 25.847 | 24.449 / 0.422 | 24.882 | 0 / 0 | 0.000% |
| fp32_ffn_expand | 21.233 / 21.184 / 24.111 | 21.836 / 22.325 / 23.533 | 22.425 / 0.393 | 22.830 | 0.00220022 / 0.0585938 | 2.755% |
| fp32_ffn_contract | 21.017 / 20.945 / 23.645 | 21.412 / 21.811 / 23.163 | 21.913 / 0.391 | 22.315 | 0.003331 / 0.0664062 | 5.658% |
| fp32_qkv_projection | 22.665 / 22.900 / 25.732 | 22.452 / 22.911 / 24.362 | 22.940 / 0.374 | 23.324 | 0.00173496 / 0.041748 | 1.403% |
| fp32_output_projection | 23.514 / 23.899 / 26.540 | 23.166 / 23.400 / 25.905 | 23.812 / 0.415 | 24.238 | 0.000347244 / 0.0078125 | 0.335% |
| fp32_all | 16.112 / 16.169 / 17.302 | 16.421 / 16.446 / 18.180 | 16.988 / 0.357 | 17.354 | 0.00392353 / 0.0751953 | 7.528% |

All-four FP32 reduces ring GPU mean from 23.850 to 16.421 ms (31.1%). Published output RMSE is 0.00970697, reference RMS 0.654686, normalized RMSE 0.0148269, max absolute 0.5; 7.528% of E4 outputs change. Pool RMSE is 0.00241589, reference RMS 0.615744; 78.449% of half representations change. These figures establish neither visual acceptability nor greater closeness to NVIDIA.

Full-size captures compare with the GPU baseline whose boundaries match the independent schedule reference bitwise. Independent CPU/GPU checks cover all six variants on three image-derived views, shifted padding and changing raw-half residual bindings (28 cases). Complete-block errors include downstream propagation; isolated local errors above do not.

| Variant | First bitwise boundary | Output RMSE / normalized RMSE | Pool RMSE / normalized RMSE |
| --- | --- | --- | --- |
| baseline | none | 0 / 0 | 0 / 0 |
| fp32_ffn_expand | expand | 0.00542698 / 0.00828943 | 0.00135477 / 0.00220022 |
| fp32_ffn_contract | ffn_raw | 0.0082685 / 0.0126297 | 0.00205105 / 0.003331 |
| fp32_qkv_projection | projected_qkv | 0.00427998 / 0.00653745 | 0.00106829 / 0.00173496 |
| fp32_output_projection | raw_output | 0.00268239 / 0.00409722 | 0.000213813 / 0.000347244 |
| fp32_all | expand | 0.00970697 / 0.0148269 | 0.00241589 / 0.00392353 |

A conditional diagnostic replays F13 projections on the all-FP32 predecessor buffers with the required seeds. This separates local arithmetic changes from propagated predecessor effects while holding the current projection F13. The RMSEs are controlled comparisons, not additive components:

| Projection | Local FP32-vs-F13 RMSE on altered inputs | Predecessor-effect RMSE with current projection F13 | Total raw RMSE |
| --- | --- | --- | --- |
| ffn_expand | 3.55651e-05 | 0 | 3.55651e-05 |
| ffn_contract | 0.000328251 | 0.000260965 | 0.000412086 |
| qkv_projection | 0.000195159 | 0.00374947 | 0.00375444 |
| output_projection | 0.00022946 | 0.00454124 | 0.00454439 |

Each boundary metric retains max absolute, RMSE, reference RMS, normalized RMSE, bitwise mismatch and half/E4 change fractions. Relative statistics exclude `|reference| < max(1e-6, 0.001 × reference RMS)`; absolute metrics include every value. E4-encoding a pooling result is diagnostic only: the actual consumer uses half. Captures/calculations are outside timing. Crops and translations of one screenshot are not temporal evaluation.

## One separate schedule-preserving kernel experiment

The evidence selected an unrolled, cached-product K16 F13 kernel. Actual generated HLSL was captured from Naga debug logging without enabling debug instance flags. Native commit `6aed50955d934ac36049ba8d002034841633ae02` pins Naga/wgpu-hal 29.0.3; the inspected backend archive is checksum-verified against that Cargo lock. Provenance is in `compiler/source_lock.json`.

Generated baseline HLSL copies/indexes K16 arrays, clamps dynamic indexes, scans for exponent maxima, scales/truncates products to integers, and explicitly rounds to half each group. Independently recompiled optimized FXC output declares four indexable temporary arrays for F13, two for FP32 and zero for the unrolled candidate. The candidate spells out 16 scalar loads/products/exponents while preserving seeded K16 order, truncation, layout and all rounding/publication points. Attention is unchanged.

Captured HLSL is actual runtime-generated source. Retained DXBC is an **independent recompile** under both strict optimized and strict DEBUG/skip-optimization flags, not retrieved runtime bytecode or Adreno machine ISA. Static instruction counts are not dynamic counts or proof of physical spills. A single conversion inside a 16-iteration loop becomes 16 explicit conversions when unrolled.

| Separate kernel comparison | Repeated GPU mean / median / p95 ms | Ring GPU mean / median / p95 ms | Ring elapsed/block ms | Boundary bit mismatches |
| --- | --- | --- | --- | --- |
| baseline | 23.574 / 24.834 / 27.016 | 22.936 / 23.476 / 25.494 | 24.312 | 0 |
| optimized | 22.082 / 22.157 / 23.821 | 21.795 / 21.689 / 23.448 | 22.998 | 0 |

| Projection (separate matched follow-up) | Baseline mean ms | Unrolled F13 mean ms |
| --- | --- | --- |
| ffn_expand | 4.912 | 4.487 |
| ffn_contract | 5.054 | 4.559 |
| qkv_projection | 3.686 | 3.360 |
| output_projection | 1.173 | 1.292 |

The candidate passes eight additional image/shift/residual comparisons and full-size bitwise validation, but slows the output projection. Whole-block gains are modest; removing indexed temporaries did not eliminate the main cost. The default is unchanged, and unsuccessful per-stage results remain retained.

## Decision

F13 emulation/lowering explains the incremental gap, while ordinary matrix work remains comparable in cost: roughly half of isolated dense time remains after the arithmetic switch. The 31% whole-block reduction is an observed variant difference, not a pure ALU attribution; changed publications also change downstream data while attention arithmetic stays fixed. No optimized native dense backend was tested here, so residual cost must not be called an architectural limit. The rejected earlier WGSL tile is not evidence that upstream OpenCL kernels are slow.

The next bounded experiment should isolate one F13 FFN-contract projection’s guarded float-to-integer lowering. Prove its finite conversion range before replacing generic saturated conversion, retain identical saved inputs, and require bitwise agreement at every K16/half boundary. Compare generated code and isolated/complete timing. This is a recommendation for a separate task, not another candidate already tested. Do not expand to a chain yet.

Keep FP32 as a diagnostic approximation. Pursuing it later requires full-model image and temporal evaluation against an appropriate reference; these block results grant no numerical/visual acceptance. No native NVIDIA parity, full-network feasibility, game capture, requantization, custom Hexagon deployment or accelerator split is claimed. Block 3, SDK acquisition and the original timing reconciliation were not investigated again.

Validation: 27 unit tests passed, including the preserved primitive fixtures and targeted arithmetic-switch, seed and publication tests. Current results, compiler evidence and failed per-stage outcomes remain separate from the previous resident report.

## Subsequent native comparison

[NATIVE_DENSE.md](NATIVE_DENSE.md) supersedes the next-experiment recommendation
above. It measures actual upstream OpenCL and direct ARM64 HTP projections,
including publication, host-fed costs, stress failures and graphics contention.
The historical results and default faithful implementation in this report remain
unchanged. The optional guarded F13 optimization was not attempted.
