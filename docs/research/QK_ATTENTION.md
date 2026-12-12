# QK reuse, arithmetic diagnostic and publication micro-tile decision

2026-10-26 · reconstructed 310.9.16.0 preset B · Snapdragon X2 Elite Extreme.

**Retain original QK plus tiled PV. Reject the tested tiled QK candidate.**
It preserves tested bits but increases AC complete-block GPU span from
19.464 to 22.109 ms (13.59% slower).
The same-layout FP32 diagnostic is also slower and changes output values.
The publication-specific HTP audit confirms tiled/local execution **and** costly
materialization; micro-tiling has not rescued the ~1.17-second stock publication.
No configuration correction, NPU FFN, Vulkan migration or game injection followed.

## Exact QK experiment

`native/qk_kernels.cl` retains the entire previous kernel source as an unchanged
prefix, including original QK, softmax and tiled PV. The one added exact entry
loads the two Q/K [64,32] arrays into **16 KiB total F32 workgroup-local storage**, reordering K
by the existing physical key order, then computes the same score/prior output.
Q temperature/scaling remains in the unchanged preceding normalization. Each
score retains its half-valued prior and two ordered F13 K16 reductions. Shifted
window zero-padding, residual bindings, projections and every publication stay
unchanged. No CPU processing or transfer occurs inside the resident block.

One 128-lane workgroup handles a window, with 32 scores/thread, versus one
score/thread and 51,200 groups in the control at 320×320. This is a single
configuration, chosen from the prior 32 KiB local capacity, supported 1,024-lane
maximum and the retained 128-lane kernels. It was not tuned after failure.
Compiler queries confirm exact/FP32 local bytes 16,384, maximum workgroup 1,024,
preferred multiple 8; private-byte queries are control/exact 144 and FP32 112.
Private bytes are not registers or spill counts. Register use, GPU spills,
occupancy, cache misses and external-memory counters remain unavailable.

A source-level Q/K payload request model drops from 1,677,721,600 to 26,214,400
global bytes (64×), excluding prior/order/output and compiler/cache effects.
This is **not measured DRAM traffic**. Fewer modeled requests did not improve
this work distribution. Local storage, work assignment and instruction scheduling
remain possible causes; there are no counters isolating them. Buffers and allocation
lifetimes are unchanged from [C32_BLOCK.md](C32_BLOCK.md); no allocation cleanup
or HPM experiment was added.

All 16 boundaries match the independent existing arithmetic reference bitwise
on all eight cases: the three image-derived views, four 9×11 padding/window
phases and zero. Normalization probes, added direct QK reduction probes, and
seven nontrivial whole-window permutations of publication/pooling also match.
Direct probes cover zero/signed zero, small E4 magnitudes, cancellation, large
Q values and contributions separated across the K16 boundary, with real prior
and key order. These probes supplement rather than replace full-block tests.

## Fresh balanced AC measurements

For each input style, control→exact→exact→control measures the complete block;
a second exact→FP32→FP32→exact cohort isolates the diagnostic arithmetic change
on identical tile storage. Tiled PV is fixed throughout. Each interval uses two
seconds warmup and five measured seconds. All sampled states report AC.
CPU reference calculations, event extraction and validation reads occur outside
performance intervals. Event creation, binding, submission and final wait remain
inside host completion timing. GPU span includes inter-kernel gaps/preemption;
elapsed throughput includes controller loop overhead. Pooling is outside these
block-only scopes, and is separately validated.

| Comparison | Input | Order | QK mode | Calls | QK GPU ms | Block GPU ms | Host ms | Elapsed/call ms | Resident results/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| exact_reuse | repeated | 0 | control | 247 | 7.787 | 19.478 | 20.248 | 20.250 | 49.383 |
| exact_reuse | repeated | 1 | exact | 220 | 10.446 | 22.104 | 22.758 | 22.760 | 43.937 |
| exact_reuse | repeated | 2 | exact | 219 | 10.472 | 22.142 | 22.861 | 22.863 | 43.739 |
| exact_reuse | repeated | 3 | control | 249 | 7.827 | 19.500 | 20.146 | 20.148 | 49.633 |
| exact_reuse | ring | 0 | control | 248 | 7.748 | 19.411 | 20.166 | 20.169 | 49.582 |
| exact_reuse | ring | 1 | exact | 219 | 10.450 | 22.084 | 22.842 | 22.844 | 43.775 |
| exact_reuse | ring | 2 | exact | 219 | 10.449 | 22.105 | 22.869 | 22.870 | 43.724 |
| exact_reuse | ring | 3 | control | 248 | 7.834 | 19.467 | 20.242 | 20.244 | 49.398 |
| arithmetic_diagnostic | repeated | 0 | exact | 218 | 10.416 | 21.946 | 22.984 | 22.987 | 43.503 |
| arithmetic_diagnostic | repeated | 1 | fp32 | 198 | 12.849 | 24.417 | 25.311 | 25.313 | 39.505 |
| arithmetic_diagnostic | repeated | 2 | fp32 | 198 | 12.840 | 24.415 | 25.315 | 25.318 | 39.498 |
| arithmetic_diagnostic | repeated | 3 | exact | 218 | 10.418 | 21.975 | 23.028 | 23.031 | 43.421 |
| arithmetic_diagnostic | ring | 0 | exact | 218 | 10.427 | 21.980 | 22.999 | 23.001 | 43.476 |
| arithmetic_diagnostic | ring | 1 | fp32 | 197 | 12.871 | 24.401 | 25.490 | 25.493 | 39.226 |
| arithmetic_diagnostic | ring | 2 | fp32 | 197 | 12.862 | 24.378 | 25.420 | 25.423 | 39.335 |
| arithmetic_diagnostic | ring | 3 | exact | 218 | 10.399 | 21.950 | 22.979 | 22.982 | 43.512 |

The exact candidate fails repeatedly in both input styles: QK rises from roughly
7.8 to 10.45 ms and the full block becomes slower. It is preserved as a rejected
experiment. The retained worker and new CLI default use **control**, which is
original QK plus the previously accepted tiled PV. Existing defaults and baselines
are unchanged. No rejected or approximate variant was used in graphics testing.

## Explicit FP32 diagnostic

The diagnostic uses the **same 16 KiB tile layout and workgroup assignment**.
Each score starts with `h(prior[query, physical_key])`, then executes explicit
OpenCL `fma(q[c], k[c], acc)` in ascending channel order c=0…31, followed by
one final half-RNE score boundary. There is no F13 integer reduction or half
rounding after channel 15. Strict CL1.2 and `FP_CONTRACT OFF` are retained;
explicit `fma` requests a fused correctly rounded operation, not fast `mad`.
Input normalization/scaling, exponential lookup, recovered softmax tree, PV F13,
E4 publications and dense projections are unchanged.

The independent CPU reference widens the half-exact E4 products and accumulator,
then rounds once to F32 per channel and to half at score output. It is checked
against all 16 GPU boundaries and all probes/permutations for all eight cases,
with zero bit differences. References are cached under `exports/qk_attention`;
previous exact and faithful references are preserved.

On this layout, exact F13 averages 21.963 ms/block versus FP32
24.403 ms (11.11% slower). FP32 QK itself averages
12.856 versus
10.415 ms. This measures this
compiler/kernel combination; it does **not** establish an intrinsic F13/FP32
hardware cost. The FP32 source has one dependent 32-FMA accumulator, while F13
forms products in groups before fixed-point reduction. Actual emitted instructions,
FMA lowering, stalls and local-memory pressure were not measured. No software-FMA
fallback or hardware limit is asserted. This result does not justify a PV arithmetic
experiment, and the FP32 variant is not an approved quality replacement.

Additional FP32-QK error **relative to the existing dense-approximate block with
exact attention**, scene view:

| Boundary | Max abs error | Mean abs error | Additional NRMSE | Changed E4 encodings |
| --- | --- | --- | --- | --- |
| scores | 0.015625 | 0.001238652 | 0.0003784812 | 0.279% |
| probability | 0.03125 | 4.451573e-06 | 0.00446893 | 0.109% |
| pv | 0.25 | 0.0001941592 | 0.004827257 | 0.352% |
| attended | 0.25 | 0.0001941592 | 0.004827257 | 0.352% |
| raw_output | 0.1547852 | 8.26983e-05 | 0.001792051 | 0.481% |
| output | 0.5 | 8.384347e-05 | 0.00388767 | 0.481% |
| pool | 0.0390625 | 8.107577e-05 | 0.0009634861 | 0.731% |

Changed E4 encodings at half-valued scores/raw/pool are sensitivity diagnostics;
those boundaries remain physically/logically half-valued rather than receiving
new E4 publications. Probability, PV/attended and final publication are E4-valued.
Absolute and representation metrics for every case are in its `analysis.json`.

| View of one image | Additional QK output NRMSE | Existing dense approximation vs faithful | Total with FP32 QK vs faithful | Additional output E4 changes |
| --- | --- | --- | --- | --- |
| scene | 0.00388767 | 0.01482689 | 0.01500497 | 0.481% |
| centre | 0.003911168 | 0.01541363 | 0.01558175 | 0.425% |
| lower_left | 0.003554278 | 0.01425931 | 0.01436811 | 0.439% |

These errors propagate through all downstream operations; they are not independent
local operator errors. The total versus faithful is computed separately and must
not be obtained by adding NRMSE values. All three full inputs are views of **one
source image**, not independent scenes or temporal samples. Implementation agreement
and small tensor errors establish neither NVIDIA parity nor image quality.

## Publication-specific micro-tile audit

See [HTP_PUBLICATION_AUDIT.md](HTP_PUBLICATION_AUDIT.md) for the bounded diagnosis.
One unchanged full-size graph was finalized with detailed/optrace instrumentation
and executed **once**; output matches the retained finite reference bitwise.
Matching SDK 2.51.40 System Profile serialization and HTP reader decoded the saved
artifacts without further inference. The older QKV trace is not substituted.

The 106 source operators lower to tiled vector/tensor operations, with local
cross-operation reuse, layout conversions and backend VTCM fill/spill records.
Multiply, round, min/max and subtract account for most decoded dominant-path
cycles. Effective hardware reservation/physical DRAM traffic remain unknown.
No missing micro-tile-enable setting or documented request/target mismatch was
identified. The failed publication formulation remains stopped.

## Fresh coexistence of the retained path

The retained original-QK/tiled-PV block uses the unchanged two-slot ownership and
staging design. Graphics-only→serial→pipeline is followed by reverse order at
fixed 1,024/2,112 draws, 300 intended 60 Hz frames/case. Every case is AC, with
three initial block warmups per slot and two seconds raster warmup. There are
3,600 measured frames and 2,091 completed jobs; all 16 final exercised-slot tensors
and frame-tagged inputs match independently computed references bitwise.

Each job includes D3D12 F32 readback, CL upload, complete block, CL readback and
D3D12 consumer copy/fences: 26,214,400 logical boundary bytes and 52,428,800
transfer-command bytes plus tag update. These are charged, not zero-copy or
physical-bus-byte claims. The unoptimized allocation footprint is retained.

| Raster label ms | Round | Mode | Raster GPU ms | Cadence ms | Block GPU span ms | Results/s | Eligibility age mean ms | Skips/300 | Owned mean/max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7 | 0 | graphics_only | 9.706 | 16.669 | — | 0.000 | — | 0 | 0.000/0 |
| 7 | 0 | serial | 6.445 | 31.527 | 18.976 | 31.708 | 23.160 | 0 | 0.735/1 |
| 7 | 0 | pipeline | 6.584 | 21.063 | 20.704 | 34.409 | 51.689 | 81 | 1.970/2 |
| 7 | 1 | pipeline | 6.590 | 20.589 | 20.888 | 34.048 | 51.804 | 88 | 1.955/2 |
| 7 | 1 | serial | 6.460 | 31.432 | 19.046 | 31.806 | 23.078 | 0 | 0.735/1 |
| 7 | 1 | graphics_only | 10.098 | 16.671 | — | 0.000 | — | 0 | 0.000/0 |
| 14 | 0 | graphics_only | 13.835 | 16.664 | — | 0.000 | — | 0 | 0.000/0 |
| 14 | 0 | serial | 13.588 | 38.997 | 19.026 | 25.644 | 23.029 | 0 | 0.591/1 |
| 14 | 0 | pipeline | 13.472 | 28.746 | 21.444 | 26.244 | 63.018 | 73 | 1.907/2 |
| 14 | 1 | pipeline | 13.490 | 29.120 | 20.861 | 26.485 | 62.279 | 67 | 1.925/2 |
| 14 | 1 | serial | 13.361 | 39.113 | 18.893 | 25.570 | 23.230 | 0 | 0.595/1 |
| 14 | 1 | graphics_only | 13.781 | 17.113 | — | 0.000 | — | 0 | 0.000/0 |

| Raster | Round | Mode | Eligibility age p95 ms | Release age p95 ms | CL upload/block/read host ms | CL mutex wait mean ms |
| --- | --- | --- | --- | --- | --- | --- |
| 7 | 0 | serial | 25.575 | 4253.449 | 20.958 | 0.004 |
| 7 | 0 | pipeline | 65.148 | 1335.182 | 27.611 | 3.205 |
| 7 | 1 | pipeline | 62.212 | 1196.079 | 27.895 | 3.642 |
| 7 | 1 | serial | 26.048 | 4219.719 | 21.012 | 0.004 |
| 14 | 0 | serial | 25.569 | 6378.297 | 20.867 | 0.004 |
| 14 | 0 | pipeline | 84.139 | 3488.775 | 35.199 | 3.470 |
| 14 | 1 | pipeline | 81.855 | 3597.690 | 34.752 | 2.569 |
| 14 | 1 | serial | 25.939 | 6408.215 | 20.900 | 0.004 |

The ~14 ms pipeline produces about 26.2–26.5 results/s, with 28.7–29.1 ms graphics
cadence and 62–63 ms mean eligibility-to-result age. It skips 67–73 offers/300.
Serial is about 25.6 results/s, 39 ms cadence and 23 ms worker/result age.
The pipeline improves cadence relative to serial but remains far from a useful
60 Hz shared-GPU budget. These are fresh measurements of the retained path,
not a speedup claim for either rejected candidate.

Software slot ownership never exceeds two, and all completed frame IDs,
generations and monotonic producer/consumer fences pass. Actual consumer completions
also have no frame-order reversals in any case. The occupancy measure
includes completed results awaiting collection, not hardware occupancy. Intended
release age includes accumulated pacing lag; eligibility age measures individual
job latency. Host-observed overlap and event spans do not prove synchronized
device concurrency or presentation latency. This is saved-feature block work,
not enhancement of rendered frames.

## Reproduce and preserve

From the project root, with AC connected and native driver access:

```powershell
.\.venv\Scripts\python.exe scripts/qk_attention.py prepare
.\.venv\Scripts\python.exe scripts/qk_attention.py build
.\.venv\Scripts\python.exe scripts/qk_attention.py validate --tag fresh_exact --mode exact
.\.venv\Scripts\python.exe scripts/qk_attention.py compare --tag fresh_exact_ac
.\.venv\Scripts\python.exe scripts/qk_attention.py validate --tag fresh_fp32 --mode fp32
.\.venv\Scripts\python.exe scripts/qk_attention.py compare --tag fresh_arithmetic_ac --diagnostic
.\.venv\Scripts\python.exe scripts/qk_attention.py build --name qk_block_worker
.\.venv\Scripts\python.exe scripts/qk_schedule.py run --tag fresh_graphics --frames 300
.\.venv\Scripts\python.exe scripts/qk_schedule.py analyze --tag fresh_graphics
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Use `qk_attention.py analyze --case scene --tag fresh_exact_scene --mode exact`,
and similarly for all cases/modes, to independently verify saved outputs. Tags
must be fresh. `scripts/analyze_qk_attention.py` audits the retained named cohorts;
`report_qk_attention.py` regenerates both reports. The 32 prior tests pass.
The trace launcher refuses an existing diagnostic directory. Re-decoding uses
saved artifacts and does not rerun NPU inference; see the separate audit.

`qk-sources-lock.json` freezes new sources, measured native builds, controllers,
runtimes, probes and reference caches. Every prior C32-manifest source remains
unchanged; the original kernel prefix and publication builder are verified.
No HPM capability repeat, full-model assembly, latency extrapolation, distillation,
custom DSP, driver/security change or game injection was performed.

## One next step

**Inspect compiler lowering of the three QK kernels before another kernel change.**
The tested reuse scheme worsens runtime, and fewer arithmetic operations with
explicit FMA also worsen it. A bounded instruction/work-distribution audit should
establish whether serialization, instruction lowering or local access is the
problem; unavailable evidence must stay unknown. Keep numerical contracts fixed
and require a concrete compiler finding before another optimization or a larger
network section. The present results do not justify expanding the FP32 change to PV.
