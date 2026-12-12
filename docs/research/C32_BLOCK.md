# Complete resident C32 block and memory feasibility

2026-10-26 · reconstructed DLSS NR 310.9.16.0 preset B · Snapdragon X2 Elite Extreme X2E94100 / Adreno X2-90.

**Retain the complete resident OpenCL block and its tiled PV kernel.** The single
memory optimization reduces AC complete-block GPU span from about 22.7 to 19.7 ms
without changing tested output bits. With ~14 ms graphics, bounded two-slot
scheduling produces about 25 results/s but stretches graphics cadence to ~30 ms.
This is useful implementation evidence, not real-time full-network feasibility.
The faithful candidate is unchanged; native NVIDIA parity and image/temporal
acceptance remain unproven.

## Execution and arithmetic

`native/opencl_c32.hpp` and `native/c32_kernels.cl` execute, on one in-order OpenCL
queue: input/seed preparation, FFN expansion, cubic/half/E4, contraction, raw/E4
publication, QKV, normalization/window layout, QK/prior, softmax, PV/E4, unpack,
output projection and residual/half/E4. No CPU computation, D3D12 handoff or
intermediate diagnostic read occurs inside the block. Weights and buffers stay
resident. Full intermediate reads are outside performance intervals.

Let h be half-RNE, P recovered E4 publication, C the restored cubic including
rounding boundaries, and G an ascending-K unseeded FP32 dense sum:

- Input = P(raw_input), seed = h(raw_input × ffn_scale).
- Hidden = P(C(h(G_W1(input)))); ffn_raw = h(G_W2(hidden) + seed).
- QKV consumes P(ffn_raw). Q/K normalization, half reduction trees, lookup
  nonlinearities, physical key order, K16 F13 attention reductions and E4
  publications follow the recovered reference.
- Final raw = h(G_projection(attended) + h(ffn_raw × attn_scale)); published = P(raw).
  The attention residual retains raw FFN output, rather than its E4 publication.
- Optional 2×2 pooling consumes **raw final output**, with half pair additions
  and final half ×0.25. This is a separate measured consumer scope.

All four dense projections use the retained unmodified ggml tiled kernel, pinned
at commit `2280f0fd163b03d4331d49e08460f66502e35854`, with F16 transposed weights,
F32 activations/sums and ascending-K mad. Its post-GEMM seed addition deliberately
differs from faithful seeded K16 F13 projections. Fast-math GEMMs and strict
CL1.2 publication/attention programs remain separate. Tiled PV changes reuse only.

Shifted windows use zero padding after projection/normalization, not cyclic roll.
Tiny nonzero Q/K whose squared half sum underflows still multiply the inverse-sqrt
lookup, rather than being silently zeroed. The normalization kernel corrects an
FP32 double-rounding half midpoint in the initial square-pair reduction.

## Numerical evidence

The independent CPU reference uses scalar ascending-K dense sums and existing
NumPy/recovered numerical helpers; it does not execute OpenCL. Faithful references
are separately computed with `mode='faithful'`. All 16 boundaries are checked on
three saved image-derived inputs, four 9×11 padding/window phases and zero input.
A 64-vector Q/K/V probe covers signed zero, minimum subnormals, saturation,
extremes and a targeted half midpoint. All eight whole-window permutations check
final publication and raw-output pooling. These are layout tests, not new frames.

<!-- NUMERICAL_TABLE -->

| Input | Implementation boundaries | Norm probe | Published NRMSE vs faithful | Raw NRMSE | Pool NRMSE |
| --- | --- | --- | --- | --- | --- |
| scene | 16/16 exact | exact | 0.0148269 | 0.00693327 | 0.00392353 |
| centre crop | 16/16 exact | exact | 0.0154136 | 0.00693781 | 0.0040075 |
| lower-left crop | 16/16 exact | exact | 0.0142593 | 0.00638614 | 0.0037062 |
| 9×11 phase 0 | 16/16 exact | exact | 0.00032449 | 0.000445482 | 0.000464477 |
| 9×11 phase 1 | 16/16 exact | exact | 0.00035146 | 0.000467769 | 0.00048958 |
| 9×11 phase 2 | 16/16 exact | exact | 0.00030401 | 0.000490504 | 0.000489987 |
| 9×11 phase 3 | 16/16 exact | exact | 0.000303244 | 0.000477123 | 0.000474908 |
| zero | 16/16 exact | exact | 0 | 0 | 0 |

All three full inputs are different views of the **same source image**, propagated through the saved early encoder. They do not constitute independent scenes or temporal samples. The source manifest confirms preparation preserved the saved block inputs bitwise. On the scene input, published output max absolute error against the faithful candidate is 0.5 and 7.53% of E4 representations differ; normalized RMS error is 0.0148269. No acceptance threshold is inferred.

<!-- /NUMERICAL_TABLE -->

## Complete-block timing and the single optimization

The original complete baseline measures block-only and block-plus-pool scopes,
repeated/eight-window-ring inputs, two reversed rounds, two-second warmups and
five-second measured intervals. Its span drifts during the longer run. Fresh
A-B-B-A comparisons use identical inputs to attribute the optimization; old and
fresh results must not be mixed. CPU reference generation is outside performance
intervals. AC and battery cohorts are reported separately from observed logs.

The original profile identifies attention as the main cost. The one candidate
loads each window's probabilities [64,64] and physically ordered V [64,32] into
24 KiB workgroup-local memory, using one 128-lane group/window. It performs the
same four F13 K16 reductions and E4 publication. The baseline entry point remains.
No epilogue fusion, allocation-aliasing optimization or tuning sweep followed.

GPU span is event START of input preparation through END of final output and
includes inter-kernel gaps/preemption. It differs from summed kernel durations,
host bind/submit/completion and elapsed throughput. Kernel event creation is
inside timing; event extraction and diagnostic reads occur afterward.

<!-- TIMING_TABLE -->

| Input | Order index | Variant | Calls | Block GPU ms | Host ms | Elapsed/call ms | PV GPU ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| repeated | 0 | baseline | 218 | 22.730 | 23.006 | 23.007 | 8.611 |
| repeated | 1 | tiled | 252 | 19.624 | 19.877 | 19.878 | 5.629 |
| repeated | 2 | tiled | 248 | 19.707 | 20.208 | 20.210 | 5.639 |
| repeated | 3 | baseline | 215 | 22.664 | 23.324 | 23.326 | 8.552 |
| ring | 0 | baseline | 214 | 22.781 | 23.425 | 23.426 | 8.631 |
| ring | 1 | tiled | 247 | 19.641 | 20.242 | 20.244 | 5.644 |
| ring | 2 | tiled | 247 | 19.662 | 20.270 | 20.272 | 5.638 |
| ring | 3 | baseline | 215 | 22.689 | 23.287 | 23.288 | 8.589 |

AC balanced interval means: baseline **22.716 ms**, tiled **19.659 ms**, a **13.46%** reduction (1.156×). Every candidate interval improves over both surrounding controls. PV itself falls from 8.596 to 5.637 ms. Candidate retained. All primary AC interval power samples report AC.

| Kernel | Baseline AC mean ms | Tiled AC mean ms |
| --- | --- | --- |
| input_seed | 0.234 | 0.233 |
| ffn_expand | 0.940 | 0.933 |
| hidden_publication | 0.660 | 0.660 |
| ffn_contract | 1.277 | 1.262 |
| ffn_publication | 0.338 | 0.329 |
| qkv | 0.846 | 0.825 |
| normalize_layout | 0.560 | 0.556 |
| qkt | 7.909 | 7.868 |
| softmax | 0.468 | 0.470 |
| pv | 8.596 | 5.637 |
| unpack | 0.166 | 0.166 |
| projection | 0.363 | 0.362 |
| output | 0.326 | 0.328 |

Original AC complete-profile scopes (retained; not used for optimization attribution):

| Interval | Block GPU ms | Pool kernel ms | Combined GPU ms | Elapsed/call ms |
| --- | --- | --- | --- | --- |
| block_r0repeated | 29.586 | 0.000 | 29.586 | 34.562 |
| block_r0ring | 30.426 | 0.000 | 30.426 | 35.557 |
| block_r1repeated | 30.586 | 0.000 | 30.586 | 35.733 |
| block_r1ring | 30.140 | 0.000 | 30.140 | 35.136 |
| with_pool_r0repeated | 30.997 | 0.124 | 31.121 | 36.580 |
| with_pool_r0ring | 33.645 | 0.123 | 33.768 | 40.355 |
| with_pool_r1repeated | 34.279 | 0.123 | 34.402 | 41.194 |
| with_pool_r1ring | 34.351 | 0.123 | 34.474 | 40.981 |

Retained tiled AC block-plus-pool scope: block span 19.730 ms, pool kernel 0.122 ms, combined span 19.852 ms, host completion 20.437 ms; elapsed/call 20.439 ms. This scope contains no downstream layer beyond pooling.

Separately retained battery comparison: 27.171 → 22.180 ms (18.37% reduction). Do not mix it with AC results or attribute the old-profile/fresh-run difference to the candidate.

<!-- /TIMING_TABLE -->

## Memory lifetimes and limits

For phase-zero 320×320: 102,400 tokens, 1,600 windows. All allocations persist and
are reused next call; no tensors alias. Producer/last-consumer is logical lifetime,
not deallocation. Half/E4 values in F32 containers are **not packed half/E4 storage**.

| Buffer | Shape / physical dtype | Bytes | Producer → last consumer |
| --- | --- | ---: | --- |
| Raw ring | 8×[320,320,32], F32 | 104,857,600 | setup/transfer → input/seed |
| Input publication | [102400,32], F32 E4-valued | 13,107,200 | input → W1 |
| FFN seed | [102400,32], F32 half-valued | 13,107,200 | input/seed → FFN publication |
| Expansion GEMM | [102400,128], F32 | 52,428,800 | W1 → cubic/E4 |
| Hidden publication | [102400,128], F32 E4-valued | 52,428,800 | cubic/E4 → W2 |
| Contraction GEMM | [102400,32], F32 | 13,107,200 | W2 → FFN publication |
| FFN raw | [102400,32], F32 half-valued | 13,107,200 | FFN publication → final residual |
| FFN published | [102400,32], F32 E4-valued | 13,107,200 | FFN publication → QKV |
| QKV GEMM | [102400,96], F32 | 39,321,600 | QKV → norm/layout |
| Packed Q/K/V | [3,1600,64,32], F32 E4-valued | 39,321,600 | norm/layout → PV (Q/K earlier QK) |
| Scores | [1600,64,64], F32 half-valued | 26,214,400 | QK/prior → softmax |
| Probabilities | [1600,64,64], F32 E4-valued | 26,214,400 | softmax → PV |
| PV | [1600,64,32], F32 E4-valued | 13,107,200 | PV → unpack |
| Attended | [102400,32], F32 E4-valued | 13,107,200 | unpack → projection |
| Projection GEMM | [102400,32], F32 | 13,107,200 | projection → output |
| Final raw | [320,320,32], F32 half-valued | 13,107,200 | output → optional pool/external |
| Final published | [320,320,32], F32 E4-valued | 13,107,200 | output → external consumer |
| Pool | [160,160,32], F32 half-valued | 3,276,800 | pool → downstream/readback |
| W1/W2/QKV/projection | [128,32]/[32,128]/[96,32]/[32,32], F16 | 24,576 | setup → respective GEMMs |
| Scales/temperature/prior | [32]/[32]/[1]/[64,64], F32 | 16,644 | setup → seed/norm/QK/output |
| Physical key order | [64], U32 | 256 | setup → QK/PV |
| Five lookup tables | 5×[65536], F32 | 1,310,720 | setup → nonlinearities/publication |

Total requested CL buffer bytes: **476,488,196** (454.415 MiB), unchanged by tiled
PV. A 24,576-byte diagnostic buffer is created only after timing. Compiler scratch,
driver allocation overhead and measured physical working-set/residency are unknown.
The reported global-memory limit is not measured process memory usage.

The device reports 32,768 local bytes, 1,048,576 global-cache bytes, maximum
allocation 2,147,483,648 bytes, max workgroup 1,024 and 16 compute units.
Dense kernels: 128 lanes/6,144 local bytes; norm: 32×4/1,024; softmax: 64/304;
baseline QK/PV: 128/0; tiled PV: 128/24,576. Compiler private-byte queries report
dense 304, norm 80, QK 144, softmax 48, baseline PV 160, tiled PV 144. They are
**not register or spill counts**. Actual occupancy, registers, spills, cache hit
rates and external-memory counters are unavailable. Local capacity constrains
occupancy but does not measure it. Supported workgroup sizes/preferred multiples
are retained per kernel in `limits.csv`.

A source-level PV operand-read model requests 1,677,721,600 global bytes in the
baseline versus 39,321,600 in the tiled candidate, excluding output, lookup/order
accesses and compiler/cache effects. Local repeated reads remain. This 42.7×
modeled request reduction is **not measured DRAM traffic or bandwidth**, and is
much larger than the measured block speedup.

GPU residency does not establish on-chip residency. Workgroup local memory,
caches/SLC and HPM are separate. C128 hidden storage is 50 MiB F32 or 25 MiB F16;
neither fits wholly in nominal 21 MB HPM with other live resources, or in this
driver's smaller exposed heap. No full-tensor on-chip placement is assumed.

## Bounded HPM capability probe

The physical Qualcomm Windows Vulkan device exposes `VK_QCOM_tile_memory_heap`
version 1, `tileMemoryHeap=true`, a **16,384,000-byte heap** (15.625 MiB),
`queueSubmitBoundary=false` and `tileBufferTransfers=true`. Unbound storage-buffer
requirements report 8,192-byte tile alignment for 24,576 and 13,107,200 bytes.
26,214,400 and 52,428,800-byte buffers report zero tile size/alignment: those
resources are unsupported in this heap. Ordinary requirements and memory-type
bits are retained in `capabilities/vulkan.json`. Compatibility layers lack it.

The probe creates unbound buffer objects, allocates no device memory and submits
no work. Requirements do not establish successful placement, available free bytes
under rendering, performance, exclusivity or OpenCL access/import. OpenCL reports
on-chip/external-memory extensions; that does not prove Vulkan HPM interoperability.

This driver's scope is one command-buffer submission batch. Contents become
undefined outside scope; history requires ordinary storage or preservation copies.
Rendering competes for the same resources. No migration or interop experiment
was performed. Sources: [Qualcomm HPM introduction](https://www.qualcomm.com/developer/blog/2026/05/high-performance-memory-extension-optimize-memory),
[Khronos specification](https://docs.vulkan.org/refpages/latest/refpages/source/VK_QCOM_tile_memory_heap.html).

## Read-only VTCM audit

Native platform enumeration creates no graph and changes no reservation/power
configuration. It reports HTP_QTI_AISW, API 2.40, build v2.51.40.260930230134,
V81, one NSP core and `vtcmSize=8` in SDK MB units, documented as a request ceiling.
The SoC-model field is unknown (0x7fffffff); Windows independently reports X2E94100.
This does not identify any graph's effective allocation.

Installed headers declare graph VTCM sizes in MB (zero requests the available
maximum) or bytes, concurrency partition size/offset/addressable-total, retention,
SLC allocator and cached-weight options. These are recorded, not applied.
Per-option runtime acceptance remains untested; header availability does not prove
support. The retained direct graph config requests relaxed FP16 without a VTCM-size
setting. The old native Add/publication code also makes no explicit size request.

Existing finalized QKV norm/layout evidence contains 6,723 flat-to-VTCM, 1,160
flat-from-VTCM, 1,920 crouton reductions, 1,920 reciprocals, 640 transpose records
and FP32↔FP16 conversions. This demonstrates tiled placement/transfer and conversion,
not whole-tensor residency. The old trace backend is bundled QAIRT 2.51.0, decoded
using 2.51.40; it is separate from current platform enumeration.

The profile's VTCM Allocation 1,256,009 µs is a **finalization time, not bytes**;
initial acquire is 2,308 labeled US in the raw CSV, while the decoder reports
120.208 µs from its tick conversion. These representations are retained separately;
no allocation size or physical-memory throughput is inferred from them.
QHAS DRAM/VTCM logical traffic fields may overlap/alias, so they are not summed
or relabeled as physical bus measurements. Effective reservation bytes, tile
addresses/lifetimes, occupancy and spills remain unknown. Source hashes,
representative lowered shapes/conversions and profile events are in
`capabilities/vtcm_audit.json`. No failed ~1.17-second publication rerun, reservation
increase, custom DSP library or security/driver change was attempted.

## Graphics coexistence and bounded ownership

Two slots own independent D3D12/CL resources. Frame IDs/generations and acquired
completion events/fences guard reuse; the CL upload/block/read section is serialized
by a mutex. No extra buffering hides latency. Busy pipeline offers are skipped;
serial waits before the next frame. Graphics-only controls retain the same idle
worker allocations and offer no compute jobs.

Per job, D3D12 updates two raw input tags, copies 13,107,200 F32 bytes to mapped
readback, blocking CL write uploads it, the full block executes, blocking CL read
writes published F32 output to mapped D3D12 upload, and D3D12 copies it into an
owned GPU consumer buffer. All four transfers/waits are charged: 26,214,400 logical
boundary bytes, 52,428,800 explicit transfer-command bytes, plus an 8-byte tag update.
Reusable mapped buffers avoid an extra host memcpy; this is still explicit staging,
not zero copy. No D3D12/CL handoff occurs inside the block itself.

Two slots request 1,613,660,696 CL/D3D12 buffer bytes in total, including unused
inherited boundary buffers, rings and timestamp storage. The old D3D helper also
retains 229,376,000 host input/client bytes per slot. These are explicit allocation
accounting, not measured physical usage or a minimal production footprint. The
boundary harness is not optimized here; its cost is not a universal interop limit.

The same offscreen 1920×1080 cube bundle uses 1,024/2,112 draws for the existing
~7/~14 ms loads. Each runs graphics-only → serial → pipeline, then the reverse,
300 frames/case at intended 60 Hz. Each slot has three initial CL warmup calls;
each case has two seconds of raster warmup. Device queries and final verification
occur later. Raw workload labels are distinct from achieved GPU costs below.

<!-- GRAPHICS_TABLE -->

Primary **AC** results (all native sampled states AC):

| Raster target ms | Round | Mode | Raster GPU ms | Cadence ms | Block GPU span ms | Results/s | Eligibility→done mean ms | Skips/300 | Owned mean/max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7 | 0 | graphics_only | 7.023 | 16.671 | — | 0.000 | — | 0 | 0.000/0 |
| 7 | 0 | serial | 6.689 | 31.195 | 19.405 | 32.044 | 22.938 | 0 | 0.736/1 |
| 7 | 0 | pipeline | 7.722 | 20.368 | 21.432 | 32.141 | 49.226 | 102 | 1.902/2 |
| 7 | 1 | pipeline | 7.292 | 19.644 | 22.010 | 31.451 | 50.122 | 113 | 1.938/2 |
| 7 | 1 | serial | 6.712 | 31.111 | 19.416 | 32.142 | 22.810 | 0 | 0.734/1 |
| 7 | 1 | graphics_only | 6.892 | 16.670 | — | 0.000 | — | 0 | 0.000/0 |
| 14 | 0 | graphics_only | 14.003 | 16.669 | — | 0.000 | — | 0 | 0.000/0 |
| 14 | 0 | serial | 14.021 | 38.944 | 19.505 | 25.680 | 23.002 | 0 | 0.591/1 |
| 14 | 0 | pipeline | 15.980 | 29.645 | 24.265 | 24.663 | 60.475 | 79 | 1.887/2 |
| 14 | 1 | pipeline | 16.037 | 29.729 | 22.935 | 25.043 | 60.594 | 75 | 1.889/2 |
| 14 | 1 | serial | 14.009 | 38.801 | 19.501 | 25.772 | 22.943 | 0 | 0.591/1 |
| 14 | 1 | graphics_only | 14.015 | 16.667 | — | 0.000 | — | 0 | 0.000/0 |

| Target | Round | Mode | CL upload/block/read host ms | Eligibility→done p95 ms | Release→done p95 ms | CL mutex mean ms | CL upload GPU ms | CL read GPU ms | D3D producer GPU ms | D3D consumer GPU ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7 | 0 | serial | 21.180 | 26.523 | 4158.570 | 0.003 | 0.002 | 0.462 | 0.208 | 0.194 |
| 7 | 0 | pipeline | 28.485 | 67.664 | 1129.544 | 4.702 | 0.002 | 0.563 | 0.217 | 0.203 |
| 7 | 1 | pipeline | 29.134 | 69.677 | 907.489 | 4.783 | 0.002 | 0.551 | 0.210 | 0.203 |
| 7 | 1 | serial | 21.097 | 24.732 | 4142.667 | 0.003 | 0.002 | 0.433 | 0.209 | 0.195 |
| 14 | 0 | serial | 21.227 | 25.049 | 6364.243 | 0.003 | 0.002 | 0.448 | 0.207 | 0.193 |
| 14 | 0 | pipeline | 36.348 | 85.713 | 3764.623 | 4.550 | 0.002 | 0.521 | 0.210 | 0.208 |
| 14 | 1 | pipeline | 35.747 | 84.147 | 3807.294 | 3.856 | 0.002 | 0.526 | 0.210 | 0.204 |
| 14 | 1 | serial | 21.163 | 24.724 | 6327.476 | 0.003 | 0.002 | 0.446 | 0.210 | 0.197 |

| Target | Round | Mode | CL upload host ms | CL read host ms | D3D producer host ms | D3D consumer host ms | Block bind/submit/wait host ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7 | 0 | serial | 0.473 | 0.501 | 0.788 | 0.884 | 20.206 |
| 7 | 0 | pipeline | 0.616 | 0.606 | 9.905 | 5.946 | 27.264 |
| 7 | 1 | pipeline | 0.618 | 0.594 | 9.667 | 6.344 | 27.921 |
| 7 | 1 | serial | 0.464 | 0.474 | 0.764 | 0.864 | 20.159 |
| 14 | 0 | serial | 0.472 | 0.492 | 0.810 | 0.870 | 20.262 |
| 14 | 0 | pipeline | 0.613 | 0.564 | 9.777 | 9.600 | 35.171 |
| 14 | 1 | pipeline | 0.631 | 0.578 | 10.279 | 10.514 | 34.538 |
| 14 | 1 | serial | 0.473 | 0.491 | 0.805 | 0.875 | 20.199 |

The very short CL upload device events do not include all host-side work of a blocking upload. The host columns above include that cost and its waits. Transfer-command payload bytes are API accounting, not physical bus traffic. No zero-copy inference is drawn from short events.

The two-slot pipeline improves graphics cadence over serial scheduling but does **not** restore 60 Hz or raise neural-result throughput materially. At the ~14 ms load it yields 24.7–25.0 results/s, 29.6–29.7 ms raster cadence, 60.5–60.6 ms mean eligibility-to-result age and 75–79 skipped jobs/300. Serial yields 25.7–25.8 results/s and ~38.9 ms cadence with ~23 ms eligibility-to-result age. At ~7 ms, pipeline yields 31.5–32.1 results/s and 19.6–20.4 ms cadence with ~50 ms mean result age. Graphics-only controls hold ~16.67 ms cadence at both AC loads. Bounded ownership limits queue depth, but does not make the block fit the shared GPU budget.

Separately retained **battery** cohort (not the AC comparison):

| Target | Round | Mode | Raster GPU ms | Cadence ms | Results/s | Skips |
| --- | --- | --- | --- | --- | --- | --- |
| 7 | 0 | graphics_only | 10.680 | 16.652 | 0.000 | 0 |
| 7 | 0 | serial | 7.272 | 35.781 | 27.958 | 0 |
| 7 | 0 | pipeline | 8.085 | 27.093 | 29.964 | 55 |
| 7 | 1 | pipeline | 8.212 | 26.582 | 28.761 | 69 |
| 7 | 1 | serial | 7.598 | 38.941 | 25.670 | 0 |
| 7 | 1 | graphics_only | 8.889 | 16.661 | 0.000 | 0 |
| 14 | 0 | graphics_only | 15.440 | 19.788 | 0.000 | 0 |
| 14 | 0 | serial | 15.664 | 49.320 | 20.289 | 0 |
| 14 | 0 | pipeline | 16.916 | 39.286 | 22.525 | 34 |
| 14 | 1 | pipeline | 16.639 | 37.763 | 23.430 | 33 |
| 14 | 1 | serial | 15.339 | 46.388 | 21.565 | 0 |
| 14 | 1 | graphics_only | 15.655 | 19.860 | 0.000 | 0 |

Each cohort has 3,600 measured graphics frames. All 32 final exercised-slot tensors across AC and battery cohorts match independent input/output references bitwise; the separate three-job ownership smoke test also validates both slots. Frame IDs/generations and monotonic producer/consumer fence ordering pass for every completed job. Host-observed overlap counts and raw timestamps remain in each result; no cross-API synchronized device-overlap trace was captured.

<!-- /GRAPHICS_TABLE -->

Eligibility-to-result age includes producer, wait, full block and consumer.
Release-to-result age also includes accumulated pacing lateness; it is not an
unbounded worker queue. Software occupancy includes completed results awaiting
collection; it is not hardware occupancy. Event spans can include preemption.
Host overlap does not prove correlated simultaneous device execution.

Saved final inputs/results are independently checked using whole-frame window
permutation plus CPU recomputation of the first 8×8 window modified by frame tags.
Every completion checks ownership; full tensor checks are outside timing, not every
job. These are saved-feature block workloads, not enhancement of rendered images.

## Reproduction and retained evidence

<!-- REPRODUCTION -->

From the project directory (native GPU-driver access is needed):

```powershell
.\.venv\Scripts\python.exe scripts/opencl_block.py prepare
.\.venv\Scripts\python.exe scripts/opencl_block.py build
.\.venv\Scripts\python.exe scripts/opencl_block.py run --case scene --variant tiled --seconds -1 --tag fresh_validation
.\.venv\Scripts\python.exe scripts/opencl_block.py analyze --case scene --tag fresh_validation
.\.venv\Scripts\python.exe scripts/c32_compare.py --tag-prefix fresh_ac --require-ac
.\.venv\Scripts\python.exe scripts/opencl_block.py run --variant tiled --label with_pool_ring --seconds 5 --measure-only --tag fresh_pool
.\.venv\Scripts\python.exe scripts/c32_schedule.py prepare
.\.venv\Scripts\python.exe scripts/opencl_block.py build --name cl_block_worker
.\.venv\Scripts\python.exe scripts/c32_schedule.py run --tag fresh_graphics --frames 300
.\.venv\Scripts\python.exe scripts/c32_schedule.py analyze --tag fresh_graphics
.\.venv\Scripts\python.exe scripts/c32_vulkan.py
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Use fresh tags: run outputs are not overwritten. `--variant baseline` retains the
untiled PV control. Omitting `--label` measures the original repeated/ring,
block/pool scopes in reversed orders. Repeat numerical runs for `centre`,
`lower_left`, `edges_phase0`…`edges_phase3`, and `zero`.
`scripts/analyze_c32_block.py` audits the named retained cohorts;
`scripts/report_c32_block.py` regenerates this report from them. The native
capability program's build command is captured by `build_c32_capabilities.json`;
its absolute SDK invocation and no-inference scope are recorded in the capability
manifest. The Vulkan probe uses definitions pinned to Vulkan-Headers v1.4.350.
The 32 prior unit tests pass; hardware boundary/ownership checks are separate.


<!-- /REPRODUCTION -->

`NATIVE_DENSE.md`, `SECTION_GATE.md`, `FFN_FRAME_PIPELINE.md` and their baselines
are preserved. All source hashes in the previous frame-pipeline lock are unchanged.
`c32-sources-lock.json` freezes source objects, measured native binaries, compiler
commands, input/weight/lookup/reference hashes and actual loaded driver/runtime
hashes. AC and battery results are separate. No full-model execution, image quality,
NVIDIA parity, matrix-unit use or temporal/presentation acceptance is claimed.

## Next step

<!-- NEXT_STEP -->

Test **one window-tiled QK kernel**, preserving the prior, physical key order,
two F13 K16 reductions and score boundary, with softmax and retained tiled PV
unchanged. QK still takes **7.87 ms**, about 40% of the measured ~19.7 ms block,
and PV demonstrates that local window reuse can improve the actual block. Q/K
window storage is 16 KiB in F32, within the reported local limit; occupancy and
speed still require measurement. Require identical boundaries and a balanced
complete-block/graphics comparison before proceeding toward larger network
sections. Do not estimate U-Net latency by multiplying this block, or reopen
stock NPU publication without a materially cheaper path.

<!-- /NEXT_STEP -->
