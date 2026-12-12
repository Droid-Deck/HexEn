# Resident FFN and two-slot frame scheduling

2026-10-25 · reconstructed 310.9.16.0 preset B · Snapdragon X2 Elite Extreme.

**The resident OpenCL FFN is implemented and validated. Keep it as the primary
execution route.** It takes about 3.4 ms of GPU time and 3.75–3.77 ms resident
elapsed time, with exact implementation agreement against its native arithmetic
reference. Its deliberate arithmetic difference from the faithful candidate
remains unaccepted for image/temporal quality.

**The bounded stock-HTP publication branch stops on cost:** finite E4 rounding
works, but full-size publication alone takes about 1.17 seconds of device time.
No contiguous NPU FFN was assembled, and no hidden activations were shuttled off
HTP mid-section. The two-slot Add pipeline demonstrates scheduling behavior,
not a useful neural-compute offload.

## Prior evidence retained

[NATIVE_DENSE.md](NATIVE_DENSE.md) and its raw measurements remain the basis for
kernel selection; no isolated kernel comparison was repeated. Its fresh FP32
WGSL/native OpenCL device times, with publications, were contraction
2.558/1.498 ms and expansion 3.115/1.579 ms (1.71×/1.97×). Those are separate
projection scopes, not a measured FFN-chain speedup or full-block latency.

[SECTION_GATE.md](SECTION_GATE.md) retains the staged Add baseline: about 3.3 ms
in its later isolated ring phase and 16.5 ms median under its heavy free-running
contention test. Those are implementation/workload measurements, not universal
handoff limits. Its stock cubic post-E4 normalized RMSE was 0.000782; publication
then happened on CPU outside timing. None of these errors establish visual
unacceptability, and the faithful candidate is not established native NVIDIA parity.

## Resident OpenCL FFN

One native ARM64 context/queue executes:

`raw input → exact half/E4 input publication → W1 → half/cubic/E4 → W2 → seed addition/half → raw + E4 outputs`

The seed is recomputed on GPU each call as `h(raw_input × ffn_scale)`, preserving
the recovered raw residual binding. W1 is [32,128], W2 [128,32], with 102,400
rows and real block-0 weights. Weights, eight raw-input buffers and intermediates
stay resident. The raw half-valued output is retained for the later attention
residual; its E4 publication is the later QKV input. No D3D12/OpenCL handoff occurs
inside this FFN.

Both GEMMs use the previously selected unmodified ggml tiled kernel, with
ascending-K unseeded FP32 accumulation. Contraction adds its half-valued seed
**after** GEMM. This differs from the seeded K16 F13 schedule and can also differ
from seeded ordinary FP32. Exact reference LUTs implement cubic/half/E4 behavior
over the half domain; strict `convert_half_rte` handles publication boundaries.
No activation or publication is omitted to obtain the timings.

Two rounds reverse repeated/ring order, with two-second warmups and five-second
measured intervals. The eight inputs are row permutations of saved real-image
features, not independent video frames. All sampled power states were AC.

| Scope / input | GPU span mean ms | Host submission/completion mean ms | Elapsed/completed ms | Host p95 ms |
| --- | ---: | ---: | ---: | ---: |
| resident / repeated | 3.402 | 3.763 | 3.767 | 4.293 |
| resident / ring | 3.401 | 3.744 | 3.748 | 4.265 |
| hostfed / repeated | 3.448 | 4.017 | 5.168 | 5.633 |
| hostfed / ring | 3.437 | 4.015 | 5.175 | 5.680 |

Resident ring GPU phase means (ms): input/seed 0.229, expansion 0.936, cubic/E4 0.656, contraction 1.252, raw/E4 output 0.326.


Resident operational work includes input conversion/publication, seed computation,
argument binding, five kernel submissions and one final completion wait. No
per-call CPU packing is needed for this resident F32 interface. Host-fed timing
additionally uploads 13,107,200 bytes of raw input and reads both raw/published
F32 outputs successively into reusable host scratch (26,214,400 bytes read).
Device event queries and full validation are after
the interval; event creation and loop bookkeeping remain in the stated host
scope. GPU event time, host completion and elapsed throughput are distinct.

One-time context/enumeration took 261.6 ms, program builds
39.8 ms, and weight/ring/work-buffer preparation
43.0 ms. These are observed setup scopes,
not a cold compiler benchmark. Python weight transpose/LUT preparation is outside
steady timing and not separately timed. Requested CL buffers total
**275,792,000 bytes**; host input ring/output storage
adds 117,964,800 bytes. The RNE diagnostic allocates another 1,535,964 bytes only
after timing. These are explicit allocations, not measured physical VRAM.

All eight complete intermediate/output planes match independent references
bitwise: published input, seed, expansion GEMM/half, hidden publication,
contraction GEMM, raw and published output. Tensor 0 is independently checked;
all eight complete tensors per plane are checked under the known permutation
(64 ring records). The preserved RNE tests plus a **255,994-case device probe**
cover all half bit patterns and neighboring FP32 values around adjacent finite
half ties: zero non-NaN bit errors and zero NaN-pattern errors. NaN payloads are
not asserted. Native conversion is measured, not assumed to use RNE.

Deliberate whole-chain deviation from the faithful candidate:

| Boundary | RMSE | Reference RMS | Normalized RMSE | Max absolute | E4 representation changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Expansion half | 3.55651e-05 | 0.145152 | 0.0002450197 | 0.0007324219 | 0.21181% |
| Hidden cubic/E4 | 0.0003638633 | 0.1330433 | 0.002734923 | 0.0625 | 0.20100% |
| FFN raw | 0.0004120855 | 0.551861 | 0.0007467197 | 0.01196289 | 0.89111% |
| FFN published | 0.003425214 | 0.5516811 | 0.006208684 | 0.25 | 0.89111% |

Implementation error is zero on these saved features; the table is arithmetic
approximation error, not backend malfunction. It includes propagation through
the new expansion→contraction chain. Fractions/RMSE do not establish image quality.

## One stock-QNN hidden publication candidate

The 106-node graph builds saturated positive-magnitude ramps for each E4 exponent
bin, scales the local delta into [0,8], applies stock Round, rescales/accumulates,
and restores sign. It uses only standard F16 Min/Max/Subtract/Multiply/Add/Abs/
Round/Sign operations. The output is E4-valued F16, directly usable by a subsequent
HTP MatMul; publication executes inside HTP, not in CPU postprocessing. These are
source graph nodes, not an inspected finalized-operation or ISA count.

On all 65,536 half bit patterns, all finite **values** match E4 RNE/saturation.
One representation changes: input -0 becomes +0. Infinities saturate correctly
to ±448. All 2,046 NaN encodings propagate NaN, whereas the reference publishes
+0; payloads are unspecified. Whole-domain absolute metrics are null because
of those exceptional mismatches. The explicit observed contract is therefore
reference E4 for nonzero finite inputs, input signed zeros normalized to +0,
±Inf→±448 and NaNs propagated. This is not strict reference parity.

The full 13,107,200-element saved stock-cubic output is also tested independently.
It matches the reference publication bitwise on that finite dataset; no finite
output is off the E4 grid. This closes this publication test, not the earlier
cubic approximation or an entire NPU FFN.

| Publication input | API mean ms | Separate HTP accelerator excluding wait mean ms |
| --- | ---: | ---: |
| All half patterns | 1.656 | 1.363 |
| Full hidden shape | 1173.314 | 1173.560 |

The full-shape steady interval completes 20 calls over about 23.5 seconds.
Profiles are 30 separate post-interval executions, not additional timed samples;
nested QNN/RPC/accelerator events are not additive. API time includes client I/O,
but the separate device cost is also about 1.17 seconds, so omitting the external
client interface is not evidence of a useful contiguous section. The original
HTP dense compute was sub-millisecond; this decomposition overwhelms it and the
measured GPU FFN. **Stop this implementation here.** No mid-FFN CPU/GPU publication
or custom Hexagon library was substituted. This does not prove every possible
stock-QNN formulation or the NPU hardware is slow.

An initial construction attempt hit duplicate tensor names (QNN 7003); names
were corrected within this same implementation. Both source versions and the
failed attempt remain retained. AC was sampled around the blocking calls; the
full-shape call imposes about 1.18-second steady sampling gaps, unlike the
independent 0.5-second monitoring used in the scheduling tests.

## Genuine two-slot scheduling

The existing offscreen textured-cube workload is retained. Each completed render
releases at most one frame-associated job, with the same saved feature/residual
payload and unique half-valued frame tags. These are representative workloads,
**not features generated by, or enhancement of, those synthetic rendered frames**.

Two independent native slot resource sets contain their own GPU buffers,
allocator/fences and QAIRT client buffers. A worker per slot handles producer,
blocking QNN and return consumer. A shared mutex serializes graphExecute; no
asynchronous QNN API support is assumed. A metadata-only mapping and request/
completion events connect the controller; they do not import accelerator data.

```mermaid
flowchart LR
    R[Render frame n completes] --> F{Owned slot free?}
    F -->|no| D[Skip enhancement n]
    F -->|yes| P[GPU producing n]
    P --> Q[NPU queued then blocking worker call]
    Q --> C[GPU consuming n plus completion fence]
    C --> A[Acquire completion event then free slot]
    R --> N[Pace and render frame n+1 independently]
```

Only free slots can be submitted. States progress free→GPU-producing→NPU-queued→
NPU-running→GPU-consuming→complete; the controller frees a slot only after
acquiring its completion event and matching frame ID/generation. Fences and
state transitions are retained. Every job includes two 6,553,600-byte outbound
F16 tensors and one equal-sized return tensor (19,660,800 bytes), GPU packing/
unpacking/publication, both readback/client copies, upload and two GPU fence
phases. Frame tags add 16 bytes of producer updates. The original staged baseline
is preserved; no zero-copy assumption is made.

Compare graphics-only (prepared slots idle), serial render→section→consumer, and
pipelined render-next/process-previous. Two balanced orders are used at each load,
600 intended 60 Hz frames per case. All measured samples in both processes are
AC. The corrected high cohort fixes 2,112 draws and measures 13.8–14.4 ms raster
GPU time. Low-cohort raster means vary 6.7–8.6 ms despite fixed work; no clocks or
temperatures are inferred. An initial nominal-high calibration settled at
11.2–11.5 ms; all six cases are retained separately and are not pooled with the
corrected high results.

Frame intervals below are render completion intervals. Lateness is
`completion - (intended release + one frame period)`. Results/s counts only consumer
completions by the last render completion, using the same window for every mode;
drained-tail counts/rates are saved separately.

| Load / order / mode | Graphics interval median / p95 / p99 ms | Completion lateness p95 ms | Results/s | Dropped jobs / peak owned |
| --- | ---: | ---: | ---: | ---: |
| ~7 / 0 / graphics_only | 16.66 / 17.92 / 18.79 | -6.28 | 0.00 | 0 / 0 |
| ~7 / 0 / serial | 16.67 / 17.61 / 19.33 | -7.81 | 59.95 | 0 / 1 |
| ~7 / 0 / pipeline | 16.67 / 17.51 / 19.27 | -6.66 | 59.95 | 0 / 1 |
| ~7 / 1 / pipeline | 16.65 / 17.59 / 18.65 | -6.52 | 59.94 | 0 / 2 |
| ~7 / 1 / serial | 16.66 / 17.39 / 18.40 | -6.97 | 59.94 | 0 / 1 |
| ~7 / 1 / graphics_only | 16.70 / 18.37 / 19.50 | -4.61 | 0.00 | 0 / 0 |
| ~14 / 0 / graphics_only | 16.61 / 18.04 / 20.39 | 1.09 | 0.00 | 0 / 0 |
| ~14 / 0 / serial | 19.12 / 20.84 / 23.75 | 1490.45 | 51.78 | 0 / 1 |
| ~14 / 0 / pipeline | 16.56 / 18.20 / 20.92 | 2.28 | 59.79 | 0 / 2 |
| ~14 / 1 / pipeline | 16.58 / 18.18 / 19.34 | 1.25 | 59.90 | 0 / 2 |
| ~14 / 1 / serial | 19.26 / 21.07 / 23.87 | 1580.73 | 51.32 | 0 / 1 |
| ~14 / 1 / graphics_only | 16.63 / 18.02 / 19.88 | 1.43 | 0.00 | 0 / 0 |

| Load / order / mode | Eligibility→consumer median / p95 / p99 ms | Queue delay p95 ms | Result age from intended release p95 ms |
| --- | ---: | ---: | ---: |
| ~7 / 0 / serial | 3.70 / 4.75 / 7.91 | 0.140 | 14.33 |
| ~7 / 0 / pipeline | 3.71 / 4.58 / 5.90 | 0.182 | 14.17 |
| ~7 / 1 / pipeline | 3.89 / 4.81 / 6.62 | 0.214 | 14.71 |
| ~7 / 1 / serial | 3.66 / 4.95 / 6.73 | 0.126 | 14.45 |
| ~14 / 0 / serial | 3.64 / 4.61 / 7.94 | 0.140 | 1510.92 |
| ~14 / 0 / pipeline | 16.51 / 17.62 / 19.15 | 0.227 | 34.84 |
| ~14 / 1 / pipeline | 16.35 / 18.12 / 19.29 | 0.246 | 34.33 |
| ~14 / 1 / serial | 3.64 / 4.63 / 8.06 | 0.137 | 1600.75 |

At the corrected high load, serial execution takes about 19.1–19.3 ms per cycle,
so it cannot keep the intended 16.67 ms cadence while rendering every frame.
Its 1.49–1.58 **seconds** of p95 lateness is accumulated pacing lag, not a
1.5-second QNN call or individual render. Pipelining keeps graphics p95 lateness
around 1–2 ms and returns Add results roughly a frame after eligibility; result
age is about 34–35 ms at p95. It trades processing latency for render independence.
Both slots suffice for these measured Add lifetimes; no third slot was added.

Pipeline QNN host-call intervals overlap later render-submit/completion intervals
in 535/600 and 548/600 high-load jobs, versus zero in serial. This is **host-observed
overlap**, not proof of exact simultaneous HTP/GPU execution. Native GPU timestamps
are correlated to QPC with per-slot D3D12 clock calibration (end-to-end calibration
residual below 0.003 ms; a consistency check, not an accuracy guarantee). HTP has no correlated absolute device timestamps here;
its opaque API interval includes more than device execution. Graphics GPU duration
is measured separately; its host bracket is not relabeled as a device interval.

Illustrative host traces for the same frame IDs, relative to actual render start
of frame 80 in each case (not averages; absolute QPC and calibrated native GPU
intervals remain in the CSV):

| Mode / frame / slot | Render submit→complete ms | Blocking QNN host interval ms | Consumer complete ms |
| --- | ---: | ---: | ---: |
| serial / 80 / 0 | 0.65→14.97 | 16.45→17.60 | 18.67 |
| serial / 81 / 1 | 19.63→35.45 | 36.97→38.12 | 39.22 |
| serial / 82 / 0 | 39.99→54.85 | 55.95→57.11 | 58.12 |
| serial / 83 / 1 | 58.85→73.23 | 74.34→75.52 | 76.51 |
| pipeline / 80 / 0 | 0.79→14.84 | 16.02→17.07 | 18.00 |
| pipeline / 81 / 1 | 17.34→31.80 | 32.83→33.93 | 34.74 |
| pipeline / 82 / 0 | 34.27→48.71 | 49.84→50.94 | 65.20 |
| pipeline / 83 / 1 | 50.36→64.86 | 66.07→67.38 | 68.73 |

Every intended frame records release/start/render completion, eligibility and
skip/slot assignment; every accepted job records actual producer start, QNN and
consumer completion, queue delay, age, fences and notification acquisition.
`correlated_jobs.csv`, `controller_events.csv`, native per-slot jobs and power logs
retain those traces. Queue occupancy never exceeds two; frame IDs/generations,
all reader/writer completion ordering and serialized QNN intervals are audited.
Timestamp resolution and metadata notifications are included instrumentation;
full-tensor readback/validation is outside the performance intervals.

A separate forced-overload test releases 180 representative jobs at 1 ms spacing
and holds completion for 25 ms: seven are accepted, 173 skipped, both slots are
reused, and every accepted job is fully validated. A second correctness test
includes actual raster work, 90 releases at 120 Hz and the same forced delay:
24 jobs are accepted, 66 skipped, with every accepted full tensor checked and
both slots reused. These are correctness tests, not device-overlap performance
measurements. Normal measured runs skip no jobs.
Full final tensors from all used slots are independently checked outside
timing (28 slot snapshots including correctness); GPU input/residual frame tags
match their IDs. Timed runs audit every ownership/fence record, not full tensor
dumps for every job. The established three HTP signed-zero changes persist;
there is zero finite value error, not strict bitwise Add parity.

This stateless test does not settle temporal history management. A real model
must define history updates and ordering under late/skipped jobs, retain each
frame's residuals and U-Net skips until their consumers finish, and prevent stale
results/history from being attached to another frame. Longer real-section or
downstream-reader lifetimes could exceed two slots; skipping should be measured
before increasing buffering. Offscreen consumer completion is not presentation
or input-to-display latency.

## Decision, provenance and reproduction

The GPU chain is a useful implemented computation with measured arithmetic error.
Its current limiting question is approximation acceptance and later full-system
interop/graphics cost, not whether the two dense kernels can be chained. The
tested NPU branch is blocked by publication implementation cost. Scheduling can
remove serial render stalls, but Add cannot establish that a large neural section
helps. A meaningful NPU hybrid comparison remains unavailable without a useful
contiguous section. Favor a few large cuts, accounting for every residual/skip;
do not return to per-operation handoffs on the strength of this placeholder.

The faithful baseline and prior artifacts remain unchanged. No full model,
capture/injection, distillation, custom Hexagon libraries, security/driver or
Windows power-setting changes were introduced. Matrix-unit use and image/temporal
acceptance remain unproven. Existing unit/RNE fixtures are preserved.

`frame-pipeline-sources-lock.json` indexes immutable source objects, per-run build
manifests, model/input/runtime hashes and the actual controller revisions. The
ggml pin is `2280f0fd163b03d4331d49e08460f66502e35854`; its normalized kernel SHA
is unchanged. Native toolchain and licenses remain pinned in
`native-toolchain-lock.json`/`NOTICE`. Execution is native ARM64 on physical Adreno
X2-90; OpenCL driver build 888.0/E031.52.05.00 and stock QAIRT 2.51.40/API 2.40
HTP_QTI_AISW/backend 6 are retained. Internal HTP precision is not established by
F16 declarations. Separate native/helper contexts and all staging allocations are
recorded; the two-slot baseline requests about 608 MB of D3D12 buffers plus host
rings/client buffers and opaque runtime allocations, not measured physical VRAM.

From this directory, use fresh tags; saved features, weights, SDK and portable
toolchain are prerequisites. Do CPU reference analysis after performance work:

```powershell
.\.venv\Scripts\python.exe scripts/ffn_pipeline.py prepare
.\.venv\Scripts\python.exe scripts/ffn_pipeline.py build --name opencl_ffn
.\.venv\Scripts\python.exe scripts/ffn_pipeline.py build --name htp_publication
.\.venv\Scripts\python.exe scripts/ffn_pipeline.py build --name frame_worker
.\.venv\Scripts\python.exe scripts/ffn_pipeline.py run_ffn --tag ffn-rerun --seconds 5
.\.venv\Scripts\python.exe scripts/ffn_pipeline.py run_publication --tag pub-half-rerun --seconds 2
.\.venv\Scripts\python.exe scripts/ffn_pipeline.py run_publication --real --tag pub-real-rerun --seconds 3
.\.venv\Scripts\python.exe scripts/frame_schedule.py correctness --tag ownership-rerun
.\.venv\Scripts\python.exe scripts/frame_schedule.py correctness --with-graphics --tag ownership-graphics-rerun
.\.venv\Scripts\python.exe scripts/frame_schedule.py run --tag frames-rerun --targets 7 --fixed-draws 1024
.\.venv\Scripts\python.exe scripts/frame_schedule.py run --tag high-rerun --targets 14 --fixed-draws 2112
.\.venv\Scripts\python.exe scripts/ffn_pipeline.py analyze_ffn --tag ffn-rerun
.\.venv\Scripts\python.exe scripts/ffn_pipeline.py analyze_publication --tag pub-half-rerun
.\.venv\Scripts\python.exe scripts/ffn_pipeline.py analyze_publication --tag pub-real-rerun
.\.venv\Scripts\python.exe scripts/frame_schedule.py analyze --tag frames-rerun
.\.venv\Scripts\python.exe scripts/frame_schedule.py analyze --tag high-rerun
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

The retained cohorts and all failed/untargeted attempts are under
`results/frame_pipeline/`; inputs/references are under `exports/frame_pipeline/`.
Reference caches assume unchanged source/input hashes; rebuild them if those
change. `analyze_frame_pipeline.py` and `report_frame_pipeline.py` regenerate the
audit/report from the retained named cohorts; change their input paths for reruns.
