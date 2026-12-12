# Contiguous-section handoff and publication gate

2026-10-25 · 310.9.16.0 preset B · Snapdragon X2 Elite Extreme.

**Keep efficient approximate GPU execution as the primary route. Do not assemble
an HTP FFN section yet.** The staged handoff works with zero Add value
error (three HTP signed-zero changes), but carries substantial transfer/synchronization cost. The tested stock
HTP cubic graph changes the restored numerical contract, including on full saved
features. The graphics probes below do not demonstrate an NPU frame-time benefit
for this small Add workload. They cannot rule out a benefit from offloading a
larger, correctly implemented section.

This follows [NATIVE_DENSE.md](NATIVE_DENSE.md). The faithful baseline is unchanged.
No full FFN, full network, game integration or image-quality acceptance is claimed.

## Implemented boundary and controls

Both inputs contain 3,276,800 elements (320×320×32): the saved E4-valued FFN
expansion input and its matching half-valued residual seed. D3D12 begins with
these exact values resident in F32 containers. The producer packs both to F16;
each is 6,553,600 bytes. The returned raw F16 result is another 6,553,600 bytes:
**19,660,800 bytes of boundary payload per staged call**. Inputs are precomputed
boundary values; this test does not run the preceding stages or derive the seed
again. The candidate FFN inventory retains its raw skip on GPU; that skip is not
consumed or allocated by this Add placeholder. No second published output crosses back; a GPU consumer unpacks the raw
result and applies the existing exact E4 LUT.

Three native ARM64 controls use the same values and output contract
`raw = half_RNE(a+b); published = E4(raw)`:

- **GPU only:** one resident D3D12 Add/half/publication dispatch.
- **CPU staged:** GPU pack → readback → CPU copies → native CPU Add → upload →
  GPU raw/publication consumer.
- **HTP staged:** the identical staging path, with direct QAIRT F16 Add replacing
  CPU Add. Only QnnHtp.dll is loaded; CPU staging is explicit work, not fallback.

The staged path records two direct-queue submission/fence-completion phases per
call: outbound pack/readback and inbound upload/consumer. Readbacks and uploads
are persistently mapped; tensor/client buffers and timestamp storage are reused.
The QAIRT client buffers are ordinary host buffers. Implicit backend I/O stays
inside graphExecute; shared physical memory does not establish zero-copy.

This is a measured **staged implementation**, not a universal lower bound on
interoperability. Copies, explicit RNE packing and instrumentation could be
optimized; external-memory import has not been implemented. The Add is a section
placeholder consuming both inputs, not an FFN computation.

## Isolated execution

Two-second warmups precede each five-second measured interval. Each repeated/ring
cohort runs GPU/CPU/HTP followed by HTP/CPU/GPU. The preloaded ring contains eight
row permutations of the same saved features and seeds, not independent frames.
All sampled warmup/measurement/end power states are AC (0.5-second polling).

There is large run-to-run variation despite AC. The table preserves each order;
do not interpret pooled repeated-versus-ring differences as a cache/input effect.
Clocks, temperatures and the cause of the variation were not measured.

| Control / input | Forward elapsed/call ms | Reverse elapsed/call ms | Pooled host p95 ms |
| --- | ---: | ---: | ---: |
| gpu_only / repeated | 3.118 | 0.911 | 7.315 |
| gpu_only / ring | 1.807 | 0.573 | 2.883 |
| cpu_staged / repeated | 11.303 | 4.931 | 17.902 |
| cpu_staged / ring | 3.912 | 2.299 | 7.715 |
| htp_staged / repeated | 13.713 | 7.777 | 20.367 |
| htp_staged / ring | 3.324 | 3.282 | 3.932 |

The ring phase provides the following breakdown (pooled means, ms). GPU columns
are device timestamps; API/fence columns include host and scheduling time and
must not be added to the GPU columns. Host encoding and loop bookkeeping account
for the remaining small difference in elapsed/call.

| Control | Pack/Add GPU | Readback copy GPU | Upload copy GPU | Consumer GPU | Host client + upload copies | CPU Add / HTP API | Outbound / return submit+fence | Elapsed/call |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gpu_only | 0.545 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.857 / 0.000 | 0.870 |
| cpu_staged | 0.360 | 0.268 | 0.125 | 0.399 | 0.582 | 0.288 | 0.837 / 1.138 | 2.896 |
| htp_staged | 0.341 | 0.302 | 0.147 | 0.493 | 0.524 | 0.985 | 0.752 / 1.006 | 3.303 |

Separate, post-measurement HTP BASIC profiling reports **0.213 ms accelerator
execution excluding wait**, 0.497 ms RPC and 1.087 ms QNN execute for the Add.
These nested events are not additive and are not concurrent graphics timings.
The device Add excludes publication; compare operational paths, not that number
against the GPU's Add-plus-publication timestamp.

Every complete raw/published tensor has zero absolute/RMSE error against the
independent CPU reference. GPU and CPU controls are bitwise equal. **HTP converts
three `-0 + -0` results to `+0`**, before and after publication: 3/3,276,800
representations (0.00009155%) change. Strict HTP Add bitwise parity therefore
fails; the timing is retained as a clearly labeled numerical approximation. All
ring tensors are compared bitwise to their own tensor-0 permutation, and every packed
input element is checked against the saved half values outside timing. There
are 12 accepted isolated cases and 27,541 completed measured calls.

Compilation/context creation, loading, allocations and validation are excluded
from steady timing. Timestamp resolution commands are inside submission timing;
CPU query reads are outside the interval. Native setup for the retained suite:
D3D12 context 55 ms, shaders/pipelines 35 ms, input load/preload 186 ms, HTP
backend/context 177 ms and graph finalization 41 ms. Requested persistent D3D12
buffers total 304,127,744 bytes, plus the timestamp heap's opaque storage;
the F32 host ring is 209,715,200 bytes and QAIRT client buffers 19,660,800 bytes.
These are explicit allocations, not measured physical VRAM or NPU allocation.

## Alongside graphics

The existing BSD rendercanvas textured cube now uses a pre-recorded draw bundle,
so more raster work does not require thousands of Python calls per frame. Both
loads render offscreen at 1920×1080, paced at 60 Hz; each case records 600 frames.
The two cohorts target roughly 7 ms and 14 ms of GPU raster work. They are
synthetic loads, not games. Every raw frame record and timestamp is retained.

Cases run graphics/GPU/CPU/HTP and then reverse order. Native inference intervals
cover the entire graphics window; QPC alignment selects only complete calls in
that window. AC is sampled in both processes. Outputs are validated after timing.
Inference below means **Add plus its handoff/publication**, not enhancement.

### 1,024 draws per frame; calibration 7.01 ms GPU

| Condition / order | Frame interval median / p95 / p99 ms | Deadline misses | Calls/s | Call host median / p95 / p99 ms |
| --- | ---: | ---: | ---: | ---: |
| graphics_only / 0 | 16.643 / 18.045 / 19.465 | 0.3% | — | — |
| gpu_only / 0 | 16.666 / 17.606 / 18.138 | 0.0% | 1057.7 | 0.506 / 7.093 / 7.546 |
| cpu_staged / 0 | 16.669 / 17.733 / 20.031 | 0.0% | 269.2 | 2.232 / 8.925 / 9.681 |
| htp_staged / 0 | 16.671 / 17.740 / 19.532 | 0.0% | 204.3 | 3.115 / 9.856 / 10.452 |
| htp_staged / 1 | 16.681 / 17.906 / 18.871 | 0.0% | 203.6 | 3.118 / 9.977 / 10.565 |
| cpu_staged / 1 | 16.684 / 18.065 / 20.357 | 0.2% | 270.3 | 2.223 / 9.041 / 9.486 |
| gpu_only / 1 | 16.637 / 18.024 / 18.866 | 0.0% | 1135.2 | 0.483 / 7.007 / 7.632 |
| graphics_only / 1 | 16.658 / 18.036 / 18.995 | 0.0% | — | — |
### 2,112 draws per frame; calibration 13.94 ms GPU

| Condition / order | Frame interval median / p95 / p99 ms | Deadline misses | Calls/s | Call host median / p95 / p99 ms |
| --- | ---: | ---: | ---: | ---: |
| graphics_only / 0 | 16.629 / 17.927 / 20.522 | 11.8% | — | — |
| gpu_only / 0 | 16.661 / 18.116 / 18.823 | 10.7% | 281.6 | 0.599 / 14.488 / 15.052 |
| cpu_staged / 0 | 16.573 / 18.445 / 19.562 | 13.2% | 83.0 | 15.174 / 22.572 / 24.017 |
| htp_staged / 0 | 16.595 / 18.506 / 20.066 | 18.0% | 61.5 | 16.506 / 23.715 / 30.201 |
| htp_staged / 1 | 16.630 / 18.306 / 19.704 | 15.5% | 61.5 | 16.532 / 23.609 / 29.818 |
| cpu_staged / 1 | 16.597 / 18.361 / 20.522 | 52.8% | 73.0 | 15.590 / 23.301 / 30.964 |
| gpu_only / 1 | 16.697 / 18.019 / 18.945 | 67.5% | 232.9 | 0.673 / 14.886 / 15.673 |
| graphics_only / 1 | 16.568 / 18.164 / 19.192 | 12.8% | — | — |

These are paced host completion intervals, not present/input-to-display latency.
At the near-budget load, staged HTP host median rises to **16.51–16.53 ms**,
with p95 **23.61–23.72 ms**, for Add and handoff alone. The resident GPU Add has
median **0.60–0.67 ms** and p95 **14.49–14.89 ms**. Queue scheduling and waits
therefore matter far more than isolated HTP Add execution in this setup.

Deadline misses use completion against the original 60 Hz schedule, and include
accumulated pacing lag; interval percentiles alone hide this. Near-budget GPU-only
misses vary from 10.7% to 67.5%, versus 18.0% to 15.5% for HTP. This order-dependent
result is retained: neither a stable graphics advantage nor stable deadline
behavior is established. Render GPU time is about 13.7–14.5 ms in this cohort.
Two order repetitions do not establish a statistical frame-time advantage. The
staged Add also uses more GPU packing/copy/consumer work than the resident GPU
Add, so it cannot predict the resource balance of a larger FFN offload. No game
capture, injection, driver/power-setting change or graphics/NPU shared-buffer
import was used.

## Stock HTP cubic gate

The tested graph uses stock Min/Max, Abs, Multiply and Add nodes with F16 tensors
to express the restored polynomial. Its outputs are compared with the existing
fused-affine/half reference. F16 dtype and requested graph precision do not prove
the required internal rounding or fusion behavior. It also differs from the
simple model that rounds after every separate Multiply/Add; the exact lowering
cause remains unproven.

First, all 65,536 half bit patterns are executed. On the 34,818 finite inputs in
[-4,4], raw max error is 0.0078125 and RMSE 0.000417263; after exact reference E4
publication max error is 0.5, RMSE 0.00381330, with 132 changed representations.
Across the complete half range there is one nonfinite-pattern mismatch; whole
raw RMSE/max are null rather than hiding that mismatch in finite-only metrics.

Second, the graph executes the complete **13,107,200-element saved real-image
expansion output** in its actual [102400,128] shape. This isolates cubic error on
identical inputs; the source expansion itself uses the earlier FP32 approximation.

| Saved-feature boundary | RMSE | Reference RMS | Normalized RMSE | Max absolute | Changed representations |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw cubic | 2.2109691e-05 | 0.13311958 | 0.00016608895 | 0.00048828125 | 2.882324% |
| After exact E4 | 0.00010402869 | 0.13304269 | 0.00078191961 | 0.03125 | 0.014526% |

The post-publication difference is 1,904 of 13,107,200 values. Publication here is
the exact CPU reference applied **outside timing** to the HTP result; E4 has not
been implemented inside HTP. The cubic graph therefore fails the restored
contract, and an all-HTP hidden publication is still missing. This is evidence
against this candidate, not proof that stock HTP can never express the function,
or that the observed difference is visually unacceptable.
These cubic jobs are correctness checks, not matched sustained performance runs.

The initial GPU smoke control also failed: its shader-model-5 f32tof16 conversion
matched round-toward-zero on this device (32.884% raw differences versus RNE).
It is excluded from performance conclusions. Explicit integer half-RNE fixes the
control; accepted GPU controls have zero raw and published bit differences. The failed data and
its source, verified against its original recorded hash, are retained.

## Decision and reproduction

The next useful GPU experiment is one **resident OpenCL FFN chain**: expansion,
exact cubic/E4 publication, contraction with documented post-GEMM seed placement,
and raw/published outputs in one context. Compare full tensors and propagated
arithmetic errors against the faithful candidate. This tests useful chained work
without inserting D3D12/OpenCL handoffs into a block. An enhancer will still need
later interoperability and full-model image/temporal validation.

Do not silently replace the restored cubic with this stock HTP candidate or
begin a complete hybrid block. HTP remains conditional on a validated publication
contract and a larger-section benefit that exceeds its boundary costs alongside
representative graphics. No HMX/matrix-unit or universal performance-limit claim
follows from these API profiles. Thirty-two unit tests pass, including a signed-zero
regression proving that zero RMSE is insufficient for bitwise parity. Hardware boundary
checks and the deliberately rejected cubic candidate are separate evidence.

Sources, immutable source objects, per-run build manifests and hashes are indexed
in `section-gate-sources-lock.json`. The project-local LLVM-MinGW/toolchain pin
is unchanged. Native D3D12 uses cs_5_1 with optimization level 3 and IEEE strict
flags; direct QAIRT is stock 2.51.40, API 2.40, HTP_QTI_AISW/backend ID 6, on the
physical Adreno X2-90 system. SDK default votes and Windows power policy are
unchanged. No custom Hexagon libraries are used. Existing license notices apply.

From this directory, use fresh tags/output paths. Existing saved feature files,
the local native toolchain and QAIRT SDK are prerequisites:

```powershell
.\.venv\Scripts\python.exe scripts/section_gate.py prepare
.\.venv\Scripts\python.exe scripts/section_gate.py build
.\.venv\Scripts\python.exe scripts/section_gate.py publication --tag cubic-rerun
.\.venv\Scripts\python.exe scripts/section_gate.py publication --real --tag cubic-real-rerun
.\.venv\Scripts\python.exe scripts/section_gate.py handoff --seconds 5 --tag staged-rerun
foreach ($tag in @('cubic-rerun','cubic-real-rerun','staged-rerun')) {
  .\.venv\Scripts\python.exe scripts/section_gate.py analyze --tag $tag
}
.\.venv\Scripts\python.exe scripts/section_contention.py --out results/section_gate/contention-rerun
.\.venv\Scripts\python.exe scripts/section_contention.py --target-gpu-ms 14 --out results/section_gate/contention-heavy-rerun
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Do not run CPU reference analysis concurrently with performance intervals.
`scripts/report_section_gate.py` regenerates this report from the retained named
cohorts; edit its input paths for new tags. Raw samples, full tensor-0 outputs,
complete ring comparisons, power, profiles, failed controls and graphics traces
are under `results/section_gate/`; prepared tensors are under `exports/section_gate/`.

The subsequent [FFN_FRAME_PIPELINE.md](FFN_FRAME_PIPELINE.md) completes the resident
OpenCL FFN, measures a stock-QNN hidden publication implementation, and implements
the genuine two-slot frame scheduling experiment. It supersedes the next-step
recommendation here while preserving these historical handoff measurements.
