# Native dense execution and alongside-graphics decision

2026-10-25 · Snapdragon X2 Elite Extreme · reconstructed 310.9.16.0 preset B.

**Pursue efficient approximate GPU execution.** Actual upstream OpenCL reduces
projection-plus-publication device time by **41.4% for contraction and 49.3% for
expansion** against fresh FP32 WGSL controls. HTP compute is promising, but API
and CPU publication costs are substantial, its extreme-range behavior fails the
modeled contract, and this light contention test shows no graphics benefit from
NPU offload. A contiguous NPU section merits only the bounded handoff/publication
gate below. Further faithful arithmetic tweaks are not the priority.

The faithful implementation is unchanged. These are separate native harnesses,
not an integrated block or enhancer. No image-quality acceptance, NVIDIA parity,
matrix-unit execution, zero-copy sharing or real-time full-model feasibility is
established. The optional guarded F13 optimization was not attempted.

## Implementations and numerical contracts

Both projections use the exact saved real-image-derived block-0 inputs, decoded
E4 weights and half-valued seeds from `exports/dot_arithmetic/`. Contraction is
`A[102400,128] W[128,32]`; expansion is `A[102400,32] W[32,128]`, seed zero.
Expansion is isolated using its saved input; this does not propagate a newly
computed expansion through contraction or measure a combined FFN.

Let `h` mean half-RNE, `P` the existing E4 publication, `C` the restored cubic
activation including its existing half boundaries, and `G` an unseeded scalar
ascending-K FP32 sum. References remain distinct:

| Path | Contraction raw result before E4 | Expansion publication |
| --- | --- | --- |
| Faithful candidate | Existing seeded K16 F13 schedule, half at group boundaries | `P(C(faithful result))` |
| Existing scalar FP32 diagnostic/WGSL | Seed initializes FP32 sum, then `h` | `P(C(h(G)))` |
| Native OpenCL | `h(G + seed)` | `P(C(h(G)))` |
| HTP interface model used for validation | `h(h(G) + seed)` | `P(C(h(G)))` |

OpenCL executes unmodified ggml `mul_mm_f16_f32_l4_lm.cl`: F16 transposed weights
`[N,K]`, F32 activations `[M,K]`, F32 sums, ascending-K `mad`, followed by a
separate strict seed/half/publication kernel. Expansion's LUT retains cubic and
E4 publication. Its 128-lane workgroup computes a 64×64 tile, BK16, TM4/TN8,
with 6,144 bytes of local memory and 32 outputs per thread. K=32/128 is supported;
N=32 uses guarded partial tiles. This is not the earlier WGSL tile adaptation.

The pinned ggml F16 Adreno dispatch selects this local-memory path for these
shapes: the narrow-row path is for 2–8 activation rows; here there are 102,400.
The image/XMEM path's size conditions exclude these cases (contraction output
width <64; expansion K<64, plus the activation image width constraint).

HTP uses **direct QAIRT ARM64 C APIs**, rank-2 F16 MatMul with both transpose
flags false, static `W[K,N]`, and an F16 Add for contraction's seed. All nodes
pass backend validation. Only `QnnHtp.dll` is loaded; there is no ORT partitioner,
QnnCpu backend or CPU fallback. Publication is an explicit native ARM64 CPU LUT
after graph execution, included in operational timing. F16 graph precision is
requested; **internal accumulator precision is unknown**. The HTP formula above
is a tested interface model, not a claim about internal instructions. Independent
packing reconstruction, asymmetric-column stress cases and complete CPU tensor
comparison validate orientation. No convolution sweep was needed.

## Measured costs

All values below are milliseconds. Fresh repeated-input ABBA controls pool raw
samples from two 5-second intervals per implementation, after 2-second warmups.
WGSL uses the unchanged FP32 diagnostic plus existing publication; native OpenCL
includes its distinct post-GEMM seed contract. Full outputs match each path's
independent reference on these features.

| Projection | WGSL projection GPU | WGSL with publication GPU | OpenCL GEMM GPU | OpenCL post GPU | OpenCL device span | WGSL / OpenCL elapsed per completed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Contraction | 2.405 | 2.558 | 1.226 | 0.272 | 1.498 | 3.426 / 1.731 |
| Expansion | 2.421 | 3.115 | 0.912 | 0.667 | 1.579 | 4.068 / 1.823 |

Operational device speedups are **1.71× / 1.97×**; elapsed speedups are
**1.98× / 2.23×**. Elapsed comparisons include Python WGSL versus native ARM64
submission overhead; they are not pure kernel speedups. The GEMM-only WGSL kernel
also handles its final half/seed, whereas native GEMM leaves those to postprocess.
No complete-block time is inferred by subtracting these isolated results.

The primary matched OpenCL/HTP cohort is suffix `_clean`: two 5-second intervals
per row below, alternated backend order, with repeated input or a preloaded ring.
The ring contains eight cyclic row permutations of the exact input and matching
seed, **not eight independent images or video frames**. All sampled power states
through warmup/measurement/end were AC, checked every 0.5 seconds and at boundaries.

| Projection / backend / input | GEMM device* | Production device* | Prepared API wait | CPU publication | Prepared elapsed | Prepared host p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Contract OpenCL repeated | 1.226 | 1.499 | 1.725 | — | 1.728 | 2.121 |
| Contract OpenCL ring | 1.227 | 1.500 | 1.720 | — | 1.723 | 2.151 |
| Contract HTP repeated | 0.280 | 0.402 | 1.818 | 0.725 | 2.543 | 2.848 |
| Contract HTP ring | 0.281 | 0.406 | 1.894 | 0.732 | 2.626 | 2.974 |
| Expand OpenCL repeated | 0.911 | 1.569 | 1.827 | — | 1.830 | 2.281 |
| Expand OpenCL ring | 0.910 | 1.564 | 1.816 | — | 1.818 | 2.286 |
| Expand HTP repeated | 0.444 | 0.443 | 1.712 | 2.875 | 4.588 | 5.408 |
| Expand HTP ring | 0.444 | 0.441 | 1.677 | 2.879 | 4.557 | 5.094 |

\* OpenCL device columns are event timestamps from timed invocations; production
is GEMM start to publication end. HTP columns are **separate 30-execution BASIC
profiles per graph/run**, `Accelerator (execute excluding wait) time`, converted
from microseconds. Production includes MatMul+Add for contraction, MatMul alone
for expansion; CPU publication is outside it. Separate profile noise explains
expansion's slightly smaller production time. These are not interchangeable with
HTP host/API wait or concurrent execution samples. Nested RPC/QNN/accelerator
events are retained and must not be summed. HTP RPC means were approximately
0.49–0.72 ms across the isolated scopes.

“Prepared” means GPU-resident buffers on OpenCL and prepacked **host client
buffers** on HTP. HTP's graphExecute includes any implicit I/O; NPU residency is
unproven. API wait excludes CPU publication. Prepared elapsed includes binding,
completion, required publication and small loop/power bookkeeping. Its p95 is
the raw invocation-host distribution; percentiles are pooled, not averaged.

| Projection / backend / input | Per-frame input work | API completion | Output work | Host-fed elapsed |
| --- | ---: | ---: | ---: | ---: |
| Contract OpenCL repeated | 1.405 | 2.145 | 0.388 | 3.939 |
| Contract OpenCL ring | 1.421 | 2.107 | 0.378 | 3.907 |
| Contract HTP repeated | 1.420 | 1.939 | 0.724 | 4.084 |
| Contract HTP ring | 1.483 | 1.942 | 0.738 | 4.164 |
| Expand OpenCL repeated | 0.304 | 2.148 | 1.651 | 4.104 |
| Expand OpenCL ring | 0.313 | 2.134 | 1.637 | 4.084 |
| Expand HTP repeated | 0.285 | 1.670 | 2.872 | 4.827 |
| Expand HTP ring | 0.296 | 1.690 | 2.869 | 4.856 |

OpenCL input work is binding plus blocking F32 activation/seed uploads; output
work is blocking F32 published-output readback. Its seed addition and publication
execute on GPU. HTP input work is native F32→F16 activation/seed packing into
reused buffers; output work is CPU F16→published-F32 LUT conversion (including
cubic for expansion). Transfers implicit in graphExecute cannot be separated.
These host-fed scopes include unavoidable work for their stated interfaces,
not D3D12 GPU→NPU→GPU interoperation. Tensor and staging buffers are reused;
timed sample/event bookkeeping can grow its host vectors and is included in elapsed costs.

Compilation/context and constant preparation stay outside timing. OpenCL event
creation is inside invocation timing; event queries/releases are batched after
the interval. WGSL queries, diagnostic intermediate outputs, full readbacks,
CPU references and tensor validation are outside measured intervals. Completed
counts and elapsed reconciliation are retained, including all raw samples.

| Setup scope, observed range across matched runs | Contract | Expansion |
| --- | ---: | ---: |
| OpenCL context/enumeration | 19.75–28.51 | 20.36–26.85 |
| OpenCL two-program build | 34.37–39.57 | 34.08–41.70 |
| OpenCL constant weight upload | 0.015–0.044 | 0.015–0.032 |
| OpenCL ring/LUT/output preparation | 48.84–197.57 | 37.43–86.11 |
| HTP backend / context creation | 4.85–6.19 / 118.76–128.72 | 4.77–6.13 / 120.32–133.64 |
| HTP production compose/static registration | 46.90–56.61 | 47.61–53.48 |
| HTP production finalize, including opaque weight packing | 131.13–157.00 | 109.37–120.81 |

One-off Python weight transpose/packing **and file writing** took 14.07/9.93 ms;
this is not a pure packing timer. Native input load/preparation took roughly
123–151 ms. Diagnostic HTP graph composition/finalization is separately retained
and excluded from production measurements. Backend-internal constant packing is
not separately observable.

Explicit OpenCL buffers total 563,879,936 / 681,844,736 bytes for contraction /
expansion, including ring, LUT, raw/published outputs and an unused-in-timing
diagnostic output. This is requested buffer allocation, **not physical VRAM**.
For contraction HTP explicitly retains 524,288,000 bytes F32 host ring,
262,144,000 bytes packed-half ring, and 26,476,544 bytes outputs/LUT. Backend
device allocation is unknown; all allocation fields are saved in metadata.

## Numerical results and failure domain

Every completed saved-feature run matches its modeled native raw and published
reference exactly: RMSE/max/change fraction zero, including fresh controls.
Native-reference raw/published RMS is 0.551937/0.551752 for OpenCL contraction,
0.551937/0.551756 for HTP contraction, and 0.145152/0.133043 for both expansions.
Diagnostic GEMM, observed post-seed composition and observed publication are
checked separately. Every ring output element is compared bitwise to the known
row permutation of tensor 0 outside timing; tensor 0 is independently validated.
Earlier contraction runs retain every full ring tensor; later runs retain tensor
0 plus compact native comparison records for the remaining complete tensors.
This covers full tensors, not sampled elements.

Deliberate deviation from the faithful **candidate**, on identical saved inputs:

| Projection / backend / boundary | RMSE | Reference RMS | Normalized RMSE | Max absolute | E4 change fraction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Contract OpenCL raw | 0.000328326 | 0.551861 | 0.000594944 | 0.00585938 | 0.53018% |
| Contract OpenCL published | 0.00317031 | 0.551681 | 0.00574664 | 0.25 | 0.53018% |
| Contract HTP raw | 0.000341142 | 0.551861 | 0.000618166 | 0.00585938 | 0.58612% |
| Contract HTP published | 0.00329091 | 0.551681 | 0.00596525 | 0.25 | 0.58612% |
| Expand both raw | 0.0000355651 | 0.145152 | 0.000245020 | 0.000732422 | 0.21181% |
| Expand both cubic/E4 published | 0.000363863 | 0.133043 | 0.00273492 | 0.0625 | 0.20100% |

Raw E4 change fractions encode the raw values directly; expansion's subsequent
cubic changes that fraction. Raw half/bitwise fractions and full metrics remain
in the analysis JSONs. These fractions do not measure image acceptability.

Against the existing seeded scalar FP32 diagnostic, OpenCL contraction and both
expansions have zero error on these features. HTP contraction differs:

| Boundary | RMSE | Reference RMS | Normalized RMSE | Max absolute | E4 changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw | 0.000162044 | 0.551937 | 0.000293591 | 0.001953125 | 0.19760% |
| Published | 0.00178841 | 0.551752 | 0.00324133 | 0.125 | 0.19760% |

Post-GEMM residual placement is an **additional approximation**, despite OpenCL's
match on saved features. A separate 64-row test uses products
`448×448 + (-448)×448` and seed `±2^-9`: seeded FP32 loses the seed and returns
zero, while both native paths return `±0.001953125`, before and after publication
(100% E4 changes). Both match their post-seed references. Zero reference RMS makes
normalized error uninformative here; absolute error is the relevant value.

The separate 64×128 by 128×32 stress set covers zero/subnormal seeds, cancellation,
half ties, E4 ties, small products, positive/negative range and asymmetric weights.
OpenCL has zero native-reference nonfinite-pattern mismatches and zero published
error on this finite-input set; this does not promise arbitrary NaN/Inf behavior
under fast-math. HTP passes the non-overflow cases but **fails range behavior**:
120/2,048 raw nonfinite-pattern mismatches (112 positive-range, 8 negative-range).
Published RMSE is **108.4435**, reference RMS **211.8330**, normalized RMSE
**0.511929**, max **448**, with **5.859375%** E4 changes against the interface
model. Observed post-seed composition also disagrees in 104 nonfinite patterns.
The failure's internal cause is unresolved; F16 tensor declarations cannot
establish accumulator precision or compiler overflow semantics.

The first analysis incorrectly emphasized zero error on mutually finite values.
Reporting now returns null whole-tensor RMSE/max when nonfinite values occur,
with separate finite-subset statistics and explicit nonfinite-pattern counts.
That retained failure limits the validated HTP domain to the tested features and
successful finite stress cases; it is not a general floating-point parity pass.
All 31 unit tests pass, including the nonfinite-reporting regression check.

## Alongside-graphics contention

The already installed rendercanvas textured-cube workload was reused: offscreen
1920×1080, 64 identical indexed draws, fixed transform, paced at 60 Hz. Each case
measures 600 frames, with graphics-only/GPU/HTP followed by the reverse order.
GPU/HTP run the prepared repeated contraction concurrently. QPC alignment counts
only complete inference invocations within the graphics interval. Both processes'
sampled power logs confirm AC. Output pixels and complete inference publications
are validated after timing.

| Condition / repeat | Completion interval median / p95 / p99 ms | Inference/s | Inference host median / p95 / p99 ms |
| --- | ---: | ---: | ---: |
| Graphics only / 0 | 16.581 / 18.851 / 47.430 | — | — |
| GPU / 0 | 16.624 / 18.147 / 18.695 | 574.45 | 1.671 / 2.077 / 3.142 |
| HTP / 0 | 16.642 / 17.591 / 46.439 | 385.54 | 2.529 / 2.871 / 3.577 |
| HTP / 1 | 16.635 / 17.614 / 46.007 | 382.63 | 2.537 / 2.935 / 4.139 |
| GPU / 1 | 16.671 / 18.153 / 18.878 | 571.06 | 1.682 / 2.100 / 3.284 |
| Graphics only / 1 | 16.568 / 18.995 / 48.305 | — | — |

NPU offload showed **no graphics advantage** here. Concurrent GPU compute reduced
the light raster workload's completion tails and average GPU render time
(roughly 1.5 ms alone versus 0.44 ms with GPU compute); HTP was roughly 1.4 ms.
This may reflect unmeasured clock/driver/power behavior, but no causal explanation
is established. This small synthetic raster task is not a GPU-bound game and
cannot rank integrated enhancer designs. Frame completion intervals are paced
host observations, not presentation or input-to-display latency. Separate encode/
completion, render timestamps, deadline misses and inference distributions are
retained in `contention/summary.json`; raw per-frame graphics traces were not
saved. No concurrent HTP device-only timing is inferred from later profiles.

## Bounded NPU follow-up and boundary inventory

If NPU work continues, test a **whole FFN section**, with expansion, cubic/E4
hidden publication, contraction and residual kept together. Current separate
projections require CPU publication between them and do not implement that
section. Efficient, numerically validated cubic/E4 publication using stock HTP
operations is a prerequisite; no custom Hexagon library is proposed.

| Boundary / retained value | Shape / representation | Bytes |
| --- | --- | ---: |
| GPU→HTP published input | 320×320×32, E4-valued F16 | 6,553,600 |
| GPU→HTP residual seed `h(raw_lift × ffn_scale)` | 320×320×32, F16 | 6,553,600 |
| HTP→GPU raw contraction result | 320×320×32, F16 | 6,553,600 |
| Internal expansion/hidden | 320×320×128, retained in section | no external crossing |
| Constant expansion + contraction weights | F16, 4,096 elements each | 16,384 total, once |

The GPU retains the original raw skip and computes the listed seed. The returning
raw half result serves the attention residual and its E4-published QKV input;
do not create a second outbound published tensor. The minimum tensor payload is
**19,660,800 bytes per round trip** (13,107,200 inbound, 6,553,600 outbound), before
staging/conversion traffic. This inventory includes the FFN residual; attention
and pooling stay outside the candidate section.

The next transfer-floor experiment should preallocate an eight-input ring and:

1. Produce both boundary tensors in D3D12; pack F32 half-valued storage to F16,
   recording conversion GPU time separately.
2. Copy to readback buffers, signal a D3D12 fence, and record CPU fence wait plus
   staging copies into preallocated QAIRT client buffers. Do not assume external
   memory extensions establish import compatibility or zero-copy behavior.
3. Execute one simple F16 Add consuming both inputs, with CPU fallback absent;
   separate HTP profile from graphExecute and record any client-buffer copies.
4. Upload the F16 output, signal/wait for completion, and unpack to raw/published
   GPU consumers. Read a complete checksum/output after timing to prove use.
5. Compare against GPU-only Add and identical CPU staging without NPU. Count all
   copies, layout changes and synchronization, use AC/ABBA, and repeat alongside
   a representative GPU-bound graphics scene. Report frame tails and inference
   deadlines together, not just aggregate device milliseconds.

This is a concrete proposed gate, **not an implemented interoperability path**.
The Add test measures a handoff floor, not FFN correctness. Only if that floor
and stock publication fit a stated enhancer deadline and preserve graphics
capacity should the contiguous FFN be implemented. The light cube result and
isolated HTP compute alone do not justify a hybrid deployment.

## Provenance, failures and reproduction

`native-sources-lock.json`, `native-toolchain-lock.json` and per-run `result.json`
retain source hashes, executable hashes and build commands. The llama.cpp pin is
`2280f0fd163b03d4331d49e08460f66502e35854`; LF-normalized kernel SHA-256 is
`ec387d4f1fe08594999408aaf7d6436f7467a216a531f9222c86d44441964b83`.
Its local bytes normalize identically to the pinned Git blob. The existing
upstream index anomaly was left untouched. MIT, Apache-2.0 header and BSD cube
notices are under `licenses/`; model/SDK/toolchain binaries remain local-only.
The final native sources are frozen under `results/native_dense/final_sources/`.
Earlier contraction builds retain their executable and source hashes; their
exact old harness source snapshots were not retained. The final harness adds
expansion and compact validation; its contraction is also measured in the fresh
WGSL comparison and contention runs.

Both executables are ARM64 PE `0xaa64`, running natively (`IsWow64Process2`
process-machine 0, native-machine `0xaa64`). Portable LLVM-MinGW 20261020 uses
Clang 23.1.4 with `-std=c++17 -O3 -static -march=armv8.2-a+fp16` and
`-D_WIN32_WINNT=0x0A00`. OpenCL GEMM options match upstream:
`-cl-std=CL3.0 -cl-mad-enable -cl-unsafe-math-optimizations -cl-finite-math-only
-cl-fast-relaxed-math`; publication is a separate strict `-cl-std=CL1.2` program.
OpenCL-Headers pin: `82f60316cc142e7b21dc1d8983b26de18858fbd9`.

The native Qualcomm **Adreno X2-90** device exposes OpenCL 3.0 and `cl_khr_fp16`,
driver `OpenCL 3.0 QUALCOMM build: 888.0 Compiler E031.52.05.00`; the installed
System32 OpenCL loader is hash-recorded. Selection explicitly excludes Microsoft's
D3D12 compatibility device. HTP is `HTP_QTI_AISW`, backend ID 6, API 2.40,
build `v2.51.40.260930230134`, stock QAIRT 2.51.40. No internal matrix-unit claim
is supported by these profiles; an “8 HVX threads” event does not establish HMX.
SDK default performance policy and Windows power settings were left unchanged.

Initial OpenCL attempts selected the compatibility device or loaded a vendor DLL
without standard API exports; exact failures are retained. Initial HTP jobs
completed measurement/validation but failed optional DETAILED profiling with
graphExecute 6006. Their late-save power logs were lost, so they are excluded
from the confirmed-AC cohort. Matched GPU and HTP jobs were both repeated as
`_clean`; power is now saved before profiling. DETAILED profiling was not retried.
No finalized HTP operation dump or ISA evidence is available. Failed attempts
are preserved rather than counted as successful timings.

Run from this directory in PowerShell; accelerator access must be available.
The portable setup does not install or change system components. Existing saved
feature files and the configured QAIRT SDK are prerequisites. Use fresh tags to
preserve results:

```powershell
.\.venv\Scripts\python.exe scripts/setup_native_toolchain.py
.\.venv\Scripts\python.exe scripts/native_dense.py build
.\.venv\Scripts\python.exe scripts/native_dense.py prepare --kind contract
.\.venv\Scripts\python.exe scripts/native_dense.py paired --kind contract --seconds 5 --tag rerun
.\.venv\Scripts\python.exe scripts/native_dense.py prepare --kind expand
.\.venv\Scripts\python.exe scripts/native_dense.py paired --kind expand --seconds 5 --tag rerun
.\.venv\Scripts\python.exe scripts/native_wgsl_control.py --tag rerun
foreach ($case in @('stress','seed')) {
  .\.venv\Scripts\python.exe scripts/native_dense.py prepare --kind $case
  foreach ($backend in @('opencl','htp')) {
    .\.venv\Scripts\python.exe scripts/native_dense.py run --kind $case --backend $backend --scope validation --tag rerun
  }
}
foreach ($case in @('contract','expand','stress','seed')) {
  .\.venv\Scripts\python.exe scripts/analyze_native_dense.py --kind $case
}
.\.venv\Scripts\python.exe scripts/summarize_native_dense.py --tag rerun --wgsl-tag rerun
.\.venv\Scripts\python.exe scripts/graphics_contention.py --out results/native_dense/contention-rerun
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Do CPU reference analysis after accelerator timing, not concurrently. References
are cached beside input exports; remove/rebuild the cache if tensors/contracts
change. Preparation records file hashes. Fresh WGSL controls refuse existing
output tags. The summary script defaults to the retained `clean` cohort and
original WGSL control; use both tag options for fresh comparisons. Raw timing CSVs, full tensor
0 outputs, complete ring checks, profiles, power logs and errors are under
`results/native_dense/`. `summary.json` pools raw timing distributions;
`{contract,expand,stress,seed}_analysis.json` retain the complete error metrics.

The subsequent [SECTION_GATE.md](SECTION_GATE.md) implements the proposed staged
Add handoff at these boundary sizes, checks stock HTP cubic arithmetic, and adds
bundled raster contention near a frame budget. That report retains the signed-zero
and cubic failures; it does not implement a complete FFN or revise these historical
projection measurements.
