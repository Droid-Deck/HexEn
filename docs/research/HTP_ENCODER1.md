# Guarded first encoder stage on HTP

**Pool0, C32 blocks1–2, and the down transition now execute as one HTP section.**
The preferred graph has 70 submitted nodes, one U16 input and two necessary U16
raw outputs. It passes the predeclared numerical and cost gates. All existing
A8-FFN/block0 weights, encodings, performance baselines, deployment/recovered-global
references and capture package remain frozen. NVIDIA work remains deferred.
Native parity, visual acceptance and temporal acceptance are still unresolved.

## Use the experimental section on an image

From the project folder, choose a fresh output directory:

```powershell
.venv\Scripts\python.exe scripts\inspect_encoder1.py "C:\images\example.png" "results\inspect-encoder-new" --size 128x128
```

The default valid image is 128x128 in the fixed 320x320 working field. The tested
rectangular alternative is `--size 320x180`. The command uses the existing
inspection/complete-network runners and fixed calibration. It saves exact resized
input, padded working RGB, deploy/recovered-first-FFN/actual-A8 controls, the new
complete-image result, fixed-scale comparisons, raw heads/RGB, graph files, actual
quantized outputs and provenance. There is no image-specific calibration, extra
sharpening, automatic contrast or per-image normalization.

The executable runs **two separate HTP graphs**, block0 then this encoder section,
with explicit host/file/driver boundaries. Raw U16 codes are passed between these
graphs only after verifying identical encodings. CPU feature preparation and the
remaining frozen network still run on the host. This is an offline inspection
route, not a resident fused prefix, zero-copy path or real-time enhancer.
Compilation occurs during this command. It is excluded from steady section
timings below, but is included in the command's recorded wall time.

On camera the fresh command reproduced the retained block0 output codes, both
encoder output buffers, final head and raw RGB **bitwise**. See
`inspection_command/`, `inspection_closure.json`, and `comparison.png` under
`results/htp_encoder1/`. The existing `inspect_enhancer.py` command is unchanged.
The inherited native worker's default graph/section labels are descriptive
defaults; per-section graph JSON hashes and tensor manifests identify the actual
executed stage, including when the new host consumes the older block0 export.

## Section contract and branches

| Boundary / operation | Adapted contract |
|---|---|
| Input | Actual retained block0 raw result, U16, shape[1,320,320,32]; its existing encoding is reused exactly |
| Pool0 | Native 2x2 average, stride2, no half additions or E4 publication; output 160x160x32 |
| Block1 | Existing C32 weights/topology, native affine A16 activations, S8 matrices, real cubic, ordinary L2/softmax attention, unshifted 8x8 windows |
| Block2 | Same adapted family; four-pixel X/Y shift, zero padding to 168x168, 441 windows, crop back to160x160 |
| Skip output | Raw block2, shape[1,160,160,32], retained for the decoder skip |
| Down branch | Native 2x2 average of raw block2, then the existing 32x64 transition matrix as S8 MatMul |
| Down output | Raw down0, shape[1,80,80,64], retained for the next encoder stage |

These are two different padding concepts: the model's RGB working field uses the
frozen reflected input preparation; the shifted attention adds computational
**zero** padding outside the 160x160 feature field. The guard below applies only
to that computational border, not the valid image rectangle or an automatic mask.

Both FFNs preserve the extracted projection weights, cubic coefficients and
residual scales. All activations in this new section are U16 affine; learned
matrices are S8 symmetric per tensor. There is no F13 accumulation, recovered
half intermediate, E4 publication, recovered physical-key reduction order or
custom recovered exponential inside the section. Q/K use native L2Norm with
epsilon 1e-8 and existing learned query temperature. QK plus the learned prior
feeds ordinary softmax, beta 1. PV/projection/residuals use native quantized
operators. Native accumulator/requantization implementation remains opaque.

Raw block1 feeds block2 using native affine quantization rather than the frozen
E4 boundary. Pooling/down also use native affine values rather than the frozen
half/E4 sequence. These are explicit numerical adaptations, not recovered parity.
The frozen downstream replay publishes raw block2 as its E4 skip, and raw down0
as its E4 next-stage input **outside** this HTP section. No CPU operation or stock
E4-emulation graph is hidden between the section's operators.

Calibration is versioned in `calibration_v1.json`/`encodings_v1.json`. Only astronaut
and coffee are used, through the unchanged simulated A8 FFN and v3 block0 tail.
Camera, Chelsea and the preselected whole SuperTuxKart night-frame proxy are
evaluation only. The layout probes retain every existing encoding and learned
weight; added geometric tensors inherit an encoding or represent fixed 0/1 values.
No calibration was tuned against evaluation images.
Requested scales and their actual Float32 submission values are retained in
`submitted_encodings.json`; signed weight scales can round at submission.

## Bounded layout experiment and zero-padding defect

The original 69-node section completed on HTP and passed the feature-error gate,
but missed the cost gate. Separate basic-profiled pieces measured pool0 at 0.138 ms,
block1 at 4.484 ms, shifted block2 at 8.325 ms and pool/down at 0.035 ms. These are
standalone diagnostic samples, not additive component times of the joined graph.
They motivated one layout probe within the same section.

The probe moved padding before the unbiased QKV projection: pad 32 FFN channels
instead of 96 QKV channels. This is equivalent in real arithmetic and reduces the
logical padded tensor from 5,419,008 to 1,806,336 U16 bytes, while projecting 10.25%
more spatial rows. A speedup was not assumed, and physical traffic was not inferred.

The unguarded probe ran faster and passed aggregate NRMSE, but failed an exact
border invariant. Its padded FFN was exactly zero, while native projected QKV
had maximum absolute 0.00404169 in the padded region, with 50% of padded components
nonzero. Normalization amplified padded Q components to about 0.249973. The
diagnostic export produced the same final codes as production. The precise
instruction-level cause is unknown; this is an observed behavior of this graph,
runtime and device, not a general statement about all QNN MatMul implementations.

That unguarded version is **rejected despite its lower latency**. The preferred
version adds one standard ElementWiseMultiply after projection with a static
geometric 0/1 border guard, before normalization. It is not the model's automatic
mask feature or a learned layer. The guarded QKV and normalized padded queries
are exactly zero in the native diagnostic. Diagnostic and production final
buffers match exactly. All original learned topology/weights and encodings remain
unchanged; the preferred graph lowering has 70 nodes.

Most importantly, the guarded version's **two production output buffers are
byte-identical to the original 69-node section on all three evaluation inputs**.
The original section also matches the separately executed pool0/block1/block2/down
pieces bitwise. This is finite tested coverage, not a universal bitwise claim for
every image or backend. Original, unguarded and repaired graphs/logs are retained
separately. No further layout search, custom DSP or new backend was pursued.

## Numerical results and complete-image replay

An independent raster-window oracle normalizes before zero padding and does not
reuse the submitted graph's packing program. It agrees with the adapted graph
interpreter to small F32 roundoff on all three saved real input fields. The
predeclared engineering gate was finite output, zero input-pack clipping and
normalized RMSE at most 0.10 for **both** outputs. This is not image acceptance.

| Evaluation input | Skip: adapted CPU → HTP NRMSE | Down: adapted CPU → HTP NRMSE |
|---|---:|---:|
| camera | 0.019895 | 0.026126 |
| chelsea | 0.017840 | 0.021624 |
| stk_night_whole | 0.019870 | 0.021061 |

Actual-versus-quantized-simulation NRMSE is 0.00104–0.00172 across these outputs.
The simulator uses dequantized F32 operators and explicit requantization; it does
not claim exact native integer accumulation. `numerical.json`, `roi_numerical.json`
and `cpu/*/validation.json` retain full-field, valid-region and padded-region
errors, representative intermediate errors, finite checks and simulated clipping.
Input pack clipping is zero; both final output endpoint fractions are zero in
these cases. Endpoint counts are distinct from observed internal prequantized
clipping, which is not available from final readback alone.

Nine complete frozen-network replays compare adapted CPU, quantized simulation
and actual section outputs on all three cases. Every replay checks the block0
adapter, block2 skip and down0 binding exactly. The guarded images reuse these
results only after both guarded boundary byte streams match the original
section; `guarded_image_reuse.json` authenticates the mapping. No new image
performance claim is made from that reuse. The new command independently checks
the live camera path from image bytes through both HTP sections to final RGB.

Final actual/guarded **unclipped RGB** PSNR, peak1, in sRGB code units:

| Input | Versus block0-only HTP control | Versus recovered-first-FFN reference | Versus adapted CPU section | Versus quantized CPU simulation |
|---|---:|---:|---:|---:|
| camera | 46.001 dB | 41.996 dB | 44.319 dB | 48.957 dB |
| chelsea | 48.321 dB | 46.072 dB | 50.286 dB | 52.171 dB |
| stk_night_whole | 50.512 dB | 37.635 dB | 51.004 dB | 50.227 dB |

These are reconstruction-agreement measurements, not restoration quality against
ground truth. Changes are nonmonotonic across adapted, simulated and actual
paths; smaller local error does not guarantee a closer final image. The baseline
and all recovered-global references remain frozen. No attention-sensitivity
intervention, payload interpretation, half-boundary remedy or expanded F13
reference coverage was repeated.

`comparison.png` displays the input, block0-only control, adapted CPU, simulation,
actual/original=guarded, and an actual-minus-simulation image. All image panels
retain identical pixel scale within each row; raw differences share 0..0.05 sRGB
code. There is no sharpening or normalization. The screenshot case is a static
compressed gallery input, not native-render or temporal validation. Frozen-runner
auxiliary pool/block1/block2 arrays are explicitly legacy computations discarded
at substituted boundaries; native internals come from separate diagnostic exports.

## Fresh matched performance and memory

The predeclared cost gate required median API completion at most 12 ms and complete
hostfed median at most 15 ms, with sampled AC throughout. Only after functional
checks passed, a fresh ABBA comparison measured original versus guarded layout.
Both convert the same input and **both required outputs** per call. Profiling is
off in steady loops; five basic device profiles follow each run. No known-failing
detailed profile was retried. No CPU image/reference work ran concurrently.

| Same section / layout | Calls | Pack median | API median | Both-output dequant median | Complete median / p95 | Device median, separate profiles | Cost gate |
|---|---:|---:|---:|---:|---:|---:|---|
| Original post-projection pad | 360 | 1.974ms | 14.248ms | 0.318ms | 16.606 / 17.434ms | 13.395ms | Fail |
| Pre-projection pad + exact-zero guard | 360 | 0.961ms | 10.828ms | 0.157ms | 12.054 / 13.739ms | 9.905ms | Pass |

Complete time is measured directly, not summed from component medians. API time
includes driver copies/execution and is not a pure device interval. Device
profiles are a separate sample set; no subtraction is used as a transfer-time
estimate. The earlier hostfed/prepacked and unguarded-layout cohorts remain
separate. Their CPU conversion costs differ from this matched cohort; distributions
are not merged or used to manufacture a speedup.

Default power policy was preserved and every sampled power row in the matched
cohort reported AC. New steady calls used one saved real camera field repeatedly;
they do not represent a changing video sequence or graphics contention. No retained
FFN/block0 performance benchmark was rerun in this iteration.

Compilation is not free: guarded finalization took 8.51–8.64 seconds versus
7.41–7.47 seconds for the original, and guarded first execution 15.3–15.6ms versus
18.8–20.3ms. Construction, compilation, first execution and warmup are excluded
from steady timings and retained in per-run metadata. Context binaries are saved,
but loading/caching them is not implemented by this inspection command.

| Compiler estimate | Original | Repaired |
|---|---:|---:|
| Spill bytes | 38,678,528 | 24,182,784 |
| Fill bytes | 42,094,592 | 26,136,576 |
| Estimated write bytes | 46,555,136 | 26,640,384 |
| Estimated read bytes | 54,204,416 | 32,860,160 |

These are compiler estimates, not measured physical DDR traffic, peak allocator
usage or instruction-level evidence. The rejected unguarded representation had
higher estimated traffic despite lower latency; logical tensor sizes alone do
not explain compiler scheduling. The precise optimized kernel choice remains
unobserved. All 70 submitted nodes validate/add/finalize/execute on QnnHtp only;
basic profiles show accelerator execution and 8 HVX threads. No CPU/GPU backend
or operator fallback is loaded.

The preferred external quantized payload is 9,011,200 bytes per call: 6,553,600 input,
1,638,400 skip and 819,200 down. No intermediate APP tensor exists in production.
Diagnostics export extra buffers separately and are excluded from timing.
A separate preferred-graph memory diagnostic measured 415.1 MiB peak working set and 415.3 MiB sampled private commit
over construction/compilation/execution. These are native host process counters,
not NPU physical memory or traffic. Its one hostfed sample is not added to the
performance distribution, and its outputs match production.

## Decision and next bounded integration

Retain the **guarded 70-node encoder section** as the preferred experimental
implementation. The original passes numerical checks but misses cost; the faster
unguarded layout violates zero-padding semantics and is rejected. The repaired
version preserves the original tested output codes and passes both gates.
All 60 unit tests pass, including shifted membership, output branches, unchanged
encodings, native exact-zero padding and output identity.

The next integration should combine the already validated block0 and this section
into one reusable HTP prefix/context. It must preserve **three** necessary outputs:
block0 raw for the later adapter, block2 raw for the decoder skip, and down0 for
the next encoder stage. Block0's output cannot simply disappear when graphs join.
Their shared U16 encoding permits a direct internal junction, but compiler/numerical
closure and actual cost must be rechecked. A compiled-context load path would also
address current per-image startup cost. This iteration does not implement that
fusion or claim zero-copy ownership, real-time latency, a full-model NPU budget,
native parity, visual usefulness or temporal acceptance.

The rest of the model still runs on the frozen CPU path. Keep the rejected
stock E4-emulation graph, custom DSP, QAT, distillation, architecture redesign and
game injection outside this work. Native captures remain deferred.

## Reproduction and evidence

`prepare_htp_encoder1.py` defines the original calibration and graph; generation
uses fixed evidence directories, so use a fresh workspace/tree when regenerating.
`run_htp_encoder1.py` executes evaluations and separate pieces.
`test_encoder1_prepad.py`, `audit_encoder1_prepad_zero.py`, and
`test_encoder1_guard.py` record the one layout probe and bounded correctness repair.
`benchmark_encoder1_layout.py guarded` is the gated matched benchmark.
`propagate_htp_encoder1.py --all` and `summarize_htp_encoder1.py` produce images and
closure evidence. The new host is `native/htp_encoder1.cpp`; it reuses the retained
QNN loader/converters without editing their source or binaries. Compile with the
same installed ARM64 llvm-mingw toolchain, C++17/O3/static, armv8.2-a+fp16, SDK
include/QNN and the existing JSON-header include directory, as recorded in the lock.

The new inspection command accepts a fresh arbitrary image/output folder and
reuses fixed graph templates. Read `invocation.json` for exact graph/input/executable
hashes and boundary data; runtime/compiler hashes are in the lock and QNN build IDs
are in native metadata. Its wall time includes controls, compilation, disk
materialization and the frozen CPU diagnostic replay, not just the timed section.

`htp-encoder1-sources-lock.json` freezes sources, compiler/runtime identities,
calibration, graph exports, raw outputs, contexts, images and protected baseline
verification. The older report/locks, A8 encodings and capture package are retained.

The final audit found one document-only exception: `HTP_BLOCK0.md` has 26 leading
ASCII spaces before its title. Removing only that prefix reproduces its recorded
hash exactly; its frozen generator independently reproduces the expected bytes.
The current document is preserved. Both versions and the diff are retained in
`baseline_report_audit/`, and the new lock records expected/current hashes. No
code, weight, encoding, timing or raw-reference discrepancy is accepted by that
exception.
The older lock also hashed its own console before its final completion line was
written. Its recorded digest exactly matches the preserved console prefix, and
the only appended bytes are that expected completion line. This audit-only
exception is separately recorded; the new lock excludes active lock consoles
from its evidence hashes to avoid self-referential invalidation. Existing files
and older locks are not rewritten.
