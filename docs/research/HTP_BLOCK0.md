                          # Complete-image inspection and contiguous HTP block0

The complete adapted block0 now executes as **one 33-node HTP graph**, with one
U8 input, one U16 raw output, and no intermediate host boundary or CPU fallback.
It is a functional engineering candidate, **not quality-accepted or native-parity
validated**. The fast NHWC A8 FFN, its encodings/performance baseline, deployment
reference, recovered-global reference and capture package remain unchanged.
No NVIDIA connection, DLL execution, installation change or capture-tool extension
occurred. Eight attention payloads remain unresolved; the rejected half-boundary
remedy and frozen F13 coverage were not revisited.

## Single image-inspection command

From this project folder:

```powershell
.venv\Scripts\python.exe scripts\inspect_enhancer.py "C:\images\example.png" "results\inspect-example" --size 128x128
```

Choose a fresh output folder. This command invokes the existing audited_image
runner three times; it does not introduce another network implementation. It
produces exact resized valid RGB, the padded working RGB, deployment output,
recovered-first-FFN output, actual retained A8-FFN output, raw heads/unclipped RGB,
fixed-scale differences, all runner artifacts and provenance. It requires local
HTP driver access for the actual A8 variant. It does not use a quantization
simulation as a substitute for that output.

The default valid image is 128x128; the working field is 320x320. `--size 320x180`
provides the tested rectangular alternative. Inputs are explicitly Lanczos-resized
LDR RGB proxies, with the frozen reflection/noise/feature preparation. There is
no automatic crop, enhancement or aspect-ratio correction. The command rejects
geometries requiring a working field other than320x320 before running the variants.
Inspect `exact_model_input.png`, `padded_working_rgb.png`, `comparison.png`, and
`inspection.json`. The actual feature input is also retained by each frozen runner.
These are reset-only frames, with seed 3108 and masks/UI correction disabled.

Variant scope remains explicit: deployment uses frozen BLAS/half/E4 arithmetic;
recovered replaces only the first FFN; A8 uses the actual retained native FFN,
then the frozen downstream E4 interface/network. The recovered-global diagnostic
path remains separately frozen and is not silently substituted into these images.

The fresh command test on camera reproduced **all three retained heads and raw
RGB arrays bitwise**. The existing two photographs and five game cases appear in
`results/htp_block0/contact/contact_sheet.png`. Input and output use the same
native pixel scale within every row; photographs are not enlarged to fill a cell.
There is no extra sharpening, contrast adjustment or per-image normalization.
Per-case exports include raw differences at a common0.05 sRGB-code scale.
Game sources are static compressed gallery screenshots/crops, not lossless native
render buffers or temporal validation. Reconstruction agreement and visual
usefulness are separate; there is no ground-truth enhancement score here.

## Complete-network CPU execution inventory

Three complete deployment runs used the same supported geometry. The first and
two repeated runs below include all 31 blocks, saved stage diagnostics, statistics
and file IO. Python imports after script entry took 0.115 s; interpreter
process creation is not included in that number. There is no CPU graph compilation.
Weights are validated/decoded as the frozen runner specifies in every run.
The CPU Python/NumPy binaries are x64 on ARM64 Windows, with four BLAS threads;
the accelerator host is separately native ARM64. These timings describe this
reference implementation, **not optimized ARM64 CPU or NPU performance estimates**.

| Phase, seconds | First | Repeated1 | Repeated2 |
|---|---:|---:|---:|
| Input preparation / loading | 1.6202 | 1.4951 | 1.4324 |
| Encoder blocks0–10 and transitions | 9.7855 | 7.6578 | 7.0305 |
| Global bottleneck11–18 | 5.1141 | 5.2518 | 4.7300 |
| Decoder and output head | 9.4213 | 8.1722 | 8.2655 |
| RGB composition | 0.0007 | 0.0007 | 0.0007 |
| Final output writing | 0.1703 | 0.0732 | 0.0719 |
| Complete wall | 26.112 | 22.651 | 21.531 |
| Recorder/statistics/IO, nested subset | 8.626 | 6.016 | 4.782 |

The recorder row overlaps the phase rows and must not be added to them. Each run
wrote about426 MB of diagnostics. All network operators in this timing run were
on the CPU, so host/backend transfers and accelerator compilation were zero.
The hybrid block's separately measured API time below includes its driver
copies/execution; a pure transfer time cannot be isolated by subtracting device
and API medians from different samples. The diagnostic downstream propagation
is not a timed complete CPU/NPU deployment pipeline.

Measured CPU peak working set was approximately 806 MiB, with up to 869 MiB sampled
private committed memory. These are Windows process counters, not NPU allocator
usage or physical DDR traffic. Raw samples, phases, outputs and environment are
under `network_inventory/` and `python_environment.json`.

| Operator family / stage | Current complete path | Accelerator status |
|---|---|---|
| Input resize/reflection/noise/features/lift | CPU | Complete input stage not ported |
| C32 cubic FFN | CPU or actual A8 substitution | Validated retained HTP FFN; resident Adreno FFN exists |
| Block0 QKV/L2/window/QK/softmax/PV/projection/residual | CPU or new actual block substitution | New contiguous HTP block validated; local Adreno C32 block exists |
| C64/128/256 expert FFNs and shifted local attention | CPU | These network stages not assembled/validated on HTP or local Adreno |
| C512 split FFN/QKV/projection | CPU | Packed stages not ported |
| C1024 global blocks11–18 | CPU, frozen deployment and recovered diagnostic | Full global blocks not ported |
| Pool/down/upsample/merge/skips | CPU | Adreno C32 pool primitive exists; complete stages not assembled on HTP |
| Head, RGB composition, clipping/publication | CPU | Complete head/composition not ported |
| Efficient recovered F13/half/E4 schedule | Partial CPU diagnostics | HTP exact publication unresolved; expensive stock emulation remains rejected |
| Opaque attention payloads / native effective noise | Unresolved | No guessed implementation |
| Temporal, masks and UI correction | Reset-only; masks/UI disabled | No temporal or complete-feature acceptance |

`execution_inventory.json` retains the complete classification. Generic QNN
operator availability is not counted as a port of an untested network stage.
Encoder and decoder remain substantial CPU work; no full-network budget is inferred
from one FFN, this block, or advertised TOPS.

## Adapted attention contract and installed support

The independent raster-window CPU oracle and the separate graph-layout interpreter
agree exactly on both saved real photograph feature fields. Calibration uses only
astronaut and coffee, through simulation of the unchanged retained A8 FFN.
Camera, Chelsea and all held-out games are excluded. New ranges/encodings are
versioned as `calibration_v3.json` and `tail_encodings_v3_a16.json`; earlier failed
v1/v2 exports/logs remain separate. Old A8 encodings are never overwritten.

The model's decoded weights/topology are preserved. QKV and output matrices gain
explicit symmetric S8 per-tensor quantization. The candidate contract is:

1. Unchanged12-op native A8 cubic FFN produces its raw affine result.
2. An internal Convert maps A8 codes into U16; all 256 A8 codes retain their
   distinct values. No host conversion or E4 publication occurs at this junction.
3. NHWC MatMul projects QKV. Two rank4 reshape/transpose sequences pack/unpack
   1600 phase0 windows, each64 tokens by32 channels. Channels stay contiguous.
4. Native L2Norm normalizes Q/K across 32 channels with epsilon 1e-8. Q is multiplied
   by the existing learned temperature. No recovered half reduction/E4 publication
   is applied. An ordinary raster-window CPU implementation is the independent oracle.
5. Batched QK plus the learned prior feeds ordinary stable softmax, beta 1, last
   axis. This replaces the recovered custom exponential, clamps, E4 probability
   and half reduction schedule. Raster key order and the matching prior are used;
   no recovered physical-key reduction order is claimed.
6. Native U16 PV, unpack, S8 projection, U16 residual scale/multiply and separate
   add produce affine U16 raw block output. Accumulation/requantization inside HTP
   is opaque. There is no seeded F13 accumulation or recovered half/E4 at these nodes.

The installed 2.51.40 backend rejected A8-input/A16-output MatMul (3110). V2 added
the explicit internal Convert; PV then required its U16 matrix-B offset to be
−32768. V3 uses a calibration-derived symmetric QKV encoding, inherited by V.
This is a datatype requirement, not tuning on evaluation images. An initial
static-parameter registration defect in the new host was corrected; its6001
Transpose error is not treated as unsupported HTP Transpose.

All 33 submitted nodes now validate, add, finalize and execute with only QnnHtp.dll
loaded. L2Norm, layout/slicing, Convert and batched MatMul support were exercised
at their actual shapes, not inferred from ONNX names. SDK QnnOpDef.h, submitted
tensor specs, parameters, per-node return codes and source/runtime hashes are retained.
Basic profiles show accelerator execution and 8 HVX threads. There is no claim
about HMX instructions, optimized internal op duration or undocumented accumulator
precision. The known failing detailed execution profile was not retried.

## Numerical and downstream checks

The predeclared engineering gate was finite output and HTP-versus-adapted-CPU
full-field normalized RMSE at most 0.10. It is not an image-acceptance threshold.

| Evaluation input | Adapted CPU → actual joined HTP NRMSE |
|---|---:|
| camera | 0.008363 |
| chelsea | 0.008019 |
| stk_night_whole | 0.005795 |

Camera diagnostic NRMSE is 0.008497 for projected QKV, 0.052669 for normalized Q,
0.004384 for probabilities, 0.004757 for context and0.010923 for projection.
These errors include the candidate weight/activation quantization relative to
the adapted floating oracle. Actual-versus-quantization-simulation final NRMSE
is approximately0.00038 on camera and0.00036 on Chelsea. Full intermediate metrics,
simulation clipping and actual endpoint fractions are in `numerical.json` and
`cpu_v3/*/validation.json`. Endpoints alone are not proof of clipping.

Joined versus separate-tail final quantized codes match **bitwise on both photos**.
The joined diagnostic FFN result is byte-identical to the retained actual A8 FFN.
Production and diagnostic exports produce identical final codes; diagnostics are
not included in performance exports. The block's production output is raw U16,
dequantized to F32 without adding the rejected half-boundary remedy.

The frozen full-network runner consumes actual raw output for pool0, and publishes
the adapter from that same raw output at its external CPU boundary. Both bindings
were checked exactly. There is no hidden CPU operation between the FFN and attention
inside the HTP section. This iteration does not claim that pooling/publication or
the rest of the network also executes on HTP.

Final **unclipped raw RGB** PSNR, peak 1, against frozen reconstruction references:

| Scene | Versus deploy | Versus recovered-first-FFN | Versus A8-FFN-only control |
|---|---:|---:|---:|
| camera | 40.781 dB | 43.527 dB | 45.365 dB |
| chelsea | 44.858 dB | 44.583 dB | 47.161 dB |
| stk_night_whole | 38.644 dB | 38.175 dB | 46.119 dB |

These are reconstruction-agreement measurements, not restoration quality against
ground truth. All outputs are finite. Camera raw RGB lies outside[0,1] for 0.0142%
of components, Chelsea 0%, whole night 0.0359%; display clipping is separate.
There are no final block-output quantizer endpoints in these three cases. Exact
input-pack clipping and finite/range checks are in `boundary_audit.json`; intermediate
simulator clipping and actual endpoint statistics are retained separately. The
prequantized internal HTP values are not observable from a final endpoint count.

The candidate, control, reference, input and shared-scale errors are displayed in
`candidate_comparison.png`. Downstream raw heads/RGB and full provenance are in
`images/`. The frozen runner's auxiliary block0-internal diagnostic arrays are
explicitly labeled legacy computations; actual candidate internals come from
the separate native diagnostic export. No old camera sensitivity intervention
or new recovered-F13 coverage was performed.

## Fresh paired cost measurement

Only after the numerical gate passed, an ABBA run compared the retained FFN-only
control and the complete block. These are different workloads; there is **no
claimed speedup ratio**. All sampled power records show AC, default power policy,
with no concurrent CPU reference work. Startup/finalization/first execute/warmup
are excluded from steady loops. Five basic device profiles follow each run,
outside steady timing. No detailed profiling is enabled.

| Section | Calls | Pack median | API completion median | Dequant median | Complete median / p95 | Device median, separate profiles |
|---|---:|---:|---:|---:|---:|---:|
| Retained A8 FFN only | 1600 | 0.977 ms | 1.311 ms | 0.680 ms | 2.982 / 4.017 ms | 0.936 ms |
| Complete adapted block0 | 300 | 1.106 ms | 17.496 ms | 0.438 ms | 19.451 / 22.461 ms | 16.695 ms |

Complete timing is measured directly, not a sum of component medians. It includes
input conversion, RAW-client driver transfers/execution, and output conversion;
it excludes image preparation, the remaining network, source-file IO and graph
startup. Joined finalization took 5.05–5.11s; backend/context setup 176–194ms and
first execution 20.7–21.1ms were recorded separately. Retained FFN finalization
was 72.7–87.7ms. These are fresh compilation runs, not context-cache startup claims.

The production graph has one U8 input and one U16 raw output: 9,830,400 logical
quantized boundary bytes per call. There is no intermediate APP tensor. Explicit
internal Convert, pack/unpack, slice and native attention tensors still exist;
contiguous execution does not imply zero internal materialization.

Compiler finalization reports 19,660,800 spill bytes, 19,660,800 fill bytes,
45,875,200 estimated write bytes and42,639,360 estimated read bytes. These are
compiler estimates, **not measured physical DDR traffic**, peak device allocation
or per-op duration. The full QKV activation alone is 19,660,800 logical U16 bytes;
the score tensor is 13,107,200. Host peak working set was approximately 524 MiB
for joined execution/compilation and 245 MiB for the FFN process; sampled private
commit was 576/233 MiB. Host counters do not expose NPU physical memory usage.
Raw profiles, power, setup, memory samples and timings are in `performance/`.

## Decision and next section

Keep this as an experimental **complete HTP block0 candidate**. Its numerical
engineering gate passed, but its attention tail costs much more than the retained
FFN. The complete enhancer still executes predominantly on the CPU; this is not
a real-time application, a full-network budget, quality acceptance or native parity.

The next bounded contiguous section should be **pool0 plus the first 160x160 C32
encoder stage (blocks1–2), optionally its existing down transition**, with the
stage skip and downsampled branch treated as necessary outputs. It reuses the
now-exercised operator families, addresses the measured CPU encoder work and
tests the first pool/skip handoff at smaller logical tensor dimensions. It must
receive its own adapted CPU oracle and calibration; E4 publication must not be
smuggled through a hidden CPU boundary. Smaller dimensions do not justify a
predicted latency. Before broadening beyond that section, set a measured cost gate
and check layout/materialization with basic profiles and compiler evidence.
Do not copy the block0 layout across the whole network or start custom DSP work.

## Reproduction and retained evidence

Build the new ARM64 host with the same installed toolchain/SDK:

```powershell
& './tooling/native_toolchain/llvm-mingw-20261020-ucrt-aarch64/bin/aarch64-w64-mingw32-clang++.exe' '-std=c++17' -O3 -static '-march=armv8.2-a+fp16' '-D_WIN32_WINNT=0x0A00' '-Itooling/sdk/qairt/2.51.40.260930/include/QNN' '-Itooling/capture_headers' native/htp_block0.cpp -o native/htp_block0.exe
./native/htp_block0.exe results/htp_block0/exports/camera_joined_v3 results/htp_block0/reproduce-new tooling/sdk/qairt/2.51.40.260930/lib/aarch64-windows-msvc 0 0
```

Always use new native output folders. `prepare_htp_block0.py` defines v3
calibration/export; `join_htp_block0.py` joins the retained FFN;
`analyze_htp_block0.py`, `propagate_htp_block0.py`, `summarize_htp_block0.py`
produce the checks/figures. Generation scripts use fixed evidence directories;
use a fresh workspace/output tree when regenerating rather than overwriting
measured evidence. The one-image command itself accepts a fresh arbitrary output.
`benchmark_htp_block0.py` is the separate, numerically gated performance workflow.

All 51 unit tests passed. `htp-block0-sources-lock.json` records protected baseline
verification, exact sources, runtime/compiler identities, tensor exports, contexts,
raw outputs and report artifacts. The capture package is preserved for later.
Native execution/parity and visual/temporal acceptance remain explicitly deferred.
