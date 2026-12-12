# Standalone capture and recovered bottleneck reference

Continue to **defer A8 quality acceptance**. The fast NHWC A8 FFN remains
experimental, with its graph, weights and encodings unchanged. The stronger
reference preserves the main camera diagnosis and the QK intervention result.
A working Windows x64 capture executable, request bundles and comparison tool
are now available; no NVIDIA execution or external numerical comparison occurred.

## Capture delivery and execution status

Portable package: `exports/nr-capture-x64.zip`. Entry points:
`native/capture_nr.cpp`, `native/capture_nr.exe`, `capture/README.md`,
`capture/ABI_PROVENANCE.md`, `scripts/build_capture.ps1`,
`scripts/compare_native_capture.py`.

| Component | Implemented | Compiled | Locally tested | NVIDIA-executed |
|---|---|---|---|---|
| Windows x64 request validator / supervisor | Yes | Yes | Yes | No |
| D3D12 upload, padded rows, readback / synchronization | Yes | Yes | Adreno, x64 emulation | No |
| NGX init / capability / create / typed controls / reset / release | Yes | Yes | Validation and rejection paths only | No |
| Loaded-module/core/model provenance and signature checks | Yes | Yes | Compiled; positive NVIDIA runtime path untested | No |
| Composed-output comparator and category checks | Yes | Python | Seven tests | No |
| Native prepared-feature/internal boundary capture | Optional external evidence schema only | N/A | Missing evidence rejected | No |
| Compatibility runtime via same verified NGX-facing ABI | Yes | Yes | No compatible runtime available | No |
| Direct patched-model ABI or automatic runtime fallback | No | No | No | No |

The release executable passed nine local cases: camera and Chelsea request
validation; supervised worker timeout; bad-upload-hash rejection; exact primary
RGBA32F transfer; odd-width33x35 RGBA32F transfer (528 packed bytes,768-byte row
pitch); odd-width RGBA16F transfer (264 packed bytes,512-byte row pitch);
non-NVIDIA runtime rejection; software-adapter rejection. The release SHA256 and
individual manifests are in `results/capture_reference/capture_tests/release/`.
All46 unit tests passed, including the existing arithmetic/packing contracts.

The tested compiler is llvm-mingw20261020 ARM64 host targeting Windows x64, static
runtime, C++17. A Visual Studio installation exists but lacks the C++ toolset;
the supplied MSVC build branch is untested. Official NVIDIA headers and recovered
MSVC vtable slots are pinned, with exact declaration/slot provenance. In particular,
the SDK/core/snippet init signatures must not be interchanged. The fifth pointer
of the chosen recovered Init_Ext ABI is null; no guessed FeatureCommonInfo is used.
GetCapabilityParameters supplies the parameter map. MinGW calls the recovered
MSVC slots explicitly rather than its own virtual overload ordering.

Capture records explicit hardware adapter, LUID/driver/Windows build, PE x64
identity, versions/hashes/signatures, loaded modules after load/create/evaluate,
input/resource geometry/format/pitch/states, subrects, actual typed controls,
NGX return codes, phase/fence events and unmodified raw RGBA readbacks for every
reset/fresh-feature index. Scalar Set/Get round trips establish storage only.
No seed setter is submitted. There is no automatic size/format/preset/model
substitution, game hook, runtime patch or assumed remote connection.

Fence wait failure and fence timeout have distinct statuses. The supervisor's
whole-process timeout includes compilation/init/cleanup as well as evaluation;
the last phase event is retained. On a fence timeout the isolated process exits
without destroying in-flight GPU objects. Normal paths release feature/map/core
and device resources. Repeated evaluations reuse a zero-initialized output
texture; its initial zeroing occurs once and is recorded, not hidden per-frame work.

The original FP8 model may be unsupported on RTX30. An application ID of0 in the
example is an explicit diagnostic attempt, not a known accepted NVIDIA-issued ID.
Such failure is a retained fixture, not a reason to silently switch runtimes.
Core/model files are not bundled, and headers remain separate pinned downloads.
The portable package is used outside game installation directories. No game is
launched. The earlier local DLL path no longer exists; no new DLL execution/read
is claimed this iteration.

## Evidence categories and comparison domains

The comparator keeps **unmodified-nvidia-interface**, **matched-internal-input**
and **compatibility-runtime** labels separate. The first requires recorded original
model hash/version and NVIDIA Authenticode core/model provenance; the third
requires an explicit limitations note and its own hashes. These are producer
manifest assertions, retained for later independent checking. A module's presence
does not by itself prove which internal implementation a core used.

The internal-input category additionally requires an actual external native
prepared-feature file whose authenticated bytes match the offline reference.
A boolean assertion or repeatable output alone cannot promote a fixture.
This capture host deliberately does not manufacture internal tensors or match
the reconstruction's seed3108. Controls submitted and controls demonstrated
consumed are separate fields; no consumed-control claim was established here.

`nrprobe/capture_compare.py` verifies completed status, file hashes, request/input
identity, geometry, color domain, model identity and submitted controls. It accepts
native composed RGB versus composed RGB only, explicitly excluding alpha from
RGB errors and separately reporting its range. It refuses model heads and
unclipped raw RGB against native composed readback. Native clipping/publication
is unknown, so accepted output-level comparisons retain that limitation and make
no native numerical parity claim. Repeatability includes fresh/reset indices,
bitwise equality and numerical variability. All native comparison categories
currently contain **zero executed fixtures**.

Ready-to-use reference descriptors and composed float files for both photographs
and all four variants are under `results/capture_reference/comparison_references/`.
These descriptors identify their partial recovered-arithmetic scope.

## Eight attention payloads: bounded audit, unresolved semantics

Evidence: `results/capture_reference/payloads/audit.json`, eight42-byte serialized
envelopes, neighboring records, descriptor bytes/vectors/operator traces, pinned
extractor and consumer hashes.

| Global block | Exact two-byte payload | Classification |
|---|---|---|
| 11 | `15 00` | Unknown genuine serialized payload |
| 12 | `55 00` | Same |
| 13 | `54 00` | Same |
| 14 | `fa 00` | Same |
| 15 | `c4 00` | Same |
| 16 | `d2 00` | Same |
| 17 | `ae 00` | Same |
| 18 | `75 00` | Same |

Each record has payload_size2, numeric device_id1/type_id0/layout_id0 and
storage_shape[1]. The identifiers are preserved, not assigned undocumented numeric
types. The bytes belong to a named record, not alignment introduced by stage packing.
The old DLL installation is absent. A bounded reconstruction using the previously
validated envelope schema and retained payloads reproduced the **entire** original
113893343-byte WEIGHTS_CC_SMALL_FP8 resource SHA256
`f743e8eb320f42bc9bdc992ee2bf51f7bb7c8688ced4ecf5ce6807ec4eef7962`.
This authenticates the original record bytes and metadata without pretending to
have reread the unavailable DLL. All77 records match the retained packed stages.

The pinned WebCuda parser (`src/dll-model.js:63–77`) validates and extracts the
storage region. The general pinned inspector (`inspect_nr.py:102–145`) preserves
numeric IDs and shape without guessing. `unpack_vit.py` does not define an
attention-payload decoder. `nr_graph.cpp:3146–3164` reads32 FP32 temperatures from
the preceding QKV record's128-byte header; it does not bind the attention record.
The local offline global decoder requests layers0,1,2,4 and has no layer3 consumer.
Descriptor/operator traces identify attention but do not bind either byte to an
operand. These facts establish reconstruction omission, **not native irrelevance**.

Missing evidence is a native loader/kernel binding or authoritative serialization
semantic establishing consumption or deliberate discard. No supported alternate
interpretation emerged. No guessed epsilon/scale/sentinel/padding classification,
image-driven parameter choice or speculative image intervention was performed.
The bounded investigation stops here.

## Common recovered-global arithmetic experiment

Preselected cases: camera128x128, Chelsea128x128, and existing whole SuperTuxKart
night-frame proxy320x180 (`stk_night_whole`, selected before new results).
Each has deploy, recovered-first-FFN, actual HTP A8 and actual HTP A16 variants.
Missing game deploy/A16 diagnostic data was generated with unchanged weights and
A16 encodings; the one A16 capture used zero steady benchmark loops. No performance
benchmark or calibration was repeated.

Each of the12 diagnostic runs starts from **its own identical saved down4 input**
for baseline versus recovered replay (8x8x1024). Variants do not share a replacement
input with each other. Blocks11–18 restore the existing recovered seeded F13
FFN expansion/contraction, QKV and output projections, as well as QK/PV, cubic
activation, normalization, exponential, half reductions, residuals and E4 points.
Contraction splits1024, QKV splits512 and output projection splits256 are retained.
Per-block operands and results are saved in `.npz` files.

The encoder remains approximate, layer3 payload semantics remain unresolved,
and the decoder remains the original BLAS/half/E4 implementation. Every variant
uses its original saved encoder skips and adapter through that same frozen decoder.
This is **global11–18 recovered schedule**, not a full-model exact/native reference.
Replaying the decoder from each old saved block18 output reproduced its old head
and unclipped RGB **bitwise in all12 cases**.

Final unclipped sRGB-code RGB RMSE versus the corresponding deploy anchor:

| Case | Recovered-first-FFN | Actual A8 | Actual A16 |
|---|---:|---:|---:|
| Camera, frozen deployment arithmetic | 0.003994 | 0.008365 | 0.037842 |
| Camera, recovered global11–18 | 0.004220 | 0.007486 | 0.034459 |
| Chelsea, frozen deployment arithmetic | 0.003636 | 0.005225 | 0.004544 |
| Chelsea, recovered global11–18 | 0.005051 | 0.004920 | 0.005983 |
| Whole STK night, frozen deployment arithmetic | 0.003080 | 0.014324 | 0.012608 |
| Whole STK night, recovered global11–18 | 0.002743 | 0.013986 | 0.012293 |

Camera's sustained raw block-output reversal occurs at16 in this replay; the
earlier diagnosis remains localized to15–16 rather than requiring an exact same
first sub-boundary. Raw-output RMSE A8/A16 is0.495460/0.437262 at15, then
0.438466/0.750108 at16. Context RMSE is0.463303/0.443419 at15 and
0.398465/0.784045 at16. Effective attention-weight RMSE at16 is
0.015975/0.017909; changed top-key fractions are58.06%/62.01%. The report includes
all block/FFN/QKV/score/context/publication errors, rather than inferring causality
from these aggregate scores alone.

Repeating the controlled camera intervention through the recovered schedule:

| A16 condition | Final raw RGB RMSE versus new deploy |
|---|---:|
| Unchanged candidate | 0.034459 |
| Only block16 reference QK-derived weights/denominator | 0.005094 |
| Only block16 reference V | 0.028099 |

FFN residual and all earlier candidate state are retained. Blocks17–18 use the
recovered schedule; all interventions use the candidate's same decoder/skips.
The main QK sensitivity conclusion therefore survives restoring upstream
projections within this bottleneck.

Chelsea has no A16-worse raw-output reversal inside11–18; its small final ordering
changes through the frozen decoder with per-variant encoder skips. The game raw
block-output ordering crosses at17, while its final image still favors A16 modestly.
These observations prohibit a universal A8/A16 ranking or a claim that restored
global arithmetic is irrelevant. They do not change the A8 acceptance decision
or the main camera intervention result. Stop arithmetic expansion this iteration;
no automatic whole-network F13 rewrite or new backend work is justified by this
bounded result.

Against the new recovered-first-FFN anchor, A8/A16 display PSNR is43.87/29.95dB
camera,43.35/40.94dB Chelsea,36.81/38.32dB whole-night. These are reconstruction
comparisons, not denoising/reconstruction accuracy against ground truth.

Raw evidence: `results/capture_reference/arithmetic_analysis.json`,
`bottleneck/`, `decoder/`, `interventions/`, `intervention_decoder/`,
`decoder_closure.json`. Fixed-scale images are in `visuals/{camera,chelsea,
stk_night_whole}.png`: identical red magnitude scale0.05 sRGB-code, computed
before clipping, with no per-image contrast normalization. Columns are deploy,
recovered-first-FFN, actualA8, actualA16. Display images are separately clipped
and published; they are not used as a substitute for raw error analysis.

## Reproduction and remaining scope

Use the existing Python environment with OPENBLAS_NUM_THREADS=4 and OMP_NUM_THREADS=4.
`scripts/run_bottleneck_suite.py` replays the selected suite;
`scripts/bottleneck_closure.py`, `scripts/bottleneck_interventions.py`,
`scripts/analyze_bottleneck_reference.py`, `scripts/audit_attention_payloads.py`
produce the checks and analysis. Existing replay paths are caches: use a separate
workspace/output tree when changing arithmetic, and verify the source/evidence
lock before consuming retained caches. Never reuse them as a changed reference.
The game preparation script is a diagnostic native HTP output capture, not a
performance command. No temporal acceptance or full-network budget is inferred.

`capture-reference-sources-lock.json` authenticates source snapshots, compiler/
header identities, the release binary/package, raw evidence and unchanged prior
baseline files. Prior IMAGE_QUALITY.md/NATIVE_CAPTURE.md and their locks remain
historical, immutable baselines; this document supersedes their tooling status.

Internally verified: saved-boundary decoder closure, recovered-global replay,
controlled interventions, strict comparison domains, exact local GPU transport.
Externally compared: **none**. Still unknown: native effective noise/features,
consumed controls, eight attention payload semantics, full-model numerical parity,
RTX30 runtime compatibility and complete/temporal image acceptance.
