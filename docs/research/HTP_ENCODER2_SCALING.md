# C64 expert encoder and bounded scaling — 2026-10-27

**Decision: pause further functional porting and prioritize the measured block0 cost.** The additional C64 section is validated and available as an explicit experimental path. The extended runnable prefix already exceeds 30 ms before most of the model executes. The one larger working field fails during HTP compilation; its inference latency is unavailable. The original sequential blocks0–2 path remains the default, with its artifacts, weights and encodings intact. The rejected joined-prefix experiment is not reopened.

## Direct measured costs

| Profile-OFF, ms | Original prefix0–2 | Extended prefix0–4 | C64 section3–4 + down1 |
|---|---:|---:|---:|
| Complete median | 30.98945 | 37.46425 | 5.91870 |
| Whole API median | 28.28285 | 34.21360 | 5.56930 |
| Input packing median | 2.21855 | 2.22585 | 0.21855 |
| All returned output conversion median | 1.27705 | 1.45280 | 0.17195 |
| Complete p95 | 35.27370 | 42.26586 | 7.31049 |
| Whole API p95 | 31.54829 | 38.50180 | 6.87222 |
| Driver submissions | 2 | 3 | 1 |
| Returned raw outputs | 3 | 5 | 2 |

These are directly timed whole intervals, not sums of historical medians. Complete means input packing, synchronous RAW API execution/transfers and conversion of every returned output. It excludes Python pipe transport and CPU preparation/remainder. The five-output path deliberately retains down0 as well as the four boundaries now needed outside the native prefix. No reduced-readback variant is presented.

One native ARM64 process loads all three contexts once, then executes A/B/B/A (old versus extended prefix) and two standalone C64 intervals. Each interval rotates camera, Chelsea and whole-night for 120 calls after nine warmups. Reference computation and diagnostic graph execution are outside timing. All sampled records show AC and battery saver OFF; QNN and system power settings are unchanged. BASIC profiles are collected separately per graph, fixing the older reused-profile-handle visibility limitation. There is no detailed execute profiling, graphics load, game injection or thermal-soak claim.

| Interval | Complete median / p95 ms | First40 → last40 median ms | Elapsed s |
|---|---:|---:|---:|
| prefix320_A1 | 30.6861 / 34.7233 | 29.3758 → 31.7813 | 3.741 |
| extended320_B1 | 37.4514 / 42.6238 | 35.6724 → 37.2071 | 4.519 |
| extended320_B2 | 37.4877 / 41.6749 | 35.8756 → 38.8719 | 4.506 |
| prefix320_A2 | 31.8455 / 35.3526 | 32.4198 → 31.8499 | 3.785 |
| section64_A | 6.1444 / 7.7644 | 6.4213 → 6.2410 | 0.741 |
| section64_B | 5.6335 / 6.6113 | 5.4611 → 6.1467 | 0.713 |

The standalone C64 intervals vary (6.1444 then 5.6335 ms medians); the two extended-prefix medians are 37.4515 and37.4877 ms. Short isolated runs do not establish sustained gaming performance. All timed output codes match their prior validation buffers, and all unchanged prefix outputs match the retained original buffers bitwise.

Separate per-graph BASIC accelerator medians in the two extended runs are block0 **17.526 /17.165 ms**, guarded C32 encoder **9.179 /9.243 ms**, and C64 **4.872 /4.870 ms**. These are measured component diagnostics, not a fabricated whole-prefix device total. Block0 remains the largest measured graph cost. The directly measured whole-prefix API median is 34.21360 ms.

## Actual C64 family and adapted contract

The decoded family has **two dense expert paths**, each 64→128→32, whose 32-channel outputs are concatenated and passed through a learned 64→64 mixing matrix. Both experts execute; no routing/gating mechanism is invented. Source byte offsets are derived by the frozen C64 layout: FFN scale 28688, QKV 28832, prior 41120, temperature 57504, projection 57520, attention scale 61616, transition 61744. Frozen packed-weight decoding is reused, not substituted with C32 offsets.

Block3 uses phase0; block4 uses phase1 (four-pixel shift on both axes). There are two 32-channel attention heads with their own priors and temperatures. Correct explicit head/token transposes surround the raster-window attention layout. At 80×80 there are 100 phase0 and 121 shifted spatial windows (200 and242 head/window instances). Shifted padding is 88×88, with a geometric guard on projected QKV and the additional normalized Q/K guards described below.

The adapted CPU contract is defined before calibration/evaluation in `plan.json`. It retains the real clamped cubic, both experts, mixing projection, residual source roles, window membership, learned temperature/prior, raw pooling and learned 64→128 transition. Relative to recovered arithmetic it removes per-operation half rounding and E4 publication, uses ordinary FP32 CPU matmuls for its floating reference, ordinary L2 normalization (`epsilon=1e-8`) and softmax, and raster keys with the corresponding prior. Native export uses S8 per-tensor matrices and U16 affine activations, with opaque backend accumulation/requantization. There is no native parity claim. Learned source coefficients are unchanged; S8 requantization is an explicit adaptation, not retraining.

Every removed publication is explicit: incoming down0 E4, expert input/activation/contracted-path E4, FFN publication for QKV/attention residual, Q/K/V/attention publication, and half-rounded pooling/output projection. The FFN residual uses the adapted input state; the attention residual uses the adapted FFN result corresponding to the recovered published-FFN source. No raw C32-specific residual source is silently transplanted. Pooling averages raw block4 values before the existing transition. External CPU consumers retain their frozen E4 publication.

| Boundary | Declared tensor | Encoding | Consumer |
|---|---|---|---|
| input down0 | NHWC 1×80×80×64 U16 | scale 0.0009808792965486646; zero point 42172, exactly original down_raw | both expert expansions and FFN residual |
| block4 raw | NHWC 1×80×80×64 U16 | scale 0.001779275480657816; zero point 35481 | frozen E4 skip1 through decoder26 |
| down1 raw | NHWC 1×40×40×128 U16 | scale 0.0007582264952361584; zero point 31855 | frozen E4 input of block5 |

The input contract is **raw affine down0, not E4-published down0**. That is why direct code binding is valid: shape, flat-buffer format, NHWC host order, datatype, scale and offset match, checked before binding. No CPU publication/conversion is needed for this declared adaptation. If the recovered E4 input were required, these raw codes could not simply be reinterpreted as it.

Calibration uses only astronaut/coffee, captured from the **actual unchanged loaded HTP prefix**, including its quantization and numerical adaptations. Camera, Chelsea and whole-night never contribute calibration ranges. Original prefix encodings and weights stay fixed. New C64 encodings were frozen before evaluation. The repair adds only geometry-derived mask encodings and copies for existing normalization intermediates; every pre-existing C64 encoding value is unchanged.

## Numerical gates and the normalization-border repair

Before evaluation: independent CPU versus graph NRMSE≤1e-5 and max absolute error≤1e-4; quantized simulation versus HTP NRMSE≤0.01; adapted CPU versus HTP NRMSE≤0.10 for both outputs; no input clipping; exact shifted membership/head order/crop and padded-zero invariants. A geometric failure blocks timing regardless of aggregate error. These gates were not relaxed.

The initial 97-operator export passed decoding/layout checks and compiled, but failed validation: camera block4 simulation→HTP NRMSE 0.03855. Its guarded QKV border was exactly zero, while padded normalized Q/K were nonzero in 37.5% of elements, with norm as high as 5.65694. Interior Q/K norm errors were below 0.000127. The first discrepancy was localized to normalization of padded zero vectors; expert, FFN and block3 results agreed closely. The initial graph is rejected and never benchmarked.

One declared repair adds geometric multiplications after block4 Q/K normalization, enforcing the contract’s exact-zero result before query-temperature scaling and attention matmul. It changes no nonpadding formula, learned weight, calibration range or original encoding. Quantized CPU outputs remain bitwise unchanged on all three cases. The final **99-operator** production graph and a separate diagnostic export now meet the unchanged gates. Pre-guard diagnostic tensors retain evidence of the backend behavior; only guarded normalization results feed attention.

| Input | Simulation→HTP skip / down NRMSE | Adapted CPU→HTP skip / down NRMSE |
|---|---:|---:|
| camera | 0.00147225 / 0.00128759 | 0.03262937 / 0.03454578 |
| chelsea | 0.00140417 / 0.00114603 | 0.03018566 / 0.02828973 |
| stk_night_whole | 0.00148380 / 0.00126904 | 0.02921352 / 0.02857672 |

Geometric coordinate/head-ID tests verify phase0 and phase1 membership and inverse crop bitwise, independently of real-image aggregate error. Native diagnostic QKV and normalized Q/K borders are exact zero codes and values for all three inputs; valid normalized vectors meet the unit-norm gate. Both outputs are finite, input clipping is zero, diagnostic production outputs match production bitwise, standalone versus directly connected outputs match bitwise, and fresh versus loaded C64 contexts match bitwise. Evidence is in `window_membership.json`, `c64_numerical_guarded_norm.json`, `fresh_load_closure.json`, and the retained rejected run/repair plan.

## Persistent ownership, context lifecycle and memory

The experimental process retains three HTP contexts/graphs and their buffers. Block0→encoder and down0→C64 use shared host allocations with no application memcpy or middle dequantize/requantize. There are still three synchronous RAW driver submissions and associated uploads/readbacks. Host sharing does not establish device zero-copy. Each output is converted and copied into owning Python arrays for inspection; raw0 survives the late adapter, raw2 survives skip0, and raw4 survives skip1. Repeated executions retain old arrays across complete suffix replays and changing inputs.

The returned order is raw0, raw2, raw down0, raw4, raw down1. Logical RAW descriptor bytes are 20,889,600 for the extended execution, and 2,048,000 for standalone C64; these are not physical bus counters. The Python service transfers 13,107,200 F32 input bytes and 20,480,000 F32 output bytes per image, measured separately from native complete timing. No disk intermediate occurs between native graphs or on the pipe connection.

The new worker reuses the frozen compile/save/strict-load implementation in a separately generated support header; the original executable/caches remain untouched. Model/static/encoding/interface identities and runtime/backend/device compatibility are verified before load, with explicit data-format checking added. Context rebuilding is explicit; no CPU/GPU fallback occurs. Fresh/load closure is verified for the new C64 section. Cache loading reduces startup, not steady inference time.

| Graph | Finalize ms (fresh) | Serialize/save ms | Load/retrieve ms |
|---|---:|---:|---:|
| block0 | 4716.491 | 4.482 | 179.491 |
| encoder | 7890.919 | 7.842 | 34.287 |
| c64_guarded_norm | 1205.766 | 2.801 | 21.186 |

Build, source verification, binary verification, backend startup and first API completion are retained separately in result/startup JSON. Source verification is about 52–54 ms per graph. The table does not add context times to estimate inference.

| Interval | Sampled private / working set / OS peak working set MiB | First API ms |
|---|---:|---:|
| prefix320_A1 | 111.77 / 160.03 / 174.94 | 33.809 |
| extended320_B1 | 117.66 / 165.98 / 174.94 | 33.197 |
| extended320_B2 | 117.65 / 165.98 / 174.94 | 37.544 |
| prefix320_A2 | 111.84 / 160.16 / 174.94 | 27.592 |
| section64_A | 41.82 / 90.28 / 174.94 | 5.508 |
| section64_B | 41.83 / 90.28 / 174.94 | 6.947 |

All three graph contexts remain loaded during the one-process experiment. Host figures include rotating inputs and correctness reference buffers; private bytes are sampled, while peak working set is the OS cumulative process counter. They are not device allocations. The final C64 compiler estimates zero spill/fill, 1,228,800 write and 1,247,232 read bytes; zero estimated spill does not prove complete VTCM residence or zero device traffic. Original prefix compiler estimates remain recorded separately, not added into latency. Device peak memory/physical traffic are unavailable.

## Exactly one larger geometry: bounded compiler failure

| Property | Original working field | Larger working field |
|---|---|---|
| Valid image dimensions | photos 128×128; whole-night 320×180 | all explicitly resized 512×512 RGB proxies |
| Padded field, width×height | 320×320 | **576×512** |
| Block0 NHWC spatial shape | 320×320 | 512×576 |
| Blocks1/2 NHWC shape | 160×160 | 256×288 |
| Down0 NHWC shape | 80×80 | 128×144 |
| Block0 phase0 windows | 1,600 | 4,608 |
| Block1 phase0 windows | 400 | 1,152 |
| Block2 phase1 windows | 441 | 1,221 |
| Area ratio | 1 | 2.88 |
| Native median/p95, startup/load, spill/fill | measured above | unavailable: finalize fails |
| Observed native latency ratio | — | **not available** |

The recovered geometry rules were checked directly. Features come from newly resized real source images and the frozen reflection/noise/lift preparation at 576×512, not a resized 320 tensor. Shape-dependent views, slice bounds and shifted guards are regenerated; weights, all quantization encodings and window conventions remain fixed. CPU raster oracle versus graph passes the same-shape gates on all three inputs, and shifted packing/crop is checked independently.

Input clipping is sparse (camera 4/9,437,184 elements; Chelsea and night 2/9,437,184 each), below the predeclared 0.01% material-input threshold. Fixed internal encodings also clip: the largest raw fractions are 1.5308% in camera b1_abs and 0.3307% in night b2_clamp. These clamp/abs sites include affine-endpoint effects; their fractions must not be hidden or called zero clipping. Full per-operator fractions, largest sites and adapted-versus-quantized output errors are retained in `scaling_decision.json`. No calibration was changed to accommodate larger inputs.

All 33 submitted larger block0 operators validate and add successfully. HTP finalization fails in Graph Optimizations with QNN 1002: `Concat ... input sizes on dim 1 add up to 504, output size is 512`. The submitted graph contains **no Concat**; this is an internal lowering/optimization failure, not the C64 expert concatenation. The same export fails identically in an isolated new process/context, excluding the other resident graph contexts as a required trigger. The isolated attempt took 4.330 s with a peak sampled host RSS 343.71 MiB. No host out-of-memory error is reported; device allocation was not observable. The logs also retain the `unexpected GraphHtpSettings option 66` warning without assigning it unproven causality.

Diagnosis stops after that exact repeat. There is no alternate shape, layout sweep, recalibration, full-resolution compile or guessed latency extrapolation. The larger encoder export remains CPU-validated; no larger whole-prefix context or execution is produced because block0 cannot finalize. The requested empirical two-geometry latency comparison therefore remains unavailable, with a precise bounded failure replacing invented timings. Source/add logs, failure status and host-memory samples are in `large_compile_retry.json` and `configs/isolated_large_compile.log`.

## Complete images and updated placement

Actual HTP, quantized C64 simulation and floating adapted C64 boundaries are each replayed through identical frozen remaining code for camera, Chelsea and whole-night. An independent run of the unchanged complete quality.py runner with explicit actual boundary patches reproduces camera head, raw RGB and display RGB bitwise, proving both skip bindings and suffix extraction. The other actual service outputs match their saved native buffers, and all prior arrays survive input rotation. The downstream phase counters begin with encoder levels0/1 already consumed; the remainder starts at block5.

| Input | Actual versus adapted C64 raw-RGB NRMSE | Actual versus previous prefix raw-RGB NRMSE |
|---|---:|---:|
| camera | 0.00565363 | 0.00604011 |
| chelsea | 0.00619320 | 0.00575101 |
| stk_night_whole | 0.01358040 | 0.01191814 |

These are numerical propagation comparisons, not quality/ground-truth scores. Heads and unclipped/display RGB arrays, fixed 0..0.05 differences, native-size image comparisons and provenance are retained under `images/` and `comparison.png`. Native NVIDIA parity, visual usefulness and temporal acceptance remain unresolved.

The reusable command was tested with two images in one loaded process. Complete offline walls were 14.118 s / 13.067 s. CPU preparation and the frozen remainder dominate this inspection path; these are implementation measurements, not accelerator throughput estimates. They are not compared as a matched CPU speedup against earlier runs.

| Current placement | Output field | Required retained boundary |
|---|---|---|
| HTP block0 | 320×320×32 | raw0 for late adapter |
| HTP pool0, blocks1/2, down0 | 160×160×32;80×80×64 | raw2 skip0; raw down0 feeds C64 |
| HTP blocks3/4, down1 (experimental) | 80×80×64;40×40×128 | raw4 skip1; raw down1 feeds CPU block5 |
| CPU blocks5–10 and down2–4 | 40/20/12 →8 field | skip2/3/4 |
| CPU global blocks11–18 | 8×8×1024 | state for decoder |
| CPU decoder19–30/head | 12/20/40/80/160/320 | consumes skip4/3/2/1/0 and adapter |
| CPU composition | valid RGB | unclipped and display outputs |

Every stage 0–30, transition, residual/skip lifetime and available cost is listed in `network_inventory.json` and `.csv`. CPU per-block values are nested in current phase timings; native graphs have directly measured section/prefix costs rather than fabricated per-block splits.

## Reuse and performance decision

Existing `inspect_encoder1.py` still defaults to the original persistent sequential prefix. The new path is explicit and experimental:

```powershell
.venv\Scripts\python.exe scripts\inspect_encoder2.py "C:\images\one.png" "C:\images\two.png" results\experimental-encoder2 --size 128x128
```

Use fresh output directories. The command loads verified saved contexts, reuses one process and retains all five outputs while executing the unchanged CPU suffix. It supports the original 320 working field only (e.g. valid 128×128 or 320×180); it does not silently use a 320 graph for larger input. Build, prepare, validation, replay and measurement entry points are `build_encoder2_runtime.py`, `prepare_encoder2_scaling.py`, `encoder2_experiment.py`, `validate_encoder2.py --guarded`, `replay_encoder2.py`, and `benchmark_encoder2.py`; all initial failures and guarded artifacts are retained under this milestone directory. The final cache/exports have `_guarded_norm` names; the initial unguarded-normalization C64 artifacts are rejected evidence.

1. **Functional completion:** the first five adapted components now execute with correct expert/head structure, persistent connections and decoder skips. This supports further functional engineering, but does not demonstrate the unported C128/C256, split C512 or global C1024 families on HTP. Complete native execution remains unproven.
2. **Useful low-resolution enhancer:** the current implementation is not on a demonstrated real-time path. Its 37.46 ms prefix precedes most of the model; visual usefulness is unvalidated. Reducing only valid image dimensions does not lower the recovered minimum 320 working field, so it is not a demonstrated cheap operating point.
3. **1080p at about30 ms:** current costs contradict that target for this implementation, and the larger compiler failure prevents even a measured scaling ratio. Area/window counts and CPU timings cannot fill that gap. No hardware/model impossibility, advertised-TOPS inference or reliable 1080p prediction is claimed.

**Primary next path: improve the measured block0 graph cost before continuing the functional port.** Its separate 17–18 ms accelerator samples dominate the current prefix. A concrete future target is its attention/window-layout execution, preserving weights/encodings/three-output ownership, with direct graph costs and geometric checks as gates; this milestone does not establish which individual operator dominates. Require a substantial measured prefix reduction before investing in more similar sections. The shape-dependent compiler failure is an additional blocker to resolve before making resolution-feasibility claims. Continuing the same port unchanged will add work to a prefix already outside the frame target.

This separates limitations of the current QNN representation/runtime combination from limits of Snapdragon hardware or the underlying model. No more stages, NVIDIA work, renewed joined-prefix tuning, custom DSP, new backend, QAT, distillation, architecture redesign or injection were started. Weights/encodings/references and capture package remain frozen.

Both final C64 output buffers have zero endpoint-code fraction for all three evaluation inputs; `output_audit.json` retains finite/range/endpoint indicators. This does not prove every internal quantizer is unsaturated.
