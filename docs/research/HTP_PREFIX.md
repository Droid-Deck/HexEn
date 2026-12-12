# Persistent three-output HTP prefix — 2026-10-27

**Decision: retain persistent sequential as the default.** Both implementations close bitwise, but the joined candidate fails the predeclared latency gates in both ABBA pairs. This completes the integration/measurement milestone. NVIDIA execution remains deferred. Native parity, visual usefulness and temporal acceptance remain unresolved.

| Measured profile-OFF prefix, ms | Sequential | Joined |
|---|---:|---:|
| Complete median | 32.04625 | 40.60405 |
| Complete p95 | 35.34596 | 43.05591 |
| Whole-prefix API median | 28.69800 | 37.21315 |
| Whole-prefix API p95 | 32.20097 | 39.54780 |
| Packing median | 2.24495 | 2.22915 |
| All three output conversions median | 1.27700 | 1.28860 |
| Submissions per prefix | 2 | 1 |

Each complete sample directly measures packing, the entire prefix API completion including RAW driver transfers, and all three output conversions. Component medians are descriptive and are not added/subtracted to derive total or transfer time. This native interval excludes Python named-pipe transport, CPU preparation/suffix and startup. The actual inspection path measures those separately.

## Complete block0 contract and retained evidence

The retained block0 is the complete **33-operator** graph, not the earlier FFN alone. Its external input is contiguous NHWC `[1,320,320,32]`, supplied as F32 containers of the frozen raw half-lift features and packed to affine U8: scale `0.027910539880394936`, zero point `127`. Its raw output is affine U16 at the same shape: scale `0.00019861667533405125`, zero point `42206` (QNN offset `-42206`). It is decoded directly to F32; no new half-rounding remedy is applied. Frozen downstream code publishes E4 for the late adapter and pools the raw value for the next encoder.

The pre-existing adaptation retains the restored clamped cubic FFN, S8 learned matrices and A8 FFN intermediates, then a U8→U16 conversion and A16 attention. Q/K use QNN L2 normalization with epsilon `1e-8`, the learned query temperature, raster keys with their matching prior, ordinary softmax (`beta=1`), U16 attention products and the affine raw residual/projection tail. The symmetric QKV/K encodings satisfy the existing matrix-B offset requirement. Recovered E4/half publication schedules, custom exponential and seeded F13 arithmetic are not restored inside this adaptation. These are established differences from the frozen reconstruction, not changes made by this milestone.

Calibration remains astronaut/coffee; camera, Chelsea and whole-night remain evaluation inputs. Historical adapted-CPU→HTP raw block0 NRMSE was `0.00836264 / 0.00801909 / 0.00579471` respectively. Historical complete block0 hostfed median/p95 was **19.45095 / 22.46061 ms**, API median `17.49565 ms`, with a separate basic device sample median `16.695 ms`. The earlier FFN-only `2.9819 ms` hostfed result is not used as block0 time. The guarded encoder alone previously measured `12.0541 ms` complete / `9.9055 ms` separate device. Neither historical section measurement is a matched prefix baseline or full-model budget. See [HTP_BLOCK0.md](HTP_BLOCK0.md) and [HTP_ENCODER1.md](HTP_ENCODER1.md); their original numerical contracts and artifacts are preserved.

## Persistent implementation and required outputs

`native/htp_prefix.cpp` owns one HTP backend. Sequential retains two contexts/graphs and their buffers; joined retains one context/graph. No CPU/GPU backend or operator fallback is loaded. Inputs change within the same process. There is no per-image graph compile, process launch, or disk middle between block0 and the encoder. Static operator-parameter tensors use the proven registered-tensor builder.

| Required raw result | Shape | U16 scale | Zero point | Consumer |
|---|---|---:|---:|---|
| block0 raw | 1×320×320×32 | 0.00019861667533405125 | 42206 | pool0 and later block30 adapter |
| block2 raw | 1×160×160×32 | 0.0022542972583323717 | 34053 | E4 skip0 for block28 |
| down0 raw | 1×80×80×64 | 0.0009808792965486646 | 42172 | E4 input of block3 |

The sequential boundary has identical frozen shape, NHWC contiguous host order, affine encoding and F32 scale bits. Both descriptors are constructed as the same default flat-buffer/RAW format. The encoder input descriptor binds to block0’s U16 host allocation: **zero application memcpy bytes**, no dequantize/requantize at that middle, two synchronous driver submissions. The 6,553,600-byte buffer remains alive through encoder completion and all external publication. The inspection process makes owning F32 copies for all three outputs and retains block0 through the late adapter; it requests another image after the current CPU suffix completes. Changing-input lifetime checks also retain prior arrays across later executions.

This is shared host storage, **not established device zero-copy**. The sequential middle has a logical 6,553,600-byte download and equal upload. Joining removes the encoder upload but must still return block0 raw externally. Logical descriptor bytes are 18,841,600 for sequential versus 12,288,000 for joined, including the external input and all required outputs. These are API buffer sizes, not physical bus counters or measured copies inside the driver.

The joined export concatenates the frozen 33 and guarded 70 operators, aliases only the encoder input to block0 raw, and retains block0 raw as APP_READ despite its internal consumer. It is **103 submitted HTP operators**, with one U8 input and three U16 APP outputs. There is no recalibration, changed weight, new normalization, new approximation, or omitted adapter/skip output. The guarded pre-pad FFN→QKV→geometric guard remains intact.

## Numerical and complete-image closure

- All 36 fresh/load × implementation × three-input × three-output comparisons match the retained actual HTP codes bit-for-bit; interfaces/encodings are checked separately. All 36 benchmark output comparisons also match.
- All external inputs are finite and have zero quantizer clipping fraction; all three required U16 outputs are finite after conversion and have zero endpoint codes on the tested inputs. This is an external clipping indicator, not proof that every internal quantizer is unsaturated.
- A separate six-output diagnostic export verifies exact zero-point codes for padded guarded QKV and normalized Q/K on all three inputs, while its three production outputs remain bitwise equal. Its additional outputs are never included in performance graphs or timing.
- Six complete loaded-path replays (both implementations × three images) match the retained head, unclipped RGB and display RGB arrays bit-for-bit. Fresh and loaded required buffers are identical, so fresh/load replay consumes the same three arrays; the fresh variants do not require rerunning identical CPU arithmetic.
- Each native correctness run rotates saved camera/Chelsea/whole-night three times, then checks them again after timing. The persistent service additionally holds prior outputs across complete suffix replays and re-executes the rotation.

The CPU suffix uses the **unchanged frozen quality.py operator expressions**, mechanically extracted only after checking its exact SHA-256. It skips the replaced blocks0–2, sets the original phase counters, binds skip0 from block2 raw and adapter from block0 raw, and uses the same remaining encoder, global blocks, merges, post block, head and composition. The generated executed suffix is retained per replay. This extraction avoids computing and discarding the legacy prefix during the measured hybrid run. Frozen `nrprobe/quality.py`, `offline.py`, `numerics.py` and weight/control code are unchanged.

Evidence: `results/htp_prefix/numerical_closure.json`, `benchmark_output_closure.json`, `border_closure.json`, `input_audit.json`, `image_closure.json`, `inspection_command_closure.json` and the actual arrays under `image_validation/`. This validates the adaptation/integration against its retained reference, not native preset-B or temporal behavior.

## Explicit saved-context lifecycle

Compile/save and load/execute are separate modes. Compilation uses the installed QNN graph API and `contextGetBinarySize/contextGetBinary`. Loading verifies the manifest and binary SHA-256, uses QNN System binary metadata to recover and validate all APP tensor interfaces/IDs, then calls `contextCreateFromBinary` with **STRICT compatibility** and retrieves the named graph. It does not rerun graph construction/finalization.

The manifest covers all extracted model stages and model manifest; original graph/spec/tensor records and static S8/U16 parameter bytes; full encodings/interfaces/layout contract; default compile/power options; executable identity; runtime DLL identities and QNN core/system API and backend build; and QNN-reported device/core, HTP architecture and capabilities. The platform reports V81 and 8 MiB VTCM; its SoC-model field is the unknown sentinel (`2147483647`), which is recorded as such. Strict backend loading remains the final device compatibility check; no unreported device identity is invented. Absolute source paths intentionally make these caches local and conservatively invalidated.

Negative tests reject changed device identity, altered encoding manifest, altered binary interface metadata, corrupt context bytes, missing cache, and stale graph bytes **before context loading**, with no rebuild. Rebuilding requires explicit compile to a new directory; existing cache directories are refused. Rejected fixtures remain isolated under `cache_negative/`.

| Graph, native API timing ms | Context/node build | Finalize | Serialize/metadata/save | Load/retrieve |
|---|---:|---:|---:|---:|
| sequential block0 | 186.965 | 4563.216 | 3.016 | 191.797 |
| sequential encoder | 8.665 | 7760.992 | 2.299 | 33.675 |
| joined prefix | 196.055 | 11305.835 | 7.403 | 219.077 |

Source verification adds about 52–62 ms per graph in these samples; loaded binary verification/metadata adds 0.84–1.80 ms. Runtime/backend startup and DLL hashing are separately retained in result.json. First **API** completion after compile was 33.890 ms sequential /41.630 ms joined; after load 33.904 /40.032 ms. These first API samples exclude packing/dequantization. The measured inspection service became ready in 0.559 s, including process creation, runtime verification and context loading; cold OS file-cache behavior was not separately tested. Context loading addresses startup, and is not counted as an inference speedup.

## Matched ABBA and memory

Promotion gates were saved in `results/htp_prefix/plan.json` before any comparison: bitwise correctness/border/lifetime closure; both paired complete medians improve by at least 5% and 1 ms; pooled p95 does not worsen more than 5%; no private-memory increase exceeding both 25% and 256 MiB. A failed numerical gate would have stopped performance work.

The one declared ABBA ran sequential, joined, joined, sequential: 180 calls per run, saved real inputs rotating each call, nine warmups, profile OFF throughout steady timing and five separate BASIC samples per run. All sampled power records show AC connected, battery saver OFF. Both paths use default QNN power settings and the same unchanged system policy. There are 360 timed calls per implementation. This is a bounded several-second interval per run, not a long thermal soak or temporal-model test.

| Run | Complete median/p95 ms | First60 → last60 median ms | Steady elapsed s |
|---|---:|---:|---:|
| 0 sequential | 32.1702 / 34.9962 | 31.3593 → 32.1897 | 5.737 |
| 1 joined | 40.6075 / 43.4897 | 40.1223 → 40.6836 | 7.282 |
| 2 joined | 40.5878 / 42.8831 | 39.8920 → 40.6386 | 7.262 |
| 3 sequential | 31.9596 / 35.5105 | 31.7142 → 31.9622 | 5.717 |

The joined candidate is 26.23% and 27.00% slower in the two pairs. Its pooled p95 also regresses by21.81%. It is rejected despite lower host memory. No further performance tuning was opened after this decision.

| Host process memory, loaded benchmark | Sequential range MiB | Joined range MiB |
|---|---:|---:|
| Private bytes after steady | 109.55–109.60 | 103.23–103.25 |
| Working set after steady | 152.81–152.86 | 134.51–134.54 |
| OS process peak working set | 154.65–154.65 | 134.84–136.34 |

These are host counters and include three saved real inputs and output correctness reference copies. Private bytes are sampled, not a true private-memory high-water counter; process peak working set is the OS counter. Available physical memory at the end of the four runs was about23.3–23.4 GiB. Fresh compilation has much higher host peaks than loading; see compile result.json. Device peak allocation and physical DDR/bus traffic counters are not available. The latency failure independently decides promotion, so no missing private-peak estimate is used to promote the graph.

Separate BASIC median accelerator event time is36.132 ms for the one joined graph. Reusing one profiling handle across the two sequential graph calls exposes only the final encoder event (9.216 ms median), so that is explicitly **not a whole-prefix device time**. No sequential device total is fabricated by summing historical samples. The fair comparison uses directly measured whole-prefix API and complete latency.

## Compiler topology evidence

A separate traced compile of the same 103-operator/three-output topology emitted `71,531` schematic instances after optimization versus 167 records before (including constants/input/output). These are partitioned compiler instances, not source-op counts or measured durations. All three trace outputs still match production bitwise. The schematic is parsed as literal data, never executed.

| Visible finalized family | Instances |
|---|---:|
| `q::ForceFormat_Crouton` | 4,942 |
| `q::flat_to_vtcm` | 3,204 |
| `q::ConvLayer.opt.activations_to_vtcm` | 9 |
| `q::ConvLayer.opt.activations_from_vtcm` | 3 |
| `q::ConvLayer.opt.weights_to_vtcm` | 33 |
| `q::NullRequant_negative_b` | 80 |
| `q::SlicePad_shape_inplace` | 17,339 |
| `q::Transpose_impl` | 2,441 |
| `q::L2Norm_opt` | 4,882 |
| `q::Softmax_Crouton` | 4,882 |

The submitted graph already includes one U8→U16 Convert. Finalized format forcing, requantization, slicing and explicit VTCM staging are visible, with example shapes/scales/types in `trace/inspection.json` and the original schematic beside it. This demonstrates neither a single fused kernel nor complete VTCM residency, and does not attribute the latency regression to a particular family. The compiler’s non-profiled joined estimate was 32,772,096 bytes spill and equal fill,61,444,096 write and55,855,104 read. These are compiler estimates, not measured physical traffic. The separate sequential contexts have their own retained estimates; they are not added or subtracted to manufacture an execution-time result. Detailed finalize events and schematic evidence were collected outside all steady timing; no new detailed execution investigation was performed.

## Complete offline run and placement inventory

The updated inspection command ran camera then Chelsea in one persistent loaded sequential process. It measures each complete image from preparation through the CPU suffix and output writes. Context startup is outside the per-image wall. CPU timings below describe this x64 Python/NumPy reference implementation on ARM64 Windows, four BLAS threads; the accelerator worker itself is native ARM64. They are not predictions for an optimized CPU/NPU implementation.

| Phase, seconds | Camera | Chelsea |
|---|---:|---:|
| Preparation/feature lift | 0.679957 | 0.645994 |
| Prefix including Python pipe copies | 0.044232 | 0.041536 |
| Suffix setup/weight validation | 0.616826 | 0.614936 |
| Remaining encoder blocks3–10 + down1–4 | 2.084349 | 1.956401 |
| Global bottleneck11–18 | 4.089485 | 4.084007 |
| Decoder19–30 and head | 6.204834 | 6.212804 |
| RGB composition | 0.001350 | 0.000682 |
| Final output writes | 0.016479 | 0.013309 |
| Complete measured image wall | 13.769064 | 13.600447 |
| Recorder/statistics/IO: nested subset | 1.324286 | 1.399046 |

The recorder row overlaps CPU phase rows and must not be added. Tiny command bookkeeping gaps remain within the measured complete wall. The pipe moves 13,107,200 input F32 bytes and 18,022,400 output F32 bytes per image; its measured interval includes native execution and transport. It is an inspection transport cost, separate from the matched native hostfed benchmark. No component-median subtraction is used to estimate it. Existing all-CPU reference timing evidence remains in `results/htp_block0/network_inventory/timing.json`; it is not treated as a new matched speedup comparison.

The full inventory below includes every component0–30, transitions, feature preparation, skips and composition. CPU block times are from the same measured camera run and are nested in its phase totals. Blocks0–2 have no isolated timing claim in this experiment.

| Stage | Output field | Backend / status | Required skip/residual output | Available timing |
|---|---|---|---|---|
| preparation | 320x320x32 | CPU reference; implemented, half lift/reset proxy | raw lift feeds U8 pack | measured complete preparation |
| block0 | 320x320x32 | HTP; frozen affine adaptation | raw0 is APP_READ, shared host encoder input and later E4 adapter; retained through b30 | included in measured prefix; no isolated claim |
| pool0 | 160x160x32 | HTP; implemented | consumes raw0 directly; no middle CPU conversion | prefix combined |
| block1 | 160x160x32 | HTP; frozen affine adaptation | state for next block; local FFN/attention residuals | included in measured prefix; no isolated claim |
| block2 | 160x160x32 | HTP; frozen affine adaptation | raw2 APP_READ; external E4 skip0 retained through b28 | included in measured prefix; no isolated claim |
| pool/down0 | 80x80x64 | HTP; implemented | raw pooling and transition; external E4 publication at down0 | prefix combined |
| block3 | 80x80x64 | CPU reference; implemented frozen BLAS/half/E4 | state for next block; local FFN/attention residuals | 397.446 ms CPU, nested in phase |
| block4 | 80x80x64 | CPU reference; implemented frozen BLAS/half/E4 | E4 skip1 retained through b26 | 435.457 ms CPU, nested in phase |
| pool/down1 | 40x40x128 | CPU reference; implemented | raw pooling, transition and E4; source skip retained | included in remaining encoder phase |
| block5 | 40x40x128 | CPU reference; implemented frozen BLAS/half/E4 | state for next block; local FFN/attention residuals | 215.617 ms CPU, nested in phase |
| block6 | 40x40x128 | CPU reference; implemented frozen BLAS/half/E4 | E4 skip2 retained through b24 | 216.923 ms CPU, nested in phase |
| pool/down2 | 20x20x256 | CPU reference; implemented | raw pooling, transition and E4; source skip retained | included in remaining encoder phase |
| block7 | 20x20x256 | CPU reference; implemented frozen BLAS/half/E4 | state for next block; local FFN/attention residuals | 144.614 ms CPU, nested in phase |
| block8 | 20x20x256 | CPU reference; implemented frozen BLAS/half/E4 | E4 skip3 retained through b22 | 144.879 ms CPU, nested in phase |
| pool/down3 | 12x12x512 | CPU reference; implemented | raw pooling, transition and E4; source skip retained | included in remaining encoder phase |
| block9 | 12x12x512 | CPU reference; implemented frozen BLAS/half/E4 | state for next block; local FFN/attention residuals | 158.632 ms CPU, nested in phase |
| block10 | 12x12x512 | CPU reference; implemented frozen BLAS/half/E4 | E4 skip4 retained through b19 | 162.814 ms CPU, nested in phase |
| pool/down4 | 8x8x1024 | CPU reference; implemented | raw pooling, transition and E4; source skip retained | included in remaining encoder phase |
| block11 | 8x8x1024 | CPU reference; implemented frozen BLAS/half/E4 | state for next block; local FFN/attention residuals | 523.763 ms CPU, nested in phase |
| block12 | 8x8x1024 | CPU reference; implemented frozen BLAS/half/E4 | state for next block; local FFN/attention residuals | 553.598 ms CPU, nested in phase |
| block13 | 8x8x1024 | CPU reference; implemented frozen BLAS/half/E4 | state for next block; local FFN/attention residuals | 496.121 ms CPU, nested in phase |
| block14 | 8x8x1024 | CPU reference; implemented frozen BLAS/half/E4 | state for next block; local FFN/attention residuals | 508.074 ms CPU, nested in phase |
| block15 | 8x8x1024 | CPU reference; implemented frozen BLAS/half/E4 | state for next block; local FFN/attention residuals | 490.634 ms CPU, nested in phase |
| block16 | 8x8x1024 | CPU reference; implemented frozen BLAS/half/E4 | state for next block; local FFN/attention residuals | 511.982 ms CPU, nested in phase |
| block17 | 8x8x1024 | CPU reference; implemented frozen BLAS/half/E4 | state for next block; local FFN/attention residuals | 495.300 ms CPU, nested in phase |
| block18 | 8x8x1024 | CPU reference; implemented frozen BLAS/half/E4 | state for next block; local FFN/attention residuals | 508.923 ms CPU, nested in phase |
| block19 | 12x12x512 | CPU reference; implemented frozen BLAS/half/E4 | consumes skip4; transition/merge only | included in decoder phase; not isolated |
| block20 | 12x12x512 | CPU reference; implemented frozen BLAS/half/E4 | state for next block; local FFN/attention residuals | 161.099 ms CPU, nested in phase |
| block21 | 12x12x512 | CPU reference; implemented frozen BLAS/half/E4 | state for next block; local FFN/attention residuals | 164.704 ms CPU, nested in phase |
| block22 | 20x20x256 | CPU reference; implemented frozen BLAS/half/E4 | consumes skip3 | 187.369 ms CPU, nested in phase |
| block23 | 20x20x256 | CPU reference; implemented frozen BLAS/half/E4 | state for next block; local FFN/attention residuals | 153.098 ms CPU, nested in phase |
| block24 | 40x40x128 | CPU reference; implemented frozen BLAS/half/E4 | consumes skip2 | 231.529 ms CPU, nested in phase |
| block25 | 40x40x128 | CPU reference; implemented frozen BLAS/half/E4 | state for next block; local FFN/attention residuals | 216.098 ms CPU, nested in phase |
| block26 | 80x80x64 | CPU reference; implemented frozen BLAS/half/E4 | consumes skip1 | 372.871 ms CPU, nested in phase |
| block27 | 80x80x64 | CPU reference; implemented frozen BLAS/half/E4 | state for next block; local FFN/attention residuals | 373.542 ms CPU, nested in phase |
| block28 | 160x160x32 | CPU reference; implemented frozen BLAS/half/E4 | consumes skip0 and raw merge seed | 662.792 ms CPU, nested in phase |
| block29 | 160x160x32 | CPU reference; implemented frozen BLAS/half/E4 | state for next block; local FFN/attention residuals | 640.615 ms CPU, nested in phase |
| block30 | 320x320x32 | CPU reference; implemented frozen BLAS/half/E4 | consumes b0 adapter; raw feeds head | 2793.589 ms CPU, nested in phase |
| decoder transitions/merges | 12/20/40/80/160/320 fields | CPU reference; implemented | consume skip4/3/2/1/0 and adapter respectively | decoder/head phase; b19 not separately timed |
| head | 320x320x4 | CPU reference; implemented | raw head retained before composition | decoder/head phase |
| composition | 128x128x3 or 320x180x3 valid | CPU reference; implemented reset composition | unclipped RGB, clip/RTZ-half display and PNG retained | measured separately |

Machine-readable versions: `results/htp_prefix/network_inventory.json` and `.csv`. Internal residuals stay within their respective block calls; only the explicitly listed skips/adapter persist across encoder/decoder sections. The retained global 1024-channel implementation remains frozen CPU reference; unresolved attention payload semantics are not investigated here.

## Reuse and next decision

From this project directory, choose a new output folder:

```powershell
.venv\Scripts\python.exe scripts\inspect_encoder1.py "C:\images\one.png" "C:\images\two.png" "results\prefix-inspection" --size 128x128
```

The default is `--implementation sequential`. `--implementation joined` explicitly selects the numerically closed rejected candidate; `--cache PATH` selects a compatible saved context root. Multiple images share one prefix process/context set while the frozen CPU remainder executes per image. Every invocation identifies the actual implementation, source/input hashes, dimensions and timing. Use a common valid size 128x128 or the tested 320x180; unsupported working fields are rejected. `--controls` additionally produces the unchanged CPU deployment and recovered-first-FFN controls, raw arrays and a comparison/difference image; these optional controls are outside per-image hybrid timing. Existing A8/control exports and the original workflow remain available with `--legacy`. The old inspection source is archived under `results/htp_prefix/frozen/inspect_encoder1.py`; only the command entry dispatch changed.

Explicit context lifecycle (new cache/output names required for compilation):

```powershell
.venv\Scripts\python.exe scripts\prefix_context.py compile --implementation sequential --cache results\my-prefix-cache --output results\compile-my-prefix
.venv\Scripts\python.exe scripts\prefix_context.py load --implementation sequential --cache results\my-prefix-cache --output results\load-my-prefix --loops 30
.venv\Scripts\python.exe scripts\inspect_encoder1.py "C:\images\one.png" results\inspect-my-prefix --cache results\my-prefix-cache
```

Local ARM64 builds use `scripts/build_htp_prefix.py` and the retained toolchain/SDK; rebuilding changes executable identity and requires an explicit new context compile. Tests and experiment entry points are `validate_htp_prefix.py`, `check_prefix_cache.py`, `check_prefix_border.py`, `benchmark_htp_prefix.py` and `inspect_prefix_graph.py`; they retain failures and refuse overwriting results. The benchmark gates and input rotation are in `plan.json`. Existing current contexts are under `results/htp_prefix/cache_service/`.

**Next specific candidate: blocks3–4 plus pool/down1**, the contiguous 80×80×64 encoder section, returning its raw/skip boundary and down1 together. It consumes the verified down0 output and adds a required skip1, giving a concrete next integration test without another backend or late-adapter lifetime redesign. Its CPU cost is available in the inventory, but no HTP speedup is predicted from it. The larger bottleneck and decoder remain substantial measured CPU costs. A further acceleration experiment is a new milestone, not started here.

Weights, calibration, encodings, frozen arithmetic/references and capture package remain fixed. This work does not establish 1080p/30 ms feasibility, native NVIDIA parity, visual quality or temporal acceptance. No NVIDIA execution, injection, custom DSP, new backend, QAT, distillation or architecture redesign occurred. The source/evidence lock records the intentionally updated CLI and the previously documented whitespace/self-hashed-console audit exceptions without modifying their protected files.

Optional CPU comparison command was exercised: deployment and recovered-first-FFN head/raw/display arrays match the retained controls bitwise. The explicit context-load CLI also reproduces all three saved input cases; see `reuse_command_closure.json`.
