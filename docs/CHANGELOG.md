# HexEn change log

## December 14, 2026

- Verified the [five-grid Preset A ladders](NPU_FFN_TUNING.md#full-preset-a-ladder-verification), including the 512 improvement and the small 640 slowdown.
- Added [exact reuse on scene returns](PRESET_B_NPU_KERNELS.md#returning-to-a-repeated-scene) in real-time Sync on A and B. Preserved valid history at partially exposed borders in opt-in reprojection.
- Added [matched QNN sessions](NPU_DEADLINES.md#matched-qnn-sessions) with separate game and source intervals, duty-frame counts, gross energy per correction and per-run checkpoints.

- Added a crystalline X tray icon, first-run setup without a model, and a right-click weight importer that stages new real-time bundles before installation.

- Added [unattended GGML attention tuning](GGUF_FULL.md) through `HexEn-Tune.cmd` or `--gguf-tune`, with a resumable local report, accuracy checks and separate device profiling.

- Extended the separate GGML path to the [complete stock A and B 1x networks](GGUF_FULL.md) at all five grids. Added matched QNN fixtures, independent operator replay and a checked comparison runner. Signed GGML NPU timing still requires a desktop run.
- Added a [separate GGUF backend prototype](GGUF_BLOCK.md) for Preset A block 0 and the four-block first encoder stage. Added checked kernel sweeps, shifted-window gathers, graph buffer reuse and batched flash attention. Hexagon is required unless a diagnostic is requested explicitly. Plain and FlashAttention paths share a common input/output layout and a saved reference can check both.
- Added the `--ggml-bench` kernel suite with four FFN schedules, three attention variants and optional QNN shape controls. GGUF files are excluded from source control and portable packages.
- Added [tray mode](../QUICKSTART.md#tray-mode) with a paused start, single-instance controls and an optional native desktop executable. The compact panel puts model selection and extra tools in expandable sections.
- Added `--finish-preseta` for the full five-grid build with verification, a single-build lock, and reversible installation.

## December 13, 2026

- The flag-free launcher prefers a matched QAIRT V81 runtime when the parent has no DSP path. Explicit runtime choices remain available.
- The panel groups models and pass counts, shows mixed resolutions with arrows and labels capture denials. Capture retries are rate-limited.
- [Windows power](NPU_DEADLINES.md#windows-power-and-capture) now includes a read-only HWiNFO fallback and a standalone diagnostic. Timed runs can opt into native sampling.
- [GGML kernel experiments](GENIEX_GGML.md) compare a pinned GenieX build with the latest upstream scheduling changes in an isolated process. The overlay stays on QNN.
- Six older test modules were combined into three around HTP boundaries, block layouts and image comparisons. Added checks for power data validity, source continuity, GGML settings and runtime selection.

## December 12, 2026, follow-up

- **DLL loading.** The overlay, native benchmark, Python launcher and conversion path ignore legacy SDK paths in session metadata. Use `QAIRT_SDK_ROOT` or `QNN_SDK_ROOT` with an absolute trusted path, a project or portable SDK installation, or the standard Qualcomm installation. Conversion also accepts `--qnn-sdk`. QNN uses one SDK per process, with restricted Windows dependency searches. FastRPC binds only the driver already loaded from the Windows DriverStore. Missing FastRPC falls back to copied buffers. Trust the installation and model source. This change does not validate arbitrary model binaries.
- **Mixed passes.** A byte-identical first grid can reuse the corresponding raw U16 result when the second grid changes. The bridge and pass two still run. See [the mixed-grid test](PRESET_B_NPU_KERNELS.md).
- **Energy.** Added [opt-in per-correction telemetry and alternating trials](NPU_DEADLINES.md#measuring-energy-in-a-game). Power sampling stays off on the normal launcher path.
- **Visual stability.** The optional [camera-pan filter](ATTENTION_AND_TEMPORAL.md) checks a fallback candidate for odd shifts. The [CPU comparison](ATTENTION_MODES.md#reference-fidelity) now includes Preset A.
- **Compiler scheduling.** Added the [A512 decoder band sweep](NPU_FFN_TUNING.md) and an opt-in `--a512-d4merge16` option for `scripts.attention_modes`. The ladder verifier checks all five resolutions, twelve preset bindings, stock U16 parity, full-resolution renders with a supplied frame list, and separate graph and chain timing.

## December 12, 2026

The original five-resolution models remain available. The default launcher keeps stock attention and the existing temporal filter. The new attention variants are separate local builds. Portable packages contain the tools to build them and no model weights.

### Gameplay and rendering

| Area | Change | How to use it |
| --- | --- | --- |
| [NPU deadline](NPU_DEADLINES.md) | Real-time Sync starts in BURST and can request duty cycling after qualifying at the source frame rate. The 60 Hz guard is on by default. Async and tiled modes suspend it. | Press **Insert** to set the rate. Use `--no-npu-deadline` for a BURST control. |
| [Preset B kernels](PRESET_B_NPU_KERNELS.md) | New W4 320 builds use two-row Swin strips. Eligible `2x_320` uses 800 µs fixed RPC polling. The same-grid bridge fuses correction and input preparation. | Older bundles retain their existing schedule. Both explicit polling flags override automatic selection. |
| [Exact reuse](PRESET_B_NPU_KERNELS.md) | Unified Sync and Async reuse the last U16 result only when all required grids match and the graph history is valid. Temporal decoding and composition still run. | Compare executed and reused calls in session telemetry. |
| [Oryon compositor](COMPOSITOR.md) | Reuse horizontal indices, gather adjacent RGB samples with NEON table lookups, restrict plain loupe work to intersecting blocks and round signed edits before addition. Capture timeouts now count toward the 500 ms idle policy. | Automatic. Corrected rounding can change pixels by one 8-bit level. |
| [Global attention](ATTENTION_MODES.md) | Added stock, narrow and clipped selection to conversion, onboarding, the launcher and model-family tabs. Explicit launch choices preserve the saved game family and preset. | Use `--attention narrow` or `--attention clipped`. Both families have local 320 and 384 builds covering five pass combinations. |
| [Temporal reprojection](ATTENTION_AND_TEMPORAL.md) | Align the previous edit and proxy on confident pans. Reject exposed borders and reset history on hard cuts. The network input stays in reset mode. | Opt in with `--temporal-reprojection`. Check for trails on independently moving objects. |

### Reliability and installation

- **Model switching.** The worker owns the session and engine together. It checks metadata before teardown, restores the previous model on failure and preserves a newer pending selection. If both loads fail, it records both errors and stops before display recovery. The live test verified rollback output, retry and clean termination.
- **First launch.** Windows ARM64 detection now uses the standard library. PowerShell handles a missing or incomplete environment and keeps setup output separate from JSON. NumPy, Pillow and SciPy remain the runtime dependencies. ONNX, ONNX Runtime and psutil load only for research operations that use them.
- **Portable builds.** Smoke tests hide the optional research stack, run the five CLI help or diagnostic paths and check prebuilt resolution. When ZIP extraction makes source files look newer, the launcher and converter compare the original source and executable hashes recorded in `bin/BUILD_INFO.json`. A local source edit can still trigger a rebuild.

### Profiling and decisions

- [Swin strips](NPU_STRIP_TUNING.md), [FFN scheduling](NPU_FFN_TUNING.md) and [QK layout](ATTENTION_MODES.md#swin-qk-and-memory) now have isolated comparisons with output checks. The alternative QK packing, strip-local projection and FFN experiments remain outside the default graphs.
- **A 320 control.** Fresh stock reached 20.929 ms versus 23.612 ms for the earlier ladder. All 24 output tensors matched. The rebuild changed context grouping, so its 11.4% latency reduction cannot be credited to the new kernel. The [comparison instructions](ATTENTION_MODES.md) include the separate control bundle.
- **B 384 fidelity.** Narrow averaged 46.70 dB versus 45.61 dB for stock on the CPU reference comparison. It was closer on 18 of 20 inputs. This is reset-frame proxy RGB. Preset A still needs a comparable image-quality study.

### Verification and limits

The final local run passed 143 tests, including the live model-switch regression, and all project health and algebraic parity checks. The unpacked ZIP bootstrapped with locally supplied wheels, resolved both prebuilt binaries without a compiler and exported a 4,111-node B 320 graph with the local QAIRT SDK. The test did not exercise a public package download.

Windows denied live desktop duplication in the overlay self-test. The power counters were unavailable. The timing and image results do not establish in-game FPS or energy savings. See the [engineering playbook](HEXAGON_V81_X2EE_DLSS5_SOTA.md) and [silicon review](SNAPDRAGON_X2_EE_SILICON_REVIEW.md) for the measurement context.
