# ARM64 composition and NPU idle behavior

## Independent image controls

**Image** tunes the signed RGB edit on the display side after local alignment. For edit `E`, compute `Y = (R + 2G + B) / 4`. A separable [1, 2, 1] / 4 blur with replicated borders gives broad light `L`. With gains expressed as fractions, the output edit is `lighting × L + detail × (Y − L) + color × (E − Y)`. The highlight guard attenuates positive components in proportion to the strongest source proxy channel from 80% to white. Negative components stay unchanged. The original compositors still apply strength, boost, surface confidence and final rounding. HUD Guard, split and diagnostics follow composition.

The neutral path skips the filter. Each active band uses one RGB row and one vertical luma row. Scratch is overwritten as each row enters the Surface Match or RGB-JBU cache. There is no additional thread-pool launch, full-screen pass or neural dispatch. Image changes are excluded from inference keys. The Windows self-test verifies repainting and restoring the image on a held frame without new inference in Sync and Async.

Run `.\.venv\Scripts\python.exe -B -m tests.test_compose_neon --image` on Windows ARM64. This benchmark alternates 300 timed runs of each synthetic composition after warmup, using 2880×1800 and eight threads. The active settings are 115% lighting, 80% color, 135% detail and 65% highlight guard. These times cover composition alone.

| Grid | Compositor | Neutral median / p95 ms | Tuned median / p95 ms |
| --- | --- | ---: | ---: |
| 384×224 | Surface Match | 0.662 / 0.732 | 0.676 / 0.755 |
| 384×224 | RGB-JBU | 1.165 / 1.227 | 1.184 / 1.244 |
| 512×288 | Surface Match | 0.692 / 0.777 | 0.721 / 0.794 |
| 512×288 | RGB-JBU | 1.194 / 1.254 | 1.221 / 1.289 |

The optional `image` object in each `--render-batch` job accepts integer percentages for `lighting`, `color`, `detail` and `highlights`. Defaults are 100, 100, 100 and 0. The same values are stored in preferences and app profiles.

## What changed

The display thread prepares the horizontal indices for each group of four output pixels once per frame. In Surface Match and RGB-JBU, a contiguous NEON LD3 plus byte-table lookups gathers the neighboring RGB samples. Groups spanning more than four grid columns retain the general gather. Loads stay within the source row even with a motion shift. The plain loupe computes only aligned blocks that intersect the lens and keeps the existing opaque copy and outline. HUD Guard and X-Ray retain full-row processing.

Both compositors now round the signed correction to the nearest integer, with ties to even, before saturating the sum with the original byte. Previously, adding a small correction to a bright source in FP16 could turn nearby values into artificial half-integer ties. The change intentionally affects pixel values. The grid, taps, network precision, history, and boost stay unchanged.

The overlay now counts WGC and DXGI timeouts and cached view-only updates toward the existing 500 ms idle threshold. Pending async work or an undisplayed result postpones relaxation. Sync view-only updates reuse the cached edit without requesting a burst. A new inference still takes the active path. The timer test covers timing and reset behavior independently of the driver.

## Paired measurements on Snapdragon X2 Elite Extreme

Each row compares the original and revised compositor on identical synthetic data using the same worker pool in one process. After 120 warmup calls, each implementation ran 1,100 frames in groups of 10 with the order reversed after each pair. The loupe was centered with half-width 180. All times include worker synchronization. The two display sizes use different grid sizes, so compare within rows. Cycle counts come from QueryProcessCycleTime across the process and serve as a CPU work estimate.

| Display and grid | Threads | Mode | Median ms, old → new | p95 ms, old → new | Million cycles/frame, old → new |
|---|---:|---|---:|---:|---:|
| 2880×1800, 384×224 | 8 | Surface Match | 0.766 → 0.670 | 0.943 → 0.824 | 12.38 → 10.81 |
| 2880×1800, 384×224 | 8 | JBU | 1.383 → 1.225 | 1.654 → 1.479 | 23.10 → 20.32 |
| 2880×1800, 384×224 | 8 | Surface Match loupe | 0.811 → 0.296 | 1.008 → 0.365 | 13.74 → 4.96 |
| 2880×1800, 384×224 | 8 | JBU loupe | 1.425 → 0.328 | 1.826 → 0.419 | 24.81 → 5.43 |
| 1920×1080, 640×360 | 8 | Surface Match | 0.595 → 0.372 | 0.711 → 0.455 | 9.98 → 6.10 |
| 1920×1080, 640×360 | 8 | JBU | 0.942 → 0.688 | 1.163 → 0.843 | 15.98 → 10.89 |
| 2880×1800, 384×224 | 4 | Surface Match | 1.355 → 1.157 | 1.490 → 1.270 | 11.63 → 9.99 |
| 2880×1800, 384×224 | 4 | JBU | 2.542 → 2.176 | 2.717 → 2.350 | 22.22 → 19.09 |
| 1920×1080, 640×360 | 4 | Surface Match | 1.088 → 0.655 | 1.202 → 0.749 | 9.55 → 5.63 |
| 1920×1080, 640×360 | 4 | JBU | 1.716 → 1.048 | 1.856 → 1.153 | 15.10 → 9.21 |

Eight threads still gave lower latency. Four used fewer aggregate CPU cycles. Leave thread selection unchanged until rail measurements are available.

## Reference checks

| Fixture | Samples per mode | Surface Match mismatches, old → new | JBU mismatches, old → new |
|---|---:|---:|---:|
| Grayscale ramp with small signed edits | 131,072 | 5,448 → 0 | 5,448 → 0 |
| Textured gradient with a hard edge and spatially varying edits | 691,200 | 42,940 → 5,601 | 40,446 → 6,773 |

The scene compares individual output channels with an independent double-precision implementation. The worst error was one 8-bit level in both versions. The fast and legacy gather paths agree byte for byte under the new rounding rule. The clipped loupe also matches a full-frame composition followed by the loupe pass. These checks measure numerical fidelity only. Game-specific perception, temporal stability, and similarity to the teacher require separate evaluation.

## Running the checks

From the source root on Windows ARM64 with the overlay compiler available, run the following to test the current kernels and time 450 frames per case with eight threads. The probe needs no model, captured frames, or QNN session.

~~~powershell
.\.venv\Scripts\python.exe -m tests.test_compose_neon 450 8
.\.venv\Scripts\python.exe -m scripts.verify_project_health
~~~

## Live Hexagon follow-up

The isolated timings above exclude capture, NPU execution, and presentation. The original portable and rebuilt executables failed on the default runtime path during context creation. A model-free test isolated the failure to device startup. FastRPC returned `0x80000406` and the process exited with `0xC0000005` after attempting the user-driver fallback. The same QAIRT 2.53 installation with the SDK V81 library and its Windows catalog passed the model-free test. This leaves the precise cause of the driver-path crash open.

With the SDK runtime selected only for the test processes, both existing bundles loaded without conversion. For the first graph, Preset B had 6.515 ms median execution before idle and 6.549 ms after restore. Preset A had 23.347 ms before idle and 23.438 ms after restore. Both accepted the power votes. Both passed the eight-frame synthetic `e5_e6_equiv` check for `2x_320_384`, including the six full and split composition cases. This tests equivalence of the fast and legacy paths with the revised quantization rule.

The table below compares the previous portable executable and rebuilt source using the same SDK runtime. Four headless replays ran in original, revised, revised, original order with two seconds of warmup and seven measured seconds each. Each replay used six synthetic panning 2880×1800 BGRA frames, 120 Hz input pacing, asynchronous Preset B `2x_320_384`, RGB-JBU, eight CPU threads and 1,000 µs polling. Values are averages of the two run summaries per build.

| Metric | Original | Revised |
|---|---:|---:|
| Median composition | 1.759 ms | 1.558 ms |
| Median two-pass QNN time | 15.374 ms | 15.382 ms |
| Fresh corrections per second | 60.14 | 60.05 |
| p95 correction age | 35.78 ms | 35.38 ms |

The two-pass NPU workload limited fresh correction cadence. Windows Energy Meter counters were unavailable. Desktop capture delivered zero frames and Desktop Duplication returned `0x80070005`, so live display pacing, capture-dependent bypass and resume, and joules per frame remain unverified. See the quickstart for the per-launch SDK option.
