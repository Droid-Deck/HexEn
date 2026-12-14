# Camera pans and Hexagon attention

The [global attention options and Swin results](ATTENTION_MODES.md) extend
the isolated experiments below to full-model execution and proxy RGB comparisons.

## Trying temporal reprojection

```powershell
.\HexEn.ps1 --sdk-htp --sync --threads 8 --temporal-reprojection
```

Omit `--temporal-reprojection` for the original filter. Use `--sdk-htp` when using
the local QAIRT runtime. The flag also works with `--async`. The Sync deadline
continues to follow the overlay setting. A temporal strength of zero disables
history blending. The new mode is opt-in on each launch.

The pure U16 output decoder aligns the previous **edit** and corresponding
source RGB with the current base proxy. This works for a single pass or the
combined edit after pass two. The original NPU inputs, model graphs and
asynchronous display alignment remain unchanged. No additional GPU work or
NPU execution is requested.

The decoder checks a sparse grid of normalized RGB samples. It skips the
motion search on nearly stationary frames. Otherwise it refines the existing
camera shift by up to one proxy pixel on each axis. If the stride-two
search misses a small pan, eight spread-out samples nominate one offset
within eight columns and six rows. The usual sparse RGB check must still
approve it. This fallback runs only with temporal reprojection enabled. A match must halve the
unshifted mean sum of absolute RGB differences and score below 0.06. A best
score of 0.20 or higher discards history for that frame. Other uncertain
matches keep the original unshifted filter. The local RGB gate still rejects
mismatched pixels. When a four-pixel NEON group crosses an exposed border,
each lane with valid history keeps its normal gate. Newly exposed pixels
use only the current prediction. The implementation reads only the overlap
on the same row. The ARM64 regression checks both signs of one- and
two-pixel shifts. This adds no neural executions.

This estimates one integer translation per frame. Rotation, parallax, moving
characters, static HUD elements, fades and similar-looking cuts can defeat
it. Check text and moving silhouettes for trails in the target game.

## Motion validation on Snapdragon X2 Elite Extreme

Four controlled 12-frame pans at 2880 × 1800 used two separate local scenes,
the same frames in each arm, strength 0.30 and eight threads. Each step
translated the source by two output-proxy pixels. After undoing the known
translation, we measured the mean absolute change of (enhanced RGB minus
source RGB) over an interior crop. Lower values indicate steadier edits.
They do not establish sharpness or eliminate the possibility of lag.

| Preset | Step | Original, 8-bit levels | Aligned | Reduction |
| --- | ---: | ---: | ---: | ---: |
| B 1x_320 | +18 px | 0.650 | 0.503 | 22.6% |
| B 1x_320 | −18 px | 0.765 | 0.537 | 29.8% |
| B 2x_320_384 | +15 px | 0.917 | 0.762 | 16.9% |
| B 2x_320_384 | −15 px | 1.006 | 0.769 | 23.6% |

Each pan ended with a cut to a different scene. All four aligned outputs
on that frame matched a fresh render byte for byte. With the flag off,
120 frames matched the preceding portable build across B 1x_320, B 2x_320_384
and A 1x_512, including simulated async cadence.

A follow-up on B narrow used eight frames per pan, an interior crop,
two local scenes and the same 0.30 strength. For 1x 320, the odd three-pixel
proxy translations (+27 and -27 display pixels) reduced variation from
0.823 to 0.696 and 0.697 to 0.531. Mixed 320 to 384 at +15 and -15 pixels
went from 1.007 to 0.847 and 0.966 to 0.744. All four cuts matched fresh
renders. These comparisons measure the whole opt-in filter against the
default. The ARM64 test separately checks odd shifts of three and seven
columns combined with five rows in either direction.

For repeated tests, use the native `--render-batch` job fields
`"temporal": 0.30`, `"reset_temporal_per_frame": false` and
`"temporal_reprojection": true` or `false`. The weight-free tests in
`tests/compose_neon.cpp` cover signed motion, borders, scalar tails,
occlusion, stationary frames, reset and cuts.

Four paired Sync replays of the positive B 1x_320 pan alternated test
order at 120 Hz, with one second of warmup and four seconds of sampling
per run. The deadline was disabled to hold power policy constant. Median
enhanced throughput was 120.0 FPS both ways. Median per-run p95 correction
age was 8.214 ms originally and 8.241 ms aligned. These short headless
runs overlapped an offline graph compile. They cannot establish an
in-game speedup, battery savings or a zero-cost guarantee.

Separate 2x_320_384 headless replays confirmed the 60 Hz Sync deadline
and the suspended Async deadline with reprojection enabled. The live
self-test passed the resolution matrix and sync/async parity. Windows
denied desktop duplication (0x80070005), so live presentation, panel
ordering and static-screen behavior still need an interactive check.

## Profiling attention

```powershell
.\.venv\Scripts\python.exe -m scripts.profile_npu_attention --sdk-htp --target both --runs 1000
```

Requires locally compiled unified graphs and the SDK. Use `--target b384`
or `--target a512` for a single family. The default uses four synthetic
probes. To include local frame data, add `--frames-list` followed by a text
file listing one 2880 × 1800 BGRA path per line. Relative paths resolve
against that file's directory. Temporary graph contexts and tensors are
discarded after the run. Logs and aggregate reports remain under
`results/attention/<target>/`. Preset A compilation can take several minutes.

The profiler isolates the first b00 Swin head and strip and the first
global block (B b11, A b31). It compiles the dependencies up to the
scores and replays those values through separate NPU graphs. The clipped
variant adds ReluMinMax in pre-temperature units at approximately ±6 for
Swin or ±3 for global attention. The narrow global variant changes the QK
output encoding so saturation occurs at the existing MatMul boundary.
Its logits are recomputed from the preceding layers. No production
exporter or installed bundle is modified.

The comparison uses 512 sampled rows per input and the CPU reference
arithmetic on dequantized stock scores. Window attention uses the physical
summation order. Global attention publishes exponentials and normalizes
after multiplication by V, so the metric compares effective weights
before V and omits product rounding. It does not measure final image quality.
The narrow variant also changes score rounding relative to the stock scores.

Mean sum of absolute weight errors per row on 20 frame-derived inputs
(10,240 rows per case, excluding the four synthetic inputs)

| Probe | Stock | Clipped | Narrow |
| --- | ---: | ---: | ---: |
| B 384 window | 0.03915 | 0.03900 | — |
| B 384 global | 0.11995 | 0.03655 | 0.04052 |
| A 512 window | 0.04348 | 0.04810 | — |
| A 512 global | 0.10447 | 0.02283 | 0.02263 |

Median isolated execution time in microseconds on Hexagon V81, 1,000
iterations with fixed power votes and zero-copy ION

| Probe | QK | Bias | Softmax | PV | Full core | Clipped core | Narrow core |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B 384 window | 202.5 | 95.7 | 63.1 | 106.6 | 203.3 | 204.7 | — |
| B 384 global | 57.9 | — | 36.6 | 46.9 | 66.8 | 76.9 | 71.7 |
| A 512 window | 322.4 | 192.5 | 138.3 | 190.6 | 435.2 | 448.3 | — |
| A 512 global | 64.9 | — | 51.4 | 47.1 | 73.3 | 82.8 | 76.7 |

Each isolated graph incurs dispatch and boundary traffic. Individual
times cannot be added to predict fused latency. The full core includes
QK, optional bias, normalization and PV in one graph. The global variants
improved reference agreement but both took longer in this isolated test.
Use the whole-model measurements above when choosing an overlay bundle.
