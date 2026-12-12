# Hexagon power scheduling at a fixed frame rate

The overlay enables the deadline guard at **60 Hz** by default on unified,
real-time Sync presets. Launch normally with `.\HexEn.ps1`. The guard
always starts in BURST. It can request duty cycling when the measured
work fits the budget. Energy savings have not been measured.

## In-game controls

Press **Insert** and use the **NPU deadline** checkbox. Click the Hz button
to cycle through common source rates. Clicking the rate also enables the
guard. Set the actual game rate, which can differ from the display refresh
rate. The overlay saves changes with its preferences and pinned profiles.
Old profiles inherit the global setting. Command-line rate overrides apply
to the current launch until changed in the panel.

| Panel status | Meaning |
|---|---|
| BURST | Running at the usual active setting while checking for enough headroom. |
| Duty | The driver accepted the duty-cycle request. |
| Fallback | Timing regressed or a duty vote failed. BURST remains the target. |
| Idle or Paused | The source is idle or enhancement is paused. |
| Async or Tiled | The guard is suspended. Switch back to real-time Sync to resume. |
| Off or N/A | The guard is disabled or the power interface is unavailable. |

For a custom rate or a one-launch opt-out, run one of these commands.

```powershell
.\HexEn.ps1 --npu-deadline-hz 90 --preset 2x_320 --threads 8
.\HexEn.ps1 --sync --no-npu-deadline
```

The rate flag accepts integers from 15 through 240 Hz and selects sync
mode. It does not pace the game, skip frames or change model precision.
Changing rates starts a fresh qualification window. Turning the guard off
restores BURST during active frames and leaves the separate idle policy
enabled. Use `--sdk-htp` to select the SDK runtime for a local comparison.

## How it works

1. The overlay begins at the existing maximum BURST setting. It measures
   32 actual sync inferences from frame processing through composition.
   Reused corrections do not qualify. The timing excludes display waits,
   upload and scanout, so this is a processing budget within the overlay.
2. All 32 must fit the budget, with at least 0.75 ms left at the second
   slowest sample. The overlay then requests QNN DCVS V3 duty-cycle mode.
   The bus and core retain MAX as the target and ceiling. The minimum
   becomes SVS2 and sleep is permitted. The driver manages the gaps.
   FastRPC polling, HMX timeout, the two-pass chain and image math remain
   unchanged. There is no extra timer or new worker.
3. Two misses in a 32-inference window restore BURST immediately. At each
   window boundary, mean QNN time more than 0.20 ms above the baseline or
   processing p95 more than 0.50 ms above it also triggers fallback.
   A fallback stops new trials until the preset, rate or mode changes,
   or the idle policy resets the guard.
   The existing 500 ms idle policy takes precedence.

Use `power_audit.deadline` in session JSON to check accepted transitions,
vote errors, fallback status and the fraction `duty_frames / inference_frames`.
The counts cover actual inferences after replay warmup. Entry and exit
counts and switch time include warmup. A successful vote means the driver
accepted the request. It does not measure clock residency or watts.
For headless sync replay, `sync_replay.over_budget` compares all completed
frames including control overhead against the requested replay interval.

## X2 Elite Extreme measurements

QAIRT 2.53 SDK HTP, Preset B `2x_320`, 2880×1800 native composition,
eight threads, 800 µs polling, 20 changing frames with no reuse, 60 Hz.
The final four runs used guarded / BURST / BURST / guarded order, two
seconds of warmup and ten seconds measured per run. Timings are the
means of the two run statistics for each configuration.

| Metric | BURST | Guarded |
|---|---:|---:|
| Fresh effects per second | 60.00 | 60.00 |
| Median QNN pair time | 12.755 ms | 12.753 ms |
| p95 QNN pair time | 13.149 ms | 13.124 ms |
| p95 processing time | 15.79 ms | 15.70 ms |
| Frames over 16.67 ms | 7 / 1,200 | 3 / 1,202 |
| Process CPU time per effect | 13.61 ms | 12.47 ms |
| Coordinator CPU time per effect | 2.76 ms | 2.72 ms |

The driver accepted both requests. Duty mode covered 601 and 231 frames
respectively, 832 of 1,202 combined. The second run fell back to BURST.
These figures compare complete policies, including fallback. The earlier
seven-second rounds in reverse order showed **3.9% higher** process CPU
time per effect with the policy. The final rounds showed **8.4% lower**
CPU time. The small sample and unavailable NPU and SoC power rails do
not establish a consistent CPU or energy saving.

With a 120 Hz target on the same pair, all 193 measured inferences
exceeded the 8.33 ms budget. The controller stayed at BURST. A separate
60 Hz single-pass 320 run qualified and completed all 181 measured frames
in duty mode without a miss. The parity fixture compared eight sync
frames each on Preset B `1x_320`, `2x_320`, `2x_320_384` and Preset A
`2x_320`. All 32 matched byte for byte under the accepted duty vote.

Two alternatives stayed out of the build. Explicitly switching DCVS down
and up around every frame cost 2.03 ms per pair of votes and missed 228 of
231 processing deadlines. Combining the guard with 400 µs fixed polling
raised mean run p95 processing time from 15.62 to 15.87 ms.

## Reproduction

The December 12 default-on smoke test used a four-second measured
window after one second of warmup with 20 changing inputs. At 60 Hz
the SDK replay of B `1x_320` recorded 241 duty frames out of 241
inferences and no misses. The same input cadence with a 120 Hz budget
and B `2x_320` missed all 241 deadlines and never entered duty mode.
Async and the explicit opt-out made zero duty requests. The
`repeat_equiv` fixture also checked the return to BURST on B `1x_320`,
B `2x_320`, B `2x_320_384` and the staged A `2x_512` trial. The driver
accepted both transitions, and each sync sequence matched all eight
reference frames. The compiler was active during these functional
checks. Use separate, unloaded runs for latency comparisons.

From the source workspace with the local replay corpus, the sustained
benchmark includes a matched pair for testing with Windows Energy Meter
access. Its concurrent D3D11 workload and fast composition differ from
the native headless timing experiment above.

```powershell
.\.venv\Scripts\python.exe -m scripts.benchmark_sustained_session --headless-replay --seconds 90 --threads 8 --preset 2x_320 --arms sync sync_deadline_60
```

For the native timing comparison, pass a list of distinct local 2880×1800
BGRA files to `--bench-sustained-replay`. Repeat with the deadline flag
replaced by `--no-npu-deadline` and a separate output path. The native executable needs the same
runtime environment as the launcher.

```powershell
& bin\universal_hexagon_overlay.exe --config models\dlss5_presetb_unified --threads 8 --preset 2x_320 --native --sync --npu-deadline-hz 60 --bench-sustained-replay frames.txt --no-synth-pan --replay-hz 60 --warmup-seconds 2 --session-seconds 10 --session-log guarded.json
```

The short `--verify-energy-candidates repeat_equiv` fixture with the
deadline flag directly requests duty mode on the candidate sync path so
that output parity is checked under the real vote. Live operation always
requires the full qualification window.
