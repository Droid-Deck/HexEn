# Calibrating Auto on the local machine

The pipeline tuner evaluates completed corrections on the installed graphs. It does not compile a ladder, change weights or switch Auto on. For graph scheduling, see [strip tuning](NPU_STRIP_TUNING.md).

## Run a calibration

Start with a real-time Preset B bundle. Close other heavy applications and keep the same power source throughout. These examples run on synthetic frames at 2880 × 1800. The first lists the valid choices. The second measures them in forward and reverse order.

```powershell
.\HexEn.ps1 --tune-pipeline --list
.\HexEn.ps1 --tune-pipeline --native --boost 1.35 --presets 2x_384_512 2x_512 --strategies off first balanced --min-fresh 38 --max-age 56 --rail SOC --seed 46
```

Read the printed run folder under `results/pipeline`. Each run has `runs.json` for individual measurements and `report.json` for the ranking. Repeat the comparison with a second seed before installing. Keep the reference, rates, gates and image controls fixed. Use `--stress` separately to exercise scene-cut rejection. A run with no passing candidates exits with code 2.

```powershell
.\HexEn.ps1 --tune-pipeline --native --boost 1.35 --presets 2x_384_512 --strategies off first --centers 45 60 --min-fresh 38 --max-age 56 --rail SOC --seed 93
.\HexEn.ps1 --tune-pipeline --install-report results\pipeline\run-EXAMPLE\report.json
```

Replace `run-EXAMPLE` with the chosen run. Alternatively, append `--install` to the measurement command. Installation requires at least two rounds of six seconds or more with a common energy source. It atomically replaces one local profile per model key. Any previous version is saved as `.json.bak`. For rollback, close HexEn, move the numbered JSON file out of `results/pipeline` and optionally restore its backup. Run folders and profiles are excluded from portable builds.

## Use the result

Restart HexEn. Match the tested settings and turn on **Tools → Auto**. For the example above choose Preset B, any real-time 2× preset, Native, 1.35× boost, Async and Local motion. Leave the NPU cap off. **Auto: CAL** means a measured choice is active. **Auto: ON** uses ordinary Auto. To take over, turn Auto off or pick a preset manually. Editing the calibrated sampling geometry also leaves Auto. Preview and outline stay available.

- The model key includes the manifest, sampled compiled context, context and runtime timestamps, and processor information. Recalibrate after changing builds, drivers, power plans or cooling. The key is only a cache hint.
- Auto checks AC or battery, frame dimensions, 1× or 2×, worker count, Sync or Async, Native or Fast, boost, motion, reprojection, NPU cap and Sync deadline. It expects 100% strength, neutral image controls, temporal 0.30, HUD Guard off and standard pair timing. It leaves stored manual sampling settings intact. Tiled still-image presets and `--no-prefs` skip calibration.
- Rows are sorted by score. A fallback must have at least 8% lower measured p95 age. Two consecutive over-budget windows step down. Eight clean windows with measured headroom allow a step up. Each window needs one second and at least 20 presents. Prolonged overload on the last choice returns control to ordinary Auto until the conditions change or Auto is cycled. Idle gaps reset the streaks.
- The replay rate is a test target. HexEn does not detect a game's target frame rate. Live feedback uses correction age and rejection. It does not poll energy sensors in the rendering loop.

## Preset B trial on Snapdragon X2 Elite Extreme

The 120 Hz command above set a delivery floor of 38 fresh corrections per second and a p95 age ceiling of 56 ms. Uniform 2×512 had the lowest image error on seed 46 (2.37), but missed both delivery targets at 33.29 fresh/s and 60.60 ms. First-pass Step on 384 → 512 ran 320 → 512 and kept the motion grid uniform. It reached 44.98 fresh/s at 60% center. The second sweep on seed 93 tested the center size.

| 384 → 512, seed 93 | Fresh/s | p95 age | SoC mJ per fresh | Weighted error |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 40.63 | 52.32 ms | 578.3 | 3.251 |
| Step, 60% | 44.88 | 52.02 ms | 522.0 | 2.890 |
| Step, 45% | 44.86 | 52.03 ms | 515.9 | 2.838 |

Repeating the two Step settings on seed 46 also favored 45% (45.08 fresh/s, 506.0 mJ, error 2.886). Both sweeps used AC power, eight workers, Native, 1.35× boost, Async with Local motion, and no cap. Values are medians of two 11-second measurements per choice in opposite orders, each after two seconds of warmup. Suppression was zero in the table. An earlier high-contrast stress run with fast random edges triggered heavy suppression and qualified no choices.

The 45% result is a starting point for a moving scene. The small differences between center widths may vary by content. Uniform 2×512 remains useful when fidelity takes priority. Replay omits real game load, Windows capture and display presentation. The numbers do not predict game FPS, battery life or end-to-end input latency.

## Add an overload fallback

A 45% and a 60% center at the same graph sizes took almost the same time. Auto needs a genuinely faster choice to step down. The optional `--fallback-age` flag adds a separate, stricter age target. The normal fidelity gate still chooses the primary. Each fallback target applies the same tolerance relative to the most accurate candidate meeting that tighter deadline. A fast tier may therefore be visibly softer. Omit the flag for one shared quality threshold.

```powershell
.\HexEn.ps1 --tune-pipeline --native --boost 1.35 --rail SOC --presets 2x_384_512 2x_384 2x_320_384 2x_320 --strategies first off --centers 45 --min-fresh 38 --max-age 56 --fallback-age 40 --seed 46
```

The local Preset B run selected Step at 384 → 512 (working grids 320 → 512) and Step at 384 → 384 (320 → 384) under load. Synthetic p95 age changed from 51.97 to 36.09 ms. Weighted error rose from 2.89 to 4.32. The game started during the calibration sweep, so background power varied substantially. Use a quiet desktop when repeating it. After reviewing the report, install it as described above.

## Measure a game

Start a borderless game, close other HexEn instances, and leave the game in a reproducible scene with motion. Use a title that identifies one window. This example assumes the previous calibration has been installed. Keep the scene and camera as consistent as possible through the automatic restarts.

```powershell
.\HexEn.ps1 --qnn-session --title "Kingdom Come: Deliverance II" --preset 2x_384_512 --boost 1.35 --threads 8 --arms bypass pipeline_uniform pipeline_auto --seconds 12 --rounds 2
```

These two pipeline modes use Native, Async, Local motion and the original system capture interval. The timed Auto run reads only the calibration with saved preferences disabled. The session runner hides the panel, does not save images and alternates the test order. Inspect `summary.md` in the printed run folder. The calibrated frame counts show how much of a run actually used each grid. The [PresentMon service client](NPU_DEADLINES.md) measures the game's process separately. If the trace is unavailable, use the capture statistics only for diagnosing the overlay.

### KCD II on Snapdragon X2 Elite Extreme

At 2880 × 1800 on AC power the first profile exhausted its only effective choice after roughly four seconds. The comparison below used the new two-tier profile. It averaged two 12-second measurements per mode, alternating uniform, Auto, Auto, uniform. The game ran around 29 FPS. The earlier bypass runs measured 27.91 and 28.33 FPS in a separate sequence.

| Metric | Uniform 384 → 512 | Calibrated Auto |
| --- | ---: | ---: |
| Game FPS, PresentMon | 28.69 | 28.68 |
| Game frame interval p95 | 37.51 ms | 37.43 ms |
| Correction age p95 | 70.02 ms | 58.41 ms |
| Fresh corrections per second | 17.51 | 18.47 |
| NPU power | 3.17 W | 2.40 W |
| SoC power | 45.53 W | 44.21 W |
| NPU energy per fresh correction | 181.0 mJ | 130.1 mJ |

Auto used 320 → 512 for 135 presents and 320 → 384 for 616, with two startup presents outside calibration. The improvement involved reducing second-pass detail for most frames. Neither mode suppressed any corrections. The 56 ms target was still missed. Correction age starts at host processing and ends when Present returns. Too few source timestamps were available for an end-to-end latency claim. This short test measures one scene and does not establish battery-life gains or equivalent visual fidelity.

## Window capture timing

The [Capture panel](../QUICKSTART.md#window-capture-timing) now defaults to **Async only**. On supported systems HexEn requests a [Windows Graphics Capture minimum update interval](https://learn.microsoft.com/en-us/uwp/api/windows.graphics.capture.graphicscapturesession.minupdateinterval) of 1 ms for an Async window. This sets the minimum gap Windows allows between updates. Frame availability still depends on the game and the desktop. Whole-display capture and DXGI keep system timing.

### Repeat the comparison

Keep the game window and camera motion consistent. The first command holds both grids fixed. The second requires the installed two-tier calibration above. Both reverse the order in round two.

```powershell
.\HexEn.ps1 --qnn-session --title "Kingdom Come: Deliverance II" --preset 2x_384_512 --boost 1.35 --threads 8 --arms pipeline_fast pipeline_uniform --seconds 12 --rounds 2
.\HexEn.ps1 --qnn-session --title "Kingdom Come: Deliverance II" --preset 2x_384_512 --boost 1.35 --threads 8 --arms pipeline_auto_fast pipeline_auto --seconds 12 --rounds 2
```

`pipeline_uniform`, `pipeline_auto` and `pipeline_wake` explicitly use system timing so previous results remain reproducible. `pipeline_fast` forces the short interval and `pipeline_auto_fast` uses the new Async default. Interval comparisons require Window WGC captures for both sides. The fast runs must report 10,000 Windows ticks (1 ms). Check the system minimum too. A machine that already uses 1 ms offers no difference to test.

### KCD II results with calibrated Auto

Snapdragon X2 Elite Extreme on AC, 2880 × 1800, Preset B, Native, Local motion, 8 workers, boost 1.35. The window reported 16 ms before the request and 1 ms after. Each column averages two 12-second runs per policy, including the per-run p95 values. The order was 1 ms, system, system, 1 ms. PresentMon measured the game separately.

| Metric | System | 1 ms |
| --- | ---: | ---: |
| Game FPS | 29.00 | 29.03 |
| Game frame interval p95 | 37.34 ms | 37.19 ms |
| GPU readback wait (Map) p95 | 13.33 ms | 1.18 ms |
| Host dispatch p95 | 21.34 ms | 6.84 ms |
| Correction age p95 | 57.19 ms | 47.65 ms |
| Fresh corrections per second | 17.92 | 26.24 |
| NPU power | 2.45 W | 2.80 W |
| SoC power | 44.12 W | 43.01 W |
| Gross NPU energy per fresh correction | 136.70 mJ | 106.67 mJ |
| Gross SoC energy per fresh correction | 2465.98 mJ | 1638.38 mJ |

Both 1 ms runs cleared the 56 ms age target (48.09 and 47.21 ms). The system runs reached 56.99 and 57.39 ms. Across both runs, dispatch took longer than 12 ms for 17 of 687 new frames with the short interval and 92 of 633 with system timing. Redraws fell from 133 to 34. No edits were suppressed.

Auto changed grids during the tests. The second 1 ms run stayed at 320 → 512 for every calibrated frame, while the system runs used 320 → 384 most often. More frequent corrections raised average NPU power even as energy per correction fell. This short comparison cannot establish battery life or equal image quality.

A separate fixed 384 → 512 comparison also reduced Map p95 in both rounds, from 16.21 and 16.55 ms to 0.89 and 1.05 ms. Correction age reached 67.66 and 47.98 ms with the short interval, missing the target once. Higher GPU priority, separate graphics devices, delaying redraws and extra buffering gave no consistent advantage.

### Check the capture routes without a game

On an interactive Windows desktop with the local Preset B bundle, run the synthetic DX11 test. It opens temporary 960 × 540 windows and logs counters only.

```powershell
$env:HEXEN_TEST_DX11_BUNDLE = 'models\dlss5_presetb_unified'
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_dx11_capture.py -v
```

All eight cases used Window WGC on the test machine. Both legacy discard and flip presentation reported 16 ms in default Sync, 1 ms in default Async, 16 ms in Async with System selected and 1 ms in Sync with Always selected. Other hosts may lack interval control or use a monitor fallback.

### Reading the stage timings

The report separates the wait for a new frame from acquisition, copy, CPU read access (Map), host processing, composition, upload and Present. Each stage has its own distribution. Adding the p95 values would mix different frames. Dispatch ends when Present returns. Correction age follows the correction in use, which can be older than the current dispatch.

Windows sometimes timestamped frames several milliseconds ahead of the host clock. The report shows the signed offset and omits capture lead and source age when fewer than 80% of successful, unsuppressed presents have valid samples. These KCD II runs did not reach that threshold. None of the timings measure input-to-display latency.

New logs also track the original input age across redraws and the delay from publishing an Async correction to its first accepted Present return. These counters were validated on synthetic windows after the game trials. Older logs show a dash for missing fields.

## Adaptive capture

The [window timing options](../QUICKSTART.md#window-capture-timing) are independent of calibrated Auto. **Async only** remains the default. **Adaptive** and **Eco** are experimental and start with the same 1 ms Async window request. They leave Sync, DXGI and whole-display capture alone.

### Neon Abyss 2 at high refresh

A separate AC test used Preset B, calibrated Auto, Native, Local motion, 1.35 boost and eight workers at 2880 × 1800. Only the four uninterrupted 12-second runs were counted. Their order was 1 ms, System, System, 1 ms. These numbers compare the two fixed policies before adding Adaptive and Eco.

| Mean of per-run values | System | Async only |
| --- | ---: | ---: |
| Game submissions/s | 161.31 | 158.27 |
| Estimated game frames displayed/s | 119.04 | 117.99 |
| Successful overlay presents/s | 57.85 | 116.48 |
| Fresh neural corrections/s | 51.29 | 52.80 |
| Fresh correction age p95 | 51.91 ms | 40.60 ms |
| Age of all accepted corrections p95 | 56.21 ms | 53.67 ms |
| GPU readback p95 | 4.55 ms | 4.53 ms |
| NPU power | 4.29 W | 4.31 W |
| SoC power | 34.09 W | 38.71 W |

More opportunities to display a correction helped its first presentation. The extra work cost 4.62 W on the SoC rail. Auto varied the working grids and motion varied during play. These short trials cannot establish a change in game frame rate. The 1 ms runs suppressed 20 and 3 edits, versus 0 and 1 on System. The original counters cannot identify the cause.

The rate table now distinguishes game submissions, game frames reaching the display, successful HexEn presents and newly computed corrections. The game display estimate uses the time span between displayed frames from PresentMon, omits dropped submissions and requires complete display timings with at least 80% session coverage. A correction can cover several overlay frames.

### How pacing works

- **Adaptive** limits high rates on battery. **Eco** also does so on AC. Unknown power status keeps Adaptive at full rate. Power is sampled at most once a second.
- Two consecutive windows of at least 750 ms averaging 90 or more capture arrivals/s trigger a 16 ms minimum. A window below 45/s, a gap longer than 150 ms or a return to AC in Adaptive restores the 1 ms request on the next observed update. The gap between thresholds prevents repeated switching at 60 Hz. The controller counts host arrivals, excluding redraws.
- HexEn changes the minimum in the existing window session and checks the returned interval. A failed change stops further attempts for that attachment. The Capture panel reports the actual minimum when available.
- For Async unified models these modes can consume the pending correction on the first repeated frame instead of submitting the same sampled image again and waiting up to 35 ms for it. A changed view, snapshot, Sync or model change retains the normal processing path.

A synthetic 960 × 540 DX11 window alternating full-rate animation and slower motion produced three confirmed interval transitions in Eco. Adaptive stayed fast on AC. One Eco run included occluded presents, so these observations only establish switching behavior. The 2880 × 1800 power comparison and a physical battery run remain open.

### Repeatable capture tests

Run the following from a source checkout on an active desktop with the native compiler and a local Preset B bundle. It builds a temporary DX11 player in the run directory and uses a dim, scrolling 2880 × 1800 pattern. The session runner reverses the order in the second round, closes each window and writes `summary.md`. It never targets a game or saves screenshots. A locked desktop cannot run this capture test.

```powershell
.\HexEn.ps1 --qnn-session --synthetic-scroll --boost 1.35
```

For a game, use the title identifying its borderless window. This example uses fixed grids. Change the arms to `pipeline_auto_fast pipeline_auto_adaptive pipeline_auto_eco` for an installed calibration matching the current power source. `pipeline_fast` gives a 1 ms control without the repeat optimization.

```powershell
.\HexEn.ps1 --qnn-session --title "NeonAbyss2" --preset 2x_384_512 --boost 1.35 --arms pipeline_fast pipeline_adaptive pipeline_eco --seconds 12 --rounds 2
```

Inspect **Limited** before drawing conclusions about savings. Zero means the controller did not see a reason to restrict capture during the test. The **Reused** count is a subset of suppressed edits. A mismatch means the alignment check rejected the image, which can include a legitimate scene cut.

### Pan recovery experiment

The replay-only `--pan-recovery` option looks for a small translation after Local motion rejects a match. It checks 48 locations, verifies the offset against the whole-image RGB sample and requires independent support from at least three quadrants. It never modifies producer history. The production matcher stays unchanged and experimental reports cannot be installed.

```powershell
.\HexEn.ps1 --tune-pipeline --native --boost 1.35 --rail SOC --presets 2x_384_512 2x_384 --strategies first --centers 45 --seconds 6 --rounds 2 --max-age 56 --seed 91 --stress
```

Repeat with `--pan-recovery`, then repeat both with seed 108 in reverse order. The deliberately difficult sequence pans across textured edges behind an independently moving foreground at 120 Hz. Each cell averages four runs per setting, two per seed. Error is measured against the 512 two-pass current-frame reference. Lower is better.

| Working grids | Pan check | Suppressed | Fresh/s | Weighted error | Temporal error |
| --- | --- | ---: | ---: | ---: | ---: |
| 320 → 512 | Off | 48.1% | 36.58 | 5.636 | 5.594 |
| 320 → 512 | On | 17.1% | 44.33 | 4.679 | 4.825 |
| 320 → 384 | Off | 53.4% | 41.48 | 6.708 | 6.439 |
| 320 → 384 | On | 40.7% | 51.37 | 6.728 | 6.871 |

Neither grid passed the 5% suppression limit. The smaller grid also increased frame-to-frame error. Expect `No eligible result` and exit code 2 on these trials. These are synthetic stress results, independent of the Neon Abyss 2 observations.

## Low frame rates and early refresh

**Leave early refresh off for lower correction age.** The experimental `--early-refresh` switch is for comparing correction throughput when live Async Windows Graphics Capture (WGC) runs slowly. It is session-only. It leaves the installed calibration and model files untouched.

When recent capture intervals average at least 24 ms, the display worker can check for a completed result 25 ms after dispatching an input. A new WGC frame takes priority. The check requires an unconsumed correction for the exact staging image and no later submission. A timeout on an unchanged image can drain the result without sending that image through the producer again. No new wait is inserted before presenting an incoming game frame. Sync, DXGI and headless replay retain their normal scheduling.

To repeat the comparison with the two-tier profile above and a running game, use the session runner. Both arms use system capture timing. The `pipeline_wake` arm turns on early refresh and `pipeline_auto` provides the control.

```powershell
.\HexEn.ps1 --qnn-session --title "Kingdom Come: Deliverance II" --preset 2x_384_512 --boost 1.35 --threads 8 --arms pipeline_wake pipeline_auto --seconds 10 --rounds 2
```

### KCD II scheduling trial

At 2880 × 1800 on AC, two rounds in opposite orders produced the following means. PresentMon measured game timing. Dispatch measures host processing start through Present return for a newly captured image. Correction age also includes how long a previously computed edit has been carried forward.

| Metric | Calibrated Auto | Early refresh |
| --- | ---: | ---: |
| Game FPS | 28.83 | 29.05 |
| Game frame interval p95 | 37.52 ms | 37.10 ms |
| Fresh corrections per second | 18.28 | 22.90 |
| Correction age p95 | 65.67 ms | 75.41 ms |
| Fresh correction age p95 | 63.56 ms | 69.05 ms |
| Median dispatch | 3.83 ms | 5.50 ms |
| CPU ms per fresh correction | 25.45 | 21.96 |
| NPU mJ per fresh correction | 140.57 | 114.07 |
| Mean SoC power | 43.90 W | 45.19 W |

The 25 ms check produced 235 additional gap updates across the two trials. Total overlay presents went from 627 to 767. Auto switched grids during these runs and sometimes returned to ordinary Auto. The experimental arm suppressed three edits versus zero for the control. This is a short comparison of policies under load. It does not establish a game FPS or battery-life improvement. A later safeguard preserves the original timeout when an early check misses.

Three earlier prototypes were discarded. Waking on every qualifying publication increased p95 age by 10.6 ms. Waiting for the current correction increased median dispatch by 18.5 ms. Restricting that wait to stale edits still worsened p95 age by 21.1 ms. Keep the dispatch and fresh-age columns in view when evaluating future changes. A higher correction count alone can hide an older tail.

## What the scores mean

The tuner replays a panning background and independently moving foreground. `--frames-list` accepts a local text file containing 2–96 paths to raw BGRA frames of the same size, relative to that list. Keep source material private. Temporary frames and reference pixels are removed on normal exit. No game capture is required.

A uniform current-frame render at `--reference` with temporal history off supplies the comparison. The measured path uses normal temporal processing. Each displayed result is sampled every 20 pixels in both directions, including suppressed corrections. The error combines mean absolute error in the central 60% by width and height (50% weight), the outer 10% border (25%) and changes in the signed residual over time (25%). Units are 8-bit channel levels. This measures agreement with a chosen reference. It cannot establish perceptual preference.

Every round must pass the requested minimum display rate, fresh corrections per second, p95 age and maximum suppression fraction. The default display floor is 95% of the replay rate. Among passing choices the median error must be within `--tolerance` (default 0.25) of the lowest median error. Lower scores win. Each term is relative to the best passing value for that term.

| Term | Weight |
| --- | ---: |
| Image and temporal error | 40% |
| p95 correction age | 20% |
| Gross energy per fresh correction | 20% |
| Process CPU time per fresh correction | 10% |
| Inverse fresh correction rate | 10% |

The automatic rail preference is SoC then NPU. Every run must have the same source on the chosen rail. Missing energy disables the term for the entire comparison and blocks installation. The SoC rail includes other applications. These are gross measurements without an idle subtraction. Avoid comparing scores across different sweeps.

For Sync, try `--mode sync --hz 60 --reference 1x_512 --presets 1x_448 1x_512 --strategies off single --deadlines 0 60`. Async supports uniform sampling or first-pass `first` (Step), `balanced` and `dense`. Sync also supports `both`, `mixed` and `fast` where the installed ladder permits them. Use `--threads 4 6 8`, `--motion both`, `--caps 0 40` or `--bundle` for targeted experiments. The governor never changes these user choices.
