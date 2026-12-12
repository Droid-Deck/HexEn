# Hexagon Swin strip autotuner

Run from the HexEn root with locally converted Preset B and Preset A
unified models. The search writes isolated trials under
`results/npu_autotune`. It leaves the installed model, overlay defaults
and source weights untouched. Allow several minutes per graph for the
first compilation. Repeating a run reuses verified compiles and collects
fresh inference results and timing samples.

```powershell
.\.venv\Scripts\python.exe -m scripts.tune_npu_strips --list
.\.venv\Scripts\python.exe -m scripts.tune_npu_strips --sdk-htp
```

Use `--target b384` or `--target a512` to test one ladder. The SDK option
selects the SDK HTP runtime for the child processes. Omit it for the OS
runtime. Record results from the two runtimes separately.

## What is searched

Use [FFN mode](NPU_FFN_TUNING.md) for pointwise feed-forward blocks,
skip conversions and decoder merges. The default search below covers attention.

The search varies the number of 8×8 window rows processed together in
the first and last full-resolution, single-head Swin blocks. Encoder
and shifted decoder heights can be different. The final strip includes
the remaining rows. The graph rewrite changes slice boundaries, batch-1
attention shapes and concatenation inputs. It leaves weight files,
per-axis scales, softmax temperatures, normalization, padding and all
activation encodings in place.

| Target | Encoder / decoder | Default trials in addition to the original |
|---|---|---|
| Preset B 384×224 | b00 / b30 | 2/3, 4/2, 2/2 |
| Preset A 512×288 | b00 / b70 | 6/4, 4/5 |

To explore a different set, use a space-separated list of row pairs.

```powershell
.\.venv\Scripts\python.exe -m scripts.tune_npu_strips --target b384 --sdk-htp --rows 2,3 4,2 2,2 --rounds 6 --runs 120
```

- Use `--bundle PATH` with one target to select a nondefault unified model.
- Use `--frames-list PATH` to supplement the four generated probes with
  local 2880×1800 BGRA frames. Put one path per line. Relative paths
  resolve from the list's folder. The probes use the local lift weights
  and reset lanes. They test NPU boundary parity. Testing the complete
  NEON and display path requires the overlay.
- Use `--compile-only` to build controls and candidates without timing.
  Keep compiles and other workloads out of the measurement window.
- Use `--output PATH` for a fresh cache after model, toolchain or driver
  changes. Compiled trials reference local weight files. Keep all trial
  folders private and outside release archives.

## Reading the report

Each target writes `summary.md` for a quick comparison and `summary.json`
with the control, candidate rows,
memory allocations, all rounds, rejection reasons and `timing_pick`.
Check `progress.json` for an in-progress run. A failed compile produces
a nonzero exit. A rejected schedule is a valid experiment.

1. The tuner validates the source layout and compares a deterministic
   FP32 attention calculation over the original and new strip boundaries.
   All variants must then match the installed ladder's U16 outputs byte
   for byte on the chosen probes. A separate deterministic input hash
   must also match across all timed rounds.
2. Each trial compiles an isolated single graph at O=3 with 8 MiB VTCM,
   DLBC and eight HVX threads. Timing uses cached ION, BURST, 1,000 µs
   fixed polling and the 30 ms HMX timeout. The order reverses in paired
   rounds and rotates between pairs. Medians and p95 are medians of
   per-round statistics after ten warmup calls per run.
3. The screen requires at least 1% lower median latency, wins in at least
   three quarters of paired rounds, no increase in p95 or allocated
   spill, and no increase in measured energy. A rail available for only
   one side of a comparison disqualifies that comparison.
4. The tuner samples Windows Energy Meter when the NPU or SoC rail is
   accessible. It integrates samples inside the timed graph interval,
   excluding context load, warmup and file I/O. An estimate needs at
   least three readings spanning 80% of the interval. The reported mJ
   per graph call include background consumption. The NPU and SoC rails
   overlap and should never be added. Missing values are null.

The largest score tensor and QNN spill allocation are memory sizes.
Neither measures bytes transferred to DRAM. `timing_pick` identifies a
candidate for a full ladder rebuild. Check `energy_complete` before
making energy claims. Always verify the rebuilt multi-graph context in
the overlay on the target runtime before changing the production default.

## Repeating the local comparison

On December 12, 2026, the QAIRT 2.53 SDK HTP runtime returned the
following results. All seven isolated graphs passed the installed-output
comparison. NPU and SoC energy readings were unavailable.

| Target | Encoder / decoder rows | Median ms | p95 ms | Spill MiB | Faster rounds |
|---|---|---:|---:|---:|---:|
| B 384 | 4 / 3 control | 8.702 | 8.848 | 5.00 | — |
| B 384 | 2 / 3 | 8.776 | 8.941 | 5.00 | 0 of 6 |
| B 384 | 4 / 2 | 8.704 | 8.921 | 5.00 | 2 of 6 |
| B 384 | 2 / 2 | 8.775 | 8.962 | 5.00 | 0 of 6 |
| A 512 | 6 / 5 control | 47.200 | 47.517 | 17.19 | — |
| A 512 | 6 / 4 | 46.834 | 47.098 | 14.50 | 6 of 6 |
| A 512 | 4 / 5 | 47.600 | 47.867 | 17.19 | 0 of 6 |

Keep the current settings. A 512 with four decoder rows is the best
candidate for follow-up. It reduced the allocation by 15.6% and won
every round, but the 0.78% median latency reduction missed the 1% gate.
Changing only the encoder increased latency on both targets.

The X2 Elite Extreme run used 20 distinct local BGRA frames plus four
generated inputs. To repeat it in the development workspace with that
frame list present, run these commands separately and keep other NPU
workloads idle.

```powershell
.\.venv\Scripts\python.exe -m scripts.tune_npu_strips --target b384 --sdk-htp --frames-list results/npu_main/unique.txt --rounds 6 --runs 140
.\.venv\Scripts\python.exe -m scripts.tune_npu_strips --target a512 --sdk-htp --frames-list results/npu_main/unique.txt --rounds 6 --runs 60
```

Omit `--frames-list` on a clean machine or supply a local list. For a
power study, omit `--runs` so the tuner lengthens the timing window
automatically when the rails are available.
