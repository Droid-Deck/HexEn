# Bounded QNN optimization decision — 2026-10-27

**Retain the existing sequential baseline. Neither of the two targeted optimization candidates improves the complete runnable prefix meaningfully.** The seven merged llama.cpp changes are pinned and audited. C64 integration and the single larger-geometry failure remain as validated in [HTP_ENCODER2_SCALING.md](HTP_ENCODER2_SCALING.md); no frozen artifacts or defaults are rewritten and no further stages are ported.

The one next direction is **a minimal block0 QNN compiler/performance reproducer, with substantial measured block0 improvement as the prerequisite for further functional porting**. Block0 remains the largest measured graph. The new evidence does not establish a useful full-model lower-resolution operating point or a credible 1080p/~30 ms path for this implementation. It also does not establish hardware impossibility.

## Source applicability and bounded candidates

[QNN_LLAMA_APPLICABILITY.md](QNN_LLAMA_APPLICABILITY.md) contains the seven-row mechanism/shape/API/benefit/risk table and full merge revisions. `upstream_pins.json` and retained merged files provide exact source provenance. None of the custom Hexagon/OpenCL kernels is loaded into QNN; no reported llama benchmark gain is used as a prediction. The existing MIT notice is retained in `licenses/llama.cpp-MIT.txt`.

1. **Window-axis representation:** block0 attention `[1600,1,64,D]` becomes `[1,1600,64,D]`, D=32/64/96 as appropriate. This adapts the independent-work representation idea from 31071; it is not their solver or scheduler. The flat codes, channels, last-axis normalization/softmax reductions, prior/window indexing, inverse unpack, operators and every encoding remain unchanged. No FFN flattening, removed transpose, changed nonlinear formula or removed quantization boundary is claimed.
2. **Explicit QNN VTCM:** unchanged block0, default versus exactly two explicit settings, 4/8 MB. Installed `QnnHtpGraph.h` option 3 accepts MB; backend documentation says default 4 MB. The V81 device reports 8 MiB capacity. We use graphCreate custom configs with API status 0, fresh identities and contexts, and STRICT saved-context loading. No `GGML_HEXAGON_VTCM_SIZE`, byte-granularity option, unknown maximum/SoC choice, power override, HVX-count or multicore configuration is used.

Before benchmarking, `plan.json` requires at least 5% improvement in both complete block0 and complete prefix medians, improvement in both mirrored intervals, no more than 5% p95 regression, original numerical contracts/exact invariants and all sampled AC with saver OFF. There is no third candidate, combined tuning, joining retry, detailed-profile retry, alternate backend or broader search.

## Direct same-session measurements

One native ARM64 process loads four block0 contexts plus one unchanged encoder context. Each graph is reused. Standalone block0 intervals and then prefix0–2 intervals run in order default/layout/4 MB/8 MB/8 MB/4 MB/layout/default. Each interval has 9 warmups and 120 calls rotating saved camera/Chelsea/whole-night features; each table cell pools 240 observations. CPU reference/image work finishes before timing. All 182 power records report AC and saver OFF. BASIC profiles are separate, after timed intervals; no diagnostic intermediates are in any performance export.

Complete includes input packing, synchronous RAW graph execution/transfers and conversion of **all 1 standalone or all 3 prefix outputs**. The prefix has two driver submissions with direct host-buffer binding and no middle application copy/dequantization; this does not imply device zero-copy. Pipe transport and the full CPU preparation/remainder are outside these native intervals. No reduced-readback path is used.

| Variant | Block0 complete median / p95 ms | Block0 API median / p95 ms | Prefix complete median / p95 ms | Prefix API median / p95 ms |
|---|---:|---:|---:|---:|
| Baseline/default | 19.00030 / 20.94040 | 17.51335 / 18.18836 | 29.17650 / 31.88875 | 27.51025 / 28.61250 |
| Window-axis layout | 19.47795 / 20.90010 | 18.06115 / 18.42363 | 29.80090 / 31.77600 | 28.11670 / 28.72822 |
| Explicit 4 MB | 21.96965 / 24.23862 | 20.40610 / 21.49733 | 32.53860 / 35.21594 | 30.64425 / 31.95635 |
| Explicit 8 MB | 18.89275 / 21.18516 | 17.44730 / 18.23210 | 29.26275 / 31.45097 | 27.55865 / 28.30128 |

Baseline prefix pack/decode medians are 0.95505/0.57340 ms. These columns are individually summarized; their medians are not added to synthesize a whole. All timed raw buffers match their corresponding pre-timing validation outputs bitwise and remain stable through rotations.

The window-axis representation is 2.51% slower in standalone block0 median and 2.14% slower in prefix median. Explicit 4 MB is 15.63%/11.52% slower. Explicit 8 MB changes standalone by −0.57% and prefix by +0.30%; its prefix direction reverses between mirrored comparisons. None passes the unchanged performance criterion. The original baseline is retained; these candidates are not promoted into either inspection CLI.

| Prefix interval | Complete median / p95 ms | First40 → last40 median ms |
|---|---:|---:|
| prefix_default_0 | 29.47320 / 31.89973 | 29.06210 → 29.95770 |
| prefix_window_axis_1 | 29.80465 / 31.58503 | 29.75785 → 29.92855 |
| prefix_vtcm4_2 | 32.78815 / 35.29378 | 32.47990 → 33.01455 |
| prefix_vtcm8_3 | 29.36675 / 31.39313 | 29.14155 → 29.35930 |
| prefix_vtcm8_4 | 29.18020 / 31.53033 | 29.21910 → 29.71910 |
| prefix_vtcm4_5 | 32.36670 / 34.71475 | 32.32535 → 32.49585 |
| prefix_window_axis_6 | 29.78130 / 31.83014 | 29.61285 → 30.36070 |
| prefix_default_7 | 29.06525 / 31.08396 | 29.14250 → 28.88610 |

Separate BASIC accelerator medians within baseline prefix intervals are block0 **16.7985 ms** and encoder **9.0730 ms**. These diagnose graph-level cost; they do not identify one operator or replace the directly measured whole-prefix API 27.51025 ms. The window-axis and explicit 4 MB block0 BASIC medians are 17.1720/21.2485 ms in prefix jobs. The explicit 4 slowdown also appears in the separate accelerator profile, so host packing alone does not explain it. Short runs do not establish thermal stability, gaming contention or temporal quality.

## VTCM evidence and startup/memory

The serialized `vtcmSize` integers are 4194304 for default/layout/explicit 4 and 8388608 for explicit 8. They track byte counts for 4/8 MiB, although the installed `QnnHtpSystemContext.h` field comment says MB. The low-level diagnostic JSON inherited the header-derived key `vtcm_MB`; **that key contains the raw integer, not 4194304 MB**. `configuration_and_compiler_evidence.json` explicitly records this units discrepancy. API acceptance and compiled setting evidence do not confirm physical allocation or actual memory traffic. Eight HVX threads are reported, while device inventory reports one core; this is not evidence of eight independent NPUs.

| Block0 configuration | Serialized raw setting | Estimated intermediate spill / fill bytes | Estimated total write / read bytes |
|---|---:|---:|---:|
| Baseline/default | 4194304 | 19660800 / 19660800 | 45875200 / 42639360 |
| Window-axis layout | 4194304 | 6553600 / 6553600 | 19660800 / 16453632 |
| Explicit 4 MB | 4194304 | 6553600 / 6553600 | 32768000 / 29532160 |
| Explicit 8 MB | 8388608 | 19660800 / 19660800 | 45875200 / 42639360 |

Lower compiler spill estimates do **not** predict the measured speed: layout and explicit 4 have less estimated spill but run slower. Default and explicit 4 serialize the same raw VTCM setting yet compile different schedules/estimates; this run does not establish the compiler's causal mechanism. Explicit 8 does not reduce the baseline estimated spill. No claim of allocation pressure, physical traffic, full residency or repeatability across fresh compilations is inferred from these estimates. Each measured artifact is pinned; only execution repeatability of those artifacts is tested.

| Context | Fresh build ms | Finalize ms | Serialize/metadata/save ms | Loaded verify metadata ms | Load/retrieve ms |
|---|---:|---:|---:|---:|---:|
| default | 180.329 | 5089.960 | 3.745 | 1.381 | 186.039 |
| window_axis | 3.809 | 3087.631 | 2.980 | 1.031 | 37.464 |
| vtcm4 | 3.852 | 6664.928 | 3.623 | 1.501 | 62.766 |
| vtcm8 | 3.980 | 4859.115 | 2.965 | 1.314 | 53.464 |
| encoder | 9.244 | 7772.975 | 2.460 | 0.868 | 34.640 |

Source/identity verification adds about 50–58 ms per loaded graph and is recorded separately. All five contexts stay loaded throughout this comparison. Baseline prefix private memory is about 138.17–138.36 MiB; working set about 223.43–223.58 MiB, cumulative OS peak 223.67 MiB by the last baseline interval. These host counters include all resident contexts and correctness buffers, not standalone graph requirements or device memory. `performance.json` retains per-interval before/after counters, available physical memory, first API calls and startup. Context reuse removes compilation from steady execution; no new speedup is attributed to caching.

## Numerical investigation and complete images

The baseline and explicit 4/8 configurations reproduce all three original outputs bitwise on all three saved real inputs. All 36 required prefix outputs are finite with zero endpoint-code fraction. Weights/static bins and all original encodings are byte/value-identical. Input packing is unchanged, preserving the frozen input-clipping audit.

The layout variant is bitwise identical in floating graph execution and quantized CPU simulation. Independent coordinate IDs verify all 1,600 raster windows, token/head order and inverse layout bitwise. Native FFN output, projected QKV and normalized Q agree bitwise with native baseline. The first sampled difference is normalized K, maximum 3.054738e−5, about one U16 step; it propagates through context/projection. Separate diagnostic exports reproduce their production outputs bitwise, including both encoder outputs. Both valid Q/K normalization errors remain below 0.000143, and downstream shifted projected QKV and normalized Q/K borders are exact zero. No invariant is waived in exchange for aggregate error.

| Scene | Layout block0 versus native baseline NRMSE | Block0 adapted CPU→layout HTP | Encoder section adapted CPU→HTP skip / down | Final raw RGB layout versus prior prefix NRMSE |
|---|---:|---:|---:|---:|
| camera | 0.000006224 | 0.036159 | 0.019896 / 0.026125 | 0.005338 |
| chelsea | 0.000007598 | 0.050033 | 0.017840 / 0.021625 | 0.005501 |
| stk_night_whole | 0.000008039 | 0.072873 | 0.019869 / 0.021061 | 0.014596 |

The original section criterion is finite output and adapted-CPU NRMSE≤0.10, with the encoder reference conditioned on the **actual preceding adapted native block0**. Those gates pass. `correctness_gate.json` records a test-harness correction: an initial analyzer mistakenly applied this section gate to the entirely floating cumulative prefix and borrowed C64's 0.01 simulation gate for old block0. Neither is the old block0/encoder gate specified in this task's plan. Both cumulative baseline/candidate comparisons and simulation errors remain reported. In particular, Chelsea cumulative adapted→baseline raw2 is 0.1017153 and→layout 0.1017153; night block0 simulation→layout is 0.0129270. These are reported discrepancies, not concealed by the section gate. There is no threshold change or recalibration.

Actual layout boundaries were replayed through the unchanged frozen CPU remainder for camera, Chelsea and whole-night. Raw head/RGB/display arrays and per-stage timings are retained under `images/window_axis_complete/`. The initial replay invocation mistakenly included the leading NHWC singleton; that failed before producing a complete image and is retained in the separate incomplete `images/window_axis/camera/` directory. The corrected invocation passes 3D owning arrays, as the frozen replay contract requires. All final arrays are finite. VTCM variants inherit complete-image bitwise closure through their three identical boundary buffers. Image differences are numerical propagation, not quality scores.

*(Comparison image omitted from the public repository: native-size input, baseline, layout and fixed 0..0.05 error.)*

## Preserved C64 milestone, scaling failure and placement

The previous milestone already supplies the requested next section: **99-op blocks3/4 expert FFNs + attention + pool/down1**, independent CPU interpretation, real preceding-prefix calibration from astronaut/coffee only, direct U16 boundary-contract verification, exact QKV and normalized Q/K guards, both skip/down outputs and persistent five-output integration. Camera/Chelsea/held-out night remain evaluation-only. Actual/simulated/adapted full-image closure and owning skip lifetimes are preserved. Its same-session measurements are C64 complete 5.91870 / p95 7.31049 ms and extended prefix complete 37.46425 / p95 42.26586 ms, directly measured rather than summed. Those are explicitly **previous-run measurements**, not paired cells from the new optimization session; no historical speedup is inferred.

Exactly one larger case was already attempted: valid512×512 → padded576×512, block0 shape512×576×32 with 4,608 windows; encoder 256×288×32 with 1,152/1,221 phase0/shifted windows, down128×144×64. Newly image-derived features, same-shape independent CPU closure, fixed-encoding clipping, weights and formulas are retained. Native block0 fails graphFinalize 1002 in internal `Concat`, dimension 1 inputs sum 504 versus output 512, despite no submittedConcat and all 33 submitted ops validating/adding. The isolated exact retry fails identically in 4.330 s, peak sampled hostRSS343.71 MiB, without a reported hostOOM. Bounded diagnosis had already stopped there.

This continuation preserves that failure and performs **no additional larger compilation**, alternate shape or workaround. Larger inference/startup-loaded-context/device-cost measurements and an empirical two-geometry latency ratio remain unavailable. The measured smaller baseline29.17650 ms cannot fill that missing second point. There is no1080p extrapolation from area, CPU cost, compiler estimates or TOPS.

`network_inventory.json/.csv` updates the isolated block0 cost and the new baseline prefix measurement for every stage without fabricating per-block splits. Blocks0–2 run on the default sequential HTP path; experimental blocks3/4 + down1 remain available through the separate unchanged encoder 2 command. CPU still executes blocks5–10/down2–4, global11–18, decoder19–30/head and composition. Raw0/raw2/raw4 retain their late adapter at block30 and decoder28/26 lifetimes as documented in the previous report; the external E4 publication remains in the frozen CPU consumers.

Functional porting of the first five adapted components is feasible. A useful low-resolution **complete-model** operating point is not demonstrated: the recovered working-field floor remains 320 and most of the network is still outside the measured prefix. These two optimizations add no material evidence for1080p/~30 ms. The next investment should produce substantial block0 improvement with a minimal QNN reproducer before additional stage porting, while addressing the larger-field compiler failure as a prerequisite to any resolution-scaling claim. Native parity, visual usefulness and temporal acceptance remain unresolved. Work stops at this decision.

## Evidence and reproduction

`plan.json`, `cpu_equivalence.json`, `window_geometry.json`, `native_equivalence.json`, `native_difference_investigation.json`, `correctness_gate.json`, `complete_image_comparisons.json`, `timed_output_closure.json`, `configuration_and_compiler_evidence.json`, `performance.json`, all source/compile/load/submission/power logs and original failed attempts remain under `results/htp_qnn_optimizations/`. SDK header/doc hashes, previous-milestone preservation verification and source snapshots are in the final optimization lock/audit.

Preparation/build/compile/validate/diagnostic/replay/measurement/summarize scripts use new directories and a separate native worker. To rerun inference on the saved contexts, copy `configs/validation.json` to a new config path and change only its `out` to a fresh directory, then run `native/qnn_optimization_prefix.exe <new-config.json>`. Strict identity/runtime checks refuse incompatible contexts. Do not rerun preparation/compile over frozen directories. Neither old CLI default changes.
