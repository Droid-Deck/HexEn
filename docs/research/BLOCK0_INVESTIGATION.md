# Block0 attribution, minimal compiler failure and performance decision — 2026-10-27

**Pause further layer porting.** The inverse-layout compiler failure is now an asset-free three-operator reproducer. Default versus explicit 4 MB compilation differences reproduce consistently. Matched image controls confirm publication-sensitive numerical propagation. The single evidence-driven QNN candidate fails the strict bitwise gate frozen before execution and is rejected before performance timing. No new optimization, workaround or default is promoted.

The QNN and OpenCL results below have different arithmetic and execution contracts. They are not equivalent-quality implementations and are not ranked against each other. Native NVIDIA execution, native parity, useful visual quality and temporal acceptance remain deferred/unresolved. No further port, alternative backend, custom DSP, model redesign, game injection or 1080p extrapolation follows.

## Measured bottleneck assessment

The latest **retained OpenCL** event records are reused: ten separate-profile baseline ring samples from the Mojo study, with original QK plus retained tiled PV, complete block and its actual half-rounded pool consumer. These are not the historical resident WGSL/tile results or a new cross-backend benchmark.

| OpenCL kernel family | Median device ms | Median fraction of that sample's kernel sum |
|---|---:|---:|
| QK | 7.61805 | 39.29% |
| PV | 5.55930 | 28.78% |
| Projections | 3.31415 | 17.25% |
| Publications/input-seed | 1.52365 | 7.91% |
| Normalization | 0.53515 | 2.77% |
| Softmax | 0.45520 | 2.36% |
| Layout | 0.16235 | 0.84% |
| Pooling | 0.12130 | 0.62% |

QK alone is 7.61805 ms and PV 5.55930 ms. The four projections are expansion 0.91895, contraction 1.22805, QKV 0.80375 and final 0.36095 ms. Softmax is 0.45520, normalization 0.53515, unpack 0.16235 and pool 0.12130 ms. Publication/input-seed entries are separated in the raw table; the input-seed kernel includes useful residual work. Family statistics are computed per sample before aggregation; medians across rows must not be added as a production span. Confidence in **OpenCL QK/PV dominance is high** for this measured contract. It is not evidence of QNN QK/PV dominance.

For QNN, prior quantized detailed/optrace executions already fail with DMA error 6006 even with finalize tracing enabled. No concrete correction was found, so those failing executions are not retried. A separate **finalize-only** traced compile of the unchanged 33-op production topology emits a schematic; source is interpreted as literal data, never executed. It has 63 pre-optimization nodes including constants and 47,616 optimized instances. Counts include 3,200 `L2Norm_opt`, 3,200 `Softmax_Crouton`, 3,244 `ForceFormat_Crouton`, 3,200 weight-conversion/packing instances and many slice/reshape/transfer instances. These are compiler instances, not 47,616 measured launches or per-op timings.

Seven conditional graph cuts use captured real native intermediates, frozen encodings/weights and all required outputs. The first four localize sections; the next three answer the specific question raised by the expensive QKV/layout/normalization section. Profile-OFF packing/API/dequantization and separate BASIC accelerator events are retained. All input rotations are stable. The capture's production raw output matches the retained production buffer; most cut outputs are bitwise equal to capture. The combined QKV/norm/layout cut changes only query-scaled values slightly (NRMSE≈1.8e−5); the narrower three focus cuts are bitwise to their captured/index-reordered inputs and targets on all scenes.

| QNN diagnostic cut | API median A / B ms | Separate BASIC accelerator median A / B ms |
|---|---:|---:|
| attention | 6.38310 / 6.37650 | 5.00500 / 4.98600 |
| ffn | 1.30985 / 1.31485 | 0.94800 / 0.94800 |
| projection_unpack | 2.47735 / 2.50700 | 1.64600 / 1.64500 |
| qkv_norm_layout | 14.97520 / 15.02360 | 13.86500 / 13.56100 |
| layout_split | 11.70680 / 11.65255 | 9.75000 / 9.99400 |
| normalization | 5.47215 / 5.34780 | 4.09300 / 4.08700 |
| qkv_projection | 1.38405 / 1.45535 | 0.52900 / 0.57900 |

**Do not sum these cuts or subtract them from production latency.** Cuts change APP_READ/APP_WRITE traffic, format conversions, fusion, scheduling and driver submissions. Their complete timings include packing/conversion of all required cut tensors; attention has three input tensors and the layout cut has three outputs. Those operational costs differ from production. Each cut is conditioned on a captured preceding tensor, not outputs chained from other cut implementations. The original full block0 remains about 17.5 ms API in the fresh controls. QNN complete timing explicitly includes native input packing, synchronous API execution/transfers and every required output conversion. These are measured whole intervals, not sums of historical medians. RAW driver transfer cost is not independently observable here; BASIC accelerator time is a separate nested diagnostic, and API-minus-accelerator is not labeled copies. The two-graph prefix keeps direct host-buffer binding with no application middle copy; this does not establish device zero-copy.

| Assessment | Confidence | Limits / alternatives |
|---|---|---|
| QNN layout/format work is a substantial addressable lead; normalization also matters | Medium-high from cut timings, separate BASIC events and compiler-format evidence | Exact production share and which internal conversion consumes time remain unknown; exposed diagnostic outputs can increase cost. |
| QNN attention matmuls/softmax are another cost center | Medium, roughly 6.38 ms API in their conditional cut | Not an exact decomposition; QK versus PV production times are unavailable. |
| QNN FFN is lower priority in the retained A8 representation | Medium-high; roughly 1.31 ms API conditional cut | Cannot subtract it from whole-block time. |
| Precise QNN internal tile/format/accumulation cause | Unresolved | Public graph interfaces do not select those internal kernels; detailed execution profiling fails6006. Compiler counts/spill estimates are clues only. |

An initial diagnostic analyzer mistakenly applied C64's 1% simulation criterion to the frozen A8 FFN. Night FFN simulation discrepancy is 1.407%, while the isolated native FFN is **bitwise identical** to its captured native reference. This is reported in `cut_validity.json`; it is not a new arithmetic approximation or a relaxed candidate gate. The actual optimization's stricter native bitwise gate is never relaxed.

## Minimal larger-shape reproducer and bounded workaround

Reduction proceeds from the frozen 33-op failing graph to its 21-op attention half, then to the following **three-op, four-tensor inverse-window pattern**, with no learned weights or calibration data:

```
context [ny*nx,1,64,32] U16
Reshape -> [ny,nx,8,256]
Transpose perm=[0,2,1,3] -> [ny,8,nx,256]
Reshape -> [1,ny*8,nx*8,32]
```

All tensors preserve scale 0.00019092141883447766 and offset −32745. Both `ny=40,nx=40` (320×320) and `ny=64,nx=72` (512×576) validate/add every submitted node with return 0. The small control finalizes 0; the larger case finalizes 1002 with internal Concat dimension 1 inputs totaling 504 versus output 512. No submitted Concat exists. Removing either adjacent endpoint leaves a two-op pattern that compiles. Individual reshapes instead fail with `InputSlice not sufficiently tiled to fit in TCM`, requiring 18,874,368 bytes; **those are different failures and are not mislabeled the target mismatch**. The isolated transpose compiles. This is the smallest retained pattern producing the exact target error in the bounded reduction, not a claim of global minimality over all possible graphs.

An independent asset-free C++ executable confirms the working and failing cases with default backend/context/graph configuration. It does not rely on the project's model parser, Python exporter, tensor payload or cache manifests. The local ZIP contains source/executable, source exports, exact invocation/hashes, all validate/add/finalize logs, SDK/backend/API fingerprints and driver/device information. QAIRT 2.51.40.260930, backend `v2.51.40.260930230134`, core API 2.40.0; Snapdragon X2E94100 / V81, device inventory 1 core and 8 MiB reported capacity. Installed Hexagon NPU driver 30.0.228.10000 and Adreno driver 32.0.172.2 are recorded. No external issue is filed.

One plausible workaround keeps window-row, window-column, token-row, token-column and channel dimensions explicit in a 5D Reshape/Transpose/Reshape. Independent coordinate IDs prove identical flat mapping at both established shapes. It compiles for 320 but fails for the larger case with the separate 18,874,368-byte TCM-tiling error. **No workaround is validated; no integrated larger-prefix fix or latency exists.** No alternate shape sweep or full-resolution compilation is attempted.

## Compilation repeatability: default versus explicit 4 MB

Three fresh compilations per configuration run in six independent processes, controlled order D0/E0/E1/D1/D2/E2. Every compilation consumes the **same frozen export path**, weights, encodings, interfaces and inputs; only the graphCreate VTCM option differs. Saved artifacts execute in mirrored order D0/E0/E1/D1/D2/E2/E2/D2/D1/E1/E0/D0 for both standalone block0 and the two-graph prefix. Each interval has 9 warmups, 120 rotating real inputs and separate BASIC profiles. All 54 initial output comparisons and all timed output buffers match the frozen baseline bitwise. All 279 sampled measurement records show AC/saver OFF.

| Configuration | Block0 complete median / p95 ms | Prefix0–2 complete median / p95 ms |
|---|---:|---:|
| default | 18.91355 / 20.61893 | 30.20375 / 32.50116 |
| explicit 4 | 21.81650 / 24.51865 | 33.10140 / 35.49544 |

| Fresh artifact | Compiler intermediate spill/fill bytes | Whole-prefix complete median ms |
|---|---:|---:|
| D0 | 19660800 / 19660800 | 30.22550 |
| E0 | 6553600 / 6553600 | 33.05565 |
| E1 | 6553600 / 6553600 | 33.27705 |
| D1 | 19660800 / 19660800 | 30.15870 |
| D2 | 19660800 / 19660800 | 30.20145 |
| E2 | 6553600 / 6553600 | 33.03690 |

All six serialize the raw VTCM-size value 4,194,304 (the SDK header calls the field MB; its observed numeric value tracks bytes). Default graphs consistently report spill/fill 19,660,800 bytes and backup-buffer size 19,726,336; explicit 4 consistently reports 6,553,600 and 6,619,136 respectively. These are compiled metadata/estimates, not physical allocation or measured traffic. Both have 8 HVX threads and the same precision/interfaces.

Default's three pooled prefix medians span 30.15870–30.22550 ms (standard deviation 0.02762); explicit 4 spans 33.03690–33.27705 ms (standard deviation 0.10906). Within-artifact mirrored interval medians are reported separately in `repeatability.json`. The configuration-related gap is much larger than these observed between-compilation differences and execution variation. This reproduces the earlier default/explicit distinction, rather than an unlucky one-off build. Exact compiler causality is still unknown: equal serialized nominal size does not mean an identical optimizer path. Different context hashes alone are not used as proof of different schedules. Keep default; this is not a new VTCM tuning search.

These fresh 30.20 ms controls are paired only with this session's explicit 4 artifacts. They are not a speedup/regression comparison with the earlier 29.18 ms cohort or 37.46 ms extended prefix.

## Matched-image discrepancy

For every scene, image/feature preparation happens once. A1 baseline, B layout and A2 baseline use copies of the exact same proxy/features, noise/seed/reset controls, initial state and the identical frozen suffix. The saved same-session baseline/layout boundary buffers are used directly. Provenance hashes match input, proxy, source, geometry, suffix and controls; all saved A1/A2 tensors, head and RGB outputs are bitwise identical. B's final discrepancy reproduces the earlier result, ruling out mismatched preparation/history or nondeterministic baseline suffix execution in these tests.

The earlier native diagnostic already locates the first sampled local difference at normalized K (maximum 3.054738e−5), while FFN/projected QKV/normalized Q agree bitwise. That is a small backend-rounding difference. The initial frozen E4 publications expose discrete boundary crossings before the CPU encoder resumes:

| Scene | Changed down0 E4 fraction | Published down0 RMSE / NRMSE / max abs | First recorded suffix FFN max abs | Final raw RGB RMSE / NRMSE / max abs |
|---|---:|---:|---:|---:|
| camera | 0.36377% | 0.005819 / 0.001577 / 1.000000 | 1.226562 | 0.003109 / 0.005338 / 0.034668 |
| chelsea | 0.34570% | 0.004142 / 0.001502 / 0.500000 | 0.906250 | 0.002674 / 0.005501 / 0.011875 |
| stk_night_whole | 0.21753% | 0.003782 / 0.001406 / 1.000000 | 1.140625 | 0.004049 / 0.014596 / 0.022034 |

The material-boundary locator is predeclared NRMSE≥0.01 or maxabs≥0.05, not a quality-acceptance threshold. Chronologically, adapter E4 publication first crosses that locator for camera/Chelsea (max 0.0625); skip0 E4 crosses it for all scenes (max 1–2). The immediately consumed down0 E4 state also crosses it (max 0.5–1). The first recorder-visible suffix divergence meeting it is `b03_ffn_raw` in all three cases, after that changed published state. This distinguishes the earliest small native discrepancy, first material publication, and subsequent material CPU boundary.

Every NRMSE is RMSE divided by **that tensor's fixed A1 baseline RMS over the same full domain**; absolute RMSE/maxabs and baseline RMS are retained. No amplification factor is calculated by dividing normalized errors from different tensors. This establishes publication-sensitive numerical propagation under the current reconstruction; it does not establish native parity, visual equivalence or unacceptable image quality. Local section agreement and accumulated approximation error remain distinct.

## Single optimization and stopping decision

Only after attribution, `optimization_plan.json` freezes one representation: split projected Q/K/V in raster layout, perform the same per-token channel 32 normalization/temperature there, then independently window-pack each plane. This targets the measured costly packed 96-channel layout/split path and per-window format work. It is not the rejected [1600,1]→[1,1600] outer-axis move, FFN flattening, global QK staging, graph joining or a VTCM-size change. The new cut/schematic evidence supplies its rationale.

Weights/encodings, learned prior/temperature, reduction axes, raster membership, residual sources and each per-element quantization boundary remain unchanged. Independent coordinate IDs and floating/quantized CPU execution match original bits on all three real inputs. The optimistic absolute ceiling is removal of the whole block0 API cost (~17.5/~30 ms prefix, about 58%); isolated cut times do not prove how much of that ceiling layout occupies or predict a gain.

Because the prior layout experiment has unresolved publication-sensitive image effects, this candidate's additional conservative **native all-three-prefix-buffers bitwise gate** is frozen before its execution. It fails: block0 NRMSE is 2.88e−5 to 4.83e−5, maximum absolute 0.0009933; downstream prefix NRMSE reaches 0.000516, maximum absolute 0.022543. These are small discrepancies, not an image-quality judgment, but they fail the chosen unchanged criterion. Further candidate native guard/image/performance closure stops at that failed prerequisite. The candidate is rejected **before primary performance timing**, and no integrated speedup is claimed. No gate is relaxed and no second candidate/precision approximation is tried. The planned ≥5% complete-prefix median gain in both mirrored comparisons and ≤5% p95 regression remains untested because its prerequisite failed.

The specific remaining limits are a reproducible compiler lowering/tiling failure, unavailable working quantized detailed execution profiling, and no public QNN control for the chosen internal layout/conversion kernels or bitwise-preserving normalization implementation. Source operators and aggregate BASIC timers cannot resolve exact internal per-op cost. A compiler/runtime fix or usable supported per-operation evidence is needed before another substantial QNN layout effort is warranted. The retained OpenCL path has measured QK/PV arithmetic cost, but its already rejected staging/normalization work and different contract do not supply a demonstrated QNN-prefix remedy. Stop this optimization pass and keep layer porting paused.

## Reproduction and evidence

The portable ZIP is `results/block0_investigation/minimal-window-unpack-reproducer.zip`. From the project directory:

```powershell
$sdk = (Resolve-Path tooling\sdk\qairt\2.51.40.260930\lib\aarch64-windows-msvc).Path
& .\results\block0_investigation\reproducer\minimal_window_unpack.exe "$sdk" small
& .\results\block0_investigation\reproducer\minimal_window_unpack.exe "$sdk" large
```

For saved-artifact timing, copy `configs/repeat_measure.json` to a new file and change only `out` to a fresh directory; invoke `native/qnn_optimization_prefix.exe <new-config.json>`. For fresh compilation, copy the six `compile_D*/E*.json` configs, change cache/output paths to new directories and use the same saved worker in the recorded order. Do not overwrite frozen caches. Diagnostic cuts use `native/block0_probe.exe` with similarly copied `cuts_*`/`focus_*` configs. All exact tested invocations, executable/config hashes and return codes are retained under `invocations/`.

Replaying the interpretation control with a new output root:

```powershell
.venv\Scripts\python.exe -c "from scripts import block0_investigation as e; e.OUT=e.ROOT/'results/fresh-matched-images'; e.matched_images()"
```

The new output root must not already contain those replay directories. No reference/candidate CPU work should run during native performance intervals. The milestone's preparation/build/analysis entry points are `block0_investigation.py`, `prepare_block0_cuts.py`, `focus_block0_normalization.py`, `build_block0_probe.py`, `analyze_block0_cuts.py`, `block0_spatial_candidate.py`, `package_block0_reproducer.py`, `summarize_block0_investigation.py` and this report generator. `reproducer/` contains the independent minimal source; no model assets or SDK binaries are bundled. All original failures, the different TCM errors, failed workaround, candidate gate, same-session outputs, fresh build logs, profiles, matched images and source snapshots are preserved. Existing defaults and frozen math/model/calibration artifacts remain unchanged.

Preservation audit: **8293 protected files verified unchanged**.
