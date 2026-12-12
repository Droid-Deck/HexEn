# Resident C32 feasibility decision

**AC follow-up:** [AC power and projection-arithmetic attribution](DOT_ARITHMETIC.md)
records the unchanged baseline under continuously sampled AC power, isolated
FP32 arithmetic comparisons and one schedule-preserving F13 kernel experiment.
The measurements below remain the prior battery-observed record.

The measured schedule-candidate implementation remains unsuitable for a real-time full-model port under the observed power conditions. Keep the per-output WGSL baseline; reject the tested cooperative-tile adaptation. Even this one 320×320 C32 block consumes more than a 16.67 ms frame budget. Do not advance to an encoder chain or enable custom Hexagon libraries on this evidence. AC-powered performance remains unmeasured. This is a result for the measured explicit-F13 implementation, not a limit on all possible Adreno kernels.

Preset B, DLL 310.9.16.0; real decoded block-0 weights, FFN **before** attention, raw-half pre-block FFN residual, raw-FFN attention residual. Schedule candidate: explicit half-RNE, E4M3-RNE, seeded K16 F13 dots, cubic activation, custom window exp/reduction, physical key order, shifted zero padding after normalization. Two immutable 65,536-entry tables implement the reference cubic/exp exactly at half inputs. F32 buffers store logical half/E4 values. No silent precision relaxation or packed-FP8 bandwidth claim.

Run from `dlss-qnn-prototype` with the existing extracted assets and pinned environment:

```powershell
.\.venv\Scripts\python.exe scripts/resident_c32.py --runs 10 --seconds 30
```

This validates boundaries, measures each projection before the whole-block comparison, alternates A/B then B/A, runs repeated and rotating inputs, and saves `results/resident_c32/summary.json`. The full run takes several minutes. GPU access is required; software adapters are rejected. Compilation, initial allocation/uploads and diagnostic captures precede production timing.

## Matched complete-block comparison

All rows: 320×320×32, identical arithmetic and weights, D3D12, resident producer → complete block → actual next-stage half 2×2 pool consumer. The producer publishes the preloaded lifted features; it does not regenerate image/noise features. The consumer reads raw projection output and applies the recovered horizontal/vertical half rounding. No CPU tensor math, upload or tensor/query readback occurs in the timed loop. The eight-buffer ring is 100 MiB, preloaded from three screenshot views plus five spatial translations; these are changing inputs, not a video sequence.

| Implementation / input | GPU mean / median / p95 ms | Submit-completion mean ms | Encode mean ms | Elapsed ms/block | Completed blocks |
| --- | --- | --- | --- | --- | --- |
| Baseline / repeated | 25.186 / 25.458 / 30.022 | 26.277 | 1.532 | 27.830 | 2157 |
| Baseline / ring 8 | 25.733 / 26.078 / 29.964 | 26.764 | 1.440 | 28.225 | 2127 |
| Tile candidate / repeated | 31.108 / 30.699 / 34.980 | 32.177 | 1.629 | 33.828 | 1775 |
| Tile candidate / ring 8 | 30.251 / 29.851 / 33.153 | 31.371 | 1.726 | 33.118 | 1812 |

GPU timestamps are nested inside submit/completion, so these columns must **not** be added. Total elapsed equals encoding + submit/completion + loop bookkeeping; each result retains the reconciliation residual, samples, warm-up duration and batch query-readback time. GPU timestamps exclude query resolve; host completion includes it. All work is completion-waited and counted. Query readback happens once after each 30-second interval. Per-round results are retained, including tails; neither the fastest round nor a median is presented as throughput.

## Per-stage GPU profile

Diagnostic separate-pass means (10 samples per stage). Pass boundaries and barriers differ from the single production pass; these are attribution measurements, not an additive claim about production elapsed time.

| Stage | Baseline ms | Tile ms |
| --- | --- | --- |
| producer | 0.173 | 0.174 |
| ffn_expand | 5.185 | 6.847 |
| cubic_publication | 0.758 | 0.701 |
| ffn_contract | 5.825 | 6.786 |
| ffn_publication | 0.157 | 0.155 |
| qkv_projection | 4.408 | 5.249 |
| normalize_pack | 1.496 | 1.081 |
| qkt | 1.650 | 1.775 |
| softmax_publication | 1.996 | 2.222 |
| pv_publication | 2.750 | 2.121 |
| window_unpack | 0.161 | 0.157 |
| output_projection | 1.660 | 1.895 |
| output_publication | 0.191 | 0.156 |
| consumer_pool2_half | 0.119 | 0.114 |

Actual projection shapes are expand `[102400,32]×[32,128]`, contract `[102400,128]×[128,32]`, QKV `[102400,32]×[32,96]` and output `[102400,32]×[32,32]`. Their isolated measurements alternate A/B and B/A and retain all samples. Isolated kernels and complete blocks have different cache/clock context; adoption is based on the matched complete-block results.

## Correctness and block 3

All 10 boundary validation cases passed the 5e-5 absolute diagnostic gate. Full 320×320 baseline and tile outputs and every captured numerical boundary agreed bitwise with the independent NumPy schedule reference; small checks cover all three image views, shifted padding and changing raw-residual bindings. The full-extent pool is also independently checked after timing. The existing QKV-only multi-head/shift/padding test is retained separately. No native NVIDIA or temporal-quality parity is claimed.

The NumPy reference uses float64/integer-exact F13 emulation and is independently checked against the pinned upstream primitive fixture. GPU and CPU implementations share a reconstructed arithmetic specification; agreement cannot establish native preset-B parity. Diagnostic output captures occur outside timing; production buffers contain only values needed by later operations.

On the **same saved B3 input**, the working cubic approximation still has output RMSE 0.720 / max 5.614. The first material boundary is `ffn_hidden_published_0`, after cubic and before the first branch contraction. The input already lies on the E4 grid. Small expand/activation differences become much larger when the working graph omits the hidden E4 publication.

| B3 boundary: working vs schedule | RMSE | Max abs | Reference RMS | Relative p95 |
| --- | --- | --- | --- | --- |
| ffn_expand_0 | 0.003 | 0.026 | 8.170 | 0.001 |
| ffn_activation_0 | 0.003 | 0.031 | 6.826 | 0.004 |
| ffn_hidden_published_0 | 0.170 | 1.844 | 6.827 | 0.055 |
| ffn_contract_0 | 0.153 | 0.706 | 10.463 | 0.191 |
| ffn_raw | 0.229 | 1.576 | 12.557 | 0.219 |
| projected_qkv | 0.467 | 3.525 | 15.816 | 0.730 |
| normalized_qkv | 0.550 | 6.217 | 14.683 | 0.476 |
| probability | 0.077 | 0.809 | 0.067 | 8.162 |
| attended | 1.188 | 8.362 | 24.155 | 0.554 |
| output | 0.720 | 5.614 | 6.432 | 0.915 |

Relative statistics exclude `|reference| < max(1e-6, 0.001 × reference RMS)`; absolute errors include every element. Each JSON metric includes excluded fraction, reference RMS, normalized RMSE, median/p95/max relative error and signed-zero/bitwise checks. “Material” here means normalized RMSE ≥0.01 or max absolute ≥0.05, solely a boundary locator, not an image-quality acceptance rule.

A controlled intervention freezes the working activation and F32 contraction and inserts **only** the hidden E4 publication. Branch-0 contraction changes by RMSE 0.152 and is then 0.036 RMSE from the schedule contraction. This identifies a substantial missing publication effect; it does not make the interacting error categories additive.

Additional accelerator errors against the working graph on those identical inputs remain much smaller: HTP output RMSE 0.0140321 / max 0.125664, GPU output RMSE 3.74098e-06 / max 3.14713e-05. These retained backend outputs are evidence about the approximate graph, not native-schedule B3 execution.

A closed 48×48 lifted-feature patch reconstructs all B0/B1/B2 predecessors needed by B3[0:8,0:8]. The working patch reproduces the saved B3 input bitwise. Changing predecessor arithmetic to the schedule candidate produces B3-input RMSE 0.501 / max 2.500; running the **same schedule B3** on the two inputs changes output by RMSE 1.453 / max 9.000. This upstream-feature error is distinct from the same-input local 0.720 error. The original lift bytes are fixed; noise/lift arithmetic is still a representativeness gap.

The historical schedule traversal used a published-state FFN skip in the pre-block. Correcting that to its raw-half lift residual changes B3 input by another RMSE 0.270 relative to that historical schedule traversal. With the corrected skip, schedule B3 output differs from schedule B3 fed working predecessors by RMSE 1.433. The resident pre-block uses the corrected residual. Neither historical artifact nor corrected traversal is a captured NVIDIA reference.

## Timing reconciliation and short/sustained behavior

The old 9,854-dispatch record is internally compatible with **3.044637 ms elapsed/dispatch = 1.923557 ms mean submit/wait + 1.121081 ms uninstrumented loop work**. Its GPU mean is 1.300988 ms; GPU median 1.167865 and host median 1.671850 are not throughput estimates. Warm-up was excluded, each submit was waited, and elapsed was captured before later transfer/output diagnostics. The old data cannot retrospectively split that 1.121081 ms between encoding, timestamp retrieval and other loop work.

| QKV replay | GPU mean / median / p95 ms | Submit mean | Encode mean | Query-read mean | Elapsed/dispatch |
| --- | --- | --- | --- | --- | --- |
| short_before | 5.885 / 6.396 / 6.431 | 6.653 | 0.334 | 3.450 | 10.460 |
| sustained | 2.413 / 2.171 / 4.027 | 3.038 | 0.328 | 1.101 | 4.485 |
| short_after | 4.518 / 3.837 / 7.229 | 5.247 | 0.392 | 3.160 | 8.821 |

The new replay explicitly accounts for encoding, submit/completion, timestamp retrieval and bookkeeping; residuals are retained. Short-before → 30 seconds → short-after uses identical kernel code in separate fresh processes/device contexts, each with five warm-ups. Short-run query-read means include single 61–72 ms stalls that their medians hide. It does not establish a thermal explanation for older runs. Driver power/clock state, cache state and host scheduling remain possible contributors; no GPU clock telemetry is configured and temperature queries were denied. The complete-block A/B and B/A rounds expose ordering variation rather than selecting the quickest sample.

## Memory, setup and runtime

- Baseline: explicit resident buffer sizes total 416.19 MiB, including 100 MiB input ring, 64.25 KiB weights and 512 KiB nonlinear tables. Construction/compile/upload host time 2128.2 ms; phase times are retained in JSON.
- Tile: explicit resident buffer sizes total 416.19 MiB, including 100 MiB input ring, 64.25 KiB weights and 512 KiB nonlinear tables. Construction/compile/upload host time 2089.9 ms; phase times are retained in JSON.

These are measured explicit allocation sizes, not a physical VRAM counter. The two A/B implementations coexist during comparison. The production query-resolve buffer is another 512 KiB per interval; driver/compiler/query-heap allocations are not exposed. Process RSS is recorded separately and must not be called GPU memory. Buffer reuse and packed storage are future optimizations, not assumed savings.

Warm input uploads and output readbacks (13,107,200 bytes each) are measured after benchmarking, separately from setup and compilation. Their host-path samples and full-extent pool checks are in `outside_timing_transfers`. As with the older 224.5 ms QKV upload, these are wrapper/emulation/driver host-path timings, not hardware bandwidth limits; this path is absent per frame. No graphics-interoperability result is claimed.

Adreno X2-90 driver 32.0.172.2; wgpu Python 0.32.0 / native runtime 29.0.1.1 / Python 3.12.14 x64 emulation, D3D12 timestamp period 52.083332062 ns/tick. Base power scheme: Balanced. The Windows power API observed **AC disconnected, battery 71%** after the runs; power source was not continuously sampled, so this is not an AC-powered performance result. Secure Boot registry reports enabled; boot-store and privileged firmware queries were denied. Both Qualcomm accelerator drivers report signed. Available power status and query limitations are retained in `machine.json`. No power, security, certificate or driver setting was changed.

## Provenance and retained failures

See [LLAMA_KERNEL_ASSESSMENT.md](LLAMA_KERNEL_ASSESSMENT.md) for the bounded reuse table, exact dispatch/stride/precision/extensions, signed-library requirements and decision. Pin: `2280f0fd163b03d4331d49e08460f66502e35854`; source hashes in `llama-sources-lock.json`, MIT notice in `licenses/llama.cpp-MIT.txt`. One candidate was measured; its tile organization was adapted into WGSL, without an OpenCL context, copies between APIs or a model-loader migration. It was not adopted.

The small invalid-layout generator is `scripts/repro_qnn_layout.py`; run `python scripts/repro_qnn_layout.py --layout token_first` in the pinned environment. It generates one deterministic 320×320 normalization/layout model and compares QNN GPU with NumPy. The result is retained in `qnn_reproducer_token_first.json`; no layout sweep was added. Historical independent-DLC invalid-layout results and HTP traces remain in `QKV_FOCUS.md`. The FP16 timeout remains classified as graph finalization, with no inference timing inferred from it.

Diagnostic follow-ups: `python scripts/trace_block3.py` and, sequentially after other GPU work, `python scripts/resident_followups.py`. Unit-test results are in `results/resident_c32/tests.log`.

No full network, game capture, accelerator split, distillation or temporal evaluation was added. A native signed-Hexagon experiment would need separate enablement and arithmetic validation; it is not the default next step. No full-network latency estimate is offered from this single-stage result.
