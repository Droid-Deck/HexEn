# QK work distribution: bounded compiler inspection and exact candidate

2026-10-26 · reconstructed 310.9.16.0 preset B · Snapdragon X2 Elite Extreme.

**Retain original QK plus tiled PV. Reject the one 512-lane local-tile candidate
and stop this whole-window local-tiling approach for now.** It matches tested bits
but takes **21.996 ms/block versus 18.903 ms** for original QK in fresh AC
controls (16.36% slower). Against rejected tiled128 it is essentially
unchanged: 21.993 versus 21.946 ms, with no useful speed gain.
No unchanged graphics benchmark was repeated because there is no credible win.
The NPU publication branch remains closed.

## Bounded compiler evidence

Read and preserve [QK_ATTENTION.md](QK_ATTENTION.md),
[HTP_PUBLICATION_AUDIT.md](HTP_PUBLICATION_AUDIT.md), their manifests and kernel
sources. Every prior QK-manifest source is verified unchanged. The inspection
used standard OpenCL program/build/kernel/subgroup queries and a local tool
inventory. Executable program binaries were saved with hashes, without parsing,
disassembly or reverse engineering. No unsupported vendor flags were tried.
The inspected PATH/bundled tools did not expose an Adreno ISA/counter workflow;
that absence was not made a blocker or expanded into a tooling project.

The physical device reports `Qualcomm(R) Adreno(TM) X2-90 GPU`, driver
`OpenCL 3.0 QUALCOMM build: 888.0 Compiler E031.52.05.00`.
The final captured opaque whole-program executable is 64,764 bytes; it includes
all retained entry points plus the candidate, not just one kernel.
`compiler/driver_final/` retains the logs, exact flags, queries and binary.

| Observed supported query/build fact | Result | Limit of interpretation |
| --- | --- | --- |
| Actual strict driver program flags | -cl-std=CL1.2 | Separate fast-math dense program unchanged |
| Build status/log | Success / Pass | No ISA, unroll or register report |
| Program binary type | Executable (4), one device | Opaque whole-program object; not instruction count |
| Standard program IL query | Success, zero bytes | No interpretable vendor IR returned |
| Kernel workgroup limits | All four: maximum 1,024; no fixed required size | 512 verified before benchmarking |
| Kernel local bytes | Original 0; other three 16,384 | Not HPM or process residency |
| Kernel private bytes | Original/exact128/exact512 144; FP32 112 | Not registers or spill counts |
| Preferred multiple | 8 for all | Not an occupancy measurement |
| Subgroup query for 128 lanes | Maximum subgroup size 64; count 2 | Query result, not measured active waves |
| Subgroup query for 512 lanes | Maximum subgroup size 64; count 8 | Same qualification |
| ISA/register allocation/spills/counters | Unavailable in inspected facilities | No fallback/occupancy/bandwidth cause asserted |

A single supplementary compile used bundled Clang 23, target **generic SPIR64**,
OpenCL 1.2, O2, emitting textual LLVM IR. It is an **unlinked, non-Adreno
front-end artifact**, never submitted to the driver, and does not substitute for
Qualcomm ISA or driver IR. It also explains why a builtin call cannot establish
a software implementation. The exact command/log and IR are preserved.

| Generic Clang SPIR64 observation | Meaning | Adreno conclusion |
| --- | --- | --- |
| F13 QK: two call sites to f13; two retained 16-channel product loops | The outer two-group structure expanded in this illustrative IR | Actual driver expansion unknown |
| f13 remains an external declaration, with no body in this IR | Helper-body lowering not established by this unlinked artifact | Actual helper inlining/unit loop unknown |
| FP32: one lexical fma builtin call in retained 32-step loop and accumulator phi | Visible serial dependency in this front-end representation | Neither native FMA ISA nor software fallback established |
| Tiled preload/score loops and signed constant divide/index operations remain | Front-end loop/address structure visible | Actual machine instructions/strength reductions unknown |

Actual Adreno F13 helper expansion, channel-loop unrolling and explicit FMA
lowering therefore remain unknown. Private-memory metadata cannot resolve them.
The bounded inspection ends here; none of these unknowns postponed the controlled
work-distribution test.

## Source facts and the single selected candidate

| Source fact at 320×320 | Original QK | Rejected tiled128 F13 | Rejected tiled128 FP32 | New tiled512 F13 |
| --- | --- | --- | --- | --- |
| Lanes/group | 128 | 128 | 128 | 512 |
| Scores/thread | 1 | 32 | 32 | 8 |
| Groups/window | 32 | 1 | 1 | 1 |
| Total groups | 51,200 | 1,600 | 1,600 | 1,600 |
| Threads/window | 4,096 | 128 | 128 | 512 |
| Q/K local bytes/group | 0 | 16,384 | 16,384 | 16,384 |
| Local barriers in QK | 0 | 1 before scoring | 1 before scoring | 1 before scoring |
| Preload Q and K values/thread | none | 16 each | 16 each | 4 each |
| Score loop | one score | stride 128 | stride 128 | stride 512 |
| Arithmetic | two F13 K16 groups | same F13 | 32 ascending explicit FMA; final half | same F13 |
| Dependencies | max exponent + integer sum; half/group | same, repeated scores/thread | one dependent FP32 accumulator/score | same F13, fewer scores/thread |

Original QK indexes each scalar score by key/query/window, loads the same Q row
for multiple keys and reads K rows in physical key order. The cache may satisfy
repeated global requests; its effectiveness is unmeasured. Tiled kernels first
cooperatively load contiguous Q channels and reordered K into the same two
[64,32] F32 local arrays, then index `Q[query*32+c]` / `K[key*32+c]`.
Prior remains `prior[query*64+order[key]]`. Integer division/modulo and channel
address calculations are source/IR facts, not measured instruction costs.

The selected candidate is exactly the rejected F13 tile body with its entry name
changed and its two cooperative preload/output strides changed **128→512**.
Thus each thread preloads four Q/K values and computes eight scores instead of
16 Q/K values and 32 scores. Layout, total payload, arithmetic, one barrier and
one group/window stay fixed. It changes scheduling and work assignment, including
preload distribution and barrier participation; it does not isolate each possible
occupancy or barrier effect individually.

`choice.json` records this one configuration after kernel-specific query checks
and before benchmark manifests. The kernel maximum is 1,024 and each work-item
axis permits at least 512. No smaller query-row alternative, 256/1,024-lane trial
or tuning sweep was implemented. Per-call buffer allocations stay unchanged.
The hypothetical FP32 entry point remains for inspection only; no FP32 replacement
or relaxed arithmetic is used in this experiment.

Both ordered F13 K16 reductions, half score boundaries, prior, physical order and
preceding normalization/scaling are preserved. Softmax, tiled PV, dense kernels,
publications, raw residual bindings and shifted-window padding are unchanged.
The original kernel source is a verified unchanged prefix of the new file.
The primary and new diagnostic CLI defaults remain original QK plus tiled PV.

## Correctness

The candidate matches the existing independent arithmetic reference bitwise at
all **128 full-block boundary checks** (eight cases ×16), plus direct QK score,
softmax and PV probes, normalization probes and raw-output pooling. Full-size
window permutations also match. Signed-zero/zero, cancellation, small E4 values,
large direct Q values, K16 boundary contributions and shifted odd-size padding
are included by the retained fixtures. Reference/model files are reused unchanged;
no new numerical approximation was introduced.

| Case | Boundaries | Direct score/softmax/PV probes | Norm probe | Permutation publication/pool checks |
| --- | --- | --- | --- | --- |
| scene | 16/16 bitwise | bitwise | bitwise | 14 |
| centre | 16/16 bitwise | bitwise | bitwise | 14 |
| lower_left | 16/16 bitwise | bitwise | bitwise | 14 |
| edges_phase0 | 16/16 bitwise | bitwise | bitwise | 0 |
| edges_phase1 | 16/16 bitwise | bitwise | bitwise | 0 |
| edges_phase2 | 16/16 bitwise | bitwise | bitwise | 0 |
| edges_phase3 | 16/16 bitwise | bitwise | bitwise | 0 |
| zero | 16/16 bitwise | bitwise | bitwise | 0 |

The three full inputs are resized/cropped views of one source image. Permutations
are layout checks, not new scenes or video frames. The existing dense-projection
approximation relative to the faithful candidate remains; this experiment neither
accepts image quality nor establishes NVIDIA parity. The 32 prior unit tests pass,
and hardware/reference checks are separate from those tests.

## Fresh balanced AC comparisons

Each of repeated and eight-window-ring inputs runs A-B-B-A for **original vs512**,
then separately A-B-B-A for **rejected128 vs512**. Every interval has two seconds
warmup and five measured seconds. All sampled power states are AC. Identical raw
inputs, weights, exact numerical contract, tiled PV and complete-block scope are
used. This is 16 intervals, not a comparison of historical and fresh timings.

GPU QK is its kernel event duration. Full-block GPU span runs from input/seed
START to final publication END, including inter-kernel gaps/preemption. Host time
includes bind/submit/final completion; elapsed throughput additionally includes
loop bookkeeping. Event creation is charged; event extraction, CPU reference
calculations and all diagnostic reads are outside performance intervals.
No pooling/downstream layer is included in these performance scopes; raw-output
pooling is independently validated. Buffers remain resident inside the block.

| Control | Input | Order | Mode | Calls | QK GPU ms | Block GPU ms | Host ms | Elapsed/call ms | Results/s | Block call SD ms | Block p05–p95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control | repeated | 0 | control | 250 | 7.344 | 18.913 | 20.022 | 20.024 | 49.939 | 0.437 | 18.328–19.953 |
| control | repeated | 1 | wide | 217 | 10.434 | 21.983 | 23.039 | 23.042 | 43.400 | 0.353 | 21.663–22.847 |
| control | repeated | 2 | wide | 218 | 10.441 | 21.978 | 22.984 | 22.986 | 43.505 | 0.349 | 21.675–22.882 |
| control | repeated | 3 | control | 252 | 7.331 | 18.886 | 19.882 | 19.884 | 50.293 | 0.436 | 18.309–19.882 |
| control | ring | 0 | control | 251 | 7.333 | 18.889 | 19.984 | 19.985 | 50.037 | 0.467 | 18.299–19.998 |
| control | ring | 1 | wide | 218 | 10.470 | 22.032 | 22.941 | 22.943 | 43.586 | 0.447 | 21.708–22.945 |
| control | ring | 2 | wide | 218 | 10.459 | 21.989 | 23.025 | 23.028 | 43.426 | 0.401 | 21.678–22.801 |
| control | ring | 3 | control | 252 | 7.381 | 18.922 | 19.917 | 19.919 | 50.204 | 0.424 | 18.331–19.905 |
| exact | repeated | 0 | exact | 218 | 10.431 | 21.957 | 23.014 | 23.017 | 43.446 | 0.440 | 21.643–22.837 |
| exact | repeated | 1 | wide | 218 | 10.461 | 21.977 | 22.969 | 22.971 | 43.533 | 0.333 | 21.675–22.798 |
| exact | repeated | 2 | wide | 217 | 10.448 | 21.999 | 23.094 | 23.096 | 43.297 | 0.384 | 21.662–22.962 |
| exact | repeated | 3 | exact | 218 | 10.405 | 21.948 | 22.988 | 22.991 | 43.496 | 0.350 | 21.642–22.779 |
| exact | ring | 0 | exact | 217 | 10.419 | 21.934 | 23.103 | 23.106 | 43.280 | 0.349 | 21.641–22.784 |
| exact | ring | 1 | wide | 218 | 10.462 | 22.016 | 22.991 | 22.993 | 43.492 | 0.376 | 21.685–22.834 |
| exact | ring | 2 | wide | 217 | 10.448 | 21.982 | 23.115 | 23.118 | 43.256 | 0.339 | 21.663–22.795 |
| exact | ring | 3 | exact | 217 | 10.404 | 21.946 | 23.100 | 23.103 | 43.285 | 0.372 | 21.638–22.809 |

| Fresh comparison | Input | Baseline block ms | 512 block ms | Change | Delta ms | Typical within-interval call SD ms |
| --- | --- | --- | --- | --- | --- | --- |
| control | repeated | 18.899 | 21.981 | 16.303% | 3.081 | 0.394 |
| control | ring | 18.906 | 22.011 | 16.422% | 3.105 | 0.435 |
| exact | repeated | 21.952 | 21.988 | 0.162% | 0.036 | 0.377 |
| exact | ring | 21.940 | 21.999 | 0.268% | 0.059 | 0.359 |

| Fresh comparison | Input | Baseline QK interval means ms | 512 QK interval means ms | Baseline QK call SD range ms | 512 QK call SD range ms |
| --- | --- | --- | --- | --- | --- |
| control | repeated | 7.331–7.344 | 10.434–10.441 | 0.206–0.229 | 0.150–0.167 |
| control | ring | 7.333–7.381 | 10.459–10.470 | 0.249–0.258 | 0.283–0.309 |
| exact | repeated | 10.405–10.431 | 10.448–10.461 | 0.176–0.321 | 0.185–0.200 |
| exact | ring | 10.404–10.419 | 10.448–10.462 | 0.180–0.208 | 0.176–0.249 |

All timed fields also retain per-call SD, p05/p95, minimum/maximum and count in `analysis.json`.

The ~3.1 ms loss versus original QK is repeatable in both styles and exceeds the
observed call variation; every candidate interval is slower than both surrounding
original controls. Original QK remains the default.

Differences versus tiled128 are only **0.036–0.059 ms** (0.16–0.27%), within observed
per-call variability (~0.36–0.38 ms typical SD), with only two intervals/mode/style.
The data show no useful gain; fine speed ordering is treated as **inconclusive**,
not as proof of exact equivalence. Interval mean ranges and per-call distributions
are both retained. There is no claim of independent samples or statistical
significance from correlated GPU calls.

Fresh original QK is ~18.9 ms here, versus ~19.46 ms historically. That cross-cohort
difference is not credited to the candidate. Likewise, historical FP32 measurements
are context only and were not rerun or used to infer hardware arithmetic limits.

## Decision and remaining hypotheses

The hypothesis that reducing scores/thread from 32 to eight would restore the
local tile's performance is **not supported by this configuration**. More lanes
and queried subgroups per group did not recover the reuse benefit. This does not
prove work distribution is irrelevant in general; local access, group residency,
barrier participation, cache behavior and actual instruction scheduling remain
unmeasured. The private-byte query is unchanged at 144 and does not identify a
register bottleneck. Modeled Q/K payload requests remain 26,214,400 bytes for both
tiled kernels versus 1,677,721,600 in the original source model; these are not
physical DRAM bytes or bandwidth measurements.

No credible complete-block win exists, so **graphics coexistence was skipped**.
No extra buffering, transfer optimization or unchanged graphics/control run was
introduced. The previous bounded two-slot evidence remains applicable only to
that retained measured implementation; no new device-overlap or presentation
claim is made. No HPM migration/probe, FP32 PV experiment, full-model assembly,
game injection, driver/security change or NPU publication reopening was attempted.

## One materially different next experiment

Prototype **subgroup-cooperative F13 QK directly from the existing global layout**,
without a whole-window local tile: distribute each 16-product F13 group across
lanes, use subgroup data exchange to compute the exponent maximum and bounded
integer-unit sum, then preserve the two dependent half publication points and
prior. The source exposes parallel per-product work, whereas both local-tile
variants leave the whole reduction on one thread. This changes reduction
parallelism rather than trying another local tile size.

This is a proposal, not an assumed speedup or an implementation added here.
It must first prove bitwise behavior, including cancellation/zero and subgroup
partitioning, before the same block-level comparison. Do not expand numerical
contracts or resume a local-tiling sweep. One block's result cannot be multiplied
to estimate U-Net latency or establish useful neural rendering alongside a game.

## Reproduction and provenance

```powershell
.\.venv\Scripts\python.exe scripts/qk_work_distribution.py build
.\.venv\Scripts\python.exe scripts/qk_work_distribution.py validate --tag fresh_wide
.\.venv\Scripts\python.exe scripts/qk_work_distribution.py analyze-all --tag fresh_wide
.\.venv\Scripts\python.exe scripts/qk_work_distribution.py compare --tag fresh_ac
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Use fresh tags; existing run directories are refused. The standard compiler-query
helper is `native/qk_compiler_inspect.cpp`; exact build commands are in
`build_qk_compiler_inspect.json`, and the pinned final inspection command is in
`compiler/driver_final/run.json`. It builds/queries programs but executes no block.
The generic front-end command is `compiler/generic_command.json`. Inspection
artifacts are saved without interpreting opaque driver bytes.

`scripts/analyze_qk_work_distribution.py` audits the retained named cohorts;
`report_qk_work_distribution.py` regenerates this report. All source objects,
measured binary/controller hashes, runtime hashes, reference links, build options,
choice-before-measurement evidence and compiler artifacts are pinned in
`qk-work-sources-lock.json`. Existing reports, defaults, kernels and numerical
references remain preserved.
