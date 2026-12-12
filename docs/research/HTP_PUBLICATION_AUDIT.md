# HTP E4 publication: bounded micro-tile audit

2026-10-26 · actual retained 106-node, 13,107,200-element publication graph.

**Micro-tiled/local execution is present, but this stock publication remains
about 1.175 seconds of accelerator execution. Stop this implementation.**
No useful NPU FFN, configuration correction or custom-DSP work followed.
The unchanged prior contract limitations remain: -0 becomes +0 and NaNs propagate
instead of publishing +0; the one captured real-input dataset is finite.

## Scope and provenance

The retained publication artifacts contained basic per-call timings and output,
but no finalized schematic or optrace. This audit therefore collected one bounded
finalization/profile and **one execution**, without steady timing loops or warmups.
`native/publication_builder.inc` is verified identical to the graph-construction
substring of preserved `native/htp_publication.cpp`. Same dimensions [102400,128],
same saved F16 input, constants, 106 operators, graph name and FLOAT16 request.
Only detailed/optrace profiling handles instrument finalization and execution.
All sampled power states were AC; an independent monitor samples during blocking
calls. Output matches the previous finite full-size reference bitwise.

The graph was compiled/executed with QAIRT v2.51.40.260930230134 and decoded with
that SDK's QnnHtpOptraceProfilingReader. This is **not** the older QKV normalization
trace. Source/runtime/artifact SHA-256 hashes, exact commands and compatibility
results are in `results/qk_attention/publication_optrace/` and `qk-sources-lock.json`.
Native code is ARM64. The source graph, earlier profiles and references remain intact.

One attempt to pass the raw opaque object directly to the viewer failed because
it was not a serialized profiling log. Captured scalar/hierarchical events and
unaltered opaque bytes were then wrapped **offline** using QnnSystemProfile API;
no second inference was performed. Unknown host header timestamps were left zero.
The matching official reader then decoded the captured data successfully. The
602,288,511-byte schematic, 1,292,776-byte opaque object, serialized log and all
decoder outputs are retained. Artifact sizes are not graph memory usage.

The decoder invocation includes zoom flags, but exported graph groups cover all
106 source operators and QHAS contains the full-graph summary. Structural topology
and runtime/system-service counts are reported separately, rather than assuming
the zoom isolated the graph. The capture's host/accelerator scope is not a new
throughput benchmark and has no cross-device timestamp correlation.

## Configuration and target identification

The actual native request contains graph precision FLOAT16 and **no explicit
finalization optimization value, VTCM reservation or SoC override**. HTP_QTI_AISW
reports V81, one NSP core, unknown SoC enum 0x7fffffff and an 8 MB request ceiling.
Windows identification X2E94100 comes from the preserved prior capability report;
the unknown enum is not guessed or overridden. Automatic target discovery was used.

The effective numeric optimization level is not returned by this profile. The
installed SDK documents optimization settings, but documentation defaults for
backend-extension settings are not proof of the value chosen by this native API
request. There is no evidence of a disabled micro-tile scheduler or a mismatch
between a requested target/optimization and the actual request. No documented
configuration discrepancy was found, so **no controlled correction was attempted**.
No claim is made that another optimization setting cannot change performance.

## What the finalized graph and trace show

The pre-optimization graph contains exactly 106 source operations: 31 multiply,
16 minimum, 15 round, 14 subtract, 14 maximum, 14 add, one abs and one sign.
The exported optimized structural graph has **34,927 records**;
QHAS separately reports 40,387 HTP nodes and 329 QNN nodes,
including internal/constant/runtime domains. These counts are not interchangeable
or an ISA instruction count.

| Structural lowered type | Records |
| --- | --- |
| q::SlicePad_shape_inplace | 17452 |
| q::Concat | 6134 |
| q::Mul.fp16 | 3272 |
| q::Min.fp16 | 1664 |
| q::ElementwiseRound.fp16.tcm | 1560 |
| q::Max.fp16 | 1456 |
| q::Sub.fp16 | 1456 |
| q::ForceFormat_Crouton | 616 |
| q::ConvLayer.fp16.s1.tcm | 616 |
| q::Reshape | 512 |
| q::ElementwiseAbs.fp16.tcm | 104 |
| q::*InputSlicePad | 34 |
| q::ElementWiseSign_fp16 | 32 |
| q::ConvLayer.opt.activations_to_vtcm | 16 |
| q::ConvLayer.opt.weights_to_vtcm | 2 |
| q::zero_to_vtcm.fp16 | 1 |

| Lowered operation | Source group | Representative input shapes | Output shapes |
| --- | --- | --- | --- |
| q::ElementwiseRound.fp16.tcm | round_first | [1, 1, 3952, 32] | [1, 1, 3952, 32] |
| q::Mul.fp16 | bin2_contribution | [1, 1, 3952, 32], [1, 1, 1, 1], [1, 1, 1, 1] | [1, 1, 3952, 32] |
| q::ConvLayer.fp16.s1.tcm | bin5_accumulate | [1, 8, 1196, 64], [1, 1, 4, 32], [1, 1, 1, 64], [1], [1, 1, 1, 2] | [1, 8, 1196, 32] |
| q::ForceFormat_Crouton | abs | [1, 1, 3952, 32] | [1, 1, 3952, 32] |

Examples use F16 data type 534 for activations and type 50 for integer metadata.
The layout transformations and shape/view records must not all be counted as
physical copies. Add accumulation is in some places lowered to TCM convolution
operations with `uses_hmx`; most elementwise work is labeled `uses_hvx`. This
trace supports those specific NPU resource labels, not GPU matrix-unit use or
adequate utilization for a useful FFN.

A concrete cross-operation local edge is `q::ForceFormat_Crouton` in source group
`abs` feeding `q::Min.fp16` in `cap_abs`, sharing a native [1,1,3952,32] F16 tensor.
Both records have zero logical DRAM accesses and nonzero VTCM accesses. Other
TCM round/multiply tiles and dependencies are retained in `audit.json`. This is
evidence of local intermediate reuse across operations, rather than absence of
tiling. It does not prove that every intermediate remains local until graph end.
There is no single fused implementation of the entire E4 expression: round,
multiply, min/max and subtract remain distinct lowered operations.

The decoded profile has **14,563 @Fill and 5,582 @Spill instances**, plus layout
conversions. These are backend VTCM materialization transfers, **not GPU register
spills**. They demonstrate that local execution coexists with nonlocal transfers.
The decoded `VTCM alloc` counter peaks at **7,856,128 bytes**,
matching QHAS's high-water field. This is reported graph allocation accounting,
not a hardware reservation query or proof of exclusive availability. The earlier
8 MB value is a request ceiling. Per-tile physical addresses, hardware reserved
bytes and independent physical-memory/bus measurements remain unavailable.

Qualcomm describes micro-tile inference as carrying smaller tiles through multiple
operations while coordinating scalar/vector/tensor work; it is distinct from GPU
GEMM tiling, Vulkan HPM placement and two-slot frame scheduling. Our evidence is
for this publication graph, not a universal confirmation of every advertised
benefit. [Qualcomm's description](https://www.qualcomm.com/news/onq/2023/03/snapdragon-8-gen-2-ai-powerhouse-deep-dive-video)
and the [SDK HTP profiling guide](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/htp_backend.html)
provide the terminology; the pinned installed SDK HTML/headers document this
specific decoder/API procedure.

## Cost attribution and limits

Host graphExecute with detailed/optrace is 1345.839 ms;
QHAS reports accelerator including acquisition 1176.397 ms and
execution excluding wait **1175.249 ms**. The preserved
profiling-off/basic result is ~1.17 seconds, consistent with this diagnosis.
Profiled finalization wall time is 15694.028 ms,
reported separately from execution. None is an allocation byte count.

| Decoded HTP type | Profile instances | Dominant-path cycles share |
| --- | --- | --- |
| q::Mul.fp16 | 3272 | 25.741% |
| q::ElementwiseRound.fp16.tcm | 1560 | 19.590% |
| q::Min.fp16 | 1664 | 14.243% |
| q::Max.fp16 | 1456 | 12.685% |
| q::Sub.fp16 | 1456 | 10.363% |
| @Spill | 5582 | 5.210% |
| @Fill | 14563 | 4.417% |
| q::Reshape | 480 | 2.446% |
| q::ElementWiseSign_fp16 | 32 | 1.683% |
| q::ElementwiseAbs.fp16.tcm | 104 | 0.971% |
| q::Concat | 812 | 0.899% |
| q::ForceFormat_Crouton | 616 | 1.204% |
| q::SlicePad_shape_inplace | 136 | 0.163% |
| q::*OutputSlice | 38 | 0.170% |

Multiply/round/min/max/subtract together account for about 82.6% of the decoded
dominant path. Fill/spill contribute another ~9.6%. Round alone does not explain
the whole cost. Source-QNN categories and HTP categories overlap hierarchically
and must not be added together; the table uses one HTP dominant-path partition.
These are decoder-attributed cycles, not independent exclusive wall timers.

The trace labels DMA, HVX and HMX work; HMX covers about 0.154% of the full timeline
according to this decoder's resource metric. Per-HVX shares are uneven. These are
observations about this capture, not a proof that utilization, bandwidth, register
pressure or a missing hardware feature is the primary cause. Fine-grained scalar
utilization and instruction-level stall causes are unavailable.

QHAS logical DRAM/VTCM fields can overlap/alias and are **not** interpreted as
physical DRAM bytes or bandwidth. The allocation counter does not establish
hardware capacity/reservation. Raw runtrace durations use tick fields; converted
`summary_time_us`/QHAS execution is used for the millisecond results above. For
example, the acquire event carries raw duration 2,659 while the decoder's summary
is 138.49 µs; the raw API label and converted fields are retained separately.
No conversion is silently applied to every event or summed across scopes.

The measured bottleneck is this many-operation publication formulation executing
on HTP, with substantial elementwise and materialization cost despite local reuse.
A hypothesis about improved fusion, fewer live branches or another formulation
requires a concrete cheaper implementation and new validation. Poor performance
alone does not show absent micro-tiling. No such implementation or documented
configuration error was established here; the NPU branch therefore remains closed.

## Reproduce the diagnosis without inference

`scripts/decode_publication.py` wraps the saved events and invokes the official
reader; it loads QnnSystem, not an HTP graph. Exact commands, source hashes,
SDK DLL hashes and reader configuration are preserved in `serialization_run.json`
and `decoder_run.json`. The underlying diagnostic launcher is
`scripts/publication_trace.py`; it refuses an existing capture directory and is
not part of regular reproduction or performance loops. Its one execution was
bounded by a 120-second watchdog. The analyzer/report scripts regenerate this
audit from the retained artifacts. No NPU FFN or custom Hexagon library is built.
