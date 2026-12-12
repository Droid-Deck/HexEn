# Complete offline image audit and A8 quality decision

Continuation of Quantized contiguous FFN on Hexagon, 2026-10-26.

**Defer A8 image-quality acceptance; retain the successful NHWC HTP implementation and its existing performance baseline.** The camera reversal is localized to global attention weighting around blocks15–16 within the frozen reconstruction. It is not explained by an output-file, weight-transpose or scene/encoding mismatch. One tested boundary remedy—rounding dequantized FFN output to half—does not improve quality consistently and is not promoted.

The audit produced40 complete diagnostic offline runs. No QK micro-optimization, new execution backend, HPM/custom-DSP work, QAT, distillation or game injection was introduced. No repeated detailed-profile failure was attempted.

## Frozen baseline and scope of trust

[audited_manifest.json](results/image_quality/audited_manifest.json) covers all31 stages,77 weight records, their hashes/decoders/shapes, residual sources, U-Net skips, publication boundaries and remaining approximations. The prior source/report/artifact/runtime hashes are unchanged, including the retained native executable. Both scene inputs, both weight transpositions, constant bytes, scale/offset encodings and actual HTP output selection pass exact checks. The new instrumented deployment run matches the old raw head bitwise; actual A8/A16 variants also reproduce their previous heads.

There are no synthetic weights or omitted network operations. Eight two-byte ViT attention payloads remain uninterpreted, as in the pinned implementation; those attention operations execute. Their bytes are listed in the manifest. This is an explicit semantic uncertainty, not proof that the payloads are irrelevant to NVIDIA. Decoder interpretation and shared A/B arithmetic still lack independent native B validation.

| Model portion | Working shape for the320 field | Residual / skip and publication contract |
|---|---|---|
| Pre block0 | 320×320×32 | Half lift; FFN raw residual comes from that lift; attention residual is raw FFN; E4 adapter skip retained |
| Encoder1–2 | 160×160×32 | Pool consumes raw b0; E4 block inputs; raw b2 pool then learned32→64 |
| Encoder3–4 | 80×80×64 | Expert FFN; E4 FFN attention residual; raw pool then64→128 |
| Encoder5–6 | 40×40×128 | Same family; raw pool then128→256 |
| Encoder7–8 | 20×20×256 | Same family; raw pool then256→512 |
| Encoder9–10 | 12×12×512 | Bit-scattered A/Q0/Q2 split FFN; raw pool then512→1024 |
| Global11–18 | 8×8×1024 | Special QKV tile decode/interleave; E4 exp numerator distinct from half denominator; E4 FFN attention residual |
| Decoder19–21 | 12×12×512 |1024→512, upsample and scaled b10 skip; split FFNs/local attention |
| Decoder22–23 | 20×20×256 |512→256 and scaled b8 skip |
| Decoder24–25 | 40×40×128 |256→128 and scaled b6 skip |
| Decoder26–27 | 80×80×64 |128→64 and scaled b4 skip |
| Decoder28–29 |160×160×32 |64→32 and scaled b2 skip; first C32 FFN retains raw merge as residual |
| Post30/head |320×320×32 →4 |Scaled main/b0 adapter merge; raw merge FFN residual; packed half head with4 live /12 verified-zero physical outputs |

Pool uses half pair-adds and half×.25, E4 publication and zero extension at aligned low levels. Upsamples use nearest coordinates/cropping with learned scales. Phase counters continue per resolution across encoder/decoder; there is no circular window wrap. C32 attention retains raw FFN, wider blocks use published FFN. The full weights come only from the authenticated310.9.16.0 WEIGHTS_CC_SMALL_FP8 extraction.

**Remaining arithmetic approximations:** downstream dense projections, QK and PV use FP32 BLAS, half output and post-added half seed rather than seeded F13/split-K. Lift/head accumulation is also BLAS; noise hashing is recovered but Gaussian transcendentals use NumPy. Native normalization, half reductions, custom exponentials, cubic and E4 publications are retained. These assumptions are frozen and identified per stage, not silently treated as proven B behavior.

## Input, output and comparison domains

Reset mode uses current RGB for the history-colour lanes by the documented branch; no history/motion/depth is claimed. Model noise features use seed3108/gain1, constant1, style0, tone/structure1 and disabled automatic-mask features−1. Source pixels are assumed sRGB-code values; no ICC/gamma/exposure transform is performed. UI correction and automatic-mask estimation are absent and must be disabled in a matching native experiment. SkinStrength−1 is not generally “off” when auto masks are enabled.

The exact input proxy, projected tensor, model/code/input hashes and all consumed FFN substitutions are recorded. The photo tests resize to128×128 and mirror-pad to the recovered320 field. Native game crops are320×320; the whole screenshot proxy is320×180 with original aspect ratio and recovered padding to320×320. Valid ROI and padding are separately measured at each spatial level, with separate axis extents.

Primary image comparisons use **unclipped F32 raw RGB in sRGB-code units**, before display conversion, with peak1 for PSNR. Raw head RGB and its temporal logit are reported separately. Every diagnostic stores raw/published boundaries; [stage_errors.csv](results/image_quality/stage_errors.csv) includes NRMSE, max error, bias, changed E4 codes, half changes and valid/padding regions. Boundary summaries also retain ranges, finite checks and E4 clipping counts. Native internal quantized clipping is not claimed observable; source encodings and simulation clipping remain separately identified.

Display images use the documented F32 composition FMAs, clipping[0,1], half toward-zero store and RNE8 PNG conversion. No enhancement or tone mapping is applied. Absolute difference images share **black0 / white≥0.05 code units**; signed images share neutral0 / endpoints±0.05. No per-image normalization is used.

| Evidence label | What it establishes |
|---|---|
| Recovered arithmetic reference | Full102400-row block0 seeded-F13/E4/half FFN, including the raw lift residual; downstream remains approximate |
| Approximate deployment baseline | All31 stages under the frozen BLAS/half/E4 contract; old/new heads bitwise equal |
| Native NVIDIA parity | Unresolved; no matching native tensor/control/noise fixture and no accessible authorized NVIDIA host |
| Visual / temporal acceptance | Static relative inspection only; no temporal contract implemented or temporal claim |

The word `recovered` in directory names always means **recovered FFN with the same approximate downstream**, not a fully F13 whole-model or native NVIDIA reference. Full-field recovered FFNs match the earlier4096 sampled reference rows exactly; reference coverage is no longer restricted to those samples.

## Camera reversal: earliest divergence and causal evidence

Both held-out scenes run deployment, recovered FFN, adapted float, native-encoding simulation and actual A8/A16 FFN substitutions through identical downstream code. A8 and A16 simulations are kept separately, giving six substitution tensors plus the deployment baseline.

The first intended difference is at block0 FFN. A16 remains closer than A8 through encoder and early global block outputs. Across all recorded boundaries, the first valid-ROI ranking reversal is **b15_attention_P** (A16/A8 NRMSE0.4817/0.4700 against deployment); the first block-output reversal is **b16_raw** (0.5205/0.4337). From there the A16 error remains larger through the bottleneck and decoder. This is not inferred solely from the final picture.

| Internal global-attention boundary | A16 full-field NRMSE vs deployment | A8 full-field NRMSE vs deployment |
|---|---:|---:|
| b14 projected QKV | 0.283349 | 0.382776 |
| b14 normalized K | 0.266882 | 0.324646 |
| b15 projected QKV | 0.350732 | 0.390955 |
| b15 normalized K | 0.406197 | 0.344825 |
| b15 QK scores | 0.422942 | 0.318544 |
| b15 half exponential denominator | 0.432714 | 0.182789 |
| b16 QK scores | 0.630938 | 0.411137 |
| b16 context before final E4 | 0.855806 | 0.453102 |
| b16 context after E4 | 0.856512 | 0.454923 |

At b15, raw K is still slightly closer for A16 (0.36865 vs0.37477), but its normalized direction error is larger, and the dot-product/denominator discrepancy increases. Neither normalization nor denominator is zero or nonfinite in the probe. At b16, the large context discrepancy already exists **before final E4 publication**; that publication alone does not explain it. [Global probes](results/image_quality/global_attention_probe.json) retain raw QKV, normalized Q/K/V, scores, exponential values, independent numerator publication and denominator.

These are controlled downstream substitutions; all other candidate values—including encoder skip branches—stay unchanged. Each row is compared to the same deployment raw-RGB output:

| Camera A16 intervention | Raw-RGB RMSE |
|---|---:|
| Unchanged actual A16 | 0.03784237 |
| Only half-round the FFN output | 0.02682605 |
| Only restore b15 attention output | 0.01037441 |
| Only restore b16 attention output | 0.00651294 |
| b16 reference QK scores/weights, candidate V and residual | 0.00621872 |
| b16 reference V, candidate QK weights and residual | 0.03027702 |
| Only restore b18 bottleneck publication; candidate encoder skips retained | 0.00321752 |

The QK-weight substitution removes most of the final drift while preserving candidate values/residuals; the V-only substitution does not. Restoring the bottleneck with candidate skip branches also removes most of the drift. Thus the causal amplification is localized to the global weighting/context branch around b15–16 and its propagation through the bottleneck. This supports a specific localization, not a generic claim about nonlinear sensitivity.

A local arithmetic crosscheck replaces QK/PV with seeded K16 F13 at the **same published operands**. The b16 A16/A8 context NRMSEs remain0.85654/0.45502, close to the BLAS results0.85651/0.45492. Therefore the observed local ranking is not removed by restoring just QK/PV arithmetic. Upstream FFN/QKV and the complete downstream were not changed to F13 in that check. Whether the same sensitivity occurs in a fully recovered whole model or native NVIDIA remains unproven; do not promote this localization into an architectural/native conclusion.

### Binding and simulator checks

The audit verifies raw residual provenance, scales/offset signs, F32 submissions, S8 weight transposes, NHWC layout, source scene matching, source output filenames and dequantized values byte-for-byte. The actual camera/held-out input tensors and both old HTP heads reproduce exactly. There is no evidence of a file-selection or transpose defect causing this reversal.

One simulator precision defect was fixed in a **new simulation path**, without changing the retained graph or old results: static codes were correct, but the old simulator used requested double-precision weight scales instead of their submitted F32 values. The new simulator reads actual tensor configurations and static bytes. It changes0 A8 values in either photo,99 A16 values for camera and83 for Chelsea out of3,276,800. Camera FFN E4 publication and final head are unchanged, so this defect does not explain the camera reversal. Chelsea can change after propagation; corrected results are used below. Hardware accumulator precision remains unknown.

## Held-out quality evidence and the one boundary remedy

A native-output adapter would normally hand raw half values to the recovered C32 residual path. The explicit tested remedy is `h(dequantized FFN)`, retaining the same native affine output, input/raw residual source, weights, activation and NPU graph. Because E4 publication already rounds through half, this primarily changes the subsequent raw attention residual seed. No blanket A16 replacement or other quantization remedy was added.

| Scene / input | A8 raw PSNR vs recovered-FFN anchor | Half-boundary candidate |
|---|---:|---:|
| Held-out camera128×128 | 43.410 dB | 43.133 dB |
| Held-out Chelsea128×128 | 44.371 dB | 45.831 dB |
| STK forest native320 crop | 39.473 dB | 35.563 dB |
| STK night native320 crop | 44.782 dB | 45.805 dB |
| 0 A.D. native320 crop | 46.164 dB | 46.364 dB |
| Xonotic HUD native320 crop | 48.749 dB | 48.775 dB |
| Entire STK night frame as320×180 proxy | 36.346 dB | 36.330 dB |

The boundary change improves some scenes but worsens camera and reduces forest PSNR by about3.91 dB. It is **rejected as a general remedy**. The complete night proxy shows a visible contrast/detail shift relative to the reconstructed anchor; HUD text remains readable in this static sample, with differences concentrated around glyph/icon edges. These are relative observations, not an aesthetic/native acceptance test.

Four source-disjoint official game screenshots cover foliage/fine texture, dark lighting, high-contrast edges, stone detail and HUD text. The Xonotic frame includes its live HUD-layout editor overlay and is identified as such, not ordinary gameplay. The whole night proxy shares a source with the night crop and is not counted as another independent scene. Sources are [SuperTuxKart](https://supertuxkart.net/Gallery), [0 A.D.](https://play0ad.com/media/screenshots/) and [Xonotic](https://xonotic.org/images/); exact URLs, SHA256 hashes, JPEG provenance and crop coordinates are in [corpus.json](results/image_quality/games/corpus.json) and source.json for the whole frame. They are compressed public screenshots, not lossless engine render buffers. No evaluation source is used in calibration; the original astronaut/coffee encodings stay frozen. This is a small static corpus, not representative HDR/1080p/temporal validation.

No temporal input contract has been implemented in this runner. No synthetic motion/history sequence or repeated reset image is presented as evidence about flicker, swimming or ghosting.

### Performance accounting

Only the changed half-boundary candidate was timed again:1200 AC calls, **3.0704 ms median / 3.3583 ms p95**, including pack, RAW driver transfers, the complete section and dequantization/half rounding. Input codes and actual QNN output bytes are unchanged; the returned F32 buffer equals half-RNE of the retained dequantization exactly. Its generated source/build and [verified contract](results/image_quality/half_candidate/verified_contract.json) are retained. The original0.934 ms device /3.002 ms complete measurement is preserved and not repeated. It is historical, not a fresh paired overhead comparison. Basic profiling follows steady timing; no detailed-profile retry or per-operation timing/accumulator claim is made.

## Native reference status

No authorized NVIDIA capture host is available in the known connections; local hardware is Qualcomm. The public preset-B PNGs match model version but not these inputs, dimensions, masks/UI correction or known noise conditions. The documented native capture hosts are absent from the inspected source checkout; the existing frame/sequence runners execute the reconstruction.

[NATIVE_CAPTURE.md](NATIVE_CAPTURE.md) provides the exact capture procedure, recovered ABI source, typed controls, upload/readback contracts and failure checks. [Native requests](results/image_quality/native_request) contain exact RGBA uploads, prepared16/lift32 tensors, source/model hashes and settings. A crucial unresolved condition is that no verified public NGX setter for seed3108 was found. A producer must provide authoritative effective noise/feature evidence or revise the reference contract based on captured features; a deterministic screenshot alone is insufficient. No native parity is claimed, and these unavailable prerequisites were not made a blocker for the internal experiments.

## Reproduce and inspect

The public audited runner refuses an existing output directory, avoiding silent reuse of completed cached results. It records exact inputs/model/code/FFN provenance and separates raw head/RGB from display conversion:

```powershell
.venv/Scripts/python.exe scripts/audited_image.py assets/offline-scenes/camera.png results/new_camera --size 128x128 --ffn recovered
.venv/Scripts/python.exe scripts/audited_image.py assets/quality-games/stk_night.jpg results/new_night --size 320x180 --ffn htp8
.venv/Scripts/python.exe scripts/quality_audit.py
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

`--ffn recovered` restores only block0 FFN; `--ffn deployment` retains the BLAS FFN; `--ffn htp8` executes the retained NPU component. `htp8-half` is an explicitly rejected boundary experiment, not the default. The HTP model requires the recovered320×320 working field. Large native frames require a separately shaped graph and are not inferred from this run. Native driver access is needed for HTP; CPU-only reference execution needs no NVIDIA machine.

Full experiment scripts: `quality_trace.py`, `quality_simulation_audit.py`, `quality_submitted_trace.py`, `quality_attention_probe.py`, `quality_f13_attention_probe.py`, `quality_interventions.py`, `quality_qk_v_interventions.py`, `quality_games.py`, `quality_whole_frame.py`, `quality_visuals.py`. The fixed experiment scripts can resume their named cached cases; use fresh outputs/the audited public runner for new sources or settings. Executed network-runner revisions are identified in per-case provenance; source objects preserve the earlier instrumented runner revision as well as the final rectangular extension. A fresh33×33 run of the new CLI matches the retained final33 raw head exactly.

- [Camera substitutions and shared-scale errors](results/image_quality/camera/comparison_fixed_scale.png).
- [Chelsea substitutions](results/image_quality/chelsea/comparison_fixed_scale.png).
- [Forest crop](results/image_quality/games/stk_forest/comparison_fixed_scale.png), [night crop](results/image_quality/games/stk_night/comparison_fixed_scale.png), [0 A.D.](results/image_quality/games/ad_queens/comparison_fixed_scale.png), [HUD](results/image_quality/games/xonotic_hud/comparison_fixed_scale.png).
- [Complete night proxy](results/image_quality/games/stk_night_whole/comparison_fixed_scale.png).
- [Numerical summary](results/image_quality/quality_summary.json), [stage errors](results/image_quality/stage_errors.csv), [interventions](results/image_quality/camera_interventions.json), [39 passing tests](results/image_quality/unit_tests.log).

**Decision:** keep the fast A8 implementation as an experimental component, reject the half-boundary remedy, and defer complete-image acceptance. The next gate is a matching native preset-B reset capture with verified effective inputs/controls, followed by a comparison of the complete baseline and A8 variant. Do not expand backend/deployment scope or extrapolate a1080p budget from this FFN.
