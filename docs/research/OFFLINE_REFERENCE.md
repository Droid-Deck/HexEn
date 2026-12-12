# Offline preset-B reference

2026-10-26 · 310.9.16.0 / WEIGHTS_CC_SMALL_FP8 · Windows ARM64 host, x64 Python.

**Complete offline image execution is implemented.** The smallest pinned valid
input is 33×33, with a 320×320 working field. All 31 blocks execute using the
extracted weights; the final run took 13.93 seconds across the recorded block
intervals. This is an explicitly approximate arithmetic reconstruction, not a
validated NVIDIA replacement. No weights or stages are synthesized.

## Inventory and validation

The extraction validator authenticates all **77 records / 113,887,490 packed bytes /
11 stage files**, exact sizes, hashes, stage paths, nonoverlap and full byte
coverage. The pinned small descriptor SHA-256 is `2d7fea90ce037d31af4a1d508d30be107b35de4adc7085fc1ff5d6701c01a83b`.
The per-record [decoder inventory](results/offline/decoder_inventory.json) and
[full inventory](results/offline/final33/inventory.json) include descriptor traces,
external slots and uncertainty status. Byte integrity does not prove numerical semantics.

| Blocks | Required operation / decoder | Status and evidence |
|---|---|---|
| 0 | Reset features, packed FP16 lift, C32 FFN and window attention | Implemented; existing primitive fixtures and same-policy complete-block closure |
| 1–2, 3–4, 5–6, 7–8 | C32/64/128/256 encoder, half pairwise pool, learned C→2C transition | Implemented; explicit padded extents and E4 skips; generic decoder address checks |
| 9–10 | C512 split FFN A/Q0/Q2, 16-head local attention, pool and 512→1024 | New bit-scattered decoder; all four encoder/decoder split records match pinned scalar C++ output exactly |
| 11–18 | C1024 global FFN, special QKV tiles, normalized global attention, projection | All eight special QKV records match scalar C++; generic projections checked; seeded/split arithmetic approximated |
| 19 | 1024→512 projection, nearest upsample and level4 scaled skip | Implemented from pinned graph |
| 20–21 | C512 split FFN and local attention | Implemented; same scalar packing checks |
| 22–29 | Four decoder levels, learned 2C→C projections, upsample/scaled encoder skips, local blocks | Implemented; C32 raw residual kept distinct from E4 publication |
| 30 | Scaled main/adapter merge, C32 block, packed half 32→4 head, reset composition | Implemented; all 512 head half addresses unique; twelve unused output channels verified zero |
| Eight ViT attention payloads | 2 bytes each, role unknown | Preserved, recorded as F16 views in inventory; pinned graph does not consume them. Attention stages themselves execute. No claim that these bytes are semantically understood |

Borrowed topology/layout sources: RDNA3 `aa3922846437185fbc94eaf62243f2e00d323408`
and OpenDLSS `9d08f4184bbcb9d858e2fb7a7834ec0837a9d2f1`; scheduling/layout
also checked against the locally pinned WebCuda source. Their MIT notices are
retained upstream and in NOTICE. The B descriptor selects the 31-block topology;
arithmetic shared with A remains a reconstruction assumption, not B parity.
Packing transcription closure against another implementation does not validate
the original packing interpretation against NVIDIA.

## Frame and display contract

The supported contract is **first frame/reset, automatic masks disabled**. The
pinned input shader seeds history RGB with current RGB and overwrites it only
when both history and motion are usable. Thus no motion/depth/history is missing
for this mode. Temporal mode is not implemented. For it the missing inputs are a
previous output with validity, motion texture and its UV/scale contract, reset/
first-frame latch and optional depth plus inversion convention; exposure/HDR
codec integration would additionally require the game's color/exposure contract.

Inputs here are already an **LDR sRGB-code proxy in [0,1]**. Full photographs are
explicitly resized to a square with Pillow Lanczos (33 or 128), including aspect
ratio distortion for nonsquare sources; no generated noise is added to RGB.
Three model noise feature lanes use seed3108 and gain1. The constant feature is1,
style0, local tone1, structure1, skin/other masks−1 and last lane0. These are
explicit test settings, not a claim to reproduce the existing native fixtures'
automatic-mask configuration. The old early-encoder helper's constant.125 and
zero tone/structure defaults remain unchanged; this runner sets its own controls.
RGB/history lanes use h(h(rgb−.5)×.125). The 320 field samples one reflected
integer source coordinate then nearest MIRRORED_REPEAT, matching the pinned
image shader plus sampler. Pool padding is zero; window phases are tracked per
resolution across encoder and decoder, without cyclic wrapping or masks.

The head is saved **before composition** as `raw_head.npy` (320×320×4). It produces
RGB corrections and a temporal blend logit; reset disables blending. Composition
uses the recovered F32 FMAs, algebraically proxy + headRGB/4, then clips [0,1] and
stores half toward zero. PNG uses RNE 8-bit conversion. No exposure compensation,
gamma transform, tone mapping, sharpening or contrast adjustment is applied.
`unclipped_rgb.npy`, `display_rgb.npy` and the exact resized `input_proxy.npy` are
retained. `scripts/recompose_offline.py` reapplies only that documented epilogue
to saved raw heads, without inference.

## Numerical contract and memory

E4 publications, restored half cubic, native normalization/reduction trees,
custom exponentials, physical key order, half residual scales, pooling and skip
bindings are retained. **Every GEMM, QK and PV deliberately uses FP32 BLAS plus
half output**, with a post-added rounded residual, replacing seeded F13 and the
global split-K schedule. FP16 lift/head accumulation uses FP32 BLAS too.
PCG integer hashing is recovered; Gaussian transcendental functions use NumPy
F32 instead of GPU intrinsic bits. These differences apply to the full baseline
and are not silently called faithful arithmetic. The prior faithful primitive
and block references are unchanged.

The C32, C64 and global C1024 bodies match the existing reference exactly for raw
and published outputs **under that same explicit GEMM policy**. This is limited
implementation closure, with new decoded weights supplied to both, not an
independent full-network reconstruction comparison. New split/QKV packing checks
and 36 unit tests pass.

Peak process working set for the final single-image run was
791.3 MiB; ending working set
232.3 MiB. Scores are processed in chunks of eight
windows; weights decode per block; only transition checkpoints, selected boundaries
and scalar summaries are retained. The checkpoint files enable inspection and
manual continuation; the current CLI reruns from the input rather than offering
automatic checkpoint resume. No full activation dump or full-network latency
extrapolation is made.

## Outputs, fixtures and claims

- [Smallest 33×33 final output](results/offline/final33/output.png), [raw head](results/offline/final33/raw_head.npy), [31 summaries](results/offline/final33/stages.json).
- [Chelsea 128 comparison](results/offline/chelsea_comparison.png), [camera 128 comparison](results/offline/camera_comparison.png).
- [Independent scene provenance and hashes](assets/offline-scenes/provenance.json): astronaut/coffee calibrate; Chelsea/camera evaluate. Four public scikit-image v0.18.3 photographs form a small feasibility corpus, not representative game/sequence calibration.
- [Packing crosschecks](results/offline/packing/validation.json), [implementation closure](results/quant_ffn/implementation_closure.json).

Public native fixtures **do exist** at pinned RDNA3
`docs/ngx-verification/310.9.16/`: NGX 310.9.16.0 default/preset2, RTX5090,
Tomb Raider 2013 at1920×1080/2560×1440/3840×2160, reset, constant depth/zero motion,
intensity1/style0/tone1/structure1/skin−1/**UseAutoMask1**. Input photographs are
under the sibling310.8.0 directory; they are the same source scene at three sizes.
Our resized scenes/settings do not match. Cropping/resizing an output would not
make a matching fixture because the network has global context. No such comparison
is reported. Source/version/settings and fixture hashes are in the source lock.

| Claim | Current evidence |
|---|---|
| Full-network execution | Yes, smallest valid geometry plus two held-out128×128 scenes, all stages finite |
| Agreement with another complete reconstruction | Not established; only same-policy block closure and scalar packing checks |
| Agreement with native NVIDIA preset B | Not established; matching reset/mask/size fixtures needed |
| Visual/temporal acceptance | Not established; images are inspectable, no temporal run |

## Reproduce

From the project root (existing venv and extracted assets):

```powershell
.venv/Scripts/python.exe scripts/fetch_offline_scenes.py
.venv/Scripts/python.exe scripts/validate_offline_packing.py
.venv/Scripts/python.exe scripts/offline_inference.py assets/offline-scenes/chelsea.png results/offline/reproduced33 --size 33
.venv/Scripts/python.exe scripts/offline_inference.py assets/offline-scenes/camera.png results/offline/reproduced_camera128 --size 128
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

Downloads are public and hash checked. The extracted model is not downloaded or
redistributed. All old QK/C32/FFN sources and numerical defaults remain preserved.
