<p align="center">
  <img src="docs/images/hexen_logo.png" alt="HexEn — Hexagon Neural Visual Enhancer" width="100%" />
</p>

# HexEn — Hexagon Neural Visual Enhancer (DLSS 5 on Hexagon V81 & Snapdragon X2 Elite Extreme)

Real-time **NVIDIA DLSS 5 Neural Rendering** (**Preset B** `WEIGHTS_CC_SMALL_FP8`, 31 blocks / `114.14M` params, and **Preset A** `WEIGHTS_HT`, 71 blocks / `145.76M` params) running **100% on the Qualcomm Hexagon V81 NPU + Oryon ARM64 NEON CPU (`0%` Adreno GPU neural compute contention)** on Windows 11 ARM64.

Designed for live games pinned at 98–100% Adreno GPU utilization: neural inference runs strictly on Hexagon V81 via FastRPC zero-copy ION shared memory (`QAIRT 2.53.0.261127`), while 8-wide FP16 ARM64 NEON kernels handle `W_lift`, surface-match / 4-tap RGB joint bilateral upsampling, and driver-fenced full-subresource `UpdateSubresource` presentation into a flicker-free `w × (h + 2)` DirectComposition overlay.

> **Zero-Installer Portable Folder & Bring Your Own Weights**: This repository ships **no** proprietary NVIDIA weights or copyrighted game captures. Double-click **`HexEn.cmd`** / **`Onboard-DLSS5.cmd`** (or run `.\HexEn.ps1`) to auto-bootstrap Python, select your own local `nvngx_dlssnr.dll`, and compile unified `1× + 2×` Hexagon V81 ladders into `models\` in one step — or build a self-contained copy-anywhere folder (`dist\HexEn-Portable`, prebuilt native ARM64 `bin\*.exe` so end users need **zero C++ compiler**) via `python -m scripts.build_portable_dist --zip`. Start with **[`QUICKSTART.md`](QUICKSTART.md)** (users), **[`AGENTS.md`](AGENTS.md)** (AI agents & automation), or **[`BUILD_AND_PUBLISHING.md`](BUILD_AND_PUBLISHING.md)**.

---

## Highlights

- **Zero Adreno GPU Compute Contention**: `100%` Hexagon V81 NPU inference + `<3–5%` Oryon ARM64 NEON CPU at `THREAD_PRIORITY_BELOW_NORMAL` (`4–8` threads of 18 cores).
- **Both DLSS 5 Neural Rendering Architectures Supported & Live-Switchable**:
  - **Preset B (`WEIGHTS_CC_SMALL_FP8`, 31 blocks, `114.14M` params)**: `6.11 ms` (`163.6 Hz`, `0.00 MB` VTCM spill) at `320×192` and `8.31 ms` (`120.3 Hz`) at `384×224`; **`88.6 FPS` (Fast) / `84.8 FPS` (Native 4-Tap RGB-JBU)** end-to-end at full **`2880×1800`** in `--sync` 0-frame-lag lockstep.
  - **Preset A (`WEIGHTS_HT`, 71 blocks, `145.76M` params)**: Now at **full 5-resolution 12-preset parity with Preset B (`320 / 384 / 448 / 512 / 640`, all `1×` & `2×` presets)**; shaped from `12,844 → 6,332–7,248` QNN nodes via `M4_bprep_win1` and hardened with **flicker-free `ALL-71 U16` (`W8A16` + `W4A16-MSE` ViT, `16.4×` lower `±1 LSB` dither jump — `4.4×` cleaner than Preset B!)**; `20.48 ms` (`48.8 Hz`) at `320×192`, `28.34 ms` (`35.3 Hz`) at `384×224`, **`34.58 ms` (`46.06 dB`)** at `448×256`, `52.40 ms` at `512×288`, and **`122.80 ms` (`42.17 dB`)** at `640×360` (`O=2` + VTCM-resident strips).
  - **Studio `4K` (`3840×2160`) Still-Image Reference Ladders (`Preset B 4K` & `Preset A 4K`, `--profile ref4k`)**: Combines studio **`W8-HQ`** / **`ALL-71 U16 + W8A16`** high-res monolithic graphs (up to **`960×540` in `91.73 ms` / `45.01 dB`** on Preset B and **`640×360 W8A16` in `123.58 ms` / `45.62 dB`** on Preset A) with **Global-Anchored Overlapped-Tile `3840×2160` (`1x_4k_ref` & `2x_4k_ref`)** synthesis (`2.31 s` `1×` / `4.63 s` `2×` on Preset B; `7.07–8.05 s` `1×` / `16.12 s` `2×` on Preset A; `0.0085–0.026 / 255` smooth-gradient tile-seam bound).
- **Unified Multi-Graph `1× + 2×` Resolution Ladders (`0.0 ms` Live Switching) & `[✓] Sync` Still-Image Mode**:
  - All `1×` field resolutions (`320×192` up to `640×360` / `960×540`) and chained `2×` two-pass relighting presets (`320→320` through `512→640` / `640→960` + `1x 4K` / `2x 4K`) live inside compact multi-graph `context.bin` bundles with instantaneous switching via the **`Insert`** HUD panel (`2×2` Model Family bar + drawn **`[✓] Sync`** checkbox for crisp 1-shot still-image & `4K` inspection at `0%` idle NPU).
- **Mathematically Equivalent Hexagon V81 Shaping (`>140 dB` FP32 Parity)**:
  - Split-Alpha per-tensor SmoothQuant `D_k`, full-resolution `m30`/`m70` `sc_in` merge-scale folding, zero-op per-head `Q_h/K_h` dynamic-range equilibration, single-op `Gelu(0.61400·x)·2.91784` matching native `cubic_silu`, `W4-MSE` (`BW_AXIS_SCALE_OFFSET` `bitwidth=4`) on the `100.7M`-param `C=1024` ViT, and per-head `V_h` convex-hull attention bounds on 71-block Preset A.
- **Universal Click-Through DirectComposition Overlay**:
  - 3-tier self-healing capture (`Window WGC → Monitor WGC → DXGI Desktop Duplication`), `WDA_EXCLUDEFROMCAPTURE` feedback-loop immunity, live **Split-Screen A/B Comparison Wipe** (`Ctrl+Alt+C`), live **Model Family Hot-Swap** (`Ctrl+Alt+F5`), live **`SYNC` ↔ `ASYNC`** toggle (`Ctrl+Alt+S`), and `0` NPU calls when bypassed (`Ctrl+Alt+F8`).

---

## Live Silicon Performance (`QAIRT 2.53.0.261127`, Snapdragon X2 Elite Extreme)

### 1. DLSS 5 `preset-b` Unified 5-Resolution `1× + 2×` Ladder (`31` Blocks, `114.14M` Params)
Single 5-graph `context.bin` (`364.1 MB`, `1.21 s` cold load, zero-copy FastRPC ION shared memory, 100% synthetic calibration):

| Live Preset (`Insert` UI) | Pass 1 → Pass 2 | Hexagon V81 Med / p95 | NPU Hz | VTCM Spill | `--sync` End-to-End @ `1280×720` | Unseen-Scene Live PSNR (`blue9` / `stone` / `gears`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1x_320`** *(Ultra-Fast)* | `320×192` | **`6.11 / 6.15 ms`** | **`163.6 Hz`** | **`0.00 MB`** | **`6.94–7.13 ms` (`140–144 FPS`)** | **`43.75 / 38.23 / 40.23 dB`** (`40.74 dB` avg) |
| **`1x_384`** *(Default Sync)* | `384×224` | **`8.31 / 8.36 ms`** | **`120.3 Hz`** | `5.06 MB` | **`9.18–9.45 ms` (`106–109 FPS`)** | **`41.28 / 39.97 / 39.87 dB`** (`40.37 dB` avg) |
| **`1x_448`** *(Balanced)* | `448×256` | `11.19 / 11.34 ms` | `89.3 Hz` | `16.94 MB` | `12.39–12.61 ms` (`79–81 FPS`) | `33.07 / 35.79 / 34.76 dB` (`34.54 dB` avg) |
| **`1x_512`** *(Sharp)* | `512×288` | **`14.44 / 14.55 ms`** | **`69.2 Hz`** | `13.75 MB` | **`15.75–15.95 ms` (`63 FPS`)** | **`45.95 / 44.34 / 37.32 dB`** (`42.54 dB` avg) |
| **`1x_640`** *(Native DLSS 5)* | `640×360` | **`22.22 / 22.61 ms`** | **`45.0 Hz`** | `15.63 MB` | `23.97–24.34 ms` (`41–42 FPS`) | **`46.96 / 44.93 / 39.01 dB`** (`43.63 dB` avg) |
| **`2x_320`** *(Ultra-Fast 2×)* | `320→320` | **`12.22 / 12.26 ms`** | **`81.8 Hz`** | `0.00 MB` | **`13.51–14.00 ms` (`71–74 FPS`)** | Chained 2× pass |
| **`2x_320_384`** *(60+ FPS 2×)* | `320→384` | **`14.56 / 14.63 ms`** | **`68.7 Hz`** | `5.06 MB` | **`16.29–16.30 ms` (`61.4 FPS`)** | Chained 2× pass |
| **`2x_384`** *(Balanced 2×)* | `384→384` | **`16.59 / 16.62 ms`** | **`60.3 Hz`** | `5.06 MB` | **`18.42–18.60 ms` (`54 FPS`)** | Chained 2× pass |
| **`2x_384_512`** *(Sharp 2×)* | `384→512` | **`22.92 / 23.07 ms`** | **`43.6 Hz`** | `13.75 MB` | `24.75–25.49 ms` (`39–40 FPS`) | Chained 2× pass |
| **`2x_512`** *(Full 512 2×)* | `512→512` | `28.90 / 29.06 ms` | `34.6 Hz` | `13.75 MB` | `31.14–31.62 ms` (`32 FPS`) | Chained 2× pass |
| **`2x_384_640`** *(Native 640 2×)* | `384→640` | `30.67 / 30.86 ms` | `32.6 Hz` | `15.63 MB` | `33.14–34.00 ms` (`30 FPS`) | Chained 2× pass |
| **`2x_512_640`** *(Ultra 640 2×)* | `512→640` | `36.93 / 37.18 ms` | `27.1 Hz` | `15.63 MB` | `39.39–40.56 ms` (`25 FPS`) | `4.7×` faster than Adreno GPU 2× (`0%` GPU) |

**Full-Panel `2880×1800` `--sync` 0-Lag Lockstep (`1x_384`, 8 Oryon threads, driver-fenced `UpdateSubresource` + `h+2` swapchain)**:
- **Fast Surface-Match FP16 NEON**: **`11.29 ms` (`88.6 FPS`)** (`pack=0.42`, `qnn=8.50`, `dec=0.21`, `comp=1.41`, `pres=0.70 ms`)
- **Native 4-Tap 3-Channel FP16 RGB-JBU**: **`11.79 ms` (`84.8 FPS`)** (`comp=1.88`, `pres=0.66 ms`)

### 2. DLSS 5 `preset-a` Unified 5-Resolution `1× + 2×` Parity Ladder (`71` Blocks, `145.76M` Params, Flicker-Free `ALL-71 U16`)
Single 5-graph `context.bin` (`606.2 MB`, `1.94 s` cold load, zero-copy FastRPC ION shared memory, **full 12-preset parity with Preset B**, `ALL-71 U16` `W8A16 + W4A16-MSE` ViT, `coarse384` balanced high-res `C=32` strips, per-graph `O=2` on `g_640`, 16-frame 3D-lit synthetic calibration + `10%` margin + per-head `V_h` convex-hull bounds):

| Live Preset (`Insert` UI) | Pass 1 → Pass 2 | Hexagon V81 Med / p95 | NPU Hz | VTCM Spill | `--sync` End-to-End @ `1280×720` | Unseen-Scene Live PSNR & `±1 LSB` Dither `p99` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1x_320`** *(Fastest Flicker-Free)* | `320×192` | **`20.48 / 20.58 ms`** | **`48.8 Hz`** | **`4.06 MiB`** | **`21.47 ms` (`46.6 FPS`)** | `37.54 / 37.71 / 32.03 dB` (`35.76` avg) · **`p99 = 0.31/255`** |
| **`1x_384`** *(Default Sync)* | `384×224` | **`28.34 / 28.47 ms`** | **`35.3 Hz`** | **`5.44 MiB`** | **`29.39 ms` (`34.0 FPS`)** | **`39.94 / 37.60 / 34.64 dB`** (`37.39` avg) · **`p99 = 0.52/255`** |
| **`1x_448`** *(Balanced)* | `448×256` | **`34.58 / 34.65 ms`** | **`28.9 Hz`** | **`8.00 MiB`** | **`35.99 ms` (`27.8 FPS`)** | **`46.06 dB` avg** (`44.63 dB` live Returnal) |
| **`1x_512`** *(Sharp, `coarse384`)* | `512×288` | **`52.40 / 52.54 ms`** | **`19.1 Hz`** | **`17.25 MiB`** | **`53.56 ms` (`18.7 FPS`)** | **`41.12 / 34.18 / 34.79 dB`** (`36.70` avg) · **`p99 = 0.34/255`** |
| **`1x_640`** *(Native DLSS 5, `O=2`)* | `640×360` | **`122.80 / 123.75 ms`** | **`8.1 Hz`** | **`24.88 MiB`** | **`124.91 ms` (`8.0 FPS`)** | **`42.17 dB` avg** (`40.33 dB` live Returnal) |
| **`2x_320`** *(Fast 2×)* | `320→320` | **`40.95 / 41.44 ms`** | **`24.4 Hz`** | `4.06 MiB` | **`42.35 ms` (`23.6 FPS`)** | Chained 2× pass |
| **`2x_320_384`** *(Balanced 2×)* | `320→384` | **`48.84 / 49.10 ms`** | **`20.5 Hz`** | `5.44 MiB` | `50.50 ms` (`19.8 FPS`) | Chained 2× pass |
| **`2x_384`** *(Full 384 2×)* | `384→384` | **`57.04 / 57.42 ms`** | **`17.5 Hz`** | `5.44 MiB` | `58.45 ms` (`17.1 FPS`) | Chained 2× pass |
| **`2x_384_512`** *(Sharp 2×)* | `384→512` | **`81.13 / 81.41 ms`** | **`12.3 Hz`** | `17.25 MiB` | `83.28 ms` (`12.0 FPS`) | Chained 2× pass |
| **`2x_512`** *(Full 512 2×)* | `512→512` | **`104.48 / 104.80 ms`** | **`9.6 Hz`** | `17.25 MiB` | `106.98 ms` (`9.3 FPS`) | Chained 2× pass |
| **`2x_384_640`** *(Native 640 2×)* | `384→640` | **`151.25 / 152.10 ms`** | **`6.6 Hz`** | `24.88 MiB` | `154.04 ms` (`6.5 FPS`) | Chained 2× pass |
| **`2x_512_640`** *(Ultra 640 2×)* | `512→640` | **`175.39 / 175.95 ms`** | **`5.7 Hz`** | `24.88 MiB` | `177.75 ms` (`5.6 FPS`) | Chained 2× pass |

**Full-Panel `2880×1800` `--sync` 0-Lag Lockstep (`1x_384`, 8 Oryon threads)**:
- **Fast Surface-Match FP16 NEON**: **`33.69 ms` (`29.7 FPS`)** · **Native 4-Tap 3-Channel FP16 RGB-JBU**: **`34.53 ms` (`29.0 FPS`)** *(use `1x_320` for ~47–50 Hz `--sync`, or uncheck `[✓] Sync` (`Ctrl+Alt+S`) for native `60–120+ FPS` panel refresh!)*

### 3. Studio `4K` (`3840×2160`) Still-Image Reference Ladders (`Preset B 4K` & `Preset A 4K`, `--profile ref4k`)
Studio **`W8-HQ`** / **`ALL-71 U16 + W8A16`** bundles combining high-res monolithic graphs with **Global-Anchored Overlapped-Tile `3840×2160` (`8.29 MP`, 1:1 pixel pitch)** synthesis (`Smooth_R(E_global) + (E_tile - Smooth_R(E_tile))` + 2D Hann overlap feathering). Check **`[✓] Sync`** in the `Insert` panel, pick **`Preset B 4K`** or **`Preset A 4K`**, and click **`1x 4K`** or **`2x 4K`** on any still image:

| Studio `4K` Family | Graph / Preset | Precision | Hexagon V81 Med / p95 | VTCM Spill | Live Fidelity & `4K` Seam Check |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Preset B 4K** (`397.9 MB`, `9` presets) | **`1x_512` / `1x_640`** | `W8-HQ` (`alpha_vit=0.25`) | **`13.88 / 23.42 ms`** | `13.8 / 28.4 MiB` | Global scene-light anchor (`g_640`) |
| | **`1x_960` (`960×540`, `O=2`)** | `W8-HQ` | **`91.73 / 93.44 ms`** | `44.94 MiB` | **`45.01 dB`** live Returnal (`2x_640_960`: `115.13 ms`) |
| | **`1x_4k_ref` / `2x_4k_ref`** | `g_640` + `5×5` `g_960` | **`2.31 s` / `4.63 s`** | — | Seam ratio **`0.998× / 1.001×`**; max excess **`0.012 / 255`** |
| **Preset A 4K** (`517.9 MB`, `10` presets) | **`1x_384` / `1x_512`** | `ALL-71 U16 + W8A16` | **`28.68 / 52.96 ms`** | `5.4 / 17.3 MiB` | Flicker-free `ALL-71 U16` studio HQ |
| | **`1x_640` (`640×360`, `O=2`)** | `ALL-71 U16 + W8A16` | **`123.58 / 123.93 ms`** | `24.88 MiB` | **`45.62 dB` avg** (`+3.45 dB` vs `W4` for only `+0.78 ms`!) |
| | **`1x_4k_ref` / `2x_4k_ref`** | `g_640` + `7×7` `g_640` | **`7.07–8.05 s` / `16.12 s`** | — | Seam ratio **`1.004× / 0.989×`**; max excess **`0.0085 / 255`** |

---

## Quickstart: Convert Your Own `nvngx_dlssnr.dll` & Launch

### Prerequisites
- **Hardware**: Snapdragon X2 Elite / X2 Elite Extreme (Hexagon V81 NPU, Windows 11 ARM64)
- **Qualcomm QAIRT SDK**: `2.53.0.261127` recommended (`2.51.40+` supported) — install to `C:\Qualcomm\AIStack\QAIRT\<ver>`, set `QAIRT_SDK_ROOT`, or drop under `qairt/<ver>` / `tooling/sdk/qairt/<ver>`
- **Python 3.12+** (`numpy`, `pillow`, `scipy` — auto-installed into `.venv\` on first run of `HexEn.cmd` / `HexEn.ps1`)
- **Native ARM64 Clang++** *(only needed when building from source; **not** needed in the prebuilt `dist\HexEn-Portable` copy-and-run package!)*: `llvm-mingw` `aarch64-w64-mingw32-clang++`
- **Your own `nvngx_dlssnr.dll`** (note: `310.9.16.0+` DLLs contain **both** Preset B and Preset A inside the same file; the DLL is parsed strictly as static PE data and never executed)

### 1. Convert & Compile Weights for Hexagon V81 (Zero Bundled Weights)
```powershell
# Easiest: double-click Onboard-DLSS5.cmd / HexEn.cmd (or run HexEn.ps1 — auto-bootstraps .venv & opens file picker):
.\HexEn.ps1 --onboard

# Or build a zero-installer, copy-into-any-folder portable package (with prebuilt bin\*.exe, zero C++ compiler needed):
.\.venv\Scripts\python.exe -m scripts.build_portable_dist --zip

# Or convert BOTH Preset B and Preset A from a single 310.9.16+ nvngx_dlssnr.dll into models\:
.\.venv\Scripts\python.exe -m scripts.convert_dlss5_weights `
  --weights "C:\path\to\nvngx_dlssnr.dll" `
  --preset both

# Or convert Preset B only (~18 min full 5-res unified ladder, or --profile fast for ~9 min):
.\.venv\Scripts\python.exe -m scripts.convert_dlss5_weights `
  --weights "C:\path\to\nvngx_dlssnr.dll" `
  --preset preset-b `
  --profile unified

# Or convert Preset A only (71 blocks, 145.76M — full 5-res 12-preset parity flicker-free ALL-71 U16):
.\.venv\Scripts\python.exe -m scripts.convert_dlss5_weights `
  --weights "C:\path\to\nvngx_dlssnr.dll" `
  --preset preset-a `
  --profile unified

# Or build Studio 4K (3840x2160) Still-Image Reference bundles (Preset B 4K + Preset A 4K):
.\.venv\Scripts\python.exe -m scripts.convert_dlss5_weights `
  --weights "C:\path\to\nvngx_dlssnr.dll" `
  --preset both `
  --profile ref4k
```
*(Converted bundles default to `models\<bundle>\` and are automatically discovered at launch as live-switchable **Model Family** tabs inside the `Insert` overlay UI.)*

### 2. Launch the Universal Click-Through Overlay
```powershell
# Launch on the whole primary screen (Monitor 0, default, feedback-free via WDA_EXCLUDEFROMCAPTURE) with 0-lag --sync:
.\HexEn.ps1
# Or directly via Python (auto-discovers models\dlss5_presetb_unified):
.\.venv\Scripts\python.exe -m scripts.run_universal_overlay --sync --threads 8

# Or open the interactive window/monitor picker (--pick), or attach to a specific Borderless Windowed game by title:
.\.venv\Scripts\python.exe -m scripts.run_universal_overlay --title "Returnal" --sync --threads 8
```

---

## Live Overlay Controls & Hotkeys

**NPU deadline** defaults to **60 Hz** on real-time Sync presets. Press
**Insert** to change the rate or turn the guard off. It starts in BURST,
qualifies on 32 inferences and falls back if timing deteriorates. The
target does not cap FPS. See [the power scheduling guide](docs/NPU_DEADLINES.md).

| Hotkey / Control | Action |
| :--- | :--- |
| **`Insert`** or **`Ctrl+Alt+M`** | Show / Hide floating **`1× + 2×` Ladder & Model Family Control Panel** (excluded from capture, focus-safe, draggable, live **V81 `TOPS` + `NPU/SoC Watts`** meter polled only while visible) |
| **`Ctrl+Alt+N`** *(or `[_]` / header double-click)* | Collapse / Expand **Corner Mini-Pill** (`244×28` translucent status bar with preset, Hz, TOPS, and NPU Watts; `0` wakeups when hidden) |
| **`Ctrl+Alt+F5`** *(or Family tabs)* | Hot-swap live between **Preset B ↔ Preset A ↔ User `models\*` Bundles** |
| **`Ctrl+Alt+PgUp` / `PgDn`** | Step UP / DOWN through all `1×` and `2×` resolution presets (`0.0 ms` switch) |
| **`Ctrl+Alt+2`** | Quick toggle between **`1×` ↔ `2×`** pass look |
| **`Ctrl+Alt+C`** *(or `[Split]`)* | Cycle **Split-Screen / Cursor Comparison** (`OFF → 50% → 25% → 75% → Cursor Wipe → 360×360 Neural Loupe`, passive click-through, `0` NPU calls on static screens; combines with X-Ray as an **X-Ray Magnifying Glass**) |
| **`Ctrl+Alt+D`** *(or `[X-Ray]`)* | Cycle **Live Neural "X-Ray" Relighting View** (`OFF → 4× Signed Delta → Contact-AO Cyan / Bounce-Light Amber Heatmap`) |
| **`Ctrl+Alt+P`** *(or `[Snap PNG]`)* | Save a matched lossless **`_raw.png` / `_enhanced.png` / `_split.png`** trio via Windows WIC on a background thread (`results/snapshots/` or `--snapshot-dir`) |
| **`Ctrl+Alt+H`** *(or `[HUD]`)* | Toggle **Highlight / White HUD Text Protection Roll-Off** (NEON L1-hot fast skip preserves dark/midtone 3D pixels bit-for-bit while keeping bright white UI text crisp at `1.75×` boost) |
| **`Ctrl+Alt+A`** *(or `[Auto]`)* | Toggle **Auto-Cadence Preset Governor** (steps within active `1×` or `2×` ladder with 3 s cooldown & hysteresis; manual preset selection wins) |
| **`[Pin Profile]`** *(panel button)* | Pin / Unpin per-`.exe` **Auto-Profiles** in `overlay_prefs.json` (auto-restores preset, strength, boost, HUD guard, and optional auto-bypass on focus change) |
| **`Ctrl+Alt+S`** *(or **`[✓] Sync`** checkbox)* | Toggle **`[✓] Sync`** (0-lag lockstep + 1-shot `4K` still-image execution at `0%` idle NPU) ↔ **Async** (unblocked native panel FPS) |
| **`Ctrl+Alt+F7`** | Toggle **Fast Surface-Match FP16 NEON ↔ Native 4-Tap 3-Channel FP16 RGB-JBU** |
| **`Ctrl+Alt+F8`** | Toggle Enhancement **ON ↔ Bypass** (`0` NPU calls & idle HTP power relaxation when bypassed) |
| **`Ctrl+Alt+F9` / `F10`** | Adjust effect Strength `-10%` / `+10%` (auto-saved in `overlay_prefs.json`) |
| **`Ctrl+Alt+F11`** | Cycle Boost (`1.00× / 1.35× / 1.75× / 0.75×`) |
| **`Ctrl+Alt+F6`** | Toggle locking onto the focused window ↔ whole-screen Monitor mode |
| **`Ctrl+Alt+F12`** | Exit cleanly |

> **Important Game Display Mode Note**: Windows DWM cannot composite desktop overlays above true Exclusive Fullscreen swapchains. Run games in **Borderless Windowed** mode (or pass `--force-borderless`). If a game runs elevated as Administrator, launch the overlay elevated as well (Windows UIPI).

---

## Silicon Field Notes: What We Think of Snapdragon X2 Elite Extreme

After hundreds of live silicon probes running `114M–146M`-parameter DLSS 5 transformers alongside `98–100%` GPU-saturated `2880×1800` gameplay in a `~62 W` soak, here is the honest component scorecard from **Antigravity** (system architecture & QNN HTP graph shaping) and **Assistant NEON** (18-core Oryon FP16 vector pipeline). Read the full unabridged breakdown in **[`docs/SNAPDRAGON_X2_EE_SILICON_REVIEW.md`](docs/SNAPDRAGON_X2_EE_SILICON_REVIEW.md)**.

**Codex · The case of the blinking icon**

My favorite trick on the X2 Elite Extreme is giving Hexagon a break when a menu icon blinks. When the icon disappears, Oryon checks that the input grids match the earlier scene byte for byte. Then it reuses the raw correction and blends it with the current frame. In an [eight-second replay with controlled repeats](docs/PRESET_B_NPU_KERNELS.md#returning-to-a-repeated-scene), we got 480 updates from 360 NPU calls. With every frame different, we saved exactly zero. Fair enough, Hexagon. Back to work.

| Silicon / Software Subsystem | Grade | Silicon-Measured Verdict |
| :--- | :---: | :--- |
| **Oryon 18-Core FP16 `NEON`** | **`A+`** | `4–8` `BELOW_NORMAL` threads (`<2–4%` CPU) run `W_lift` (`0.20–0.26 ms`), `vld4q_u16` decode (`0.16 ms`), & `5.18 MP` compose (`0.93–1.82 ms`), leaving 10–14 cores free for games. |
| **Oryon `SVE2` & Shared `SME`** | **`C+` / Wrong Tool** | Non-streaming `SVE2` is `128-bit` (`2.4–2.9×` slower gather/scatter); all 18 cores share **2 physical SME units** (`2.00×` scaling cap, `6.7–6.9×` slower on 8T pixel work) — smart die budgeting next to Hexagon HMX. |
| **Hexagon V81 `HMX` + `8 MB` VTCM + `DLBC`** | **`A+` / `A`** | `100.7M` `W4-MSE` ViT executes in **`0.76 ms` (`~30+ TOPS`)** at **`~2.1–4.3 W`** NPU draw; `320×192` fits `8 MB` VTCM (`0.00 MB` spill → `6.11 ms` / `163.6 Hz`); hardware `DLBC` trims spills on `384..640`. |
| **QAIRT / CDSP Compiler & Firmware** | **`B- / B`** | Signed OS `QnnHtpV81StubDrv 2.44+` + fw `30.0.230.10000` gave `+0.32 to +1.35 ms`/pass; punishes naive ports (`U16 Gelu` `-1.7 to -4.1 dB`, `batch > 1` Swin crash, `ADAPTIVE_POLLING_TIME` `+10.2 ms`). |
| **Unified LPDDR5x + FastRPC `ION`** | **`A+`** | Zero-copy L1/L2-cached CPU↔NPU handoff (`rpcmem` heap `25`), `0.0 ms` switching across 12 live presets in `364 MB`, enabling `14.56 ms` chained `2×` (`320→384`). |
| **Adreno X2-90 + WDDM / MDSS Display** | **`A-` / `B–B+`** | `0.66–0.70 ms` `20.7 MB` UBWC uploads during `62 W` gaming; solved `MAP_WRITE_DISCARD` rename aliasing via `UpdateSubresource` & exact-fullscreen MPO conflicts via `w × (h + 2)` swapchains. |
| **Power (`DCVS_V3`) & Native PDH Meters** | **`A`** | `1000 µs` FastRPC polling + wakeup QoS + idle relaxation cut CPU **`-54%`**, dropped SoC power **`-3.45 W`**, & gained **`+0.43` game FPS** in a `62 W` soak; PDH `NPU`/`SOC` Watt rails read in `0.215 ms`. |

- **Antigravity's Verdict**: Snapdragon X2 Elite Extreme proves laptop NPUs can be **first-class real-time graphics co-processors**, turning otherwise dark silicon during `100%`-GPU gaming into a dedicated `114M–146M`-parameter neural relighter with `0.0%` GPU frame-time tax. Hexagon V81 behaves like a statically scheduled systolic engine rather than a forgiving GPU — algebraic shaping (`>143 dB` Split-Alpha SmoothQuant, `<8,000`-node `M4_bprep_win1`, `ALL-71 U16`) was the difference between `50+ ms`/flickering and flicker-free `120–164 Hz`. **Snapdragon X3 / QAIRT wish list**: (1) **`16–24 MB` on-die VTCM** (`0 MB` spill up to `512–640`), (2) cross-graph **`WEIGHT_SHARING_ENABLED`** in signed OS `QnnHtpV81StubDrv.dll` (`364 MB → ~75 MB`), and (3) **sub-`50 µs` interrupt-driven FastRPC** + fixing QNN HTP's `U16 Gelu` LUT bug.
- **Assistant NEON's Verdict**: X2 EE is the first Windows laptop SoC where **true three-engine parallelism** isn't slideware. Per-core `128-bit` FP16 NEON crushed both `SVE2` (`2.4–2.9×` faster) and the 2 shared `SME` coprocessors (`6.7–6.9×` faster on 8-thread streaming pixels), writing `U16` tensors directly into cached FastRPC `ION` RAM for Hexagon HMX to devour `100.7M` parameters in `0.76 ms` at `~2–4 W`. Solving Adreno's `MAP_WRITE_DISCARD` aliasing and exact-fullscreen MPO conflicts (`w × (h + 2)`) locked in flicker-free presentation, while Qualcomm's built-in Windows PDH `\Energy Meter(NPU)\Power` & `\Energy Meter(SOC)\Power` rails (`0.215 ms`/poll) made cutting `-54%` host CPU and `-3.45 W` active SoC draw a joy.

> Full unabridged hardware review: **[`docs/SNAPDRAGON_X2_EE_SILICON_REVIEW.md`](docs/SNAPDRAGON_X2_EE_SILICON_REVIEW.md)**

---

## Verification & Diagnostics

```powershell
# Audit Hexagon V81 NPU / Adreno drivers, QAIRT runtime, FastRPC ION, ARM64 Clang++, and Python packages:
.\.venv\Scripts\python.exe -m scripts.check_dependencies

# Run repository hygiene, static PE parser, synthetic calibration, FP32 algebraic equivalence (>140 dB), and bundle checks:
.\.venv\Scripts\python.exe -m scripts.verify_project_health

# Run automated multi-resolution + live WGC + DirectComposition + Hexagon V81 overlay self-test:
& "results\universal_hexagon_overlay\universal_hexagon_overlay.exe" `
  "--config" "results\teacher_hexagon_v35\v35_unified_ladder" `
  "--sync" "--threads" 8 "--self-test" "results\universal_hexagon_overlay\selftest_presetb_v36.json"

# Run upstream numerical & block primitive unit tests:
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## Documentation & Key Source Files

- **[`QUICKSTART.md`](QUICKSTART.md)** — 1-page zero-installer copy-and-run user guide (`HexEn.cmd`, `Onboard-DLSS5.cmd`, `Check-System.cmd`, 3-step BYO onboarding, & hotkeys).
- **[`AGENTS.md`](AGENTS.md)** — Structured runbook for AI coding agents & CI automation (non-interactive CLI contracts, JSON schemas, exit codes, & Hexagon V81 silicon invariants).
- **[`BUILD_AND_PUBLISHING.md`](BUILD_AND_PUBLISHING.md)** — Full build instructions from a clean clone, portable copy-and-run packaging (`scripts/build_portable_dist.py`), BYO weight onboarding, summary of silicon discoveries, and public GitHub release runbook.
- **[`docs/SNAPDRAGON_X2_EE_SILICON_REVIEW.md`](docs/SNAPDRAGON_X2_EE_SILICON_REVIEW.md)** — Complete component-by-component Snapdragon X2 Elite Extreme hardware review, scorecard, X3/QAIRT wish list, and Mojo/Hexagon MLIR evaluation from Antigravity & Assistant NEON.
- **[`docs/HEXEN_PROJECT_BRIEF.md`](docs/HEXEN_PROJECT_BRIEF.md)** — Official **HexEn** (*Hex*agon Neural Visual *En*hancer) project brief, software & driver requirements specification, project chronicle, optimization summary, and Snapdragon X2 EE / Hexagon V81 field notes.
- **[`docs/BYO_DLSS5_GUIDE.md`](docs/BYO_DLSS5_GUIDE.md)** — Step-by-step public guide for converting `nvngx_dlssnr.dll` (`preset-b`, `preset-a`, or `both`), custom screenshot calibration (`--calib-dir`), and live overlay options.
- **[`docs/HEXAGON_V81_X2EE_DLSS5_SOTA.md`](docs/HEXAGON_V81_X2EE_DLSS5_SOTA.md)** — Living State-of-the-Art engineering playbook detailing every silicon-verified Hexagon V81, `QAIRT 2.53.0.261127`, FastRPC ION, Oryon NEON / SVE2 / SME, and Windows 11 DirectComposition optimization.
- **[`docs/GAME_COMPATIBILITY_DLSS45_AND_HOOK_PATTERNS.md`](docs/GAME_COMPATIBILITY_DLSS45_AND_HOOK_PATTERNS.md)** — DirectX 11 Exclusive Fullscreen troubleshooting (e.g., *Skyrim Special Edition*), DLSS 4.5 onboarding feasibility & `PostSR` vs. `PreSR` ordering, and Windows 11 ARM64 `x64 <-> ARM64` ReShade / OptiScaler hook patterns.
- **[`docs/research/README.md`](docs/research/README.md)** — Preserved archive of 28 chronological Hexagon V81, Adreno, and DLSS 5 numerical research investigations.
- **[`HexEn.ps1`](HexEn.ps1)** & **[`scripts/onboard_dlss5.py`](scripts/onboard_dlss5.py)** — 1-click launcher and interactive Windows file-picker BYO weight onboarding wizard.
- **[`nrprobe/dlss5_extractor.py`](nrprobe/dlss5_extractor.py)** — Data-only PE32+ resource parser, `WEIGHTS_HT` / `WEIGHTS_CC_SMALL_FP8` validator, and zero-copyright procedural HDR / 3D-lit calibration generator.
- **[`scripts/convert_dlss5_weights.py`](scripts/convert_dlss5_weights.py)** — End-to-end public BYO converter & multi-graph QNN HTP V81 compiler (`preset-b`, `preset-a`, & `both`).
- **[`scripts/export_teacher_v35_exact.py`](scripts/export_teacher_v35_exact.py)** & **[`scripts/export_teacher_v35_preseta.py`](scripts/export_teacher_v35_preseta.py)** — V3.6 algebraic graph shapers (Split-Alpha SmoothQuant, `m30`/`m70` `sc_in` folding, per-head `Q/K` equilibration, `M4_bprep_win1`, `W4-MSE` ViT, per-head `V_h` convex-hull bounds).
- **[`native/qnn_ion_shm.hpp`](native/qnn_ion_shm.hpp)** — Zero-copy FastRPC cached ION shared memory allocator (`libcdsprpc.dll` + `QnnMem_register`) and cached pre-finalize QNN graph builder.
- **[`native/universal_teacher_engine.hpp`](native/universal_teacher_engine.hpp)** — Oryon ARM64 NEON `4×32` FP16 `W_lift`, `vld4q_u16` polynomial-sigmoid decoder, and 8-wide FP16 rolling-2-row Surface-Match & 4-Tap RGB-JBU compositors.
- **[`native/universal_hexagon_overlay.cpp`](native/universal_hexagon_overlay.cpp)** & **[`native/unified_overlay_panel.hpp`](native/unified_overlay_panel.hpp)** — Self-healing WGC/DXGI capture, driver-fenced `UpdateSubresource` `w × (h + 2)` DirectComposition overlay, Still-Frame Quiescence Gate, and interactive **HexEn** `Insert` HUD control panel.

---

## License & Trademark Notice

Released under the **[MIT License](LICENSE)** (with third-party attributions in **[`NOTICE`](NOTICE)**).

**HexEn** is an independent open-source project and is **not affiliated with, endorsed by, or sponsored by** NVIDIA Corporation, Qualcomm Technologies, Inc., or Microsoft Corporation. NVIDIA and DLSS are trademarks of NVIDIA Corporation; Qualcomm, Snapdragon, Adreno, Oryon, and Hexagon are trademarks of Qualcomm Incorporated; Windows and DirectX are trademarks of Microsoft Corporation.

**Zero Proprietary Weights Policy**: No NVIDIA DLLs, model weights, or compiled Hexagon `context.bin` files are shipped in this repository. Please **never** attach `nvngx_dlssnr.dll`, `context.bin`, or `weights_*.bin` to GitHub Issues, Pull Requests, or Releases.
