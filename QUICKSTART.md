<p align="center">
  <img src="docs/images/hexen_logo.png" alt="HexEn — Hexagon Neural Visual Enhancer" width="100%" />
</p>

# HexEn Quickstart — Copy Into Any Folder & Run (No Installer)

**HexEn** (*Hex*agon Neural Visual *En*hancer) runs full **NVIDIA DLSS 5 Neural Rendering** (**Preset B** `114.1M` & **Preset A** `145.8M`) **100% on your Qualcomm Hexagon V81 NPU + Oryon ARM64 NEON CPU (`0%` Adreno GPU compute contention)** on Windows 11 ARM64.

- **No installer, no registry clutter, no C++ compiler required**: The portable folder includes prebuilt native ARM64 binaries in `bin\`, so you simply copy the folder anywhere (e.g. `C:\Tools\HexEn`) and run!
- **Zero proprietary weights bundled**: HexEn ships **no** NVIDIA DLLs or weights. You point it at your own local `nvngx_dlssnr.dll`, which is read strictly as static data (never loaded or executed) and compiled locally for your Hexagon V81 NPU into `models\`.
- **100% relocatable**: Even *after* converting weights into `models\`, you can move or rename the entire `HexEn` folder anytime — manifests use relative paths and resolve QAIRT dynamically at launch.

---

## 3-Step Setup

### Step 1 — Copy the Folder & Check Your System
Copy `HexEn-Portable` anywhere on your Snapdragon X2 Elite / X2 Elite Extreme Windows 11 ARM64 PC (for example, `C:\Tools\HexEn`).

**Prerequisites on your PC:**
1. **Windows 11 ARM64** (`24H2` / build `26100+` recommended) with up-to-date **Qualcomm Hexagon V81 NPU** (`30.0.230.10000+`) and **Adreno** (`32.0.181.0+`) drivers.
2. **Python 3.12+** (`3.11+` minimum) — on first launch, `HexEn.cmd` / `HexEn.ps1` automatically creates a local `.venv\` and installs `numpy`, `Pillow`, and `scipy` for you!
3. **Qualcomm AI Runtime SDK (`QAIRT 2.53.0+`)** — install to `C:\Qualcomm\AIStack\QAIRT\<version>`, set `QAIRT_SDK_ROOT`, **or** simply drop the extracted QAIRT folder into `<HexEn>\qairt\<version>\`.

Double-click **`Check-System.cmd`** (or run `.\HexEn.ps1 --check`) to verify every driver, runtime, and package — any missing or outdated item prints a direct official download link.

**If HexEn exits during startup**, run `.\Check-System.cmd --live` from the source or portable root. It opens and closes the HTP device in a separate process without using weights. It also checks Windows NPU and SoC power counters. Missing counters cause a warning. Use `--json` for a machine-readable report.

If the check fails at `deviceCreate`, compare the Windows driver path with the catalog-backed V81 library from the installed QAIRT SDK.

~~~powershell
.\Check-System.cmd --live --sdk-htp
.\HexEn.cmd --sdk-htp --sync --threads 8
~~~

Use the second command when the SDK check succeeds and the normal path fails. The flag applies only to the child process. It requires the matching `libQnnHtpV81Skel.so` and `libqnnhtpv81.cat` from the SDK. Keep the standard launcher on systems where it works, since the driver path has been faster in project tests.

After onboarding, add `--bundle-dir models\dlss5_presetb_unified` to either live check to run a synthetic inference and verify idle relaxation and restoration. This also works without desktop capture. If the live check succeeds but the overlay self-test reports zero captured frames, check the desktop session separately.


---

### Step 2 — Onboard Your Own `nvngx_dlssnr.dll`
Double-click **`Onboard-DLSS5.cmd`** (or simply double-click **`HexEn.cmd`** on a fresh folder — it starts the onboarding wizard automatically when `models\` is empty).

1. A standard Windows file picker opens — select your local **`nvngx_dlssnr.dll`** (or a `.zip` containing it).
   - *Tip*: `nvngx_dlssnr.dll` `310.9.16.0+` contains **both** **Preset B** (31 blocks, `114.1M`, fastest `120–164 Hz` NPU) and **Preset A** (71 blocks, `145.8M`, deeper flicker-free `ALL-71 U16`). You can convert one or both and hot-swap between them live in-game!
2. Choose **Preset B** (`~18 min`, 5-res 12-preset ladder), **Preset A** (full 5-res 12-preset flicker-free parity ladder), **Both**, or **`[4]` Full Suite** (adds Studio **`4K` `3840×2160`** Still-Image Reference ladders `Preset B 4K` & `Preset A 4K`).
3. Compiled Hexagon V81 bundles are saved cleanly inside `models\dlss5_presetb_unified\`, `models\dlss5_preseta_unified\`, `models\dlss5_presetb_4k_ref\`, and/or `models\dlss5_preseta_4k_ref\`.

**Prefer the command line?**
```powershell
# Convert BOTH Preset B and Preset A (full 5-res 12-preset parity ladders) from a 310.9.16+ DLL:
.\HexEn.ps1 --onboard "C:\path\to\nvngx_dlssnr.dll" --preset both

# Or build Studio 4K (3840x2160) Still-Image Reference bundles for both Preset B & Preset A:
.\HexEn.ps1 --onboard "C:\path\to\nvngx_dlssnr.dll" --preset both --profile ref4k

# Or fastest Preset B 3-resolution ladder (~9 min compile):
.\.venv\Scripts\python.exe -m scripts.convert_dlss5_weights --weights "C:\path\to\nvngx_dlssnr.dll" --preset preset-b --profile fast
```
*(Optional: add `--calib-dir "C:\path\to\game_screenshots"` to mix your own screenshots into calibration. Full CLI reference in [`docs/BYO_DLSS5_GUIDE.md`](docs/BYO_DLSS5_GUIDE.md).)*

---

### Step 3 — Launch & Play
1. Double-click **`HexEn.cmd`** (or run `.\HexEn.ps1`). By default it enhances your whole primary monitor in `0-lag --sync` mode (`--threads 8`).
   - To lock onto a specific game window: `.\HexEn.ps1 --title "Returnal" --sync --threads 8`
   - To open an interactive window/monitor picker: `.\HexEn.ps1 --pick --sync --threads 8`
2. Set your game to **Borderless Windowed** mode.
3. Press **`Insert`** (or **`Ctrl+Alt+M`**) in-game to open the floating **HexEn Control Panel** (`1×`/`2×` presets, `2×2` Model Family tabs for Preset B / Preset A / `4K` Ref, drawn **`[✓] Sync`** checkbox, Split/Loupe/X-Ray, Snapshots, and live `TOPS` + `NPU/SoC Watts` telemetry).
   - *Still-Image `4K` Tip*: Check **`[✓] Sync`**, pick **`Preset B 4K`** or **`Preset A 4K`**, and click **`1x 4K`** (`2.3 s` / `7.1 s`) or **`2x 4K`** (`4.6 s` / `16.1 s`) on any paused game or image viewer — Hexagon V81 computes once, returns to `0%` NPU idle, and lets you inspect with Split, Loupe, X-Ray, and `[Snap PNG]` at 120 Hz!

---

## Completing Preset A

With a local five-resolution stock Preset A bundle and local 2880 by 1800 BGRA frame list, run `.\HexEn.ps1 --finish-preseta --install` in a PowerShell window that can remain open for the entire build. Supply `--frames-list <file>` if your clips are elsewhere. Each completed bundle can be reused. QNN cannot resume inside an incomplete bundle. The command checks U16 outputs, renders, timings and fingerprints, then preserves the previous model folders under `results/preseta_ladder`. Omit `--install` to stage and validate only.

## Measure the QNN overlay

Start the game, leave its window visible and run this from the project folder.
Replace Returnal with a unique part of the window title.

```powershell
.\HexEn.ps1 --qnn-session --title "Returnal"
```

The [session runner](docs/NPU_DEADLINES.md#matched-qnn-sessions) uses Preset B
384, eight threads and two rounds in reverse order. It writes a local summary
after each run and flags unavailable sensors. Exit any existing overlay first.

## NPU efficiency

The overlay skips repeated inference when the complete input grids match.
Temporal processing still runs. New Preset B W4 conversions also use shorter
attention strips at 320 and fixed 800 µs polling for `2x_320`. Older bundles
remain usable. See [NPU measurements and comparison flags](docs/PRESET_B_NPU_KERNELS.md).

**NPU deadline defaults to 60 Hz** on real-time Sync presets. Press
**Insert** to toggle it or click the rate to match the game's source FPS.
This sets a processing budget without capping FPS. Async and tiled presets
suspend the guard. Use `.\HexEn.ps1 --npu-deadline-hz 90` for a 90 Hz source
or `.\HexEn.ps1 --sync --no-npu-deadline` to keep BURST during active frames.
See [timing and limitations](docs/NPU_DEADLINES.md).

To try camera-motion alignment of previous neural edits, run
`.\HexEn.ps1 --sync --temporal-reprojection`. Omit the flag to restore the
standard temporal filter. See [pan tests and attention profiling](docs/ATTENTION_AND_TEMPORAL.md).

For a compiled global attention variant, run
`.\HexEn.ps1 --sync --threads 8 --attention narrow --preset 1x_384`.
Choose `clipped` for explicit score clipping or `stock` for the original model.
See [building and comparing attention modes](docs/ATTENTION_MODES.md) for
the required bundles, Preset A commands and measured differences.

## Essential In-Game Hotkeys

| Hotkey | Action |
| :--- | :--- |
| **`Insert`** / **`Ctrl+Alt+M`** | Show / Hide floating Control Panel *(click without losing game focus)* |
| **`Ctrl+Alt+N`** | Collapse / Expand compact **Corner Mini-Pill** (`244×28`) |
| **`Ctrl+Alt+F5`** | Hot-swap live between **Preset B ↔ Preset A ↔ User `models\*` Bundles** |
| **`Ctrl+Alt+PgUp` / `PgDn`** | Step UP / DOWN through all `1×` and `2×` resolution presets (`0.0 ms` switch) |
| **`Ctrl+Alt+2`** | Quick toggle between **`1×` ↔ `2×`** pass look |
| **`Ctrl+Alt+C`** | Cycle **Split-Screen / Cursor Wipe / `360×360` Neural Loupe** |
| **`Ctrl+Alt+D`** | Cycle **Neural X-Ray** (`OFF → 4× Signed Delta → Contact-AO / Bounce Heatmap`) |
| **`Ctrl+Alt+P`** | Save lossless matched **`_raw` / `_enhanced` / `_split` PNG trio** (`results\snapshots\`) |
| **`Ctrl+Alt+H`** | Toggle **Highlight / White HUD Text Protection** |
| **`Ctrl+Alt+A`** | Toggle **Auto-Cadence Preset Governor** |
| **`Ctrl+Alt+S`** *(or **`[✓] Sync`**)* | Toggle **`[✓] Sync`** (0-lag lockstep + 1-shot `4K` still images) ↔ **Async** (unblocked native panel FPS) |
| **`Ctrl+Alt+F8`** | Toggle **ON ↔ Bypass** (`0` NPU calls & idle power relaxation when bypassed) |
| **`Ctrl+Alt+F9` / `F10`** | Strength `-10%` / `+10%` *(saved in `overlay_prefs.json`)* |
| **`Ctrl+Alt+F11`** | Cycle Boost (`1.00× / 1.35× / 1.75× / 0.75×`) |
| **`Ctrl+Alt+F12`** | Exit HexEn cleanly |

---

## Quick Troubleshooting

- **Overlay isn't visible over my game (e.g., DX11 *Skyrim SE*)**: Switch the game from **Exclusive Fullscreen** to **Borderless Windowed** mode (or launch with `.\HexEn.ps1 --title "Skyrim" --force-borderless`). See [`docs/GAME_COMPATIBILITY_DLSS45_AND_HOOK_PATTERNS.md`](docs/GAME_COMPATIBILITY_DLSS45_AND_HOOK_PATTERNS.md).
- **Hotkeys don't trigger while a game is focused**: If the game runs as Administrator, right-click `HexEn.cmd` → **Run as administrator** so Windows UIPI lets global hotkeys and overlays interact with the elevated window.
- **`QnnHtp.dll` / QAIRT SDK not found**: Install QAIRT `2.53.0+` into `C:\Qualcomm\AIStack\QAIRT\<ver>`, set `QAIRT_SDK_ROOT`, or drop the extracted QAIRT folder into `<HexEn>\qairt\<ver>\`.
- **Want to use an AI coding agent with HexEn?** Point your agent at **[`AGENTS.md`](AGENTS.md)** in this folder — it contains the full non-interactive CLI contracts, JSON schemas, silicon invariants, and verification commands.
