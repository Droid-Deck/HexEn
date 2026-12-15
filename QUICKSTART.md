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

### Step 2 - Import weights from the tray

1. Double-click **HexEn-Tray.cmd**. On first run, choose **Yes** to open the file picker. To come back later, right-click the red crystalline X near the clock and choose **Import weights...**. Check the hidden icons menu if the X isn't visible.
2. Select your own **nvngx_dlssnr.dll** or a ZIP containing it. The wizard checks which presets are available. When both are offered, press **Enter** for Preset B, choose **2** for A or **3** for both.
3. Keep the setup console open until compilation finishes. HexEn stages each new preset separately and keeps existing model folders intact. A first-time import starts the tray paused. If you added another model to an already running overlay, exit and reopen the tray to pick it.

Canceling the picker leaves the X available. Use **Onboard-DLSS5.cmd** for advanced options such as the Studio 4K still-image profiles.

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

### Step 3 - Launch and play

Set your game to borderless windowed mode. Click the X or press **Insert** to open the panel. Start with **Preset B, 1x, 384** and use **Ctrl+Alt+F8** to enable enhancement. Try Split or Loupe to compare the same scene.

For a foreground launch on the primary monitor, use **HexEn.cmd**. To choose a window, run `.\HexEn.ps1 --pick --sync --threads 8`.

## Tray mode

In a project folder with models already installed, run

~~~powershell
.\HexEn.ps1 --tray --sync --threads 8 --preset 1x_384
~~~

The tray starts paused. Press **Insert** to check the selected model and
**Ctrl+Alt+F8** to enable it. If HexEn was already running during an update,
press **Ctrl+Alt+F12** once and reopen the tray to load the new program.

To test the same model loader without opening a window or capturing the desktop,
run `.\HexEn.ps1 --check-tray`. A successful check reports the model, preset
count and a true ready flag. A clean installation prompts for local weights in
the tray. If you see `QNN=14001`, check the V81 library and its Windows catalog
in the selected SDK. A custom ADSP_LIBRARY_PATH takes priority when present.

Double-click **HexEn.exe** in a built development folder or **HexEn-Tray.cmd** in the portable folder. The native overlay executable in `bin` also starts in tray mode when opened directly. To build the desktop executable from source with LLVM-MinGW installed, run `.\HexEn.ps1 --build-tray`.

- Tray startup loads the selected model once and starts with enhancement paused. Click the tray icon or press **Insert** for controls. Open **Model** to change families or **Tools** for HUD, Auto, X-Ray, snapshots and per-app settings.
- Press **Ctrl+Alt+F8** to enable or pause enhancement. Click **Compact** for fewer controls. **Ctrl+Alt+N** collapses either layout to the status pill and brings it back. Closing the panel hides it. Choose **Exit HexEn** or press **Ctrl+Alt+F12** to stop the worker.
- Launching tray mode again opens the existing panel. This does not install a Windows service or enable login startup. Use a normal unlocked desktop with Windows Explorer running.
- For immediate enhancement use `.\HexEn.ps1 --tray --start-on`. The regular foreground command remains `.\HexEn.ps1`.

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

**Local motion compensation** helps keep the enhancement on moving characters
when the camera and foreground move in different directions. Press **Insert**,
expand the panel with **+** if needed, clear **Sync**, then check **Tools → Local
motion compensation**. It starts off. Switching to Sync or a tiled still preset
suspends it and keeps your selection. You can also launch with
`.\HexEn.ps1 --async --local-motion`. See [examples and measurements](docs/ATTENTION_AND_TEMPORAL.md#local-motion-for-async).

To try camera-motion alignment of previous neural edits, run
`.\HexEn.ps1 --sync --temporal-reprojection`. Omit the flag to restore the
standard temporal filter. See [pan tests and attention profiling](docs/ATTENTION_AND_TEMPORAL.md).

For a compiled global attention variant, run
`.\HexEn.ps1 --sync --threads 8 --attention narrow --preset 1x_384`.
Choose `clipped` for explicit score clipping or `stock` for the original model.
See [building and comparing attention modes](docs/ATTENTION_MODES.md) for
the required bundles, Preset A commands and measured differences.

## Tuning the picture

Press **Insert** and open **Image**. Enable **Split** and drag a slider while watching a bright sky, a face or fine texture. The new adjustments change only the signed neural correction. The original picture stays intact. A green mark shows the neutral setting on the three gain sliders.

| Slider | Default | What changes |
| --- | ---: | --- |
| Lighting | 100% | Broad shading. Lower it if faces or walls look too strongly relit. |
| Color | 100% | Color shifts from enhancement. Try 0% to retain only brightness changes. |
| Detail | 100% | Fine brightness changes. Reduce it if edges shimmer. |
| Highlight guard | 0% | Reduces positive edits near white. Increase it for bright snow or clouds. HUD Guard is separate. |

Lighting, Color and Detail range from 0 to 150%. Highlight guard ranges from 0 to 100%. **Store A** keeps these four values in memory. Change the sliders, then click **Swap A/B** to compare the two sets. **Reset tuning** restores these four defaults. Strength, Boost, the model and capture route stay as selected. Preferences save on release. Pin a game's settings to restore its tuning when it becomes active.

**Compact** keeps the effect switch, Sync, preset arrows, Strength, Local motion, Split and capture status in a 284×224 panel. Click the preset name to open the ladder or click the status line for **Capture**. Start directly with `.\HexEn.ps1 --compact-panel`. The separate 244×28 pill still expands with **+**.

**Capture** shows the requested mode, current route, age of the latest frame and present, and last error. Choose **Retry capture** after a stall. **Lock in 3 seconds** gives you time to focus the game. **Whole display** uses the target's monitor. You can also right-click the tray icon for these actions. Try **Auto** first. **DXGI** is an explicit fallback and can produce feedback on some displays.

## Essential In-Game Hotkeys

| Hotkey | Action |
| :--- | :--- |
| **`Insert`** / **`Ctrl+Alt+M`** | Show / Hide floating Control Panel *(click without losing game focus)* |
| **`Ctrl+Alt+N`** | Collapse / Expand compact **Corner Mini-Pill** (`244×28`) |
| **`Ctrl+Alt+F5`** | Hot-swap live between **Preset B ↔ Preset A ↔ User `models\*` Bundles** |
| **`Ctrl+Alt+F6`** | Lock to the foreground game window. Press again on that window to capture its monitor. |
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

- **HexEn appears only after Alt+Tab in Skyrim SE** — Enable both **Windowed Mode** and **Borderless** in the game launcher, then restart Skyrim. Check `bFull Screen=0` and `bBorderless=1` in the active profile. HexEn's `--force-borderless` only restyles a window. See the [DX11 capture and visibility checks](docs/GAME_COMPATIBILITY_DLSS45_AND_HOOK_PATTERNS.md#skyrim-se-shows-hexen-only-after-alttab).
- **Hotkeys don't trigger while a game is focused**: If the game runs as Administrator, right-click `HexEn.cmd` → **Run as administrator** so Windows UIPI lets global hotkeys and overlays interact with the elevated window.
- **`QnnHtp.dll` / QAIRT SDK not found**: Install QAIRT `2.53.0+` into `C:\Qualcomm\AIStack\QAIRT\<ver>`, set `QAIRT_SDK_ROOT`, or drop the extracted QAIRT folder into `<HexEn>\qairt\<ver>\`.
- **Want to use an AI coding agent with HexEn?** Point your agent at **[`AGENTS.md`](AGENTS.md)** in this folder — it contains the full non-interactive CLI contracts, JSON schemas, silicon invariants, and verification commands.
