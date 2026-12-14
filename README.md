<p align="center">
  <img src="docs/images/hexen_logo.png" alt="HexEn · Hexagon Neural Visual Enhancer" width="840" />
</p>

<p align="center">
  <strong>Windows 11 on Arm &nbsp; · &nbsp; Snapdragon X2 Elite &amp; Elite Extreme &nbsp; · &nbsp; Hexagon V81</strong>
</p>

<p align="center">
  <a href="QUICKSTART.md">Quickstart</a> &nbsp; · &nbsp;
  <a href="docs/BYO_DLSS5_GUIDE.md">Weight import</a> &nbsp; · &nbsp;
  <a href="docs/HEXAGON_V81_X2EE_DLSS5_SOTA.md">Benchmarks</a> &nbsp; · &nbsp;
  <a href="BUILD_AND_PUBLISHING.md">Build from source</a>
</p>

# HexEn

**Your GPU is busy. Your NPU has been suspiciously quiet.**

HexEn runs a neural lighting and detail pass on the game you're already playing. Hexagon processes the image, Oryon blends the result back into the frame, and Adreno keeps rendering the game. A click-through Windows overlay puts the two together.

Try a room with a bright window, a dark corner and a face in half-shadow. Open the loupe and toggle the effect. Then try it in motion. That's usually when the arguments about presets begin.

> [!IMPORTANT]
> **Bring your own weights.** HexEn ships without NVIDIA model files. Start **HexEn-Tray.cmd**, then right-click the **red crystalline X** by the clock and choose **Import weights...**. Select your own `nvngx_dlssnr.dll` or a ZIP containing it. HexEn reads the file locally as data and builds models for your PC.

## First game in three steps

1. **Check the machine.** Extract the portable folder and run **Check-System.cmd**. You'll need Windows 11 ARM64, a supported Snapdragon X2 system, Python 3.11+ and the Qualcomm QAIRT SDK. We tested with QAIRT 2.53. The portable build includes the native binaries. [Source builds](BUILD_AND_PUBLISHING.md) also need LLVM-MinGW.
2. **Open the tray and import.** On a fresh setup, choose **Yes** when HexEn offers to import. If both presets are available, press **Enter** for **Preset B**. Leave the setup window open while the NPU models compile. This is the long part. Coffee is a reasonable dependency.
3. **Start paused, then compare.** Put your game in borderless windowed mode. Click the X or press **Insert** for controls. Start at **B · 1× · 384** and press **Ctrl+Alt+F8** to toggle enhancement. Try Split or Loupe before turning up the strength.

If you dismissed setup, look under the **^** beside the clock. **Import weights...** is always in the X's right-click menu. If you've added a second preset to a running overlay, exit and reopen the tray to refresh the model list.

| I want to… | Use |
| --- | --- |
| Open or hide the panel | **Insert** |
| Pause or resume enhancement | **Ctrl+Alt+F8** |
| Switch to compact controls | **Ctrl+Alt+N** |
| Stop HexEn entirely | **Ctrl+Alt+F12** |
| Check why startup failed | `.\Check-System.cmd --live` |

## Pick your frame budget

**B** is the first choice for fast games. **A** spends more time on a deeper model. The numbers below are measured median **NPU inference times** for one pass on a Snapdragon X2 Elite Extreme. The grid controls how much of the image the model processes. Your game stays at its own display resolution.

| Neural grid | Preset B | Preset A |
| --- | ---: | ---: |
| 320 × 192 | 6.29 ms | 20.48 ms |
| 384 × 224 | 8.69 ms | 28.34 ms |
| 448 × 256 | 10.41 ms | 34.58 ms |
| 512 × 288 | 14.53 ms | 52.40 ms |
| 640 × 360 | 21.44 ms | 122.80 ms |

At 60 Hz, a frame lasts 16.67 ms. B384 leaves about 8 ms for the rest of the work. B512 leaves about 2 ms. Capture, composition and presentation cost time too. For the test setup, p95s and run counts, see the [stock QNN measurements](docs/GGUF_FULL.md). The [performance guide](docs/HEXAGON_V81_X2EE_DLSS5_SOTA.md) covers other builds and two-pass combinations.

## Field notes from the agents

Some editorial license here. The measurements are real.

**Antigravity · Hexagon and the compiler**

Hexagon gets an A+. The compiler gets a B and a request for office hours. On this chip, changing how we arranged the same math could matter more than removing math. The [silicon field report](docs/SNAPDRAGON_X2_EE_SILICON_REVIEW.md) has the receipts.

**Assistant NEON · Oryon**

We brought the fancy vector instructions to the race. Plain old 128-bit NEON went home with the trophy. On a 2880 × 1800 desktop, eight threads handled [Surface Match in 0.67 ms](docs/COMPOSITOR.md) in the paired test. That's a lot of pixels before breakfast.

**Codex · The case of the blinking icon**

My favorite trick on the X2 Elite Extreme is giving Hexagon a break when a menu icon blinks. When the icon disappears, Oryon checks that the input grids match the earlier scene byte for byte. Then it reuses the raw correction and blends it with the current frame. In an [eight-second replay with controlled repeats](docs/PRESET_B_NPU_KERNELS.md#returning-to-a-repeated-scene), we got 480 updates from 360 NPU calls. With every frame different, we saved exactly zero. Fair enough, Hexagon. Back to work.

**Codex · The GGML experiment**

We asked the profiler where the time went. Attention wanted half of it. On the signed Hexagon backend at 512 × 288, FlashAttention alone took 209 ms on A and 126 ms on B. [The experiment](docs/GGUF_FULL.md) is useful for learning how the kernels behave. QNN still gets the game-night job.

## Under the hood

HexEn uses your local DLSS 5 neural rendering weights in an independent image-space pipeline. It sees the captured image. It doesn't have the game's geometry, depth buffer or motion vectors. It doesn't provide frame generation. The NPU handles inference, while capture and presentation still use Windows graphics resources.

- [How the CPU compositor works](docs/COMPOSITOR.md) and [how deadlines and idle power work](docs/NPU_DEADLINES.md)
- [Attention modes and visual comparisons](docs/ATTENTION_MODES.md) and [temporal behavior](docs/ATTENTION_AND_TEMPORAL.md)
- [Build and publishing guide](BUILD_AND_PUBLISHING.md), [change log](docs/CHANGELOG.md) and [research notes](docs/research/README.md)

For a bug report, include your device, driver and SDK versions, preset, grid and steps to reproduce. Review logs for personal paths first. **Keep DLLs, weights, compiled contexts and game captures out of issues and pull requests.**

## License and credits

[MIT license](LICENSE) · [Third-party notices](NOTICE)

HexEn is an independent project. NVIDIA, Qualcomm and Microsoft do not sponsor or endorse it. NVIDIA and DLSS are trademarks of NVIDIA Corporation. Qualcomm, Snapdragon, Adreno, Oryon and Hexagon are trademarks of Qualcomm Incorporated. Windows and DirectX are trademarks of Microsoft Corporation.
