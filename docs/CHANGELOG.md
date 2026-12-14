# HexEn change log

## December 14, 2026

- Verified the [five-grid Preset A ladders](NPU_FFN_TUNING.md#full-preset-a-ladder-verification), including the 512 improvement and the small 640 slowdown.
- Added [exact reuse on scene returns](PRESET_B_NPU_KERNELS.md#returning-to-a-repeated-scene) in real-time Sync on A and B. Preserved valid history at partially exposed borders in opt-in reprojection.
- Added [matched QNN sessions](NPU_DEADLINES.md#matched-qnn-sessions) with separate game and source intervals, duty-frame counts, gross energy per correction and per-run checkpoints.

- Added `--finish-preseta` for the full five-grid build with verification, a single-build lock, and reversible installation.
