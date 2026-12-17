# HexEn on Android

This is the Droid-Deck fork of [Wildbiftek/HexEn](https://github.com/Wildbiftek/HexEn) based on 3f64f6ed9a6f9a13b930db56ffda63b446951026. Use the [DroidDeck integration](https://github.com/Droid-Deck/DroidDeck/tree/feat/hexen-nr/tools/hexen) to build the tools or install a model. The parent project's Windows entry points remain available.

* `bench.cpp` is the Android port of `native/teacher_v35_unified_bench.cpp`. Build normally for Qualcomm HTP V73 and V79 or with `-DHEXEN_ADRENO` to expand quantized tensors into FP16 for QNN GPU. The Android compiler runs against the target device driver.
* `python_main.c` starts CPython on ARM64. The component stages `export_android.py` and `erf_android.py` next to the scripts and nrprobe packages. The latter uses `hexmath.c` to provide the calibration GELU's error function when SciPy is absent.
* The converter reads the user's local Neural Rendering DLL as data, calibrates all 71 Preset A blocks at 128×64 and writes model inputs into private temporary storage. Only compiled tools and open source scripts belong in the release. Never package a DLL, SDK, model or compiled context.

DroidDeck pins the exact source commit and SHA-256 of the Android tools. After changing the compiler, rebuild the bridge and compare its digest before publishing an update. The app uses the bridge's exported C++ entry point for NPU compilation.
