# Matching preset-B capture procedure

No authorized NVIDIA execution host is configured in the inspected environment.
The local adapter is Adreno X2-90 (32.0.172.2); no SSH host configuration exists.
No NVIDIA DLL was executed for this task. Native parity remains unresolved.

The pinned RDNA3 verification documents genuine 310.9.16.0 default/preset2 NGX
captures on an RTX5090, but its available images are another source, dimensions
and automatic-mask configuration. Its `run_frame.cpp` and `run_sequence.cpp` are
reconstruction runners, not NVIDIA capture tools. The original small D3D12
capture hosts described in those documents are not present in this checkout.

`python scripts/native_quality_bundle.py` writes exact input requests under
`results/image_quality/native_request/{camera,chelsea}`. Each includes source
hashes, tightly packed little-endian RGBA32F and alternate RGBA16F uploads,
the prepared16 features, projected32 features, geometry and typed controls.
Use an authorized native capture host; this bundle is not a working NGX host
binary and the following procedure has not been executed on NVIDIA here.

1. On the authorized RTX machine, record GPU, driver, OS, NGX core path/version/
   SHA256 and model DLL path/version/SHA256. Require **nvngx_dlssnr.dll310.9.16.0**,
   SHA256 `2bc19bc09a7b89dd44f73e2ac0108fcc586e2154bdd0830f242f4f040e28789f`.
   Verify the native NGX core is loaded, not a reconstruction/proxy DLL. Keep
   compatible driver/core versions; record errors instead of assuming a working
   compatibility override. Never substitute the Super Resolution DLL.
2. Create a D3D12 hardware device on vendor0x10DE, queue, command allocator/list
   and fence. Load the native core and resolve `NVSDK_NGX_D3D12_Init_Ext`,
   `AllocateParameters`, `CreateFeature`, `EvaluateFeature`, `ReleaseFeature`
   and `DestroyParameters`. The inspected ABI defines Neural Rendering as
   **feature18**, presetB as **2**; it is a recovered ABI rather than a published
   standard SDK enum. Preserve return codes for every call. Do not mistake
   successful parameter storage for proof the feature consumes a parameter.
3. Allocate128×128 input/output textures and staging buffers. Upload the exact
   `input_rgba32f.bin` values with correctly padded D3D12 row pitches. The primary
   request uses R32G32B32A32_FLOAT. If the feature refuses this format or size,
   record that failure. Switching to RGBA16F requires recording the alternate
   upload hash and rerunning the offline comparator with those exact rounded
   source values. A different size, resized source or source format is a new
   fixture, not a match to the current128 experiment.
4. Initialize NGX through the verified host/API signature and allocate a real
   NGX parameter block. Set the values in `request.json`: width/height/preset,
   Style/UseAutoMask/UICorrection/Reset as unsigned integers; intensity, tone,
   structure and skin strength as floats. Create feature18 with preset2. In a
   MinGW host do not call guessed C++ overload order: the pinned
   `nr_ngx_slots.hpp` documents the MSVC parameter-block slots (float Set6,
   UInt Set4, D3D12 resource Set1). With official compatible headers/MSVC, use
   their declared parameter interface. Set all subrect bases0 and widths/heights
   to the request dimensions. Bind `DLSSNR.Color` and `DLSSNR.Output`.
5. Evaluate a fresh feature with Reset1 and no usable history/motion. If the host
   requires zero-motion/constant-depth resources, identify and retain them and
   keep Reset1; they must not be represented as captured temporal inputs. After
   evaluate, apply the correct UAV/resource barriers, copy output to readback,
   submit and fence-wait. Strip row padding and retain actual output resource
   format plus unmodified float readback, then separately derive a PNG. Do not
   color-convert, sharpen, tone-map, normalize or JPEG-reencode the comparison.
6. Repeat after a fresh CreateFeature and repeat Reset evaluations to test output
   determinism. Record evaluate index and whether randomness changes. The current
   offline seed is3108; **no verified public NGX parameter to impose this seed
   was found**. A producer must supply authoritative noise/feature metadata or
   an internal prepared-feature capture from its existing authorized diagnostic
   path. Do not invent a `DLSSNR.Seed` setter or equate repeatability with matching
   the effective feature tensor. Compare feature16 before the learned lift;
   lift32 is also retained to localize decoder/arithmetic differences.
7. Return `request.json`, actual parameter values/return codes, uploaded bytes,
   formats/subrects, DLL/core/driver provenance, raw output, repetitions and noise
   evidence. Native NGX output is an already-composed resource; label its
   clipping/publication state. Internal unclipped head/raw-RGB parity requires
   additional native stage captures and cannot be inferred from an8-bit PNG.

The requested settings explicitly disable automatic masks and UI correction,
which this offline path does not implement. SkinStrength−1 means follow structure
when automatic masks are enabled; it does not generally mean “off.” Reset RGB
duplication follows the recovered input branch and is not synthetic history.
Temporal capture additionally requires genuine motion, disocclusion/depth
conventions, history validity and frame/reset state; independent reset images do
not meet that contract.

Until the effective inputs and controls match, comparisons to a returned image
are interface/image comparisons with unresolved input conditions, not numerical
native preset-B parity. This prerequisite does not block the internal stage audit
or the held-out game-frame experiments in IMAGE_QUALITY.md.
