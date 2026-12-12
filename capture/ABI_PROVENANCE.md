# Capture ABI provenance

This is a recovered NR interface, not a public NVIDIA NR SDK guarantee. The host
does not load a model as an NGX core or interchange their entry points.

Sources are pinned in `tooling/capture_headers/lock.json` and the final evidence
lock. Official NVIDIA/DLSS revision: `9981c6350dc58c0ce21f024fd65e31e851c31689`.
Recovered DLSSNR-RDNA3 revision: `aa3922846437185fbc94eaf62243f2e00d323408`.
All line numbers below refer to these pinned upstream files.

| Boundary | Declaration used and provenance |
|---|---|
| Init | `nvsdk_ngx.h:97–103` distinguishes SDK/core/snippet signatures. With `NGX_SNIPPET_BUILD=1`, line153 declares `Result Init_Ext(ULL, const wchar_t*, ID3D12Device*, Version, const Parameter*)`. `windows/src/pe/nr_ngx_core.cpp:580` confirms the recovered five-position ABI with an opaque fifth pointer. The host passes null there and API version0x15. It does **not** pass a FeatureCommonInfo object into a guessed position. |
| Capability map | `nvsdk_ngx.h:423`, `nr_ngx_core.cpp:616`: `Result GetCapabilityParameters(Parameter**)`. Ownership is caller-managed, destroyed with the same core. Capability map is used rather than an empty AllocateParameters map. |
| Create | `nvsdk_ngx.h:545`, `nr_ngx_core.cpp:644`: `Result CreateFeature(ID3D12GraphicsCommandList*, Feature, Parameter*, Handle**)`. Snippet declaration has const Parameter*, the recovered declaration does not; const qualification does not change the Win64 pointer ABI. |
| Evaluate | `nvsdk_ngx.h:684`, `nr_ngx_core.cpp:722`: `Result EvaluateFeature(ID3D12GraphicsCommandList*, const Handle*, const Parameter*, callback)`. Callback is null. No callback signature is fabricated or invoked. |
| Release/destroy/shutdown | `nvsdk_ngx.h:574/450/282`, `nr_ngx_core.cpp:704/620/601`: `Result ReleaseFeature(Handle*)`, `Result DestroyParameters(Parameter*)`, `Result Shutdown1(ID3D12Device*)`. |
| Feature and preset | `windows/src/pe/nr_ngx_abi.hpp:62`: NeuralRendering18. `nr_ngx_core.cpp:653–658` reads unsigned Width/Height/Hint.Render.Preset; the preset-B request fixes2. The host casts18 explicitly, without representing it as an official SDK enum. |
| Scalar controls | `nr_ngx_core.cpp:315–324`: float Intensity/LocalStructureStrength/LocalToneStrength/SkinStructureStrength; unsigned Style/UseAutoMask. `:657` unsigned UICorrection; `:777` unsigned Reset. The request and manifest retain typed submissions. |
| Resource bindings/subrects | `nr_ngx_core.cpp:739–779`: Color/Output/Depth/MVec use ID3D12Resource*. Color/Output bases X/Y0 and unsigned Width/Height equal the texture dimensions. Depth/MVec are null reset inputs, not synthetic temporal evidence. |
| Parameter virtual calls | `windows/src/pe/nr_ngx_slots.hpp:9–45,52–70`: MSVC overload groups reverse declaration order. Resource Set1/Get9, unsigned Set4/Get12, float Set6/Get14. The x64 host indexes these pinned slots explicitly instead of invoking MinGW's incompatible overload order. Win64 calling convention passes `this` in RCX; floating and unsigned arguments use their declared types. SDK class is never subclassed by MinGW. |

All function pointer types come from `decltype` on the pinned official declarations.
Only exports resolved from the explicitly supplied core are called. The supplied
model is explicitly preloaded and checked against loaded-module paths/hashes.
Presence in the module list alone does not prove which internal implementation
the core consumed. Missing exports or incompatible runtime behavior are recorded
as failures; no alternative init or direct-model ABI is attempted.

`Set/Get` verifies stored scalar values only. It does not establish consumption.
Resource/subrect submissions are recorded; there is no seed parameter and no
internal-feature instrumentation. Actual NVIDIA execution remains outstanding.

The official headers contain their original notices and are fetched for builds;
the portable package does not redistribute them or any NVIDIA runtime DLL.
The small recovered slot header and its MIT license accompany source builds.
