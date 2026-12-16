#pragma once
#include <arm_neon.h>

namespace hexen {
// The lift already produces the FP32 scaled value with a single FMA.
// FCVTNU rounds ties to even and saturates to unsigned 32-bit. UQXTN
// then clamps the upper end to 65535. Keep the fallback lift independent.
inline uint16x8_t quantize_lift(float16x8_t value, float32x4_t inv, float32x4_t zero) {
    const auto lo = vfmaq_f32(zero, vcvt_f32_f16(vget_low_f16(value)), inv);
    const auto hi = vfmaq_f32(zero, vcvt_f32_f16(vget_high_f16(value)), inv);
    return vcombine_u16(vqmovn_u32(vcvtnq_u32_f32(lo)), vqmovn_u32(vcvtnq_u32_f32(hi)));
}
} // namespace hexen
