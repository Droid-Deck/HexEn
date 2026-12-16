#include "lift_quant.hpp"
#include <cassert>
#include <cstdint>

// Original operation order with explicit ties-to-even rounding and clamps.
// Cover all half encodings including signed zero, subnormals and nonfinite data.
static uint16x4_t original(float16x4_t h, float32x4_t inv, float32x4_t zp) {
    auto f=vrndnq_f32(vfmaq_f32(zp,vcvt_f32_f16(h),inv));
    f=vminq_f32(vmaxq_f32(f,vdupq_n_f32(0)),vdupq_n_f32(65535));
    return vqmovn_u32(vcvtq_u32_f32(f));
}

static void check(float multiplier, int zero) {
    const auto inv=vdupq_n_f32(multiplier), zp=vdupq_n_f32(float(zero));
    for (unsigned i=0;i<65536;i+=8) {
        uint16_t bits[8];
        for(int j=0;j<8;++j) bits[j]=uint16_t(i+j);
        const auto h=vreinterpretq_f16_u16(vld1q_u16(bits));
        const auto old=vcombine_u16(original(vget_low_f16(h),inv,zp), original(vget_high_f16(h),inv,zp));
        const auto now=hexen::quantize_lift(h,inv,zp);
        assert(vminvq_u16(vceqq_u16(old,now))==65535);
    }
}
int main() {
    check(1,0);
    check(.5f,32767);
    check(.5f,32768);
    check(2,65535);
    check(19459.6875f,34001);
    check(21028.15234375f,31000);
    check(1e10f,1);
}
