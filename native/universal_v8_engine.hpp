#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "returnal_fast_pool.hpp"

namespace universal_v8 {

// Universal Arbitrary-Resolution ARM64 NEON Lighting Physics Engine for StudentV8 Apex.
// Grid: 768x432 active (512x768 padded with 80 reflected rows -> packed [128, 192, 48], rgb_s2d [256, 384, 12],
// out320 [256, 384, 96] with active top 216x384, state_in/state_out [64, 96, 32] zero-copy U16 ping-pong).
// Zero Adreno GPU compute contention!
class UniversalV8Engine {
public:
    static constexpr int GridW = 768;
    static constexpr int GridH = 432;
    static constexpr int PadH = 512;
    static constexpr int LowW = 384;
    static constexpr int LowH = 216;
    static constexpr int MidW = 192;
    static constexpr int MidH = 108;
    static constexpr int PackH = 128;
    static constexpr int PackW = 192;
    static constexpr int OutC = 96;
    static constexpr float JbuInvSig2 = 100.0f;

    UniversalV8Engine()
        : out_f32_(std::size_t(LowH) * LowW * OutC, 0.0f),
          prev_out_f32_(std::size_t(LowH) * LowW * OutC, 0.0f),
          rgb216_f32_(std::size_t(LowH) * LowW * 3, 0.0f),
          prev_rgb216_f32_(std::size_t(LowH) * LowW * 3, 0.0f),
          rgb108_f32_(std::size_t(MidH) * MidW * 3, 0.0f),
          spec_ao_768_(std::size_t(GridH) * GridW * 4, 0.0f),
          edit_768_(std::size_t(GridH) * GridW * 3, 0.0f),
          canvas_rgb_(std::size_t(GridH) * GridW * 3, 0) {
        for (int i = 0; i < 256; ++i)
            u8_to_f32_[i] = static_cast<float>(i) * (1.0f / 255.0f);
        init_axis(LowH, GridH, 0.0f, float(LowH), y768_lo_, y768_hi_, y768_frac_);
        init_axis(LowW, GridW, 0.0f, float(LowW), x768_lo_, x768_hi_, x768_frac_);
        init_axis(MidH, GridH, 0.0f, float(MidH), ym768_lo_, ym768_hi_, ym768_frac_);
        init_axis(MidW, GridW, 0.0f, float(MidW), xm768_lo_, xm768_hi_, xm768_frac_);
    }

    void reset_temporal() { has_prev_ = false; }

    void configure(int src_w, int src_h) {
        if (src_w == src_w_ && src_h == src_h_) return;
        src_w_ = src_w;
        src_h_ = src_h;
        has_prev_ = false;

        const double sx = double(src_w) * double(GridH) / double(src_h);
        const double sy = double(src_h) * double(GridW) / double(src_w);
        fit_w_ = std::clamp(int(std::lround(std::min(double(GridW), sx))), 16, GridW);
        fit_h_ = std::clamp(int(std::lround(std::min(double(GridH), sy))), 16, GridH);
        off_x_ = (GridW - fit_w_) / 2;
        off_y_ = (GridH - fit_h_) / 2;

        pack_x0_.resize(fit_w_); pack_x1_.resize(fit_w_);
        pack_y0_.resize(fit_h_); pack_y1_.resize(fit_h_);
        for (int cx = 0; cx < fit_w_; ++cx) {
            pack_x0_[cx] = std::clamp(int((double(cx) + 0.25) * double(src_w) / double(fit_w_)), 0, src_w - 1);
            pack_x1_[cx] = std::clamp(int((double(cx) + 0.75) * double(src_w) / double(fit_w_)), 0, src_w - 1);
        }
        for (int cy = 0; cy < fit_h_; ++cy) {
            pack_y0_[cy] = std::clamp(int((double(cy) + 0.25) * double(src_h) / double(fit_h_)), 0, src_h - 1);
            pack_y1_[cy] = std::clamp(int((double(cy) + 0.75) * double(src_h) / double(fit_h_)), 0, src_h - 1);
        }

        init_axis(LowH, src_h, float(off_y_) * 0.5f, float(fit_h_) * 0.5f, ynat_lo_, ynat_hi_, ynat_frac_);
        init_axis(LowW, src_w, float(off_x_) * 0.5f, float(fit_w_) * 0.5f, xnat_lo_, xnat_hi_, xnat_frac_);
        init_axis(MidH, src_h, float(off_y_) * 0.25f, float(fit_h_) * 0.25f, ymnat_lo_, ymnat_hi_, ymnat_frac_);
        init_axis(MidW, src_w, float(off_x_) * 0.25f, float(fit_w_) * 0.25f, xmnat_lo_, xmnat_hi_, xmnat_frac_);
        init_axis(GridH, src_h, float(off_y_), float(fit_h_), ydnat_lo_, ydnat_hi_, ydnat_frac_);
        init_axis(GridW, src_w, float(off_x_), float(fit_w_), xdnat_lo_, xdnat_hi_, xdnat_frac_);
    }

    // Pack arbitrary BGRA8 -> packed [128, 192, 48] & rgb_s2d [256, 384, 12] (bottom 80 rows reflected).
    void pack_bgra_any(const std::uint8_t* src_bgra,
                       int src_w,
                       int src_h,
                       int src_pitch,
                       std::uint16_t* packed_u16,
                       std::uint16_t* rgb_s2d_u16,
                       returnal_fast::ThreadPool& pool) {
        configure(src_w, src_h);

        pool.parallel_for([&](int band, int bands) {
            const int y0 = (GridH * band) / bands;
            const int y1 = (GridH * (band + 1)) / bands;
            for (int y = y0; y < y1; ++y) {
                auto* dst = canvas_rgb_.data() + std::size_t(y) * GridW * 3;
                if (y < off_y_ || y >= off_y_ + fit_h_) {
                    std::fill_n(dst, GridW * 3, std::uint16_t{0});
                    continue;
                }
                if (off_x_ > 0) std::fill_n(dst, off_x_ * 3, std::uint16_t{0});
                const int fy = y - off_y_;
                const auto* r0 = src_bgra + std::size_t(pack_y0_[fy]) * src_pitch;
                const auto* r1 = src_bgra + std::size_t(pack_y1_[fy]) * src_pitch;
                auto* out = dst + off_x_ * 3;
                for (int fx = 0; fx < fit_w_; ++fx) {
                    const int x0 = pack_x0_[fx] * 4;
                    const int x1 = pack_x1_[fx] * 4;
                    const unsigned r = unsigned(r0[x0 + 2]) + r0[x1 + 2] + r1[x0 + 2] + r1[x1 + 2];
                    const unsigned g = unsigned(r0[x0 + 1]) + r0[x1 + 1] + r1[x0 + 1] + r1[x1 + 1];
                    const unsigned b = unsigned(r0[x0 + 0]) + r0[x1 + 0] + r1[x0 + 0] + r1[x1 + 0];
                    out[fx * 3 + 0] = static_cast<std::uint16_t>((r * 257u + 2u) >> 2);
                    out[fx * 3 + 1] = static_cast<std::uint16_t>((g * 257u + 2u) >> 2);
                    out[fx * 3 + 2] = static_cast<std::uint16_t>((b * 257u + 2u) >> 2);
                }
                const int tail = GridW - (off_x_ + fit_w_);
                if (tail > 0) std::fill_n(dst + (off_x_ + fit_w_) * 3, tail * 3, std::uint16_t{0});
            }
        });

        pool.parallel_for([&](int band, int bands) {
            const int by0 = (PackH * band) / bands;
            const int by1 = (PackH * (band + 1)) / bands;
            for (int by = by0; by < by1; ++by) {
                for (int py = 0; py < 4; ++py) {
                    const int row = by * 4 + py;
                    const int ref = row < GridH ? row : 2 * (GridH - 1) - row;
                    const auto* srow = canvas_rgb_.data() + std::size_t(ref) * GridW * 3;
                    const int sy = by * 2 + (py >> 1);
                    const int sub_y = py & 1;
                    auto* s2d_row = rgb_s2d_u16 + std::size_t(sy) * LowW * 12;
                    auto* pk_row = packed_u16 + std::size_t(by) * PackW * 48;
                    for (int bx = 0; bx < PackW; ++bx) {
                        auto* pk = pk_row + std::size_t(bx) * 48 + std::size_t(py * 4) * 3;
                        auto* s0 = s2d_row + std::size_t(bx * 2) * 12 + std::size_t(sub_y * 2) * 3;
                        auto* s1 = s2d_row + std::size_t(bx * 2 + 1) * 12 + std::size_t(sub_y * 2) * 3;
                        const auto* p0 = srow + std::size_t(bx * 4) * 3;
                        std::memcpy(pk, p0, 12 * sizeof(std::uint16_t));
                        std::memcpy(s0, p0, 6 * sizeof(std::uint16_t));
                        std::memcpy(s1, p0 + 6, 6 * sizeof(std::uint16_t));
                    }
                }
            }
        });
    }

    // Decode active top 216x384x96 of out320 [256, 384, 96], optional light EMA, derive rgb216/rgb108 & spec_ao_768.
    void decode_and_stabilize(const std::uint16_t* out320_u16,
                              float scale,
                              int zp,
                              const std::uint16_t* rgb_s2d_u16,
                              float temporal_strength,
                              returnal_fast::ThreadPool& pool) {
        const float fzp = static_cast<float>(zp);
        constexpr float Inv65535_4 = 0.25f / 65535.0f;
        const bool do_ema = (temporal_strength > 1e-4f) && has_prev_;
        const bool track_prev = (temporal_strength > 1e-4f);

        pool.parallel_for([&](int band, int bands) {
            const int y0 = (LowH * band) / bands;
            const int y1 = (LowH * (band + 1)) / bands;
            for (int y = y0; y < y1; ++y) {
                for (int x = 0; x < LowW; ++x) {
                    const std::size_t cell = std::size_t(y) * LowW + std::size_t(x);
                    const auto* s2d = rgb_s2d_u16 + cell * 12;
                    const float r = float(unsigned(s2d[0]) + s2d[3] + s2d[6] + s2d[9]) * Inv65535_4;
                    const float g = float(unsigned(s2d[1]) + s2d[4] + s2d[7] + s2d[10]) * Inv65535_4;
                    const float b = float(unsigned(s2d[2]) + s2d[5] + s2d[8] + s2d[11]) * Inv65535_4;
                    const std::size_t roff = cell * 3;
                    rgb216_f32_[roff + 0] = r;
                    rgb216_f32_[roff + 1] = g;
                    rgb216_f32_[roff + 2] = b;

                    float alpha = 0.0f;
                    if (do_ema) {
                        const float dr = r - prev_rgb216_f32_[roff + 0];
                        const float dg = g - prev_rgb216_f32_[roff + 1];
                        const float db = b - prev_rgb216_f32_[roff + 2];
                        const float u = 1.0f + 160.0f * (dr * dr + dg * dg + db * db);
                        alpha = temporal_strength / (u * u);
                    }
                    const float one_m_a = 1.0f - alpha;
                    const std::size_t goff = cell * OutC;
                    const auto* gsrc = out320_u16 + goff;
                    float* gdst = out_f32_.data() + goff;
                    if (do_ema) {
                        float* gprev = prev_out_f32_.data() + goff;
                        for (int c = 0; c < OutC; ++c) {
                            const float cur = (static_cast<float>(gsrc[c]) - fzp) * scale;
                            const float blended = one_m_a * cur + alpha * gprev[c];
                            gdst[c] = blended;
                            gprev[c] = blended;
                        }
                    } else {
                        for (int c = 0; c < OutC; ++c)
                            gdst[c] = (static_cast<float>(gsrc[c]) - fzp) * scale;
                        if (track_prev) std::copy_n(gdst, OutC, prev_out_f32_.data() + goff);
                    }
                    if (track_prev) {
                        prev_rgb216_f32_[roff + 0] = r;
                        prev_rgb216_f32_[roff + 1] = g;
                        prev_rgb216_f32_[roff + 2] = b;
                    }

                    float* row0 = spec_ao_768_.data() + (std::size_t(y * 2) * GridW + std::size_t(x * 2)) * 4;
                    float* row1 = row0 + std::size_t(GridW) * 4;
                    const float* ao4 = gdst + 60;
                    const float* sp12 = gdst + 64;
                    row0[0] = sp12[0]; row0[1] = sp12[1]; row0[2] = sp12[2];   row0[3] = std::clamp(ao4[0], -0.85f, 0.85f);
                    row0[4] = sp12[3]; row0[5] = sp12[4]; row0[6] = sp12[5];   row0[7] = std::clamp(ao4[1], -0.85f, 0.85f);
                    row1[0] = sp12[6]; row1[1] = sp12[7]; row1[2] = sp12[8];   row1[3] = std::clamp(ao4[2], -0.85f, 0.85f);
                    row1[4] = sp12[9]; row1[5] = sp12[10]; row1[6] = sp12[11]; row1[7] = std::clamp(ao4[3], -0.85f, 0.85f);
                }
            }
        });
        for (int my = 0; my < MidH; ++my) {
            const float* r0 = rgb216_f32_.data() + std::size_t(my * 2) * LowW * 3;
            const float* r1 = r0 + std::size_t(LowW) * 3;
            float* dst = rgb108_f32_.data() + std::size_t(my) * MidW * 3;
            for (int mx = 0; mx < MidW; ++mx) {
                const float* p00 = r0 + std::size_t(mx * 2) * 3;
                const float* p01 = p00 + 3;
                const float* p10 = r1 + std::size_t(mx * 2) * 3;
                const float* p11 = p10 + 3;
                dst[mx * 3 + 0] = 0.25f * (p00[0] + p01[0] + p10[0] + p11[0]);
                dst[mx * 3 + 1] = 0.25f * (p00[1] + p01[1] + p10[1] + p11[1]);
                dst[mx * 3 + 2] = 0.25f * (p00[2] + p01[2] + p10[2] + p11[2]);
            }
        }
        if (track_prev) has_prev_ = true;
    }

    static inline void luma_bin_5(float L, int& k0, float& fl0, float& fl1) {
        if (L < 0.20f) { k0 = 0; fl1 = L * 5.0f; }
        else if (L < 0.45f) { k0 = 1; fl1 = (L - 0.20f) * 4.0f; }
        else if (L < 0.72f) { k0 = 2; fl1 = (L - 0.45f) * (1.0f / 0.27f); }
        else { k0 = 3; fl1 = (L - 0.72f) * (1.0f / 0.28f); }
        fl0 = 1.0f - fl1;
    }

    // Ultra-fast 768x432 JBU evaluation + bilinear upsample onto arbitrary dst BGRA8.
    void compose_fast_768(const std::uint8_t* src_bgra,
                          int src_pitch,
                          std::uint8_t* dst_bgra,
                          int dst_pitch,
                          float strength_scale,
                          float boost,
                          returnal_fast::ThreadPool& pool) {
        evaluate_768(boost, pool);
        const int w = src_w_, h = src_h_;
        pool.parallel_for([&](int band, int bands) {
            const int y0 = (h * band) / bands;
            const int y1 = (h * (band + 1)) / bands;
            for (int y = y0; y < y1; ++y) {
                const float wy1 = ydnat_frac_[y], wy0 = 1.0f - wy1;
                const float* e0 = edit_768_.data() + std::size_t(ydnat_lo_[y]) * GridW * 3;
                const float* e1 = edit_768_.data() + std::size_t(ydnat_hi_[y]) * GridW * 3;
                const auto* srow = src_bgra + std::size_t(y) * src_pitch;
                auto* drow = dst_bgra + std::size_t(y) * dst_pitch;

                int prev_xl = -1;
                float v0_r = 0.0f, v0_g = 0.0f, v0_b = 0.0f;
                float v1_r = 0.0f, v1_g = 0.0f, v1_b = 0.0f;
                for (int x = 0; x < w; ++x) {
                    const int xl = xdnat_lo_[x];
                    if (xl != prev_xl) {
                        prev_xl = xl;
                        const int xh = xdnat_hi_[x];
                        const float* p00 = e0 + xl * 3; const float* p01 = e0 + xh * 3;
                        const float* p10 = e1 + xl * 3; const float* p11 = e1 + xh * 3;
                        v0_r = wy0 * p00[0] + wy1 * p10[0]; v0_g = wy0 * p00[1] + wy1 * p10[1]; v0_b = wy0 * p00[2] + wy1 * p10[2];
                        v1_r = wy0 * p01[0] + wy1 * p11[0]; v1_g = wy0 * p01[1] + wy1 * p11[1]; v1_b = wy0 * p01[2] + wy1 * p11[2];
                    }
                    const float wx1 = xdnat_frac_[x], wx0 = 1.0f - wx1;
                    const float er = (wx0 * v0_r + wx1 * v1_r) * strength_scale;
                    const float eg = (wx0 * v0_g + wx1 * v1_g) * strength_scale;
                    const float eb = (wx0 * v0_b + wx1 * v1_b) * strength_scale;
                    const auto* sp = srow + std::size_t(x) * 4;
                    auto* dp = drow + std::size_t(x) * 4;
#if defined(__ARM_NEON) || defined(__aarch64__)
                    dp[0] = static_cast<std::uint8_t>(std::clamp(vcvtns_s32_f32(float(sp[0]) + eb), 0, 255));
                    dp[1] = static_cast<std::uint8_t>(std::clamp(vcvtns_s32_f32(float(sp[1]) + eg), 0, 255));
                    dp[2] = static_cast<std::uint8_t>(std::clamp(vcvtns_s32_f32(float(sp[2]) + er), 0, 255));
#else
                    dp[0] = static_cast<std::uint8_t>(std::clamp(int(std::lrintf(float(sp[0]) + eb)), 0, 255));
                    dp[1] = static_cast<std::uint8_t>(std::clamp(int(std::lrintf(float(sp[1]) + eg)), 0, 255));
                    dp[2] = static_cast<std::uint8_t>(std::clamp(int(std::lrintf(float(sp[2]) + er)), 0, 255));
#endif
                    dp[3] = 255;
                }
            }
        });
    }

    // Full-Resolution Native NEON 4-corner JBU composition directly onto arbitrary dst BGRA8.
    void compose_native_full(const std::uint8_t* src_bgra,
                             int src_pitch,
                             std::uint8_t* dst_bgra,
                             int dst_pitch,
                             float strength_scale,
                             float boost,
                             returnal_fast::ThreadPool& pool) const {
        const bool use_boost = std::fabs(boost - 1.0f) >= 1e-6f;
        constexpr float Knee = 0.85f;
        const float inv_knee = boost / Knee;
        constexpr int BinC = 12, ExtraOff = 76;
        constexpr std::size_t OutRowStride = std::size_t(LowW) * OutC;
        constexpr std::size_t R216RowStride = std::size_t(LowW) * 3;
        constexpr std::size_t R108RowStride = std::size_t(MidW) * 3;
        constexpr std::size_t DetRowStride = std::size_t(GridW) * 4;
        const int w = src_w_, h = src_h_;

        pool.parallel_for([&](int band, int bands) {
            const int y0 = (h * band) / bands;
            const int y1 = (h * (band + 1)) / bands;
            for (int y = y0; y < y1; ++y) {
                const float wy1 = ynat_frac_[y], wy0 = 1.0f - wy1;
                const float* grow0 = out_f32_.data() + std::size_t(ynat_lo_[y]) * OutRowStride;
                const float* grow1 = out_f32_.data() + std::size_t(ynat_hi_[y]) * OutRowStride;
                const float* crow0 = rgb216_f32_.data() + std::size_t(ynat_lo_[y]) * R216RowStride;
                const float* crow1 = rgb216_f32_.data() + std::size_t(ynat_hi_[y]) * R216RowStride;

                const float mwy1 = ymnat_frac_[y], mwy0 = 1.0f - mwy1;
                const float* mrow0 = rgb108_f32_.data() + std::size_t(ymnat_lo_[y]) * R108RowStride;
                const float* mrow1 = rgb108_f32_.data() + std::size_t(ymnat_hi_[y]) * R108RowStride;

                const float dwy1 = ydnat_frac_[y], dwy0 = 1.0f - dwy1;
                const float* drow0 = spec_ao_768_.data() + std::size_t(ydnat_lo_[y]) * DetRowStride;
                const float* drow1 = spec_ao_768_.data() + std::size_t(ydnat_hi_[y]) * DetRowStride;
                const auto* srow = src_bgra + std::size_t(y) * src_pitch;
                auto* drow = dst_bgra + std::size_t(y) * dst_pitch;

                int prev_xl = -1, prev_mxl = -1, prev_dxl = -1;
                const float *c00 = nullptr, *c01 = nullptr, *c10 = nullptr, *c11 = nullptr;
                const float *g00 = nullptr, *g01 = nullptr, *g10 = nullptr, *g11 = nullptr;
                float mv0_r = 0.0f, mv0_g = 0.0f, mv0_b = 0.0f, mv1_r = 0.0f, mv1_g = 0.0f, mv1_b = 0.0f;
                float cv0_r = 0.0f, cv0_g = 0.0f, cv0_b = 0.0f, cv1_r = 0.0f, cv1_g = 0.0f, cv1_b = 0.0f;
#if defined(__ARM_NEON) || defined(__aarch64__)
                float32x4_t cr_v{}, cg_v{}, cb_v{}, dv0_v{}, dv1_v{};
                float32x4_t e00_v[5], e01_v[5], e10_v[5], e11_v[5];
                const float32x4_t v_one = vdupq_n_f32(1.0f);
                const float32x4_t v_sig = vdupq_n_f32(JbuInvSig2);
#else
                float dv0[4]{}, dv1[4]{};
#endif
                for (int x = 0; x < w; ++x) {
                    const int xl = xnat_lo_[x];
                    if (xl != prev_xl) {
                        prev_xl = xl;
                        const int xh = xnat_hi_[x];
                        c00 = crow0 + std::size_t(xl) * 3; c01 = crow0 + std::size_t(xh) * 3;
                        c10 = crow1 + std::size_t(xl) * 3; c11 = crow1 + std::size_t(xh) * 3;
                        cv0_r = wy0 * c00[0] + wy1 * c10[0]; cv0_g = wy0 * c00[1] + wy1 * c10[1]; cv0_b = wy0 * c00[2] + wy1 * c10[2];
                        cv1_r = wy0 * c01[0] + wy1 * c11[0]; cv1_g = wy0 * c01[1] + wy1 * c11[1]; cv1_b = wy0 * c01[2] + wy1 * c11[2];
                        g00 = grow0 + std::size_t(xl) * OutC; g01 = grow0 + std::size_t(xh) * OutC;
                        g10 = grow1 + std::size_t(xl) * OutC; g11 = grow1 + std::size_t(xh) * OutC;
#if defined(__ARM_NEON) || defined(__aarch64__)
                        const float cr_a[4] = {c00[0], c01[0], c10[0], c11[0]};
                        const float cg_a[4] = {c00[1], c01[1], c10[1], c11[1]};
                        const float cb_a[4] = {c00[2], c01[2], c10[2], c11[2]};
                        cr_v = vld1q_f32(cr_a); cg_v = vld1q_f32(cg_a); cb_v = vld1q_f32(cb_a);
                        const float* e00 = g00 + ExtraOff; const float* e01 = g01 + ExtraOff;
                        const float* e10 = g10 + ExtraOff; const float* e11 = g11 + ExtraOff;
                        for (int k = 0; k < 5; ++k) {
                            e00_v[k] = vld1q_f32(e00 + k * 4); e01_v[k] = vld1q_f32(e01 + k * 4);
                            e10_v[k] = vld1q_f32(e10 + k * 4); e11_v[k] = vld1q_f32(e11 + k * 4);
                        }
#endif
                    }
                    const int mxl = xmnat_lo_[x];
                    if (mxl != prev_mxl) {
                        prev_mxl = mxl;
                        const int mxh = xmnat_hi_[x];
                        const float* m00 = mrow0 + std::size_t(mxl) * 3; const float* m01 = mrow0 + std::size_t(mxh) * 3;
                        const float* m10 = mrow1 + std::size_t(mxl) * 3; const float* m11 = mrow1 + std::size_t(mxh) * 3;
                        mv0_r = mwy0 * m00[0] + mwy1 * m10[0]; mv0_g = mwy0 * m00[1] + mwy1 * m10[1]; mv0_b = mwy0 * m00[2] + mwy1 * m10[2];
                        mv1_r = mwy0 * m01[0] + mwy1 * m11[0]; mv1_g = mwy0 * m01[1] + mwy1 * m11[1]; mv1_b = mwy0 * m01[2] + mwy1 * m11[2];
                    }
                    const int dxl = xdnat_lo_[x];
                    if (dxl != prev_dxl) {
                        prev_dxl = dxl;
                        const int dxh = xdnat_hi_[x];
#if defined(__ARM_NEON) || defined(__aarch64__)
                        dv0_v = vmlaq_n_f32(vmulq_n_f32(vld1q_f32(drow0 + std::size_t(dxl) * 4), dwy0),
                                            vld1q_f32(drow1 + std::size_t(dxl) * 4), dwy1);
                        dv1_v = vmlaq_n_f32(vmulq_n_f32(vld1q_f32(drow0 + std::size_t(dxh) * 4), dwy0),
                                            vld1q_f32(drow1 + std::size_t(dxh) * 4), dwy1);
#else
                        const float* d00 = drow0 + std::size_t(dxl) * 4; const float* d01 = drow0 + std::size_t(dxh) * 4;
                        const float* d10 = drow1 + std::size_t(dxl) * 4; const float* d11 = drow1 + std::size_t(dxh) * 4;
                        for (int k = 0; k < 4; ++k) { dv0[k] = dwy0 * d00[k] + dwy1 * d10[k]; dv1[k] = dwy0 * d01[k] + dwy1 * d11[k]; }
#endif
                    }
                    const auto* sp = srow + std::size_t(x) * 4;
                    auto* dp = drow + std::size_t(x) * 4;
                    const float b = u8_to_f32_[sp[0]], g = u8_to_f32_[sp[1]], r = u8_to_f32_[sp[2]];
                    const float wx1 = xnat_frac_[x], wx0 = 1.0f - wx1;
                    const float r_bi = wx0 * cv0_r + wx1 * cv1_r;
                    const float g_bi = wx0 * cv0_g + wx1 * cv1_g;
                    const float b_bi = wx0 * cv0_b + wx1 * cv1_b;
                    const float L = std::clamp(0.2126f * r + 0.7152f * g + 0.0722f * b, 0.0f, 1.0f);
                    const float invL = 1.0f - L;
                    int k0 = 0; float fl0 = 1.0f, fl1 = 0.0f;
                    luma_bin_5(L, k0, fl0, fl1);
                    const int off0 = k0 * BinC, off1 = (k0 + 1) * BinC;
                    const float sp00 = wy0 * wx0, sp01 = wy0 * wx1, sp10 = wy1 * wx0, sp11 = wy1 * wx1;

                    const float dr_hi = std::clamp(r - r_bi, -0.35f, 0.35f);
                    const float dg_hi = std::clamp(g - g_bi, -0.35f, 0.35f);
                    const float db_hi = std::clamp(b - b_bi, -0.35f, 0.35f);
                    const float hp_r = dr_hi > 0.0f ? dr_hi : 0.0f, hn_r = dr_hi < 0.0f ? dr_hi : 0.0f;
                    const float hp_g = dg_hi > 0.0f ? dg_hi : 0.0f, hn_g = dg_hi < 0.0f ? dg_hi : 0.0f;
                    const float hp_b = db_hi > 0.0f ? db_hi : 0.0f, hn_b = db_hi < 0.0f ? db_hi : 0.0f;
                    const float ms_r = dr_hi * (1.0f - 2.0f * std::fabs(dr_hi));
                    const float ms_g = dg_hi * (1.0f - 2.0f * std::fabs(dg_hi));
                    const float ms_b = db_hi * (1.0f - 2.0f * std::fabs(db_hi));

                    const float mwx1 = xmnat_frac_[x], mwx0 = 1.0f - mwx1;
                    const float dr_med = std::clamp(r - (mwx0 * mv0_r + mwx1 * mv1_r), -0.40f, 0.40f);
                    const float dg_med = std::clamp(g - (mwx0 * mv0_g + mwx1 * mv1_g), -0.40f, 0.40f);
                    const float db_med = std::clamp(b - (mwx0 * mv0_b + mwx1 * mv1_b), -0.40f, 0.40f);
                    const float mp_r = dr_med > 0.0f ? dr_med : 0.0f, mn_r = dr_med < 0.0f ? dr_med : 0.0f;
                    const float mp_g = dg_med > 0.0f ? dg_med : 0.0f, mn_g = dg_med < 0.0f ? dg_med : 0.0f;
                    const float mp_b = db_med > 0.0f ? db_med : 0.0f, mn_b = db_med < 0.0f ? db_med : 0.0f;

                    const float dd = L < 0.38f ? (0.38f - L) : 0.0f;
                    const float ds = L > 0.45f ? (L - 0.45f) : 0.0f;
                    const float t_dark = 8.0f * dd * dd, t_spec = 5.0f * ds * ds;

                    float er, eg, eb;
#if defined(__ARM_NEON) || defined(__aarch64__)
                    const float sp_a[4] = {sp00, sp01, sp10, sp11};
                    const float32x4_t sp_v = vld1q_f32(sp_a);
                    const float32x4_t dr = vsubq_f32(vdupq_n_f32(r), cr_v);
                    const float32x4_t dg = vsubq_f32(vdupq_n_f32(g), cg_v);
                    const float32x4_t db = vsubq_f32(vdupq_n_f32(b), cb_v);
                    float32x4_t d2 = vmlaq_f32(vmlaq_f32(vmulq_f32(dr, dr), dg, dg), db, db);
                    const float32x4_t u = vmlaq_f32(v_one, v_sig, d2);
                    const float32x4_t u2 = vmulq_f32(u, u);
                    float32x4_t inv_u2 = vrecpeq_f32(u2);
                    inv_u2 = vmulq_f32(inv_u2, vrecpsq_f32(u2, inv_u2));
                    inv_u2 = vmulq_f32(inv_u2, vrecpsq_f32(u2, inv_u2));
                    const float32x4_t un = vmulq_f32(sp_v, inv_u2);
                    const float32x4_t w_v = vmulq_n_f32(un, 1.0f / (vaddvq_f32(un) + 1e-8f));
                    const float32x4_t w0 = vmulq_n_f32(w_v, fl0), w1 = vmulq_n_f32(w_v, fl1);

                    const float *a00 = g00 + off0, *a01 = g01 + off0, *a10 = g10 + off0, *a11 = g11 + off0;
                    const float *b00 = g00 + off1, *b01 = g01 + off1, *b10 = g10 + off1, *b11 = g11 + off1;
                    auto interp_row = [&](int c) -> float32x4_t {
                        float32x4_t acc = vmulq_laneq_f32(vld1q_f32(a00 + c), w0, 0);
                        acc = vmlaq_laneq_f32(acc, vld1q_f32(a01 + c), w0, 1);
                        acc = vmlaq_laneq_f32(acc, vld1q_f32(a10 + c), w0, 2);
                        acc = vmlaq_laneq_f32(acc, vld1q_f32(a11 + c), w0, 3);
                        acc = vmlaq_laneq_f32(acc, vld1q_f32(b00 + c), w1, 0);
                        acc = vmlaq_laneq_f32(acc, vld1q_f32(b01 + c), w1, 1);
                        acc = vmlaq_laneq_f32(acc, vld1q_f32(b10 + c), w1, 2);
                        return vmlaq_laneq_f32(acc, vld1q_f32(b11 + c), w1, 3);
                    };
                    const float rgb1_a[4] = {r, g, b, 1.0f};
                    const float32x4_t rgb1_v = vld1q_f32(rgb1_a);
                    const float mr = vaddvq_f32(vmulq_f32(interp_row(0), rgb1_v));
                    const float mg = vaddvq_f32(vmulq_f32(interp_row(4), rgb1_v));
                    const float mb = vaddvq_f32(vmulq_f32(interp_row(8), rgb1_v));
                    auto interp_ex = [&](int k) -> float32x4_t {
                        float32x4_t acc = vmulq_laneq_f32(e00_v[k], w_v, 0);
                        acc = vmlaq_laneq_f32(acc, e01_v[k], w_v, 1);
                        acc = vmlaq_laneq_f32(acc, e10_v[k], w_v, 2);
                        return vmlaq_laneq_f32(acc, e11_v[k], w_v, 3);
                    };
                    const float32x4_t ex0 = interp_ex(0), ex1 = interp_ex(1), ex2 = interp_ex(2), ex3 = interp_ex(3), ex4 = interp_ex(4);
                    const float dwx1 = xdnat_frac_[x], dwx0 = 1.0f - dwx1;
                    const float32x4_t ds_ao = vmlaq_n_f32(vmulq_n_f32(dv0_v, dwx0), dv1_v, dwx1);
                    const float ao = vgetq_lane_f32(ds_ao, 3);
                    const float k_ch_tot = vgetq_lane_f32(ex3, 2) + vgetq_lane_f32(ex4, 2) * invL + vgetq_lane_f32(ex4, 3) * L;
                    const float k_mn_tot = vgetq_lane_f32(ex3, 1) + vgetq_lane_f32(ex4, 0) * invL;
                    const float k_rim = vgetq_lane_f32(ex4, 1) * L, k_mp = vgetq_lane_f32(ex3, 0), k_ms = vgetq_lane_f32(ex3, 3);
                    er = mr + r * ao + vgetq_lane_f32(ds_ao, 0)
                       + (vgetq_lane_f32(ex0, 0) + k_rim) * hp_r + vgetq_lane_f32(ex0, 3) * hn_r
                       + vgetq_lane_f32(ex1, 2) * t_dark + vgetq_lane_f32(ex2, 1) * t_spec
                       + k_mp * mp_r + k_mn_tot * mn_r + k_ch_tot * (r - L) + k_ms * ms_r;
                    eg = mg + g * ao + vgetq_lane_f32(ds_ao, 1)
                       + (vgetq_lane_f32(ex0, 1) + k_rim) * hp_g + vgetq_lane_f32(ex1, 0) * hn_g
                       + vgetq_lane_f32(ex1, 3) * t_dark + vgetq_lane_f32(ex2, 2) * t_spec
                       + k_mp * mp_g + k_mn_tot * mn_g + k_ch_tot * (g - L) + k_ms * ms_g;
                    eb = mb + b * ao + vgetq_lane_f32(ds_ao, 2)
                       + (vgetq_lane_f32(ex0, 2) + k_rim) * hp_b + vgetq_lane_f32(ex1, 1) * hn_b
                       + vgetq_lane_f32(ex2, 0) * t_dark + vgetq_lane_f32(ex2, 3) * t_spec
                       + k_mp * mp_b + k_mn_tot * mn_b + k_ch_tot * (b - L) + k_ms * ms_b;
#else
                    float m[12], ex[20];
                    auto rw = [&](const float* c, float spv) {
                        const float d0 = r - c[0], d1 = g - c[1], d2 = b - c[2];
                        const float u = 1.0f + JbuInvSig2 * (d0 * d0 + d1 * d1 + d2 * d2);
                        return spv / (u * u);
                    };
                    const float u00 = rw(c00, sp00), u01 = rw(c01, sp01), u10 = rw(c10, sp10), u11 = rw(c11, sp11);
                    const float is = 1.0f / (u00 + u01 + u10 + u11 + 1e-8f);
                    const float w00 = u00 * is, w01 = u01 * is, w10 = u10 * is, w11 = u11 * is;
                    for (int c = 0; c < 12; ++c)
                        m[c] = fl0 * (w00 * g00[off0 + c] + w01 * g01[off0 + c] + w10 * g10[off0 + c] + w11 * g11[off0 + c])
                             + fl1 * (w00 * g00[off1 + c] + w01 * g01[off1 + c] + w10 * g10[off1 + c] + w11 * g11[off1 + c]);
                    for (int c = 0; c < 20; ++c)
                        ex[c] = w00 * g00[ExtraOff + c] + w01 * g01[ExtraOff + c] + w10 * g10[ExtraOff + c] + w11 * g11[ExtraOff + c];
                    const float dwx1 = xdnat_frac_[x], dwx0 = 1.0f - dwx1;
                    const float sao0 = dwx0 * dv0[0] + dwx1 * dv1[0], sao1 = dwx0 * dv0[1] + dwx1 * dv1[1];
                    const float sao2 = dwx0 * dv0[2] + dwx1 * dv1[2], ao = dwx0 * dv0[3] + dwx1 * dv1[3];
                    const float k_ch_tot = ex[14] + ex[18] * invL + ex[19] * L;
                    const float k_mn_tot = ex[13] + ex[16] * invL;
                    const float k_rim = ex[17] * L;
                    er = m[0]*r + m[1]*g + m[2]*b + m[3] + r*ao + sao0 + (ex[0]+k_rim)*hp_r + ex[3]*hn_r + ex[6]*t_dark + ex[9]*t_spec + ex[12]*mp_r + k_mn_tot*mn_r + k_ch_tot*(r-L) + ex[15]*ms_r;
                    eg = m[4]*r + m[5]*g + m[6]*b + m[7] + g*ao + sao1 + (ex[1]+k_rim)*hp_g + ex[4]*hn_g + ex[7]*t_dark + ex[10]*t_spec + ex[12]*mp_g + k_mn_tot*mn_g + k_ch_tot*(g-L) + ex[15]*ms_g;
                    eb = m[8]*r + m[9]*g + m[10]*b + m[11] + b*ao + sao2 + (ex[2]+k_rim)*hp_b + ex[5]*hn_b + ex[8]*t_dark + ex[11]*t_spec + ex[12]*mp_b + k_mn_tot*mn_b + k_ch_tot*(b-L) + ex[15]*ms_b;
#endif
                    if (use_boost) {
                        auto sb = [&](float e) { const float t = e * inv_knee; return Knee * (t / std::sqrt(1.0f + t * t)); };
                        er = sb(er); eg = sb(eg); eb = sb(eb);
                    }
#if defined(__ARM_NEON) || defined(__aarch64__)
                    dp[0] = static_cast<std::uint8_t>(std::clamp(vcvtns_s32_f32(float(sp[0]) + eb * strength_scale), 0, 255));
                    dp[1] = static_cast<std::uint8_t>(std::clamp(vcvtns_s32_f32(float(sp[1]) + eg * strength_scale), 0, 255));
                    dp[2] = static_cast<std::uint8_t>(std::clamp(vcvtns_s32_f32(float(sp[2]) + er * strength_scale), 0, 255));
#else
                    dp[0] = static_cast<std::uint8_t>(std::clamp(int(std::lrintf(float(sp[0]) + eb * strength_scale)), 0, 255));
                    dp[1] = static_cast<std::uint8_t>(std::clamp(int(std::lrintf(float(sp[1]) + eg * strength_scale)), 0, 255));
                    dp[2] = static_cast<std::uint8_t>(std::clamp(int(std::lrintf(float(sp[2]) + er * strength_scale)), 0, 255));
#endif
                    dp[3] = 255;
                }
            }
        });
    }

private:
    void evaluate_768(float boost, returnal_fast::ThreadPool& pool) {
        const bool use_boost = std::fabs(boost - 1.0f) >= 1e-6f;
        constexpr float Knee = 0.85f;
        const float inv_knee = boost / Knee;
        constexpr float Inv65535 = 1.0f / 65535.0f;
        constexpr std::size_t out_row_stride = std::size_t(LowW) * OutC;

        pool.parallel_for([&](int band, int bands) {
            const int y0 = (GridH * band) / bands;
            const int y1 = (GridH * (band + 1)) / bands;
            for (int y = y0; y < y1; ++y) {
                const float wy1 = y768_frac_[y], wy0 = 1.0f - wy1;
                const float* grow0 = out_f32_.data() + std::size_t(y768_lo_[y]) * out_row_stride;
                const float* grow1 = out_f32_.data() + std::size_t(y768_hi_[y]) * out_row_stride;
                const float* crow0 = rgb216_f32_.data() + std::size_t(y768_lo_[y]) * LowW * 3;
                const float* crow1 = rgb216_f32_.data() + std::size_t(y768_hi_[y]) * LowW * 3;
                const float mwy1 = ym768_frac_[y], mwy0 = 1.0f - mwy1;
                const float* mrow0 = rgb108_f32_.data() + std::size_t(ym768_lo_[y]) * MidW * 3;
                const float* mrow1 = rgb108_f32_.data() + std::size_t(ym768_hi_[y]) * MidW * 3;
                const float* sao_row = spec_ao_768_.data() + std::size_t(y) * GridW * 4;
                const auto* cv_row = canvas_rgb_.data() + std::size_t(y) * GridW * 3;
                float* ed_row = edit_768_.data() + std::size_t(y) * GridW * 3;

                for (int x = 0; x < GridW; ++x) {
                    const float r = float(cv_row[x * 3 + 0]) * Inv65535;
                    const float g = float(cv_row[x * 3 + 1]) * Inv65535;
                    const float b = float(cv_row[x * 3 + 2]) * Inv65535;
                    const int xl = x768_lo_[x], xh = x768_hi_[x];
                    const float wx1 = x768_frac_[x], wx0 = 1.0f - wx1;
                    const float* c00 = crow0 + xl * 3; const float* c01 = crow0 + xh * 3;
                    const float* c10 = crow1 + xl * 3; const float* c11 = crow1 + xh * 3;
                    const float* g00 = grow0 + std::size_t(xl) * OutC; const float* g01 = grow0 + std::size_t(xh) * OutC;
                    const float* g10 = grow1 + std::size_t(xl) * OutC; const float* g11 = grow1 + std::size_t(xh) * OutC;
                    const float sp00 = wy0 * wx0, sp01 = wy0 * wx1, sp10 = wy1 * wx0, sp11 = wy1 * wx1;
                    const float r_bi = sp00 * c00[0] + sp01 * c01[0] + sp10 * c10[0] + sp11 * c11[0];
                    const float g_bi = sp00 * c00[1] + sp01 * c01[1] + sp10 * c10[1] + sp11 * c11[1];
                    const float b_bi = sp00 * c00[2] + sp01 * c01[2] + sp10 * c10[2] + sp11 * c11[2];
                    auto rw = [&](const float* c, float spv) {
                        const float d0 = r - c[0], d1 = g - c[1], d2 = b - c[2];
                        const float u = 1.0f + JbuInvSig2 * (d0 * d0 + d1 * d1 + d2 * d2);
                        return spv / (u * u);
                    };
                    const float u00 = rw(c00, sp00), u01 = rw(c01, sp01), u10 = rw(c10, sp10), u11 = rw(c11, sp11);
                    const float is = 1.0f / (u00 + u01 + u10 + u11 + 1e-8f);
                    const float w00 = u00 * is, w01 = u01 * is, w10 = u10 * is, w11 = u11 * is;

                    const float L = std::clamp(0.2126f * r + 0.7152f * g + 0.0722f * b, 0.0f, 1.0f);
                    const float invL = 1.0f - L;
                    const float dr_hi = std::clamp(r - r_bi, -0.35f, 0.35f);
                    const float dg_hi = std::clamp(g - g_bi, -0.35f, 0.35f);
                    const float db_hi = std::clamp(b - b_bi, -0.35f, 0.35f);
                    const float hp_r = dr_hi > 0.0f ? dr_hi : 0.0f, hn_r = dr_hi < 0.0f ? dr_hi : 0.0f;
                    const float hp_g = dg_hi > 0.0f ? dg_hi : 0.0f, hn_g = dg_hi < 0.0f ? dg_hi : 0.0f;
                    const float hp_b = db_hi > 0.0f ? db_hi : 0.0f, hn_b = db_hi < 0.0f ? db_hi : 0.0f;
                    const float ms_r = dr_hi * (1.0f - 2.0f * std::fabs(dr_hi));
                    const float ms_g = dg_hi * (1.0f - 2.0f * std::fabs(dg_hi));
                    const float ms_b = db_hi * (1.0f - 2.0f * std::fabs(db_hi));

                    const int mxl = xm768_lo_[x], mxh = xm768_hi_[x];
                    const float mwx1 = xm768_frac_[x], mwx0 = 1.0f - mwx1;
                    const float* m00 = mrow0 + mxl * 3; const float* m01 = mrow0 + mxh * 3;
                    const float* m10 = mrow1 + mxl * 3; const float* m11 = mrow1 + mxh * 3;
                    const float mw00 = mwy0 * mwx0, mw01 = mwy0 * mwx1, mw10 = mwy1 * mwx0, mw11 = mwy1 * mwx1;
                    const float dr_med = std::clamp(r - (mw00*m00[0]+mw01*m01[0]+mw10*m10[0]+mw11*m11[0]), -0.40f, 0.40f);
                    const float dg_med = std::clamp(g - (mw00*m00[1]+mw01*m01[1]+mw10*m10[1]+mw11*m11[1]), -0.40f, 0.40f);
                    const float db_med = std::clamp(b - (mw00*m00[2]+mw01*m01[2]+mw10*m10[2]+mw11*m11[2]), -0.40f, 0.40f);
                    const float mp_r = dr_med > 0.0f ? dr_med : 0.0f, mn_r = dr_med < 0.0f ? dr_med : 0.0f;
                    const float mp_g = dg_med > 0.0f ? dg_med : 0.0f, mn_g = dg_med < 0.0f ? dg_med : 0.0f;
                    const float mp_b = db_med > 0.0f ? db_med : 0.0f, mn_b = db_med < 0.0f ? db_med : 0.0f;

                    const float dd = L < 0.38f ? (0.38f - L) : 0.0f;
                    const float ds = L > 0.45f ? (L - 0.45f) : 0.0f;
                    const float t_dark = 8.0f * dd * dd, t_spec = 5.0f * ds * ds;
                    const float* sao = sao_row + x * 4;

                    int k0 = 0; float fl0 = 1.0f, fl1 = 0.0f;
                    luma_bin_5(L, k0, fl0, fl1);
                    const int off0 = k0 * 12, off1 = (k0 + 1) * 12;
                    float m[12], ex[20];
                    for (int c = 0; c < 12; ++c)
                        m[c] = fl0 * (w00*g00[off0+c]+w01*g01[off0+c]+w10*g10[off0+c]+w11*g11[off0+c])
                             + fl1 * (w00*g00[off1+c]+w01*g01[off1+c]+w10*g10[off1+c]+w11*g11[off1+c]);
                    for (int c = 0; c < 20; ++c)
                        ex[c] = w00*g00[76+c]+w01*g01[76+c]+w10*g10[76+c]+w11*g11[76+c];
                    const float ao = sao[3];
                    const float k_ch_tot = ex[14] + ex[18] * invL + ex[19] * L;
                    const float k_mn_tot = ex[13] + ex[16] * invL;
                    const float k_rim = ex[17] * L;
                    float er = m[0]*r + m[1]*g + m[2]*b + m[3] + r*ao + sao[0] + (ex[0]+k_rim)*hp_r + ex[3]*hn_r + ex[6]*t_dark + ex[9]*t_spec + ex[12]*mp_r + k_mn_tot*mn_r + k_ch_tot*(r-L) + ex[15]*ms_r;
                    float eg = m[4]*r + m[5]*g + m[6]*b + m[7] + g*ao + sao[1] + (ex[1]+k_rim)*hp_g + ex[4]*hn_g + ex[7]*t_dark + ex[10]*t_spec + ex[12]*mp_g + k_mn_tot*mn_g + k_ch_tot*(g-L) + ex[15]*ms_g;
                    float eb = m[8]*r + m[9]*g + m[10]*b + m[11] + b*ao + sao[2] + (ex[2]+k_rim)*hp_b + ex[5]*hn_b + ex[8]*t_dark + ex[11]*t_spec + ex[12]*mp_b + k_mn_tot*mn_b + k_ch_tot*(b-L) + ex[15]*ms_b;
                    if (use_boost) {
                        auto sb = [&](float e) { const float t = e * inv_knee; return Knee * (t / std::sqrt(1.0f + t * t)); };
                        er = sb(er); eg = sb(eg); eb = sb(eb);
                    }
                    ed_row[x * 3 + 0] = er;
                    ed_row[x * 3 + 1] = eg;
                    ed_row[x * 3 + 2] = eb;
                }
            }
        });
    }

    static void init_axis(int src_len, int dst_len, float start, float span,
                          std::vector<int>& lo, std::vector<int>& hi, std::vector<float>& frac) {
        lo.resize(dst_len); hi.resize(dst_len); frac.resize(dst_len);
        for (int i = 0; i < dst_len; ++i) {
            const float c = start + (float(i) + 0.5f) * (span / float(dst_len)) - 0.5f;
            const int f = static_cast<int>(std::floor(c));
            lo[i] = std::clamp(f, 0, src_len - 1);
            hi[i] = std::clamp(f + 1, 0, src_len - 1);
            frac[i] = c - float(f);
        }
    }

    int src_w_ = 0, src_h_ = 0;
    int fit_w_ = GridW, fit_h_ = GridH, off_x_ = 0, off_y_ = 0;
    bool has_prev_ = false;
    std::array<float, 256> u8_to_f32_{};
    std::vector<float> out_f32_, prev_out_f32_, rgb216_f32_, prev_rgb216_f32_, rgb108_f32_;
    std::vector<float> spec_ao_768_, edit_768_;
    std::vector<std::uint16_t> canvas_rgb_;
    std::vector<int> pack_x0_, pack_x1_, pack_y0_, pack_y1_;
    std::vector<int> y768_lo_, y768_hi_, x768_lo_, x768_hi_, ym768_lo_, ym768_hi_, xm768_lo_, xm768_hi_;
    std::vector<float> y768_frac_, x768_frac_, ym768_frac_, xm768_frac_;
    std::vector<int> ynat_lo_, ynat_hi_, xnat_lo_, xnat_hi_, ymnat_lo_, ymnat_hi_, xmnat_lo_, xmnat_hi_;
    std::vector<int> ydnat_lo_, ydnat_hi_, xdnat_lo_, xdnat_hi_;
    std::vector<float> ynat_frac_, xnat_frac_, ymnat_frac_, xmnat_frac_, ydnat_frac_, xdnat_frac_;
};

} // namespace universal_v8
