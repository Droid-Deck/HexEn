// CPU-only arithmetic control for signed graph research. No DSP code.
#include <arm_neon.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
struct Window {
    uint16_t prob[64][64];
    uint16_t value[64][4];
};
using Product = std::array<uint32_t, 64 * 4>;

// Rows must sum to 65535. Even 65535 * 65535 fits an unsigned 32-bit
// accumulator. Subtract the value zero point times row mass in int64.
template<int group>
void packed(const Window* input, size_t count, Product* result) {
    for (size_t i = 0; i < count; i += group) {
        const size_t live = std::min<size_t>(group, count - i);
        for (int row = 0; row < 64; ++row) {
            uint32x4_t acc[group]{};
            for (int k = 0; k < 64; ++k) {
                for (size_t j = 0; j < live; ++j) {
                    auto &w = input[i+j];
                    acc[j] = vmlal_n_u16(acc[j], vld1_u16(w.value[k]), w.prob[row][k]);
                }
            }
            for (size_t j = 0; j < live; ++j)
                vst1q_u32(result[i+j].data() + row*4, acc[j]);
        }
    }
}

template<int group>
void test(const std::vector<Window>& input) {
    std::vector<Product> result(input.size()), changed(input.size());
    packed<group>(input.data(), input.size(), result.data());
    for (size_t i=0; i<input.size(); ++i) {
        auto &w=input[i];
        for (int r=0; r<64; ++r) for (int c=0; c<4; ++c) {
            int64_t ref=0;
            for (int k=0; k<64; ++k)
                ref += int64_t(w.prob[r][k]) * (int(w.value[k][c])-32768);
            if (ref != int64_t(result[i][r*4+c])-32768LL*65535)
                throw std::runtime_error("Bad zero-point compensation");
        }
        for (bool value : {false,true}) {
            auto copy=input;
            for (int k=0; k<64; ++k) {
                if (value) copy[i].value[k][2] ^= 0x8000;
                else {
                    std::fill_n(copy[i].prob[k],64,0);
                    copy[i].prob[k][(k+1)%64]=65535;
                }
            }
            packed<group>(copy.data(), copy.size(), changed.data());
            for (size_t j=0; j<input.size(); ++j)
                if ((changed[j]==result[j]) != (j!=i))
                    throw std::runtime_error("Window isolation");
        }
    }
    auto start=std::chrono::steady_clock::now();
    volatile uint32_t checksum=0;
    for (int r=0; r<100; ++r) {
        packed<group>(input.data(), input.size(), result.data());
        checksum=result[r%input.size()][r%256];
    }
    auto dt=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start);
    std::printf("group=%d windows=%zu cpu_us=%.3f check=%u\n",group,input.size(),dt.count()/100,checksum);
}
}

int main() {
    std::mt19937 rng(3108);
    std::vector<Window> inputs(17);
    for (auto &w:inputs) for (int r=0;r<64;++r) {
        unsigned left=65535;
        for (int k=0;k<63;++k) {
            unsigned p=k<4 ? 0 : rng() % (1+std::min(2100u,left));
            w.prob[r][k]=uint16_t(p);
            left-=p;
        }
        w.prob[r][63]=uint16_t(left);
        for (auto &v:w.value[r]) v=r<4 ? 32768 : uint16_t(rng());
    }
    inputs[2]=inputs[1];
    test<1>(inputs);
    test<2>(inputs);
    test<4>(inputs);
    test<8>(inputs);
}
