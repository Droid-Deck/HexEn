#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

// Only the sustained replay uses this probe. Compare the composed display
// against the reference for the *current* source, including rejected edits.
// The first difference of the signed residual measures frame-change error.
namespace pipeline {
struct Quality {
    static constexpr int width=2880, height=1800, stride=20;
    static constexpr int samples=width/stride * (height/stride) * 3;
    std::vector<uint8_t> reference;
    std::vector<int16_t> previous;
    uint64_t count=0, center=0, rim=0, change=0, centers=0, edges=0;

    void init(std::vector<uint8_t> pixels, size_t frames) {
        if (!frames || pixels.size()!=frames*samples)
            throw std::runtime_error("Replay reference does not match input count");
        reference=std::move(pixels);
        previous.resize(samples);
    }
    void measure(const uint8_t* frame, size_t index) {
        if (reference.empty()) return;
        const auto* target=reference.data()+(index%(reference.size()/samples))*samples;
        int i=0;
        for (int y=stride/2;y<height;y+=stride) {
            for (int x=stride/2;x<width;x+=stride) {
                const bool inner=x>=width/5 && x<4*width/5 && y>=height/5 && y<4*height/5;
                const bool edge=x<width/10 || x>=9*width/10 || y<height/10 || y>=9*height/10;
                const auto* rgb=frame+4*(y*width+x);
                for(int c=0;c<3;++c,++i) {
                    int diff=int(rgb[c])-target[i];
                    if (inner) { center+=std::abs(diff); ++centers; }
                    if (edge) { rim+=std::abs(diff); ++edges; }
                    if (count) change+=std::abs(diff-previous[i]);
                    previous[i]=int16_t(diff);
                }
            }
        }
        ++count;
    }
};
} // namespace pipeline
