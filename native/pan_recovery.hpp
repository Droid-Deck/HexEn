#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string_view>

namespace pan {
// Replay-only policies. Separate matching from strength so both can be
// compared on the same source. Producer history never sees this mode.
enum class Mode { Off, Legacy, Scaled, Blend, Combined, Guarded };
inline const char* name(Mode m) {
    switch(m) {
        case Mode::Legacy: return "legacy";
        case Mode::Scaled: return "scaled";
        case Mode::Blend: return "blend";
        case Mode::Combined: return "combined";
        case Mode::Guarded: return "guarded";
        default: return "off";
    }
}
inline Mode parse(std::string_view s) {
    for (auto mode:{Mode::Off,Mode::Legacy,Mode::Scaled,Mode::Blend,Mode::Combined,Mode::Guarded})
        if (s==name(mode)) return mode;
    throw std::invalid_argument("Unknown pan policy");
}
struct Match {
    int x=0, y=0;
    float weight=0;
};
struct Geometry { int rx,ry,step_x,step_y; };
inline Geometry geometry(int w,int h,bool scaled) {
    // One screen-space search envelope across grids. Independent axis
    // scaling accounts for vertical padding and non-square proxy cells.
    if (!scaled) return {8,6,7,7};
    return {std::clamp((w+32)/64,2,24),std::clamp((h+24)/48,2,16),
            std::clamp((7*w+256)/512,3,14),std::clamp((7*h+144)/288,3,14)};
}
inline float confidence(float residual,float bound,int support,bool guarded=false) {
    if (!(residual>=0 && residual<bound) || support<3) return 0;
    // Guarded keeps strong matches intact and fades only the last quarter
    // of the error budget. Cubic smoothstep has flat endpoints.
    const float t=std::clamp((1.f-residual/bound)*(guarded?4.f:1.6f),0.f,1.f);
    return t*t*(3.f-2.f*t)*(support==4 ? 1.f : guarded?.90f:.75f);
}

// Called only after the normal shift estimator rejects a Local motion edit.
// Validate the proposed displacement with the existing image-wide SAD and
// separate samples in at least three quadrants. Never fade in a failed match.
template<class Verify>
Match search(Mode mode,int w,int h,const float* ref,const float* cur,float original,Verify verify) {
    if (mode==Mode::Off || w<128 || h<96 || !(original>=.20f) || !std::isfinite(original)) return {};
    const bool scaled=mode==Mode::Scaled || mode==Mode::Combined || mode==Mode::Guarded;
    const bool blend=mode==Mode::Blend || mode==Mode::Combined || mode==Mode::Guarded;
    const auto g=geometry(w,h,scaled);
    const float bound=std::min(.18f,original*.50f);
    auto error=[&](int x,int y,int dx,int dy) {
        const int i=(y*w+x)*3, j=i-3*(dy*w+dx);
        return std::abs(ref[j]-cur[i])+std::abs(ref[j+1]-cur[i+1])+std::abs(ref[j+2]-cur[i+2]);
    };
    float winner=bound*48.f;
    int sx=0, sy=0;
    for(int y=-g.ry;y<=g.ry;++y) for(int x=-g.rx;x<=g.rx;++x) {
        if (!x && !y) continue;
        float cost=0;
        for(int k=0;k<48 && cost<winner;++k) {
            const int px=w*(2*(k%8)+3)/20, py=h*(2*(k/8)+3)/16;
            const float diff=error(px,py,x,y);
            // Limit the influence of a foreground occluder on the shortlist
            // only. Neither independent verification below clips outliers.
            cost+=scaled ? std::min(diff,2.f*bound) : diff;
        }
        if(cost<winner) { winner=cost; sx=x; sy=y; }
    }
    if(!sx && !sy) return {};
    const float residual=verify(sx,sy,bound);
    if(!(residual<bound)) return {};
    int supported=0;
    for(int q=0;q<4;++q) {
        float zero=0, shifted=0;
        int n=0;
        for(int y=h*(1+2*(q/2))/6+g.step_y/2;y<h*(3+2*(q/2))/6;y+=g.step_y)
            for(int x=w*(1+2*(q%2))/6+g.step_x/2;x<w*(3+2*(q%2))/6;x+=g.step_x) {
                zero+=error(x,y,0,0);
                shifted+=error(x,y,sx,sy);
                ++n;
            }
        if(zero>.06f*n && shifted<std::min(.16f*n,zero*.55f)) ++supported;
    }
    if (supported<3) return {};
    return {sx,sy,blend ? confidence(residual,bound,supported,mode==Mode::Guarded) : 1.f};
}
} // namespace pan
