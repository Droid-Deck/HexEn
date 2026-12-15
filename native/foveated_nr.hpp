#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace foveated {

// One atomic snapshot per frame. The two inspection flags are session-only.
struct Settings {
    bool enabled = false;
    uint8_t width = 60, height = 60;
    int8_t x = 0, y = 0;
    bool preview = false, outline = false;
    uint8_t reserved = 0;

    static int limit(int size) { return (100 - size) / 2 - 2; }
    void normalize() {
        width = std::clamp<int>(width, 20, 75);
        height = std::clamp<int>(height, 20, 75);
        x = std::clamp<int>(x, -limit(width), limit(width));
        y = std::clamp<int>(y, -limit(height), limit(height));
    }
    bool same_geometry(const Settings& b) const {
        return enabled == b.enabled && (!enabled ||
            (width == b.width && height == b.height && x == b.x && y == b.y));
    }
    bool operator==(const Settings& b) const {
        return same_geometry(b) && preview == b.preview && outline == b.outline;
    }
};
static_assert(sizeof(Settings)==8);

// Fixed-center peripheral compression, inspired by Yuri Grib's Optimizer FPS
// for DLSS5 and Wilsjo2's OptiScaler integration. All coordinates are texel edges.
// Each shoulder maps distance d to d/(1+k*d), with unit slope at the join.
// The inverse just reverses the sign of k. Only table construction uses doubles.
struct Axis {
    int reference = 0, work = 0;
    double left = 0, right = 0, translation = 0, kl = 0, kr = 0;

    bool build(int ref, int available, int percent, int offset) {
        reference = ref;
        work = std::min(available, ref);
        const double center = ref * (0.5 + offset * 0.01);
        left = center - ref * percent * 0.005;
        right = center + ref * percent * 0.005;
        const double outside = left + ref - right;
        if (left < 1 || ref-right < 1 || work-(right-left) < 2) return false;
        // Split the removed samples in proportion to the two margins. Keeping
        // the translation integral preserves the large grid's central phase.
        translation = -std::round((ref-work) * left / outside);
        const double a = left+translation, b = work-right-translation;
        if (a < 1 || b < 1) return false;
        kl = 1/a - 1/left;
        kr = 1/b - 1/(ref-right);
        return true;
    }
    double transform(double x, bool inverse) const {
        if (inverse) x -= translation;
        const double edge = std::clamp(x, left, right), d = x-edge;
        const double k = d < 0 ? kl : kr;
        return edge + d/(1 + (inverse ? -k : k)*std::abs(d)) + (inverse ? 0 : translation);
    }
    void tables(int n, int off, int grid, std::vector<int>& a, std::vector<int>& b,
                std::vector<int>& lo, std::vector<int>& hi, std::vector<float>& frac) const {
        auto sample = [&](double t) {
            return std::clamp(int(transform(t,true)*n/reference),0,n-1);
        };
        for (int i=0; i<work; ++i) {
            a[i]=sample(i+.25);
            b[i]=sample(i+.75);
        }
        for (int i=0; i<n; ++i) {
            const float g=std::clamp(float(off+transform((i+.5)*reference/n,false)-.5),0.f,float(grid-1));
            lo[i]=int(g);
            hi[i]=std::min(grid-1,lo[i]+1);
            frac[i]=g-lo[i];
        }
    }
};

struct Layout {
    Axis x,y;
    bool build(int w,int h,int rw,int rh,int gw,int gh,Settings s) {
        if (w<16 || h<16 || gw<16 || gh<16 || gw>=rw || gh>=rh ||
            gw*5<rw*4 || gh*5<rh*4) return false;
        s.normalize();
        const int fw=std::min(rw,int(std::lround(double(w)*rh/h)));
        const int fh=std::min(rh,int(std::lround(double(h)*rw/w)));
        return x.build(fw,gw,s.width,s.x) && y.build(fh,gh,s.height,s.y);
    }
};

// The selected preset remains the reference. Never cascade down a sparse ladder.
template<class Presets, class Engines>
int resolve(const Presets& presets,const Engines& engines,int selected,bool sync,int passes,
            int w,int h,Settings s,Layout& layout) {
    if (!s.enabled || !sync || passes!=1 || selected<0 || selected>=int(presets.size())) return -1;
    const auto& ref=presets[selected];
    if (ref.is_tile_ref || ref.is_2x) return -1;
    const auto& large=*engines[ref.pass1_idx];
    int best=-1, area=0;
    for (int i=0;i<int(presets.size());++i) {
        const auto& p=presets[i];
        if (p.is_tile_ref || p.is_2x) continue;
        const auto& small=*engines[p.pass1_idx];
        const int gw=small.grid_w(), gh=small.grid_h();
        if (gw<large.grid_w() && gh<large.grid_h() && gw*gh>area) {
            best=i;
            area=gw*gh;
        }
    }
    if (best<0) return -1;
    const auto& small=*engines[presets[best].pass1_idx];
    return layout.build(w,h,large.grid_w(),large.grid_h(),small.grid_w(),small.grid_h(),s) ? best : -1;
}

} // namespace foveated
