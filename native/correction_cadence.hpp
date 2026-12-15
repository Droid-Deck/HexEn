#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace hexen {
enum class PairPolicy { Off, Auto, Always };

// Window capture timing. Whole-display and duplication paths use system pacing.
constexpr bool fast_capture(int policy,bool sync,bool monitor,bool duplication) {
    return !monitor && !duplication && (policy==2 || ((policy==1 || policy==3 || policy==4) && !sync));
}

// Existing saved values 0..2 select System, Async only and Always.
constexpr bool adaptive_window(int policy) { return policy==3 || policy==4; }
constexpr bool conserve_power(int policy,int ac) {
    return policy==4 || (policy==3 && ac==0); // Unknown power keeps full rate.
}

// Count actual arrivals, never redraws or synthesized frames. Changing the WGC
// minimum in place keeps the window, effect history and last good frame alive.
// The exit threshold must be below the reduced rate to prevent oscillation.
struct WindowPacing {
    double start=0, last=0;
    int frames=0, high=0;
    bool limited=false;
    bool observe(double now,bool save) {
        if (!save || !last || now<=last || now-last>150) {
            start=last=now;
            frames=high=0;
            return limited=false;
        }
        last=now;
        ++frames;
        const double elapsed=now-start;
        if (elapsed<750) return limited;
        const double hz=1000.*frames/elapsed;
        start=now;
        frames=0;
        if (limited) {
            if (hz<45) limited=false;
        } else {
            high=hz>=90 ? high+1 : 0;
            if (high>=2) {
                limited=true;
                high=0;
            }
        }
        return limited;
    }
};

// Count recent scene mismatches on the display side. A single rejected frame
// shouldn't reduce inference throughput during a smooth pan.
struct RejectionHistory {
    int score = 0;
    bool active = false;
    bool observe(bool accepted) {
        score = std::clamp(score + (accepted ? -1 : 2), 0, 12);
        if (score >= 6) active = true;
        if (!score) active = false;
        return active;
    }
};

// Producer-only prediction. A two-pass correction finishing shortly before the
// next input can use that input without missing its next display opportunity.
struct CorrectionCadence {
    double period = 0, capture = 0, work = 0;
    uint64_t seq = 0;
    int preset = -1;
    unsigned stable = 0, cooldown = 0;

    void submitted(uint64_t next, double stamp, int index) {
        const double dt = next > seq ? (stamp - capture) / double(next - seq) : 0;
        if (index != preset || !seq || next <= seq || next - seq > 3 ||
            dt < 8 || dt > 25 || (period && std::abs(dt - period) > 1.5)) {
            period = 0;
            stable = 0;
        } else {
            period = period ? period * 0.75 + dt * 0.25 : dt;
            stable = std::min(4u, stable + 1);
        }
        capture = stamp;
        seq = next;
        preset = index;
        if (cooldown) --cooldown;
    }

    double wait_ms(uint64_t pending, double stamp, int index, double now) const {
        if (cooldown || stable < 3 || index != preset || pending != seq + 1 ||
            work < 1.68 * period || work > 1.98 * period ||
            std::abs(stamp - capture - period) > 1.5 || now < stamp)
            return 0;
        const double left = stamp + period - now;
        if (left < -0.5 || left > std::min(5.0, period * 0.32)) return 0;
        return std::min(5.5, left + 0.85);
    }
};

// Display thread only. Estimate the period from real captures. A diagnostic
// redraw or an additional presentation is never a new input sample.
struct SlowCapture {
    double last=0, period=0;
    void capture(double now) {
        const double dt=now-last;
        if (!last || dt<=0 || dt>100) period=0;
        else period=period ? .75*period+.25*dt : dt;
        last=now;
    }

    // Allow one check 25 ms after the original source dispatch. Capture
    // notifications can interrupt this timer at any point.
    int remaining(double now) const {
        if (period<24 || now<last || now-last>=25) return 0;
        return int(std::ceil(25-(now-last)));
    }
};
} // namespace hexen
