#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace hexen {
enum class PairPolicy { Off, Auto, Always };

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
} // namespace hexen
