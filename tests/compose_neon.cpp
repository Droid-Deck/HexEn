// Weight-free ARM64 compositor checks. See docs/COMPOSITOR.md for build and usage.
#include <cstdio>
#include <random>
#include "universal_teacher_engine.hpp"
#include "overlay_idle.hpp"

using Engine = universal_teacher::UniversalTeacherEngine;
using Clock = std::chrono::steady_clock;

static void check(bool ok, const char *msg) {
    if (!ok)
        throw std::runtime_error(msg);
}

static void exercise(int w, int h, int gw, int gh, int threads, int runs) {
    auto engine = std::make_unique<Engine>(Engine::CompositorCanvasTag{}, gw, gh);
    engine->configure(w, h);
    returnal_fast::ThreadPool pool(threads);
    const int pitch = w * 4 + (runs ? 0 : 28);
    std::vector<uint8_t> src(size_t(pitch) * h), dst(src.size(), 0xca), ref(dst);
    std::mt19937 rng(4567);
    for (auto &v : src)
        v = uint8_t(rng());
    auto &slot = engine->slot(0);
    for (auto &v : slot.edit_grid)
        v = (int(rng() % 2001) - 1000) / 2000.f;
    for (auto &v : slot.proxy)
        v = (rng() % 1001) / 1000.f;
    for (bool jbu : {false, true}) {
        for (int dx : {0, -5, 7, -gw, gw}) {
            int split = dx == 7 ? w / 2 : 0;
            overlay_extras::OverlayPostView view;
            view.split_mode = 5;
            view.cursor_x = w / 2;
            view.cursor_y = h / 2;
            view.loupe_half = std::min(180, h / 5);
            bool loupe = false;
            auto compose = [&](std::vector<uint8_t> &out) {
                engine->compose_edit(slot.edit_grid, slot.proxy, src.data(), pitch, out.data(), pitch, 255.f,
                                     1.75f, jbu, dx, dx ? -3 : 0, pool, split, loupe ? &view : nullptr);
            };
            if (!runs) {
                engine->set_fast_host_pipeline(false);
                compose(ref);
                engine->set_fast_host_pipeline(true);
                compose(dst);
                check(dst == ref, "fast/legacy mismatch");
                for (int y = 0; y < h; ++y) {
                    for (int x = 0; x < w; ++x)
                        check(dst[y * pitch + x * 4 + 3] == 255, "alpha");
                    for (int i = w * 4; i < pitch; ++i)
                        check(dst[y * pitch + i] == 0xca, "padding");
                }
                // Compare clipped loupe against an independent full-row post pass.
                if (split)
                    continue;
                for (int x : {0, w / 2, w - 1}) {
                    view.cursor_y = x == 0 ? 0 : (x == w - 1 ? h - 1 : h / 2);
                    view.cursor_x = x;
                    auto expected = ref;
                    for (int y = 0; y < h; ++y)
                        view.apply_row_neon(y, w, src.data() + y * pitch, expected.data() + y * pitch, split);
                    loupe = true;
                    std::fill(dst.begin(), dst.end(), 0xca);
                    compose(dst);
                    check(dst == expected, "loupe mismatch");
                }
                continue;
            }
            for (bool clipped : {false, true}) {
                loupe = clipped;
                std::vector<double> ms(runs);
                for (int i = 0; i < 30; ++i)
                    compose(dst);
                ULONG64 start = 0, end = 0;
                check(QueryProcessCycleTime(GetCurrentProcess(), &start), "cycle counter unavailable");
                for (auto &t : ms) {
                    auto t0 = Clock::now();
                    compose(dst);
                    t = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                }
                check(QueryProcessCycleTime(GetCurrentProcess(), &end), "cycle counter unavailable");
                std::sort(ms.begin(), ms.end());
                printf("%dx%d g%d %dt %s%s p50=%.4f p95=%.4f ms Mcycles/frame=%.3f\n", w, h, gw, threads,
                       jbu ? "JBU" : "Surface", loupe ? "-loupe" : "", ms[runs / 2], ms[runs * 95 / 100],
                       (end - start) * 1e-6 / runs);
            }
            break;
        }
    }
}

// Constant edit, perfectly matched guidance. Sweep the fractional part of
// the signed lighting correction across dark and bright 8-bit input levels.
static void ramp() {
    constexpr int w = 256, h = 16;
    Engine engine(Engine::CompositorCanvasTag{}, w, h);
    engine.configure(w, h);
    returnal_fast::ThreadPool pool(1);
    std::vector<uint8_t> src(w * h * 4), dst(src.size());
    auto &s = engine.slot(0);
    for (int i = 0; i < w * h; ++i) {
        for (int k = 0; k < 3; ++k) {
            src[i * 4 + k] = i % 256;
            s.proxy[3 * i + k] = float(i % 256) / 255.f;
        }
    }
    for (bool jbu : {false, true}) {
        int errors = 0, samples = 0;
        for (int step = -511; step <= 511; step += 2) {
            float delta = step / 128.f;
            std::fill(s.edit_grid.begin(), s.edit_grid.end(), delta / 255.f);
            engine.compose_edit(s.edit_grid, s.proxy, src.data(), 4 * w, dst.data(), 4 * w, 255, 1, jbu, 0, 0,
                                pool);
            for (int x = 0; x < w; ++x) {
                int expected = std::clamp(int(std::round(x + delta)), 0, 255);
                errors += dst[4 * x] != expected;
                ++samples;
            }
        }
        printf("%s ramp mismatches %d/%d\n", jbu ? "JBU" : "Surface", errors, samples);
        check(errors == 0, "grayscale ramp rounding regression");
    }
}

// An independent double-precision reference for a gradient with a hard
// edge, small texture variations, and spatially varying signed edits.
static void scene() {
    constexpr int w = 640, h = 360, gw = 80, gh = 45;
    Engine engine(Engine::CompositorCanvasTag{}, gw, gh);
    engine.configure(w, h);
    returnal_fast::ThreadPool pool(2);
    auto &s = engine.slot(0);
    std::vector<uint8_t> src(w * h * 4, 255), dst(src.size());
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int k = 0; k < 3; ++k) {
                int light = 16 + 70 * y / h + 35 * x / w + 15 * k + (x * 2 > y + 370 ? 72 : 0);
                src[(y * w + x) * 4 + 2 - k] = uint8_t(light + (x * 17 + y * 7 + k) % 13);
            }
    engine.downsample_proxy(src.data(), w * 4, s.proxy, pool);
    for (int y = 0; y < gh; ++y)
        for (int x = 0; x < gw; ++x)
            for (int k = 0; k < 3; ++k)
                s.edit_grid[(y * gw + x) * 3 + k] = float(0.085 * std::sin(x * 0.22 + y * 0.11 + k));
    for (bool jbu : {false, true}) {
        engine.compose_edit(s.edit_grid, s.proxy, src.data(), w * 4, dst.data(), w * 4, 255, 1, jbu, 0, 0,
                            pool);
        int errors = 0, worst = 0;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const double gx = std::clamp((x + 0.5) * gw / w - 0.5, 0., double(gw - 1));
                const double gy = std::clamp((y + 0.5) * gh / h - 0.5, 0., double(gh - 1));
                const int i = (y * w + x) * 4;
                double edit[3] = {}, proxy[3] = {}, sum = 0;
                for (int r = 0; r < 2; ++r)
                    for (int c = 0; c < 2; ++c) {
                        const int j =
                            3 * (std::min(int(gy) + r, gh - 1) * gw + std::min(int(gx) + c, gw - 1));
                        double weight = (1 - std::abs(gx - int(gx) - c)) * (1 - std::abs(gy - int(gy) - r));
                        double d2 = 0;
                        for (int k = 0; k < 3; ++k) {
                            proxy[k] += weight * 255 * s.proxy[j + k];
                            double diff = src[i + 2 - k] / 255. - s.proxy[j + k];
                            d2 += diff * diff;
                        }
                        if (jbu)
                            weight /= 1 + 55 * d2;
                        sum += weight;
                        for (int k = 0; k < 3; ++k)
                            edit[k] += weight * 255 * s.edit_grid[j + k];
                    }
                double d = -16.;
                for (int k = 0; k < 3; ++k)
                    d += std::abs(src[i + 2 - k] - proxy[k]);
                d = std::max(0., d);
                const double conf = jbu ? std::min(1., 3.5 * sum) / (sum + 1e-6) : 1. / (1. + 0.0028 * d * d);
                for (int k = 0; k < 3; ++k) {
                    int expected = std::clamp(int(std::round(src[i + 2 - k] + edit[k] * conf)), 0, 255);
                    int diff = std::abs(expected - dst[i + 2 - k]);
                    errors += (diff > 0);
                    worst = std::max(worst, diff);
                }
            }
        printf("%s scene mismatches %d/%d, max %d\n", jbu ? "JBU" : "Surface", errors, w * h * 3, worst);
        check(worst <= 1 && errors < w * h * 3 * 0.012, "scene exceeds reference error budget");
    }
}

static void idle_timing() {
    using overlay_extras::saved_deadline_hz;
    using overlay_extras::next_deadline_hz;
    check(overlay_extras::default_deadline_hz == 60, "default deadline");
    check(saved_deadline_hz(-1) == 60 && saved_deadline_hz(241) == 60 &&
          saved_deadline_hz(0) == 0 && saved_deadline_hz(15) == 15 &&
          saved_deadline_hz(240) == 240, "deadline preference validation");
    check(next_deadline_hz(60) == 72 && next_deadline_hz(240) == 30 &&
          next_deadline_hz(119) == 120, "deadline rate control");
    using overlay_extras::NpuDeadline;
    NpuDeadline guard;
    bool duty = false;
    auto window = [&](double elapsed, double qnn) {
        for (int i = 0; i < NpuDeadline::window; ++i)
            duty = guard.observe(duty, 16.67, elapsed, qnn);
    };
    window(4, 0);
    check(!duty && !guard.samples, "cache hits cannot qualify");
    window(16.1, 13);
    check(!duty, "too little slack for duty cycling");
    window(15, 12.7);
    check(duty && !guard.blocked, "qualify with measured headroom");
    window(15.1, 12.75);
    check(duty, "steady-state duty cycling");
    check(guard.observe(duty, 16.67, 17, 13), "tolerate one outlier");
    duty = guard.observe(duty, 16.67, 17, 13);
    check(!duty && guard.blocked, "late frames restore burst");
    window(10, 7);
    check(!duty, "no repeated voting after fallback");
    guard = {};
    window(14, 11);
    window(14.3, 11.3);
    check(!duty && guard.blocked, "inference slowdown restores burst");
    guard = {};
    window(14, 11);
    window(14.6, 11);
    check(!duty && guard.blocked, "tail slowdown restores burst");

    overlay_extras::NpuIdleTimer t;
    check(!t.ready(0, false) && !t.ready(499, false), "early idle");
    check(t.ready(500, false), "timeout must relax");
    check(!t.ready(510, true), "busy producer");
    check(!t.ready(900, false) && !t.ready(1399, false), "drain must restart timer");
    check(t.remaining_ms(1399) == 1 && t.ready(1400, false), "idle after drain");
    t.reset();
    check(!t.ready(1500, false), "new inference must restart timer");
}

static void npu_reuse_checks() {
    using overlay_extras::preset_poll_us;
    check(preset_poll_us(1000, true, true, true) == 800, "two-pass short 320 default");
    check(preset_poll_us(1000, true, true, false) == 1000, "single or mixed grid");
    check(preset_poll_us(1000, true, false, true) == 1000, "original graph");
    check(preset_poll_us(0, false, true, true) == 0, "explicit polling off");
    check(preset_poll_us(1000, false, true, true) == 1000, "explicit polling time");

    overlay_extras::LastNpuInput key{2, 42};
    std::vector<float> p(320 * 192 * 3, .25f), q(p);
    check(key.matches(2, 42, p, q), "identical input");
    check(!key.matches(1, 42, p, q), "different preset");
    check(!key.matches(2, 43, p, q), "graph output overwritten");
    q.back() = std::nextafter(q.back(), 1.f);
    check(!key.matches(2, 42, p, q), "one changed bit at end");
    q.pop_back();
    check(!key.matches(2, 42, p, q), "shape mismatch");
    check(!overlay_extras::LastNpuInput{}.matches(0, 0, p, p), "cold cache");

    // Include partial NEON groups, saturated pixels and non-exact FP32 sums.
    constexpr int w = 323, h = 29;
    auto engine = std::make_unique<Engine>(Engine::CompositorCanvasTag{}, w, h);
    returnal_fast::ThreadPool pool(3);
    std::mt19937 rng(438);
    std::vector<uint16_t> raw(w * h * 4);
    p.resize(w * h * 3);
    for (auto& u : raw) u = uint16_t(rng() % 6);
    for (auto& x : p) x = float(rng() % 4097) / 4096.f;
    std::vector<float> delta, fused;
    engine->decode_raw_delta_grid_ptr(p.data(), raw.data(), delta, pool);
    engine->decode_raw_delta_grid_ptr<true>(p.data(), raw.data(), fused, pool);
    for (size_t i = 0; i < p.size(); ++i)
        check(fused[i] == std::clamp(p[i] + delta[i], 0.f, 1.f), "pass-2 bridge rounding");
}

static void history_alignment() {
    constexpr int w = 163, h = 96; // includes scalar tail
    auto e = std::make_unique<Engine>(Engine::CompositorCanvasTag{}, w, h);
    returnal_fast::ThreadPool pool(3);
    std::vector<uint16_t> input(w * h * 4, uint16_t(e->out_zp()));
    std::vector<float> prev(w * h * 3), cur(prev), edit(prev), result(prev), baseline(prev);
    std::mt19937 rng(735);
    for (size_t i = 0; i < prev.size(); ++i) {
        prev[i] = 0.1f + (rng() % 800) * 0.001f;
        edit[i] = 0.01f + (rng() % 80) * 0.001f;
    }
    auto decode = [&](bool enabled, bool use, std::vector<float>& out) {
        e->set_temporal_reprojection(enabled);
        e->debug_decode_pure_u16_neon(input.data(), cur.data(), cur.data(), prev.data(),
                                      edit.data(), out.data(), use, 0.30f, pool);
    };
    for (int direction : {-1, 1}) {
        const int dx = 4 * direction, dy = -2 * direction;
        std::fill(cur.begin(), cur.end(), 0.f);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                if (x-dx >= 0 && x-dx < w && y-dy >= 0 && y-dy < h)
                    std::copy_n(&prev[((y-dy)*w+x-dx)*3], 3, &cur[(y*w+x)*3]);
        cur[(45*w+65)*3] = 1.f; // occlusion rejects entire RGB history
        decode(true, true, result);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                for (int k = 0; k < 3; ++k) {
                    // Vector groups that straddle the border use only the new prediction.
                    const int last = x < (w/8)*8 ? (x/4)*4+3 : x;
                    const bool match = x-dx >= 0 && last-dx < w && y-dy >= 0 && y-dy < h
                        && !(x == 65 && y == 45);
                    const float want = match ? 0.85f * edit[((y-dy)*w+x-dx)*3+k] : 0.f;
                    check(std::fabs(result[(y*w+x)*3+k] - want) < 1e-6f, "shifted history or border");
                }
        decode(true, false, result);
        for (float x : result) check(x == 0.f, "history reset");
    }
    cur = prev;
    decode(false, true, baseline);
    decode(true, true, result);
    check(result == baseline, "stationary history changed");
    for (float& x : cur) x = (rng() % 1000) * 0.001f;
    cur[0] = prev[0]; cur[1] = prev[1]; cur[2] = prev[2];
    decode(true, true, result);
    for (float x : result) check(x == 0.f, "history survived a hard cut");
}

int main(int argc, char **argv) {
    try {
        history_alignment();
        idle_timing();
        npu_reuse_checks();
        ramp();
        scene();
        exercise(357, 201, 64, 48, 4, 0);
        exercise(640, 360, 80, 45, 8, 0);
        exercise(201, 357, 48, 64, 4, 0);
        exercise(157, 131, 96, 64, 1, 0);
        exercise(47, 27, 80, 48, 3, 0);
        exercise(3, 17, 16, 16, 2, 0);
        if (argc > 1) {
            int runs = std::max(1, atoi(argv[1])), threads = argc > 2 ? std::max(1, atoi(argv[2])) : 8;
            exercise(2880, 1800, 384, 224, threads, runs);
            exercise(1920, 1080, 640, 360, threads, runs);
        }
    } catch (const std::exception &e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
