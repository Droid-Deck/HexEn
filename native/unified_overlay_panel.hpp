#pragma once

// Sleek Interactive Real-Time 1x & 2x Ladder + Model Family Switcher Control Panel for Universal Hexagon Overlay.
// Features:
//   - Toggle Show/Hide anytime via Insert or Ctrl+Alt+M (WDA_EXCLUDEFROMCAPTURE so DLSS 5 never captures it!)
//   - Draggable dark-translucent topmost bar (WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_LAYERED)
//   - Header model picker (Preset B <-> Preset A <-> User Bundles <-> Student V8, or Ctrl+Alt+F5)
//   - Live clickable 1x Ladder (320 / 384 / 448 / 512 / 640) & 2x Ladder (320 / 320>384 / 384 / 384>512 / 512 / 384>640 / 512>640)
//   - Live Split-Screen A/B Wipe (OFF / 50% / 25% / 75%, or Ctrl+Alt+C) + ON/Bypass, SYNC/ASYNC, Fast/JBU, Strength & Boost controls
//   - Zero external UI dependencies (pure double-buffered Win32 GDI)

#include <windows.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <functional>
#include <mutex>
#include <string>
#include <vector>
#include "overlay_idle.hpp"
#include "foveated_nr.hpp"
#include "overlay_post_view.hpp"
#include "overlay_tray.hpp"
#include "panel_strips.hpp"

namespace unified_panel {

struct LadderPreset {
    std::string id;
    std::string label;
    std::string short_label;
    std::string res_label;
    bool is_2x = false;
    int pass1_idx = 0;
    int pass2_idx = -1;
    double gop = 0.0;
    // Optional Global-Anchored Overlapped-Tile 4K Reference descriptor
    bool is_tile_ref = false;
    int ref_w = 0;
    int ref_h = 0;
    int global_idx = -1;
    int tile_idx = -1;
    float tile_overlap = 0.25f;
    int hf_radius = 48;
    foveated::Grid grid{};
};

struct ModelFamilyTab {
    std::string id;
    std::string short_label;
};

struct PanelTelemetry {
    int foveated_preset = -1;
    std::string pair_grids,pair_center;
    overlay_extras::DeadlineState deadline_state = overlay_extras::DeadlineState::Burst;
    double fps = 0.0, fresh_hz=0.0, suppressed_pct=0.0;
    double npu_ms = 0.0;
    double total_ms = 0.0;
    int width = 0;
    int height = 0;
    bool is_dxgi = false;
    bool zero_copy_ion = false;
    bool family_switching = false;
    bool capture_denied = false;
    std::string capture_status, capture_detail, capture_target, capture_error;
    int capture_mode = 0, wgc_policy = 1;
    unsigned shortcut_failures = 0;
    std::string model_title;
    std::string header_title;
    double npu_hz = 0.0;
    double active_tops = 0.0;
    double sustained_tops = 0.0;
    int hwinfo_sources = 0;
    std::string protected_center;
    double npu_watts = -1.0;
    double soc_watts = -1.0;
    int ac = -1, battery = -1;
    std::string current_app_exe;
    bool current_app_pinned = false;
    std::string toast_text;
};

// The ticker is persistent. Opening the panel chooses preview or full screen.
constexpr int startup_folds(int saved,bool full=false) { return (saved&2) | int(full); }

// Prefer the selected pair, then a pair ending on the selected graph.
// At a missing rung (e.g. 448) prefer the nearest smaller result on a tie.
inline int lens_preset(const std::vector<LadderPreset>& presets,int selected) {
    const auto& requested=presets[selected];
    if(requested.is_2x && requested.pass2_idx>=0 && !requested.is_tile_ref) return selected;
    int best=selected,score=INT_MAX;
    for(int i=0;i<int(presets.size());++i) {
        const auto& p=presets[i];
        if(!p.is_2x || p.pass2_idx<0 || p.is_tile_ref) continue;
        int width=p.grid.w;
        for(const auto& graph:presets) if(graph.pass1_idx==p.pass2_idx) { width=graph.grid.w; break; }
        const int delta=width-requested.grid.w;
        const int cost=4*std::abs(delta)+2*(delta>0)+(p.pass1_idx!=p.pass2_idx);
        if(cost<score) { best=i; score=cost; }
    }
    return best;
}

struct PanelHooks {
    LensFeed* lens_feed=nullptr;
    int folded_strips=startup_folds(0);
    std::function<void(int)> save_folds;
    std::function<bool()> get_enabled;
    std::function<void(bool)> set_enabled;
    std::function<bool()> get_sync;
    std::function<void(bool)> set_sync;
    std::function<int()> get_deadline;
    std::function<void(int)> set_deadline;
    std::function<bool()> get_native;
    std::function<void(bool)> set_native;
    std::function<int()> get_strength;
    std::function<void(int)> set_strength;
    std::function<float()> get_boost;
    std::function<void()> cycle_boost;
    std::function<int()> get_split;
    std::function<void()> cycle_split;
    std::function<int()> get_family;
    std::function<void(int)> set_family;
    std::function<int()> get_preset;
    std::function<void(int)> set_preset;
    std::function<void(int, int)> on_move;
    std::function<void()> on_hide;
    std::function<PanelTelemetry()> get_telemetry;
    std::function<bool()> get_mini;
    std::function<void(bool)> set_mini;
    std::function<void(bool)> set_compact;
    std::function<void(HexEnTray::Action)> capture;
    std::function<void(int)> set_wgc_policy;
    std::function<overlay_extras::ImageTuning()> get_image;
    std::function<void(overlay_extras::ImageTuning)> set_image;
    std::function<foveated::Settings()> get_foveation;
    std::function<void(foveated::Settings)> set_foveation;
    std::function<void(int)> preview_strength;
    std::function<void()> save_settings;
    std::function<bool()> get_auto_preset;
    std::function<bool()> calibrated;
    std::function<void(bool)> set_auto_preset;
    std::function<bool()> get_local_motion;
    std::function<void(bool)> set_local_motion;
    std::function<bool()> get_hud_guard;
    std::function<void(bool)> set_hud_guard;
    std::function<int()> get_xray;
    std::function<void()> cycle_xray;
    std::function<void()> trigger_snapshot;
    std::function<void()> toggle_pin_app;
    std::function<void()> on_visible_tick;
};

class OverlayControlPanel {
public:
    OverlayControlPanel() = default;
    ~OverlayControlPanel() { destroy(); }

    void create(HINSTANCE inst, const std::vector<LadderPreset>& presets,
                const std::vector<ModelFamilyTab>& families, PanelHooks hooks,
                bool show_initially, int init_x = 24, int init_y = 24,
                HWND owner_hwnd = nullptr, bool stop_timer_when_hidden = true,
                bool start_mini = false, bool start_compact = false) {
        presets_ = presets;
        page_=BtnKind::Presets;
        families_ = families;
        hooks_ = std::move(hooks);
        folded_=hooks_.folded_strips&3;
        stop_timer_when_hidden_ = stop_timer_when_hidden;
        mini_mode_ = start_mini;
        compact_ = start_compact;
        layout_buttons();

        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.lpfnWndProc = &OverlayControlPanel::wnd_proc;
        wc.hInstance = inst;
        wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        wc.lpszClassName = L"DLSS5HexagonUnifiedControlPanel";
        RegisterClassExW(&wc);

        const DWORD ex = WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_LAYERED | WS_EX_NOACTIVATE;
        hwnd_ = CreateWindowExW(
            ex, wc.lpszClassName, L"HexEn Control Panel",
            WS_POPUP, init_x, init_y, panel_w_, panel_h_,
            owner_hwnd, nullptr, inst, this);
        if (!hwnd_) return;

        SetLayeredWindowAttributes(hwnd_, 0, 255, LWA_ALPHA);
        // Critical: exclude control panel from WGC/DXGI capture so DLSS 5 never processes it!
        SetWindowDisplayAffinity(hwnd_, WDA_EXCLUDEFROMCAPTURE);

        font_title_ = CreateFontW(-14, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE,
                                  DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                  CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Segoe UI");
        font_body_  = CreateFontW(-12, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                                  DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                  CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Segoe UI");
        font_bold_  = CreateFontW(-12, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE,
                                  DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                  CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Segoe UI");
        font_display_ = CreateFontW(-13,0,0,0,FW_BOLD,FALSE,FALSE,FALSE,DEFAULT_CHARSET,
                                   OUT_DEFAULT_PRECIS,CLIP_DEFAULT_PRECIS,CLEARTYPE_QUALITY,
                                   FIXED_PITCH|FF_MODERN,L"Consolas");
        font_small_ = CreateFontW(-11, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                                  DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                  CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Segoe UI");

        lens_.create(hwnd_,true,hooks_.lens_feed,font_bold_);
        marquee_.create(hwnd_,false,nullptr,font_display_);
        if (!stop_timer_when_hidden_ || show_initially) {
            SetTimer(hwnd_, kRefreshTimerId, 250, nullptr);
            timer_active_ = true;
        } else {
            timer_active_ = false;
        }
        reflow();
        if (show_initially) {
            show(true);
        }
    }

    void destroy() {
        lens_.destroy();
        marquee_.destroy();
        if (hwnd_) {
            if (timer_active_) {
                KillTimer(hwnd_, kRefreshTimerId);
                timer_active_ = false;
            }
            DestroyWindow(hwnd_);
            hwnd_ = nullptr;
        }
        if(font_display_) { DeleteObject(font_display_); font_display_=nullptr; }
        if (font_title_) { DeleteObject(font_title_); font_title_ = nullptr; }
        if (font_body_)  { DeleteObject(font_body_);  font_body_ = nullptr; }
        if (font_bold_)  { DeleteObject(font_bold_);  font_bold_ = nullptr; }
        if (font_small_) { DeleteObject(font_small_); font_small_ = nullptr; }
    }

    void show(bool vis) {
        if (!hwnd_) return;
        if (vis && !visible_) {
            folded_=startup_folds(folded_,hooks_.get_enabled && hooks_.get_enabled());
            lens_.scale=1;
            lens_.set_docked(true);
            reflow();
        }
        if (!vis) finish_drag();
        visible_ = vis;
        if(!vis) sync_strips();
        if (vis) {
            if (stop_timer_when_hidden_ && !timer_active_) {
                SetTimer(hwnd_, kRefreshTimerId, 250, nullptr);
                timer_active_ = true;
            }
            visible_tick_div_ = 1;
            sync_strips();
            if (shows_power() && hooks_.on_visible_tick) hooks_.on_visible_tick();
            last_paint_sig_.clear();
            SetWindowPos(hwnd_, HWND_TOPMOST, 0, 0, 0, 0,
                         SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW);
            SetWindowDisplayAffinity(hwnd_, WDA_EXCLUDEFROMCAPTURE);
            InvalidateRect(hwnd_, nullptr, FALSE);
        } else {
            if (stop_timer_when_hidden_ && timer_active_) {
                KillTimer(hwnd_, kRefreshTimerId);
                timer_active_ = false;
            }
            ShowWindow(hwnd_, SW_HIDE);
        }
    }

    void fold_for_effect() {
        if(folded_&1) return;
        folded_|=1;
        if(visible_) reflow();
    }
    void toggle() { show(!visible_); }
    bool is_visible() const { return visible_; }
    bool is_mini_mode() const { return mini_mode_; }
    bool is_compact() const { return compact_; }
    void toggle_compact() {
        compact_ = !compact_;
        reflow();
        if (hooks_.set_compact) hooks_.set_compact(compact_);
    }
    void cancel_drag() {
        if (drag_ < 0) return;
        drag_ = -1;
        if (GetCapture() == hwnd_) ReleaseCapture();
    }
    bool find_button(const std::string& text, RECT& rect) const {
        for (const auto& b : buttons_) if (b.text == text) { rect=b.rc; return true; }
        return false;
    }
    int panel_width() const { return panel_w_; }
    int panel_height() const { return panel_h_; }
    void set_mini_mode(bool m) {
        if (mini_mode_ == m) return;
        mini_mode_ = m;
        reflow();
    }
    bool is_timer_active() const { return timer_active_; }
    uint64_t refresh_timer_ticks() const { return refresh_timer_ticks_.load(std::memory_order_relaxed); }
    void reset_refresh_timer_ticks() { refresh_timer_ticks_.store(0, std::memory_order_relaxed); }
    HWND hwnd() const { return hwnd_; }
    void repaint() { if (hwnd_ && visible_) InvalidateRect(hwnd_, nullptr, FALSE); }

    bool find_sync_checkbox_rect(RECT& out) const {
        for (const auto& b : buttons_) {
            if (b.kind == BtnKind::ToggleSync) {
                out = b.rc;
                return true;
            }
        }
        return false;
    }

    bool find_motion_rect(RECT& out, bool tools) const {
        for (const auto& b : buttons_) {
            if (b.kind == (tools ? BtnKind::Tools : BtnKind::ToggleLocalMotion)) {
                out = b.rc;
                return true;
            }
        }
        return false;
    }

    bool find_deadline_rect(RECT& out, bool rate) const {
        for (const auto& b : buttons_) {
            if (b.kind == (rate ? BtnKind::DeadlineRate : BtnKind::ToggleDeadline)) {
                out = b.rc;
                return true;
            }
        }
        return false;
    }

    std::string debug_paint_signature() const { return build_paint_signature(); }

    void update_presets(const std::vector<LadderPreset>& presets) {
        presets_ = presets;
        reflow();
    }

private:
#ifdef HEXEN_PANEL_TESTS
    friend struct PanelProbe;
#endif
    bool compact_ = false;
    foveated::Settings pending_focus_{};
    int capture_width_=0,capture_height_=0;
    int drag_ = -1;
    overlay_extras::ImageTuning stored_image_{};
    bool have_stored_image_ = false;
    PanelStrip lens_,marquee_;
    int folded_=0;
    void toggle_strip(int bit,bool cycle=false) {
        if(bit!=1 && bit!=2) return;
        if(bit==1 && (folded_&1) && hooks_.get_enabled && hooks_.get_enabled()) {
            if(!hooks_.set_enabled) return;
            hooks_.set_enabled(false);
        }
        if(bit==1 && cycle && !(folded_&1) && lens_.scale==1) {
            lens_.scale=3;
            reflow();
            return;
        }
        folded_^=bit;
        if(bit==1) {
            lens_.scale=1;
            if(folded_&1) lens_.set_docked(true);
        }
        reflow();
        if(hooks_.save_folds) hooks_.save_folds(folded_);
    }
    bool shows_power() const {
        return mini_mode_ || marquee_.shown() || (!compact_ && page_==BtnKind::Tools);
    }
    void update_strips() {
        if (!marquee_.shown() && !lens_.shown()) return;
        auto tel=hooks_.get_telemetry ? hooks_.get_telemetry() : PanelTelemetry{};
        const bool on=hooks_.get_enabled && hooks_.get_enabled();
        lens_.update(tel,on);
        marquee_.update(tel,on,!on && lens_.shown());
    }
    void sync_strips() {
        const bool use=visible_ && !mini_mode_;
        MONITORINFO mi{sizeof(mi)};
        const bool have_area=GetMonitorInfoW(MonitorFromWindow(hwnd_,MONITOR_DEFAULTTONEAREST),&mi);
        const auto space=have_area ? mi.rcWork.bottom-mi.rcWork.top-panel_h_ : 1000L;
        const int tail=folded_&2 ? 0 : PanelStrip::tape_h;
        lens_.headroom=int(space)-tail;
        const bool room=!lens_.docked || LensShape::fit(panel_w_,lens_.scale,
            have_area?int(mi.rcWork.right-mi.rcWork.left):4096,lens_.headroom).cy>0;
        lens_.show(use && !(folded_&1) && room);
        marquee_.show(use && !(folded_&2) && space>=tail);
        if(use) {
            lens_.place();
            marquee_.place();
            update_strips();
        }
    }
    void fit_panel(RECT& r) const {
        MONITORINFO mi{sizeof(mi)};
        if (!GetMonitorInfoW(MonitorFromRect(&r,MONITOR_DEFAULTTONEAREST),&mi)) return;
        const RECT& area=mi.rcWork;
        int tail=mini_mode_ || (folded_&2) ? 0 : PanelStrip::tape_h;
        const SIZE glass=mini_mode_ || (folded_&1) || !lens_.docked ? SIZE{} :
            LensShape::fit(panel_w_,lens_.scale,area.right-area.left,area.bottom-area.top-panel_h_-tail);
        const int head=glass.cy;
        if (area.bottom-area.top<panel_h_+tail) tail=0;
        const int overhang=glass.cx ? LensShape::anchor(glass.cx)-panel_w_/2 : 0;
        const int right=glass.cx ? glass.cx-panel_w_-overhang : 0;
        r.left=std::max(area.left+std::max(0,overhang),std::min(r.left,area.right-panel_w_-std::max(0,right)));
        r.top=std::max(area.top+head,std::min(r.top,area.bottom-panel_h_-tail));
        r.right=r.left+panel_w_;
        r.bottom=r.top+panel_h_;
    }
    void reflow() {
        finish_drag();
        last_paint_sig_.clear();
        hover_idx_ = -1;
        layout_buttons();
        if (hwnd_) {
            RECT wr{};
            GetWindowRect(hwnd_, &wr);
            fit_panel(wr);
            SetWindowPos(hwnd_, HWND_TOPMOST, wr.left, wr.top, panel_w_, panel_h_,
                         SWP_NOACTIVATE | (visible_ ? SWP_SHOWWINDOW : SWP_HIDEWINDOW));
            sync_strips();
            if (visible_) {
                if (shows_power() && hooks_.on_visible_tick) {
                    hooks_.on_visible_tick();
                    visible_tick_div_=1;
                }
                SetWindowDisplayAffinity(hwnd_, WDA_EXCLUDEFROMCAPTURE);
                InvalidateRect(hwnd_, nullptr, FALSE);
            }
        }
    }

    static constexpr UINT_PTR kRefreshTimerId = 201;

    enum class BtnKind {
        Close,
        ToggleMini,
        Compact, FoldStrip, DockLens, StepPreset, CurrentPreset, Presets, Image, Capture, CaptureAction, WindowInterval,
        Slider, ResetImage, StoreImage, RestoreImage,
        Fovea, Foveation, SingleMode, PairMode, PreviewInput, Outline, ResetFocus,
        Models, ModelPage,
        Tools,
        Family,
        Preset,
        ToggleEnabled,
        ToggleSync,
        ToggleDeadline,
        DeadlineRate,
        ToggleNative,
        CycleBoost,
        CycleSplit,
        ToggleAuto,
        ToggleHudGuard,
        ToggleLocalMotion,
        CycleXray,
        SnapPng,
        PinApp,
    };

    BtnKind page_=BtnKind::Presets;
    static constexpr int models_per_page=5;
    int model_page_=0;
    std::vector<std::pair<int,const wchar_t*>> headings_;
    int info_top_=0;
    static bool tab(BtnKind k) {
        return k==BtnKind::Presets || k==BtnKind::Image || k==BtnKind::Tools ||
               k==BtnKind::Capture || k==BtnKind::Fovea;
    }

    struct Button {
        RECT rc{};
        BtnKind kind = BtnKind::Preset;
        int param = 0;
        std::string text;
        std::string sub;
    };

    static constexpr int grip_h=22;
    void layout_buttons() {
        info_top_=0;
        layout_controls();
        if(mini_mode_) return;
        for(auto& b:buttons_) if(b.rc.top>=33) OffsetRect(&b.rc,0,grip_h);
        for(auto& h:headings_) h.first+=grip_h;
        if(!IsRectEmpty(&rc_deadline_status_)) OffsetRect(&rc_deadline_status_,0,grip_h);
        info_top_+=grip_h;
        y_footer_+=grip_h;
        panel_h_+=grip_h;
        if(!(folded_&1)) buttons_.push_back({{panel_w_-68,37,panel_w_-10,55},BtnKind::DockLens,0,
                                             lens_.docked?"Float":"Dock",""});
    }
    void layout_controls() {
        buttons_.clear();
        headings_.clear();
        if (mini_mode_) {
            panel_w_ = 244;
            panel_h_ = 28;
            buttons_.push_back({{216, 3, 240, 25}, BtnKind::ToggleMini, 0, "+", ""});
            return;
        }

        panel_w_ = compact_ ? 284 : 396;
        rc_deadline_status_ = {};
        const int pad = 12;
        const int inner_w = panel_w_ - pad * 2;

        // The switches remain accessible when both sections are folded.
        buttons_.push_back({{panel_w_-227,6,panel_w_-173,28},BtnKind::FoldStrip,1,"Lens",""});
        buttons_.push_back({{panel_w_-170,6,panel_w_-126,28},BtnKind::FoldStrip,2,"Ticker",""});
        // Mini-collapse + Close buttons in header bar
        buttons_.push_back({{panel_w_ - 60, 6, panel_w_ - 36, 28}, BtnKind::ToggleMini, 0, "_", ""});
        buttons_.push_back({{panel_w_ - 32, 6, panel_w_ - 8, 28}, BtnKind::Close, 0, "X", ""});

        buttons_.push_back({{panel_w_-123,6,panel_w_-63,28},BtnKind::Compact,0,
                            compact_ ? "Expand" : "Compact",""});
        if (compact_) {
            buttons_.push_back({{10,40,106,66},BtnKind::ToggleEnabled,0,"Effect",""});
            buttons_.push_back({{112,40,189,66},BtnKind::ToggleSync,0,"Sync",""});
            buttons_.push_back({{195,40,274,66},BtnKind::Image,0,"Image",""});
            buttons_.push_back({{10,72,40,98},BtnKind::StepPreset,-1,"<",""});
            buttons_.push_back({{46,72,238,98},BtnKind::CurrentPreset,0,"Presets",""});
            buttons_.push_back({{244,72,274,98},BtnKind::StepPreset,1,">",""});
            buttons_.push_back({{10,104,274,132},BtnKind::Slider,0,"Strength",""});
            buttons_.push_back({{10,138,165,164},BtnKind::ToggleLocalMotion,0,"Local motion",""});
            buttons_.push_back({{171,138,274,164},BtnKind::CycleSplit,0,"Split",""});
            buttons_.push_back({{10,170,(folded_&1)?274:189,196},BtnKind::Capture,0,"Capture",""});
            if(!(folded_&1)) buttons_.push_back({{195,170,274,196},BtnKind::DockLens,0,
                                                 lens_.docked?"Float":"Dock",""});
            y_footer_=200;
            panel_h_=224;
            return;
        }
        if (families_.size()>1)
            buttons_.push_back({{64,6,166,28}, BtnKind::Models,0,"Models",""});

        // A stable control strip and tab bar keep all primary actions in place.
        int y=40;
        auto add=[&](BtnKind kind,const std::string& name,int x,int width,int param=0,int h=27) {
            buttons_.push_back({{pad+x,y,pad+x+width,y+h},kind,param,name,""});
        };
        auto cell=[&](BtnKind kind,const std::string& name,int col,int count,int param=0,int h=27) {
            int start=col*(inner_w+6)/count;
            add(kind,name,start,(col+1)*(inner_w+6)/count-start-6,param,h);
        };
        auto heading=[&](const wchar_t* label) {
            headings_.push_back({y,label});
            y+=21;
        };
        add(BtnKind::StepPreset,"<",0,32,-1);
        add(BtnKind::CurrentPreset,"Current",38,inner_w-76);
        add(BtnKind::StepPreset,">",inner_w-32,32,1);
        y=94;
        add(BtnKind::ToggleEnabled,"Effect",0,90);
        add(BtnKind::ToggleSync,"Sync",96,78);
        add(BtnKind::ToggleAuto,"Auto preset",180,84);
        add(BtnKind::CycleSplit,"Split",270,102);
        y=130;
        cell(BtnKind::Presets,"Presets",0,5);
        cell(BtnKind::Image,"Image",1,5);
        cell(BtnKind::Fovea,"Fovea",2,5);
        cell(BtnKind::Tools,"Tools",3,5);
        cell(BtnKind::Capture,"Capture",4,5);
        y=168;
        auto motion=[&]() {
            if (hooks_.get_local_motion && hooks_.set_local_motion) {
                add(BtnKind::ToggleLocalMotion,"Local motion",0,inner_w);
                y+=32;
            }
        };
        switch (page_) {
        case BtnKind::Presets: {
            // Group by cost structure. Button parameters remain manifest indices,
            // so preset stepping and persisted choices keep their original order.
            const wchar_t* titles[]={L"Single pass",L"Two passes  /  same grid",
                                    L"Two passes  /  mixed grids",L"Tiled stills"};
            for (int group=0;group<4;++group) {
                std::vector<int> ids;
                for(int i=0;i<int(presets_.size());++i) {
                    const auto& p=presets_[i];
                    const int type=p.is_tile_ref ? 3 : !p.is_2x ? 0 :
                        (p.pass2_idx<0 || p.pass1_idx==p.pass2_idx) ? 1 : 2;
                    if(type==group) ids.push_back(i);
                }
                if (ids.empty()) continue;
                heading(titles[group]);
                const int cols=std::min(group==0?5:group==2?4:3,int(ids.size()));
                for(int k=0;k<int(ids.size());++k) {
                    const int n=std::min(cols,int(ids.size())-k/cols*cols);
                    const auto& p=presets_[ids[k]];
                    std::string label=p.short_label.empty()?p.id:p.short_label;
                    if (!p.is_tile_ref && label.rfind(p.is_2x?"2x ":"1x ",0)==0) label.erase(0,3);
                    if (auto arrow=label.find('>');arrow!=std::string::npos)
                        label.replace(arrow,1," \xe2\x86\x92 ");
                    cell(BtnKind::Preset,label,k%cols,n,ids[k],30);
                    if (k%cols==cols-1 || k+1==int(ids.size())) y+=34;
                }
                y+=6;
            }
            if(y<371) y=371;
            add(BtnKind::Slider,"Strength",0,inner_w,0,32);
            y+=38;
            break;
        }
        case BtnKind::Models: {
            heading(L"Installed models");
            const int count=int(families_.size());
            const int last=std::max(0,count-1)/models_per_page;
            model_page_=std::clamp(model_page_,0,last);
            const int first=model_page_*models_per_page;
            for(int i=first;i<std::min(first+models_per_page,count);++i) {
                add(BtnKind::Family,families_[i].short_label,0,inner_w,i,35);
                y+=41;
            }
            if(last) {
                y=400;
                add(BtnKind::ModelPage,"Previous",0,115,-1);
                add(BtnKind::ModelPage,"Next",inner_w-115,115,1);
            }
            break;
        }
        case BtnKind::Image: {
            heading(L"Neural correction");
            const char* labels[]={"Strength","Lighting","Color","Detail","Highlight guard"};
            for(int i=0;i<5;++i) {
                add(BtnKind::Slider,labels[i],0,inner_w,i,29);
                y+=33;
            }
            y+=4;
            cell(BtnKind::CycleBoost,"Boost",0,3);
            cell(BtnKind::ToggleNative,"Filter",1,3);
            cell(BtnKind::ToggleHudGuard,"HUD",2,3);
            y+=33;
            cell(BtnKind::StoreImage,"Store A",0,3);
            cell(BtnKind::RestoreImage,"Swap A/B",1,3);
            cell(BtnKind::ResetImage,"Reset tuning",2,3);
            y+=33;
            break;
        }
        case BtnKind::Fovea: {
            add(BtnKind::Foveation,"Foveated NR",0,157);
            add(BtnKind::PairMode,"1x only",163,103);
            add(BtnKind::ResetFocus,"Reset center and views",272,100);
            y+=32;
            const char* singles[]={"1x Step","1x 384","1x 320"};
            for(int i=0;i<3;++i) add(BtnKind::SingleMode,singles[i],93+95*i,89,i,25);
            y+=29;
            const char* modes[]={"Step","Balanced","Dense","Step","Mixed","Fast"};
            for (int row=0;row<2;++row) {
                for(int col=0;col<3;++col) {
                    int i=row*3+col;
                    add(BtnKind::PairMode,modes[i],93+95*col,89,i+1,25);
                }
                y+=29;
            }
            motion();
            const char* labels[]={"Center width","Center height","X offset","Y offset"};
            for(int i=0;i<4;++i) {
                cell(BtnKind::Slider,labels[i],i%2,2,5+i,28);
                if(i%2) y+=32;
            }
            auto views=[&](BtnKind kind,std::initializer_list<const char*> labels) {
                int i=0,n=int(labels.size());
                for(auto label:labels) {
                    add(kind,label,93+285*i/n,285*(i+1)/n-285*i/n-6,i,25);
                    ++i;
                }
                y+=29;
            };
            views(BtnKind::PreviewInput,{"Output","Pass 1","Pass 2"});
            views(BtnKind::Outline,{"Off","P1","P2","Both"});
            ++y;
            break;
        }
        case BtnKind::Tools:
            heading(L"Motion and scheduling");
            motion();
            if (hooks_.get_deadline && hooks_.set_deadline) {
                add(BtnKind::ToggleDeadline,"NPU deadline",0,183);
                add(BtnKind::DeadlineRate,"Rate",189,76);
                rc_deadline_status_={pad+271,y,pad+inner_w,y+27};
                y+=34;
            }
            y+=7;
            heading(L"Inspection");
            cell(BtnKind::CycleXray,"X-Ray",0,2);
            cell(BtnKind::SnapPng,"Snap PNG",1,2);
            y+=42;
            heading(L"Live performance");
            info_top_=y;
            y+=89;
            break;
        case BtnKind::Capture: {
            heading(L"Capture source");
            auto action=[&](int col,int count,HexEnTray::Action a,const char* label) {
                cell(BtnKind::CaptureAction,label,col,count,int(a));
            };
            action(0,3,HexEnTray::AutoCapture,"Auto");
            action(1,3,HexEnTray::WindowsCapture,"WGC");
            action(2,3,HexEnTray::Duplication,"DXGI");
            y+=33;
            action(0,2,HexEnTray::LockGame,"Lock in 3 seconds");
            action(1,2,HexEnTray::Monitor,"Whole display");
            y+=38;
            heading(L"Window timing");
            const char* intervals[]={"System","Async only","Always","Adaptive","Eco"};
            const int widths[]={70,88,68,78,52};
            int x=0;
            for(int i=0;i<5;++i) {
                add(BtnKind::WindowInterval,intervals[i],x,widths[i],i);
                x+=widths[i]+4;
            }
            y+=31;
            info_top_=y;
            y+=104;
            break;
        }
        default: break;
        }
        y=std::max(451,y+3);
        if (page_==BtnKind::Capture) add(BtnKind::CaptureAction,"Retry capture",0,inner_w,int(HexEnTray::Retry));
        else add(BtnKind::PinApp,"Pin App",0,inner_w);
        y_footer_=y+31;
        panel_h_=y_footer_+26;
    }

    int hit_test(POINT pt) const {
        for (int i = 0; i < int(buttons_.size()); ++i) {
            if (PtInRect(&buttons_[size_t(i)].rc, pt)) return i;
        }
        return -1;
    }

    foveated::Grid grid(int graph) const {
        for (const auto& p:presets_) if (p.pass1_idx==graph) return p.grid;
        return {};
    }

    foveated::Plan preview_pair(int idx,foveated::Settings s,int mode) const {
        s.enabled=true;
        s.pair=static_cast<foveated::Pair>(mode);
        const auto ref=grid(presets_[idx].pass1_idx);
        const int w=capture_width_>0 ? capture_width_ : ref.w;
        const int h=capture_height_>0 ? capture_height_ : ref.h;
        return foveated::plan_pair(presets_,[this](int i){return grid(i);},idx,w,h,s,
                                   hooks_.get_sync && hooks_.get_sync());
    }

    bool view_available(int idx,foveated::Settings s,const Button& b) const {
        if (!b.param) return true;
        if (!s.enabled) return false;
        if (b.param==1) return true;
        if (idx<0 || idx>=int(presets_.size()) || !presets_[idx].is_2x) return false;
        auto plan=preview_pair(idx,s,int(s.pair));
        return b.kind==BtnKind::PreviewInput ? plan.active() : plan.second.warped();
    }

    bool pair_available(int idx,foveated::Settings s,int mode) const {
        if (mode && (!hooks_.get_sync || !hooks_.get_sync()) &&
            !foveated::first_only(static_cast<foveated::Pair>(mode))) return false;
        return !mode || idx<0 || idx>=int(presets_.size()) || !presets_[idx].is_2x ||
            preview_pair(idx,s,mode).active();
    }

    std::wstring pair_hint(int idx,foveated::Settings s) const {
        if (hover_idx_<0 || hover_idx_>=int(buttons_.size())) return {};
        const auto& b=buttons_[hover_idx_];
        if (b.kind==BtnKind::SingleMode)
            return b.param ? L"Sync 1x 448 or 512   /   limits center to protect edges" :
                             L"Sync 1x   /   use the next smaller compatible grid";
        if (b.kind==BtnKind::ResetFocus) return L"Reset center and views, keeping grid choices";
        if (b.kind!=BtnKind::PairMode) return {};
        if (!b.param) return L"Use uniform sampling for every 2x preset";
        if ((!hooks_.get_sync || !hooks_.get_sync()) && !foveated::first_only(static_cast<foveated::Pair>(b.param)))
            return L"Both passes need Sync. Async keeps pass 2 uniform.";
        if (idx<0 || idx>=int(presets_.size()) || !presets_[idx].is_2x)
            return L"Choose a 2x preset to try these controls";
        if (b.param==int(foveated::Pair::Dense) && (s.width>65 || s.height>65))
            return L"Dense needs both center dimensions at 65% or less";
        auto plan=preview_pair(idx,s,b.param);
        if (!plan.active()) return L"No compatible grid for this mode and preset";
        auto width=[&](int i){return std::to_wstring(grid(i).w);};
        return L"Try  "+width(plan.first.graph)+L" > "+width(plan.second.graph)+
            L"      Center  "+width(plan.first.density)+L" > "+
            width(plan.second.warped()?plan.second.density:plan.second.graph);
    }

    void handle_click(int idx) {
        if (idx < 0 || idx >= int(buttons_.size())) return;
        const auto b = buttons_[size_t(idx)];
        switch (b.kind) {
            case BtnKind::Close:
                show(false);
                if (hooks_.on_hide) hooks_.on_hide();
                break;
            case BtnKind::ToggleMini: {
                const bool nm = !mini_mode_;
                set_mini_mode(nm);
                if (hooks_.set_mini) hooks_.set_mini(nm);
                return;
            }
            case BtnKind::FoldStrip:
                toggle_strip(b.param,true);
                return;
            case BtnKind::DockLens:
                lens_.set_docked(!lens_.docked);
                reflow();
                return;
            case BtnKind::Compact:
                toggle_compact();
                return;
            case BtnKind::StepPreset:
                if (hooks_.set_preset && hooks_.get_preset && !presets_.empty()) {
                    int n=int(presets_.size());
                    hooks_.set_preset((hooks_.get_preset()+b.param+n)%n);
                }
                break;
            case BtnKind::CurrentPreset:
            case BtnKind::Presets:
            case BtnKind::Models:
            case BtnKind::Image:
            case BtnKind::Tools:
            case BtnKind::Fovea:
            case BtnKind::Capture: {
                const bool was_compact=compact_;
                compact_=false;
                const auto next=b.kind==BtnKind::CurrentPreset || (b.kind==BtnKind::Models && page_==b.kind)
                    ? BtnKind::Presets : b.kind;
                if (!was_compact && page_==next) return;
                if (next==BtnKind::Models)
                    model_page_=(hooks_.get_family ? hooks_.get_family() : 0)/models_per_page;
                page_=next;
                if (was_compact && hooks_.set_compact) hooks_.set_compact(false);
                reflow();
                return;
            }
            case BtnKind::WindowInterval:
                if (hooks_.set_wgc_policy) hooks_.set_wgc_policy(b.param);
                break;
            case BtnKind::CaptureAction:
                if (hooks_.capture) hooks_.capture(HexEnTray::Action(b.param));
                break;
            case BtnKind::Slider:
                if (b.param>=5 && hooks_.get_foveation) pending_focus_=hooks_.get_foveation();
                drag_=idx;
                SetCapture(hwnd_);
                return;
            case BtnKind::SingleMode:
            case BtnKind::PairMode:
            case BtnKind::Foveation:
            case BtnKind::PreviewInput:
            case BtnKind::Outline:
            case BtnKind::ResetFocus:
                if (hooks_.get_foveation && hooks_.set_foveation) {
                    auto s=hooks_.get_foveation();
                    if (b.kind==BtnKind::Foveation) {
                        s.enabled=!s.enabled;
                        if (!s.enabled) s.outline=s.preview=false;
                    } else if (b.kind==BtnKind::SingleMode) {
                        s.single=static_cast<foveated::Single>(b.param);
                    } else if (b.kind==BtnKind::PairMode) {
                        if (!pair_available(hooks_.get_preset ? hooks_.get_preset() : 0,s,b.param)) break;
                        s.pair=static_cast<foveated::Pair>(b.param);
                    } else if (b.kind==BtnKind::ResetFocus) {
                        const auto previous=s;
                        s=foveated::Settings{previous.enabled};
                        s.pair=previous.pair;
                        s.single=previous.single;
                    }
                    else if (s.enabled) {
                        const int current=hooks_.get_preset ? hooks_.get_preset() : -1;
                        if (!view_available(current,s,b)) break;
                        if (b.kind==BtnKind::PreviewInput) s.preview=uint8_t(b.param);
                        else s.outline=uint8_t(b.param);
                    }
                    hooks_.set_foveation(s);
                    if (hooks_.save_settings && (b.kind==BtnKind::Foveation || b.kind==BtnKind::SingleMode || b.kind==BtnKind::PairMode || b.kind==BtnKind::ResetFocus))
                        hooks_.save_settings();
                }
                break;
            case BtnKind::StoreImage:
                if (hooks_.get_image) { stored_image_=hooks_.get_image(); have_stored_image_=true; }
                break;
            case BtnKind::RestoreImage:
            case BtnKind::ResetImage:
                if (hooks_.set_image && hooks_.get_image) {
                    if (b.kind==BtnKind::ResetImage) hooks_.set_image({});
                    else if (have_stored_image_) {
                        auto old=hooks_.get_image();
                        hooks_.set_image(stored_image_);
                        stored_image_=old;
                    }
                    if (hooks_.save_settings) hooks_.save_settings();
                }
                break;
            case BtnKind::ModelPage:
                model_page_+=b.param;
                reflow();
                return;
            case BtnKind::Family:
                if (hooks_.set_family) hooks_.set_family(b.param);
                page_=BtnKind::Presets;
                reflow();
                break;
            case BtnKind::Preset:
                if (hooks_.set_preset) hooks_.set_preset(b.param);
                break;
            case BtnKind::ToggleEnabled:
                if (hooks_.get_enabled && hooks_.set_enabled) hooks_.set_enabled(!hooks_.get_enabled());
                break;
            case BtnKind::ToggleSync:
                if (hooks_.get_sync && hooks_.set_sync) hooks_.set_sync(!hooks_.get_sync());
                break;
            case BtnKind::ToggleDeadline: {
                const int hz = hooks_.get_deadline();
                if (hz) last_deadline_hz_ = hz;
                hooks_.set_deadline(hz ? 0 : last_deadline_hz_);
                break;
            }
            case BtnKind::DeadlineRate: {
                const int hz = hooks_.get_deadline();
                last_deadline_hz_ = overlay_extras::next_deadline_hz(hz ? hz : last_deadline_hz_);
                hooks_.set_deadline(last_deadline_hz_);
                break;
            }
            case BtnKind::ToggleNative:
                if (hooks_.get_native && hooks_.set_native) hooks_.set_native(!hooks_.get_native());
                break;
            case BtnKind::CycleBoost:
                if (hooks_.cycle_boost) hooks_.cycle_boost();
                break;
            case BtnKind::CycleSplit:
                if (hooks_.cycle_split) hooks_.cycle_split();
                break;
            case BtnKind::ToggleAuto:
                if (hooks_.get_auto_preset && hooks_.set_auto_preset)
                    hooks_.set_auto_preset(!hooks_.get_auto_preset());
                break;
            case BtnKind::ToggleLocalMotion:
                if (hooks_.get_local_motion && hooks_.set_local_motion) hooks_.set_local_motion(!hooks_.get_local_motion());
                break;
            case BtnKind::ToggleHudGuard:
                if (hooks_.get_hud_guard && hooks_.set_hud_guard)
                    hooks_.set_hud_guard(!hooks_.get_hud_guard());
                break;
            case BtnKind::CycleXray:
                if (hooks_.cycle_xray) hooks_.cycle_xray();
                break;
            case BtnKind::SnapPng:
                if (hooks_.trigger_snapshot) hooks_.trigger_snapshot();
                break;
            case BtnKind::PinApp:
                if (hooks_.toggle_pin_app) hooks_.toggle_pin_app();
                break;
        }
        InvalidateRect(hwnd_, nullptr, FALSE);
    }

    static int slider_max(int param,foveated::Settings s) {
        if (param>=7) return foveated::Settings::limit(param==7?s.width:s.height);
        if (param>=5) return 75;
        return param==0 || param==4 ? 100 : 150;
    }
    static int slider_min(int param,int hi) {
        return param>=7 ? -hi : param>=5 ? 20 : param==0 ? 10 : 0;
    }
    int track_left(const Button& b) const { return b.rc.left + (b.param>=5 ? 58 : compact_ ? 66 : 112); }
    void update_drag(int x) {
        if (drag_<0 || drag_>=int(buttons_.size())) return;
        const auto& b=buttons_[size_t(drag_)];
        const int left=track_left(b), width=b.rc.right-48-left;
        const int hi=slider_max(b.param,pending_focus_), minval=slider_min(b.param,hi);
        apply_slider(b,minval+MulDiv(std::clamp(x-left,0,width),hi-minval,width));
    }
    void reset_slider(int i) {
        if (drag_>=0 || i<0 || i>=int(buttons_.size())) return;
        const auto& b=buttons_[i];
        if (b.kind!=BtnKind::Slider) return;
        if (b.param>=5 && hooks_.get_foveation) pending_focus_=hooks_.get_foveation();
        constexpr int defaults[]={100,100,100,100,0,60,60,0,0};
        apply_slider(b,defaults[b.param]);
        if (b.param>=5 && hooks_.set_foveation) hooks_.set_foveation(pending_focus_);
        if (hooks_.save_settings) hooks_.save_settings();
    }
    void apply_slider(const Button& b,int value) {
        if (!b.param) {
            if (hooks_.preview_strength) hooks_.preview_strength(value);
            else if (hooks_.set_strength) hooks_.set_strength(value);
        } else if (b.param>=5) {
            if (b.param==5) pending_focus_.width=value;
            if (b.param==6) pending_focus_.height=value;
            if (b.param==7) pending_focus_.x=value;
            if (b.param==8) pending_focus_.y=value;
            pending_focus_.normalize();
        } else if (hooks_.get_image && hooks_.set_image) {
            auto t=hooks_.get_image();
            if (b.param==1) t.lighting=uint8_t(value);
            if (b.param==2) t.color=uint8_t(value);
            if (b.param==3) t.detail=uint8_t(value);
            if (b.param==4) t.highlights=uint8_t(value);
            hooks_.set_image(t);
        }
        InvalidateRect(hwnd_,nullptr,FALSE);
    }
    void finish_drag() {
        if (drag_<0) return;
        // Publish the new sampling tables once, on release, to avoid clearing
        // the temporal history on every mouse move.
        if (drag_<int(buttons_.size()) && buttons_[drag_].param>=5 && hooks_.set_foveation)
            hooks_.set_foveation(pending_focus_);
        cancel_drag();
        if (hooks_.save_settings) hooks_.save_settings();
    }

    static std::wstring to_wide(const std::string& s) {
        if (s.empty()) return {};
        int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), int(s.size()), nullptr, 0);
        std::wstring w(size_t(std::max(0, n)), L'\0');
        if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.c_str(), int(s.size()), w.data(), n);
        return w;
    }

    // Recessed LCDs and raised, chamfered metal keys share a one-pixel bevel.
    static void keycap(HDC dc,RECT box,COLORREF base,COLORREF rim,bool inset=false) {
        auto tone=[&](int lift) {
            return RGB(std::clamp(GetRValue(base)+lift,0,255),std::clamp(GetGValue(base)+lift,0,255),
                       std::clamp(GetBValue(base)+lift,0,255));
        };
        auto paint=[&](RECT r,COLORREF color) {
            SetDCBrushColor(dc,color);
            FillRect(dc,&r,static_cast<HBRUSH>(GetStockObject(DC_BRUSH)));
        };
        paint(box,RGB(5,8,16));
        InflateRect(&box,-1,-1);
        const int x=box.left,y=box.top,r=box.right,b=box.bottom;
        paint(box,inset?RGB(88,103,126):tone(-16));
        paint({x,y,r-1,b-1},inset?RGB(3,6,9):rim);
        paint({x+1,y+1,r-1,b-1},base);
        if(!inset) {
            paint({x+1,y+1,r-1,y+2},tone(45));
            paint({x+1,y+2,r-1,y+4},tone(24));
            paint({x+1,y+4,r-1,(y+b)/2},tone(13));
            paint({x+1,b-3,r-1,b-1},tone(-8));
        }
    }
    static void fill_round(HDC dc, const RECT& r, int rad, COLORREF fill, COLORREF border) {
        HBRUSH br = CreateSolidBrush(fill);
        HPEN pen = CreatePen(PS_SOLID, 1, border);
        HGDIOBJ ob = SelectObject(dc, br);
        HGDIOBJ op = SelectObject(dc, pen);
        RoundRect(dc, r.left, r.top, r.right, r.bottom, rad, rad);
        SelectObject(dc, ob);
        SelectObject(dc, op);
        DeleteObject(br);
        DeleteObject(pen);
    }

    std::string build_paint_signature() const {
        const PanelTelemetry tel = hooks_.get_telemetry ? hooks_.get_telemetry() : PanelTelemetry{};
        const bool is_on = hooks_.get_enabled ? hooks_.get_enabled() : true;
        const bool is_sync = hooks_.get_sync ? hooks_.get_sync() : false;
        const bool is_nat = hooks_.get_native ? hooks_.get_native() : false;
        const int cur_p = hooks_.get_preset ? hooks_.get_preset() : 0;
        const int cur_f = hooks_.get_family ? hooks_.get_family() : 0;
        const int split_m = hooks_.get_split ? hooks_.get_split() : 0;
        const int str_pct = hooks_.get_strength ? hooks_.get_strength() : 100;
        const float bst = hooks_.get_boost ? hooks_.get_boost() : 1.0f;
        const bool is_auto = hooks_.get_auto_preset ? hooks_.get_auto_preset() : false;
        const bool is_hud = hooks_.get_hud_guard ? hooks_.get_hud_guard() : false;
        const int xray_m = hooks_.get_xray ? hooks_.get_xray() : 0;

        char buf[640];
        if (tel.fps < 0.05 && is_on && !tel.family_switching) {
            std::snprintf(buf, sizeof(buf),
                          "IDLE|%d|%.1f|%.1f|%.2f|%.1f|%.1f|%d|%d|%d|%d|%d|%d|%d|%.2f|%d|%d|%d|%d|%d|%d|%d|%d|%s|%s|%s|%s",
                          int(mini_mode_), tel.npu_ms, tel.npu_hz, tel.active_tops, tel.npu_watts, tel.soc_watts,
                          int(is_on), int(is_sync), int(is_nat), cur_p, cur_f, split_m, str_pct, bst, hover_idx_,
                          int(tel.is_dxgi), int(tel.zero_copy_ion), int(tel.family_switching),
                          int(is_auto), int(is_hud), xray_m, int(tel.current_app_pinned),
                          tel.header_title.c_str(), tel.model_title.c_str(),
                          tel.current_app_exe.c_str(), tel.toast_text.c_str());
        } else {
            std::snprintf(buf, sizeof(buf),
                          "RUN|%d|%.1f|%.1f|%.1f|%.1f|%.2f|%.1f|%.1f|%d|%d|%d|%d|%d|%d|%d|%.2f|%d|%d|%d|%d|%d|%d|%d|%d|%s|%s|%s|%s",
                          int(mini_mode_), tel.fps, tel.npu_ms, tel.total_ms, tel.npu_hz, tel.active_tops,
                          tel.npu_watts, tel.soc_watts, int(is_on), int(is_sync), int(is_nat),
                          cur_p, cur_f, split_m, str_pct, bst, hover_idx_,
                          int(tel.is_dxgi), int(tel.zero_copy_ion), int(tel.family_switching),
                          int(is_auto), int(is_hud), xray_m, int(tel.current_app_pinned),
                          tel.header_title.c_str(), tel.model_title.c_str(),
                          tel.current_app_exe.c_str(), tel.toast_text.c_str());
        }
        if (mini_mode_ && tel.capture_denied) return std::string(buf) + "|wait";
        std::string signature(buf);
        signature+="|fold"+std::to_string(folded_)+std::to_string(lens_.scale)+std::to_string(lens_.docked);
        if (hooks_.calibrated && hooks_.calibrated()) signature+="|cal";
        signature+="|fov"+std::to_string(tel.foveated_preset)+tel.pair_grids+tel.pair_center+tel.protected_center;
        if (hooks_.get_foveation) {
            auto s=hooks_.get_foveation();
            signature+="|"+std::to_string(int(s.pair))+std::to_string(int(s.single))+std::to_string(s.enabled)+
                std::to_string(s.preview)+std::to_string(s.outline)+std::to_string(s.width)+
                std::to_string(s.height)+"|"+std::to_string(s.x)+"|"+std::to_string(s.y);
        }
        signature += "|" + tel.capture_status;
        signature+="|page"+std::to_string(int(page_))+"|"+std::to_string(model_page_);
        if (page_==BtnKind::Tools && !compact_ && !mini_mode_)
            signature+="|"+std::to_string(int(tel.fresh_hz+.5))+"|"+std::to_string(int(tel.suppressed_pct*10+.5))+
                "|"+std::to_string(tel.width)+"x"+std::to_string(tel.height)+
                "|"+std::to_string(int(tel.sustained_tops*100+.5));
        if (page_==BtnKind::Capture && !compact_) signature += tel.capture_detail + tel.capture_target + tel.capture_error + std::to_string(tel.capture_mode)+std::to_string(tel.wgc_policy);
        if (hooks_.get_image && !mini_mode_) {
            auto t=hooks_.get_image();
            signature += "|" + std::to_string(t.lighting) + "|" + std::to_string(t.color) +
                         "|" + std::to_string(t.detail) + "|" + std::to_string(t.highlights);
        }
        if (!mini_mode_ && hooks_.get_local_motion)
            signature += hooks_.get_local_motion() ? "|local" : "|global";
        if (!mini_mode_ && hooks_.get_deadline)
            return signature + (tel.capture_denied ? "|wait|" : "|") +
                   std::to_string(tel.hwinfo_sources) + "|" + std::to_string(tel.ac) + "|" + std::to_string(tel.battery) + "|" + std::to_string(hooks_.get_deadline()) + "|" +
                   std::to_string(int(tel.deadline_state));
        return signature;
    }

    void paint(HDC screen_dc) {
        HDC dc = CreateCompatibleDC(screen_dc);
        HBITMAP bmp = CreateCompatibleBitmap(screen_dc, panel_w_, panel_h_);
        HGDIOBJ old_bmp = SelectObject(dc, bmp);

        const PanelTelemetry tel = hooks_.get_telemetry ? hooks_.get_telemetry() : PanelTelemetry{};
        const bool is_on = hooks_.get_enabled ? hooks_.get_enabled() : true;
        const bool is_sync = hooks_.get_sync ? hooks_.get_sync() : false;
        const bool is_nat = hooks_.get_native ? hooks_.get_native() : false;
        const int cur_p = hooks_.get_preset ? hooks_.get_preset() : 0;
        const int cur_f = hooks_.get_family ? hooks_.get_family() : 0;
        const int split_m = hooks_.get_split ? hooks_.get_split() : 0;
        const int str_pct = hooks_.get_strength ? hooks_.get_strength() : 100;
        const float bst = hooks_.get_boost ? hooks_.get_boost() : 1.0f;
        const bool is_auto = hooks_.get_auto_preset ? hooks_.get_auto_preset() : false;
        const bool is_hud = hooks_.get_hud_guard ? hooks_.get_hud_guard() : false;
        const int xray_m = hooks_.get_xray ? hooks_.get_xray() : 0;

        std::string active_lbl = tel.model_title;
        std::string active_short = tel.model_title;
        bool active_is_2x = false;
        if (cur_p >= 0 && cur_p < int(presets_.size())) {
            active_lbl = presets_[size_t(cur_p)].label;
            active_short = presets_[size_t(cur_p)].short_label;
            active_is_2x = presets_[size_t(cur_p)].is_2x;
            if (auto arrow=active_lbl.find("->"); arrow!=std::string::npos)
                active_lbl.replace(arrow,2," \xe2\x86\x92 ");
            if (active_is_2x && active_lbl.size()>=4 && active_lbl.compare(active_lbl.size()-4,4," 2x)")==0)
                active_lbl.erase(active_lbl.size()-4,3);
        }

        const bool tiled = cur_p >= 0 && cur_p < int(presets_.size()) && presets_[size_t(cur_p)].is_tile_ref;
        auto focus=hooks_.get_foveation ? hooks_.get_foveation() : foveated::Settings{};
        if (page_==BtnKind::Fovea && drag_>=0 && drag_<int(buttons_.size()) && buttons_[drag_].param>=5)
            focus=pending_focus_;
        capture_width_=tel.width;
        capture_height_=tel.height;
        const bool focused=focus.enabled && !tiled &&
                           (is_sync || (active_is_2x && foveated::first_only(focus.pair))) &&
                           (active_is_2x ? tel.foveated_preset==cur_p && !tel.pair_grids.empty() : tel.pair_grids.empty()) &&
                           tel.foveated_preset>=0 && tel.foveated_preset<int(presets_.size());
        if (focused && active_is_2x) {
            active_lbl=active_short+"  /  "+tel.pair_grids+
                (focus.preview==2 ? "  Pass 2" : focus.preview ? "  Pass 1" : "  Foveated");
            active_short=tel.pair_grids+" FOV";
        } else if (focused) {
            const auto& work=presets_[tel.foveated_preset];
            active_lbl=active_short+"  /  "+work.res_label+(focus.preview ? "    Input" : "  Foveated");
            active_short=work.short_label+" FOV";
        }
        for (auto pos=active_lbl.find('>');pos!=std::string::npos;pos=active_lbl.find('>',pos+1))
            active_lbl.replace(pos,1," \xe2\x86\x92 ");
        if (mini_mode_) {
            RECT full{0, 0, panel_w_, panel_h_};
            fill_round(dc, full, 10, RGB(18, 22, 30), RGB(72, 88, 116));
            SetBkMode(dc, TRANSPARENT);

            // Live status indicator dot
            const COLORREF dot_col = !is_on ? RGB(230, 88, 96)
                                            : (tel.fps < 0.05 ? RGB(92, 212, 146)
                                                              : (active_is_2x ? RGB(255, 196, 68) : RGB(82, 218, 255)));
            HBRUSH dbr = CreateSolidBrush(dot_col);
            HPEN dpen = CreatePen(PS_SOLID, 1, dot_col);
            HGDIOBJ ob = SelectObject(dc, dbr);
            HGDIOBJ op = SelectObject(dc, dpen);
            Ellipse(dc, 8, 9, 17, 18);
            SelectObject(dc, ob);
            SelectObject(dc, op);
            DeleteObject(dbr);
            DeleteObject(dpen);

            char pill[160];
            if (!tel.toast_text.empty()) {
                std::snprintf(pill, sizeof(pill), "%s", tel.toast_text.c_str());
            } else if (!is_on) {
                std::snprintf(pill, sizeof(pill), "BYPASS | %s", active_short.c_str());
            } else if (tel.capture_denied) {
                std::snprintf(pill, sizeof(pill), "Capture denied - retrying");
            } else if (tel.fps < 0.05 && !tel.capture_status.empty() &&
                       tel.capture_status.find(" - live") == std::string::npos) {
                std::snprintf(pill,sizeof(pill),"%s",tel.capture_status.c_str());
            } else if (tel.fps < 0.05) {
                if (tel.npu_watts >= 0.0) {
                    std::snprintf(pill, sizeof(pill), "IDLE | %s | %.1fW", active_short.c_str(), tel.npu_watts);
                } else {
                    std::snprintf(pill, sizeof(pill), "IDLE | %s", active_short.c_str());
                }
            } else if (tel.npu_watts >= 0.0 && tel.active_tops > 0.05) {
                std::snprintf(pill, sizeof(pill), "%s %.0fHz %.1fT %.1fW",
                              active_short.c_str(),
                              tel.npu_hz,
                              tel.active_tops, tel.npu_watts);
            } else if (tel.active_tops > 0.05) {
                std::snprintf(pill, sizeof(pill), "%s | %.0fHz | %.1fT",
                              active_short.c_str(),
                              tel.npu_hz,
                              tel.active_tops);
            } else {
                std::snprintf(pill, sizeof(pill), "%s | %.0f FPS | %.1fms",
                              active_short.c_str(), tel.fps, tel.npu_ms);
            }
            SelectObject(dc, font_small_);
            SetTextColor(dc, !tel.toast_text.empty() ? RGB(130, 245, 185) : RGB(225, 236, 250));
            RECT pt{22, 3, 212, 25};
            std::wstring wp = to_wide(pill);
            DrawTextW(dc, wp.c_str(), -1, &pt, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);

            if (!buttons_.empty()) {
                const bool hov = (hover_idx_ == 0);
                fill_round(dc, buttons_[0].rc, 5,
                           hov ? RGB(48, 72, 102) : RGB(30, 40, 56),
                           hov ? RGB(110, 185, 240) : RGB(66, 80, 104));
                SelectObject(dc, font_bold_);
                SetTextColor(dc, RGB(230, 240, 255));
                RECT rbtn = buttons_[0].rc;
                DrawTextW(dc, L"+", -1, &rbtn, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
            }

            BitBlt(screen_dc, 0, 0, panel_w_, panel_h_, dc, 0, 0, SRCCOPY);
            SelectObject(dc, old_bmp);
            DeleteObject(bmp);
            DeleteDC(dc);
            last_paint_sig_ = build_paint_signature();
            return;
        }

        // Persistent navigation and status. Only the content below the tabs changes.
        RECT full{0,0,panel_w_,panel_h_};
        keycap(dc,full,RGB(27,32,47),RGB(134,152,182));
        RECT chassis{4,4,panel_w_-4,panel_h_-4};
        SetDCBrushColor(dc,RGB(23,28,42));
        FillRect(dc,&chassis,static_cast<HBRUSH>(GetStockObject(DC_BRUSH)));
        SetBkMode(dc,TRANSPARENT);
        auto text=[&](RECT rc,const std::wstring& value,HFONT font,COLORREF color,UINT align=DT_LEFT) {
            SelectObject(dc,font);
            SetTextColor(dc,color);
            DrawTextW(dc,value.c_str(),-1,&rc,align|DT_VCENTER|DT_SINGLELINE|DT_END_ELLIPSIS|DT_NOPREFIX);
        };
        constexpr COLORREF accent=RGB(115,222,247), muted=RGB(162,180,201);
        auto bar=[&](RECT rc,COLORREF color) {
            HBRUSH brush=CreateSolidBrush(color);
            FillRect(dc,&rc,brush);
            DeleteObject(brush);
        };
        for(int y=4;y<32;++y) {
            const int z=std::max(0,24-std::abs(y-11)*3);
            bar({4,y,panel_w_-4,y+1},RGB(37+z,46+z,68+z));
        }
        for(int y=7;y<28;y+=3) bar({7,y,compact_?55:61,y+1},RGB(96,113,146));
        bar({9,8,compact_?54:58,27},RGB(14,20,34));
        text({9,6,compact_?54:58,28},L"HexEn",font_title_,is_on?RGB(162,250,122):muted,DT_CENTER);
        bar({5,32,panel_w_-5,33},RGB(7,11,18));
        bar({5,33,panel_w_-5,34},RGB(62,76,99));
        const int mid=panel_w_/2;
        keycap(dc,{7,35,panel_w_-7,35+grip_h},RGB(45,53,74),RGB(107,123,151));
        for(int y:{41,45,49}) for(int x:{15,mid+54}) {
            int end=x==15?mid-54:panel_w_-15;
            bar({x,y,end,y+1},RGB(16,22,33));
            bar({x,y+1,end,y+2},RGB(105,121,147));
        }
        text({mid-54,35,mid+54,35+grip_h},L"DRAG TO MOVE",font_display_,RGB(219,233,248),DT_CENTER);
        for(int i=0;i<4;++i) {
            int x=i<2?7:panel_w_-10;
            int y=i%2?panel_h_-13:37+grip_h;
            bar({x,y,x+3,y+3},RGB(84,98,117));
            bar({x,y+1,x+3,y+2},RGB(7,10,15));
        }
        if (!compact_) {
            if (families_.size()<=1) {
                const auto model=families_.empty() ? tel.model_title : families_[0].short_label;
                text({64,4,165,30},to_wide(model),font_body_,muted);
            }
            char stats[192];
            if (tel.family_switching) std::snprintf(stats,sizeof(stats),"Loading model...");
            else if (tel.capture_denied && is_on) std::snprintf(stats,sizeof(stats),"Capture denied. Open Capture to retry.");
            else if (!is_on && lens_.shown()) std::snprintf(stats,sizeof(stats),"Lens only   /   %s   /   Boost 1.75x",
                cur_p>=0 && cur_p<int(presets_.size()) ?
                    presets_[lens_preset(presets_,cur_p)].short_label.c_str() : "Preview");
            else if (!is_on) std::snprintf(stats,sizeof(stats),"Effect paused    /    %s",is_sync?"Sync":"Async");
            else if (tel.fps<.05) std::snprintf(stats,sizeof(stats),"Idle    /    %s",tel.capture_status.c_str());
            else std::snprintf(stats,sizeof(stats),"%s     Overlay %.0f FPS     NPU %.1f ms     Dispatch %.1f ms",
                               tiled || is_sync?"Sync":"Async",tel.fps,tel.npu_ms,tel.total_ms);
            keycap(dc,{12,68+grip_h,panel_w_-12,91+grip_h},RGB(5,16,21),0,true);
            text({16,68+grip_h,panel_w_-16,91+grip_h},to_wide(tel.toast_text.empty()?stats:tel.toast_text),
                 font_body_,tel.toast_text.empty()?RGB(147,238,187):RGB(255,201,115),DT_CENTER);
            bar({12,156+grip_h,panel_w_-12,157+grip_h},RGB(58,71,89));
            for(const auto& h:headings_)
                text({13,h.first,panel_w_-12,h.first+18},h.second,font_bold_,muted);
            if(page_==BtnKind::Models && families_.size()>models_per_page) {
                const int pages=(int(families_.size())+models_per_page-1)/models_per_page;
                text({130,400+grip_h,266,427+grip_h},std::to_wstring(model_page_+1)+L" / "+std::to_wstring(pages),
                     font_body_,muted,DT_CENTER);
            }
            if(page_==BtnKind::Tools) {
                std::string energy;
                auto rail=[&](const char* name,double watts) {
                    if(watts<0) return;
                    char v[48];
                    std::snprintf(v,sizeof(v),"    %s %.1f W",name,watts);
                    energy+=v;
                };
                rail(tel.hwinfo_sources&1?"NPU*":"NPU",tel.npu_watts);
                rail(tel.hwinfo_sources&2?"SoC*":"SoC",tel.soc_watts);
                if(energy.empty()) energy="    Watts unavailable";
                char work[120];
                std::snprintf(work,sizeof(work),"%.1f TOPS    %.0f Hz    -- TOPS/W",tel.active_tops,tel.npu_hz);
                if(tel.npu_watts>=.05 && tel.sustained_tops>.05)
                    std::snprintf(work,sizeof(work),"%.1f TOPS    %.0f Hz    %.2f TOPS/W",
                        tel.active_tops,tel.npu_hz,tel.sustained_tops/tel.npu_watts);
                std::string supply=tel.ac<0?"Power":tel.ac?"AC":"Battery";
                if(tel.battery>=0) supply+=" "+std::to_string(tel.battery)+"%";
                std::string source=std::to_string(tel.width)+" x "+std::to_string(tel.height);
                source+=tel.is_dxgi?"    DXGI":"    WGC";
                if(tel.zero_copy_ion) source+="    ION";
                const int y=info_top_;
                char delivery[112];
                std::snprintf(delivery,sizeof(delivery),"%.0f fresh corrections/s     %.1f%% suppressed",
                              tel.fresh_hz,tel.suppressed_pct);
                fill_round(dc,{12,y,panel_w_-12,y+89},6,RGB(12,16,22),RGB(44,54,72));
                text({22,y+4,panel_w_-22,y+24},to_wide(delivery),font_body_,accent);
                text({22,y+24,panel_w_-22,y+44},to_wide(work),font_body_,RGB(215,226,244));
                text({22,y+44,panel_w_-22,y+64},to_wide(supply+energy),font_body_,RGB(154,223,193));
                text({22,y+64,panel_w_-22,y+84},to_wide(source),font_body_,muted);
            }
            if(page_==BtnKind::Capture) {
                const char* timing[]={"System uses the Windows update interval.",
                    "Async requests 1 ms. Sync uses system timing.",
                    "Both Sync and Async request 1 ms.",
                    "Adaptive limits high rates on battery.",
                    "Eco limits high rates on AC and battery."};
                int mode=std::clamp(tel.wgc_policy,0,4);
                if(hover_idx_>=0 && hover_idx_<int(buttons_.size()) &&
                   buttons_[hover_idx_].kind==BtnKind::WindowInterval) mode=buttons_[hover_idx_].param;
                const int y=info_top_;
                text({13,y,383,y+20},to_wide(timing[mode]),font_body_,accent);
                fill_round(dc,{12,y+27,384,y+100},6,RGB(12,16,22),RGB(44,54,72));
                const char* modes[]={"Auto","WGC","DXGI"};
                text({20,y+32,376,y+52},to_wide(std::string("Requested ")+modes[std::clamp(tel.capture_mode,0,2)]+
                     "    "+tel.capture_target),font_body_,muted);
                text({20,y+52,376,y+72},to_wide(tel.capture_detail),font_body_,RGB(219,232,247));
                text({20,y+72,376,y+92},to_wide(tel.capture_error.empty()?"No capture errors":"Last error   "+tel.capture_error),
                    font_small_,tel.capture_error.empty()?muted:RGB(255,190,118));
            }
        }
        const int deadline = hooks_.get_deadline ? hooks_.get_deadline() : 0;
        const bool local_motion = hooks_.get_local_motion && hooks_.get_local_motion();
        if (!compact_ && page_==BtnKind::Tools && hooks_.get_deadline && hooks_.set_deadline) {
            using State = overlay_extras::DeadlineState;
            const wchar_t* status = L"BURST";
            COLORREF color = RGB(160, 185, 208);
            if (!deadline) status = L"Off";
            else if (!is_on || tel.family_switching) status = L"Paused";
            else if (tiled) status = L"Tiled";
            else if (!is_sync) status = L"Async";
            else if (tel.deadline_state == State::Idle) status = L"Idle";
            else if (tel.deadline_state == State::Unavailable) status = L"N/A";
            else if (tel.deadline_state == State::Duty) {
                status = L"Duty"; color = RGB(104, 232, 162);
            } else if (tel.deadline_state == State::Fallback) {
                status = L"Fallback"; color = RGB(255, 190, 68);
            }
            SetTextColor(dc, color);
            SelectObject(dc, font_small_);
            DrawTextW(dc, status, -1, &rc_deadline_status_, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        }

        // Buttons
        for (int i = 0; i < int(buttons_.size()); ++i) {
            const auto& b = buttons_[size_t(i)];
            const bool hov = (i == hover_idx_);
            const bool motion_button = b.kind == BtnKind::ToggleLocalMotion;
            const bool focus_check=b.kind==BtnKind::Foveation;
            const bool checkbox = focus_check || motion_button || b.kind == BtnKind::ToggleSync || b.kind == BtnKind::ToggleDeadline;
            const bool checked = b.kind==BtnKind::Foveation ? focus.enabled :
                motion_button ? local_motion : b.kind == BtnKind::ToggleSync ? is_sync : deadline > 0;
            COLORREF bg = hov ? RGB(44, 56, 76) : RGB(30, 38, 52);
            COLORREF bd = hov ? RGB(105, 130, 170) : RGB(56, 68, 90);
            COLORREF fg = RGB(225, 234, 248);
            std::string label = b.text;

            if (b.kind==BtnKind::FoldStrip) {
                const bool up=!(folded_&b.param);
                if(up && b.param==1) label+=lens_.scale==3?" 3x":" 1x";
                keycap(dc,b.rc,up?RGB(17,27,41):RGB(57,67,87),RGB(130,147,168),up);
                const int x=b.rc.left+5;
                auto led=up?(b.param==1?RGB(99,241,255):RGB(163,246,102)):RGB(118,126,143);
                bar({x,13,x+4,21},led);
                bar({x,13,x+4,14},RGB(227,247,255));
                RECT rc=b.rc; rc.left+=9;
                text(rc,to_wide(label),font_small_,hov?RGB(255,255,255):up?led:fg,DT_CENTER);
                continue;
            }
            if (!compact_ && tab(b.kind)) {
                const bool current=page_==b.kind;
                if(hov) bar(b.rc,RGB(30,43,57));
                if(current) bar({b.rc.left,154+grip_h,b.rc.right,157+grip_h},accent);
                RECT rc=b.rc;
                rc.bottom-=3;
                text(rc,to_wide(label),current?font_bold_:font_body_,current?accent:hov?RGB(242,247,255):muted,DT_CENTER);
                const bool marked=(b.kind==BtnKind::Fovea && focus.enabled) ||
                    (b.kind==BtnKind::Image && hooks_.get_image && hooks_.get_image().active()) ||
                    (b.kind==BtnKind::Capture && tel.capture_denied);
                if (marked && !current)
                    bar({rc.right-6,rc.top+4,rc.right-2,rc.top+8},b.kind==BtnKind::Capture?RGB(253,159,98):accent);
                continue;
            }
            if (b.kind==BtnKind::Slider) {
                if(b.param==5) label="Width";
                if(b.param==6) label="Height";
                const auto t=hooks_.get_image ? hooks_.get_image() : overlay_extras::ImageTuning{};
                const int values[]={str_pct,t.lighting,t.color,t.detail,t.highlights,focus.width,focus.height,focus.x,focus.y};
                const int v=values[b.param], maxval=slider_max(b.param,focus), minval=slider_min(b.param,maxval);
                const int left=track_left(b), right=b.rc.right-48, cy=(b.rc.top+b.rc.bottom)/2;
                const int x=left+MulDiv(v-minval,right-left,maxval-minval);
                const bool active=hov || drag_==i;
                fill_round(dc,b.rc,5,active?RGB(32,48,65):RGB(22,31,44),RGB(53,69,89));
                fill_round(dc,{left,cy-2,right,cy+2},2,RGB(68,83,101),RGB(68,83,101));
                if (x>left) fill_round(dc,{left,cy-2,x,cy+2},2,RGB(94,184,242),RGB(94,184,242));
                if (maxval==150) {
                    int tick=left+MulDiv(100,right-left,150);
                    fill_round(dc,{tick-1,cy-5,tick+1,cy+5},1,RGB(135,210,184),RGB(135,210,184));
                }
                keycap(dc,{x-6,cy-8,x+7,cy+8},RGB(112,140,170),RGB(220,242,255));
                for(int z=-2;z<=2;z+=2) bar({x+z,cy-4,x+z+1,cy+4},RGB(35,54,75));
                SelectObject(dc,compact_?font_small_:font_body_);
                SetTextColor(dc,RGB(226,236,248));
                RECT name{b.rc.left+7,b.rc.top,left-5,b.rc.bottom};
                DrawTextW(dc,to_wide(label).c_str(),-1,&name,DT_LEFT|DT_VCENTER|DT_SINGLELINE);
                RECT value{right+5,b.rc.top,b.rc.right-5,b.rc.bottom};
                SetTextColor(dc,RGB(148,215,255));
                DrawTextW(dc,(std::to_wstring(v)+L"%").c_str(),-1,&value,DT_RIGHT|DT_VCENTER|DT_SINGLELINE);
                continue;
            }
            if (b.kind==BtnKind::WindowInterval) {
                if (b.param==tel.wgc_policy) {
                    bg=RGB(22,66,84); bd=RGB(70,189,222); fg=RGB(172,243,255);
                }
            } else if (b.kind==BtnKind::PreviewInput || b.kind==BtnKind::Outline) {
                const bool preview=b.kind==BtnKind::PreviewInput;
                if (!b.param) {
                    RECT rc{12,b.rc.top,b.rc.left-3,b.rc.bottom};
                    SelectObject(dc,font_body_);
                    SetTextColor(dc,RGB(166,190,211));
                    DrawTextW(dc,preview ? L"Preview" : L"Outline",-1,&rc,DT_LEFT|DT_VCENTER|DT_SINGLELINE);
                }
                const bool enabled=view_available(cur_p,focus,b);
                if (!enabled) fg=RGB(118,132,150);
                else if ((preview ? focus.preview : focus.outline)==b.param) {
                    const bool amber=b.param==2;
                    bg=amber ? RGB(85,56,22) : RGB(22,66,84);
                    bd=amber ? RGB(255,181,68) : RGB(70,189,222);
                    fg=amber ? RGB(255,215,167) : RGB(172,243,255);
                }
            } else if (b.kind==BtnKind::ResetFocus) {
                label="Reset";
            } else if (b.kind==BtnKind::SingleMode) {
                if (!b.param) {
                    RECT rc{12,b.rc.top,b.rc.left-4,b.rc.bottom};
                    SelectObject(dc,font_body_);
                    SetTextColor(dc,RGB(166,190,211));
                    DrawTextW(dc,L"1x  Grid",-1,&rc,DT_LEFT|DT_VCENTER|DT_SINGLELINE);
                }
                label=label.substr(3);
                if (int(focus.single)==b.param) {
                    bg=RGB(22,66,84); bd=RGB(70,189,222); fg=RGB(172,243,255);
                }
            } else if (b.kind==BtnKind::PairMode) {
                if (b.param==1 || b.param==4) {
                    RECT rc{12,b.rc.top,b.rc.left-4,b.rc.bottom};
                    SelectObject(dc,font_body_);
                    SetTextColor(dc,RGB(166,190,211));
                    DrawTextW(dc,b.param==1 ? L"2x  First pass" : L"2x  Both",-1,&rc,DT_LEFT|DT_VCENTER|DT_SINGLELINE);
                }
                if (int(focus.pair)==b.param) {
                    bg=RGB(22,66,84); bd=RGB(70,189,222); fg=RGB(172,243,255);
                }
                if (!pair_available(cur_p,focus,b.param)) fg=RGB(118,132,150);
            } else if (b.kind==BtnKind::Capture && compact_) {
                label=tel.toast_text.empty()?tel.capture_status:tel.toast_text;
            } else if (b.kind==BtnKind::CurrentPreset) {
                label=compact_ ? (cur_f>=0 && cur_f<int(families_.size()) ?
                    families_[cur_f].short_label+"   " : "")+active_short : active_lbl;
                bg=hov?RGB(34,53,74):RGB(22,33,46);
                fg=active_is_2x?RGB(255,205,124):accent;
            } else if (b.kind==BtnKind::RestoreImage && !have_stored_image_) {
                fg=RGB(130,146,170);
            } else if (b.kind==BtnKind::CaptureAction && b.param>=int(HexEnTray::AutoCapture) &&
                       b.param-int(HexEnTray::AutoCapture)==tel.capture_mode) {
                bg=RGB(22,66,84); bd=RGB(70,189,222);
            } else if (b.kind == BtnKind::Close) {
                bg = hov ? RGB(165, 48, 58) : RGB(40, 48, 64);
                bd = hov ? RGB(220, 90, 100) : RGB(68, 78, 98);
            } else if (b.kind == BtnKind::ToggleMini) {
                bg = hov ? RGB(52, 76, 108) : RGB(40, 48, 64);
                bd = hov ? RGB(112, 186, 240) : RGB(68, 78, 98);
            } else if (b.kind==BtnKind::Models) {
                label=cur_f>=0 && cur_f<int(families_.size()) ? families_[cur_f].short_label : "Models";
                label+=page_==BtnKind::Models?"   ^":"   \xe2\x96\xbe";
                if(page_==BtnKind::Models) { fg=accent; bd=RGB(70,189,222); }
            } else if (b.kind==BtnKind::ModelPage) {
                if ((b.param<0 && !model_page_) || (b.param>0 &&
                    (model_page_+1)*models_per_page>=int(families_.size()))) fg=RGB(118,132,150);
            } else if (b.kind == BtnKind::Family) {
                const bool sel = (b.param == cur_f);
                if (sel) {
                    bg = RGB(22,66,84);
                    bd = RGB(70,189,222);
                    fg = RGB(255, 255, 255);
                }
            } else if (b.kind == BtnKind::Preset) {
                const bool sel = (b.param == cur_p);
                const bool is2 = (b.param >= 0 && b.param < int(presets_.size()) && presets_[size_t(b.param)].is_2x);
                if (sel) {
                    bg = is2 ? RGB(79,57,27) : RGB(22,66,84);
                    bd = is2 ? RGB(236,177,89) : RGB(70,189,222);
                    fg = RGB(255, 255, 255);
                }
            } else if (b.kind == BtnKind::ToggleEnabled) {
                label = is_on ? "Effect: ON" : "Effect: OFF";
                bg = is_on ? RGB(22, 92, 54) : RGB(112, 34, 42);
                bd = is_on ? RGB(72, 210, 130) : RGB(225, 92, 102);
            } else if (checkbox) {
                bg = checked ? RGB(22,55,71) : (hov ? RGB(44, 56, 76) : RGB(30, 38, 52));
                bd = checked ? RGB(63,140,168) : (hov ? RGB(105, 130, 170) : RGB(68, 82, 106));
                fg = checked ? RGB(255, 255, 255) : RGB(215, 226, 244);
            } else if (b.kind == BtnKind::DeadlineRate) {
                label = std::to_string(deadline ? deadline : last_deadline_hz_) + " Hz";
            } else if (b.kind == BtnKind::ToggleNative) {
                label = is_nat ? "RGB-JBU" : "Bilinear";
                label = "Filter   " + label;
            } else if (b.kind == BtnKind::CycleBoost) {
                char bb[32];
                std::snprintf(bb, sizeof(bb), "Boost %.2fx", bst);
                label = bb;
            } else if (b.kind == BtnKind::CycleSplit) {
                static constexpr const char* kSplitLbl[6] = {
                    "Split: OFF", "Split: 50%", "Split: 25%", "Split: 75%", "Split: Cursor", "Split: Loupe"
                };
                const int sm = std::clamp(split_m, 0, 5);
                label = kSplitLbl[sm];
                if (sm > 0) {
                    bg = (sm >= 4) ? RGB(24, 96, 118) : RGB(22, 84, 108);
                    bd = (sm >= 4) ? RGB(110, 236, 255) : RGB(82, 218, 255);
                    fg = RGB(255, 255, 255);
                }
            } else if (b.kind == BtnKind::ToggleAuto) {
                label = is_auto ? (hooks_.calibrated && hooks_.calibrated() ? "Auto: CAL" : "Auto: ON") : "Auto: OFF";
                if (is_auto) {
                    bg = RGB(24, 92, 64);
                    bd = RGB(84, 224, 154);
                    fg = RGB(255, 255, 255);
                }
            } else if (b.kind == BtnKind::ToggleHudGuard) {
                label = is_hud ? "HUD: ON" : "HUD: OFF";
                if (is_hud) {
                    bg = RGB(30, 82, 118);
                    bd = RGB(102, 206, 255);
                    fg = RGB(255, 255, 255);
                }
            } else if (b.kind == BtnKind::CycleXray) {
                static constexpr const char* kXrayLbl[3] = {"X-Ray: OFF", "X-Ray: Dlt", "X-Ray: Heat"};
                const int xm = std::clamp(xray_m, 0, 2);
                label = kXrayLbl[xm];
                if (xm > 0) {
                    bg = (xm == 1) ? RGB(92, 54, 120) : RGB(126, 72, 22);
                    bd = (xm == 1) ? RGB(196, 138, 255) : RGB(255, 186, 78);
                    fg = RGB(255, 255, 255);
                }
            } else if (b.kind == BtnKind::SnapPng) {
                label = "Snap PNG";
                bg = hov ? RGB(44, 88, 106) : RGB(30, 50, 66);
                bd = hov ? RGB(106, 220, 255) : RGB(68, 114, 144);
            } else if (b.kind == BtnKind::PinApp) {
                if (tel.current_app_exe.empty()) {
                    label = "Focus a game to pin its settings";
                    fg = RGB(150, 162, 184);
                } else if (tel.current_app_pinned) {
                    label = "Unpin settings for " + tel.current_app_exe;
                    bg = RGB(22, 82, 64);
                    bd = RGB(88, 220, 162);
                    fg = RGB(240, 255, 248);
                } else {
                    label = "Pin settings for " + tel.current_app_exe;
                    bg = hov ? RGB(44, 62, 88) : RGB(28, 38, 54);
                    bd = hov ? RGB(114, 158, 212) : RGB(62, 78, 104);
                }
            }

            const bool display=b.kind==BtnKind::CurrentPreset || (b.kind==BtnKind::Capture && compact_);
            if(display) { bg=RGB(4,14,19); fg=active_is_2x?RGB(255,198,92):RGB(164,250,114); }
            keycap(dc,b.rc,bg,bd,display);
            if(display && !compact_) {
                for(int q=0;q<5;++q) {
                    int x=b.rc.left+10+q*4;
                    int h=is_on ? 3+std::clamp(int(tel.fresh_hz/6)-2*std::abs(q-2),0,10) : 2;
                    for(int z=0;z<h;z+=3)
                        bar({x,b.rc.bottom-7-z,x+3,b.rc.bottom-5-z},is_on?fg:muted);
                }
            }
            if (b.kind==BtnKind::Family) {
                const bool selected=b.param==cur_f;
                text({b.rc.left+12,b.rc.top,b.rc.right-86,b.rc.bottom},to_wide(label),
                    selected?font_bold_:font_body_,fg);
                text({b.rc.right-85,b.rc.top,b.rc.right-12,b.rc.bottom},
                    selected?L"Active":L"Switch",font_body_,selected?accent:muted,DT_RIGHT);
                continue;
            }
            if (checkbox) {
                const int cy = (b.rc.top + b.rc.bottom) / 2;
                const RECT cb{b.rc.left + 11, cy - 7, b.rc.left + 25, cy + 7};
                fill_round(dc, cb, 3,
                           checked ? RGB(38, 142, 168) : RGB(14, 18, 26),
                           checked ? RGB(154, 228, 255) : RGB(118, 136, 164));
                if (checked) {
                    HPEN cpen = CreatePen(PS_SOLID, 2, RGB(255, 255, 255));
                    HGDIOBJ ocp = SelectObject(dc, cpen);
                    MoveToEx(dc, cb.left + 3, cb.top + 7, nullptr);
                    LineTo(dc, cb.left + 6, cb.top + 10);
                    LineTo(dc, cb.left + 11, cb.top + 4);
                    SelectObject(dc, ocp);
                    DeleteObject(cpen);
                }
                SelectObject(dc, checked ? font_bold_ : font_body_);
                SetTextColor(dc, fg);
                RECT rcb{cb.right + 6, b.rc.top, b.rc.right - 4, b.rc.bottom};
                const wchar_t* caption = b.kind == BtnKind::ToggleSync ? L"Sync" : L"NPU deadline";
                if (focus_check) caption=L"Foveated NR";
                if (motion_button) {
                    caption = compact_ ? (tiled || is_sync ? L"Motion (paused)" : L"Local motion") :
                              tiled ? L"Local motion (paused for stills)" :
                              is_sync ? L"Local motion (uncheck Sync to use)" : L"Local motion compensation";
                }
                DrawTextW(dc, caption, -1, &rcb, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
                continue;
            }
            const bool bold_sel = (b.kind == BtnKind::Preset && b.param == cur_p) ||
                                  (b.kind == BtnKind::Family && b.param == cur_f);
            const bool compact_btn = (b.kind==BtnKind::WindowInterval || b.kind == BtnKind::ToggleAuto || b.kind == BtnKind::ToggleHudGuard ||
                                      b.kind == BtnKind::CycleXray || b.kind == BtnKind::SnapPng ||
                                      b.kind == BtnKind::PinApp);
            SelectObject(dc, display?font_display_:bold_sel ? font_bold_ : (compact_btn ? font_small_ : font_body_));
            SetTextColor(dc, fg);
            std::wstring wl = to_wide(label);
            RECT rtxt = b.rc;
            if (display && !compact_) {
                rtxt.left+=30; rtxt.right-=8;
                SIZE width{};
                GetTextExtentPoint32W(dc,wl.c_str(),int(wl.size()),&width);
                if (width.cx>rtxt.right-rtxt.left) SelectObject(dc,font_body_);
            }
            if (!b.sub.empty()) {
                rtxt.left += 8;
                DrawTextW(dc, wl.c_str(), -1, &rtxt, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
                SelectObject(dc, font_small_);
                SetTextColor(dc, (b.param == cur_p) ? RGB(230, 238, 250) : RGB(138, 152, 174));
                RECT rsub = b.rc;
                rsub.right -= 7;
                std::wstring wsub = to_wide(b.sub);
                DrawTextW(dc, wsub.c_str(), -1, &rsub, DT_RIGHT | DT_VCENTER | DT_SINGLELINE);
            } else {
                rtxt.left += 3;
                rtxt.right -= 3;
                DrawTextW(dc, wl.c_str(), -1, &rtxt, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
            }
        }

        // Footer hint
        SelectObject(dc, font_small_);
        SetTextColor(dc, RGB(124, 138, 162));
        RECT rf{8, y_footer_, panel_w_ - 8, panel_h_ - 4};
        const auto hint=page_==BtnKind::Fovea ? pair_hint(cur_p,focus) : std::wstring{};
        std::wstring footer=compact_ ? to_wide(active_short+"    "+std::to_string(int(tel.fps+.5))+" FPS    "+(is_sync?"Sync":"Async"))
            : page_==BtnKind::Fovea ? (
                tiled ? L"Paused   /   tiled still preset" :
                !hint.empty() ? hint :
                !focus.enabled ? L"Enable Foveated NR to use these settings" :
                !is_sync && !active_is_2x ? L"Async   /   choose a 2x preset and a First pass mode" :
                !is_sync && !foveated::first_only(focus.pair) ? L"Uniform   /   Async supports the First pass row" :
                active_is_2x && focus.pair==foveated::Pair::Off ? L"2x uniform   /   select a mode in either row" :
                active_is_2x && focus.pair==foveated::Pair::Dense && (focus.width>65 || focus.height>65) ?
                    L"Dense paused   /   reduce both axes to 65% or less" :
                !is_on && !lens_.shown() ? L"Enable Effect or Lens to check the working grid" :
                !focused && !active_is_2x && focus.single!=foveated::Single::Step ?
                    L"Uniform   /   choose 448 or 512 with the target installed" :
                !focused ? L"Uniform   /   no compatible smaller grid for this mode" :
                active_is_2x ? to_wide((focus.preview==2 ? "Input 2    " : focus.preview ? "Input 1    " : is_sync ? "Grids  " : local_motion ? "Async + motion   " : "Async   ")+tel.pair_grids+"     Center  "+tel.pair_center) :
                focus.preview ? L"Packed input preview   /   snapshots stay clean" :
                !tel.protected_center.empty() ? to_wide("Protected center   "+tel.protected_center+"    /    adaptive edges") :
                L"Center protected   /   edges use fewer samples")
            : page_==BtnKind::Image ? L"Store A keeps the four tuning values in memory"
            : page_==BtnKind::Tools ? L"Local motion uses Async. NPU deadline uses Sync."
            : page_==BtnKind::Models ? L"Select a model to return to Presets"
            : page_==BtnKind::Capture ? (tel.shortcut_failures ? L"Shortcut unavailable. Use the tray menu." :
                L"Try borderless windowed mode if the effect is missing")
            : to_wide(tel.capture_status.empty() ? "Insert   Menu      Ctrl+Alt+N   Mini      Ctrl+Alt+F12   Exit" : tel.capture_status);
        if(hover_idx_>=0 && hover_idx_<int(buttons_.size())) {
            const auto& b=buttons_[hover_idx_];
            switch (b.kind) {
                case BtnKind::FoldStrip:
                    footer=b.param==1 ? L"Lens cycles 1x, 3x and off. Right-click glass to hide." :
                                        L"Show or hide the scrolling display";
                    break;
                case BtnKind::DockLens:
                    footer=L"Drag glass to float. Double-click it to dock.";
                    break;
                case BtnKind::Slider: footer=L"Drag to adjust. Right-click to reset this slider."; break;
                case BtnKind::ToggleSync: footer=is_sync ? L"Uncheck for Async and Local motion" :
                    L"Sync waits for the correction before display"; break;
                case BtnKind::ToggleAuto: footer=L"Auto chooses a preset. Picking one turns Auto off."; break;
                case BtnKind::CurrentPreset: footer=L"Open the preset list"; break;
                case BtnKind::Tools: footer=L"Live performance, power, TOPS/W and inspection"; break;
                case BtnKind::Models: footer=L"Switch the active model"; break;
                case BtnKind::ToggleDeadline: footer=L"Allow lower NPU power when Sync has time to spare"; break;
                case BtnKind::CycleSplit: footer=L"Cycle comparisons, cursor wipe and loupe"; break;
                case BtnKind::ToggleNative: footer=L"Switch between RGB-JBU and bilinear filtering"; break;
                case BtnKind::ToggleHudGuard: footer=L"Protect bright interface text from the neural edit"; break;
                case BtnKind::Preset:
                    if(!presets_[b.param].label.empty()) footer=to_wide(presets_[b.param].label);
                    break;
                default: break;
            }
        }
        DrawTextW(dc, footer.c_str(), -1, &rf,
                  DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);

        BitBlt(screen_dc, 0, 0, panel_w_, panel_h_, dc, 0, 0, SRCCOPY);
        SelectObject(dc, old_bmp);
        DeleteObject(bmp);
        DeleteDC(dc);
        last_paint_sig_ = build_paint_signature();
    }

    static LRESULT CALLBACK wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        if (msg == WM_NCCREATE) {
            auto* cs = reinterpret_cast<CREATESTRUCTW*>(lp);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
            return DefWindowProcW(hwnd, msg, wp, lp);
        }
        auto* self = reinterpret_cast<OverlayControlPanel*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        if (!self) return DefWindowProcW(hwnd, msg, wp, lp);

        switch (msg) {
            case WM_MOUSEACTIVATE:
                return MA_NOACTIVATE;
            case WM_SETCURSOR:
                if(LOWORD(lp)==HTCAPTION) { SetCursor(LoadCursorW(nullptr,IDC_SIZEALL)); return TRUE; }
                return DefWindowProcW(hwnd,msg,wp,lp);
            case WM_NCHITTEST: {
                POINT pt{short(LOWORD(lp)), short(HIWORD(lp))};
                ScreenToClient(hwnd, &pt);
                if (self->mini_mode_) {
                    return (self->hit_test(pt) < 0) ? HTCAPTION : HTCLIENT;
                }
                if (pt.y >= 0 && pt.y < 38+grip_h && self->hit_test(pt) < 0) {
                    return HTCAPTION; // Drag anywhere in title bar
                }
                return HTCLIENT;
            }
            case WM_NCLBUTTONDBLCLK:
                if (wp == HTCAPTION) {
                    const bool nm = !self->mini_mode_;
                    self->set_mini_mode(nm);
                    if (self->hooks_.set_mini) self->hooks_.set_mini(nm);
                    return 0;
                }
                return DefWindowProcW(hwnd, msg, wp, lp);
            case WM_MOUSEMOVE: {
                POINT pt{short(LOWORD(lp)), short(HIWORD(lp))};
                if (self->drag_>=0) { self->update_drag(pt.x); return 0; }
                int h = self->hit_test(pt);
                if (h != self->hover_idx_) {
                    self->hover_idx_ = h;
                    InvalidateRect(hwnd, nullptr, FALSE);
                }
                TRACKMOUSEEVENT tme{sizeof(tme), TME_LEAVE, hwnd, 0};
                TrackMouseEvent(&tme);
                return 0;
            }
            case WM_MOUSELEAVE:
                if (self->hover_idx_ != -1) {
                    self->hover_idx_ = -1;
                    InvalidateRect(hwnd, nullptr, FALSE);
                }
                return 0;
            case WM_RBUTTONDOWN:
                self->reset_slider(self->hit_test({short(LOWORD(lp)),short(HIWORD(lp))}));
                return 0;
            case WM_LBUTTONDOWN: {
                POINT pt{short(LOWORD(lp)), short(HIWORD(lp))};
                int idx = self->hit_test(pt);
                if (idx >= 0) self->handle_click(idx);
                self->update_drag(pt.x);
                return 0;
            }
            case WM_LBUTTONUP:
                self->update_drag(short(LOWORD(lp)));
                self->finish_drag();
                return 0;
            case WM_CAPTURECHANGED:
            case WM_CANCELMODE:
                self->finish_drag();
                return 0;
            case PanelStrip::dock_change:
                if(wp) self->lens_.set_docked(!self->lens_.docked);
                self->reflow();
                return 0;
            case PanelStrip::fold:
                self->toggle_strip(int(wp));
                return 0;
            case WM_DISPLAYCHANGE:
                if(self->hwnd_) self->reflow();
                return 0;
            case WM_MOVING:
                self->fit_panel(*reinterpret_cast<RECT*>(lp));
                return TRUE;
            case WM_MOVE:
                if(self->lens_.shown()) self->lens_.place();
                if(self->marquee_.shown()) self->marquee_.place();
                return 0;
            case WM_EXITSIZEMOVE: {
                self->sync_strips();
                RECT wr{};
                if (GetWindowRect(hwnd, &wr) && self->hooks_.on_move) {
                    self->hooks_.on_move(int(wr.left), int(wr.top));
                }
                return 0;
            }
            case WM_TIMER:
                if (wp == kRefreshTimerId) {
                    self->refresh_timer_ticks_.fetch_add(1, std::memory_order_relaxed);
                    if (self->visible_) {
                        if (self->shows_power() && (self->visible_tick_div_++ % 4u) == 0u && self->hooks_.on_visible_tick) {
                            self->hooks_.on_visible_tick();
                        }
                        self->update_strips();
                        if (self->build_paint_signature() != self->last_paint_sig_) {
                            InvalidateRect(hwnd, nullptr, FALSE);
                        }
                    }
                }
                return 0;
            case WM_ERASEBKGND:
                return 1;
            case WM_PAINT: {
                PAINTSTRUCT ps{};
                HDC hdc = BeginPaint(hwnd, &ps);
                self->paint(hdc);
                EndPaint(hwnd, &ps);
                return 0;
            }
            default:
                return DefWindowProcW(hwnd, msg, wp, lp);
        }
    }

    HWND hwnd_ = nullptr;
    bool visible_ = false;
    bool mini_mode_ = false;
    bool stop_timer_when_hidden_ = true;
    bool timer_active_ = false;
    uint32_t visible_tick_div_ = 0;
    std::atomic<uint64_t> refresh_timer_ticks_{0};
    int panel_w_ = 356;
    int panel_h_ = 360;
    int y_footer_ = 330;
    int hover_idx_ = -1;
    std::vector<LadderPreset> presets_;
    std::vector<ModelFamilyTab> families_;
    std::vector<Button> buttons_;
    PanelHooks hooks_;
    int last_deadline_hz_ = overlay_extras::default_deadline_hz;
    RECT rc_deadline_status_{};
    HFONT font_display_=nullptr;
    HFONT font_title_ = nullptr;
    HFONT font_body_ = nullptr;
    HFONT font_bold_ = nullptr;
    HFONT font_small_ = nullptr;
    std::string last_paint_sig_;
};

}  // namespace unified_panel
