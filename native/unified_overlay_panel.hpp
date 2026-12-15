#pragma once

// Sleek Interactive Real-Time 1x & 2x Ladder + Model Family Switcher Control Panel for Universal Hexagon Overlay.
// Features:
//   - Toggle Show/Hide anytime via Insert or Ctrl+Alt+M (WDA_EXCLUDEFROMCAPTURE so DLSS 5 never captures it!)
//   - Draggable dark-translucent topmost bar (WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_LAYERED)
//   - Live clickable Model Family tabs (Preset B <-> Preset A <-> User Bundles <-> Student V8, or Ctrl+Alt+F5)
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
    double fps = 0.0;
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
    double npu_watts = -1.0;
    double soc_watts = -1.0;
    int ac = -1, battery = -1;
    std::string current_app_exe;
    bool current_app_pinned = false;
    std::string toast_text;
};

struct PanelHooks {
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
        families_ = families;
        hooks_ = std::move(hooks);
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

        SetLayeredWindowAttributes(hwnd_, 0, 238, LWA_ALPHA);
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
        font_small_ = CreateFontW(-11, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                                  DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                  CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Segoe UI");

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
        if (hwnd_) {
            if (timer_active_) {
                KillTimer(hwnd_, kRefreshTimerId);
                timer_active_ = false;
            }
            DestroyWindow(hwnd_);
            hwnd_ = nullptr;
        }
        if (font_title_) { DeleteObject(font_title_); font_title_ = nullptr; }
        if (font_body_)  { DeleteObject(font_body_);  font_body_ = nullptr; }
        if (font_bold_)  { DeleteObject(font_bold_);  font_bold_ = nullptr; }
        if (font_small_) { DeleteObject(font_small_); font_small_ = nullptr; }
    }

    void show(bool vis) {
        if (!hwnd_) return;
        if (!vis) finish_drag();
        visible_ = vis;
        if (vis) {
            if (stop_timer_when_hidden_ && !timer_active_) {
                SetTimer(hwnd_, kRefreshTimerId, 250, nullptr);
                timer_active_ = true;
            }
            visible_tick_div_ = 1;
            if (hooks_.on_visible_tick) hooks_.on_visible_tick();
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
    bool compact_ = false, image_open_ = false, capture_open_ = false, fovea_open_ = false;
    foveated::Settings pending_focus_{};
    int capture_width_=0,capture_height_=0;
    int drag_ = -1;
    overlay_extras::ImageTuning stored_image_{};
    bool have_stored_image_ = false;
    bool models_open_ = false;
    bool tools_open_ = false;
    void reflow() {
        finish_drag();
        last_paint_sig_.clear();
        hover_idx_ = -1;
        layout_buttons();
        if (hwnd_) {
            RECT wr{};
            GetWindowRect(hwnd_, &wr);
            MONITORINFO mi{sizeof(mi)};
            if (GetMonitorInfoW(MonitorFromWindow(hwnd_, MONITOR_DEFAULTTONEAREST), &mi)) {
                const RECT& area = mi.rcWork;
                wr.left = std::max(area.left, std::min(wr.left, area.right - panel_w_));
                wr.top = std::max(area.top, std::min(wr.top, area.bottom - panel_h_));
            }
            SetWindowPos(hwnd_, HWND_TOPMOST, wr.left, wr.top, panel_w_, panel_h_,
                         SWP_NOACTIVATE | (visible_ ? SWP_SHOWWINDOW : SWP_HIDEWINDOW));
            if (visible_) {
                SetWindowDisplayAffinity(hwnd_, WDA_EXCLUDEFROMCAPTURE);
                InvalidateRect(hwnd_, nullptr, FALSE);
            }
        }
    }

    static constexpr UINT_PTR kRefreshTimerId = 201;

    enum class BtnKind {
        Close,
        ToggleMini,
        Compact, StepPreset, CurrentPreset, Image, Capture, CaptureAction, WindowInterval,
        Slider, ResetImage, StoreImage, RestoreImage,
        Fovea, Foveation, PairMode, PreviewInput, Outline, ResetFocus,
        Models,
        Tools,
        Family,
        Preset,
        ToggleEnabled,
        ToggleSync,
        ToggleDeadline,
        DeadlineRate,
        ToggleNative,
        StrengthDown,
        StrengthUp,
        CycleBoost,
        CycleSplit,
        ToggleAuto,
        ToggleHudGuard,
        ToggleLocalMotion,
        CycleXray,
        SnapPng,
        PinApp,
    };

    struct Button {
        RECT rc{};
        BtnKind kind = BtnKind::Preset;
        int param = 0;
        std::string text;
        std::string sub;
    };

    void layout_buttons() {
        buttons_.clear();
        if (mini_mode_) {
            panel_w_ = 244;
            panel_h_ = 28;
            buttons_.push_back({{216, 3, 240, 25}, BtnKind::ToggleMini, 0, "+", ""});
            return;
        }

        panel_w_ = compact_ ? 284 : 396;
        y_1x_header_ = y_2x_header_ = y_ctrl_header_ = -1;
        rc_strength_lbl_ = rc_deadline_status_ = {};
        const int pad = 12;
        const int col_gap = 8;
        const int inner_w = panel_w_ - pad * 2;
        const int col2_w = (inner_w - col_gap) / 2;

        // Mini-collapse + Close buttons in header bar
        buttons_.push_back({{panel_w_ - 60, 6, panel_w_ - 36, 28}, BtnKind::ToggleMini, 0, "_", ""});
        buttons_.push_back({{panel_w_ - 32, 6, panel_w_ - 8, 28}, BtnKind::Close, 0, "X", ""});

        buttons_.push_back({{panel_w_-130,6,panel_w_-65,28},BtnKind::Compact,0,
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
            buttons_.push_back({{10,170,274,196},BtnKind::Capture,0,"Capture",""});
            y_footer_=200;
            panel_h_=224;
            return;
        }
        int y = 104;
        const bool multi = families_.size() > 1;
        const int count = multi ? 5 : 4;
        int col = 0;
        auto tab = [&](BtnKind kind, const char* name) {
            const int x0=pad+col*(inner_w+6)/count;
            const int x1=pad+(++col)*(inner_w+6)/count-6;
            buttons_.push_back({{x0,y,x1,y+26},kind,0,name,""});
        };
        if (multi) tab(BtnKind::Models,"Models");
        tab(BtnKind::Image,"Image");
        tab(BtnKind::Fovea,"Fovea");
        tab(BtnKind::Tools,"Tools");
        tab(BtnKind::Capture,"Capture");
        y += 34;
        if (image_open_ || capture_open_ || fovea_open_) {
            buttons_.push_back({{pad,y,pad+110,y+26},BtnKind::ToggleEnabled,0,"Effect",""});
            buttons_.push_back({{pad+116,y,pad+206,y+26},BtnKind::ToggleSync,0,"Sync",""});
            buttons_.push_back({{pad+212,y,pad+inner_w,y+26},BtnKind::CycleSplit,0,"Split",""});
            y += 36;
            if (fovea_open_) {
                buttons_.push_back({{pad,y,pad+36,y+26},BtnKind::StepPreset,-1,"<",""});
                buttons_.push_back({{pad+42,y,pad+inner_w-42,y+26},BtnKind::CurrentPreset,0,"Presets",""});
                buttons_.push_back({{pad+inner_w-36,y,pad+inner_w,y+26},BtnKind::StepPreset,1,">",""});
                y+=32;
                buttons_.push_back({{pad,y,pad+inner_w-111,y+28},BtnKind::Foveation,0,"Foveated NR",""});
                buttons_.push_back({{pad+inner_w-105,y,pad+inner_w,y+28},BtnKind::PairMode,0,"1x only",""});
                y+=34;
                if (hooks_.get_local_motion && hooks_.set_local_motion) {
                    buttons_.push_back({{pad,y,pad+inner_w,y+26},BtnKind::ToggleLocalMotion,0,"Local motion",""});
                    y+=32;
                }
                // Each row is a complete policy. Keep unavailable choices in place
                // so switching presets never moves the sliders under the cursor.
                const char* modes[]={"Step","Balanced","Dense","Step","Mixed","Fast"};
                for (int row=0;row<2;++row) {
                    for (int col=0;col<3;++col) {
                        const int x=pad+96+col*94, index=row*3+col;
                        buttons_.push_back({{x,y,x+88,y+26},BtnKind::PairMode,index+1,modes[index],""});
                    }
                    y+=31;
                }
                y+=3;
                const char* labels[]={"Center width","Center height","X offset","Y offset"};
                for (int i=0;i<4;++i) {
                    buttons_.push_back({{pad,y,pad+inner_w,y+32},BtnKind::Slider,5+i,labels[i],""});
                    y+=33;
                }
                auto views=[&](BtnKind kind,std::initializer_list<const char*> labels) {
                    const int left=pad+90, span=inner_w-90, n=int(labels.size());
                    int j=0;
                    for (auto label:labels) {
                        buttons_.push_back({{left+span*j/n,y,left+span*(j+1)/n-3,y+25},kind,j,label,""});
                        ++j;
                    }
                    y+=28;
                };
                views(BtnKind::PreviewInput,{"Output","Pass 1","Pass 2"});
                views(BtnKind::Outline,{"Off","P1","P2","Both"});
                buttons_.push_back({{pad,y,pad+inner_w,y+26},BtnKind::ResetFocus,0,"Reset center and views",""});
                y+=34;
                buttons_.push_back({{pad,y,pad+inner_w,y+26},BtnKind::PinApp,0,"Pin App",""});
                y+=32;
            } else if (image_open_) {
                const char* labels[]={"Strength","Lighting","Color","Detail","Highlight guard"};
                for (int i=0;i<5;++i) {
                    buttons_.push_back({{pad,y,pad+inner_w,y+32},BtnKind::Slider,i,labels[i],""});
                    y+=38;
                }
                buttons_.push_back({{pad,y,pad+116,y+27},BtnKind::CycleBoost,0,"Boost",""});
                buttons_.push_back({{pad+122,y,pad+242,y+27},BtnKind::ToggleNative,0,"Filter",""});
                buttons_.push_back({{pad+248,y,pad+inner_w,y+27},BtnKind::ToggleHudGuard,0,"HUD",""});
                y+=34;
                buttons_.push_back({{pad,y,pad+116,y+27},BtnKind::StoreImage,0,"Store A",""});
                buttons_.push_back({{pad+122,y,pad+242,y+27},BtnKind::RestoreImage,0,"Swap A/B",""});
                buttons_.push_back({{pad+248,y,pad+inner_w,y+27},BtnKind::ResetImage,0,"Reset tuning",""});
                y+=34;
                buttons_.push_back({{pad,y,pad+inner_w,y+26},BtnKind::PinApp,0,"Pin App",""});
                y+=34;
            } else {
                y+=91;
                auto action=[&](int x,int w,HexEnTray::Action a,const char* title) {
                    buttons_.push_back({{pad+x,y,pad+x+w,y+28},BtnKind::CaptureAction,int(a),title,""});
                };
                action(0,116,HexEnTray::AutoCapture,"Auto");
                action(122,120,HexEnTray::WindowsCapture,"WGC");
                action(248,124,HexEnTray::Duplication,"DXGI");
                y+=34;
                const char* intervals[]={"System","Async only","Always","Adaptive","Eco"};
                const int widths[]={70,88,68,78,52};
                int left=pad;
                for(int i=0;i<5;++i) {
                    buttons_.push_back({{left,y,left+widths[i],y+27},BtnKind::WindowInterval,i,intervals[i],""});
                    left+=widths[i]+4;
                }
                y+=33;
                action(0,180,HexEnTray::LockGame,"Lock in 3 seconds");
                action(186,186,HexEnTray::Monitor,"Whole display");
                y+=34;
                action(0,inner_w,HexEnTray::Retry,"Retry capture");
                y+=36;
            }
            y_footer_=y;
            panel_h_=y+26;
            return;
        }
        if (multi && models_open_) {
            const int cols = (families_.size() == 4) ? 2 : std::min(3, int(families_.size()));
            const int fam_w = (inner_w - col_gap * (cols - 1)) / cols;
            for (size_t k = 0; k < families_.size(); ++k) {
                const int col = int(k % size_t(cols));
                const int row = int(k / size_t(cols));
                const int x = pad + col * (fam_w + col_gap);
                const int by = y + row * 30;
                buttons_.push_back({{x, by, x + fam_w, by + 25}, BtnKind::Family, int(k), families_[k].short_label, ""});
            }
            y += int((families_.size() + size_t(cols) - 1) / size_t(cols)) * 30 + 6;
        }

        // Separate 1x and 2x presets
        std::vector<int> idx_1x, idx_2x;
        for (int i = 0; i < int(presets_.size()); ++i) {
            if (presets_[size_t(i)].is_2x) idx_2x.push_back(i);
            else idx_1x.push_back(i);
        }

        // One label per tile. The heading supplies the pass count, and the
        // current preset's full description remains in the status strip.
        const int col3_w = (inner_w - col_gap * 2) / 3;
        auto add_ladder = [&](const std::vector<int>& ids, int& header) {
            header = -1;
            if (ids.empty()) return;
            header = y;
            y += 20;
            const int cols = std::min(3, int(ids.size()));
            const int width = (inner_w - (cols-1)*col_gap) / cols;
            for (int k = 0; k < int(ids.size()); ++k) {
                const int index = ids[k];
                const auto& p = presets_[size_t(index)];
                std::string label = p.short_label.empty() ? p.id : p.short_label;
                if (label.rfind(p.is_2x ? "2x " : "1x ", 0) == 0) label.erase(0, 3);
                const auto split = label.find('>');
                if (split != std::string::npos)
                    label.replace(split, 1, " \xe2\x86\x92 ");
                const int x = pad + (k % cols) * (width + col_gap);
                const int by = y + (k / cols) * 32;
                buttons_.push_back({{x, by, x + width, by + 26}, BtnKind::Preset, index, label, ""});
            }
            y += ((int(ids.size()) + cols - 1) / cols) * 32 + 6;
        };
        add_ladder(idx_1x, y_1x_header_);
        add_ladder(idx_2x, y_2x_header_);

        y_ctrl_header_ = y;
        y += 20;

        // Mode toggles row (3 buttons)
        buttons_.push_back({{pad, y, pad + col3_w, y + 28}, BtnKind::ToggleEnabled, 0, "ON", ""});
        buttons_.push_back({{pad + col3_w + col_gap, y, pad + col3_w * 2 + col_gap, y + 28}, BtnKind::ToggleSync, 0, "SYNC", ""});
        buttons_.push_back({{pad + (col3_w + col_gap) * 2, y, pad + inner_w, y + 28}, BtnKind::ToggleNative, 0, "Fast", ""});
        y += 34;

        if (hooks_.get_deadline && hooks_.set_deadline) {
            buttons_.push_back({{pad, y, pad + col2_w, y + 26}, BtnKind::ToggleDeadline, 0, "NPU deadline", ""});
            buttons_.push_back({{pad + col2_w + col_gap, y, pad + col2_w + col_gap + 76, y + 26},
                                BtnKind::DeadlineRate, 0, "", ""});
            rc_deadline_status_ = {pad + col2_w + col_gap + 78, y, pad + inner_w, y + 26};
            y += 32;
        }

        // Strength (- / label / +) + Boost cycle + Split A/B/Cursor/Loupe
        buttons_.push_back({{pad, y, pad + 24, y + 26}, BtnKind::StrengthDown, 0, "-", ""});
        rc_strength_lbl_ = {pad + 27, y, pad + 111, y + 26};
        buttons_.push_back({{pad + 114, y, pad + 138, y + 26}, BtnKind::StrengthUp, 0, "+", ""});
        buttons_.push_back({{pad + 144, y, pad + 225, y + 26}, BtnKind::CycleBoost, 0, "Boost", ""});
        buttons_.push_back({{pad + 231, y, pad + inner_w, y + 26}, BtnKind::CycleSplit, 0, "Split", ""});
        y += 32;

        if (tools_open_) {
            // Extra tools row (4 buttons): Auto Governor | HUD Guard | X-Ray | Snap PNG
            const int gap4 = 6;
            const int col4_w = (inner_w - gap4 * 3) / 4;
            buttons_.push_back({{pad, y, pad + col4_w, y + 26}, BtnKind::ToggleAuto, 0, "Auto", ""});
            buttons_.push_back({{pad + (col4_w + gap4), y, pad + col4_w * 2 + gap4, y + 26}, BtnKind::ToggleHudGuard, 0, "HUD", ""});
            buttons_.push_back({{pad + (col4_w + gap4) * 2, y, pad + col4_w * 3 + gap4 * 2, y + 26}, BtnKind::CycleXray, 0, "X-Ray", ""});
            buttons_.push_back({{pad + (col4_w + gap4) * 3, y, pad + inner_w, y + 26}, BtnKind::SnapPng, 0, "Snap PNG", ""});
            y += 32;

            if (hooks_.get_local_motion && hooks_.set_local_motion) {
                buttons_.push_back({{pad, y, pad + inner_w, y + 26}, BtnKind::ToggleLocalMotion, 0, "Local motion", ""});
                y += 32;
            }

            // Per-App Auto-Profile Pin row
            buttons_.push_back({{pad, y, pad + inner_w, y + 25}, BtnKind::PinApp, 0, "Pin App", ""});
            y += 30;

        }
        y_footer_ = y;
        panel_h_ = y + 22;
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
            case BtnKind::Image:
            case BtnKind::Fovea:
            case BtnKind::Capture: {
                const bool was_compact=compact_;
                compact_=false;
                image_open_ = b.kind==BtnKind::Image && (was_compact || !image_open_);
                fovea_open_ = b.kind==BtnKind::Fovea && !fovea_open_;
                capture_open_ = b.kind==BtnKind::Capture && (was_compact || !capture_open_);
                models_open_=tools_open_=false;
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
                    } else if (b.kind==BtnKind::PairMode) {
                        if (!pair_available(hooks_.get_preset ? hooks_.get_preset() : 0,s,b.param)) break;
                        s.pair=static_cast<foveated::Pair>(b.param);
                    } else if (b.kind==BtnKind::ResetFocus) {
                        const auto pair=s.pair;
                        s=foveated::Settings{s.enabled};
                        s.pair=pair;
                    }
                    else if (s.enabled) {
                        const int current=hooks_.get_preset ? hooks_.get_preset() : -1;
                        if (!view_available(current,s,b)) break;
                        if (b.kind==BtnKind::PreviewInput) s.preview=uint8_t(b.param);
                        else s.outline=uint8_t(b.param);
                    }
                    hooks_.set_foveation(s);
                    if (hooks_.save_settings && (b.kind==BtnKind::Foveation || b.kind==BtnKind::PairMode || b.kind==BtnKind::ResetFocus))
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
            case BtnKind::Models:
                models_open_ = !models_open_;
                image_open_=capture_open_=fovea_open_=tools_open_=false;
                reflow();
                break;
            case BtnKind::Tools:
                tools_open_ = !tools_open_;
                image_open_=capture_open_=fovea_open_=models_open_=false;
                reflow();
                break;
            case BtnKind::Family:
                if (hooks_.set_family) hooks_.set_family(b.param);
                models_open_ = false;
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
            case BtnKind::StrengthDown:
                if (hooks_.get_strength && hooks_.set_strength)
                    hooks_.set_strength(std::max(10, hooks_.get_strength() - 10));
                break;
            case BtnKind::StrengthUp:
                if (hooks_.get_strength && hooks_.set_strength)
                    hooks_.set_strength(std::min(100, hooks_.get_strength() + 10));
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
    int track_left(const Button& b) const { return b.rc.left + (compact_ ? 66 : 112); }
    void update_drag(int x) {
        if (drag_<0 || drag_>=int(buttons_.size())) return;
        const auto& b=buttons_[size_t(drag_)];
        const int left=track_left(b), width=b.rc.right-48-left;
        const int hi=slider_max(b.param,pending_focus_), minval=slider_min(b.param,hi);
        const int value=minval+MulDiv(std::clamp(x-left,0,width),hi-minval,width);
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
        if (hooks_.calibrated && hooks_.calibrated()) signature+="|cal";
        signature+="|fov"+std::to_string(tel.foveated_preset)+tel.pair_grids+tel.pair_center;
        if (hooks_.get_foveation) {
            auto s=hooks_.get_foveation();
            signature+="|"+std::to_string(int(s.pair))+std::to_string(s.enabled)+
                std::to_string(s.preview)+std::to_string(s.outline)+std::to_string(s.width)+
                std::to_string(s.height)+"|"+std::to_string(s.x)+"|"+std::to_string(s.y);
        }
        signature += "|" + tel.capture_status;
        if (capture_open_ && !compact_) signature += tel.capture_detail + tel.capture_target + tel.capture_error + std::to_string(tel.capture_mode)+std::to_string(tel.wgc_policy);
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
        if (fovea_open_ && drag_>=0 && drag_<int(buttons_.size()) && buttons_[drag_].param>=5)
            focus=pending_focus_;
        capture_width_=tel.width;
        capture_height_=tel.height;
        const bool focused=focus.enabled && !tiled &&
                           (is_sync || (active_is_2x && foveated::first_only(focus.pair))) &&
                           (active_is_2x ? tel.foveated_preset==cur_p && !tel.pair_grids.empty() : tel.pair_grids.empty()) &&
                           tel.foveated_preset>=0 && tel.foveated_preset<int(presets_.size());
        if (focused && active_is_2x) {
            active_lbl=active_short+" -> "+tel.pair_grids+(focus.preview==2 ? "  IN 2" : focus.preview ? "  IN 1" : "  FOV");
            active_short=tel.pair_grids+" FOV";
        } else if (focused) {
            const auto& work=presets_[tel.foveated_preset];
            active_lbl=active_short+" -> "+work.res_label+(focus.preview ? "  INPUT" : "  FOV");
            active_short=work.short_label+" FOV";
        }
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
                              tel.npu_hz > 0.5 ? tel.npu_hz : tel.fps,
                              tel.active_tops, tel.npu_watts);
            } else if (tel.active_tops > 0.05) {
                std::snprintf(pill, sizeof(pill), "%s | %.0fHz | %.1fT",
                              active_short.c_str(),
                              tel.npu_hz > 0.5 ? tel.npu_hz : tel.fps,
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

        // Background + outer border
        RECT full{0, 0, panel_w_, panel_h_};
        fill_round(dc, full, 10, RGB(18, 22, 30), RGB(62, 74, 96));

        // Header bar
        RECT hdr{1, 1, panel_w_ - 1, 33};
        HBRUSH hbr = CreateSolidBrush(RGB(26, 33, 46));
        FillRect(dc, &hdr, hbr);
        DeleteObject(hbr);

        SetBkMode(dc, TRANSPARENT);
        SelectObject(dc, font_title_);
        SetTextColor(dc, RGB(235, 244, 255));
        RECT tr{12, 6, panel_w_ - 134, 28};
        std::wstring whdr = compact_ ? L"HexEn" : to_wide(tel.header_title.empty() ? std::string("HexEn · Hexagon V81") : tel.header_title);
        if (!compact_ && cur_f>=0 && cur_f<int(families_.size()) && !families_[cur_f].short_label.empty())
            whdr = L"HexEn   /   " + to_wide(families_[cur_f].short_label);
        DrawTextW(dc, whdr.c_str(), -1, &tr, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);

        const bool show_ladder = !compact_ && !image_open_ && !capture_open_ && !fovea_open_;
        if (!compact_) {
            // 3-line Telemetry box
            RECT tbox{12, 38, panel_w_ - 12, 98};
            fill_round(dc, tbox, 6, RGB(12, 16, 22), RGB(44, 54, 72));

            char line1[160], line2[160], line3[160];
            const bool has_toast = !tel.toast_text.empty();
            if (has_toast) {
                std::snprintf(line1, sizeof(line1), "%s", tel.toast_text.c_str());
            } else if (tel.family_switching) {
                std::snprintf(line1, sizeof(line1), "Loading model...");
            } else if (tel.capture_denied && is_on) {
                std::snprintf(line1, sizeof(line1), "Windows denied capture. Retrying...");
            } else {
                std::snprintf(line1, sizeof(line1), "%s  [%s%s%s]",
                              active_lbl.c_str(),
                              is_on ? "ACTIVE" : "BYPASS",
                              is_auto ? " · AUTO" : "",
                              is_hud ? " · HUD" : "");
            }
            if (tel.capture_denied && is_on) {
                std::snprintf(line2, sizeof(line2), "Run HexEn from the unlocked game desktop.");
            } else if (tel.fps < 0.05 && is_on && !tel.family_switching) {
                std::snprintf(line2, sizeof(line2), "Idle    Last NPU %.1f ms    %s%s",
                              tel.npu_ms, tel.is_dxgi ? "DXGI" : "WGC", tel.zero_copy_ion ? " + ION" : "");
            } else if (!is_on) {
                std::snprintf(line2, sizeof(line2), "Effect off    %s", is_sync ? "Sync" : "Async");
            } else {
                std::snprintf(line2, sizeof(line2), "%.0f FPS    NPU %.1f ms    Total %.1f ms    %s%s",
                              tel.fps, tel.npu_ms, tel.total_ms, tel.is_dxgi ? "DXGI" : "WGC",
                              tel.zero_copy_ion ? " + ION" : "");
            }
            std::string energy;
            if (tel.npu_watts >= 0 || tel.soc_watts >= 0) {
                auto append = [&](const char* name, double w) {
                    if (w < 0) return;
                    char label[40];
                    std::snprintf(label, sizeof(label), "    %s %.1f W", name, w);
                    energy += label;
                };
                append(tel.hwinfo_sources&1 ? "NPU*" : "NPU", tel.npu_watts);
                append(tel.hwinfo_sources&2 ? "SoC*" : "SoC", tel.soc_watts);
            } else {
                if (tel.ac >= 0) energy = tel.ac ? "    AC" : "    Battery";
                if (tel.battery >= 0) energy += " " + std::to_string(tel.battery) + "%";
                energy += "    Watts unavailable";
            }
            if (tel.active_tops > 0.01 && tel.npu_watts >= 0.05 && tel.sustained_tops > 0.05)
                std::snprintf(line3, sizeof(line3), "%.1f TOPS    %.2f T/W%s",
                              tel.active_tops, tel.sustained_tops/tel.npu_watts, energy.c_str());
            else if (tel.active_tops > 0.01)
                std::snprintf(line3, sizeof(line3), "%.1f TOPS    %.0f Hz%s",
                              tel.active_tops, tel.npu_hz, energy.c_str());
            else
                std::snprintf(line3, sizeof(line3), "Hexagon V81%s", energy.c_str());

            SelectObject(dc, font_bold_);
            SetTextColor(dc, has_toast ? RGB(130, 245, 185)
                                       : (!is_on ? RGB(230, 100, 100)
                                                 : (active_is_2x ? RGB(255, 198, 72) : RGB(82, 218, 255))));
            RECT tl1{18, 41, panel_w_ - 18, 59};
            std::wstring wl1 = to_wide(line1);
            DrawTextW(dc, wl1.c_str(), -1, &tl1, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);

            SelectObject(dc, font_small_);
            SetTextColor(dc, RGB(175, 190, 212));
            RECT tl2{18, 59, panel_w_ - 18, 77};
            std::wstring wl2 = to_wide(line2);
            DrawTextW(dc, wl2.c_str(), -1, &tl2, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);

            SetTextColor(dc, RGB(132, 214, 196));
            RECT tl3{18, 77, panel_w_ - 18, 95};
            std::wstring wl3 = to_wide(line3);
            DrawTextW(dc, wl3.c_str(), -1, &tl3, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);

        }
        if (!compact_ && capture_open_) {
            const char* modes[]={"Auto","WGC","DXGI"};
            const char* timing[]={"Window timing follows Windows.",
                "1 ms window capture in Async only.",
                "1 ms window capture in Sync and Async.",
                "Async saves power at high rates on battery.",
                "Async saves power at high rates on AC and battery."};
            std::string info[]={
                std::string("Requested ")+modes[std::clamp(tel.capture_mode,0,2)]+"    "+tel.capture_target,
                tel.capture_detail,
                tel.capture_error.empty() ? "No previous capture errors" : "Last error   "+tel.capture_error,
                tel.shortcut_failures ? "Shortcut unavailable. Use the tray menu." : timing[std::clamp(tel.wgc_policy,0,4)]
            };
            SelectObject(dc,font_small_);
            for (int j=0;j<4;++j) {
                RECT r{16,175+21*j,panel_w_-16,196+21*j};
                SetTextColor(dc,j==1 ? RGB(132,226,204) : RGB(190,205,221));
                DrawTextW(dc,to_wide(info[j]).c_str(),-1,&r,DT_LEFT|DT_VCENTER|DT_SINGLELINE|DT_END_ELLIPSIS|DT_NOPREFIX);
            }
        }
        if (show_ladder) {
            // Section headers
            auto draw_hdr = [&](int yy, const wchar_t* txt, COLORREF col) {
                if (yy < 0) return;
                SelectObject(dc, font_bold_);
                SetTextColor(dc, col);
                RECT r{14, yy, panel_w_ - 14, yy + 16};
                DrawTextW(dc, txt, -1, &r, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
            };
            draw_hdr(y_1x_header_, L"1x   Single pass", RGB(96, 205, 245));
            draw_hdr(y_2x_header_, L"2x   Two passes", RGB(255, 190, 68));
            draw_hdr(y_ctrl_header_, L"Controls", RGB(155, 170, 195));

            // Strength center readout
            fill_round(dc, rc_strength_lbl_, 5, RGB(24, 30, 40), RGB(48, 58, 76));
            char sbuf[48];
            std::snprintf(sbuf, sizeof(sbuf), "Str %d%%", str_pct);
            SelectObject(dc, font_body_);
            SetTextColor(dc, RGB(220, 230, 245));
            std::wstring ws = to_wide(sbuf);
            RECT srr = rc_strength_lbl_;
            DrawTextW(dc, ws.c_str(), -1, &srr, DT_CENTER | DT_VCENTER | DT_SINGLELINE);

        }
        const int deadline = hooks_.get_deadline ? hooks_.get_deadline() : 0;
        const bool local_motion = hooks_.get_local_motion && hooks_.get_local_motion();
        if (show_ladder && hooks_.get_deadline && hooks_.set_deadline) {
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

            if (b.kind==BtnKind::Slider) {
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
                fill_round(dc,{x-5,cy-6,x+6,cy+6},6,RGB(157,218,255),RGB(178,233,255));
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
            } else if (b.kind==BtnKind::Fovea) {
                if (focus.enabled) label+=" *";
                if (fovea_open_) { bg=RGB(22,66,84); bd=RGB(70,189,222); }
            } else if (b.kind==BtnKind::Image || b.kind==BtnKind::Capture) {
                const bool image=b.kind==BtnKind::Image;
                bool open=!compact_ && (image?image_open_:capture_open_);
                if (compact_ && !image) label=tel.toast_text.empty()?tel.capture_status:tel.toast_text;
                else if (open) label+="   -";
                else if (image && hooks_.get_image && hooks_.get_image().active()) label+=" *";
                if (open) { bg=RGB(22,66,84); bd=RGB(70,189,222); }
            } else if (b.kind==BtnKind::CurrentPreset) {
                label=(cur_f>=0 && cur_f<int(families_.size()) ? families_[cur_f].short_label+"   " : "")+
                    (fovea_open_ && cur_p>=0 && cur_p<int(presets_.size()) ? presets_[cur_p].short_label : active_short);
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
            } else if (b.kind == BtnKind::Models || b.kind == BtnKind::Tools) {
                const bool models = b.kind == BtnKind::Models;
                const bool open = models ? models_open_ : tools_open_;
                if (models) label = "Models";
                if (!models && !open && (is_auto || is_hud || xray_m || tel.current_app_pinned || local_motion))
                    label = "Tools  *";
                label += open ? "   -" : "   +";
                if (open) {
                    bg = RGB(22, 66, 84);
                    bd = RGB(70, 189, 222);
                }
            } else if (b.kind == BtnKind::Family) {
                const bool sel = (b.param == cur_f);
                if (sel) {
                    bg = RGB(20, 96, 62);
                    bd = RGB(104, 232, 162);
                    fg = RGB(255, 255, 255);
                }
            } else if (b.kind == BtnKind::Preset) {
                const bool sel = (b.param == cur_p);
                const bool is2 = (b.param >= 0 && b.param < int(presets_.size()) && presets_[size_t(b.param)].is_2x);
                if (sel) {
                    bg = is2 ? RGB(125, 82, 16) : RGB(16, 86, 118);
                    bd = is2 ? RGB(255, 196, 66) : RGB(78, 215, 255);
                    fg = RGB(255, 255, 255);
                }
            } else if (b.kind == BtnKind::ToggleEnabled) {
                label = is_on ? "Effect: ON" : "Effect: OFF";
                bg = is_on ? RGB(22, 92, 54) : RGB(112, 34, 42);
                bd = is_on ? RGB(72, 210, 130) : RGB(225, 92, 102);
            } else if (checkbox) {
                bg = checked ? RGB(22, 76, 120) : (hov ? RGB(44, 56, 76) : RGB(30, 38, 52));
                bd = checked ? RGB(88, 198, 255) : (hov ? RGB(105, 130, 170) : RGB(68, 82, 106));
                fg = checked ? RGB(255, 255, 255) : RGB(215, 226, 244);
            } else if (b.kind == BtnKind::DeadlineRate) {
                label = std::to_string(deadline ? deadline : last_deadline_hz_) + " Hz";
            } else if (b.kind == BtnKind::ToggleNative) {
                label = is_nat ? "RGB-JBU" : "Bilinear";
                bg = is_nat ? RGB(78, 52, 114) : RGB(44, 52, 70);
                bd = is_nat ? RGB(178, 128, 245) : RGB(78, 92, 116);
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

            fill_round(dc, b.rc, 5, bg, bd);
            if (checkbox) {
                const int cy = (b.rc.top + b.rc.bottom) / 2;
                const RECT cb{b.rc.left + 11, cy - 7, b.rc.left + 25, cy + 7};
                fill_round(dc, cb, 3,
                           checked ? RGB(42, 152, 238) : RGB(14, 18, 26),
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
            SelectObject(dc, bold_sel ? font_bold_ : (compact_btn ? font_small_ : font_body_));
            SetTextColor(dc, fg);
            std::wstring wl = to_wide(label);
            RECT rtxt = b.rc;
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
        const auto hint=fovea_open_ ? pair_hint(cur_p,focus) : std::wstring{};
        const std::wstring footer=compact_ ? to_wide(active_short+"    "+std::to_string(int(tel.fps+.5))+" FPS    "+(is_sync?"Sync":"Async"))
            : fovea_open_ ? (
                tiled ? L"Paused   /   tiled still preset" :
                !hint.empty() ? hint :
                !focus.enabled ? L"Enable Foveated NR to use these settings" :
                !is_sync && !active_is_2x ? L"Async   /   choose a 2x preset and a First pass mode" :
                !is_sync && !foveated::first_only(focus.pair) ? L"Uniform   /   Async supports the First pass row" :
                active_is_2x && focus.pair==foveated::Pair::Off ? L"2x uniform   /   select a mode in either row" :
                active_is_2x && focus.pair==foveated::Pair::Dense && (focus.width>65 || focus.height>65) ?
                    L"Dense paused   /   reduce both axes to 65% or less" :
                !is_on ? L"Enable Effect to check the working grid" :
                !focused ? L"Uniform   /   no compatible smaller grid for this mode" :
                active_is_2x ? to_wide((focus.preview==2 ? "Input 2    " : focus.preview ? "Input 1    " : is_sync ? "Grids  " : local_motion ? "Async + motion   " : "Async   ")+tel.pair_grids+"     Center  "+tel.pair_center) :
                focus.preview ? L"Packed input preview   /   snapshots stay clean" :
                L"Center protected   /   edges use fewer samples")
            : image_open_ ? L"Lighting, color and detail affect the neural edit only"
            : capture_open_ ? L"1 ms applies to WGC windows. System restores normal timing."
            : to_wide(tel.capture_status.empty() ? "Insert   Menu      Ctrl+Alt+N   Mini      Ctrl+Alt+F12   Exit" : tel.capture_status);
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
            case WM_NCHITTEST: {
                POINT pt{short(LOWORD(lp)), short(HIWORD(lp))};
                ScreenToClient(hwnd, &pt);
                if (self->mini_mode_) {
                    return (self->hit_test(pt) < 0) ? HTCAPTION : HTCLIENT;
                }
                if (pt.y >= 0 && pt.y < 33 && self->hit_test(pt) < 0) {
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
            case WM_EXITSIZEMOVE: {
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
                        if ((self->visible_tick_div_++ % 4u) == 0u && self->hooks_.on_visible_tick) {
                            self->hooks_.on_visible_tick();
                        }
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
    int y_1x_header_ = -1;
    int y_2x_header_ = -1;
    int y_ctrl_header_ = 100;
    int y_footer_ = 330;
    RECT rc_strength_lbl_{};
    int hover_idx_ = -1;
    std::vector<LadderPreset> presets_;
    std::vector<ModelFamilyTab> families_;
    std::vector<Button> buttons_;
    PanelHooks hooks_;
    int last_deadline_hz_ = overlay_extras::default_deadline_hz;
    RECT rc_deadline_status_{};
    HFONT font_title_ = nullptr;
    HFONT font_body_ = nullptr;
    HFONT font_bold_ = nullptr;
    HFONT font_small_ = nullptr;
    std::string last_paint_sig_;
};

}  // namespace unified_panel
