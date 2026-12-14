// Exercise the actual worker without adding failure-injection switches to the game binary.
// Drive a real hidden Win32 window, with Explorer calls replaced in this test only.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>
static NOTIFYICONDATAW last_icon{};
static unsigned adds=0, deletes=0, versions=0, popup_result=0;
static bool fail_add=false, old_shell=false;
static BOOL WINAPI mock_icon(DWORD op, NOTIFYICONDATAW* icon) {
    last_icon=*icon;
    if (op==NIM_ADD) { ++adds; return !fail_add; }
    if (op==NIM_DELETE) ++deletes;
    if (op==NIM_SETVERSION) { ++versions; return !old_shell; }
    return TRUE;
}
static BOOL WINAPI mock_menu(HMENU menu,UINT,int,int,HWND,LPTPMPARAMS) {
    // Check the requested item exists and can actually be selected.
    const UINT flags=GetMenuState(menu,popup_result,MF_BYCOMMAND);
    return (flags!=UINT(-1) && !(flags & (MF_DISABLED|MF_GRAYED))) ? popup_result : 0;
}
#define Shell_NotifyIconW mock_icon
#define TrackPopupMenuEx mock_menu
#include "overlay_tray.hpp"
#undef TrackPopupMenuEx
#undef Shell_NotifyIconW
#define wmain overlay_entry_for_test
#include "universal_hexagon_overlay.cpp"
#undef wmain

static void require_switch(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

// Synthetic SM2 data. Never create or alter the real HWiNFO mapping.
static void check_tray() {
    using T = HexEnTray;
    std::atomic<bool> enabled{false};
    std::vector<T::Action> actions;
    auto note = [&](T::Action a){ actions.push_back(a); };
    T tray;
    tray.start(enabled,note);
    HWND hwnd=last_icon.hWnd;
    const auto callback=last_icon.uCallbackMessage;
    require_switch(IsWindow(hwnd) && !IsWindowVisible(hwnd) && last_icon.hIcon &&
                   wcsstr(last_icon.szTip,L"Paused"), "tray start state");
    SendMessageW(hwnd,callback,0,MAKELPARAM(NIN_SELECT,1));
    SendMessageW(hwnd,callback,0,MAKELPARAM(NIN_KEYSELECT,1));
    popup_result=T::Toggle;
    SendMessageW(hwnd,callback,0,MAKELPARAM(WM_CONTEXTMENU,1));
    enabled=true;
    tray.refresh();
    require_switch(wcsstr(last_icon.szTip,L"Enabled"),"tray activation");
    SendMessageW(hwnd,RegisterWindowMessageW(L"TaskbarCreated"),0,0);
    require_switch(adds==2 && versions==2,"Explorer restart");
    popup_result=T::Import;
    SendMessageW(hwnd,callback,0,MAKELPARAM(WM_CONTEXTMENU,1));
    popup_result=T::Exit;
    SendMessageW(hwnd,callback,0,MAKELPARAM(WM_CONTEXTMENU,1));
    require_switch(actions==std::vector<T::Action>{T::Panel,T::Panel,T::Toggle,T::Import,T::Exit},"tray dispatch");
    tray.close();
    require_switch(!IsWindow(hwnd) && deletes==1,"stale tray icon");
    T setup;
    setup.start(enabled,note,true);
    require_switch(wcsstr(last_icon.szTip,L"import weights"),"setup tooltip");
    popup_result=T::Toggle;
    SendMessageW(last_icon.hWnd,callback,0,MAKELPARAM(WM_CONTEXTMENU,1));
    require_switch(actions.back()==T::Exit,"setup cannot toggle without a model");
    popup_result=T::Import;
    SendMessageW(last_icon.hWnd,callback,0,MAKELPARAM(WM_CONTEXTMENU,1));
    require_switch(actions.back()==T::Import,"setup can import without a model");
    setup.close();
    old_shell=true;
    T legacy;
    legacy.start(enabled,note);
    SendMessageW(last_icon.hWnd,callback,1,WM_LBUTTONUP);
    require_switch(actions.back()==T::Panel,"legacy click");
    legacy.close();
    fail_add=true;
    bool rejected=false;
    try { T missing; missing.start(enabled,note); }
    catch (const std::runtime_error&) { rejected=true; }
    require_switch(rejected && !IsWindow(last_icon.hWnd), "invisible tray worker");
}

static void check_power_reader() {
    using namespace hexen_hwinfo;
    for (unsigned ver : {1u,2u}) {
        size_t ss = ver==1 ? 264 : 392, rs = ver==1 ? 316 : 444;
        std::vector<uint8_t> b(48+ss+3*rs);
        auto put = [&](size_t pos, auto v) { std::memcpy(b.data()+pos,&v,sizeof v); };
        std::memcpy(b.data(),"HWiS",4);
        put(4,ver); put(8,1u); put(12,int64_t(1000)); put(20,48u); put(24,uint32_t(ss)); put(28,1u);
        put(32,uint32_t(48+ss)); put(36,uint32_t(rs)); put(40,3u); put(44,2000u);
        put(48,700u); put(52,1u);
        auto row = [&](unsigned id, const char* text, const char* unit, double value) {
            size_t off=48+ss+id*rs;
            put(off,5u); put(off+8,id); put(off+284,value);
            std::strcpy(reinterpret_cast<char*>(b.data()+off+12),text);
            std::strcpy(reinterpret_cast<char*>(b.data()+off+268),unit);
        };
        row(0,"NPU Power","mW",1234);
        row(1,"SoC Power","W",7.8);
        row(2,"CPU Package Power","W",2.1);
        auto get = [&] { return parse(b.data(),b.size(),1001); };
        auto s = get();
        auto n = hexen_hwinfo::select(s,true,""), soc = hexen_hwinfo::select(s,false,"");
        require_switch(n && soc && std::abs(n->watts-1.234)<1e-6 && soc->watts==7.8, "power rail mix-up");
        require_switch(!hexen_hwinfo::select(s,true,"bad-id"), "invalid sensor ID");
        row(2,"NPU Power","W",1.4);
        s=get();
        require_switch(!hexen_hwinfo::select(s,true,"") && hexen_hwinfo::select(s,true,"700-1-2"),
                       "ambiguous NPU sensor");
        require_switch(parse(b.data(),b.size(),1050).power.empty(), "stale data");
        require_switch(parse(b.data(),b.size()-1,1000).power.empty(), "truncated data");
        row(0,"NPU Power","W",NAN); row(1,"SoC Power","V",4); row(2,"NPU Power","W",-1);
        require_switch(get().power.empty(), "invalid reading");
        put(40,UINT32_MAX);
        require_switch(get().power.empty(), "untrusted reading count");
    }
}

static void check_switches(const fs::path& root) {
    OverlayState st;
    st.families = {{"good", "Good", root / "good"}, {"metadata", "Bad JSON", root / "metadata"},
                   {"missing", "Missing", root / "missing"}, {"weights", "Bad engine", root / "weights"},
                   {"other", "Other", root / "other"}};
    constexpr int w = 640, h = 360;
    int loaded = 0;
    auto model = std::make_unique<WorkerModel>(root / "good", st, w, h);
    int selected = 0;
    load_presets_metadata(root / "good", "1x_320", st.presets, selected, st.panel_header_title, st.model_title);
    st.active_preset_idx.store(selected);
    st.num_presets.store(int(st.presets.size()));
    const auto title = st.model_title;
    const auto count = st.presets.size();
    returnal_fast::ThreadPool pool(2);
    auto render = [&] {
        std::vector<uint8_t> src(w*h*4, 128), dst(w*h*4);
        double a = 0, b = 0, c = 0, d = 0;
        std::atomic<uint64_t> calls{0};
        model->engine.run_unified_sync(st.active_preset_idx.load(), src.data(), w, h, w*4, dst.data(), w*4,
                                       255, 1, 0, false, pool, a, b, c, d, calls);
        return dst;
    };
    const auto baseline = render();
    for (int idx : {1, 2, 3}) {
        st.active_family_idx.store(idx);
        require_switch(!switch_worker_model(st, model, loaded, idx, w, h), "broken model was accepted");
        require_switch(model && &model->engine.hex == &model->hex && !st.family_switching.load(),
                       "invalid restored session/engine pair");
        require_switch(loaded == 0 && st.active_family_idx.load() == 0 && st.active_preset_idx.load() == selected &&
                       st.model_title == title && st.presets.size() == count, "failed switch changed selection");
        require_switch(render() == baseline, "rollback changed rendered output");
    }
    st.active_family_idx.store(4);
    require_switch(switch_worker_model(st, model, loaded, 4, w, h) && loaded == 4 &&
                   !st.family_switching.load() && render() == baseline, "valid retry failed");
    // Simulate a newer click arriving before the failed request rolls back.
    st.active_family_idx.store(0);
    require_switch(!switch_worker_model(st, model, loaded, 2, w, h) && st.active_family_idx.load() == 0 &&
                   loaded == 4 && model->hex.model_dir == root / "other", "lost newer request or wrong rollback");
}

static void check_double_failure(const fs::path& root) {
    // Only touch the test runner's disposable folder. copy_file refuses to overwrite.
    const auto dir = root / "rollback";
    fs::copy_file(root / "good" / "session.json", dir / "session.json");
    OverlayState st;
    st.families = {{"rollback", "Initial", dir}, {"missing", "Bad", root / "missing"}};
    st.num_families.store(2);
    st.enabled.store(false);
    std::thread worker([&] { run_worker(st, dir, 2, true); });
    const double deadline = now_ms() + 30000;
    while (!st.stop.load() && !st.num_presets.load() && now_ms() < deadline) Sleep(5);
    std::error_code ec;
    fs::rename(dir / "session.json", dir / "unavailable.json", ec);
    st.active_family_idx.store(1);
    st.notify_worker();
    while (!st.stop.load() && now_ms() < deadline) Sleep(5);
    const bool stopped = st.stop.exchange(true);
    st.notify_worker();
    worker.join();
    require_switch(!ec && stopped && !st.family_switching.load(), "double failure did not stop cleanly");
    require_switch(st.recovery_events.load() == 0 && !st.dcomp_ready.load(), "attempted display recovery");
    require_switch(st.worker_error.find("Model switch failed") != std::string::npos &&
                   st.worker_error.find("Restoring previous model failed") != std::string::npos,
                   "missing worker failure diagnostics");
}

int wmain(int argc, wchar_t** argv) {
    if (argc != 2) return 2;
    try {
        check_tray();
        check_power_reader();
        check_switches(argv[1]);
        check_double_failure(argv[1]);
        std::puts("Model switch, rollback, render parity, retry and terminal shutdown passed");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Switch regression failed: %s\n", ex.what());
        return 1;
    }
}
