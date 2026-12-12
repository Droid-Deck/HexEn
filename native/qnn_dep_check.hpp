#pragma once

// Lightweight Native Win32 Driver, OS, FastRPC ION, & QAIRT Runtime Version Checker.
// Runs once at startup in standalone native ARM64 executables (`universal_hexagon_overlay.exe`
// and `teacher_v35_unified_bench.exe`) so even direct `.exe` launches without Python emit
// actionable `[dep-check] WARNING` diagnostics with clickable remedy URLs when drivers or
// QAIRT runtime DLLs are outdated.

#include <windows.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

namespace qnn_dep_check {

inline constexpr const char* kUrlQualcommDrivers = "https://softwarecenter.qualcomm.com/";
inline constexpr const char* kUrlQairtSdk = "https://www.qualcomm.com/developer/software/qualcomm-ai-runtime-sdk-qairt";
inline constexpr const char* kUrlWindowsArm64 = "https://www.microsoft.com/software-download/windows11";

using Ver4 = std::array<uint32_t, 4>;

inline bool parse_ver4(const std::string& s, Ver4& out) {
    out = {0, 0, 0, 0};
    size_t idx = 0;
    uint32_t acc = 0;
    bool in_num = false;
    bool any = false;
    for (char c : s) {
        if (c >= '0' && c <= '9') {
            acc = acc * 10u + uint32_t(c - '0');
            in_num = true;
            any = true;
        } else if (in_num) {
            if (idx < 4) out[idx++] = acc;
            acc = 0;
            in_num = false;
            if (idx >= 4) break;
        }
    }
    if (in_num && idx < 4) out[idx++] = acc;
    return any;
}

inline bool ver_lt(const Ver4& a, const Ver4& b) {
    for (size_t i = 0; i < 4; ++i) {
        if (a[i] != b[i]) return a[i] < b[i];
    }
    return false;
}

inline bool read_pe_file_version(const std::filesystem::path& p, Ver4& out, std::string& str_out) {
    const std::wstring ws = p.wstring();
    DWORD dummy = 0;
    const DWORD sz = GetFileVersionInfoSizeW(ws.c_str(), &dummy);
    if (!sz) return false;
    std::vector<uint8_t> buf(sz);
    if (!GetFileVersionInfoW(ws.c_str(), 0, sz, buf.data())) return false;
    VS_FIXEDFILEINFO* ffi = nullptr;
    UINT len = 0;
    if (!VerQueryValueW(buf.data(), L"\\", reinterpret_cast<LPVOID*>(&ffi), &len) || !ffi || len < sizeof(VS_FIXEDFILEINFO)) {
        return false;
    }
    out = {
        uint32_t(HIWORD(ffi->dwFileVersionMS)),
        uint32_t(LOWORD(ffi->dwFileVersionMS)),
        uint32_t(HIWORD(ffi->dwFileVersionLS)),
        uint32_t(LOWORD(ffi->dwFileVersionLS)),
    };
    char tmp[64]{};
    std::snprintf(tmp, sizeof(tmp), "%u.%u.%u.%u", out[0], out[1], out[2], out[3]);
    str_out = tmp;
    return true;
}

inline bool query_best_class_driver(const wchar_t* class_guid, const char* needle_lower,
                                    Ver4& best_ver, std::string& best_ver_str, std::string& best_desc) {
    std::wstring sub = L"SYSTEM\\CurrentControlSet\\Control\\Class\\";
    sub += class_guid;
    HKEY hk = nullptr;
    if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, sub.c_str(), 0, KEY_READ, &hk) != ERROR_SUCCESS) return false;
    bool found = false;
    best_ver = {0, 0, 0, 0};
    for (int i = 0; i < 32; ++i) {
        wchar_t idx_name[16]{};
        std::swprintf(idx_name, 16, L"%04d", i);
        HKEY sk = nullptr;
        if (RegOpenKeyExW(hk, idx_name, 0, KEY_READ, &sk) != ERROR_SUCCESS) continue;
        char desc[256]{};
        char ver[128]{};
        DWORD dsz = sizeof(desc) - 1, vsz = sizeof(ver) - 1, dtype = 0;
        const bool ok_d = (RegQueryValueExA(sk, "DriverDesc", nullptr, &dtype, reinterpret_cast<LPBYTE>(desc), &dsz) == ERROR_SUCCESS);
        const bool ok_v = (RegQueryValueExA(sk, "DriverVersion", nullptr, &dtype, reinterpret_cast<LPBYTE>(ver), &vsz) == ERROR_SUCCESS);
        RegCloseKey(sk);
        if (!ok_d || !ok_v) continue;
        std::string dl(desc);
        for (char& c : dl) {
            if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
        }
        if (needle_lower && needle_lower[0] && dl.find(needle_lower) == std::string::npos) continue;
        Ver4 parsed{};
        if (!parse_ver4(ver, parsed)) continue;
        if (!found || ver_lt(best_ver, parsed)) {
            found = true;
            best_ver = parsed;
            best_ver_str = ver;
            best_desc = desc;
        }
    }
    RegCloseKey(hk);
    return found;
}

inline std::filesystem::path resolve_qnn_sdk_dir(const std::string& cfg_sdk, const std::filesystem::path& bundle_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    auto is_valid_sdk = [&](const fs::path& p) -> bool {
        return !p.empty() && fs::exists(p / "QnnHtp.dll", ec) && fs::exists(p / "QnnSystem.dll", ec);
    };
    auto scan_qairt_root = [&](const fs::path& qairt_root) -> fs::path {
        if (!fs::is_directory(qairt_root, ec)) return {};
        std::vector<fs::path> versions;
        for (const auto& de : fs::directory_iterator(qairt_root, ec)) {
            if (de.is_directory(ec)) versions.push_back(de.path());
        }
        std::sort(versions.begin(), versions.end(), [](const fs::path& a, const fs::path& b) {
            return a.filename().string() > b.filename().string();
        });
        for (const auto& vdir : versions) {
            fs::path cand = vdir / "lib" / "aarch64-windows-msvc";
            if (is_valid_sdk(cand)) return fs::absolute(cand, ec);
        }
        return {};
    };

    // 1. Explicit SDK path recorded in session.json (if present on disk)
    if (!cfg_sdk.empty()) {
        fs::path p = fs::path(cfg_sdk);
        if (is_valid_sdk(p)) return fs::absolute(p, ec);
        if (is_valid_sdk(p / "lib" / "aarch64-windows-msvc")) return fs::absolute(p / "lib" / "aarch64-windows-msvc", ec);
    }

    // 2. Environment variables QAIRT_SDK_ROOT / QNN_SDK_ROOT
    for (const char* env_k : {"QAIRT_SDK_ROOT", "QNN_SDK_ROOT"}) {
        if (const char* ev = std::getenv(env_k); ev && ev[0]) {
            fs::path ep(ev);
            if (is_valid_sdk(ep / "lib" / "aarch64-windows-msvc")) return fs::absolute(ep / "lib" / "aarch64-windows-msvc", ec);
            if (is_valid_sdk(ep)) return fs::absolute(ep, ec);
        }
    }

    // 3. Walk upward from bundle_dir and current working directory checking qairt/<ver> and tooling/sdk/qairt/<ver>
    std::vector<fs::path> seeds;
    if (!bundle_dir.empty()) seeds.push_back(fs::absolute(bundle_dir, ec));
    seeds.push_back(fs::current_path(ec));
    for (fs::path cur : seeds) {
        for (int depth = 0; depth < 8 && !cur.empty(); ++depth) {
            if (fs::path found = scan_qairt_root(cur / "qairt"); !found.empty()) return found;
            if (fs::path found = scan_qairt_root(cur / "tooling" / "sdk" / "qairt"); !found.empty()) return found;
            fs::path parent = cur.parent_path();
            if (parent == cur) break;
            cur = parent;
        }
    }

    // 4. Standard Qualcomm Windows SDK install roots
    for (const char* std_root : {"C:\\Qualcomm\\AIStack\\QAIRT", "C:\\Program Files\\Qualcomm\\AIStack\\QAIRT"}) {
        fs::path found = scan_qairt_root(fs::path(std_root));
        if (!found.empty()) return found;
    }

    return cfg_sdk.empty() ? fs::path{} : fs::absolute(fs::path(cfg_sdk), ec);
}

inline void audit_runtime_once(const std::filesystem::path& qnn_htp_dll, bool zero_copy_ion_active, bool quiet = false) {
    if (quiet) return;
    static bool s_checked = false;
    if (s_checked) return;
    s_checked = true;

    // 1. Un-shimmed Windows 11 build via ntdll!RtlGetVersion
    if (HMODULE ntdll = GetModuleHandleW(L"ntdll.dll")) {
        using RtlGetVersionFn = LONG(WINAPI*)(PRTL_OSVERSIONINFOW);
        if (auto fn = reinterpret_cast<RtlGetVersionFn>(GetProcAddress(ntdll, "RtlGetVersion"))) {
            RTL_OSVERSIONINFOW osvi{};
            osvi.dwOSVersionInfoSize = sizeof(osvi);
            if (fn(&osvi) == 0 && osvi.dwBuildNumber < 22621) {
                std::fprintf(stderr,
                             "[dep-check] WARNING: Windows build %lu.%lu.%lu is below required 10.0.22621 (26100+ recommended for WGC & Hexagon V81).\n"
                             "            Remedy: Upgrade Windows 11 ARM64 -> %s\n",
                             osvi.dwMajorVersion, osvi.dwMinorVersion, osvi.dwBuildNumber, kUrlWindowsArm64);
            }
        }
    }

    // 2. QAIRT QnnHtp.dll runtime version (rec >= 2.53.0.0)
    Ver4 qnn_v{};
    std::string qnn_s;
    if (read_pe_file_version(qnn_htp_dll, qnn_v, qnn_s)) {
        if (ver_lt(qnn_v, Ver4{2, 53, 0, 0})) {
            std::fprintf(stderr,
                         "[dep-check] WARNING: QAIRT QnnHtp.dll version %s is older than recommended 2.53.0+ (HMX_TIMEOUT_INTERVAL_US & latest V81 fixes).\n"
                         "            Remedy: Upgrade Qualcomm AI Runtime SDK -> %s\n",
                         qnn_s.c_str(), kUrlQairtSdk);
        }
    }

    // 3. Qualcomm Hexagon V81 NPU Driver (rec >= 30.0.230.10000)
    Ver4 npu_v{};
    std::string npu_s, npu_desc;
    if (query_best_class_driver(L"{f01a9d53-3ff6-48d2-9f97-c8a7004be10c}", "hexagon", npu_v, npu_s, npu_desc)) {
        if (ver_lt(npu_v, Ver4{30, 0, 230, 10000})) {
            std::fprintf(stderr,
                         "[dep-check] WARNING: Hexagon NPU driver %s (%s) is older than recommended 30.0.230.10000+ (sustained V81 HMX burst clocks).\n"
                         "            Remedy: Update Qualcomm Hexagon NPU driver -> %s\n",
                         npu_s.c_str(), npu_desc.c_str(), kUrlQualcommDrivers);
        }
    }

    // 4. Qualcomm Adreno Display / WDDM Driver (rec >= 32.0.181.0)
    Ver4 gpu_v{};
    std::string gpu_s, gpu_desc;
    if (query_best_class_driver(L"{4d36e968-e325-11ce-bfc1-08002be10318}", "adreno", gpu_v, gpu_s, gpu_desc)) {
        if (ver_lt(gpu_v, Ver4{32, 0, 181, 0})) {
            std::fprintf(stderr,
                         "[dep-check] WARNING: Adreno display driver %s (%s) is older than recommended 32.0.181.0+ (DirectComposition & WGC latency).\n"
                         "            Remedy: Update Qualcomm Adreno Windows Graphics Driver -> %s\n",
                         gpu_s.c_str(), gpu_desc.c_str(), kUrlQualcommDrivers);
        }
    }

    // 5. Zero-Copy FastRPC ION active check
    if (!zero_copy_ion_active) {
        std::fprintf(stderr,
                     "[dep-check] WARNING: FastRPC zero-copy ION shared memory (libcdsprpc.dll) unavailable; fell back to RAW buffer copy.\n"
                     "            Remedy: Reinstall/update Qualcomm Hexagon NPU / CDSP driver -> %s\n",
                     kUrlQualcommDrivers);
    }
    std::fflush(stderr);
}

} // namespace qnn_dep_check
