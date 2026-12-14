#pragma once
// HWiNFO SM2 consumer. No overlay driver, writable mapping, or service required.
#include <windows.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

namespace hexen_hwinfo {
struct Reading {
    std::string id, group, label;
    double watts;
};
struct Snapshot {
    const char* status = "not queried";
    DWORD error = 0;
    std::vector<Reading> power;
    int64_t poll_seconds = 0;
};
template<class T> inline T field(const uint8_t* ptr) {
    T v;
    std::memcpy(&v, ptr, sizeof v);
    return v;
}
inline std::string ascii(const uint8_t* s, size_t limit) {
    std::string text;
    for (size_t i=0; i<limit && s[i]; ++i)
        text += s[i] >= 32 && s[i] <= 126 ? char(s[i]) : '?';
    return text;
}

// SM2 v1 and v2 share a packed prefix. The producer supplies record strides.
inline Snapshot parse(const uint8_t* buf, size_t bytes, int64_t now) {
    if (bytes < 44 || std::memcmp(buf,"HWiS",4)) return {"inactive"};
    auto u32 = [&](size_t off) { return field<uint32_t>(buf+off); };
    if (u32(4) != 1 && u32(4) != 2) return {"unsupported version"};
    size_t header = u32(8) ? 48 : 44;
    if (bytes < header) return {"short header"};
    const auto poll = field<int64_t>(buf+12);
    int64_t max_age = header == 48 ? std::clamp<int64_t>(3LL*u32(44)/1000+1, 6, 60) : 10;
    if (poll > now+2 || poll < now-max_age) return {"stale"};
    const size_t sensors=u32(20), ss=u32(24), ns=u32(28);
    const size_t readings=u32(32), rs=u32(36), nr=u32(40);
    if (sensors<header || sensors>bytes || ss<264 || ns>(bytes-sensors)/ss ||
        readings<sensors+ss*ns || readings>bytes || rs<316 || nr>(bytes-readings)/rs || nr>16384)
        return {"invalid layout"};
    Snapshot out{"ok"};
    out.poll_seconds = poll;
    for (size_t i=0; i<nr; ++i) {
        auto p = buf+readings+i*rs;
        if (field<uint32_t>(p)!=5) continue;  // power
        size_t idx = field<uint32_t>(p+4);
        if (idx>=ns) continue;
        auto sensor = buf+sensors+idx*ss;
        std::string unit = ascii(p+268,16);
        if (unit!="W" && unit!="mW") continue;
        double w = field<double>(p+284) * (unit=="W" ? 1.0 : 0.001);
        if (!std::isfinite(w) || w<0 || w>10000) continue;
        auto id = std::to_string(field<uint32_t>(sensor)) + "-" +
                  std::to_string(field<uint32_t>(sensor+4)) + "-" + std::to_string(field<uint32_t>(p+8));
        out.power.push_back({id, ascii(sensor+8,128), ascii(p+12,128), w});
    }
    return out;
}

inline Snapshot read() {
    struct Handles {
        HANDLE map = nullptr, mutex = nullptr;
        const void* view = nullptr;
        bool held = false;
        ~Handles() {
            if (held) ReleaseMutex(mutex);
            if (mutex) CloseHandle(mutex);
            if (view) UnmapViewOfFile(view);
            if (map) CloseHandle(map);
        }
    } h;
    h.map = OpenFileMappingW(FILE_MAP_READ, FALSE, L"Global\\HWiNFO_SENS_SM2");
    if (!h.map) return {"mapping unavailable", GetLastError()};
    h.mutex = OpenMutexW(SYNCHRONIZE|MUTEX_MODIFY_STATE,FALSE,L"Global\\HWiNFO_SM2_MUTEX");
    if (!h.mutex) return {"mutex unavailable", GetLastError()};
    h.view = MapViewOfFile(h.map,FILE_MAP_READ,0,0,0);
    if (!h.view) return {"map failed", GetLastError()};
    MEMORY_BASIC_INFORMATION info{};
    if (!VirtualQuery(h.view,&info,sizeof info) || info.State != MEM_COMMIT ||
        info.RegionSize<44 || info.RegionSize>8*1024*1024) return {"invalid region"};
    std::vector<uint8_t> copy(info.RegionSize);
    const DWORD wait = WaitForSingleObject(h.mutex,0);
    h.held = wait==WAIT_OBJECT_0 || wait==WAIT_ABANDONED;
    if (wait!=WAIT_OBJECT_0) return {"producer busy or stopped",wait};
    std::memcpy(copy.data(),h.view,copy.size());
    ReleaseMutex(h.mutex);
    h.held = false;
    return parse(copy.data(),copy.size(),std::time(nullptr));
}

// Only exact original labels or an explicit sensor-instance-reading ID.
// Never attribute battery, total system, package or GPU power to Hexagon.
inline const Reading* select(const Snapshot& snap, bool npu, const std::string& id) {
    const Reading* found = nullptr;
    for (auto& r : snap.power) {
        if (!id.empty()) {
            if (id!=r.id) continue;
        } else {
            std::string label = r.label;
            for (char& c : label) if (c>='a' && c<='z') c -= 'a'-'A';
            if (npu ? (label!="NPU" && label!="NPU POWER" && label!="HEXAGON NPU POWER")
                    : (label!="SOC" && label!="SOC POWER" && label!="TOTAL SOC POWER")) continue;
        }
        if (found) return nullptr;
        found = &r;
    }
    return found;
}
inline std::string override_id(bool npu) {
    char buf[64]{};
    DWORD n=GetEnvironmentVariableA(npu ? "HEXEN_HWINFO_NPU" : "HEXEN_HWINFO_SOC",buf,sizeof buf);
    return n>=sizeof buf ? "invalid" : buf;
}
} // namespace hexen_hwinfo
