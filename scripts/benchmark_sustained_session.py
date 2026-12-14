"""Repeatable sustained gameplay & thermal/pacing benchmark runner for HexEn (Preset B 320->384 Fast).

Always runs normal Present1(1) VSync behavior (never Present1(0) synthetic self-test pacing).
Supports two modes:
  1. Live Returnal 20-minute route mode:
       python -m scripts.benchmark_sustained_session --title "Returnal" --minutes 20 --arm async_uncapped
       python -m scripts.benchmark_sustained_session --title "Returnal" --minutes 20 --arm async_45hz
       python -m scripts.benchmark_sustained_session --title "Returnal" --minutes 20 --arm bypass
       python -m scripts.benchmark_sustained_session --title "Returnal" --minutes 20 --arm bypass_relax_power
  2. Controlled live 2880x1800 WGC + Present1(1) Returnal gameplay-clip replay mode:
       python -m scripts.benchmark_sustained_session --replay-returnal --seconds 90 --arms bypass async_uncapped async_45hz bypass_relax_power
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_universal_overlay import COMPILER, build_overlay, resolve_default_bundle, enumerate_windows
from scripts.qnn_game_trace import GameTrace
from nrprobe.dependency_check import resolve_runtime_sdk, sdk_htp_environment

REPLAY_SRC = ROOT / "results" / "probes" / "returnal_replay_player.cpp"
REPLAY_EXE = ROOT / "results" / "probes" / "returnal_replay_player.exe"
DEFAULT_OUT_DIR = ROOT / "results" / "probes" / "sustained_pacing"

ARMS: dict[str, list[str]] = {
    "sync": ["--sync", "--no-npu-deadline"],
    "sync_reproject_60": ["--sync", "--npu-deadline-hz", "60", "--temporal-reprojection"],
    "sync_deadline_60": ["--sync", "--npu-deadline-hz", "60"],
    "bypass": ["--start-off", "--async"],
    "bypass_park": ["--start-off", "--async", "--park-bypass"],
    "async_uncapped": ["--async", "--max-npu-hz", "0"],
    "async_45hz": ["--async", "--max-npu-hz", "45"],
    "bypass_relax_power": ["--start-off", "--async", "--relax-idle-power"],
    "async_legacy_copy": ["--async", "--max-npu-hz", "0", "--legacy-async-copy"],
    "async_legacy_copy_45hz": ["--async", "--max-npu-hz", "45", "--legacy-async-copy"],
    "async_rpc1000": ["--async", "--max-npu-hz", "0", "--rpc-polling-us", "1000"],
    "async_sigskip": ["--async", "--max-npu-hz", "0", "--temporal-sigmoid-skip"],
    "async_reusehist": ["--async", "--max-npu-hz", "0", "--reuse-published-history"],
    "async_parkbypass": ["--async", "--max-npu-hz", "0", "--park-bypass"],
    "async_legacy_b0": [
        "--async",
        "--max-npu-hz",
        "0",
        "--rpc-polling-us",
        "9999",
        "--no-npu-wakeup-prio",
        "--no-temporal-sigmoid-skip",
        "--no-reuse-published-history",
        "--no-park-bypass",
        "--no-relax-idle-power",
        "--no-fast-host-pipeline",
        "--no-fast-npu-lift",
    ],
}


def verify_replay_mode(arm: str, session: dict) -> None:
    """Reject mislabeled timings from older executables that forced async."""
    expected = "--sync" in ARMS[arm]
    actual = session.get("config", {}).get("sync_mode")
    if actual is not expected:
        raise RuntimeError(
            f"Replay arm {arm} expected sync_mode={expected}, got {actual!r}. "
            "Rebuild the overlay before comparing timings."
        )
    if "--temporal-reprojection" in ARMS[arm] and not session["config"].get("temporal_reprojection"):
        raise RuntimeError(f"Replay arm {arm} did not activate temporal reprojection")
    if "--no-npu-deadline" in ARMS[arm] and session["config"].get("npu_deadline_hz", 0) != 0:
        raise RuntimeError(f"Replay arm {arm} unexpectedly enabled a deadline")
    if "--npu-deadline-hz" in ARMS[arm]:
        hz = int(ARMS[arm][ARMS[arm].index("--npu-deadline-hz") + 1])
        if session["config"].get("npu_deadline_hz") != hz:
            raise RuntimeError(f"Replay arm {arm} did not request the expected {hz} Hz deadline")


def build_replay_player() -> Path:
    if REPLAY_EXE.is_file() and REPLAY_EXE.stat().st_mtime >= REPLAY_SRC.stat().st_mtime:
        return REPLAY_EXE
    cmd = [
        str(COMPILER),
        "-O3",
        "-std=c++20",
        "-static",
        "-municode",
        "-D_WIN32_WINNT=0x0A00",
        str(REPLAY_SRC),
        "-o",
        str(REPLAY_EXE),
        "-ld3d11",
        "-ldxgi",
        "-luser32",
        "-lgdi32",
    ]
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Failed building returnal_replay_player.exe:\n{res.stderr}")
    return REPLAY_EXE


_POWERSHELL = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
_TELEMETRY_PS_LOOP = r"""
$ErrorActionPreference = 'SilentlyContinue'
while ($true) {
    $out = [ordered]@{ ts = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() }
    $pm = @{}
    foreach ($r in (Get-CimInstance -ClassName Win32_PerfFormattedData_PowerMeterCounter_EnergyMeter)) {
        if ($r.Name) { $pm[$r.Name] = [int]$r.Power }
    }
    if ($pm.Count -gt 0) { $out.power_mw = $pm }
    $tz = @{}
    foreach ($z in (Get-CimInstance -ClassName Win32_PerfFormattedData_Counters_ThermalZoneInformation)) {
        $hp = [int]$z.HighPrecisionTemperature
        $c = if ($hp -gt 2000 -and $hp -lt 4200) { [math]::Round($hp / 10.0 - 273.15, 2) } elseif ($z.Temperature -gt 200 -and $z.Temperature -lt 420) { [math]::Round($z.Temperature - 273.15, 2) } else { $null }
        if ($null -ne $c -and $z.Name) { $tz[$z.Name] = $c }
    }
    if ($tz.Count -gt 0) { $out.thermal_c = $tz }
    $cpu = Get-CimInstance -ClassName Win32_PerfFormattedData_Counters_ProcessorInformation | Where-Object { $_.Name -eq '_Total' } | Select-Object -First 1
    if ($cpu) {
        $out.cpu_util_pct = [int]$cpu.PercentProcessorUtility
        $out.cpu_mhz = [int]$cpu.ProcessorFrequency
    }
    $bat = Get-CimInstance -ClassName Win32_Battery | Select-Object -First 1
    if ($bat) {
        $out.battery_status = [int]$bat.BatteryStatus
        $out.battery_pct = [int]$bat.EstimatedChargeRemaining
    }
    Write-Output ($out | ConvertTo-Json -Compress -Depth 4)
    [Console]::Out.Flush()
    Start-Sleep -Milliseconds 1000
}
"""


def sample_system_telemetry_once() -> dict[str, object]:
    """Take a single snapshot of Windows EnergyMeter rails (NPU/SoC/System mW), thermal zones, and CPU."""
    ps_once = _TELEMETRY_PS_LOOP.replace("while ($true) {", "$once = $true; while ($once) { $once = $false;").replace("Start-Sleep -Milliseconds 1000", "")
    try:
        r = subprocess.run(
            [str(_POWERSHELL), "-NoProfile", "-NonInteractive", "-Command", ps_once],
            capture_output=True,
            text=True,
            timeout=6.0,
        )
        if r.returncode == 0 and r.stdout.strip():
            return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        pass
    return {"ts": int(time.time() * 1000)}


def integrate_rail_energy_j(
    samples: list[dict[str, object]],
    rail: str,
    window_epoch_ms: tuple[int, int] | None = None,
    target_duration_s: float | None = None,
) -> dict[str, float | int]:
    """Compute time-weighted trapezoidal energy (J) and mean power (W) for an EnergyMeter rail."""
    pts: list[tuple[float, float]] = []
    for s in samples:
        ts = s.get("ts")
        pm = s.get("power_mw")
        if ts is None or not isinstance(pm, dict) or rail not in pm:
            continue
        ts_ms = float(ts)
        if window_epoch_ms is not None:
            if ts_ms < float(window_epoch_ms[0]) - 250.0 or ts_ms > float(window_epoch_ms[1]) + 250.0:
                continue
        pts.append((ts_ms * 0.001, float(pm[rail]) * 0.001))  # (seconds, watts)
    if not pts:
        return {"samples": 0, "mean_w": 0.0, "peak_w": 0.0, "energy_j": 0.0, "covered_s": 0.0}
    pts.sort(key=lambda x: x[0])
    peak_w = max(w for _, w in pts)
    if len(pts) == 1:
        dur = float(target_duration_s) if (target_duration_s is not None and target_duration_s > 0.0) else 0.0
        return {
            "samples": 1,
            "mean_w": round(pts[0][1], 4),
            "peak_w": round(peak_w, 4),
            "energy_j": round(pts[0][1] * dur, 4),
            "covered_s": round(dur, 3),
        }
    trap_j = 0.0
    covered_s = 0.0
    for i in range(len(pts) - 1):
        dt = pts[i + 1][0] - pts[i][0]
        if dt <= 0.0:
            continue
        trap_j += 0.5 * (pts[i][1] + pts[i + 1][1]) * dt
        covered_s += dt
    mean_w = (trap_j / covered_s) if covered_s > 1e-6 else (sum(w for _, w in pts) / len(pts))
    dur_s = float(target_duration_s) if (target_duration_s is not None and target_duration_s > 0.0) else covered_s
    energy_j = mean_w * dur_s
    return {
        "samples": len(pts),
        "mean_w": round(mean_w, 4),
        "peak_w": round(peak_w, 4),
        "energy_j": round(energy_j, 4),
        "covered_s": round(covered_s, 3),
    }


def correction_energy(session: dict, samples: list[dict]) -> dict:
    """Gross rail energy per successful, distinct presentation with a new inference.

    A two-pass correction counts once. A cached re-decode, duplicate presentation
    or unsuccessful present counts zero. Do not infer watts from utilization.
    """
    fresh = session["overall"].get("fresh_corrections")
    distinct = session["overall"].get("distinct_enhanced_presents")
    result = {"fresh_corrections": fresh, "rails": {}, "status": "unavailable",
              "reason": "No fresh corrections"}
    if not fresh:
        return result
    result["reason"] = "Invalid session time window"
    start, end = session["wall_window_epoch_ms"]
    duration = (end - start) / 1000
    if duration <= 0 or abs(session["elapsed_s"] - duration) > 0.25:
        return result
    result["reason"] = ("No power samples" if not any(s.get("power_mw") for s in samples)
                        else "No positive rail with a single source and sufficient time coverage")
    for name in ("NPU", "SOC", "SYSTEM"):
        points = {}
        sources = set()
        for s in samples:
            value = (s.get("power_mw") or {}).get(name)
            ts = s.get("rail_ts", {}).get(name, s.get("ts"))
            if (isinstance(ts, (int, float)) and start <= ts <= end and
                    isinstance(value, (int, float)) and math.isfinite(value) and value >= 0):
                sources.add(s.get("rail_source", {}).get(name, "Windows EnergyMeter"))
                points[ts] = {**s, "ts": ts}
        if len(sources) != 1:
            continue
        times = sorted(points)
        if len(times) < 3 or max(b - a for a, b in zip(times, times[1:])) > 3000:
            continue
        stats = integrate_rail_energy_j(list(points.values()), name, target_duration_s=duration)
        if stats["covered_s"] < 0.8 * duration or stats["mean_w"] <= 0:
            continue
        result["rails"][name] = {**stats, "source": next(iter(sources)), "gross_mj_per_fresh": round(1000 * stats["energy_j"] / fresh, 4)}
        if distinct and distinct >= fresh:
            result["rails"][name]["gross_mj_per_distinct"] = round(1000 * stats["energy_j"] / distinct, 4)
    if result["rails"]:
        result["status"] = "measured"
        del result["reason"]
    return result


class TelemetrySampler:
    """Streams 1 Hz hardware EnergyMeter power rails (NPU/SoC/System mW) & thermal zones from one persistent PowerShell process."""

    def __init__(self, interval_s: float = 1.0, native_exe: Path | None = None) -> None:
        self.native_exe = native_exe
        self.interval_s = interval_s
        self.samples: list[dict[str, object]] = []
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._t0 = 0.0
        self._thr: threading.Thread | None = None

    def start(self) -> None:
        self._t0 = time.monotonic()
        ms = max(250, int(round(self.interval_s * 1000.0)))
        script = _TELEMETRY_PS_LOOP.replace("Start-Sleep -Milliseconds 1000", f"Start-Sleep -Milliseconds {ms}")
        self._proc = subprocess.Popen(
            [str(self.native_exe), "--power-stream"] if self.native_exe else
            [str(_POWERSHELL), "-NoProfile", "-NonInteractive", "-Command", script],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self._thr = threading.Thread(target=self._reader, daemon=True)
        self._thr.start()

    def _reader(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                s = json.loads(line)
                s["elapsed_s"] = round(time.monotonic() - self._t0, 2)
                with self._lock:
                    self.samples.append(s)
            except Exception:
                pass

    def snapshot_samples(self) -> list[dict[str, object]]:
        with self._lock:
            return list(self.samples)

    def wait_for_first_sample(self, timeout_s: float = 8.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self._lock:
                if self.samples:
                    return True
            time.sleep(0.05)
        return False

    def stop(self) -> dict[str, object]:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=4.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        if self._thr is not None:
            self._thr.join(timeout=4.0)
        return self.summarize()

    def summarize(self) -> dict[str, object]:
        samples = self.snapshot_samples()
        if not samples:
            return {"samples": 0}
        max_el = max(float(s.get("elapsed_s", 0.0)) for s in samples)
        win = 300.0 if max_el >= 600.0 else max(1.0, max_el / 3.0)

        def _agg(sub: list[dict[str, object]]) -> dict[str, object]:
            out: dict[str, object] = {"samples": len(sub)}
            rails = ("NPU", "SOC", "SYSTEM", "GPU", "MEMORY", "INFRA", "CPU_CLUSTER_0", "CPU_CLUSTER_1", "CPU_CLUSTER_2")
            for r in rails:
                vals = [
                    float(s["power_mw"][r])
                    for s in sub
                    if isinstance(s.get("power_mw"), dict) and r in s["power_mw"]
                ]
                if vals:
                    out[f"power_{r.lower()}_w_mean"] = round((sum(vals) / len(vals)) / 1000.0, 3)
                    out[f"power_{r.lower()}_w_peak"] = round(max(vals) / 1000.0, 3)
            # Summarize active core thermal zones (exclude static high-offset TZ37 separately so real skin/die rise is clear)
            core_tz_max = []
            tz99_vals = []
            tz1_vals = []
            for s in sub:
                tz = s.get("thermal_c")
                if not isinstance(tz, dict):
                    continue
                if r"\_SB.TZ99" in tz:
                    tz99_vals.append(float(tz[r"\_SB.TZ99"]))
                if r"\_SB.TZ1" in tz:
                    tz1_vals.append(float(tz[r"\_SB.TZ1"]))
                cvals = [float(v) for k, v in tz.items() if "TZ37" not in k and 15.0 < float(v) < 110.0]
                if cvals:
                    core_tz_max.append(max(cvals))
            if core_tz_max:
                out["thermal_max_zone_c_mean"] = round(sum(core_tz_max) / len(core_tz_max), 2)
                out["thermal_max_zone_c_peak"] = round(max(core_tz_max), 2)
            if tz99_vals:
                out["thermal_tz99_c_mean"] = round(sum(tz99_vals) / len(tz99_vals), 2)
                out["thermal_tz99_c_peak"] = round(max(tz99_vals), 2)
            if tz1_vals:
                out["thermal_tz1_c_mean"] = round(sum(tz1_vals) / len(tz1_vals), 2)
            cpu_u = [float(s["cpu_util_pct"]) for s in sub if s.get("cpu_util_pct") is not None]
            if cpu_u:
                out["cpu_util_pct_mean"] = round(sum(cpu_u) / len(cpu_u), 1)
            cpu_m = [float(s["cpu_mhz"]) for s in sub if s.get("cpu_mhz") is not None]
            if cpu_m:
                out["cpu_mhz_mean"] = round(sum(cpu_m) / len(cpu_m), 0)
            return out

        opening = [s for s in samples if float(s.get("elapsed_s", 0.0)) <= win]
        final = [s for s in samples if float(s.get("elapsed_s", 0.0)) >= max(0.0, max_el - win)]
        return {
            "overall": _agg(samples),
            "opening_window": _agg(opening),
            "final_window": _agg(final),
            "raw_sample_count": len(samples),
            "first_sample": samples[0],
            "last_sample": samples[-1],
        }


def prepare_replay_frame_list(work_dir: Path) -> Path:
    sys.path.insert(0, str(ROOT / "results" / "probes"))
    import prep_returnal_frame as prep

    frames_dir = work_dir / "replay_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    # Extract 16 genuine 2880x1800 Returnal frames across 3 distinct gameplay scenes (with motion + cuts)
    plan = [
        ("returnal_live_01", [0, 2, 4, 6, 8, 10]),
        ("blue_boulder_sleeve", [0, 2, 4, 6, 8, 10]),
        ("warm_doorway_edge", [0, 4]),
        ("red_portal_chamber", [0, 4]),
    ]
    idx = 0
    for sc, fidxs in plan:
        raws, _, _ = prep.extract_returnal_frames(sc, fidxs)
        for raw in raws:
            p = frames_dir / f"rf_{idx:02d}_{sc}.bgra"
            if not p.is_file() or p.stat().st_size != len(raw):
                p.write_bytes(raw)
            paths.append(str(p))
            idx += 1
    list_file = work_dir / "replay_frames.txt"
    list_file.write_text("\n".join(paths) + "\n", encoding="utf-8")
    return list_file


def is_on_input_desktop() -> bool:
    """Conservative replay selection. Matching desktop names alone cannot prove capture access."""
    import ctypes as c
    from ctypes import wintypes as w

    try:
        u32 = c.WinDLL("user32")
        k32 = c.WinDLL("kernel32")
        adv = c.WinDLL("advapi32")
        token = w.HANDLE()
        # Query only. AppContainer processes can share the Default desktop
        # name while both monitor capture APIs still return E_ACCESSDENIED.
        if not adv.OpenProcessToken(w.HANDLE(-1), 0x0008, c.byref(token)):
            return False
        try:
            restricted, size = w.DWORD(), w.DWORD()
            if not adv.GetTokenInformation(token, 29, c.byref(restricted), c.sizeof(restricted), c.byref(size)):
                return False
            if restricted.value:
                return False
        finally:
            k32.CloseHandle(token)

        u32.OpenInputDesktop.restype = u32.GetThreadDesktop.restype = w.HANDLE
        hi = u32.OpenInputDesktop(0, False, 0x0001)  # DESKTOP_READOBJECTS
        if not hi:
            return False
        try:
            def name(handle):
                buf = c.create_unicode_buffer(256)
                need = w.DWORD()
                if handle and u32.GetUserObjectInformationW(w.HANDLE(handle), 2, buf, c.sizeof(buf), c.byref(need)):
                    return buf.value.casefold()
                return ""

            active = name(hi)
            return bool(active and active == name(u32.GetThreadDesktop(k32.GetCurrentThreadId())))
        finally:
            u32.CloseDesktop(w.HANDLE(hi))
    except (AttributeError, OSError):
        return False


def run_arm(
    arm: str,
    seconds: int,
    out_dir: Path,
    bundle: Path,
    preset: str,
    boost: float,
    title: str | None,
    replay_list: Path | None,
    threads: int,
    headless_replay: bool = False,
    sdk_htp: bool = False,
    direct_replay: bool = False,
    native_power: bool = False,
    game: tuple[int, int] | None = None,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sess_json = out_dir / f"{arm}_session.json"
    replay_json = out_dir / f"{arm}_replay_presenter.json"
    if sess_json.exists():
        sess_json.unlink()

    replay_proc = None
    target_title = title or "Returnal Replay 2880x1800"
    overlay_exe = build_overlay()
    env = None
    if sdk_htp:
        lib, _ = resolve_runtime_sdk()
        if lib is None:
            raise RuntimeError("QAIRT SDK missing")
        env = sdk_htp_environment(lib)
    if replay_list is not None and not direct_replay:
        exe = build_replay_player()
        replay_proc = subprocess.Popen(
            [
                str(exe),
                "--frames-list",
                str(replay_list),
                "--seconds",
                str(seconds + 6),
                "--out-json",
                str(replay_json),
            ],
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert replay_proc.stderr is not None
        ready_deadline = time.monotonic() + 20.0
        while time.monotonic() < ready_deadline:
            ln = replay_proc.stderr.readline()
            if not ln:
                break
            if "[replay] READY" in ln:
                break
        time.sleep(0.3)

    if headless_replay and replay_list is not None:
        cmd = [
            str(overlay_exe),
            "--config",
            str(bundle),
            "--threads",
            str(threads),
            "--bench-sustained-replay",
            str(replay_list),
            "--preset",
            preset,
            "--fast",
            "--boost",
            f"{boost:.2f}",
            "--session-log",
            str(sess_json),
            "--session-seconds",
            str(seconds),
        ] + ARMS[arm]
    else:
        cmd = [
            str(overlay_exe),
            "--config",
            str(bundle),
            "--threads",
            str(threads),
            *(["--hwnd", str(game[0])] if game else ["--title-match", target_title]),
            "--always-visible",
            "--no-prefs",
            "--hide-menu",
            "--preset",
            preset,
            "--fast",
            "--boost",
            f"{boost:.2f}",
            "--strength",
            "100",
            "--temporal",
            "0.30",
            "--session-log",
            str(sess_json),
            "--session-seconds",
            str(seconds),
        ] + ARMS[arm]

    if direct_replay:
        cmd += ["--no-synth-pan", "--warmup-seconds", "2"]
    mode_lbl = "headless-60Hz" if (headless_replay and replay_list is not None) else "WGC+Present1(1)"
    print(f"[bench] Starting arm={arm} ({seconds}s, {mode_lbl}, preset={preset}, boost={boost:.2f}x)...", flush=True)
    sampler = TelemetrySampler(interval_s=1.0, native_exe=overlay_exe if native_power else None)
    trace = None
    if game:
        if not any((w["hwnd"], w["pid"]) == game for w in enumerate_windows()):
            raise RuntimeError("The selected game window closed or changed")
        trace = GameTrace(game[1], out_dir / f"{arm}_game.csv")
    sampler.start()
    try:
        if trace:
            trace.start(seconds)
        res = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=seconds + 60)
    finally:
        sys_tel = sampler.stop()
        if trace:
            trace.stop()
        if replay_proc is not None:
            try:
                replay_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                replay_proc.terminate()
                replay_proc.wait(timeout=5)

    if res.returncode != 0 or not sess_json.is_file():
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"Arm {arm} failed (rc={res.returncode})")
    if res.stderr:
        for ln in res.stderr.strip().splitlines()[-12:]:
            print("  [ov]", ln, flush=True)

    sess_data = json.loads(sess_json.read_text(encoding="utf-8"))
    verify_replay_mode(arm, sess_data)
    if sess_data["config"]["preset"] != preset:
        raise RuntimeError("Selected preset changed during measurement")
    if game and bool(sess_data["config"]["enabled"]) != ("--start-off" not in ARMS[arm]):
        raise RuntimeError("Overlay enable state changed during measurement")
    sess_data["arm"] = arm
    if trace:
        sess_data["renderer"] = trace.summarize(sess_data)
    sess_data["system_telemetry"] = sys_tel
    sess_data["correction_energy"] = correction_energy(sess_data, sampler.snapshot_samples())
    if replay_proc is not None and replay_json.is_file():
        sess_data["replay_presenter"] = json.loads(replay_json.read_text(encoding="utf-8"))
    sess_json.write_text(json.dumps(sess_data, indent=2) + "\n", encoding="utf-8")
    ov = sess_data["overall"]
    print(
        f"[bench] Done arm={arm}: source_p95={ov['game_frame_p95_ms']:.2f}ms "
        f"(fps={ov['game_fps_avg']:.1f}), distinct_enh_fps={ov['distinct_enhanced_fps']:.1f}, "
        f"age_p95={ov['correction_age_p95_ms']:.2f}ms, qnn_p95={ov['qnn_ms_p95']:.2f}ms, "
        f"npu_calls={sess_data['counters']['npu_calls']}",
        flush=True,
    )
    return sess_data


def select_game(title, windows):
    match = title.strip().casefold()
    candidates = [w for w in windows if match and match in w["title"].casefold()]
    exact = [w for w in candidates if w["title"].casefold() == match]
    candidates = exact or candidates
    if len(candidates) != 1:
        raise ValueError("Use a title identifying exactly one visible game window")
    w = candidates[0]
    return w["hwnd"], w["pid"]


def session_table(summary):
    lines = [f"# HexEn QNN at {summary['preset']}", "",
             "Game intervals come from PresentMon. Source intervals come from capture or replay.",
             "Energy is gross rail mJ per fresh correction. A dash means unavailable.", "",
             "Duty shows frames running with the lower power request over eligible frames.",
             "A fallback means the timing guard returned to BURST.", "",
             "| Run | Source p95 ms | Game FPS | Game p95 ms | QNN p95 ms | Age p95 ms | Fresh/s | Calls | Reused calls | Returns | Duty | NPU mJ | SoC mJ | System mJ |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    notes = set()
    def fmt(value):
        return "-" if value is None else f"{value:.2f}"
    for key, data in summary["arms"].items():
        ov, counters = data["overall"], data["counters"]
        game = data.get("renderer") or {}
        energy = data["correction_energy"]
        for info in (game, energy):
            if info.get("reason"):
                notes.add(info["reason"].replace("\n", " "))
        row = [key, fmt(ov["game_frame_p95_ms"]), fmt(game.get("fps")),
               fmt((game.get("between_presents_ms") or {}).get("p95")),
               fmt(ov["qnn_ms_p95"] if counters["npu_calls"] else None),
               fmt(ov["correction_age_p95_ms"] if ov["distinct_enhanced_presents"] else None),
               fmt(ov.get("fresh_corrections_per_s")), str(counters["npu_calls"]),
               str(counters.get("reused_graph_calls", "-")), str(counters.get("returned_corrections", "-"))]
        guard = (data.get("power_audit") or {}).get("deadline") or {}
        duty = "-"
        if guard.get("inference_frames"):
            duty = f"{guard['duty_frames']}/{guard['inference_frames']}"
            if guard.get("blocked"):
                duty += " fallback"
        row.append(duty)
        row.extend(fmt(energy["rails"].get(rail, {}).get("gross_mj_per_fresh"))
                   for rail in ("NPU", "SOC", "SYSTEM"))
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines + [""] + sorted(notes)) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="HexEn sustained Present1(1) pacing & thermal benchmark.")
    ap.add_argument("--qnn-session", action="store_true", help="Run matched QNN comparisons with native telemetry")
    ap.add_argument("--title", type=str, default=None, help='Live game window title substring (e.g. "Returnal")')
    ap.add_argument("--replay-returnal", action="store_true", help="Run controlled 2880x1800 D3D11 Returnal clip replay")
    ap.add_argument("--headless-replay", action="store_true", help="Use direct 60 Hz async producer/consumer replay + concurrent D3D11 load (auto-selected off interactive Default desktop)")
    ap.add_argument("--minutes", type=float, default=None, help="Duration per arm in minutes (e.g. 20)")
    ap.add_argument("--seconds", type=int, help="Duration per arm in seconds (overridden by --minutes)")
    ap.add_argument("--arm", choices=list(ARMS.keys()), default=None, help="Single arm to run")
    ap.add_argument("--arms", nargs="+", choices=list(ARMS.keys()), default=None, help="Sequence of arms to run")
    ap.add_argument("--preset", type=str)
    ap.add_argument("--boost", type=float, default=1.75)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--native-power", action="store_true", help="Sample NPU and SoC via PDH/HWiNFO in place of CIM system telemetry")
    ap.add_argument("--sdk-htp", action="store_true", help="Use the selected SDK V81 runtime for the overlay child")
    ap.add_argument("--frames-list", type=Path, help="Headless local 2880x1800 BGRA list without a concurrent player")
    ap.add_argument("--rounds", type=int, help="Repeat arms in alternating order")
    ap.add_argument("--out-dir", type=Path)
    args = ap.parse_args()
    game = None
    if args.qnn_session:
        if bool(args.title) == bool(args.frames_list) or args.replay_returnal or args.headless_replay:
            ap.error("Specify --title for live gameplay or --frames-list for local replay")
        if args.title:
            if not is_on_input_desktop():
                ap.error("Live measurement requires an interactive terminal on your gaming desktop")
            try:
                game = select_game(args.title, enumerate_windows())
            except ValueError as exc:
                ap.error(str(exc))
        args.sdk_htp = args.native_power = True
        if not args.arm and not args.arms:
            args.arms = (["bypass"] if game else []) + ["sync", "sync_deadline_60", "sync_reproject_60"]
        args.out_dir = args.out_dir or ROOT / "results/qnn_sessions" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    args.out_dir = args.out_dir or DEFAULT_OUT_DIR
    if args.preset is None:
        args.preset = "1x_384" if args.qnn_session else "2x_320_384"
    if args.threads is None:
        args.threads = 8 if args.qnn_session else 4
    if args.rounds is None:
        args.rounds = 2 if args.qnn_session else 1
    if args.seconds is None:
        args.seconds = 30 if args.qnn_session else 90

    seconds = int(round(args.minutes * 60.0)) if args.minutes is not None else int(args.seconds)
    arms = [args.arm] if args.arm else (args.arms if args.arms else ["bypass", "async_uncapped", "async_45hz", "bypass_relax_power"])
    if game and seconds > 3600:
        ap.error("Live QNN session limit is 60 minutes per arm")
    if args.rounds < 1 or seconds < 1 or len(set(arms)) != len(arms):
        ap.error("Use positive rounds and duration with distinct arms")
    if args.frames_list and (args.replay_returnal or args.title):
        ap.error("Use --frames-list separately from live capture and --replay-returnal")
    bundle = args.config.resolve() if args.config else resolve_default_bundle("unified")
    out_dir = args.out_dir.resolve()
    if args.qnn_session and (out_dir / "sustained_pacing_summary.json").exists():
        ap.error("Use an empty --out-dir or omit it for a timestamped run")
    out_dir.mkdir(parents=True, exist_ok=True)

    replay_list = args.frames_list.resolve() if args.frames_list else (
        prepare_replay_frame_list(out_dir) if (args.replay_returnal or args.headless_replay) else None)
    on_input_desk = is_on_input_desktop()
    use_headless = bool(args.frames_list or args.headless_replay) or (bool(args.replay_returnal) and not on_input_desk)
    if args.replay_returnal and not on_input_desk and not args.headless_replay:
        print(
            "[bench] Note: Interactive desktop capture unavailable or restricted — "
            "auto-selecting --headless-replay (real Hexagon V81 + Oryon NEON + concurrent D3D11 2880x1800 GPU replay + EnergyMeter rails). "
            "Run from an interactive Default desktop terminal for live WGC + Present1(1) scanout.",
            flush=True,
        )
    summary: dict[str, object] = {
        "mode": (
            "headless_local_frames" if args.frames_list else "headless_60hz_plus_d3d11_gpu_replay_2880x1800"
            if use_headless
            else ("replay_returnal_2880x1800" if args.replay_returnal else f"live_window:{args.title or 'Monitor0'}")
        ),
        "on_input_desktop": on_input_desk,
        "seconds_per_arm": seconds,
        "preset": args.preset,
        "bundle": bundle.name,
        "threads": args.threads,
        "boost": args.boost,
        "present_sync_interval": None if use_headless else 1,
        "arms": {},
    }
    order = [(i, arm) for i in range(args.rounds) for arm in (arms if i % 2 == 0 else reversed(arms))]
    summary["planned_arms"] = len(order)
    sum_path = out_dir / "sustained_pacing_summary.json"
    print(f"[bench] Saving each completed arm to {sum_path}", flush=True)
    for index, (i, arm) in enumerate(order):
        data = run_arm(
            arm=arm,
            seconds=seconds,
            out_dir=out_dir if args.rounds == 1 else out_dir / f"round_{i+1}",
            bundle=bundle,
            preset=args.preset,
            boost=args.boost,
            title=args.title,
            replay_list=replay_list,
            threads=args.threads,
            headless_replay=use_headless,
            sdk_htp=args.sdk_htp,
            native_power=args.native_power,
            direct_replay=bool(args.frames_list),
            game=game,
        )
        key = arm if args.rounds == 1 else f"{i+1}_{arm}"
        summary["arms"][key] = {
            "config": data["config"],
            "renderer": data.get("renderer"),
            "correction_energy": data["correction_energy"],
            "overall": data["overall"],
            "opening_window": data["opening_window"],
            "final_window": data["final_window"],
            "counters": data["counters"],
            "power_source": data.get("power_source"),
            "power_audit": data.get("power_audit"),
            "sync_replay": data.get("sync_replay"),
            "process_cpu": data.get("process_cpu"),
            "async_handoff": data.get("async_handoff"),
            "replay_presenter": data.get("replay_presenter"),
            "system_telemetry_summary": {
                k: v for k, v in data.get("system_telemetry", {}).items() if k in ("overall", "opening_window", "final_window")
            },
        }
        tmp = sum_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        tmp.replace(sum_path)
        if args.qnn_session:
            (out_dir / "summary.md").write_text(session_table(summary), encoding="utf-8")
        if index + 1 < len(order):
            time.sleep(1.0 if args.frames_list else 5.0)

    print(f"[bench] Wrote summary -> {sum_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
