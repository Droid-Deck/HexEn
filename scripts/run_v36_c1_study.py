"""Deep Evaluation & Sustained-Performance Tuning Harness for Candidate 1 (FastRPC Polling & Wakeup).

Evaluates tweaked Candidate 1 variants on V3.6 Preset B 320x192 -> 384x224 (uncapped async, Fast,
1.75x boost, 2880x1800) across three cleanly separated headless silicon regimes:
  - Benchmark A: Standalone 120 Hz matched-service interleaved screen (AB/BA/AB/BA)
  - Benchmark B: Contested multi-core CPU game-load screen (AB/BA with NORMAL-priority game workers)
  - Benchmark C: Sustained combined Adreno X2-90 GPU + Oryon CPU + Hexagon V81 thermal/power soak
                 (180 s continuous per arm with opening 60 s vs final 60 s and thermal cooldown gate)

All headless results are explicitly labeled separate from interactive Default-desktop Present1(1) runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmark_sustained_session import (
    TelemetrySampler,
    integrate_rail_energy_j,
    is_on_input_desktop,
)
from scripts.run_universal_overlay import EXE_PATH, resolve_default_bundle
from scripts.run_v36_energy_candidates import (
    PREDECLARED_TOLERANCES,
    prepare_energy_returnal_reel,
)

DEFAULT_OUT_DIR = ROOT / "results" / "probes" / "v36_c1_study"
STRESSOR_EXE = ROOT / "results" / "probes" / "game_load_stressor.exe"
REEL_DIR = ROOT / "results" / "probes" / "v36_energy_candidates"


def build_c1_flags(cfg: dict[str, object]) -> list[str]:
    flags: list[str] = []
    rpc = int(cfg.get("rpc_polling_us", -1))
    if rpc >= 0:
        flags += ["--rpc-polling-us", str(rpc)]
    rpc2 = int(cfg.get("rpc_polling_pass2_us", -1))
    if rpc2 >= 0:
        flags += ["--rpc-polling-pass2-us", str(rpc2)]
    clat = int(cfg.get("rpc_control_latency_us", -1))
    if clat >= 0:
        flags += ["--rpc-control-latency-us", str(clat)]
    if cfg.get("npu_wakeup_prio", False):
        flags.append("--npu-wakeup-prio")
    if cfg.get("temporal_sigmoid_skip", False):
        flags.append("--temporal-sigmoid-skip")
    if cfg.get("reuse_published_history", False):
        flags.append("--reuse-published-history")
    return flags


def discover_power_rails(samples: list[dict[str, object]]) -> list[str]:
    rails: set[str] = set()
    for s in samples:
        pm = s.get("power_mw")
        if isinstance(pm, dict):
            rails.update(str(k) for k in pm.keys())
    return sorted(rails)


def summarize_thermals(
    samples: list[dict[str, object]],
    win_tup: tuple[int, int] | None,
) -> dict[str, dict[str, float]]:
    by_zone: dict[str, list[tuple[float, float]]] = {}
    for s in samples:
        ts = s.get("ts")
        tz = s.get("thermal_c")
        if ts is None or not isinstance(tz, dict):
            continue
        ts_ms = float(ts)
        if win_tup is not None:
            if ts_ms < float(win_tup[0]) - 500.0 or ts_ms > float(win_tup[1]) + 500.0:
                continue
        for k, v in tz.items():
            try:
                by_zone.setdefault(str(k), []).append((ts_ms, float(v)))
            except (TypeError, ValueError):
                pass
    out: dict[str, dict[str, float]] = {}
    for k, pts in sorted(by_zone.items()):
        pts.sort(key=lambda x: x[0])
        vals = [v for _, v in pts]
        out[k] = {
            "start_c": round(vals[0], 2),
            "mean_c": round(statistics.mean(vals), 2),
            "peak_c": round(max(vals), 2),
            "end_c": round(vals[-1], 2),
        }
    return out


def summarize_all_rails(
    samples: list[dict[str, object]],
    win_tup: tuple[int, int] | None,
    elapsed_s: float,
) -> dict[str, dict[str, float | int]]:
    rails = discover_power_rails(samples)
    out: dict[str, dict[str, float | int]] = {}
    for r in rails:
        out[r] = integrate_rail_energy_j(samples, r, win_tup, elapsed_s)
    return out


def current_soc_temp_c(sampler: TelemetrySampler) -> tuple[str, float | None]:
    samples = sampler.snapshot_samples()
    for s in reversed(samples):
        tz = s.get("thermal_c")
        if not isinstance(tz, dict) or not tz:
            continue
        for pref in ("\\_TZ.TZ99", "TZ99", "\\_TZ.TZ1", "TZ1"):
            for k, v in tz.items():
                if pref.lower() in str(k).lower():
                    return str(k), float(v)
        first_k = sorted(tz.keys())[0]
        return str(first_k), float(tz[first_k])
    return "", None


def wait_for_thermal_cooldown(
    sampler: TelemetrySampler,
    target_c: float | None,
    tol_c: float = 1.0,
    max_wait_s: float = 90.0,
) -> dict[str, object]:
    """Wait until primary die thermal zone cools back to within target_c + tol_c."""
    z0, t0 = current_soc_temp_c(sampler)
    if target_c is None or t0 is None:
        return {"zone": z0, "start_c": t0, "end_c": t0, "waited_s": 0.0, "matched": True}
    t_start = time.monotonic()
    cur_t = t0
    while cur_t > (target_c + tol_c) and (time.monotonic() - t_start) < max_wait_s:
        time.sleep(2.0)
        _, nxt = current_soc_temp_c(sampler)
        if nxt is not None:
            cur_t = nxt
    waited = time.monotonic() - t_start
    print(
        f"[cooldown] zone={z0} start={t0:.1f}C -> now={cur_t:.1f}C "
        f"(target<={target_c + tol_c:.1f}C, waited={waited:.1f}s)",
        flush=True,
    )
    return {
        "zone": z0,
        "target_c": round(target_c, 2),
        "start_c": round(t0, 2),
        "end_c": round(cur_t, 2),
        "waited_s": round(waited, 2),
        "matched": cur_t <= (target_c + tol_c),
    }


def smoke_test_stressor(
    out_dir: Path,
    gpu_passes: int,
    gpu_alu_iters: int,
    cpu_workers: int,
    seconds: int,
) -> dict[str, object]:
    if not STRESSOR_EXE.is_file():
        raise FileNotFoundError(f"Missing {STRESSOR_EXE}; compile results/probes/game_load_stressor.cpp first.")
    out_dir.mkdir(parents=True, exist_ok=True)
    smoke_json = out_dir / "stressor_smoke.json"
    sampler = TelemetrySampler(interval_s=0.5)
    sampler.start()
    time.sleep(1.5)
    try:
        cmd = [
            str(STRESSOR_EXE),
            "--seconds",
            str(seconds),
            "--warmup-seconds",
            "1",
            "--gpu-passes",
            str(gpu_passes),
            "--gpu-alu-iters",
            str(gpu_alu_iters),
            "--cpu-workers",
            str(cpu_workers),
            "--out-json",
            str(smoke_json),
        ]
        res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=seconds + 30)
        if res.returncode != 0 or not smoke_json.is_file():
            raise RuntimeError(f"Stressor smoke test failed (rc={res.returncode}):\n{res.stderr}")
        time.sleep(0.8)
        samples = sampler.snapshot_samples()
    finally:
        sampler.stop()

    st = json.loads(smoke_json.read_text(encoding="utf-8"))
    win = st.get("wall_window_epoch_ms")
    win_tup = (int(win[0]), int(win[1])) if isinstance(win, list) and len(win) == 2 else None
    rails = summarize_all_rails(samples, win_tup, float(st["elapsed_s"]))
    therms = summarize_thermals(samples, win_tup)
    summary = {
        "stressor": st,
        "rails_w": {k: v["mean_w"] for k, v in rails.items()},
        "rails_peak_w": {k: v["peak_w"] for k, v in rails.items()},
        "thermals_c": therms,
    }
    (out_dir / "stressor_smoke_telemetry.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def run_one_replay_arm(
    tag: str,
    bundle: Path,
    reel_list: Path,
    out_dir: Path,
    cfg: dict[str, object],
    seconds: int,
    threads: int,
    sampler: TelemetrySampler,
    replay_hz: float = 120.0,
    warmup_seconds: int = 2,
    stressor_cfg: dict[str, object] | None = None,
) -> dict[str, object]:
    """Run one active 2x_320_384 replay arm, optionally alongside game_load_stressor.exe."""
    sess_json = out_dir / f"{tag}_session.json"
    stressor_json = out_dir / f"{tag}_stressor.json"
    for p in (sess_json, stressor_json):
        if p.exists():
            p.unlink()

    stressor_proc: subprocess.Popen[str] | None = None
    if stressor_cfg is not None:
        scmd = [
            str(STRESSOR_EXE),
            "--seconds",
            str(seconds + warmup_seconds + 8),
            "--warmup-seconds",
            "0",
            "--gpu-passes",
            str(int(stressor_cfg.get("gpu_passes", 0))),
            "--gpu-alu-iters",
            str(int(stressor_cfg.get("gpu_alu_iters", 40))),
            "--cpu-workers",
            str(int(stressor_cfg.get("cpu_workers", 0))),
            "--cpu-duty-pct",
            str(int(stressor_cfg.get("cpu_duty_pct", 100))),
            "--out-json",
            str(stressor_json),
        ]
        if float(stressor_cfg.get("target_gpu_fps", 0.0)) > 0.0:
            scmd += ["--target-gpu-fps", str(stressor_cfg["target_gpu_fps"])]
        stressor_proc = subprocess.Popen(
            scmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        # Wait until stressor prints READY so GPU/CPU load is steady BEFORE overlay warmup begins
        ready_deadline = time.monotonic() + 20.0
        ready_ok = False
        assert stressor_proc.stderr is not None
        while time.monotonic() < ready_deadline:
            line = stressor_proc.stderr.readline()
            if not line:
                if stressor_proc.poll() is not None:
                    break
                time.sleep(0.05)
                continue
            if "READY:" in line:
                ready_ok = True
                break
        if not ready_ok:
            stressor_proc.kill()
            raise RuntimeError(f"game_load_stressor failed to reach READY for {tag}")
        time.sleep(0.5)

    cmd = [
        str(EXE_PATH),
        "--config",
        str(bundle),
        "--threads",
        str(threads),
        "--no-prefs",
        "--bench-sustained-replay",
        str(reel_list),
        "--no-synth-pan",
        "--replay-hz",
        f"{replay_hz:.1f}",
        "--warmup-seconds",
        str(warmup_seconds),
        "--preset",
        "2x_320_384",
        "--fast",
        "--boost",
        "1.75",
        "--async",
        "--max-npu-hz",
        "0",
        "--session-log",
        str(sess_json),
        "--session-seconds",
        str(seconds),
    ] + build_c1_flags(cfg)

    try:
        res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=seconds + warmup_seconds + 90)
        if res.returncode != 0 or not sess_json.is_file():
            print(res.stderr, file=sys.stderr)
            raise RuntimeError(f"Active replay {tag} failed (rc={res.returncode})")
    finally:
        if stressor_proc is not None:
            try:
                stressor_proc.wait(timeout=20.0)
            except subprocess.TimeoutExpired:
                stressor_proc.terminate()
                try:
                    stressor_proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    stressor_proc.kill()

    time.sleep(0.6)
    data = json.loads(sess_json.read_text(encoding="utf-8"))
    win = data.get("wall_window_epoch_ms")
    win_tup = (int(win[0]), int(win[1])) if isinstance(win, list) and len(win) == 2 else None
    elapsed_s = float(data["elapsed_s"])
    samples = sampler.snapshot_samples()
    rails = summarize_all_rails(samples, win_tup, elapsed_s)
    therms = summarize_thermals(samples, win_tup)

    # Opening vs final sub-window energy & thermals for sustained runs
    open_win_rails: dict[str, float] = {}
    final_win_rails: dict[str, float] = {}
    open_therms: dict[str, dict[str, float]] = {}
    final_therms: dict[str, dict[str, float]] = {}
    if win_tup is not None and elapsed_s >= 30.0:
        w_ms = int((60.0 if elapsed_s >= 180.0 else (elapsed_s / 3.0)) * 1000.0)
        ow_tup = (win_tup[0], min(win_tup[1], win_tup[0] + w_ms))
        fw_tup = (max(win_tup[0], win_tup[1] - w_ms), win_tup[1])
        ow_s = max(1.0, (ow_tup[1] - ow_tup[0]) * 0.001)
        fw_s = max(1.0, (fw_tup[1] - fw_tup[0]) * 0.001)
        open_win_rails = {k: float(v["mean_w"]) for k, v in summarize_all_rails(samples, ow_tup, ow_s).items()}
        final_win_rails = {k: float(v["mean_w"]) for k, v in summarize_all_rails(samples, fw_tup, fw_s).items()}
        open_therms = summarize_thermals(samples, ow_tup)
        final_therms = summarize_thermals(samples, fw_tup)

    soc_e = rails.get("SOC", {"mean_w": 0.0, "energy_j": 0.0, "samples": 0})
    npu_e = rails.get("NPU", {"mean_w": 0.0, "energy_j": 0.0, "samples": 0})
    gpu_e = rails.get("GPU", {"mean_w": 0.0, "energy_j": 0.0, "samples": 0})
    sys_e = rails.get("SYSTEM", {"mean_w": 0.0, "energy_j": 0.0, "samples": 0})

    ov = data["overall"]
    op = data.get("opening_window", {})
    fn = data.get("final_window", {})
    dist_n = int(ov["distinct_enhanced_presents"])
    soc_j_per_eff = (float(soc_e["energy_j"]) / dist_n) if dist_n > 0 else 0.0
    npu_j_per_eff = (float(npu_e["energy_j"]) / dist_n) if dist_n > 0 else 0.0
    pcpu = data.get("process_cpu", {})
    ah = data.get("async_handoff", {})
    ps = data.get("power_source") or {}

    stressor_data = json.loads(stressor_json.read_text(encoding="utf-8")) if stressor_json.is_file() else None

    summary: dict[str, object] = {
        "tag": tag,
        "cfg": cfg,
        "elapsed_s": elapsed_s,
        "ac_line_status": ps.get("ac_line_status"),
        "battery_percent": ps.get("battery_percent"),
        "distinct_enhanced_presents": dist_n,
        "distinct_enhanced_fps": float(ov["distinct_enhanced_fps"]),
        "correction_age_p50_ms": float(ov["correction_age_p50_ms"]),
        "correction_age_p95_ms": float(ov["correction_age_p95_ms"]),
        "game_frame_p50_ms": float(ov["game_frame_p50_ms"]),
        "game_frame_p95_ms": float(ov["game_frame_p95_ms"]),
        "qnn_ms_med": float(ov["qnn_ms_med"]),
        "qnn_ms_p95": float(ov["qnn_ms_p95"]),
        "pass1_qnn_ms_med": float(ah.get("pass1_qnn_ms_med", 0.0)),
        "pass1_qnn_ms_p95": float(ah.get("pass1_qnn_ms_p95", 0.0)),
        "pass2_qnn_ms_med": float(ah.get("pass2_qnn_ms_med", 0.0)),
        "pass2_qnn_ms_p95": float(ah.get("pass2_qnn_ms_p95", 0.0)),
        "pass1_qnn_cpu_ms_per_effect": float(ah.get("pass1_qnn_cpu_ms_per_effect", 0.0)),
        "pass2_qnn_cpu_ms_per_effect": float(ah.get("pass2_qnn_cpu_ms_per_effect", 0.0)),
        "qnn_exec_thread_cpu_ms_per_effect": float(ah.get("qnn_exec_thread_cpu_ms_per_effect", 0.0)),
        "process_cpu_ms_per_effect": float(pcpu.get("ms_per_fresh_effect", 0.0)),
        "process_cpu_pct_of_wall": float(pcpu.get("pct_of_wall", 0.0)),
        "soc_w_mean": float(soc_e["mean_w"]),
        "soc_joules": float(soc_e["energy_j"]),
        "soc_j_per_fresh_effect": round(soc_j_per_eff, 6),
        "npu_w_mean": float(npu_e["mean_w"]),
        "npu_j_per_fresh_effect": round(npu_j_per_eff, 6),
        "gpu_w_mean": float(gpu_e["mean_w"]),
        "system_w_mean": float(sys_e["mean_w"]),
        "all_rails_w_mean": {k: float(v["mean_w"]) for k, v in rails.items()},
        "thermals_c": therms,
        "opening_window": {
            "distinct_enhanced_fps": float(op.get("distinct_enhanced_fps", 0.0)),
            "correction_age_p50_ms": float(op.get("correction_age_p50_ms", 0.0)),
            "correction_age_p95_ms": float(op.get("correction_age_p95_ms", 0.0)),
            "game_frame_p95_ms": float(op.get("game_frame_p95_ms", 0.0)),
            "qnn_ms_med": float(op.get("qnn_ms_med", 0.0)),
            "qnn_ms_p95": float(op.get("qnn_ms_p95", 0.0)),
            "rails_w": open_win_rails,
            "thermals_c": open_therms,
        },
        "final_window": {
            "distinct_enhanced_fps": float(fn.get("distinct_enhanced_fps", 0.0)),
            "correction_age_p50_ms": float(fn.get("correction_age_p50_ms", 0.0)),
            "correction_age_p95_ms": float(fn.get("correction_age_p95_ms", 0.0)),
            "game_frame_p95_ms": float(fn.get("game_frame_p95_ms", 0.0)),
            "qnn_ms_med": float(fn.get("qnn_ms_med", 0.0)),
            "qnn_ms_p95": float(fn.get("qnn_ms_p95", 0.0)),
            "rails_w": final_win_rails,
            "thermals_c": final_therms,
        },
        "power_audit": data.get("power_audit"),
        "stressor": stressor_data,
        "session_json": str(sess_json.relative_to(ROOT).as_posix()),
    }
    print(
        f"  [{tag}] fps={summary['distinct_enhanced_fps']:.2f} "
        f"age_p50/p95={summary['correction_age_p50_ms']:.2f}/{summary['correction_age_p95_ms']:.2f}ms "
        f"game_p95={summary['game_frame_p95_ms']:.2f}ms "
        f"qnn={summary['qnn_ms_med']:.2f}/{summary['qnn_ms_p95']:.2f}ms "
        f"qnn_cpu={summary['qnn_exec_thread_cpu_ms_per_effect']:.2f}ms "
        f"SoC={summary['soc_w_mean']:.2f}W GPU={summary['gpu_w_mean']:.2f}W "
        f"SoC_J/eff={summary['soc_j_per_fresh_effect']:.4f}",
        flush=True,
    )
    return summary


def aggregate_interleaved_ab(
    name: str,
    bundle: Path,
    reel_list: Path,
    out_dir: Path,
    base_cfg: dict[str, object],
    cand_cfg: dict[str, object],
    pairs: int,
    seconds: int,
    threads: int,
    sampler: TelemetrySampler,
    replay_hz: float = 120.0,
    warmup_seconds: int = 2,
    stressor_cfg: dict[str, object] | None = None,
) -> dict[str, object]:
    """Run interleaved AB/BA/... pairs to cancel thermal/power drift."""
    print(f"\n=== Interleaved AB/BA: {name} (pairs={pairs}, {seconds}s/arm, replay_hz={replay_hz}) ===", flush=True)
    base_runs: list[dict[str, object]] = []
    cand_runs: list[dict[str, object]] = []
    pair_deltas: list[dict[str, float]] = []

    for pi in range(pairs):
        order = ("base", "cand") if (pi % 2 == 0) else ("cand", "base")
        pair_res: dict[str, dict[str, object]] = {}
        for role in order:
            cfg = base_cfg if role == "base" else cand_cfg
            tag = f"{name}_p{pi}_{role}"
            pair_res[role] = run_one_replay_arm(
                tag=tag,
                bundle=bundle,
                reel_list=reel_list,
                out_dir=out_dir,
                cfg=cfg,
                seconds=seconds,
                threads=threads,
                sampler=sampler,
                replay_hz=replay_hz,
                warmup_seconds=warmup_seconds,
                stressor_cfg=stressor_cfg,
            )
            time.sleep(1.5)
        b = pair_res["base"]
        c = pair_res["cand"]
        base_runs.append(b)
        cand_runs.append(c)
        pair_deltas.append(
            {
                "pair": pi,
                "delta_fps": float(c["distinct_enhanced_fps"]) - float(b["distinct_enhanced_fps"]),
                "delta_age_p50_ms": float(c["correction_age_p50_ms"]) - float(b["correction_age_p50_ms"]),
                "delta_age_p95_ms": float(c["correction_age_p95_ms"]) - float(b["correction_age_p95_ms"]),
                "delta_game_p95_ms": float(c["game_frame_p95_ms"]) - float(b["game_frame_p95_ms"]),
                "delta_qnn_med_ms": float(c["qnn_ms_med"]) - float(b["qnn_ms_med"]),
                "delta_qnn_p95_ms": float(c["qnn_ms_p95"]) - float(b["qnn_ms_p95"]),
                "delta_qnn_cpu_ms": float(c["qnn_exec_thread_cpu_ms_per_effect"])
                - float(b["qnn_exec_thread_cpu_ms_per_effect"]),
                "delta_proc_cpu_ms": float(c["process_cpu_ms_per_effect"]) - float(b["process_cpu_ms_per_effect"]),
                "delta_soc_w": float(c["soc_w_mean"]) - float(b["soc_w_mean"]),
                "delta_soc_j_per_eff": float(c["soc_j_per_fresh_effect"]) - float(b["soc_j_per_fresh_effect"]),
            }
        )

    def mean_key(runs: list[dict[str, object]], k: str) -> float:
        return round(statistics.mean(float(r[k]) for r in runs), 6)

    keys = [
        "distinct_enhanced_fps",
        "correction_age_p50_ms",
        "correction_age_p95_ms",
        "game_frame_p95_ms",
        "qnn_ms_med",
        "qnn_ms_p95",
        "pass1_qnn_ms_med",
        "pass2_qnn_ms_med",
        "qnn_exec_thread_cpu_ms_per_effect",
        "process_cpu_ms_per_effect",
        "soc_w_mean",
        "npu_w_mean",
        "gpu_w_mean",
        "soc_j_per_fresh_effect",
    ]
    base_mean = {k: mean_key(base_runs, k) for k in keys}
    cand_mean = {k: mean_key(cand_runs, k) for k in keys}
    deltas = {
        k: round(cand_mean[k] - base_mean[k], 6)
        for k in keys
    }
    rel_soc_j_pct = (
        round((deltas["soc_j_per_fresh_effect"] / base_mean["soc_j_per_fresh_effect"]) * 100.0, 2)
        if base_mean["soc_j_per_fresh_effect"] > 0
        else 0.0
    )
    service_ok = (
        deltas["distinct_enhanced_fps"] >= float(PREDECLARED_TOLERANCES["fresh_fps_drop_tol"])
        and deltas["correction_age_p95_ms"] <= float(PREDECLARED_TOLERANCES["correction_age_p95_increase_tol_ms"])
        and deltas["game_frame_p95_ms"] <= float(PREDECLARED_TOLERANCES["game_frame_p95_increase_tol_ms"])
    )
    res_obj = {
        "name": name,
        "pairs": pairs,
        "seconds_per_arm": seconds,
        "replay_hz": replay_hz,
        "base_cfg": base_cfg,
        "cand_cfg": cand_cfg,
        "stressor_cfg": stressor_cfg,
        "base_mean": base_mean,
        "cand_mean": cand_mean,
        "deltas": deltas,
        "relative_soc_j_per_effect_pct": rel_soc_j_pct,
        "service_within_tolerances": service_ok,
        "pair_deltas": pair_deltas,
        "base_runs": base_runs,
        "cand_runs": cand_runs,
    }
    print(
        f"  => {name}: dFPS={deltas['distinct_enhanced_fps']:+.2f} "
        f"dAgeP50/P95={deltas['correction_age_p50_ms']:+.2f}/{deltas['correction_age_p95_ms']:+.2f}ms "
        f"dGameP95={deltas['game_frame_p95_ms']:+.2f}ms "
        f"dQNN={deltas['qnn_ms_med']:+.2f}/{deltas['qnn_ms_p95']:+.2f}ms "
        f"dSoC={deltas['soc_w_mean']:+.2f}W dJ/eff={rel_soc_j_pct:+.1f}% "
        f"service_ok={service_ok}",
        flush=True,
    )
    return res_obj


def main() -> int:
    ap = argparse.ArgumentParser(description="Candidate 1 Deep Evaluation & Sustained Performance Study")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--smoke-stressor", action="store_true")
    ap.add_argument("--gpu-passes", type=int, default=6)
    ap.add_argument("--gpu-alu-iters", type=int, default=40)
    ap.add_argument("--cpu-workers", type=int, default=10)
    ap.add_argument("--bench-a", action="store_true", help="Standalone 120 Hz matched-service AB/BA screen")
    ap.add_argument("--bench-b", action="store_true", help="Multi-core CPU game contention AB/BA screen")
    ap.add_argument("--bench-c", action="store_true", help="Sustained Adreno GPU + Oryon CPU + Hexagon V81 soak")
    ap.add_argument("--pairs-a", type=int, default=4)
    ap.add_argument("--seconds-a", type=int, default=16)
    ap.add_argument("--pairs-b", type=int, default=2)
    ap.add_argument("--seconds-b", type=int, default=20)
    ap.add_argument("--soak-seconds", type=int, default=180)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke_stressor:
        smoke_test_stressor(out_dir, args.gpu_passes, args.gpu_alu_iters, args.cpu_workers, seconds=6)
        return 0

    run_a = args.all or args.bench_a
    run_b = args.all or args.bench_b
    run_c = args.all or args.bench_c
    if not (run_a or run_b or run_c):
        run_a = run_b = run_c = True

    bundle = resolve_default_bundle("unified")
    reel_list, _, _ = prepare_energy_returnal_reel(REEL_DIR)
    summary_path = out_dir / "v36_c1_study_summary.json"
    summary: dict[str, object] = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    )
    summary["execution_context"] = {
        "headless_silicon_benchmark": True,
        "on_input_desktop": is_on_input_desktop(),
        "preset": "2x_320_384",
        "composition": "Fast",
        "boost": 1.75,
        "replay_hz": 120.0,
        "tolerances": PREDECLARED_TOLERANCES,
    }

    base_cfg: dict[str, object] = {"rpc_polling_us": 9999}

    sampler = TelemetrySampler(interval_s=0.5)
    sampler.start()
    time.sleep(1.5)
    try:
        if run_a:
            variants_a: list[tuple[str, dict[str, object]]] = [
                ("C1_200_prio", {"rpc_polling_us": 200, "npu_wakeup_prio": True}),
                ("C1_1000_prio", {"rpc_polling_us": 1000, "npu_wakeup_prio": True}),
                ("C1_6200_static", {"rpc_polling_us": 6200, "npu_wakeup_prio": False}),
                (
                    "C1_asym_6400_200_prio",
                    {"rpc_polling_us": 6400, "rpc_polling_pass2_us": 200, "npu_wakeup_prio": True},
                ),
                (
                    "C1_200_prio_c2c3",
                    {
                        "rpc_polling_us": 200,
                        "npu_wakeup_prio": True,
                        "temporal_sigmoid_skip": True,
                        "reuse_published_history": True,
                    },
                ),
                (
                    "C1_1000_prio_c2c3",
                    {
                        "rpc_polling_us": 1000,
                        "npu_wakeup_prio": True,
                        "temporal_sigmoid_skip": True,
                        "reuse_published_history": True,
                    },
                ),
            ]
            bench_a_out: dict[str, object] = {}
            for vname, vcfg in variants_a:
                bench_a_out[vname] = aggregate_interleaved_ab(
                    name=f"benchA_{vname}",
                    bundle=bundle,
                    reel_list=reel_list,
                    out_dir=out_dir / "bench_a",
                    base_cfg=base_cfg,
                    cand_cfg=vcfg,
                    pairs=args.pairs_a,
                    seconds=args.seconds_a,
                    threads=args.threads,
                    sampler=sampler,
                    replay_hz=120.0,
                    warmup_seconds=2,
                    stressor_cfg=None,
                )
            summary["bench_a_standalone_120hz"] = bench_a_out
            summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        if run_b:
            cpu_stressor = {"gpu_passes": 0, "cpu_workers": 14, "cpu_duty_pct": 100}
            variants_b: list[tuple[str, dict[str, object]]] = [
                ("C1_200_prio", {"rpc_polling_us": 200, "npu_wakeup_prio": True}),
                ("C1_1000_prio", {"rpc_polling_us": 1000, "npu_wakeup_prio": True}),
                (
                    "C1_200_prio_c2c3",
                    {
                        "rpc_polling_us": 200,
                        "npu_wakeup_prio": True,
                        "temporal_sigmoid_skip": True,
                        "reuse_published_history": True,
                    },
                ),
            ]
            bench_b_out: dict[str, object] = {}
            for vname, vcfg in variants_b:
                bench_b_out[vname] = aggregate_interleaved_ab(
                    name=f"benchB_cpu14_{vname}",
                    bundle=bundle,
                    reel_list=reel_list,
                    out_dir=out_dir / "bench_b",
                    base_cfg=base_cfg,
                    cand_cfg=vcfg,
                    pairs=args.pairs_b,
                    seconds=args.seconds_b,
                    threads=args.threads,
                    sampler=sampler,
                    replay_hz=120.0,
                    warmup_seconds=2,
                    stressor_cfg=cpu_stressor,
                )
            summary["bench_b_cpu_contention"] = bench_b_out
            summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        if run_c:
            print(
                f"\n=== Benchmark C: Sustained Adreno GPU + Oryon CPU + Hexagon V81 Soak "
                f"({args.soak_seconds}s/arm, gpu_passes={args.gpu_passes}, alu={args.gpu_alu_iters}, "
                f"cpu_workers={args.cpu_workers}) ===",
                flush=True,
            )
            soak_stressor = {
                "gpu_passes": args.gpu_passes,
                "gpu_alu_iters": args.gpu_alu_iters,
                "cpu_workers": args.cpu_workers,
                "cpu_duty_pct": 85,
            }
            soak_arms: list[tuple[str, dict[str, object]]] = [
                ("B0_9999_run1", base_cfg),
                ("C1_1000_prio", {"rpc_polling_us": 1000, "npu_wakeup_prio": True}),
                (
                    "C1_1000_prio_c2c3",
                    {
                        "rpc_polling_us": 1000,
                        "npu_wakeup_prio": True,
                        "temporal_sigmoid_skip": True,
                        "reuse_published_history": True,
                    },
                ),
                ("B0_9999_run2", base_cfg),
            ]
            t_wait0 = time.monotonic()
            z_ref, t_ref = current_soc_temp_c(sampler)
            while t_ref is None and (time.monotonic() - t_wait0) < 6.0:
                time.sleep(0.5)
                z_ref, t_ref = current_soc_temp_c(sampler)
            print(f"[bench_c] Baseline die temp reference: {z_ref}={t_ref}C", flush=True)
            soak_out: dict[str, object] = {
                "stressor_cfg": soak_stressor,
                "soak_seconds": args.soak_seconds,
                "temp_reference": {"zone": z_ref, "start_c": t_ref},
                "arms": {},
            }
            for idx, (aname, acfg) in enumerate(soak_arms):
                cooldown_info = (
                    wait_for_thermal_cooldown(sampler, t_ref, tol_c=1.0, max_wait_s=120.0)
                    if idx > 0
                    else {"zone": z_ref, "start_c": t_ref, "end_c": t_ref, "waited_s": 0.0, "matched": True}
                )
                arm_res = run_one_replay_arm(
                    tag=f"benchC_soak_{aname}",
                    bundle=bundle,
                    reel_list=reel_list,
                    out_dir=out_dir / "bench_c",
                    cfg=acfg,
                    seconds=args.soak_seconds,
                    threads=args.threads,
                    sampler=sampler,
                    replay_hz=120.0,
                    warmup_seconds=3,
                    stressor_cfg=soak_stressor,
                )
                arm_res["cooldown_before_arm"] = cooldown_info
                soak_out["arms"][aname] = arm_res
                summary["bench_c_sustained_gpu_cpu_soak"] = soak_out
                summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

            # Compute bracketed baseline mean (B0_run1 + B0_run2) / 2 to cancel monotonic chassis soak
            arms_map = soak_out["arms"]
            if "B0_9999_run1" in arms_map and "B0_9999_run2" in arms_map:
                b1 = arms_map["B0_9999_run1"]
                b2 = arms_map["B0_9999_run2"]
                b_mean: dict[str, float] = {}
                for k in (
                    "distinct_enhanced_fps",
                    "correction_age_p50_ms",
                    "correction_age_p95_ms",
                    "game_frame_p95_ms",
                    "qnn_ms_med",
                    "qnn_ms_p95",
                    "soc_w_mean",
                    "npu_w_mean",
                    "gpu_w_mean",
                    "soc_j_per_fresh_effect",
                ):
                    b_mean[k] = round(0.5 * (float(b1[k]) + float(b2[k])), 6)
                b_mean["final_distinct_enhanced_fps"] = round(
                    0.5 * (float(b1["final_window"]["distinct_enhanced_fps"]) + float(b2["final_window"]["distinct_enhanced_fps"])),
                    6,
                )
                b_mean["final_correction_age_p95_ms"] = round(
                    0.5 * (float(b1["final_window"]["correction_age_p95_ms"]) + float(b2["final_window"]["correction_age_p95_ms"])),
                    6,
                )
                if b1.get("stressor") and b2.get("stressor"):
                    b_mean["gpu_fps_avg"] = round(
                        0.5 * (float(b1["stressor"]["overall"]["gpu_fps_avg"]) + float(b2["stressor"]["overall"]["gpu_fps_avg"])),
                        6,
                    )
                    b_mean["gpu_final_fps_avg"] = round(
                        0.5 * (float(b1["stressor"]["final_window"]["gpu_fps_avg"]) + float(b2["stressor"]["final_window"]["gpu_fps_avg"])),
                        6,
                    )
                    b_mean["gpu_wall_frame_p95_ms"] = round(
                        0.5 * (float(b1["stressor"]["overall"]["wall_frame_p95_ms"]) + float(b2["stressor"]["overall"]["wall_frame_p95_ms"])),
                        6,
                    )
                bracket_deltas: dict[str, dict[str, float]] = {}
                for cname in ("C1_1000_prio", "C1_1000_prio_c2c3"):
                    if cname not in arms_map:
                        continue
                    c = arms_map[cname]
                    d: dict[str, float] = {}
                    for k in (
                        "distinct_enhanced_fps",
                        "correction_age_p50_ms",
                        "correction_age_p95_ms",
                        "game_frame_p95_ms",
                        "qnn_ms_med",
                        "qnn_ms_p95",
                        "soc_w_mean",
                        "npu_w_mean",
                        "gpu_w_mean",
                        "soc_j_per_fresh_effect",
                    ):
                        d[k] = round(float(c[k]) - b_mean[k], 6)
                    d["final_distinct_enhanced_fps"] = round(
                        float(c["final_window"]["distinct_enhanced_fps"]) - b_mean["final_distinct_enhanced_fps"],
                        6,
                    )
                    d["final_correction_age_p95_ms"] = round(
                        float(c["final_window"]["correction_age_p95_ms"]) - b_mean["final_correction_age_p95_ms"],
                        6,
                    )
                    if c.get("stressor") and "gpu_fps_avg" in b_mean:
                        d["gpu_fps_avg"] = round(float(c["stressor"]["overall"]["gpu_fps_avg"]) - b_mean["gpu_fps_avg"], 6)
                        d["gpu_final_fps_avg"] = round(
                            float(c["stressor"]["final_window"]["gpu_fps_avg"]) - b_mean["gpu_final_fps_avg"],
                            6,
                        )
                        d["gpu_wall_frame_p95_ms"] = round(
                            float(c["stressor"]["overall"]["wall_frame_p95_ms"]) - b_mean["gpu_wall_frame_p95_ms"],
                            6,
                        )
                    bracket_deltas[cname] = d
                soak_out["bracketed_b0_mean"] = b_mean
                soak_out["bracketed_deltas_vs_b0"] = bracket_deltas
                summary["bench_c_sustained_gpu_cpu_soak"] = soak_out
                summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    finally:
        sampler.stop()

    print(f"\n[done] Wrote Candidate 1 deep-dive summary -> {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
