"""Energy & Sustained-Performance Qualification Harness for E5 (Fast Host Pipeline),
E6 (Fast NPU Lift), and E7 (Relax Idle HTP Power) on top of promoted D1 defaults.

Evaluates three cleanly separated headless silicon screens on V3.6 Preset B
320x192 -> 384x224 (uncapped async, Fast, 1.75x boost, 2880x1800 @ 120 Hz):
  - Screen 1: Standalone 120 Hz matched-service interleaved AB/BA/AB
              (D1 vs D1+E5, D1 vs D1+E6, D1 vs D1+E5+E6+E7, Legacy B0 vs D1+E5+E6+E7)
  - Screen 2: Bypass idle power interleaved AB/BA/AB
              (D1 vs D1+E7 with --start-off --hide-menu --bypass-audit-out)
  - Screen 3: Sustained combined Adreno X2-90 GPU + 6 Oryon CPU workers + Hexagon V81
              thermal/power soak (interleaved AB/BA, 90 s/arm, die-temp cooldown gate)

All headless results are explicitly labeled separate from interactive Default-desktop runs.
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
    is_on_input_desktop,
)
from scripts.run_universal_overlay import EXE_PATH, resolve_default_bundle
from scripts.run_v36_c1_study import (
    REEL_DIR,
    STRESSOR_EXE,
    current_soc_temp_c,
    summarize_all_rails,
    summarize_thermals,
    wait_for_thermal_cooldown,
)
from scripts.run_v36_energy_candidates import (
    PREDECLARED_TOLERANCES,
    prepare_energy_returnal_reel,
)

DEFAULT_OUT_DIR = ROOT / "results" / "probes" / "v36_e567_study"

LEGACY_B0_CFG: dict[str, object] = {
    "rpc_polling_us": 9999,
    "npu_wakeup_prio": False,
    "temporal_sigmoid_skip": False,
    "reuse_published_history": False,
    "park_bypass": False,
    "relax_idle_power": False,
    "fast_host_pipeline": False,
    "fast_npu_lift": False,
}

DEFAULT_D1_CFG: dict[str, object] = {
    "rpc_polling_us": 1000,
    "npu_wakeup_prio": True,
    "temporal_sigmoid_skip": True,
    "reuse_published_history": True,
    "park_bypass": True,
    "relax_idle_power": False,
    "fast_host_pipeline": False,
    "fast_npu_lift": False,
}


def build_e567_flags(cfg: dict[str, object]) -> list[str]:
    """Emit explicit CLI flags for every energy option so comparisons never depend on defaults."""
    flags: list[str] = [
        "--rpc-polling-us",
        str(int(cfg.get("rpc_polling_us", 1000))),
        "--npu-wakeup-prio" if cfg.get("npu_wakeup_prio", True) else "--no-npu-wakeup-prio",
        "--temporal-sigmoid-skip" if cfg.get("temporal_sigmoid_skip", True) else "--no-temporal-sigmoid-skip",
        "--reuse-published-history" if cfg.get("reuse_published_history", True) else "--no-reuse-published-history",
        "--park-bypass" if cfg.get("park_bypass", True) else "--no-park-bypass",
        "--relax-idle-power" if cfg.get("relax_idle_power", False) else "--no-relax-idle-power",
        "--fast-host-pipeline" if cfg.get("fast_host_pipeline", False) else "--no-fast-host-pipeline",
        "--fast-npu-lift" if cfg.get("fast_npu_lift", False) else "--no-fast-npu-lift",
    ]
    return flags


def wait_for_initial_temp(sampler: TelemetrySampler, timeout_s: float = 15.0) -> tuple[str, float | None]:
    t0 = time.monotonic()
    z, temp = current_soc_temp_c(sampler)
    while temp is None and (time.monotonic() - t0) < timeout_s:
        time.sleep(0.5)
        z, temp = current_soc_temp_c(sampler)
    return z, temp


def run_one_active_arm(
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
    out_dir.mkdir(parents=True, exist_ok=True)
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
            str(int(stressor_cfg.get("gpu_alu_iters", 32))),
            "--cpu-workers",
            str(int(stressor_cfg.get("cpu_workers", 0))),
            "--cpu-duty-pct",
            str(int(stressor_cfg.get("cpu_duty_pct", 85))),
            "--out-json",
            str(stressor_json),
        ]
        stressor_proc = subprocess.Popen(
            scmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + 20.0
        ready = False
        assert stressor_proc.stderr is not None
        while time.monotonic() < deadline:
            line = stressor_proc.stderr.readline()
            if not line:
                if stressor_proc.poll() is not None:
                    break
                time.sleep(0.05)
                continue
            if "READY:" in line:
                ready = True
                break
        if not ready:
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
    ] + build_e567_flags(cfg)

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

    soc_e = rails.get("SOC", {"mean_w": 0.0, "energy_j": 0.0, "samples": 0})
    npu_e = rails.get("NPU", {"mean_w": 0.0, "energy_j": 0.0, "samples": 0})
    gpu_e = rails.get("GPU", {"mean_w": 0.0, "energy_j": 0.0, "samples": 0})
    cpu_e = rails.get("CPU", {"mean_w": 0.0, "energy_j": 0.0, "samples": 0})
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
        "compose_ms_med": float(ov.get("compose_ms_med", 0.0)),
        "qnn_exec_thread_cpu_ms_per_effect": float(ah.get("qnn_exec_thread_cpu_ms_per_effect", 0.0)),
        "producer_thread_cpu_ms_per_effect": float(ah.get("producer_thread_cpu_ms_per_effect", 0.0)),
        "process_cpu_ms_per_effect": float(pcpu.get("ms_per_fresh_effect", 0.0)),
        "process_cpu_pct_of_wall": float(pcpu.get("pct_of_wall", 0.0)),
        "soc_w_mean": float(soc_e["mean_w"]),
        "soc_joules": float(soc_e["energy_j"]),
        "soc_j_per_fresh_effect": round(soc_j_per_eff, 6),
        "npu_w_mean": float(npu_e["mean_w"]),
        "npu_j_per_fresh_effect": round(npu_j_per_eff, 6),
        "gpu_w_mean": float(gpu_e["mean_w"]),
        "cpu_w_mean": float(cpu_e["mean_w"]),
        "system_w_mean": float(sys_e["mean_w"]),
        "all_rails_w_mean": {k: float(v["mean_w"]) for k, v in rails.items()},
        "thermals_c": therms,
        "opening_window": {
            "distinct_enhanced_fps": float(op.get("distinct_enhanced_fps", 0.0)),
            "correction_age_p95_ms": float(op.get("correction_age_p95_ms", 0.0)),
            "compose_ms_med": float(op.get("compose_ms_med", 0.0)),
        },
        "final_window": {
            "distinct_enhanced_fps": float(fn.get("distinct_enhanced_fps", 0.0)),
            "correction_age_p95_ms": float(fn.get("correction_age_p95_ms", 0.0)),
            "compose_ms_med": float(fn.get("compose_ms_med", 0.0)),
        },
        "stressor": stressor_data,
        "session_json": str(sess_json.relative_to(ROOT).as_posix()),
    }
    extra = ""
    if stressor_data:
        so = stressor_data.get("overall", {})
        extra = f" | GPU_FPS={so.get('gpu_fps_avg', 0.0):.2f} wall_p95={so.get('wall_frame_p95_ms', 0.0):.2f}ms"
    print(
        f"  [{tag}] fps={summary['distinct_enhanced_fps']:.2f} "
        f"age95={summary['correction_age_p95_ms']:.2f}ms "
        f"comp={summary['compose_ms_med']:.2f}ms "
        f"proc_cpu={summary['process_cpu_ms_per_effect']:.2f}ms/eff "
        f"prod_cpu={summary['producer_thread_cpu_ms_per_effect']:.2f}ms/eff "
        f"SoC={summary['soc_w_mean']:.2f}W J/eff={summary['soc_j_per_fresh_effect']:.4f}{extra}",
        flush=True,
    )
    return summary


def run_interleaved_active_ab(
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
    cooldown_ref_c: float | None = None,
) -> dict[str, object]:
    print(f"\n=== Interleaved AB/BA: {name} (pairs={pairs}, {seconds}s/arm, replay_hz={replay_hz}) ===", flush=True)
    base_runs: list[dict[str, object]] = []
    cand_runs: list[dict[str, object]] = []
    pair_deltas: list[dict[str, float]] = []

    arm_idx = 0
    for pi in range(pairs):
        order = ("base", "cand") if (pi % 2 == 0) else ("cand", "base")
        pair_res: dict[str, dict[str, object]] = {}
        for role in order:
            if cooldown_ref_c is not None and arm_idx > 0:
                wait_for_thermal_cooldown(sampler, cooldown_ref_c, tol_c=1.0, max_wait_s=120.0)
            cfg = base_cfg if role == "base" else cand_cfg
            tag = f"{name}_p{pi}_{role}"
            pair_res[role] = run_one_active_arm(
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
            arm_idx += 1
            time.sleep(1.5)
        b = pair_res["base"]
        c = pair_res["cand"]
        base_runs.append(b)
        cand_runs.append(c)
        pd: dict[str, float] = {
            "pair": float(pi),
            "delta_fps": float(c["distinct_enhanced_fps"]) - float(b["distinct_enhanced_fps"]),
            "delta_age_p95_ms": float(c["correction_age_p95_ms"]) - float(b["correction_age_p95_ms"]),
            "delta_game_p95_ms": float(c["game_frame_p95_ms"]) - float(b["game_frame_p95_ms"]),
            "delta_compose_ms_med": float(c["compose_ms_med"]) - float(b["compose_ms_med"]),
            "delta_proc_cpu_ms_per_eff": float(c["process_cpu_ms_per_effect"]) - float(b["process_cpu_ms_per_effect"]),
            "delta_prod_cpu_ms_per_eff": float(c["producer_thread_cpu_ms_per_effect"])
            - float(b["producer_thread_cpu_ms_per_effect"]),
            "delta_soc_w": float(c["soc_w_mean"]) - float(b["soc_w_mean"]),
            "delta_soc_j_per_eff": float(c["soc_j_per_fresh_effect"]) - float(b["soc_j_per_fresh_effect"]),
        }
        if b.get("stressor") and c.get("stressor"):
            pd["delta_gpu_fps_avg"] = float(c["stressor"]["overall"]["gpu_fps_avg"]) - float(
                b["stressor"]["overall"]["gpu_fps_avg"]
            )
            pd["delta_gpu_wall_p95_ms"] = float(c["stressor"]["overall"]["wall_frame_p95_ms"]) - float(
                b["stressor"]["overall"]["wall_frame_p95_ms"]
            )
        pair_deltas.append(pd)

    keys = [
        "distinct_enhanced_fps",
        "correction_age_p50_ms",
        "correction_age_p95_ms",
        "game_frame_p95_ms",
        "qnn_ms_med",
        "qnn_ms_p95",
        "compose_ms_med",
        "qnn_exec_thread_cpu_ms_per_effect",
        "producer_thread_cpu_ms_per_effect",
        "process_cpu_ms_per_effect",
        "process_cpu_pct_of_wall",
        "soc_w_mean",
        "npu_w_mean",
        "gpu_w_mean",
        "cpu_w_mean",
        "system_w_mean",
        "soc_j_per_fresh_effect",
    ]
    base_mean = {k: round(statistics.mean(float(r[k]) for r in base_runs), 6) for k in keys}
    cand_mean = {k: round(statistics.mean(float(r[k]) for r in cand_runs), 6) for k in keys}
    deltas = {k: round(cand_mean[k] - base_mean[k], 6) for k in keys}

    if all(r.get("stressor") for r in base_runs) and all(r.get("stressor") for r in cand_runs):
        for sk in ("gpu_fps_avg", "wall_frame_p95_ms"):
            bm = statistics.mean(float(r["stressor"]["overall"][sk]) for r in base_runs)
            cm = statistics.mean(float(r["stressor"]["overall"][sk]) for r in cand_runs)
            base_mean[f"stressor_{sk}"] = round(bm, 6)
            cand_mean[f"stressor_{sk}"] = round(cm, 6)
            deltas[f"stressor_{sk}"] = round(cm - bm, 6)
        bm_f = statistics.mean(float(r["stressor"]["final_window"]["gpu_fps_avg"]) for r in base_runs)
        cm_f = statistics.mean(float(r["stressor"]["final_window"]["gpu_fps_avg"]) for r in cand_runs)
        base_mean["stressor_final_gpu_fps_avg"] = round(bm_f, 6)
        cand_mean["stressor_final_gpu_fps_avg"] = round(cm_f, 6)
        deltas["stressor_final_gpu_fps_avg"] = round(cm_f - bm_f, 6)

    rel_soc_j_pct = (
        round((deltas["soc_j_per_fresh_effect"] / base_mean["soc_j_per_fresh_effect"]) * 100.0, 2)
        if base_mean["soc_j_per_fresh_effect"] > 0
        else 0.0
    )
    rel_proc_cpu_pct = (
        round((deltas["process_cpu_ms_per_effect"] / base_mean["process_cpu_ms_per_effect"]) * 100.0, 2)
        if base_mean["process_cpu_ms_per_effect"] > 0
        else 0.0
    )
    service_ok = (
        deltas["distinct_enhanced_fps"] >= float(PREDECLARED_TOLERANCES["fresh_fps_drop_tol"])
        and deltas["correction_age_p95_ms"] <= float(PREDECLARED_TOLERANCES["correction_age_p95_increase_tol_ms"])
        and deltas["game_frame_p95_ms"] <= float(PREDECLARED_TOLERANCES["game_frame_p95_increase_tol_ms"])
    )
    out = {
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
        "relative_process_cpu_pct": rel_proc_cpu_pct,
        "service_within_tolerances": service_ok,
        "pair_deltas": pair_deltas,
        "base_runs": base_runs,
        "cand_runs": cand_runs,
    }
    print(
        f"  => {name}: dFPS={deltas['distinct_enhanced_fps']:+.2f} "
        f"dAge95={deltas['correction_age_p95_ms']:+.2f}ms "
        f"dComp={deltas['compose_ms_med']:+.3f}ms "
        f"dProcCPU={deltas['process_cpu_ms_per_effect']:+.2f}ms/eff ({rel_proc_cpu_pct:+.1f}%) "
        f"dSoC={deltas['soc_w_mean']:+.2f}W dJ/eff={rel_soc_j_pct:+.1f}% "
        f"service_ok={service_ok}",
        flush=True,
    )
    return out


def run_one_bypass_arm(
    tag: str,
    bundle: Path,
    out_dir: Path,
    cfg: dict[str, object],
    seconds: int,
    threads: int,
    sampler: TelemetrySampler,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_json = out_dir / f"{tag}_bypass_audit.json"
    if audit_json.exists():
        audit_json.unlink()

    cmd = [
        str(EXE_PATH),
        "--config",
        str(bundle),
        "--threads",
        str(threads),
        "--no-prefs",
        "--monitor",
        "0",
        "--preset",
        "2x_320_384",
        "--start-off",
        "--hide-menu",
        "--run-seconds",
        str(seconds),
        "--bypass-audit-out",
        str(audit_json),
    ] + build_e567_flags(cfg)

    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=seconds + 45)
    if res.returncode != 0 or not audit_json.is_file():
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"Bypass run {tag} failed (rc={res.returncode})")

    time.sleep(0.6)
    data = json.loads(audit_json.read_text(encoding="utf-8"))
    win = data.get("wall_window_epoch_ms")
    # Trim the first 2.0 s (startup Hexagon load + 500 ms relax gate) so steady-state Bypass power is measured cleanly
    if isinstance(win, list) and len(win) == 2:
        t0_ms = int(win[0]) + 2000
        t1_ms = int(win[1])
        win_tup = (t0_ms, t1_ms) if t1_ms > t0_ms + 1000 else (int(win[0]), int(win[1]))
        dur_s = max(1.0, (win_tup[1] - win_tup[0]) * 0.001)
    else:
        win_tup = None
        dur_s = float(data["elapsed_s"])

    samples = sampler.snapshot_samples()
    rails = summarize_all_rails(samples, win_tup, dur_s)
    therms = summarize_thermals(samples, win_tup)
    soc_e = rails.get("SOC", {"mean_w": 0.0})
    npu_e = rails.get("NPU", {"mean_w": 0.0})
    sys_e = rails.get("SYSTEM", {"mean_w": 0.0})
    wk = data.get("wakeups", {})
    pcpu = data.get("process_cpu", {})
    ip = data.get("idle_power", {})
    summary: dict[str, object] = {
        "tag": tag,
        "cfg": cfg,
        "elapsed_s": float(data["elapsed_s"]),
        "steady_window_s": round(dur_s, 2),
        "soc_w_mean": float(soc_e["mean_w"]),
        "npu_w_mean": float(npu_e["mean_w"]),
        "system_w_mean": float(sys_e["mean_w"]),
        "all_rails_w_mean": {k: float(v["mean_w"]) for k, v in rails.items()},
        "thermals_c": therms,
        "total_wakeups_per_s": float(wk.get("total_wakeups_per_s", 0.0)),
        "worker_wakeups_per_s": float(wk.get("worker_wakeups_per_s", 0.0)),
        "process_cpu_total_ms": float(pcpu.get("total_ms", 0.0)),
        "idle_relax_transitions": int(ip.get("relax_transitions", 0)),
        "idle_restore_transitions": int(ip.get("restore_transitions", 0)),
        "audit_json": str(audit_json.relative_to(ROOT).as_posix()),
    }
    print(
        f"  [{tag}] steady={dur_s:.1f}s SoC={summary['soc_w_mean']:.2f}W "
        f"NPU={summary['npu_w_mean']:.3f}W SYS={summary['system_w_mean']:.2f}W "
        f"wakeups/s={summary['total_wakeups_per_s']:.2f} "
        f"relax_tx={summary['idle_relax_transitions']}",
        flush=True,
    )
    return summary


def run_screen2_bypass(
    bundle: Path,
    out_dir: Path,
    pairs: int,
    seconds: int,
    threads: int,
    sampler: TelemetrySampler,
) -> dict[str, object]:
    print(f"\n=== Screen 2: Bypass Idle Power (D1 vs D1+E7, pairs={pairs}, {seconds}s/arm) ===", flush=True)
    base_cfg = dict(DEFAULT_D1_CFG)
    cand_cfg = dict(DEFAULT_D1_CFG, relax_idle_power=True)
    base_runs: list[dict[str, object]] = []
    cand_runs: list[dict[str, object]] = []
    pair_deltas: list[dict[str, float]] = []

    for pi in range(pairs):
        order = ("base", "cand") if (pi % 2 == 0) else ("cand", "base")
        pair_res: dict[str, dict[str, object]] = {}
        for role in order:
            cfg = base_cfg if role == "base" else cand_cfg
            tag = f"screen2_bypass_p{pi}_{role}"
            pair_res[role] = run_one_bypass_arm(tag, bundle, out_dir, cfg, seconds, threads, sampler)
            time.sleep(1.5)
        b, c = pair_res["base"], pair_res["cand"]
        base_runs.append(b)
        cand_runs.append(c)
        pair_deltas.append(
            {
                "pair": float(pi),
                "delta_soc_w": float(c["soc_w_mean"]) - float(b["soc_w_mean"]),
                "delta_npu_w": float(c["npu_w_mean"]) - float(b["npu_w_mean"]),
                "delta_system_w": float(c["system_w_mean"]) - float(b["system_w_mean"]),
            }
        )

    keys = ["soc_w_mean", "npu_w_mean", "system_w_mean", "total_wakeups_per_s", "process_cpu_total_ms"]
    base_mean = {k: round(statistics.mean(float(r[k]) for r in base_runs), 6) for k in keys}
    cand_mean = {k: round(statistics.mean(float(r[k]) for r in cand_runs), 6) for k in keys}
    deltas = {k: round(cand_mean[k] - base_mean[k], 6) for k in keys}
    print(
        f"  => Bypass D1->D1+E7: dSoC={deltas['soc_w_mean']:+.2f}W "
        f"dNPU={deltas['npu_w_mean']:+.3f}W dSYS={deltas['system_w_mean']:+.2f}W",
        flush=True,
    )
    return {
        "name": "D1_vs_D1_E7_bypass",
        "pairs": pairs,
        "seconds_per_arm": seconds,
        "base_cfg": base_cfg,
        "cand_cfg": cand_cfg,
        "base_mean": base_mean,
        "cand_mean": cand_mean,
        "deltas": deltas,
        "pair_deltas": pair_deltas,
        "base_runs": base_runs,
        "cand_runs": cand_runs,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="E5/E6/E7 Energy & Sustained Performance Study")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--screen1", action="store_true", help="Active 120 Hz standalone AB/BA/AB")
    ap.add_argument("--screen2", action="store_true", help="Bypass idle power AB/BA/AB (D1 vs D1+E7)")
    ap.add_argument("--screen3", action="store_true", help="Sustained Adreno GPU + 6 CPU + V81 thermal soak")
    ap.add_argument("--pairs-s1", type=int, default=3)
    ap.add_argument("--seconds-s1", type=int, default=14)
    ap.add_argument("--pairs-s2", type=int, default=3)
    ap.add_argument("--seconds-s2", type=int, default=14)
    ap.add_argument("--pairs-s3", type=int, default=2)
    ap.add_argument("--seconds-s3", type=int, default=90)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    run_s1 = args.all or args.screen1
    run_s2 = args.all or args.screen2
    run_s3 = args.all or args.screen3
    if not (run_s1 or run_s2 or run_s3):
        run_s1 = run_s2 = run_s3 = True

    bundle = resolve_default_bundle("unified")
    reel_list, _, _ = prepare_energy_returnal_reel(REEL_DIR)
    summary_path = out_dir / "v36_e567_study_summary.json"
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
        "threads": args.threads,
        "tolerances": PREDECLARED_TOLERANCES,
    }

    sampler = TelemetrySampler(interval_s=0.5)
    sampler.start()
    z_ref, t_ref = wait_for_initial_temp(sampler, timeout_s=15.0)
    print(f"[study] Initial thermal reference: {z_ref}={t_ref}C", flush=True)

    try:
        if run_s1:
            e5_cfg = dict(DEFAULT_D1_CFG, fast_host_pipeline=True)
            e6_cfg = dict(DEFAULT_D1_CFG, fast_npu_lift=True)
            e567_cfg = dict(DEFAULT_D1_CFG, fast_host_pipeline=True, fast_npu_lift=True, relax_idle_power=True)
            s1_out: dict[str, object] = {}
            for cname, bcfg, ccfg in (
                ("D1_vs_D1_E5", DEFAULT_D1_CFG, e5_cfg),
                ("D1_vs_D1_E6", DEFAULT_D1_CFG, e6_cfg),
                ("D1_vs_D1_E567", DEFAULT_D1_CFG, e567_cfg),
                ("B0_vs_D1_E567", LEGACY_B0_CFG, e567_cfg),
            ):
                s1_out[cname] = run_interleaved_active_ab(
                    name=f"s1_{cname}",
                    bundle=bundle,
                    reel_list=reel_list,
                    out_dir=out_dir / "screen1",
                    base_cfg=bcfg,
                    cand_cfg=ccfg,
                    pairs=args.pairs_s1,
                    seconds=args.seconds_s1,
                    threads=args.threads,
                    sampler=sampler,
                    replay_hz=120.0,
                    warmup_seconds=2,
                )
                summary["screen1_active_120hz"] = s1_out
                summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        if run_s2:
            summary["screen2_bypass_idle"] = run_screen2_bypass(
                bundle=bundle,
                out_dir=out_dir / "screen2",
                pairs=args.pairs_s2,
                seconds=args.seconds_s2,
                threads=args.threads,
                sampler=sampler,
            )
            summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        if run_s3:
            # Select qualified active winners (E5/E6 if they reduced process CPU or improved service, E7 if bypass saved power)
            s1_data = summary.get("screen1_active_120hz") or {}
            s2_data = summary.get("screen2_bypass_idle") or {}
            use_e5 = True
            use_e6 = True
            use_e7 = True
            if isinstance(s1_data, dict):
                e5r = s1_data.get("D1_vs_D1_E5")
                if isinstance(e5r, dict):
                    use_e5 = bool(e5r.get("service_within_tolerances", True)) and (
                        float(e5r["deltas"]["process_cpu_ms_per_effect"]) < -0.2
                        or float(e5r["deltas"]["compose_ms_med"]) < -0.05
                    )
                e6r = s1_data.get("D1_vs_D1_E6")
                if isinstance(e6r, dict):
                    use_e6 = bool(e6r.get("service_within_tolerances", True)) and (
                        float(e6r["deltas"]["producer_thread_cpu_ms_per_effect"]) <= 0.05
                        and float(e6r["deltas"]["process_cpu_ms_per_effect"]) <= 0.10
                    )
            if isinstance(s2_data, dict) and "deltas" in s2_data:
                use_e7 = float(s2_data["deltas"]["soc_w_mean"]) <= -0.05 or float(s2_data["deltas"]["npu_w_mean"]) <= -0.05

            soak_cand = dict(
                DEFAULT_D1_CFG,
                fast_host_pipeline=use_e5,
                fast_npu_lift=use_e6,
                relax_idle_power=use_e7,
            )
            soak_stressor = {
                "gpu_passes": 4,
                "gpu_alu_iters": 32,
                "cpu_workers": 6,
                "cpu_duty_pct": 85,
            }
            _, cool_ref = wait_for_initial_temp(sampler, timeout_s=4.0)
            if cool_ref is None:
                cool_ref = t_ref
            print(
                f"\n=== Screen 3: Sustained Thermal Soak (D1 vs E5={use_e5}/E6={use_e6}/E7={use_e7}, "
                f"cooldown_ref={cool_ref}C, pairs={args.pairs_s3}, {args.seconds_s3}s/arm) ===",
                flush=True,
            )
            s3_res = run_interleaved_active_ab(
                name="s3_soak_D1_vs_qualified",
                bundle=bundle,
                reel_list=reel_list,
                out_dir=out_dir / "screen3",
                base_cfg=DEFAULT_D1_CFG,
                cand_cfg=soak_cand,
                pairs=args.pairs_s3,
                seconds=args.seconds_s3,
                threads=args.threads,
                sampler=sampler,
                replay_hz=120.0,
                warmup_seconds=3,
                stressor_cfg=soak_stressor,
                cooldown_ref_c=cool_ref,
            )
            s3_res["qualified_flags"] = {"E5": use_e5, "E6": use_e6, "E7": use_e7}
            summary["screen3_sustained_thermal_soak"] = s3_res
            summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    finally:
        sampler.stop()

    print(f"\n[done] Wrote E5/E6/E7 study summary -> {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
