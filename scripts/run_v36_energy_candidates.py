"""Sequential evaluation harness for the 4 V3.6 Preset B (320->384) energy-reduction candidates.

Protocol:
  - Target: V3.6 Preset B 320x192 -> 384x224, uncapped async, Fast composition, 1.75x boost, Present1(1)
  - Preserves current defaults until live 20-minute interactive qualification.
  - Uses hashed genuine 2880x1800 Returnal gameplay frames with sleeve motion, cuts, HUD detail, and a stationary interval.
  - Predeclares numerical service tolerances and runs an unchanged A/A control first.
  - Evaluates Candidates 1 -> 2 -> 3 -> 4 strictly in order against their immediate baseline,
    carrying forward only candidates that earn 'retain' (neither 'reject' nor 'inconclusive').
  - Finally compares the combined retained candidates against the original baseline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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
    build_replay_player,
    integrate_rail_energy_j,
    is_on_input_desktop,
)
from scripts.run_universal_overlay import EXE_PATH, resolve_default_bundle

DEFAULT_OUT_DIR = ROOT / "results" / "probes" / "v36_energy_candidates"

# Predeclared numerical service & equivalence tolerances (locked BEFORE running A/A control)
PREDECLARED_TOLERANCES: dict[str, float | int] = {
    "pixel_diff_bytes_max": 0,
    "fresh_fps_drop_tol": -1.0,              # Candidate must not drop distinct_enhanced_fps by more than 1.0 fps
    "correction_age_p95_increase_tol_ms": 1.50,  # Candidate must not worsen correction_age_p95 by more than +1.50 ms
    "game_frame_p95_increase_tol_ms": 0.75,  # Candidate must not worsen game_frame_p95 by more than +0.75 ms
    "min_relative_soc_j_saving_floor": 0.0,  # Energy threshold derived strictly from A/A noise floor E_min
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def prepare_energy_returnal_reel(out_dir: Path) -> tuple[Path, Path, dict[str, object]]:
    """Build a deterministic, SHA-256-hashed 32-frame genuine 2880x1800 Returnal reel:
    - 12 frames moving sleeve + HUD (blue_boulder_sleeve 0..11)
    - 8 frames multi-scene cuts + silhouettes + HUD (returnal_live_01, warm_doorway_edge, red_portal_chamber)
    - 12 frames stationary interval (returnal_live_01 frame 0 held stationary)
    """
    sys.path.insert(0, str(ROOT / "results" / "probes"))
    import prep_returnal_frame as prep

    frames_dir = out_dir / "reel_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    # Guard against placeholder astronaut.png
    astronaut_hash: str | None = None
    astronaut_png = ROOT / "assets" / "offline-scenes" / "astronaut.png"
    if astronaut_png.is_file():
        import numpy as np
        from PIL import Image

        im = Image.open(astronaut_png).convert("RGB").resize((prep.WIDTH, prep.HEIGHT), Image.Resampling.LANCZOS)
        rgb = np.asarray(im, dtype=np.uint8)
        bgra = np.empty((prep.HEIGHT, prep.WIDTH, 4), dtype=np.uint8)
        bgra[..., 0] = rgb[..., 2]
        bgra[..., 1] = rgb[..., 1]
        bgra[..., 2] = rgb[..., 0]
        bgra[..., 3] = 255
        astronaut_hash = sha256_bytes(bgra.tobytes())

    plan: list[tuple[str, str, list[int]]] = [
        ("sleeve_motion", "blue_boulder_sleeve", list(range(12))),
        ("cuts_and_hud_live", "returnal_live_01", [0, 3, 6, 9]),
        ("cuts_and_hud_doorway", "warm_doorway_edge", [0, 4]),
        ("cuts_and_hud_portal", "red_portal_chamber", [0, 4]),
        ("stationary_interval", "returnal_live_01", [0] * 12),
    ]

    entries: list[dict[str, object]] = []
    list_lines: list[str] = []
    sources_seen: dict[str, dict[str, str]] = {}
    cache: dict[tuple[str, int], tuple[Path, str]] = {}
    slot_idx = 0

    for phase, scene, indices in plan:
        uniq = sorted(set(indices))
        raws, src_path, src_hash = prep.extract_returnal_frames(scene, uniq)
        rel_src = src_path.relative_to(ROOT).as_posix()
        sources_seen[scene] = {"source_path": rel_src, "source_sha256": src_hash}
        by_idx = dict(zip(uniq, raws))
        for fidx in indices:
            key = (scene, fidx)
            if key not in cache:
                raw = by_idx[fidx]
                fhash = sha256_bytes(raw)
                if astronaut_hash is not None and fhash == astronaut_hash:
                    raise RuntimeError(f"Frame {scene}[{fidx}] matched placeholder astronaut.png!")
                fname = f"rf_{scene}_f{fidx:02d}.bgra"
                fpath = frames_dir / fname
                if not fpath.is_file() or fpath.stat().st_size != len(raw):
                    fpath.write_bytes(raw)
                cache[key] = (fpath, fhash)
            fpath, fhash = cache[key]
            list_lines.append(str(fpath))
            entries.append(
                {
                    "reel_index": slot_idx,
                    "phase": phase,
                    "scene": scene,
                    "frame_index": fidx,
                    "file": fpath.relative_to(ROOT).as_posix(),
                    "frame_sha256": fhash,
                }
            )
            slot_idx += 1

    reel_list = out_dir / "reel_returnal_32.txt"
    reel_list.write_text("\n".join(list_lines) + "\n", encoding="utf-8")
    manifest = {
        "resolution": [prep.WIDTH, prep.HEIGHT],
        "format": "BGRA8",
        "frame_count": len(entries),
        "phases": {
            "sleeve_motion": 12,
            "cuts_and_hud": 8,
            "stationary_interval": 12,
        },
        "sources": sources_seen,
        "frames": entries,
    }
    manifest_path = out_dir / "reel_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return reel_list, manifest_path, manifest


def build_flags(cfg: dict[str, object]) -> list[str]:
    flags: list[str] = []
    rpc = int(cfg.get("rpc_polling_us", -1))
    if rpc >= 0:
        flags += ["--rpc-polling-us", str(rpc)]
    if cfg.get("temporal_sigmoid_skip", False):
        flags.append("--temporal-sigmoid-skip")
    if cfg.get("reuse_published_history", False):
        flags.append("--reuse-published-history")
    if cfg.get("park_bypass", False):
        flags.append("--park-bypass")
    return flags


def run_verify_subcommand(
    mode: str,
    bundle: Path,
    reel_list: Path,
    out_json: Path,
    cfg: dict[str, object],
    threads: int = 4,
) -> dict[str, object]:
    cmd = [
        str(EXE_PATH),
        "--config",
        str(bundle),
        "--threads",
        str(threads),
        "--no-prefs",
        "--bench-frames-list",
        str(reel_list),
        "--verify-energy-candidates",
        mode,
        str(out_json),
    ] + build_flags(cfg)
    print(f"[verify] mode={mode} flags={build_flags(cfg)}", flush=True)
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=300)
    if not out_json.is_file():
        print(res.stdout, file=sys.stderr)
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"Verify mode={mode} failed to write {out_json} (rc={res.returncode})")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    if res.returncode != 0:
        print(f"[verify] WARNING: mode={mode} exited rc={res.returncode}", flush=True)
    return data


def run_single_active_replay(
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
) -> dict[str, object]:
    sess_json = out_dir / f"{tag}_session.json"
    if sess_json.exists():
        sess_json.unlink()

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
    ] + build_flags(cfg)

    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=seconds + 90)
    if res.returncode != 0 or not sess_json.is_file():
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"Active replay {tag} failed (rc={res.returncode})")

    data = json.loads(sess_json.read_text(encoding="utf-8"))
    win = data.get("wall_window_epoch_ms")
    win_tup = (int(win[0]), int(win[1])) if isinstance(win, list) and len(win) == 2 else None
    elapsed_s = float(data["elapsed_s"])
    samples = sampler.snapshot_samples()
    soc_e = integrate_rail_energy_j(samples, "SOC", win_tup, elapsed_s)
    npu_e = integrate_rail_energy_j(samples, "NPU", win_tup, elapsed_s)
    sys_e = integrate_rail_energy_j(samples, "SYSTEM", win_tup, elapsed_s)

    ov = data["overall"]
    dist_n = int(ov["distinct_enhanced_presents"])
    soc_j_per_eff = (float(soc_e["energy_j"]) / dist_n) if dist_n > 0 else 0.0
    npu_j_per_eff = (float(npu_e["energy_j"]) / dist_n) if dist_n > 0 else 0.0
    pcpu = data.get("process_cpu", {})
    ah = data.get("async_handoff", {})
    ps = data.get("power_source") or {}

    summary = {
        "tag": tag,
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
        "compose_ms_med": float(ov["compose_ms_med"]),
        "soc_w_mean": float(soc_e["mean_w"]),
        "soc_joules": float(soc_e["energy_j"]),
        "soc_j_per_fresh_effect": round(soc_j_per_eff, 6),
        "npu_w_mean": float(npu_e["mean_w"]),
        "npu_joules": float(npu_e["energy_j"]),
        "npu_j_per_fresh_effect": round(npu_j_per_eff, 6),
        "system_w_mean": float(sys_e["mean_w"]),
        "energy_samples": int(soc_e["samples"]),
        "process_cpu_total_ms": float(pcpu.get("total_ms", 0.0)),
        "process_cpu_pct_of_wall": float(pcpu.get("pct_of_wall", 0.0)),
        "process_cpu_ms_per_fresh_effect": float(pcpu.get("ms_per_fresh_effect", 0.0)),
        "qnn_exec_thread_cpu_ms_per_effect": float(ah.get("qnn_exec_thread_cpu_ms_per_effect", 0.0)),
        "producer_thread_cpu_ms_per_effect": float(ah.get("producer_thread_cpu_ms_per_effect", 0.0)),
        "history_copied_bytes_per_effect": float(ah.get("history_copied_bytes_per_effect", 0.0)),
        "peak_pool_buffers": int(ah.get("peak_pool_buffers", 0)),
        "writable_buffer_waits": int(ah.get("writable_buffer_waits", 0)),
        "sigmoid_skip_eligible_fraction": float(ah.get("sigmoid_skip_eligible_fraction", 0.0)),
        "power_audit": data.get("power_audit"),
    }
    print(
        f"  [{tag}] eff_fps={summary['distinct_enhanced_fps']:.2f} age_p50/p95={summary['correction_age_p50_ms']:.2f}/{summary['correction_age_p95_ms']:.2f}ms "
        f"game_p95={summary['game_frame_p95_ms']:.2f}ms qnn_med/p95={summary['qnn_ms_med']:.2f}/{summary['qnn_ms_p95']:.2f}ms "
        f"SoC={summary['soc_w_mean']:.2f}W ({summary['soc_j_per_fresh_effect']:.5f} J/eff) NPU={summary['npu_w_mean']:.2f}W "
        f"procCPU={summary['process_cpu_ms_per_fresh_effect']:.2f}ms/eff qnnThrCPU={summary['qnn_exec_thread_cpu_ms_per_effect']:.2f}ms/eff",
        flush=True,
    )
    return summary


def run_single_bypass_process(
    tag: str,
    bundle: Path,
    out_dir: Path,
    cfg: dict[str, object],
    seconds: int,
    threads: int,
    sampler: TelemetrySampler,
    title_match: str | None = None,
) -> dict[str, object]:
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
        "--preset",
        "2x_320_384",
        "--fast",
        "--boost",
        "1.75",
        "--async",
        "--max-npu-hz",
        "0",
        "--start-off",
        "--hide-menu",
        "--run-seconds",
        str(seconds),
        "--bypass-audit-out",
        str(audit_json),
    ]
    if title_match:
        cmd += ["--title-match", title_match]
    else:
        cmd += ["--monitor", "0"]
    cmd += build_flags(cfg)

    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=seconds + 60)
    if res.returncode != 0 or not audit_json.is_file():
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"Bypass run {tag} failed (rc={res.returncode})")

    data = json.loads(audit_json.read_text(encoding="utf-8"))
    win = data.get("wall_window_epoch_ms")
    win_tup = (int(win[0]), int(win[1])) if isinstance(win, list) and len(win) == 2 else None
    elapsed_s = float(data["elapsed_s"])
    samples = sampler.snapshot_samples()
    soc_e = integrate_rail_energy_j(samples, "SOC", win_tup, elapsed_s)
    npu_e = integrate_rail_energy_j(samples, "NPU", win_tup, elapsed_s)
    wk = data["wakeups"]
    pcpu = data["process_cpu"]
    summary = {
        "tag": tag,
        "elapsed_s": elapsed_s,
        "soc_w_mean": float(soc_e["mean_w"]),
        "soc_joules": float(soc_e["energy_j"]),
        "npu_w_mean": float(npu_e["mean_w"]),
        "npu_joules": float(npu_e["energy_j"]),
        "energy_samples": int(soc_e["samples"]),
        "process_cpu_total_ms": float(pcpu["total_ms"]),
        "process_cpu_pct_of_wall": float(pcpu["pct_of_wall"]),
        "worker_wakeups_per_s": float(wk["worker_wakeups_per_s"]),
        "track_wakeups_per_s": float(wk["track_wakeups_per_s"]),
        "panel_wakeups_per_s": float(wk["panel_wakeups_per_s"]),
        "total_wakeups_per_s": float(wk["total_wakeups_per_s"]),
        "npu_calls": int(data["npu_calls"]),
    }
    print(
        f"  [{tag}] bypass SoC={summary['soc_w_mean']:.3f}W NPU={summary['npu_w_mean']:.3f}W "
        f"wakeups/s={summary['total_wakeups_per_s']:.2f} (worker={summary['worker_wakeups_per_s']:.2f}, "
        f"track={summary['track_wakeups_per_s']:.2f}, panel={summary['panel_wakeups_per_s']:.2f}) "
        f"procCPU={summary['process_cpu_total_ms']:.1f}ms ({summary['process_cpu_pct_of_wall']:.2f}%)",
        flush=True,
    )
    return summary


def aggregate_paired(
    name: str,
    base_runs: list[dict[str, object]],
    cand_runs: list[dict[str, object]],
    metrics: list[str],
) -> dict[str, object]:
    out: dict[str, object] = {"name": name, "pairs": len(base_runs), "base_runs": base_runs, "cand_runs": cand_runs}
    base_mean: dict[str, float] = {}
    cand_mean: dict[str, float] = {}
    delta_mean: dict[str, float] = {}
    delta_sd: dict[str, float] = {}
    pair_deltas: dict[str, list[float]] = {}
    for m in metrics:
        bv = [float(r[m]) for r in base_runs]
        cv = [float(r[m]) for r in cand_runs]
        dv = [c - b for b, c in zip(bv, cv)]
        base_mean[m] = round(statistics.mean(bv), 6)
        cand_mean[m] = round(statistics.mean(cv), 6)
        delta_mean[m] = round(statistics.mean(dv), 6)
        delta_sd[m] = round(statistics.stdev(dv), 6) if len(dv) >= 2 else 0.0
        pair_deltas[m] = [round(x, 6) for x in dv]
    out["base_mean"] = base_mean
    out["cand_mean"] = cand_mean
    out["delta_mean"] = delta_mean
    out["delta_sd"] = delta_sd
    out["pair_deltas"] = pair_deltas
    return out


ACTIVE_METRICS = [
    "distinct_enhanced_fps",
    "correction_age_p50_ms",
    "correction_age_p95_ms",
    "game_frame_p95_ms",
    "qnn_ms_med",
    "qnn_ms_p95",
    "compose_ms_med",
    "soc_w_mean",
    "soc_joules",
    "soc_j_per_fresh_effect",
    "npu_w_mean",
    "npu_joules",
    "npu_j_per_fresh_effect",
    "process_cpu_total_ms",
    "process_cpu_pct_of_wall",
    "process_cpu_ms_per_fresh_effect",
    "qnn_exec_thread_cpu_ms_per_effect",
    "producer_thread_cpu_ms_per_effect",
    "history_copied_bytes_per_effect",
    "peak_pool_buffers",
    "writable_buffer_waits",
    "sigmoid_skip_eligible_fraction",
]

BYPASS_METRICS = [
    "soc_w_mean",
    "soc_joules",
    "npu_w_mean",
    "process_cpu_total_ms",
    "process_cpu_pct_of_wall",
    "worker_wakeups_per_s",
    "track_wakeups_per_s",
    "panel_wakeups_per_s",
    "total_wakeups_per_s",
]


def run_interleaved_active(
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
    cooldown_s: float = 4.0,
) -> dict[str, object]:
    print(f"\n=== Interleaved Active Power/Service: {name} ({pairs}x{seconds}s per arm) ===", flush=True)
    print(f"  base_cfg={base_cfg}", flush=True)
    print(f"  cand_cfg={cand_cfg}", flush=True)
    base_runs: list[dict[str, object]] = []
    cand_runs: list[dict[str, object]] = []
    for p in range(pairs):
        # Alternate AB / BA order across pairs to cancel monotonic thermal drift!
        order = [("base", base_cfg), ("cand", cand_cfg)] if (p % 2 == 0) else [("cand", cand_cfg), ("base", base_cfg)]
        for role, cfg in order:
            tag = f"{name}_p{p + 1}_{role}"
            r = run_single_active_replay(tag, bundle, reel_list, out_dir, cfg, seconds, threads, sampler)
            if role == "base":
                base_runs.append(r)
            else:
                cand_runs.append(r)
            time.sleep(cooldown_s)
    agg = aggregate_paired(name, base_runs, cand_runs, ACTIVE_METRICS)
    # Check AC power consistency
    ac_vals = {r.get("ac_line_status") for r in (base_runs + cand_runs)}
    agg["ac_power_consistent"] = len(ac_vals) == 1
    agg["ac_line_values"] = sorted(x for x in ac_vals if x is not None)
    return agg


def run_interleaved_bypass(
    name: str,
    bundle: Path,
    out_dir: Path,
    base_cfg: dict[str, object],
    cand_cfg: dict[str, object],
    pairs: int,
    seconds: int,
    threads: int,
    sampler: TelemetrySampler,
    title_match: str | None = None,
    cooldown_s: float = 3.0,
) -> dict[str, object]:
    print(f"\n=== Interleaved Bypass Power/Wakeups: {name} ({pairs}x{seconds}s per arm, title={title_match}) ===", flush=True)
    base_runs: list[dict[str, object]] = []
    cand_runs: list[dict[str, object]] = []
    for p in range(pairs):
        order = [("base", base_cfg), ("cand", cand_cfg)] if (p % 2 == 0) else [("cand", cand_cfg), ("base", base_cfg)]
        for role, cfg in order:
            tag = f"{name}_p{p + 1}_{role}"
            r = run_single_bypass_process(tag, bundle, out_dir, cfg, seconds, threads, sampler, title_match=title_match)
            if role == "base":
                base_runs.append(r)
            else:
                cand_runs.append(r)
            time.sleep(cooldown_s)
    return aggregate_paired(name, base_runs, cand_runs, BYPASS_METRICS)


def decide_active_candidate(
    pixel_ok: bool,
    extra_ok: bool,
    agg: dict[str, object],
    e_min_soc_j_per_eff: float,
    waits_zero_required: bool = False,
) -> tuple[str, str]:
    dm = agg["delta_mean"]
    fps_d = float(dm["distinct_enhanced_fps"])
    age_d = float(dm["correction_age_p95_ms"])
    game_d = float(dm["game_frame_p95_ms"])
    j_d = float(dm["soc_j_per_fresh_effect"])
    waits = float(agg["cand_mean"].get("writable_buffer_waits", 0.0))

    if not pixel_ok:
        return "reject", "Failed 0-byte BGRA / edit / proxy / source_seq equivalence"
    if not extra_ok:
        return "reject", "Failed candidate-specific invariant verification"
    if waits_zero_required and waits > 0.0:
        return "reject", f"Introduced writable-buffer waits ({waits:.1f})"
    if fps_d < float(PREDECLARED_TOLERANCES["fresh_fps_drop_tol"]):
        return "reject", f"Fresh-effect rate dropped {fps_d:+.2f} fps (tol {PREDECLARED_TOLERANCES['fresh_fps_drop_tol']:+.2f} fps)"
    if age_d > float(PREDECLARED_TOLERANCES["correction_age_p95_increase_tol_ms"]):
        return "reject", f"Correction-age p95 worsened {age_d:+.2f} ms (tol +{PREDECLARED_TOLERANCES['correction_age_p95_increase_tol_ms']:.2f} ms)"
    if game_d > float(PREDECLARED_TOLERANCES["game_frame_p95_increase_tol_ms"]):
        return "reject", f"Game frame-time p95 worsened {game_d:+.2f} ms (tol +{PREDECLARED_TOLERANCES['game_frame_p95_increase_tol_ms']:.2f} ms)"

    # Passed equivalence & matched-service tolerances; evaluate whole-SoC J/fresh-effect vs A/A noise floor
    pair_ds = [float(x) for x in agg["pair_deltas"]["soc_j_per_fresh_effect"]]
    all_improved = all(x < 0.0 for x in pair_ds)
    if j_d < -e_min_soc_j_per_eff and all_improved:
        return "retain", f"Service matched; whole-SoC J/effect improved {j_d:+.6f} J/eff (exceeds A/A floor {e_min_soc_j_per_eff:.6f} across all pairs)"
    if j_d > e_min_soc_j_per_eff:
        return "reject", f"Whole-SoC J/effect regressed {j_d:+.6f} J/eff (exceeds A/A floor {e_min_soc_j_per_eff:.6f})"
    return (
        "inconclusive",
        f"Pixels & service matched, but whole-SoC delta {j_d:+.6f} J/eff lies within A/A EnergyMeter noise floor (±{e_min_soc_j_per_eff:.6f} J/eff)",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Sequential evaluation of 4 HexEn V3.6 Preset B energy candidates.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--pairs", type=int, default=4, help="Interleaved AB pairs per comparison (default 4)")
    ap.add_argument("--seconds", type=int, default=30, help="Duration in seconds per single run (default 30)")
    ap.add_argument("--bypass-seconds", type=int, default=25, help="Duration per bypass run (default 25)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument(
        "--stage",
        choices=["all", "step0", "cand1", "cand2", "cand3", "cand4", "combined"],
        default="all",
        help="Stage to run (persists state to v36_energy_candidates_summary.json between stages)",
    )
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = args.config.resolve() if args.config else resolve_default_bundle("unified")

    reel_list, manifest_path, reel_manifest = prepare_energy_returnal_reel(out_dir)
    print(f"[prep] Genuine Returnal 32-frame reel ready -> {reel_list} (manifest={manifest_path})", flush=True)

    # Start ONE persistent 2 Hz EnergyMeter sampler across all runs for uniform background load & strict epoch slicing
    sampler = TelemetrySampler(interval_s=0.5)
    sampler.start()
    if not sampler.wait_for_first_sample(timeout_s=10.0):
        sampler.stop()
        raise RuntimeError("TelemetrySampler failed to produce EnergyMeter samples")

    out_summary = out_dir / "v36_energy_candidates_summary.json"
    if args.stage != "all" and args.stage != "step0" and out_summary.is_file():
        report: dict[str, object] = json.loads(out_summary.read_text(encoding="utf-8"))
    else:
        report = {
            "environment": {
                "execution_mode": "headless_exebox_120hz_replay_plus_win32_bypass" if not is_on_input_desktop() else "interactive_desktop",
                "on_input_desktop": is_on_input_desktop(),
                "bundle": bundle.relative_to(ROOT).as_posix() if bundle.is_relative_to(ROOT) else str(bundle),
                "preset": "2x_320_384",
                "composition": "fast",
                "boost": 1.75,
                "temporal": 0.30,
                "replay_hz": 120.0,
                "warmup_seconds": 2,
                "present_sync_interval": 1,
                "pairs_per_comparison": args.pairs,
                "seconds_per_run": args.seconds,
                "bypass_seconds_per_run": args.bypass_seconds,
                "threads": args.threads,
                "defaults_preserved_off": True,
            },
            "predeclared_tolerances": PREDECLARED_TOLERANCES,
            "reel_manifest_path": manifest_path.relative_to(ROOT).as_posix(),
            "reel_sources": reel_manifest["sources"],
        }

    def want(st: str) -> bool:
        return args.stage in ("all", st)

    b0: dict[str, object] = {
        "rpc_polling_us": 9999,
        "temporal_sigmoid_skip": False,
        "reuse_published_history": False,
        "park_bypass": False,
    }

    try:
        # Step 0: Unchanged A/A control (active)
        if want("step0"):
            aa_active = run_interleaved_active(
                "step0_aa_active", bundle, reel_list, out_dir, b0, b0,
                pairs=args.pairs, seconds=args.seconds, threads=args.threads, sampler=sampler,
            )
            aa_dm = aa_active["delta_mean"]
            aa_sd = aa_active["delta_sd"]
            aa_service_resolved = (
                abs(float(aa_dm["distinct_enhanced_fps"])) < abs(float(PREDECLARED_TOLERANCES["fresh_fps_drop_tol"]))
                and abs(float(aa_dm["correction_age_p95_ms"])) < float(PREDECLARED_TOLERANCES["correction_age_p95_increase_tol_ms"])
                and abs(float(aa_dm["game_frame_p95_ms"])) < float(PREDECLARED_TOLERANCES["game_frame_p95_increase_tol_ms"])
            )
            e_min_soc_j = max(
                2.0 * abs(float(aa_dm["soc_j_per_fresh_effect"])),
                1.5 * float(aa_sd["soc_j_per_fresh_effect"]),
                0.0010,
            )
            report["step0_aa_active"] = {
                "result": aa_active,
                "service_tolerances_resolved": aa_service_resolved,
                "e_min_soc_j_per_fresh_effect": round(e_min_soc_j, 6),
            }
            print(
                f"[step0] A/A active: service_resolved={aa_service_resolved}, "
                f"d_fps={aa_dm['distinct_enhanced_fps']:+.3f}, d_age95={aa_dm['correction_age_p95_ms']:+.3f}ms, "
                f"d_game95={aa_dm['game_frame_p95_ms']:+.3f}ms, "
                f"d_soc_J/eff={aa_dm['soc_j_per_fresh_effect']:+.6f} (sd={aa_sd['soc_j_per_fresh_effect']:.6f}), "
                f"E_min={e_min_soc_j:.6f} J/eff",
                flush=True,
            )
            out_summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        e_min_soc_j = float(report.get("step0_aa_active", {}).get("e_min_soc_j_per_fresh_effect", 0.002))

        # ------------------------------------------------------------------
        # Candidate 1: Shorten fixed FastRPC polling (9999 -> 1000 us)
        # ------------------------------------------------------------------
        if want("cand1"):
            c1_cfg = dict(b0, rpc_polling_us=1000)
            c1_pix = run_verify_subcommand("pixel_equiv", bundle, reel_list, out_dir / "cand1_pixel_equiv.json", c1_cfg, args.threads)
            c1_pow = run_interleaved_active(
                "cand1_rpc1000", bundle, reel_list, out_dir, b0, c1_cfg,
                pairs=args.pairs, seconds=args.seconds, threads=args.threads, sampler=sampler,
            )
            c1_audit_ok = True
            for r in c1_pow["cand_runs"]:
                opts = {o["name"]: o for o in (r.get("power_audit") or {}).get("options", [])}
                if opts.get("RPC_POLLING_TIME", {}).get("requested_value") != 1000 or not opts.get("RPC_POLLING_TIME", {}).get("accepted"):
                    c1_audit_ok = False
                if opts.get("ADAPTIVE_POLLING_TIME", {}).get("submitted", True):
                    c1_audit_ok = False
            c1_dec, c1_reason = decide_active_candidate(
                bool(c1_pix.get("all_checks_passed")), c1_audit_ok, c1_pow, e_min_soc_j
            )
            report["candidate_1_rpc_polling_1000us"] = {
                "baseline_cfg": b0,
                "candidate_cfg": c1_cfg,
                "pixel_equiv": c1_pix,
                "power_audit_ok": c1_audit_ok,
                "power_service": c1_pow,
                "decision": c1_dec,
                "reason": c1_reason,
            }
            print(f"[cand1] Decision={c1_dec.upper()} — {c1_reason}", flush=True)
            out_summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        c1_entry = report.get("candidate_1_rpc_polling_1000us", {})
        c1_dec = str(c1_entry.get("decision", "pending"))
        b1 = dict(c1_entry["candidate_cfg"]) if c1_dec == "retain" else dict(b0)

        # ------------------------------------------------------------------
        # Candidate 2: Skip temporal sigmoid work when result cannot affect pixel
        # ------------------------------------------------------------------
        if want("cand2"):
            c2_cfg = dict(b1, temporal_sigmoid_skip=True)
            c2_det = run_verify_subcommand("sigmoid_detail", bundle, reel_list, out_dir / "cand2_sigmoid_detail.json", c2_cfg, args.threads)
            c2_pix = run_verify_subcommand("pixel_equiv", bundle, reel_list, out_dir / "cand2_pixel_equiv.json", c2_cfg, args.threads)
            c2_pow = run_interleaved_active(
                "cand2_sigmoid_skip", bundle, reel_list, out_dir, b1, c2_cfg,
                pairs=args.pairs, seconds=args.seconds, threads=args.threads, sampler=sampler,
            )
            c2_dec, c2_reason = decide_active_candidate(
                bool(c2_pix.get("all_checks_passed")), bool(c2_det.get("all_checks_passed")), c2_pow, e_min_soc_j
            )
            report["candidate_2_temporal_sigmoid_skip"] = {
                "baseline_cfg": b1,
                "candidate_cfg": c2_cfg,
                "sigmoid_detail": c2_det,
                "pixel_equiv": c2_pix,
                "power_service": c2_pow,
                "decision": c2_dec,
                "reason": c2_reason,
            }
            print(f"[cand2] Decision={c2_dec.upper()} — {c2_reason}", flush=True)
            out_summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        c2_entry = report.get("candidate_2_temporal_sigmoid_skip", {})
        c2_dec = str(c2_entry.get("decision", "pending"))
        b2 = dict(c2_entry["candidate_cfg"]) if c2_dec == "retain" else dict(b1)

        # ------------------------------------------------------------------
        # Candidate 3: Retain PublishedEffect as two-pass temporal history owner
        # ------------------------------------------------------------------
        if want("cand3"):
            c3_cfg = dict(b2, reuse_published_history=True)
            c3_det = run_verify_subcommand("history_owner_detail", bundle, reel_list, out_dir / "cand3_history_owner_detail.json", c3_cfg, args.threads)
            c3_pix = run_verify_subcommand("pixel_equiv", bundle, reel_list, out_dir / "cand3_pixel_equiv.json", c3_cfg, args.threads)
            c3_pow = run_interleaved_active(
                "cand3_reuse_history", bundle, reel_list, out_dir, b2, c3_cfg,
                pairs=args.pairs, seconds=args.seconds, threads=args.threads, sampler=sampler,
            )
            c3_dec, c3_reason = decide_active_candidate(
                bool(c3_pix.get("all_checks_passed")),
                bool(c3_det.get("all_checks_passed")),
                c3_pow,
                e_min_soc_j,
                waits_zero_required=True,
            )
            report["candidate_3_published_history_owner"] = {
                "baseline_cfg": b2,
                "candidate_cfg": c3_cfg,
                "history_owner_detail": c3_det,
                "pixel_equiv": c3_pix,
                "power_service": c3_pow,
                "decision": c3_dec,
                "reason": c3_reason,
            }
            print(f"[cand3] Decision={c3_dec.upper()} — {c3_reason}", flush=True)
            out_summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        c3_entry = report.get("candidate_3_published_history_owner", {})
        c3_dec = str(c3_entry.get("decision", "pending"))
        b3 = dict(c3_entry["candidate_cfg"]) if c3_dec == "retain" else dict(b2)

        # ------------------------------------------------------------------
        # Candidate 4: Park worker during ordinary bypass + stop hidden panel timer
        # ------------------------------------------------------------------
        if want("cand4"):
            c4_cfg = dict(b3, park_bypass=True)
            c4_life = run_verify_subcommand("bypass_lifecycle", bundle, reel_list, out_dir / "cand4_bypass_lifecycle.json", c4_cfg, args.threads)
            c4_pix = run_verify_subcommand("pixel_equiv", bundle, reel_list, out_dir / "cand4_pixel_equiv.json", c4_cfg, args.threads)
            aa_bypass = run_interleaved_bypass(
                "step0_aa_bypass", bundle, out_dir, b3, b3,
                pairs=args.pairs, seconds=args.bypass_seconds, threads=args.threads, sampler=sampler,
            )
            w_min_bypass = max(
                2.0 * abs(float(aa_bypass["delta_mean"]["soc_w_mean"])),
                1.5 * float(aa_bypass["delta_sd"]["soc_w_mean"]),
                0.05,
            )
            c4_byp_mon = run_interleaved_bypass(
                "cand4_bypass_monitor", bundle, out_dir, b3, c4_cfg,
                pairs=args.pairs, seconds=args.bypass_seconds, threads=args.threads, sampler=sampler,
            )
            c4_byp_tm = run_interleaved_bypass(
                "cand4_bypass_titlematch", bundle, out_dir, b3, c4_cfg,
                pairs=2, seconds=args.bypass_seconds, threads=args.threads, sampler=sampler,
                title_match="Returnal",
            )
            c4_act = run_interleaved_active(
                "cand4_active_confirm", bundle, reel_list, out_dir, b3, c4_cfg,
                pairs=args.pairs, seconds=args.seconds, threads=args.threads, sampler=sampler,
            )

            c4_act_dm = c4_act["delta_mean"]
            c4_act_ok = (
                float(c4_act_dm["distinct_enhanced_fps"]) >= float(PREDECLARED_TOLERANCES["fresh_fps_drop_tol"])
                and float(c4_act_dm["correction_age_p95_ms"]) <= float(PREDECLARED_TOLERANCES["correction_age_p95_increase_tol_ms"])
                and float(c4_act_dm["game_frame_p95_ms"]) <= float(PREDECLARED_TOLERANCES["game_frame_p95_increase_tol_ms"])
            )
            c4_w_delta = float(c4_byp_mon["delta_mean"]["soc_w_mean"])
            c4_wk_base = float(c4_byp_mon["base_mean"]["total_wakeups_per_s"])
            c4_wk_cand = float(c4_byp_mon["cand_mean"]["total_wakeups_per_s"])
            c4_w_all_lower = all(float(x) < 0.0 for x in c4_byp_mon["pair_deltas"]["soc_w_mean"])

            if not bool(c4_pix.get("all_checks_passed")) or not bool(c4_life.get("all_checks_passed")) or not c4_act_ok:
                c4_dec = "reject"
                c4_reason = f"Failed lifecycle/pixel/active check (pix={c4_pix.get('all_checks_passed')}, life={c4_life.get('all_checks_passed')}, active_ok={c4_act_ok})"
            elif c4_w_delta < -w_min_bypass and c4_w_all_lower and c4_wk_cand < 1.0:
                c4_dec = "retain"
                c4_reason = (
                    f"Bypass SoC dropped {c4_w_delta:+.3f} W (exceeds A/A floor {w_min_bypass:.3f} W across all pairs), "
                    f"wakeups/s {c4_wk_base:.1f} -> {c4_wk_cand:.2f}, resume 1st frame 0-byte identical, active delivery matched"
                )
            elif c4_w_delta > w_min_bypass:
                c4_dec = "reject"
                c4_reason = f"Bypass SoC regressed {c4_w_delta:+.3f} W"
            else:
                c4_dec = "inconclusive"
                c4_reason = (
                    f"Wakeups/s dropped {c4_wk_base:.1f} -> {c4_wk_cand:.2f} & lifecycle/resume passed, "
                    f"but bypass SoC delta {c4_w_delta:+.3f} W lies within A/A floor (±{w_min_bypass:.3f} W)"
                )

            report["candidate_4_park_bypass"] = {
                "baseline_cfg": b3,
                "candidate_cfg": c4_cfg,
                "bypass_lifecycle": c4_life,
                "pixel_equiv": c4_pix,
                "bypass_aa_control": aa_bypass,
                "w_min_bypass_soc_w": round(w_min_bypass, 4),
                "bypass_monitor_power_wakeups": c4_byp_mon,
                "bypass_titlematch_power_wakeups": c4_byp_tm,
                "active_delivery_confirm": c4_act,
                "active_delivery_within_tolerances": c4_act_ok,
                "decision": c4_dec,
                "reason": c4_reason,
            }
            print(f"[cand4] Decision={c4_dec.upper()} — {c4_reason}", flush=True)
            out_summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        c4_entry = report.get("candidate_4_park_bypass", {})
        c4_dec = str(c4_entry.get("decision", "pending"))
        b4 = dict(c4_entry["candidate_cfg"]) if c4_dec == "retain" else dict(b3)

        # ------------------------------------------------------------------
        # Final Combined Retained Candidates (B4) vs Original Baseline (B0)
        # ------------------------------------------------------------------
        if want("combined"):
            retained_names = [
                name
                for name, dec in [
                    ("cand1_rpc_1000us", c1_dec),
                    ("cand2_sigmoid_skip", c2_dec),
                    ("cand3_published_history", c3_dec),
                    ("cand4_park_bypass", c4_dec),
                ]
                if dec == "retain"
            ]
            if b4 != b0:
                comb_pix = run_verify_subcommand("pixel_equiv", bundle, reel_list, out_dir / "combined_pixel_equiv.json", b4, args.threads)
                comb_act = run_interleaved_active(
                    "combined_vs_orig_active", bundle, reel_list, out_dir, b0, b4,
                    pairs=args.pairs, seconds=args.seconds, threads=args.threads, sampler=sampler,
                )
                comb_byp = None
                if b4.get("park_bypass"):
                    comb_byp = run_interleaved_bypass(
                        "combined_vs_orig_bypass", bundle, out_dir, b0, b4,
                        pairs=args.pairs, seconds=args.bypass_seconds, threads=args.threads, sampler=sampler,
                    )
                report["combined_retained_vs_original_baseline"] = {
                    "retained_candidates": retained_names,
                    "original_baseline_cfg": b0,
                    "combined_cfg": b4,
                    "pixel_equiv": comb_pix,
                    "active_power_service": comb_act,
                    "bypass_power_wakeups": comb_byp,
                }
            else:
                report["combined_retained_vs_original_baseline"] = {
                    "retained_candidates": [],
                    "original_baseline_cfg": b0,
                    "combined_cfg": b0,
                    "note": "No candidate achieved 'retain' beyond the A/A noise floor; original baseline remains unchanged.",
                }
            out_summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"\n[done] Full sequential evaluation written -> {out_summary}", flush=True)
    finally:
        sampler.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
