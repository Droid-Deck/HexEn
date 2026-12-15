"""Build complete stock QNN ladders, verify against the installation and optionally swap."""
import argparse
import math
import statistics
import subprocess
import sys
from pathlib import Path
import tempfile

from nrprobe.dependency_check import resolve_runtime_sdk, sdk_htp_environment
from scripts.attention_modes import B512_CENTERED, STOCK_SCHEDULES as SCHEDULES, stage, tune_stock_graph
from scripts.convert_dlss5_weights import build_presets_for_graphs, ensure_unified_compiler
from scripts.finish_preseta_ladder import safe_path, safe_tree
from scripts.tune_npu_strips import ROOT, digest, invoke, read, require, save
from scripts.verify_preseta_ladder import WIDTHS, compare_ladders, fingerprint, validate

WORK = ROOT / "results/qnn_ladders"


def stage_candidate(source, dest, key, sdk, *, centered=False):
    stage(source, dest, "stock", None, sdk)
    manifest = read(dest / "unified_manifest.json")
    graph, = [g for g in manifest["graphs"] if g["name"] == "g_" + key[1:]]
    graph["nodes"], graph["schedule"] = tune_stock_graph(dest / "graphs" / graph["name"], key, centered=centered)
    save(dest / "unified_manifest.json", manifest)


REPLAY_ROUNDS = 4
REPLAY_SECONDS = 10
REPLAY_METRICS = ("game_frame_p95_ms", "correction_age_p95_ms", "fresh_corrections_per_s")


def replay_presets(report, key):
    # Only same-grid chains isolate this grid. All mixed chains still get
    # full U16, rendered sequence and graph timing validation.
    return [name for name in ("1x_"+key[1:], "2x_"+key[1:]) if name in report["ms"]]


def replay_metrics(summary, preset, fingerprints):
    """Compare matched arms. The sampler has already screened gaps and coverage."""
    require(summary["preset"] == preset and summary["mode"] == "headless_local_frames"
            and summary["seconds_per_arm"] == REPLAY_SECONDS, "Incorrect replay")
    for label, source in (("control", "control"), ("candidate", "stock")):
        require(summary["contexts"][label]["sha256"] == fingerprints[source]["context/context.bin"],
                "Replay used a different context")
    pairs = {}
    for arm in summary["arms"].values():
        group = pairs.setdefault(arm["round"], {})
        require(arm["variant"] not in group and arm["arm"] == "pair_auto"
                and arm["resolution"] == [2880, 1800] and arm["overall"]["fresh_corrections"] > 0,
                "Invalid replay arm")
        group[arm["variant"]] = arm
    require(set(pairs) == set(range(1, REPLAY_ROUNDS+1)) and all(
            set(pair) == {"control", "candidate"} for pair in pairs.values()), "Incomplete paired replay")
    values = {name: [] for name in REPLAY_METRICS}
    for pair in pairs.values():
        old, new = pair["control"], pair["candidate"]
        for name in REPLAY_METRICS:
            values[name].append([old["overall"][name], new["overall"][name]])
        for rail in ("NPU", "SOC"):
            a,b = (x["correction_energy"]["rails"].get(rail) for x in (old,new))
            if a and b and a["source"] == b["source"] and a["ac"] is not None and a["ac"] == b["ac"]:
                values.setdefault(rail+"_mj_per_fresh", []).append(
                    [a["gross_mj_per_fresh"], b["gross_mj_per_fresh"]])
    return values


def compare_replay(args, folders, report, key):
    root = Path(tempfile.mkdtemp(prefix=key+"-replay-", dir=WORK))
    report["replay_dir"] = root.name
    report["replay"] = {}
    for preset in replay_presets(report, key):
        out = root/preset
        subprocess.run([sys.executable, "-B", "-u", "-m", "scripts.benchmark_sustained_session",
                        "--qnn-session", "--frames-list", args.frames_list, "--preset", preset,
                        "--config", folders["control"], "--compare-config", folders["stock"],
                        "--arms", "pair_auto", "--seconds", str(REPLAY_SECONDS),
                        "--rounds", str(REPLAY_ROUNDS), "--out-dir", out], cwd=ROOT, check=True)
        summary = read(out/"sustained_pacing_summary.json")
        report["replay"][preset] = replay_metrics(summary, preset, report["fingerprints"])
        save(args.report, report)


def replay_issues(report, key):
    issues = []
    require(set(report["replay"]) == set(replay_presets(report, key)), "Missing replay presets")
    for preset, metrics in report["replay"].items():
        require(all(len(metrics.get(name, [])) == REPLAY_ROUNDS for name in REPLAY_METRICS),
                "Missing pacing evidence")
        for name, samples in metrics.items():
            require(all(math.isfinite(x) and x > 0 for pair in samples for x in pair),
                    "Invalid replay measurement")
            if len(samples) < 3:  # insufficient matched energy samples
                continue
            direction = -1 if name == "fresh_corrections_per_s" else 1
            losses = [direction*(b-a)/a for a,b in samples]
            if statistics.median(losses) > 0.05 and sum(v>0 for v in losses)*4 >= len(losses)*3:
                issues.append(f"{preset} {name} regressed {100*statistics.median(losses):.2f}%")
    return issues


def decision(report, key):
    """Require exact outputs and a repeatable speedup. Allow modest unrelated timing noise."""
    target = "1x_" + key[1:]
    require(set(report["parity"]) == {"g_" + w for w in WIDTHS}
            and min(report["parity"].values()) >= 4 + report["frames_per_preset"],
            "Local frames required on every grid")
    renders = report["renders"]
    expected = {p["id"] for p in build_presets_for_graphs(list(WIDTHS))}
    require(report["frames_per_preset"] >= 2 and
            all(len(v) == report["frames_per_preset"] for v in renders["control"].values())
            and set(renders["control"]) == expected and renders["control"] == renders["stock"]
            and set(report["ms"]) == set(renders["control"]), "Incomplete or different renders")
    rounds = report["rounds"]
    require(len(rounds) >= 2 and len(rounds) % 2 == 0 and report["runs"] >= 20,
            "Insufficient timing samples")
    issues = []
    require(all(type(report["spill"][arm]) is int and report["spill"][arm] >= 0
                for arm in ("control", "stock")), "Invalid spill allocation")
    if report["spill"]["stock"] > report["spill"]["control"]:
        issues.append("Target spill allocation increased")
    wins = sum(r["stock"][target]["median"] < r["control"][target]["median"] for r in rounds)
    if wins * 4 < len(rounds) * 3:
        issues.append("Fewer than 75% of target rounds faster")
    for name, values in report["ms"].items():
        for stat in ("median", "p95"):
            before, after = (values[k][stat] for k in ("control", "stock"))
            limit = (0.99 if stat == "median" else 1.0) if name == target else 1.05
            if not math.isfinite(before) or not 0 < after <= before * limit:
                issues.append(f"{name} {stat} {before:.3f} -> {after:.3f} ms")
    if "replay" in report:
        issues.extend(replay_issues(report, key))
    return issues


def install(folders, report, key):
    require("replay" in report and not decision(report, key), "Ladder promotion gate failed")
    old, new = folders["control"], folders["stock"]
    tag = "b512-centered" if key == "b512" and report["schedule"] == B512_CENTERED else key
    require(old == ROOT / "models" / f"dlss5_preset{key[0]}_unified" and new == WORK / tag,
            "Unexpected model destination")
    for k, folder in folders.items():
        safe_tree(folder)
        require(fingerprint(folder) == report["fingerprints"][k], "Files changed during validation")
    backup = Path(tempfile.mkdtemp(prefix=f"previous-{key}-", dir=WORK)) / old.name
    old.rename(backup)
    try:
        new.rename(old)
    except BaseException:
        backup.rename(old)
        raise
    print(f"Installed {tag}. Previous ladder preserved in {backup}", flush=True)
    return backup


def finish(args, key):
    preset = "preset-" + key[0]
    source = ROOT / "models" / f"dlss5_preset{key[0]}_unified"
    centered = getattr(args, "centered", False) or SCHEDULES[key] == B512_CENTERED
    require(not centered or key == "b512", "Centered schedule requires --target b512")
    label = B512_CENTERED if centered else SCHEDULES[key]
    tag = "b512-centered" if centered else key
    dest = WORK / tag
    safe_tree(source)
    safe_path(dest)
    target = "g_" + key[1:]
    current, _ = validate(source, "stock", preset)
    original = current[target].get("schedule")
    if original == label or (key == "b512" and original == B512_CENTERED):
        print(key, "already installed")
        return
    require(not original or (centered and original == "e3d5"), "Unexpected starting schedule")
    manifest = read(source / "unified_manifest.json")
    require(manifest["profile"] == "unified" and manifest["wbits_vit"] == 4
            and manifest["wbits_512"] == 8, "Use unified W4 ViT / W8 C512 stock models")
    sdk = resolve_runtime_sdk()[0]
    require(sdk is not None, "QAIRT SDK missing")
    receipt = WORK / (tag + "-source.json")
    safe_path(receipt)
    identity = dict(context=digest(source / "context/context.bin"), schedule=label)
    if dest.exists():
        safe_tree(dest)
        require(read(receipt) == identity, f"Stale candidate. Move {dest} aside and retry")
        # Recreate the intended graph from the installed source, without compiling
        # it again. A changed plan or stale export must not inherit its label.
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            expected = Path(tmp) / "trial"
            stage_candidate(source, expected, key, sdk, centered=centered)
            for path in expected.rglob("*"):
                if path.is_file():
                    other = dest / path.relative_to(expected)
                    require(other.is_file() and digest(path) == digest(other),
                            f"Stale staged data at {other}")
    else:
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            staged = Path(tmp) / "trial"
            stage_candidate(source, staged, key, sdk, centered=centered)
            save(receipt, identity)
            staged.rename(dest)
    if not (dest / "compile.json").exists():
        print("Compiling", key, flush=True)
        invoke(ensure_unified_compiler(sdk), dest, ["--compile-multi"], WORK / (tag + ".log"),
               sdk_htp_environment(sdk), timeout=12600)
    candidate, _ = validate(dest, "stock", preset)
    require(candidate[target].get("schedule") == label, "Missing staged schedule")
    for name in current:
        if name != target:
            require(candidate[name] == current[name], f"Unexpected change to {name}")
    if getattr(args, "compile_only", False):
        print("Compiled", label, dest, flush=True)
        return True
    folders = dict(control=source, stock=dest)
    args.report = WORK / (tag + "-validation.json")
    report = compare_ladders(args, folders, preset, sequence=True)
    report["schedule"] = label
    report["spill"] = {k: read(path / "compile.json")["compiled_htp"][target]["spill_fill_buffer_bytes"]
                       for k, path in folders.items()}
    compare_replay(args, folders, report, key)
    report["issues"] = decision(report, key)
    save(args.report, report)
    print(key, report["ms"]["1x_" + key[1:]], "spill bytes", report["spill"], flush=True)
    if report["issues"]:
        print("Retained current ladder.", *report["issues"], sep="\n")
        return False
    if args.install:
        backup = install(folders, report, key)
        report["backup"] = backup.relative_to(ROOT).as_posix()
        save(args.report, report)
    else:
        print("Passed. Candidate retained at", dest)
    return True


def main(argv=None):
    import msvcrt
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", choices=tuple(SCHEDULES), nargs="+",
                    help="Defaults to all installed full stock families")
    ap.add_argument("--frames-list", required=True, type=Path, help="At least two local 2880x1800 BGRA frames, one per line")
    ap.add_argument("--centered", action="store_true", help="Validate the centered mixed-strip B512 upgrade")
    ap.add_argument("--compile-only", action="store_true", help="Stage and compile, leaving validation for a later run")
    ap.add_argument("--install", action="store_true", help="Install passing ladders individually, keeping backups")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--runs", type=int, default=24)
    ap.add_argument("--sdk-htp", action="store_true")
    args = ap.parse_args(argv)
    if args.centered and args.target != ["b512"]:
        ap.error("--centered requires --target b512")
    if args.compile_only and args.install:
        ap.error("Installation requires full validation")
    if not args.target:
        args.target = [k for k in SCHEDULES if (ROOT / "models" /
                       f"dlss5_preset{k[0]}_unified/context/context.bin").is_file()]
        if not args.target:
            ap.error("Import a full stock model before tuning")
    if not __debug__ or args.rounds < 2 or args.rounds % 2 or args.runs < 20:
        ap.error("Enable assertions and use even --rounds >= 2 and --runs >= 20")
    args.frames_list = args.frames_list.resolve(strict=True)
    paths = [args.frames_list.parent / s.strip()
             for s in args.frames_list.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    require(len(paths) >= 2 and all(p.stat().st_size == 2880 * 1800 * 4 for p in paths), "Invalid BGRA frame list")
    safe_path(WORK)
    WORK.mkdir(exist_ok=True, parents=True)
    safe_path(WORK / "build.lock")
    with (WORK / "build.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        outcomes = [finish(args, k) for k in dict.fromkeys(args.target)]
    return int(False in outcomes)


if __name__ == "__main__":
    raise SystemExit(main())
