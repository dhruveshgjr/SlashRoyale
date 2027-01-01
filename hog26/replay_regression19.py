"""Task 19.6 replay regression: 30 recorded r3 games through the fixed bridge.

Arms (all deterministic, gate_bias 0.5, anti-leak 40, bridge-defense 0):
  baseline      stock bridge, hero coding off (OT phase fix on — it is
                unconditional in _build_observation)
  ot_phase_off  stock bridge with the pre-19.3 phase rule restored in-script
                (isolates the 19.3 divergence)
  commit_sync   SyncedFirstLightBridge (19.2 executed-action commits)
  hero_shadow   stock + hero_coding="shadow" (19.4: must be play-identical
                to baseline — shadow never alters the sent observation)
  hero_on       stock + hero_coding="on" (19.4 corrected coding sent live)
  all_fixes     synced + hero shadow (the proposed live-safe combination)
  baseline_rerun  baseline again on the first 2 matches (determinism check)

Gates: hero_shadow plays == baseline plays; baseline_rerun == baseline;
step latency p99 < 200 ms in every arm.  Divergences of the behavioural
arms (commit_sync / hero_on / ot_phase_off) are reported, not gated —
they are the measured effect of each fix.  Report: artifacts/task19_replay_regression/report.json
Run under ``caffeinate -i``.
"""

from __future__ import annotations

import argparse
import base64
import json
import time
from collections import Counter
from pathlib import Path

import msgspec

from hog26.firstlight_bridge import FirstLightBridge
from hog26.synced_firstlight_bridge import SyncedFirstLightBridge

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIRS = [
    "artifacts/matches/blue_league_r3_canary10",
    "artifacts/matches/blue_league_r3_canary10_part2",
    "artifacts/matches/blue_league_r3_live30",
]
CKPT = str(ROOT / "artifacts/Everlight_blue_league_r3/best_blue.pt")


class _OldPhaseBridge(FirstLightBridge):
    """Pre-19.3 phase rule: frame.overtime only (never set live => regulation)."""

    def _phase_at(self, frame):  # type: ignore[override]
        return "overtime" if getattr(frame, "overtime", False) else "regulation"


def load_match_frames(path: Path) -> list:
    from royaleviser.model import Frame

    frames = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = msgspec.json.decode(line.encode())
        if obj.get("kind") != "frame":
            continue
        frames.append(msgspec.msgpack.decode(base64.b64decode(obj["msgpack_b64"]), type=Frame))
    return frames


def collect_matches(dirs: list[str]) -> list[tuple[str, list]]:
    out: list[tuple[str, list]] = []
    for d in dirs:
        mdir = ROOT / d / "matches"
        for p in sorted(mdir.glob("*.jsonl")):
            if p.name.endswith(".partial.jsonl"):
                continue  # interrupted recording, not an indexed finished game
            frames = load_match_frames(p)
            if frames:
                out.append((f"{Path(d).name}/{p.name}", frames))
    return out


def _play_key(play) -> tuple:
    return (int(play.tick), str(play.card), int(play.hand_slot), int(play.x), int(play.y))


def run_arm(name: str, make_bridge, matches: list[tuple[str, list]]) -> dict:
    bridge = make_bridge()
    per_match: list[dict] = []
    lat_all: list[float] = []
    try:
        for label, frames in matches:
            bridge.reset()
            stats0 = Counter(bridge.stats)
            plays: list[tuple] = []
            for frame in frames:
                t0 = time.perf_counter()
                play = bridge.step(frame)
                lat_all.append((time.perf_counter() - t0) * 1000.0)
                if play is not None:
                    plays.append(_play_key(play))
                    try:
                        bridge.sent(True, play)
                    except TypeError:
                        bridge.sent(True)
            diff = {k: int(v) - int(stats0.get(k, 0)) for k, v in bridge.stats.items()
                    if int(v) - int(stats0.get(k, 0))}
            per_match.append({
                "match": label, "frames": len(frames), "plays": plays,
                "stats_diff": diff,
                "hero_shadow_last": dict(getattr(bridge, "_hero_shadow_last", {}) or {}),
            })
    finally:
        try:
            bridge.close()
        except Exception:
            pass
    lat_all.sort()
    def pct(q: float) -> float:
        return round(lat_all[min(len(lat_all) - 1, int(q * len(lat_all)))], 2) if lat_all else 0.0
    totals = Counter()
    for m in per_match:
        totals.update(m["stats_diff"])
    return {
        "arm": name, "matches": per_match,
        "n_matches": len(per_match),
        "n_frames": sum(m["frames"] for m in per_match),
        "n_plays": sum(len(m["plays"]) for m in per_match),
        "latency_ms": {"p50": pct(0.50), "p95": pct(0.95), "p99": pct(0.99),
                       "max": round(lat_all[-1], 2) if lat_all else 0.0},
        "stats_totals": dict(totals),
    }


def diff_plays(base: dict, other: dict) -> dict:
    base_by = {m["match"]: [tuple(p) for p in m["plays"]] for m in base["matches"]}
    out = {"matches_compared": 0, "matches_identical": 0, "plays_base": 0, "plays_other": 0,
           "plays_changed": 0, "first_divergences": []}
    for m in other["matches"]:
        label = m["match"]
        if label not in base_by:
            continue
        out["matches_compared"] += 1
        b, o = base_by[label], [tuple(p) for p in m["plays"]]
        out["plays_base"] += len(b)
        out["plays_other"] += len(o)
        if b == o:
            out["matches_identical"] += 1
        else:
            # position-wise differences + length delta
            n = sum(1 for x, y in zip(b, o) if x != y) + abs(len(b) - len(o))
            out["plays_changed"] += n
            for i, (x, y) in enumerate(zip(b, o)):
                if x != y:
                    out["first_divergences"].append(
                        {"match": label, "index": i, "baseline": list(x), "arm": list(y)})
                    break
    out["first_divergences"] = out["first_divergences"][:10]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="replay_regression19")
    ap.add_argument("--dirs", default=",".join(DEFAULT_DIRS))
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--gate-bias", type=float, default=0.5)
    ap.add_argument("--matches", type=int, default=0, help="limit matches (0 = all)")
    ap.add_argument("--out-dir", default="artifacts/task19_replay_regression")
    args = ap.parse_args(argv)

    matches = collect_matches([d.strip() for d in args.dirs.split(",") if d.strip()])
    if args.matches:
        matches = matches[: args.matches]
    print(f"regression: {len(matches)} matches, {sum(len(f) for _, f in matches)} frames", flush=True)
    kw = dict(gate_bias=args.gate_bias, anti_leak_ticks=40, bridge_defense_ticks=0)

    def stock(**extra):
        return lambda: FirstLightBridge(args.ckpt, team=0, **{**kw, **extra})

    arms: dict[str, dict] = {}
    arms["baseline"] = run_arm("baseline", stock(), matches)
    print(f"  baseline done plays={arms['baseline']['n_plays']} p99={arms['baseline']['latency_ms']['p99']}ms", flush=True)
    arms["baseline_rerun"] = run_arm("baseline_rerun", stock(), matches[:2])
    print("  baseline_rerun (2 matches) done", flush=True)
    arms["ot_phase_off"] = run_arm(
        "ot_phase_off", lambda: _OldPhaseBridge(args.ckpt, team=0, **kw), matches)
    print(f"  ot_phase_off done plays={arms['ot_phase_off']['n_plays']}", flush=True)
    arms["commit_sync"] = run_arm(
        "commit_sync", lambda: SyncedFirstLightBridge(args.ckpt, team=0, **kw), matches)
    print(f"  commit_sync done plays={arms['commit_sync']['n_plays']} "
          f"stats={ {k: v for k, v in arms['commit_sync']['stats_totals'].items() if 'commit' in k} }", flush=True)
    arms["hero_shadow"] = run_arm("hero_shadow", stock(hero_coding="shadow"), matches)
    print(f"  hero_shadow done plays={arms['hero_shadow']['n_plays']} "
          f"diff_stats={ {k: v for k, v in arms['hero_shadow']['stats_totals'].items() if 'hero_shadow' in k} }", flush=True)
    arms["hero_on"] = run_arm("hero_on", stock(hero_coding="on"), matches)
    print(f"  hero_on done plays={arms['hero_on']['n_plays']}", flush=True)
    arms["all_fixes"] = run_arm(
        "all_fixes", lambda: SyncedFirstLightBridge(args.ckpt, team=0, hero_coding="shadow", **kw), matches)
    print(f"  all_fixes done plays={arms['all_fixes']['n_plays']}", flush=True)

    base = arms["baseline"]
    # baseline_rerun covers only the first 2 matches: compare on that subset.
    rerun = diff_plays({**base, "matches": base["matches"][:2]}, arms["baseline_rerun"])
    divergences = {
        "baseline_rerun_vs_baseline": rerun,
        "ot_phase_off_vs_baseline": diff_plays(base, arms["ot_phase_off"]),
        "commit_sync_vs_baseline": diff_plays(base, arms["commit_sync"]),
        "hero_shadow_vs_baseline": diff_plays(base, arms["hero_shadow"]),
        "hero_on_vs_baseline": diff_plays(base, arms["hero_on"]),
        "all_fixes_vs_baseline": diff_plays(base, arms["all_fixes"]),
    }
    gates = {
        "hero_shadow_identical": divergences["hero_shadow_vs_baseline"]["plays_changed"] == 0
        and divergences["hero_shadow_vs_baseline"]["matches_identical"] == len(matches),
        "baseline_rerun_identical": rerun["plays_changed"] == 0,
        "p99_latency_lt_200ms_all_arms": all(
            a["latency_ms"]["p99"] < 200.0 for a in arms.values()),
    }
    gates["pass"] = all(gates.values())
    report = {
        "task": "19.6 replay regression", "ckpt": args.ckpt, "gate_bias": args.gate_bias,
        "dirs": [d.strip() for d in args.dirs.split(",") if d.strip()],
        "n_matches": len(matches), "n_frames": sum(len(f) for _, f in matches),
        "arms": {k: {kk: vv for kk, vv in v.items() if kk != "matches"} for k, v in arms.items()},
        "per_match_plays": {arm: {m["match"]: m["plays"] for m in a["matches"]}
                            for arm, a in arms.items()},
        "divergences_vs_baseline": divergences,
        "gates": gates,
    }
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Task 19.6 replay regression report", "",
        f"Matches: {len(matches)} r3 games, {report['n_frames']} frames. "
        f"Checkpoint: `{args.ckpt}` gate_bias={args.gate_bias} anti-leak=40 bridge-defense=0.",
        f"Gates: {json.dumps(gates)}", "",
        "| arm | plays | p50 ms | p99 ms | max ms |", "|---|---|---|---|---|",
    ]
    for name, a in arms.items():
        la = a["latency_ms"]
        lines.append(f"| {name} | {a['n_plays']} | {la['p50']} | {la['p99']} | {la['max']} |")
    lines += ["", "## Divergence vs baseline (plays)", ""]
    for name, d in divergences.items():
        lines.append(f"- {name}: matches identical {d['matches_identical']}/{d['matches_compared']}, "
                     f"plays_changed={d['plays_changed']} (base {d['plays_base']} vs arm {d['plays_other']})")
    lines += ["", "## Fix-attributed stats (totals)", ""]
    for name, a in arms.items():
        rel = {k: v for k, v in a["stats_totals"].items()
               if "commit" in k or "hero_shadow" in k or k in
               ("anti_leak_forced", "bridge_defense_forced", "elixir_sanity_dropped",
                "building_tile_nudged", "act_failures", "step_exceptions")}
        if rel:
            lines.append(f"- {name}: {rel}")
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"report: {out_dir / 'report.json'}", flush=True)
    return 0 if gates["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
