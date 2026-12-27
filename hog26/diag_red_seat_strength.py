"""Task 4: Honest baseline — harder red-seat candidates + re-evaluate stageC3.

Read-only. No training, no checkpoint changes, no edits to existing files.

Usage:
    .venv/bin/python -m hog26.diag_red_seat_strength --workers 4
"""

from __future__ import annotations

import argparse
import atexit
import concurrent.futures
import contextlib
import io
import json
import math
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hog26.diag_matchup_profile import classify_archetype
from hog26.eval_league4 import V80_CKPT, _enc_action, _tower_hp_sum, build_suite
from hog26.firstlight_bridge import ALIASES, FirstLightBridge
from hog26.fl_tournament import state_to_frame
from hog26.league4_sim import (
    DEFAULT_CLIENT,
    DEFAULT_COMMAND_DELAY_TICKS,
    HOG26_HERO_IG,
    LEAGUE4_BOSS_DECKS,
    DeckSpec,
    make_league4_env,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHAMP = str(ROOT / "artifacts" / "Everlight_stageC3_tight" / "upd_012.pt")
DEFAULT_OUT = ROOT / "artifacts" / "diag_transfer_l4" / "red_seat_strength.json"
TASK3_JSON = ROOT / "artifacts" / "diag_transfer_l4" / "matchup_profile.json"
LIVE_TARGET_WR = 0.486
LOSS_DRIVER_ARCHS = ("Goblin Drill", "Graveyard", "Log Bait", "Sparky", "Giant Beatdown")

_POOL: dict[tuple[str, float, int], FirstLightBridge] = {}


def _cleanup() -> None:
    for b in _POOL.values():
        try:
            b.close()
        except Exception:
            pass
    _POOL.clear()


atexit.register(_cleanup)


def _get_bridge(ckpt: str, gate_bias: float, seat: int) -> FirstLightBridge:
    key = (ckpt, float(gate_bias), int(seat))
    if key not in _POOL:
        _POOL[key] = FirstLightBridge(
            ckpt, team=seat, gate_bias=float(gate_bias),
            anti_leak_ticks=40, bridge_defense_ticks=0, counter_efficiency=False,
        )
    return _POOL[key]


def _classify_family(path: Path) -> str:
    p = str(path).lower()
    if "v80" in p or "everlight" in p:
        return "v80"
    if "specialist" in p or "2_6hog" in p:
        return "specialist"
    if "/general/" in p:
        return "general"
    if "/il/" in p or "active il" in p:
        return "il"
    return "unknown"


def _build_catalog() -> dict[str, Any]:
    roots = [
        ROOT / "refs" / "FirstLight_CR" / "checkpoints",
        ROOT / "refs" / "FirstLight_CR_yes_delay" / "checkpoints",
    ]
    pts: list[dict[str, Any]] = []
    sidecars: list[dict[str, Any]] = []
    for r in roots:
        if not r.exists():
            continue
        for f in sorted(r.rglob("*")):
            if not f.is_file():
                continue
            st = f.stat()
            if f.suffix == ".pt":
                pts.append({
                    "path": str(f.resolve()),
                    "name": f.name,
                    "rel_dir": str(f.parent.relative_to(ROOT)),
                    "family": _classify_family(f),
                    "bytes": int(st.st_size),
                    "size_mb": round(st.st_size / (1024 * 1024), 2),
                    "mtime_utc": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                })
            elif f.suffix in (".json", ".yaml", ".yml", ".md"):
                try:
                    content = f.read_text(encoding="utf-8", errors="replace")[:2000]
                except Exception as exc:
                    content = f"<unreadable: {exc}>"
                sidecars.append({
                    "path": str(f.resolve()),
                    "name": f.name,
                    "content": content,
                })
    aliases_quoted = {k: f"{tree.name}/{rel}" for k, (tree, rel) in ALIASES.items()}
    return {
        "search_paths": [str(r.resolve()) for r in roots],
        "aliases_from_firstlight_bridge": aliases_quoted,
        "checkpoints": pts,
        "sidecars": sidecars,
    }


def _run_pair_game(task: dict[str, Any]) -> dict[str, Any]:
    from royalegym.protocol import ShuffleMode

    blue_ckpt = str(task["blue_ckpt"])
    red_ckpt = str(task["red_ckpt"])
    blue_bias = float(task.get("blue_bias", 0.50))
    red_bias = float(task.get("red_bias", 0.50))
    seat_blue = int(task.get("seat", 0))
    seat_red = 1 - seat_blue
    boss_name = str(task["deck"])
    boss_spec: DeckSpec = LEAGUE4_BOSS_DECKS[boss_name]
    blue_deck = HOG26_HERO_IG if seat_blue == 0 else boss_spec
    red_deck = boss_spec if seat_blue == 0 else HOG26_HERO_IG
    decision_ms = int(task.get("decision_ms", 500))
    client = str(task.get("client", DEFAULT_CLIENT))
    max_steps = int(math.ceil(315_000 / decision_ms))

    env = make_league4_env(blue_deck, red_deck, client=client, command_delay_ticks=DEFAULT_COMMAND_DELAY_TICKS, decision_ms=decision_ms)
    if hasattr(env, "state_mutator") and env.state_mutator is not None and hasattr(env.state_mutator, "shuffle"):
        env.state_mutator.shuffle = ShuffleMode.NONE
    env.reset(seed=int(task["seed"]))

    b_blue = _get_bridge(blue_ckpt, blue_bias, seat_blue)
    b_red = _get_bridge(red_ckpt, red_bias, seat_red)

    el_sum_blue = el_sum_red = 0.0
    ticks_total = 0
    hp0_blue = hp0_red = None

    with contextlib.redirect_stdout(io.StringIO()):
        b_blue.reset()
        b_red.reset()
        for _ in range(max_steps):
            st = env.battle_state
            if hp0_blue is None:
                hp0_blue = _tower_hp_sum(st, seat_blue)
                hp0_red = _tower_hp_sum(st, seat_red)
            if st.game_over:
                break
            fr_b = state_to_frame(env, st, seat_blue)
            fr_r = state_to_frame(env, st, seat_red)
            if st.tick >= 120:
                ticks_total += 1
                el_sum_blue += float(st.players[seat_blue].elixir_milli) / 1000.0
                el_sum_red += float(st.players[seat_red].elixir_milli) / 1000.0
            pb = b_blue.step(fr_b)
            pr = b_red.step(fr_r)
            ab = _enc_action(env, pb, seat_blue)
            ar = _enc_action(env, pr, seat_red)
            if pb is not None:
                b_blue.sent(True)
            if pr is not None:
                b_red.sent(True)
            env.step({"blue": ab, "red": ar} if seat_blue == 0 else {"blue": ar, "red": ab})

        st = env.battle_state
        hp1_blue = _tower_hp_sum(st, seat_blue)
        hp1_red = _tower_hp_sum(st, seat_red)
        net_dmg_blue = ((hp0_red or 0) - hp1_red) - ((hp0_blue or 0) - hp1_blue)
        win_blue = 1 if (st.game_over and int(st.winner) == seat_blue) else 0
        win_red = 1 if (st.game_over and int(st.winner) == seat_red) else 0

    return {
        "tag": task["tag"],
        "deck": boss_name,
        "archetype": classify_archetype(boss_spec.cards),
        "seat": seat_blue,
        "seed": int(task["seed"]),
        "win_blue": win_blue,
        "win_red": win_red,
        "net_dmg_blue": int(net_dmg_blue),
        "net_dmg_red": int(-net_dmg_blue),
        "avg_el_blue": round(el_sum_blue / max(1, ticks_total), 3),
        "avg_el_red": round(el_sum_red / max(1, ticks_total), 3),
        "real_ot": int(st.tick) > 3620,
        "ticks": int(st.tick),
    }


def _summarize_blue(name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    w = sum(r["win_blue"] for r in rows)
    wr = w / max(1, n)
    by_arch: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_arch[r["archetype"]].append(r)
    arch_summary = {
        arch: {
            "n": len(rs),
            "wins": sum(r["win_blue"] for r in rs),
            "wr": round(sum(r["win_blue"] for r in rs) / max(1, len(rs)), 4),
        }
        for arch, rs in sorted(by_arch.items())
    }
    loss_vec = {a: arch_summary[a]["wr"] for a in LOSS_DRIVER_ARCHS if a in arch_summary}
    return {
        "red_candidate": name,
        "n_games": n,
        "wins": w,
        "losses": n - w,
        "wr": round(wr, 4),
        "abs_diff_vs_live_48_6": round(abs(wr - LIVE_TARGET_WR), 4),
        "gap_vs_live_pp": round((wr - LIVE_TARGET_WR) * 100.0, 2),
        "mean_net_dmg": round(sum(r["net_dmg_blue"] for r in rows) / max(1, n), 1),
        "avg_el": round(sum(r["avg_el_blue"] for r in rows) / max(1, n), 3),
        "ot_count": sum(1 for r in rows if r["real_ot"]),
        "by_archetype": arch_summary,
        "loss_driver_wr_vector": loss_vec,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--champ", default=DEFAULT_CHAMP)
    ap.add_argument("--seed-base", type=int, default=12000)
    ap.add_argument("--decision-ms", type=int, default=500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    catalog = _build_catalog()
    v80_abs = str(Path(V80_CKPT).resolve())
    candidates = [c for c in catalog["checkpoints"] if c["path"] != v80_abs]

    # Step 2: Strength sanity check against v80 (8 games each + 8 mirror games)
    screen_decks = list(LEAGUE4_BOSS_DECKS.keys())[:8]
    screen_tasks: list[dict[str, Any]] = []
    for c in candidates:
        cname = c["name"]
        for i, d in enumerate(screen_decks):
            screen_tasks.append({
                "tag": f"vs_v80::{cname}",
                "blue_ckpt": v80_abs,
                "red_ckpt": c["path"],
                "blue_bias": 0.50,
                "red_bias": 0.50,
                "seat": i % 2,
                "deck": d,
                "seed": int(args.seed_base) + i,
                "decision_ms": int(args.decision_ms),
            })
            screen_tasks.append({
                "tag": f"mirror::{cname}",
                "blue_ckpt": c["path"],
                "red_ckpt": c["path"],
                "blue_bias": 0.50,
                "red_bias": 0.50,
                "seat": i % 2,
                "deck": "hog_mirror",
                "seed": int(args.seed_base) + 100 + i,
                "decision_ms": int(args.decision_ms),
            })

    print(f"=== STEP 2: Screening {len(candidates)} candidates ({len(screen_tasks)} games) ===", flush=True)
    screen_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        for i, r in enumerate(ex.map(_run_pair_game, screen_tasks), 1):
            screen_rows[r["tag"]].append(r)
            if i % 16 == 0 or i == len(screen_tasks):
                print(f"  screen progress {i}/{len(screen_tasks)} ({time.monotonic() - t0:.1f}s)", flush=True)

    strength_results: list[dict[str, Any]] = []
    for c in candidates:
        cname = c["name"]
        vs_rs = screen_rows[f"vs_v80::{cname}"]
        mi_rs = screen_rows[f"mirror::{cname}"]
        w_red = sum(r["win_red"] for r in vs_rs)
        n_red = len(vs_rs)
        wr_red = w_red / max(1, n_red)
        rank = "stronger_than_v80" if wr_red > 0.55 else ("weaker_than_v80" if wr_red < 0.45 else "similar")
        strength_results.append({
            "name": cname,
            "path": c["path"],
            "family": c["family"],
            "n_games": n_red,
            "wins_red": w_red,
            "wr_red": round(wr_red, 4),
            "avg_el_red": round(sum(r["avg_el_red"] for r in vs_rs) / max(1, n_red), 3),
            "net_dmg_red": round(sum(r["net_dmg_red"] for r in vs_rs) / max(1, n_red), 1),
            "ranking": rank,
            "mirror_n": len(mi_rs),
            "mirror_blue_wins": sum(r["win_blue"] for r in mi_rs),
            "mirror_avg_el": round(sum(r["avg_el_blue"] for r in mi_rs) / max(1, len(mi_rs)), 3),
        })

    strength_results.sort(key=lambda x: (-x["wr_red"], -x["net_dmg_red"], x["name"]))
    top3 = strength_results[:3]
    for i, item in enumerate(top3):
        item["top3"] = True

    # Step 3: Re-evaluate stageC3_tight/upd_012.pt on 32 games against each top-3 candidate
    suite = build_suite(seed_base=int(args.seed_base), decision_ms=int(args.decision_ms))
    champ_abs = str(Path(args.champ).resolve())
    eval_tasks: list[dict[str, Any]] = []
    for cand in top3:
        for spec in suite:
            eval_tasks.append({
                "tag": f"champ::{cand['name']}",
                "blue_ckpt": champ_abs,
                "red_ckpt": cand["path"],
                "blue_bias": 0.50,
                "red_bias": float(spec["opp_bias"]),
                "seat": int(spec["seat"]),
                "deck": str(spec["deck"]),
                "seed": int(spec["seed"]),
                "decision_ms": int(args.decision_ms),
            })

    print(f"=== STEP 3: Evaluating stageC3 vs top-3 red seats ({len(eval_tasks)} games) ===", flush=True)
    eval_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        for i, r in enumerate(ex.map(_run_pair_game, eval_tasks), 1):
            eval_rows[r["tag"]].append(r)
            if i % 16 == 0 or i == len(eval_tasks):
                print(f"  eval progress {i}/{len(eval_tasks)} ({time.monotonic() - t0:.1f}s)", flush=True)

    cand_summaries = [_summarize_blue(cand["name"], eval_rows[f"champ::{cand['name']}"]) for cand in top3]

    # Step 4: Load Task 3 v80 baseline
    v80_baseline: dict[str, Any] = {
        "red_candidate": "v15-general-il100-kl5e-2-v80.pt (Task 3 baseline)",
        "wr": 0.625,
        "wins": 20,
        "n_games": 32,
        "abs_diff_vs_live_48_6": round(abs(0.625 - LIVE_TARGET_WR), 4),
        "gap_vs_live_pp": round((0.625 - LIVE_TARGET_WR) * 100.0, 2),
        "loss_driver_wr_vector": {},
    }
    if TASK3_JSON.exists():
        t3 = json.loads(TASK3_JSON.read_text(encoding="utf-8"))
        decks = t3.get("by_boss_deck", {}).get("decks", [])
        by_a: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for d in decks:
            by_a[d["archetype"]].append(d)
        v80_baseline["loss_driver_wr_vector"] = {
            a: round(sum(x["wins"] for x in by_a[a]) / max(1, sum(x["n_games"] for x in by_a[a])), 4)
            for a in LOSS_DRIVER_ARCHS if a in by_a
        }

    all_comp = [v80_baseline] + [
        {
            "red_candidate": s["red_candidate"],
            "sim_wr": s["wr"],
            "live_wr": LIVE_TARGET_WR,
            "gap_pp": s["gap_vs_live_pp"],
            "abs_diff": s["abs_diff_vs_live_48_6"],
            "loss_driver_wr_vector": s["loss_driver_wr_vector"],
        }
        for s in cand_summaries
    ]
    v80_baseline_row = {
        "red_candidate": v80_baseline["red_candidate"],
        "sim_wr": v80_baseline["wr"],
        "live_wr": LIVE_TARGET_WR,
        "gap_pp": v80_baseline["gap_vs_live_pp"],
        "abs_diff": v80_baseline["abs_diff_vs_live_48_6"],
        "loss_driver_wr_vector": v80_baseline["loss_driver_wr_vector"],
    }
    comparison_table = [v80_baseline_row] + all_comp[1:]

    strongest = strength_results[0]
    best_cal = min(comparison_table, key=lambda x: x["abs_diff"])
    in_band = 0.45 <= best_cal["sim_wr"] <= 0.52

    verdicts = {
        "strongest_red_seat": f"{strongest['name']} (wr_red={strongest['wr_red']*100:.1f}% vs v80, net_dmg_red={strongest['net_dmg_red']:+.1f})",
        "best_sim_to_live_calibration": f"{best_cal['red_candidate']} (sim_wr={best_cal['sim_wr']*100:.1f}% vs live 48.6%, gap={best_cal['gap_pp']:+.1f} pp)",
        "train_gate_recommendation": (
            f"Promote {best_cal['red_candidate']} as the new ship gate (lands stageC3 inside 45-52% matching live 48.6%)."
            if in_band
            else f"No existing FirstLight checkpoint calibrates stageC3 inside 45-52% (closest: {best_cal['red_candidate']} at {best_cal['sim_wr']*100:.1f}%); build specialist BC/self-play red-seat opponents."
        ),
    }

    report = {
        "checkpoint_catalog": catalog,
        "strength_vs_v80": strength_results,
        "stageC3_vs_candidates": cand_summaries,
        "baseline_comparison": comparison_table,
        "verdicts": verdicts,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path} in {time.monotonic() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
