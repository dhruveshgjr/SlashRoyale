"""Task 3: Sim opponent audit + per-boss-deck breakdown + live opponent profile.

Read-only. No training, no checkpoint changes, no edits to existing files.

Usage:
    .venv/bin/python -m hog26.diag_matchup_profile --workers 4
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from hog26.diag_transfer_l4 import (
    DEFAULT_BEST_L2_SESSIONS,
    DEFAULT_CKPT,
    DEFAULT_STAGE_C3_SESSIONS,
    _bucket_name,
    _card_key,
    _decode_frame_msgpack,
    _infer_our_team,
    _load_index_map,
    _player_by_team,
)
from hog26.eval_league4 import V80_CKPT, build_suite, run_one
from hog26.league4_sim import DEFAULT_CLIENT, LEAGUE4_BOSS_DECKS

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "artifacts" / "diag_transfer_l4" / "matchup_profile.json"

ALL_SESSIONS = tuple(DEFAULT_BEST_L2_SESSIONS + DEFAULT_STAGE_C3_SESSIONS)
STAGE_C3_SESSIONS = tuple(DEFAULT_STAGE_C3_SESSIONS)


def classify_archetype(deck: list[str] | tuple[str, ...] | set[str]) -> str:
    """Rule-based Clash Royale archetype classifier using engine card names."""
    s = {str(c).strip() for c in deck}
    if "Graveyard" in s:
        return "Graveyard"
    if "GoblinDrill" in s:
        return "Goblin Drill"
    if "XBow" in s or "Mortar" in s:
        return "Siege (X-Bow/Mortar)"
    if "LavaHound" in s:
        return "Lava Hound"
    if "Golem" in s:
        return "Golem"
    if "ElixirGolem" in s:
        return "Elixir Golem"
    if "RoyalGiant" in s:
        return "Royal Giant"
    if "ZapMachine" in s or "Sparky" in s:
        return "Sparky"
    if "HogRider" in s:
        return "Hog Cycle"
    if "GoblinBarrel" in s:
        return "Log Bait"
    if "Balloon" in s:
        return "LumberLoon / Balloon"
    if "BattleRam" in s or "RamRider" in s or "Pekka" in s:
        return "Bridge Spam / Pekka"
    if "Giant" in s or "GoblinGiant" in s or "ElectroGiant" in s:
        return "Giant Beatdown"
    if "RoyalHogs" in s:
        return "Royal Hogs"
    if "MegaKnight" in s:
        return "Mega Knight"
    if "Miner" in s:
        return "Miner Control"
    return "Other / Off-Meta"


def _deck_key(deck: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    return tuple(sorted(str(c).strip() for c in deck if str(c).strip()))


def _opponent_policy_audit() -> dict[str, Any]:
    return {
        "red_seat_driver": "FirstLightBridge (hog26/eval_league4.py:_get_pair lines 72-75)",
        "policy_type": "trained_checkpoint (NOT random, NOT heuristic, NOT self-play copy of blue)",
        "checkpoint_path": V80_CKPT,
        "checkpoint_name": "v15-general-il100-kl5e-2-v80.pt (FirstLight_CR Everlight V4 general pretrained checkpoint)",
        "gate_bias_schedule": "Alternates gate_bias=0.50 (blue seat 0) and gate_bias=0.80 (blue seat 1) per eval_league4.build_suite",
        "bridge_kwargs": {
            "anti_leak_ticks": 40,
            "bridge_defense_ticks": 0,
            "counter_efficiency": False,
            "sample": False,
        },
        "eval_source": "hog26/eval_league4.py lines 41, 72-75, 105-112, 142 (wrapped by hog26/eval_single_l4.py)",
        "notes": "Red seat is always frozen v80 general policy across all 16 boss decks — it is NOT a specialist trained on Graveyard, GoblinDrill, Bowler-Ram, or Sparky.",
    }


def _collect_live_games_and_h3_corrected(
    matches_root: Path,
    sessions: tuple[str, ...],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    games: list[dict[str, Any]] = []
    # H3-corrected per-decision counters (using frame msgpack elixir_milli / 1000.0 at play.tick)
    c3_total = c3_acts = c3_lt3_total = c3_lt3_acts = 0
    all_total = all_acts = all_lt3_total = all_lt3_acts = 0
    n_el_replaced = 0

    for sname in sessions:
        sdir = matches_root / sname
        idx_map = _load_index_map(sdir)
        for mf in sorted((sdir / "matches").glob("*.jsonl")):
            if mf.name.endswith(".partial.jsonl"):
                continue
            mid = mf.stem
            meta = idx_map.get(mid, {})
            outcome = str(meta.get("outcome") or "unknown")
            our_team: int | None = int(meta["our_team"]) if meta.get("our_team") is not None else None

            frame_el_by_tick: dict[int, float] = {}
            frames: list[tuple[int, str]] = []
            plays: dict[int, dict[str, Any]] = {}
            results: dict[int, dict[str, Any]] = {}
            opp_deck: list[str] = []

            with mf.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    kind = obj.get("kind")
                    if kind == "frame":
                        t = int(obj.get("tick", 0))
                        b64 = obj.get("msgpack_b64")
                        if isinstance(b64, str):
                            if t >= 120:
                                frames.append((t, b64))
                            if not opp_deck or t >= 120:
                                fr = _decode_frame_msgpack(b64)
                                if fr:
                                    pls = fr.get("players") or []
                                    if our_team is None and pls:
                                        our_team = _infer_our_team(pls)
                                    team = our_team or 0
                                    me_p = _player_by_team(pls, team)
                                    opp_p = _player_by_team(pls, 1 - team)
                                    frame_el_by_tick[t] = float(me_p.get("elixir_milli", 0)) / 1000.0
                                    if not opp_deck and opp_p.get("deck"):
                                        opp_deck = [str(c) for c in opp_p["deck"]]
                    elif kind == "play":
                        pid = int(obj.get("id", -1))
                        if pid >= 0:
                            plays[pid] = obj
                    elif kind == "play_result":
                        pid = int(obj.get("id", -1))
                        if pid >= 0:
                            results[pid] = obj

            if opp_deck and outcome in ("win", "loss"):
                games.append({
                    "session": sname,
                    "match_id": mid,
                    "outcome": outcome,
                    "win": 1 if outcome == "win" else 0,
                    "opp_deck": sorted(opp_deck),
                    "opp_deck_key": _deck_key(opp_deck),
                    "archetype": classify_archetype(opp_deck),
                })

            # H3-corrected act rates using msgpack frame elixir at play.tick
            fticks = sorted(frame_el_by_tick)
            act_ticks: set[int] = set()
            for pid, p in plays.items():
                res = results.get(pid)
                if not res or not bool(res.get("ok", False)):
                    continue
                t = int(p.get("tick", 0))
                act_ticks.add(t)
                if fticks:
                    best_t = min(fticks, key=lambda ft: abs(ft - t))
                    el = frame_el_by_tick[best_t]
                    n_el_replaced += 1
                else:
                    ctx = p.get("context") or {}
                    pls = ctx.get("players") or []
                    el = float(_player_by_team(pls, our_team or 0).get("elixir", 0.0))
                all_total += 1
                all_acts += 1
                if el < 3.0:
                    all_lt3_total += 1
                    all_lt3_acts += 1
                if sname in STAGE_C3_SESSIONS:
                    c3_total += 1
                    c3_acts += 1
                    if el < 3.0:
                        c3_lt3_total += 1
                        c3_lt3_acts += 1

            for t, _b64 in frames:
                if any(abs(t - at) <= 5 for at in act_ticks):
                    continue
                el = frame_el_by_tick.get(t, 0.0)
                all_total += 1
                if el < 3.0:
                    all_lt3_total += 1
                if sname in STAGE_C3_SESSIONS:
                    c3_total += 1
                    if el < 3.0:
                        c3_lt3_total += 1

    h3_corrected = {
        "n_play_elixirs_replaced_from_frame": n_el_replaced,
        "all_live": {
            "n_decisions": all_total,
            "n_acts": all_acts,
            "overall_act_rate": round(all_acts / max(1, all_total), 4),
            "lt3_n_decisions": all_lt3_total,
            "lt3_n_acts": all_lt3_acts,
            "lt3_act_rate": round(all_lt3_acts / max(1, all_lt3_total), 4),
        },
        "stageC3_only": {
            "n_decisions": c3_total,
            "n_acts": c3_acts,
            "overall_act_rate": round(c3_acts / max(1, c3_total), 4),
            "lt3_n_decisions": c3_lt3_total,
            "lt3_n_acts": c3_lt3_acts,
            "lt3_act_rate": round(c3_lt3_acts / max(1, c3_lt3_total), 4),
        },
    }
    return games, h3_corrected


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--gate-bias", type=float, default=0.50)
    ap.add_argument("--client", default=DEFAULT_CLIENT)
    ap.add_argument("--seed-base", type=int, default=12000)
    ap.add_argument("--decision-ms", type=int, default=500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    matches_root = ROOT / "artifacts" / "matches"

    # 1. Opponent policy audit
    opp_policy = _opponent_policy_audit()

    # 2. Live opponent deck profile + H3-corrected live act rates
    live_games, h3_corrected = _collect_live_games_and_h3_corrected(matches_root, ALL_SESSIONS)
    boss_keys = {_deck_key(spec.cards): name for name, spec in LEAGUE4_BOSS_DECKS.items()}
    boss_archetypes = {classify_archetype(spec.cards) for spec in LEAGUE4_BOSS_DECKS.values()}

    deck_games: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    arch_games: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for g in live_games:
        deck_games[g["opp_deck_key"]].append(g)
        arch_games[g["archetype"]].append(g)

    top10 = []
    for dk, gs in sorted(deck_games.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:10]:
        w = sum(g["win"] for g in gs)
        n = len(gs)
        top10.append({
            "deck": list(dk),
            "archetype": gs[0]["archetype"],
            "n_games": n,
            "wins": w,
            "losses": n - w,
            "wr": round(w / max(1, n), 4),
            "in_boss_decks": dk in boss_keys,
            "boss_deck_name": boss_keys.get(dk, ""),
        })

    exact_matches = [g for g in live_games if g["opp_deck_key"] in boss_keys]
    arch_rows = []
    for arch, gs in sorted(arch_games.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        w = sum(g["win"] for g in gs)
        n = len(gs)
        arch_rows.append({
            "archetype": arch,
            "n_games": n,
            "wins": w,
            "losses": n - w,
            "wr": round(w / max(1, n), 4),
            "in_boss_archetypes": arch in boss_archetypes,
        })
    loss_drivers = [r["archetype"] for r in arch_rows if r["wr"] < 0.40]

    # Overlap analysis
    intersection_decks = sorted(set(deck_games) & set(boss_keys))
    boss_arch_games = [g for g in live_games if g["archetype"] in boss_archetypes]
    off_arch_games = [g for g in live_games if g["archetype"] not in boss_archetypes]
    wr_boss_arch = sum(g["win"] for g in boss_arch_games) / max(1, len(boss_arch_games))
    wr_off_arch = sum(g["win"] for g in off_arch_games) / max(1, len(off_arch_games))

    # 3. Per-boss-deck sim breakdown (32 games via eval_league4.run_one / build_suite)
    suite = build_suite(seed_base=int(args.seed_base), decision_ms=int(args.decision_ms))
    ckpt_abs = str(Path(args.ckpt).resolve())
    tasks = [("stageC3_upd12", ckpt_abs, float(args.gate_bias), None, spec, args.client) for spec in suite]
    sim_rows: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        for i, r in enumerate(ex.map(run_one, tasks), 1):
            sim_rows.append(r)
            if i % 8 == 0 or i == len(tasks):
                print(f"  sim progress {i}/{len(tasks)} ({time.monotonic() - t0:.1f}s) last={r['deck']} w={r['win']}", flush=True)

    by_deck: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sim_rows:
        by_deck[r["deck"]].append(r)

    boss_rows = []
    for dname, spec in LEAGUE4_BOSS_DECKS.items():
        rs = by_deck.get(dname, [])
        n = len(rs)
        w = sum(r["win"] for r in rs)
        net_dmg = sum(r["net_dmg"] for r in rs) / max(1, n)
        avg_el = sum(r["el_sum"] for r in rs) / max(1, sum(r["ticks_total"] for r in rs))
        ot_n = sum(1 for r in rs if r["real_ot"])
        boss_rows.append({
            "deck_name": dname,
            "archetype": classify_archetype(spec.cards),
            "n_games": n,
            "wins": w,
            "losses": n - w,
            "wr": round(w / max(1, n), 4),
            "net_dmg_per_game": round(net_dmg, 1),
            "avg_el": round(avg_el, 3),
            "ot_played": ot_n,
            "top_card_played": "unavailable (eval_league4.run_one does not log per-card counts)",
            "top_card_lost_to": "unavailable (eval_league4.run_one does not log per-card counts)",
        })

    wrs = [r["wr"] for r in boss_rows]
    hard_counters = sum(1 for v in wrs if v <= 0.25)
    easy_wins = sum(1 for v in wrs if v >= 0.75)
    dist_verdict = "bimodal" if (hard_counters + easy_wins) >= len(boss_rows) * 0.6 else "uniform"

    report = {
        "opponent_policy": opp_policy,
        "by_boss_deck": {
            "overall_wins": sum(r["win"] for r in sim_rows),
            "overall_games": len(sim_rows),
            "overall_wr": round(sum(r["win"] for r in sim_rows) / max(1, len(sim_rows)), 4),
            "distribution": {
                "min": min(wrs),
                "max": max(wrs),
                "mean": round(statistics.mean(wrs), 4),
                "median": round(statistics.median(wrs), 4),
                "count_wr_le_25": hard_counters,
                "count_wr_ge_75": easy_wins,
                "verdict": dist_verdict,
            },
            "decks": boss_rows,
        },
        "live_opponent_profile": {
            "total_games": len(live_games),
            "total_distinct_decks": len(deck_games),
            "exact_boss_deck_match_count": len(exact_matches),
            "exact_boss_deck_match_frac": round(len(exact_matches) / max(1, len(live_games)), 4),
            "top_10_decks": top10,
            "by_archetype": arch_rows,
            "loss_drivers_lt_40": loss_drivers,
        },
        "overlap": {
            "intersection_exact_decks_count": len(intersection_decks),
            "intersection_exact_decks": [list(d) for d in intersection_decks],
            "boss_archetypes": sorted(boss_archetypes),
            "n_live_vs_boss_archetype": len(boss_arch_games),
            "n_live_vs_off_archetype": len(off_arch_games),
            "frac_vs_boss_archetype": round(len(boss_arch_games) / max(1, len(live_games)), 4),
            "frac_vs_off_archetype": round(len(off_arch_games) / max(1, len(live_games)), 4),
            "wr_vs_boss_archetype_live": round(wr_boss_arch, 4),
            "wr_vs_off_archetype_live": round(wr_off_arch, 4),
        },
        "h3_corrected_live": h3_corrected,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path} in {time.monotonic() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
