"""Task 14: Validate card-agnostic Hero Ice Golem ability wiring in sim.

Read-only on all checkpoints. Evaluates upd_008 at the honest gate
(v80 + MatchSetup.elixir_milli=[6000, 7000]) with:
  - Arm 1 (auto): enable_hero_abilities=True, native brain emits + auto fallback
    (>=3 enemies within 4.5 tiles of alive Hero Ice Golem, elixir >= 2.0, cd >= 22s).
  - Arm 2 (brain): enable_hero_abilities=True, native model activate_ability only.

Usage:
    # 1-game smoke test
    .venv/bin/python -m hog26.validate_hero_ability --smoke

    # Full 2-arm x 32-game eval
    .venv/bin/python -m hog26.validate_hero_ability --workers 6
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import io
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from hog26.diag_matchup_profile import classify_archetype
from hog26.diag_red_handicap import LOSS_DRIVER_ARCHS, _make_handicap_mutator, _wilson90
from hog26.eval_league4 import V80_CKPT, _enc_action, _tower_hp_sum, build_suite
from hog26.firstlight_bridge import FirstLightBridge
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
UPD008_CKPT = str(ROOT / "artifacts" / "Everlight_stageF2_v80e1" / "upd_008.pt")
DEFAULT_OUT = ROOT / "artifacts" / "hero_ability_validation" / "report.json"

BASELINE_UPD008 = {
    "arm": "baseline_no_ability_task12",
    "n_games": 32,
    "wins": 20,
    "losses": 12,
    "wr": 0.625,
    "ci90": [0.4797, 0.7508],
    "avg_el": 5.903,
    "lt3_el_frac": 0.113,
    "net_dmg": 248.5,
    "n_activate_ability_emissions": 0,
    "loss_driver_wr_vector": {"Goblin Drill": 0.75, "Graveyard": 0.0, "Log Bait": 0.50, "Sparky": 0.25},
}


def _auto_should_fire_ig(fr: Any, seat: int, last_fire_tick: int) -> bool:
    tick = int(fr.tick)
    if tick - last_fire_tick < 22_000 // 50:
        return False
    el = float(fr.players[seat].elixir_milli) / 1000.0
    if el < 2.0:
        return False
    hero_pos = None
    enemies: list[tuple[int, int]] = []
    for u in getattr(fr, "units", ()):
        ut = int(getattr(u, "team", -1))
        name = str(getattr(u, "name", "") or "")
        hp = int(getattr(u, "hp", 1) or 0)
        if hp <= 0:
            continue
        ux, uy = int(getattr(u, "x", 0)), int(getattr(u, "y", 0))
        if ut == seat and ("IceGolemite" in name):
            hero_pos = (ux, uy)
        elif ut == 1 - seat and "Tower" not in name:
            enemies.append((ux, uy))
    if hero_pos is None:
        return False
    near = sum(1 for (ex, ey) in enemies if math.hypot(ex - hero_pos[0], ey - hero_pos[1]) <= 4500)
    return near >= 3


def _run_game(task: dict[str, Any]) -> dict[str, Any]:
    mode = str(task["mode"])  # "auto" or "brain"
    seat = int(task["seat"])
    opp_seat = 1 - seat
    opp_bias = float(task["opp_bias"])
    boss_name = str(task["deck"])
    boss_spec: DeckSpec = LEAGUE4_BOSS_DECKS[boss_name]
    blue_deck = HOG26_HERO_IG if seat == 0 else boss_spec
    red_deck = boss_spec if seat == 0 else HOG26_HERO_IG
    decision_ms = int(task["decision_ms"])
    max_steps = int(math.ceil(315_000 / decision_ms))

    env = make_league4_env(blue_deck, red_deck, client=DEFAULT_CLIENT, command_delay_ticks=DEFAULT_COMMAND_DELAY_TICKS, decision_ms=decision_ms)
    env.state_mutator = _make_handicap_mutator(env.state_mutator, opp_seat, "start_elixir", 1.0)
    env.reset(seed=int(task["seed"]))

    me = FirstLightBridge(
        UPD008_CKPT, team=seat, gate_bias=0.50,
        enable_hero_abilities=True, anti_leak_ticks=40,
        bridge_defense_ticks=0, counter_efficiency=False,
    )
    opp = FirstLightBridge(
        V80_CKPT, team=opp_seat, gate_bias=opp_bias,
        anti_leak_ticks=40, bridge_defense_ticks=0, counter_efficiency=False,
    )

    el_sum = 0.0
    ticks_total = ticks_low3 = 0
    brain_emits = auto_fires = 0
    last_fire_tick = -9999
    hp0_me = hp0_opp = None

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            me.reset()
            opp.reset()
            for _ in range(max_steps):
                st = env.battle_state
                if hp0_me is None:
                    hp0_me = _tower_hp_sum(st, seat)
                    hp0_opp = _tower_hp_sum(st, opp_seat)
                if st.game_over:
                    break
                fr_me = state_to_frame(env, st, seat)
                fr_opp = state_to_frame(env, st, opp_seat)
                if st.tick >= 120:
                    el = float(st.players[seat].elixir_milli) / 1000.0
                    ticks_total += 1
                    el_sum += el
                    if el < 3.0:
                        ticks_low3 += 1

                pm = me.step(fr_me)
                emits = me.consume_ability_emits()
                po = opp.step(fr_opp)

                am = _enc_action(env, pm, seat)
                if emits:
                    brain_emits += len(emits)
                    if bool(getattr(env.action_parser, "ability_buttons", False)):
                        am = int(env.action_parser.n_tile_actions)
                        last_fire_tick = int(st.tick)
                elif mode == "auto" and _auto_should_fire_ig(fr_me, seat, last_fire_tick):
                    auto_fires += 1
                    if bool(getattr(env.action_parser, "ability_buttons", False)):
                        am = int(env.action_parser.n_tile_actions)
                        last_fire_tick = int(st.tick)

                ao = _enc_action(env, po, opp_seat)
                if pm is not None:
                    me.sent(True)
                if po is not None:
                    opp.sent(True)
                env.step({"blue": am, "red": ao} if seat == 0 else {"blue": ao, "red": am})

            st = env.battle_state
            net_dmg = ((hp0_opp or 0) - _tower_hp_sum(st, opp_seat)) - ((hp0_me or 0) - _tower_hp_sum(st, seat))
            win = 1 if (st.game_over and int(st.winner) == seat) else 0
    finally:
        me.close()
        opp.close()

    return {
        "mode": mode,
        "deck": boss_name,
        "archetype": classify_archetype(boss_spec.cards),
        "win": win,
        "net_dmg": int(net_dmg),
        "el_sum": el_sum,
        "ticks_total": ticks_total,
        "ticks_low3": ticks_low3,
        "brain_emits": brain_emits,
        "auto_fires": auto_fires,
        "total_emits": brain_emits + auto_fires,
    }


def _summarize(name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    w = sum(r["win"] for r in rows)
    wr = w / max(1, n)
    tot_t = max(1, sum(r["ticks_total"] for r in rows))
    by_a: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_a[r["archetype"]].append(r)
    loss_vec = {a: round(sum(x["win"] for x in by_a[a]) / max(1, len(by_a[a])), 4) for a in LOSS_DRIVER_ARCHS if a in by_a}
    return {
        "arm": name,
        "n_games": n,
        "wins": w,
        "losses": n - w,
        "wr": round(wr, 4),
        "ci90": list(_wilson90(w, n)),
        "avg_el": round(sum(r["el_sum"] for r in rows) / tot_t, 3),
        "lt3_el_frac": round(sum(r["ticks_low3"] for r in rows) / tot_t, 4),
        "net_dmg": round(sum(r["net_dmg"] for r in rows) / max(1, n), 1),
        "n_brain_emits": sum(r["brain_emits"] for r in rows),
        "n_auto_fires": sum(r["auto_fires"] for r in rows),
        "n_activate_ability_emissions": sum(r["total_emits"] for r in rows),
        "loss_driver_wr_vector": loss_vec,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed-base", type=int, default=12000)
    ap.add_argument("--decision-ms", type=int, default=500)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    if args.smoke:
        r = _run_game({"mode": "auto", "seat": 0, "opp_bias": 0.50, "deck": "l4_bowler_gs_ram", "seed": int(args.seed_base), "decision_ms": int(args.decision_ms)})
        print(f"SMOKE: win={r['win']} net_dmg={r['net_dmg']} brain_emits={r['brain_emits']} auto_fires={r['auto_fires']} total={r['total_emits']}")
        return 0

    # Smoke check first inside full run too.
    smoke_r = _run_game({"mode": "auto", "seat": 0, "opp_bias": 0.50, "deck": "l4_bowler_gs_ram", "seed": int(args.seed_base), "decision_ms": int(args.decision_ms)})
    print(f"[hero_val] smoke: brain_emits={smoke_r['brain_emits']} auto_fires={smoke_r['auto_fires']} total={smoke_r['total_emits']}", flush=True)

    suite = build_suite(seed_base=int(args.seed_base), decision_ms=int(args.decision_ms))
    arms_out: dict[str, dict[str, Any]] = {}
    for mode in ("auto", "brain"):
        print(f"[hero_val] arm={mode} ({len(suite)} games, {args.workers} workers)...", flush=True)
        tasks = [{"mode": mode, "seat": int(s["seat"]), "opp_bias": float(s["opp_bias"]), "deck": str(s["deck"]), "seed": int(s["seed"]), "decision_ms": int(args.decision_ms)} for s in suite]
        t_a = time.monotonic()
        rows = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
            for i, r in enumerate(ex.map(_run_game, tasks), 1):
                rows.append(r)
                if i % 8 == 0 or i == len(tasks):
                    print(f"  {mode} progress {i}/{len(tasks)} ({time.monotonic() - t_a:.1f}s)", flush=True)
        arms_out[mode] = _summarize(f"arm_{mode}", rows)

    best_mode = max(arms_out, key=lambda m: (arms_out[m]["wr"], arms_out[m]["net_dmg"]))
    best = arms_out[best_mode]
    improves = bool(
        best["wr"] >= 0.655
        or (abs(best["wr"] - 0.625) <= 0.02 and (best["net_dmg"] - 248.5) >= 500.0)
    )
    report = {
        "smoke_test": smoke_r,
        "arms": arms_out,
        "baseline": BASELINE_UPD008,
        "verdicts": {
            "smoke_test_emissions": smoke_r["total_emits"],
            "arm1_auto_wr": f"{arms_out['auto']['wr']*100:.1f}% ({arms_out['auto']['wins']}W-{arms_out['auto']['losses']}L, emits={arms_out['auto']['n_activate_ability_emissions']})",
            "arm2_brain_wr": f"{arms_out['brain']['wr']*100:.1f}% ({arms_out['brain']['wins']}W-{arms_out['brain']['losses']}L, emits={arms_out['brain']['n_activate_ability_emissions']})",
            "baseline_wr": "62.5% (20W-12L, net=+248.5)",
            "best_arm": best_mode,
            "hero_ability_improves_sim": improves,
            "recommended_next": "live_validate_hero_ability" if improves else "revert_bridge_and_investigate_hog_cycle",
        },
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path} in {time.monotonic() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
