"""League-4 multi-style paired simulator evaluator (reusable for any checkpoint).

Runs ``best_league2.pt`` (or any FirstLight checkpoint) inside
:func:`hog26.league4_sim.make_league4_env` with:
  * client="16.635" (matching live Null's Royale)
  * independent per-seat Evos + Heroes + ability buttons
  * all 8 real League-4 boss decks (including Graveyard & GoblinDrill)
  * active multi-style opponents (v80 @ 0.50 and v80 @ 0.80, NOT sleepy 0.35)

Usage::

    .venv/bin/python -m hog26.eval_league4 --out artifacts/league4_truth_test.json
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
from pathlib import Path
from typing import Any

from hog26.firstlight_bridge import FirstLightBridge
from hog26.fl_tournament import state_to_frame
from hog26.league4_sim import (
    DEFAULT_CLIENT,
    HOG26_HERO_IG,
    LEAGUE4_BOSS_DECKS,
    DeckSpec,
    make_league4_env,
)

REPO = Path(__file__).resolve().parent.parent
BEST_L2_CKPT = str(REPO / "artifacts/Everlight_stageB_curriculum/best_league2.pt")
V80_CKPT = str(REPO / "refs/FirstLight_CR_yes_delay/checkpoints/Everlight/v15-general-il100-kl5e-2-v80.pt")

_POOL: dict[tuple[str, float, float | None, float, int], tuple[FirstLightBridge, FirstLightBridge]] = {}


def _cleanup() -> None:
    for pair in _POOL.values():
        for b in pair:
            try:
                b.close()
            except Exception:
                pass
    _POOL.clear()


atexit.register(_cleanup)


def _get_pair(
    ckpt: str,
    gate_bias: float,
    ot_gate_bias: float | None,
    opp_bias: float,
    seat: int,
) -> tuple[FirstLightBridge, FirstLightBridge]:
    key = (ckpt, float(gate_bias), None if ot_gate_bias is None else float(ot_gate_bias), float(opp_bias), int(seat))
    if key not in _POOL:
        me = FirstLightBridge(
            ckpt, team=seat, gate_bias=float(gate_bias), ot_gate_bias=ot_gate_bias,
            anti_leak_ticks=40, bridge_defense_ticks=0, counter_efficiency=False,
        )
        opp = FirstLightBridge(
            V80_CKPT, team=1 - seat, gate_bias=float(opp_bias),
            anti_leak_ticks=40, bridge_defense_ticks=0, counter_efficiency=False,
        )
        _POOL[key] = (me, opp)
    return _POOL[key]


def _wilson(w: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = w / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / d
    return (round(100.0 * (c - h), 1), round(100.0 * (c + h), 1))


def _tower_hp_sum(st: Any, team: int) -> int:
    pls = getattr(st, "players", None) or []
    if 0 <= team < len(pls):
        thp = getattr(pls[team], "tower_hp", None)
        if isinstance(thp, dict):
            return sum(max(0, int(v or 0)) for v in thp.values())
        if isinstance(thp, (list, tuple)):
            return sum(max(0, int(v or 0)) for v in thp)
    total = 0
    for tw in getattr(st, "towers", []) or []:
        if int(getattr(tw, "team", -1)) == team:
            total += max(0, int(getattr(tw, "hp", 0) or 0))
    return total


def build_suite(seed_base: int = 9100, decks: list[str] | None = None, decision_ms: int = 500) -> list[dict[str, Any]]:
    """Balanced paired suite: each boss deck x 2 seats & 2 opponent styles (0.50 / 0.80)."""
    names = list(decks) if decks is not None else list(LEAGUE4_BOSS_DECKS.keys())
    specs: list[dict[str, Any]] = []
    for i, name in enumerate(names):
        specs.append({"deck": name, "seat": 0, "opp_bias": 0.50, "decision_ms": decision_ms, "seed": seed_base + i * 2})
        specs.append({"deck": name, "seat": 1, "opp_bias": 0.80, "decision_ms": decision_ms, "seed": seed_base + i * 2 + 1})
    return specs


def _enc_action(env: Any, play: Any, team_idx: int) -> int:
    if play is None:
        return 0
    button = getattr(play, "button", None)
    if button is not None and bool(getattr(env.action_parser, "ability_buttons", False)):
        return int(env.action_parser.n_tile_actions) + int(button)
    gx, gy = int(play.x) // 1000, int(play.y) // 1000
    if team_idx == 1:
        gx, gy = 17 - gx, 31 - gy
    return int(env.action_parser.encode(int(play.hand_slot), gx, gy))


def run_one(task: tuple[str, str, float, float | None, dict[str, Any], str]) -> dict[str, Any]:
    arm_name, ckpt, gate_bias, ot_gate_bias, spec, client = task
    seat = int(spec["seat"])
    opp_seat = 1 - seat
    opp_bias = float(spec["opp_bias"])
    boss_name = str(spec["deck"])
    boss_spec: DeckSpec = LEAGUE4_BOSS_DECKS[boss_name]

    blue = HOG26_HERO_IG if seat == 0 else boss_spec
    red = boss_spec if seat == 0 else HOG26_HERO_IG
    # Live-matched 500ms cadence (10 ticks/step): 2x faster AND matches ~46 plays/g.
    decision_ms = int(spec.get("decision_ms", 500))
    max_steps = int(math.ceil(315_000 / decision_ms))
    env = make_league4_env(blue, red, client=client, command_delay_ticks=20, decision_ms=decision_ms)
    env.reset(seed=int(spec["seed"]))
    me, opp = _get_pair(ckpt, gate_bias, ot_gate_bias, opp_bias, seat)

    t0 = time.monotonic()
    el_sum = ot_el_sum = 0.0
    ticks_total = ot_ticks = ticks_low3 = 0
    plays_me = 0
    hp0_me = hp0_opp = None

    with contextlib.redirect_stdout(io.StringIO()):
        me.reset()
        opp.reset()
        # Full 3:00 reg + 2:00 OT + 15s tiebreaker.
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
                if st.tick >= 3600 or bool(getattr(st, "overtime", False)):
                    ot_ticks += 1
                    ot_el_sum += el

            p_me = me.step(fr_me)
            p_opp = opp.step(fr_opp)
            a_me = _enc_action(env, p_me, seat)
            a_opp = _enc_action(env, p_opp, opp_seat)
            if p_me is not None:
                me.sent(True)
                plays_me += 1
            if p_opp is not None:
                opp.sent(True)
            env.step({"blue": a_me, "red": a_opp} if seat == 0 else {"blue": a_opp, "red": a_me})

        st = env.battle_state
        hp1_me = _tower_hp_sum(st, seat)
        hp1_opp = _tower_hp_sum(st, opp_seat)
        net_dmg = ((hp0_opp or 0) - hp1_opp) - ((hp0_me or 0) - hp1_me)
        win = 1 if (st.game_over and int(st.winner) == seat) else 0
        real_ot = int(st.tick) > 3620

    return {
        "arm": arm_name,
        "deck": boss_name,
        "seat": seat,
        "opp_bias": opp_bias,
        "seed": int(spec["seed"]),
        "win": win,
        "ticks": int(st.tick),
        "real_ot": real_ot,
        "plays": plays_me,
        "net_dmg": int(net_dmg),
        "el_sum": round(el_sum, 2),
        "ticks_total": ticks_total,
        "ticks_low3": ticks_low3,
        "ot_el_sum": round(ot_el_sum, 2),
        "ot_ticks": ot_ticks,
        "seconds": round(time.monotonic() - t0, 1),
    }


def summarize_arm(arm_name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    w = sum(r["win"] for r in rows)
    reg = [r for r in rows if not r["real_ot"]]
    ot = [r for r in rows if r["real_ot"]]
    tt = max(1, sum(r["ticks_total"] for r in rows))
    ot_tt = sum(r["ot_ticks"] for r in ot)
    by_deck = defaultdict(lambda: [0, 0])
    for r in rows:
        by_deck[r["deck"]][0] += r["win"]
        by_deck[r["deck"]][1] += 1
    return {
        "arm": arm_name,
        "games": n,
        "wins": w,
        "wr_pct": round(100.0 * w / max(1, n), 1),
        "ci95": list(_wilson(w, n)),
        "reg_wr_pct": round(100.0 * sum(r["win"] for r in reg) / max(1, len(reg)), 1) if reg else None,
        "reg_n": len(reg),
        "ot_wr_pct": round(100.0 * sum(r["win"] for r in ot) / max(1, len(ot)), 1) if ot else None,
        "ot_n": len(ot),
        "avg_el": round(sum(r["el_sum"] for r in rows) / tt, 2),
        "ot_avg_el": round(sum(r["ot_el_sum"] for r in ot) / ot_tt, 2) if ot_tt else None,
        "pct_lt_3el": round(100.0 * sum(r["ticks_low3"] for r in rows) / tt, 1),
        "net_dmg_per_g": round(sum(r["net_dmg"] for r in rows) / max(1, n), 0),
        "by_deck": {k: f"{v[0]}W-{v[1]-v[0]}L" for k, v in sorted(by_deck.items())},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=BEST_L2_CKPT)
    ap.add_argument("--client", default=DEFAULT_CLIENT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(REPO / "artifacts/league4_truth_test.json"))
    args = ap.parse_args(argv)

    arms = [
        ("bias_080", 0.80, None),
        ("bias_050", 0.50, None),
        ("bias_050_ot030", 0.50, 0.30),
    ]
    suite = build_suite()
    tasks = [
        (arm_name, args.ckpt, gb, ogb, spec, args.client)
        for arm_name, gb, ogb in arms
        for spec in suite
    ]
    print(f"Running League-4 truth test: {len(arms)} arms x {len(suite)} games = {len(tasks)} games (client={args.client}, workers={args.workers})", flush=True)
    t0 = time.monotonic()
    rows: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(run_one, tasks), 1):
            rows.append(r)
            if i % 8 == 0 or i == len(tasks):
                print(f"  progress {i}/{len(tasks)} ({time.monotonic() - t0:.1f}s) last={r['arm']} {r['deck']} w={r['win']} t={r['ticks']}", flush=True)

    summaries = {}
    print("\n=== LEAGUE-4 TRUTH TEST SUMMARY ===")
    for arm_name, _gb, _ogb in arms:
        s = summarize_arm(arm_name, [r for r in rows if r["arm"] == arm_name])
        summaries[arm_name] = s
        print(
            f"  {arm_name:16s}: {s['wins']:2d}W-{s['games']-s['wins']:2d}L = {s['wr_pct']:5.1f}% "
            f"CI{s['ci95']}  reg={s['reg_wr_pct']}%({s['reg_n']})  ot={s['ot_wr_pct']}%({s['ot_n']})  "
            f"avgEl={s['avg_el']}  otEl={s['ot_avg_el']}  <3el={s['pct_lt_3el']}%  net={s['net_dmg_per_g']:+.0f}"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"client": args.client, "summaries": summaries, "rows": rows}, indent=2) + "\n")
    print(f"\nSaved {out_path} in {time.monotonic() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
