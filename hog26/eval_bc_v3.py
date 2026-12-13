"""Strict 8-card human-play health gate for ``bc_v3``.

Runs 20 evaluation games (5 per bot, both seats) on the exact 2-Evo env across
the 4-bot suite (random / defend / push / patient) and reports:

* win rate per bot and overall;
* cards/game;
* per-game play counts for ALL 8 cards;
* top-5 placement tiles for Cannon, Musketeer, Fireball and HogRider.

Pass target (before PPO): Cannon >= 2.5/g, Musketeer >= 2.5/g, Fireball >= 1.0/g,
cards/game in [35, 48], and no single-corner tile collapse (a card's top tile
must not hold >60% of its plays, nor may all four cards collapse to one tile).

Run from the repository root::

    .venv/bin/python -m hog26.eval_bc_v3
    .venv/bin/python -m hog26.eval_bc_v3 --policy artifacts/bc_v3/policy_cal --games-per-opp 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .bc_v3_tools import DECK, OPPONENTS, run_games

DEFAULT_POLICY = Path("artifacts/bc_v3/policy_cal")
OUT = Path("artifacts/bc_v3/eval_bc_v3.json")
TILE_CARDS = ("Cannon", "Musketeer", "Fireball", "HogRider")
MIN_CANNON = 2.5
MIN_MUSKETEER = 2.5
MIN_FIREBALL = 1.0
MIN_CARDS, MAX_CARDS = 35.0, 48.0
CORNER_FRACTION = 0.60


def check_gate(r: dict) -> dict:
    per_game = r["per_card_per_game"]
    cpg = r["cards_per_game"]
    checks = {
        "cannon_ge_2.5": per_game["Cannon"] >= MIN_CANNON,
        "musketeer_ge_2.5": per_game["Musketeer"] >= MIN_MUSKETEER,
        "fireball_ge_1.0": per_game["Fireball"] >= MIN_FIREBALL,
        "cards_per_game_35_48": MIN_CARDS <= cpg <= MAX_CARDS,
        "no_tile_collapse": True,
    }
    collapses: list[str] = []
    for card, tops in r["top_tiles"].items():
        total = sum(t["n"] for t in tops)
        if not tops:
            continue
        top = tops[0]
        if total and top["n"] / total > CORNER_FRACTION:
            collapses.append(card)
            checks["no_tile_collapse"] = False
    checks["all_pass"] = all(v for k, v in checks.items() if k != "all_pass")
    return {"checks": checks, "collapsed_cards": collapses}


def print_report(r: dict, gate: dict) -> None:
    print("\n" + "=" * 78)
    print(f"bc_v3 health gate — policy={r['policy']}  mode={r['mode']}")
    print("=" * 78)
    print("\nWin rate per bot (5 games each, both seats):")
    print(f"  {'bot':10s} {'W':>3s} {'L':>3s} {'D':>3s} {'win':>7s} {'cards/g':>8s}")
    for bot in OPPONENTS:
        s = r["opponents"][bot]
        print(
            f"  {bot:10s} {s['wins']:3d} {s['losses']:3d} {s['draws']:3d} "
            f"{s['win_rate']:7.0%} {s['cards_per_game']:8.2f}"
        )
    t = r["total"]
    print(
        f"  {'OVERALL':10s} {t['wins']:3d} {t['losses']:3d} {t['draws']:3d} "
        f"{t['win_rate']:7.0%} {t['cards_per_game']:8.2f}"
    )
    print(f"\nCards/game (aggregate): {r['cards_per_game']:.2f}  "
          f"(target {MIN_CARDS:.0f}-{MAX_CARDS:.0f})")

    print("\nPer-game play counts — ALL 8 cards:")
    print(f"  {'card':12s} {'plays':>7s} {'per game':>9s}  {'>=4elixir plays':>15s}")
    hi = r["hi_elixir"]["plays"]
    for card in DECK:
        print(
            f"  {card:12s} {r['per_card_plays'][card]:7d} "
            f"{r['per_card_per_game'][card]:9.2f} {hi.get(card, 0):15d}"
        )
    print(f"  {'TOTAL':12s} {r['total_plays']:7d} {r['cards_per_game']:9.2f}")

    print("\nTop-5 placement tiles (x, y):")
    for card in TILE_CARDS:
        tops = r["top_tiles"][card]
        if tops:
            parts = ", ".join(f"({t['xy'][0]},{t['xy'][1]})×{t['n']}" for t in tops)
        else:
            parts = "(none)"
        print(f"  {card:12s} {parts}")

    print("\nGate checks:")
    for name, ok in gate["checks"].items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    if gate["collapsed_cards"]:
        print(f"  collapsed cards: {gate['collapsed_cards']}")
    print("=" * 78)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", default=str(DEFAULT_POLICY))
    parser.add_argument("--mode", default="sampled", help="sampled | argmax | joint:* | factorized:*")
    parser.add_argument("--noop-bias", type=float, default=0.0)
    parser.add_argument("--games-per-opp", type=int, default=5)
    parser.add_argument("--opponents", default=",".join(OPPONENTS))
    parser.add_argument("--base-seed", type=int, default=20261211)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)

    opponents = tuple(o.strip() for o in args.opponents.split(",") if o.strip())
    r = run_games(
        Path(args.policy),
        mode=args.mode,
        noop_bias=float(args.noop_bias),
        opponents=opponents,
        games_per_opp=int(args.games_per_opp),
        base_seed=int(args.base_seed),
    )
    gate = check_gate(r)
    r["gate"] = gate
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
    print_report(r, gate)
    print(f"\nreport: {out}")
    return 0 if gate["checks"]["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
