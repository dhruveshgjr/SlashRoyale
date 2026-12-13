"""Fast diagnostic: is ``bc_v2`` (the pre-PPO human clone) healthy?

Runs 20 eval battles per decoder (``sampled`` + ``sharp_tau025``), 5 per scripted
opponent, and reports:

* per-card play counts for all 8 deck cards;
* the top-5 placement tiles for Cannon, Musketeer, and Fireball.

This answers the Path A / Path B question: if ``bc_v2`` itself plays Cannon/Fireball
at a healthy rate, the zero-Cannon/Fireball collapse is a PPO artifact (Path A: restart
Stage 3 from ``bc_v2``). If ``bc_v2`` is already missing them, the BC dataset/training is
the culprit (Path B: fix BC first).

Run from the repository root::

    .venv/bin/python -m hog26.diag_bc_v2
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from royalegym import play_battle
from royalegym.action import NOOP
from royalegym.protocol import CardInfo

from .eval_ppo_v2 import OPPONENTS, build_eval_env, make_eval_bot

BOT_DIR = Path("artifacts/bc_v2/policy")
OUT = Path("artifacts/bc_v2/diag_bc_v2.json")
GAMES_PER_OPP = 5
BASE_SEED = 20261211
NX = 18
BLUE, RED, DRAW = 0, 1, 2
DECK = ("HogRider", "Musketeer", "IceGolemite", "Cannon", "Fireball", "Log", "Skeletons", "IceSpirits")
MODES = {"sampled": "sampled", "sharp_tau025": "sharp:threshold_0.25:argmax"}


class TileTracker:
    """Wraps an eval bot; records per-card play counts and placement tiles."""

    def __init__(self, inner, cards: list[CardInfo]) -> None:
        self.inner = inner
        self.cards = cards
        self.plays: Counter[str] = Counter()
        self.tiles: dict[str, Counter] = defaultdict(Counter)
        self.decisions = 0

    def __call__(self, obs) -> int:
        action = self.inner(obs)
        self.decisions += 1
        if action != NOOP:
            vec = obs["vector"]
            slot = (action - 1) // (32 * 18)
            if 0 <= slot < 4:
                onehot = vec[2 + slot * 144 : 2 + (slot + 1) * 144]
                cid = int(np.argmax(onehot))
                name = self.cards[cid].name if cid < len(self.cards) else f"ID{cid}"
                self.plays[name] += 1
                rest = (action - 1) % (32 * 18)
                y_idx, x_idx = divmod(rest, NX)
                self.tiles[name][(x_idx, y_idx)] += 1
        return action


def run_mode(env, cards: list[CardInfo], mode: str) -> dict:
    plays: Counter[str] = Counter()
    tiles: dict[str, Counter] = defaultdict(Counter)
    wins = losses = draws = 0
    games = 0
    for idx, opp in enumerate(OPPONENTS):
        for g in range(GAMES_PER_OPP):
            seat = "blue" if g % 2 == 0 else "red"
            seed = BASE_SEED + idx * 10_000 + g
            bot = TileTracker(make_eval_bot(BOT_DIR, mode, seed, cards=cards), cards)
            if seat == "blue":
                battle = play_battle(env, bot, opp, seed=seed)
            else:
                battle = play_battle(env, opp, bot, seed=seed)
            plays.update(bot.plays)
            for card, t in bot.tiles.items():
                tiles[card].update(t)
            games += 1
            bot_side = BLUE if seat == "blue" else RED
            if battle.winner == DRAW:
                draws += 1
            elif battle.winner == bot_side:
                wins += 1
            else:
                losses += 1
    total_plays = sum(plays.values())
    return {
        "mode": mode,
        "games": games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": round(wins / max(1, games), 4),
        "total_plays": total_plays,
        "cards_per_game": round(total_plays / max(1, games), 2),
        "per_card_plays": {c: plays.get(c, 0) for c in DECK},
        "per_card_pct_of_plays": {
            c: round(100.0 * plays.get(c, 0) / max(1, total_plays), 2) for c in DECK
        },
        "top_tiles": {
            c: [{"xy": list(xy), "n": n} for xy, n in tiles[c].most_common(5)]
            for c in ("Cannon", "Musketeer", "Fireball")
        },
    }


def main() -> None:
    env = build_eval_env()
    cards = list(env.engine.cards())
    report: dict = {"policy": str(BOT_DIR), "games_per_mode": len(OPPONENTS) * GAMES_PER_OPP}
    try:
        for name, mode in MODES.items():
            print(f"== {name} ({mode}) ==", flush=True)
            report[name] = run_mode(env, cards, mode)
            r = report[name]
            print(f"  win_rate {r['win_rate']:.1%}  cards/game {r['cards_per_game']}")
            print(f"  per-card plays: {r['per_card_plays']}")
            for c in ("Cannon", "Musketeer", "Fireball"):
                print(f"  {c} top tiles: {r['top_tiles'][c]}")
    finally:
        env.close()
    OUT.write_text(json.dumps(report, indent=2))
    print(f"\nreport written to {OUT}")


if __name__ == "__main__":
    main()