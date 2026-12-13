"""Play the pilot BC bot against RoyaleGym's four scripted bots and save sample replays.

The bot always takes the blue seat with Classic 2.6.  Each opponent gets 20 games,
seeded so the run repeats, and actions are sampled from the masked policy (argmax
would almost always choose the no-op that dominates human demonstrations).  Three
games (a win, a loss and one more when possible) are replayed into
``artifacts/eval_replays/*.msgpack`` for ``royaleviser``.

Run from the repository root::

    .venv/bin/python -m hog26.eval_bot
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from royalegym import play_battle
from royalelearn import Learner

from .deck import build_env

OPPONENTS = ("random", "defend", "push", "patient")
GAMES = 20
BASE_SEED = 20261209
WIN, LOSS, DRAW = 0, 1, 2


def load_bot(policy: Path, seed: int):
    """A sampling BC bot with its RNG fixed, so one game replays exactly."""
    bot = Learner.load_policy(policy, greedy=False)
    bot._rng = np.random.default_rng(seed)
    return bot


def summarize(records: list[dict]) -> dict:
    wins = sum(record["winner"] == WIN for record in records)
    losses = sum(record["winner"] == LOSS for record in records)
    draws = sum(record["winner"] == DRAW for record in records)
    undecided = sum(record["winner"] is None for record in records)
    games = len(records)
    return {
        "games": games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "undecided": undecided,
        "win_rate": wins / games if games else 0.0,
        "score": (wins + 0.5 * draws) / games if games else 0.0,
        "crowns_for": sum(record["crowns"][0] for record in records),
        "crowns_against": sum(record["crowns"][1] for record in records),
        "mean_ticks": sum(record["ticks"] for record in records) / games if games else 0.0,
    }


def pick_samples(records: list[dict]) -> list[dict]:
    """A win, a loss and one more, preferring different opponents."""
    wins = [record for record in records if record["winner"] == WIN]
    losses = [record for record in records if record["winner"] == LOSS]
    chosen: list[dict] = []
    if wins:
        chosen.append(wins[0])
    if losses:
        chosen.append(losses[0])
    pool = [record for record in records if record not in chosen]
    if len(chosen) < 3:
        used = {record["opponent"] for record in chosen}
        preferred = [
            record
            for record in pool
            if record["winner"] == WIN and record["opponent"] not in used
        ]
        if not preferred:
            preferred = [
                record
                for record in pool
                if record["winner"] == LOSS and record["opponent"] not in used
            ]
        chosen.extend((preferred or pool)[: 3 - len(chosen)])
    return chosen[:3]


def label(record: dict) -> str:
    result = {WIN: "win", LOSS: "loss", DRAW: "draw"}.get(record["winner"], "undecided")
    return f"{result}_vs_{record['opponent']}_seed{record['seed']}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=GAMES, help="games per opponent")
    parser.add_argument("--policy", default="artifacts/bc_pilot/policy")
    parser.add_argument("--replays", default="artifacts/eval_replays")
    parser.add_argument("--results", default="artifacts/eval_results.json")
    args = parser.parse_args()

    policy = Path(args.policy)
    if not (policy / "policy.json").is_file():
        raise SystemExit(f"{policy} is not a BC policy folder; train it first")

    bot = Learner.load_policy(policy, greedy=False)
    env = build_env()
    records: list[dict] = []
    by_opponent: dict[str, list[dict]] = {name: [] for name in OPPONENTS}
    try:
        for opponent_index, opponent in enumerate(OPPONENTS):
            for game in range(int(args.games)):
                seed = BASE_SEED + opponent_index * 1000 + game
                bot._rng = np.random.default_rng(seed)
                battle = play_battle(env, bot, opponent, seed=seed)
                record = {
                    "opponent": opponent,
                    "seed": seed,
                    "winner": battle.winner,
                    "crowns": list(battle.crowns),
                    "ticks": battle.ticks,
                }
                records.append(record)
                by_opponent[opponent].append(record)
            summary = summarize(by_opponent[opponent])
            print(
                f"{opponent:8s} {summary['wins']:2d}W-{summary['losses']:2d}L-"
                f"{summary['draws']:2d}D-{summary['undecided']:2d}U  "
                f"win {summary['win_rate']:.0%}  "
                f"crowns {summary['crowns_for']}:{summary['crowns_against']}"
            )
    finally:
        env.close()

    replay_dir = Path(args.replays)
    replay_dir.mkdir(parents=True, exist_ok=True)
    for stale in replay_dir.glob("*.msgpack"):
        stale.unlink()
    saved = []
    for record in pick_samples(records):
        path = replay_dir / f"{label(record)}.msgpack"
        fresh_env = build_env()
        try:
            replay = play_battle(
                fresh_env,
                load_bot(policy, record["seed"]),
                record["opponent"],
                seed=record["seed"],
                save_to=path,
            )
        finally:
            fresh_env.close()
        if (replay.winner, list(replay.crowns)) != (
            record["winner"],
            list(record["crowns"]),
        ):
            print(
                f"WARNING: replaying seed {record['seed']} gave "
                f"{replay.winner}/{replay.crowns}, not "
                f"{record['winner']}/{record['crowns']}"
            )
        saved.append(
            {
                "path": str(path),
                "opponent": record["opponent"],
                "seed": record["seed"],
                "winner": record["winner"],
                "crowns": record["crowns"],
            }
        )

    result = {
        "policy": str(policy),
        "greedy": False,
        "action_mode": "sampled from the masked policy",
        "games_per_opponent": int(args.games),
        "opponents": {
            opponent: summarize(by_opponent[opponent]) for opponent in OPPONENTS
        },
        "total": summarize(records),
        "games": records,
        "replays": saved,
    }
    Path(args.results).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print("\n=== eval result ===")
    for opponent in OPPONENTS:
        summary = result["opponents"][opponent]
        print(
            f"vs {opponent:8s} {summary['wins']:2d}W-{summary['losses']:2d}L-"
            f"{summary['draws']:2d}D-{summary['undecided']:2d}U  "
            f"win rate {summary['win_rate']:.1%}"
        )
    print(f"\nresults {args.results}")
    print("sample replays:")
    for item in saved:
        print(f"  .venv/bin/royaleviser {item['path']}")


if __name__ == "__main__":
    main()
