"""Benchmark ``bc_v2`` over 50 games per bot, on both seats and three decoders.

``sampled`` is the policy's masked distribution, ``argmax`` takes its mode, and
``temp07`` samples at temperature 0.7 through a RoyaleLearn decode plugin.  Each
opponent gets 25 blue-seat and 25 red-seat games.  The pilot is replayed under
the same protocol with its native sampled policy for a like-for-like comparison.

Run from the repository root::

    .venv/bin/python -m hog26.eval_bot_v2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import msgspec
import numpy as np
import torch
from royalegym import play_battle
from royalegym.action import NOOP
from royalelearn import Learner
from royalelearn import config as cfg
from royalelearn.api.rollout import EnvSpec
from royalelearn.ladder.actors import EvalActors
from royalelearn.ladder.snapshots import _decode_tensors
from royalelearn.learn.nets import build_actor
from royalelearn.learner import _bot_files

from .deck import build_env, build_env_v2

ROOT = Path("artifacts/bc_v2")
V2_POLICY = ROOT / "policy"
PILOT_POLICY = Path("artifacts/bc_pilot/policy")
REPLAY_DIR = Path("artifacts/eval_replays_v2")
OUT = ROOT / "eval_v2.json"
OPPONENTS = ("random", "defend", "push", "patient")
MODES = ("sampled", "argmax", "temp07")
GAMES = 50
BLUE, RED, DRAW = 0, 1, 2


class CountingBot:
    """Count card plays (non-no-op actions) while playing one seat."""

    def __init__(self, act, title: str) -> None:
        self._fn = act
        self.title = title
        self.plays = 0

    def __call__(self, obs) -> int:
        action = int(self._fn(obs))
        if action != NOOP:
            self.plays += 1
        return action


def temp_bot(policy: Path, seed: int) -> CountingBot:
    """A frozen actor sampled at temperature 0.7, deterministic for one battle."""
    record_file, weights = _bot_files(policy)
    record = msgspec.json.decode(record_file.read_bytes())
    spec = msgspec.convert(record["env_spec"], EnvSpec)
    net = msgspec.convert(record["net"], cfg.NetConfig)
    actor = build_actor(spec, net)
    state = _decode_tensors(weights.read_bytes(), "cpu")
    if state and all(name.startswith("actor.") for name in state):
        state = {name.removeprefix("actor."): value for name, value in state.items()}
    actor.load_state_dict(state)
    actor.eval()
    act = EvalActors(
        spec, net, None, release_mode="plugin:hog26.low_temp_decode:sample_07"
    ).policy(actor)
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(seed)

    def choose(obs) -> int:
        return act(obs, float(rng.random()), rng)

    return CountingBot(choose, "temp07")


def make_bot(policy: Path, mode: str, seed: int) -> CountingBot:
    if mode == "temp07":
        return temp_bot(policy, seed)
    bot = Learner.load_policy(policy, greedy=(mode == "argmax"))
    bot._rng = np.random.default_rng(seed)
    return CountingBot(bot, mode)


def summarize(records: list[dict]) -> dict:
    games = len(records)
    # winner is absolute: 0 = blue, 1 = red, 2 = draw.
    bot_wins = sum(
        (r["seat"] == "blue" and r["winner"] == BLUE)
        or (r["seat"] == "red" and r["winner"] == RED)
        for r in records
    )
    bot_losses = sum(
        (r["seat"] == "blue" and r["winner"] == RED)
        or (r["seat"] == "red" and r["winner"] == BLUE)
        for r in records
    )
    draws = games - bot_wins - bot_losses
    return {
        "games": games,
        "wins": bot_wins,
        "losses": bot_losses,
        "draws": draws,
        "win_rate": bot_wins / games if games else 0.0,
        "cards_per_game": sum(r["plays"] for r in records) / games if games else 0.0,
        "blue_wins": sum(r["seat"] == "blue" and r["winner"] == BLUE for r in records),
        "red_wins": sum(r["seat"] == "red" and r["winner"] == RED for r in records),
        "crowns_for": sum(r["crowns"][0 if r["seat"] == "blue" else 1] for r in records),
        "crowns_against": sum(r["crowns"][1 if r["seat"] == "blue" else 0] for r in records),
    }


def run_policy(policy: Path, env, modes: list[str], games: int, base_seed: int) -> dict:
    result: dict[str, dict] = {}
    for mode in modes:
        by_opponent: dict[str, list[dict]] = {name: [] for name in OPPONENTS}
        for index, opponent in enumerate(OPPONENTS):
            for game in range(games):
                seat = "blue" if game % 2 == 0 else "red"
                seed = base_seed + index * 10_000 + game
                bot = make_bot(policy, mode, seed)
                if seat == "blue":
                    battle = play_battle(env, bot, opponent, seed=seed)
                else:
                    battle = play_battle(env, opponent, bot, seed=seed)
                by_opponent[opponent].append(
                    {
                        "opponent": opponent,
                        "seat": seat,
                        "seed": seed,
                        "winner": battle.winner,
                        "crowns": list(battle.crowns),
                        "plays": bot.plays,
                    }
                )
            summary = summarize(by_opponent[opponent])
            print(
                f"  {mode:7s} vs {opponent:7s} "
                f"{summary['wins']:2d}W-{summary['losses']:2d}L-{summary['draws']:2d}D "
                f"win {summary['win_rate']:.0%}, "
                f"cards/game {summary['cards_per_game']:.1f}",
                flush=True,
            )
        all_records = [r for rows in by_opponent.values() for r in rows]
        result[mode] = {
            "policy": str(policy),
            "mode": mode,
            "games_per_opponent": games,
            "opponents": {name: summarize(rows) for name, rows in by_opponent.items()},
            "total": summarize(all_records),
            "games": all_records,
        }
    return result


def save_samples(records: list[dict], policy: Path, env_factory) -> list[dict]:
    """A best win and a worst loss versus defend and patient, replayed to disk."""
    REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[dict] = []
    for opponent in ("defend", "patient"):
        rows = [r for r in records if r["opponent"] == opponent]
        losses = [
            r
            for r in rows
            if (r["seat"] == "blue" and r["winner"] == RED)
            or (r["seat"] == "red" and r["winner"] == BLUE)
        ]
        wins = [
            r
            for r in rows
            if (r["seat"] == "blue" and r["winner"] == BLUE)
            or (r["seat"] == "red" and r["winner"] == RED)
        ]
        def our_crowns(r: dict) -> int:
            return r["crowns"][0 if r["seat"] == "blue" else 1]

        def their_crowns(r: dict) -> int:
            return r["crowns"][1 if r["seat"] == "blue" else 0]

        worst = max(losses, key=lambda r: their_crowns(r) - our_crowns(r), default=None)
        best = max(wins, key=lambda r: our_crowns(r) - their_crowns(r), default=None)
        for kind, record in (("win", best), ("worst_loss", worst)):
            if record is None:
                continue
            path = REPLAY_DIR / f"{kind}_vs_{opponent}_seed{record['seed']}_{record['seat']}.msgpack"
            env = env_factory()
            try:
                bot = make_bot(policy, "sampled", record["seed"])
                if record["seat"] == "blue":
                    replay = play_battle(env, bot, opponent, seed=record["seed"], save_to=path)
                else:
                    replay = play_battle(env, opponent, bot, seed=record["seed"], save_to=path)
            finally:
                env.close()
            saved.append(
                {
                    "kind": kind,
                    "opponent": opponent,
                    "seed": record["seed"],
                    "seat": record["seat"],
                    "crowns": record["crowns"],
                    "path": str(path),
                    "verified": list(replay.crowns) == record["crowns"],
                }
            )
            print(f"  saved {path}")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=GAMES)
    parser.add_argument("--policy", default=str(V2_POLICY))
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--pilot", action="store_true", help="also benchmark bc_pilot (sampled)")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--skip-replays", action="store_true")
    args = parser.parse_args()

    policy = Path(args.policy)
    modes = [m for m in args.modes.split(",") if m]
    started = time.monotonic()
    env = build_env_v2()
    try:
        v2 = run_policy(policy, env, modes, int(args.games), base_seed=20261209)
    finally:
        env.close()
    saved: list[dict] = []
    if not args.skip_replays and "sampled" in v2:
        saved = save_samples(v2["sampled"]["games"], policy, build_env_v2)

    pilot: dict = {}
    if args.pilot:
        env = build_env()
        try:
            pilot = run_policy(PILOT_POLICY, env, ["sampled"], int(args.games), base_seed=20261209)
        finally:
            env.close()

    report = {
        "bc_v2": v2,
        "bc_pilot": pilot,
        "replays": saved,
        "games_per_opponent": int(args.games),
        "seconds": round(time.monotonic() - started, 1),
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== bc_v2 comparison (50 games per bot, both seats) ===")
    print(f"{'policy':10s} {'mode':8s} {'play top-1':>10s} {'cards/game':>10s} "
          f"{'random':>8s} {'defend':>8s} {'push':>8s} {'patient':>8s} {'total':>8s}")
    metrics = json.loads((ROOT / "train_v2.json").read_text(encoding="utf-8")) if (ROOT / "train_v2.json").is_file() else {}
    v2_top1 = metrics.get("final_validation", {}).get("play_top1_card")
    if "sampled" in v2:
        sampled = v2["sampled"]
        print(
            f"{'bc_v2':10s} {'sampled':8s} {v2_top1 if v2_top1 is not None else float('nan'):10.1%} "
            f"{sampled['total']['cards_per_game']:10.1f} "
            + " ".join(f"{sampled['opponents'][o]['win_rate']:8.0%}" for o in OPPONENTS)
            + f" {sampled['total']['win_rate']:8.0%}"
        )
    for mode in modes:
        if mode == "sampled":
            continue
        print(
            f"{'bc_v2':10s} {mode:8s} {'-':>10s} "
            f"{v2[mode]['total']['cards_per_game']:10.1f} "
            + " ".join(f"{v2[mode]['opponents'][o]['win_rate']:8.0%}" for o in OPPONENTS)
            + f" {v2[mode]['total']['win_rate']:8.0%}"
        )
    if pilot:
        sampled = pilot["sampled"]
        print(
            f"{'bc_pilot':10s} {'sampled':8s} {0.0:10.1%} "
            f"{sampled['total']['cards_per_game']:10.1f} "
            + " ".join(f"{sampled['opponents'][o]['win_rate']:8.0%}" for o in OPPONENTS)
            + f" {sampled['total']['win_rate']:8.0%}"
        )
    print(f"\nresults: {args.out}")
    for item in saved:
        print(f".venv/bin/royaleviser {item['path']}")


if __name__ == "__main__":
    main()
