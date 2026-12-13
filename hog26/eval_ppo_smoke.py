"""Benchmark ``ppo_v1_smoke`` vs ``bc_v2`` (50 games/bot + 50-game H2H + replays).

Evaluates on Classic 2.6 with Evo Cannon + Evo Skeletons (both seats, 25 blue /
25 red per opponent, exact same seed schedule as ``hog26.eval_bot_v2``):

- 50 games each against ``random``, ``defend``, ``push``, ``patient``
- 50-game head-to-head against frozen ``bc_v2`` (``artifacts/bc_v2/policy/``)
- Saves 2 H2H replays (1 win, 1 loss) + 1 worst loss vs ``defend`` into
  ``artifacts/eval_replays_ppo_smoke/``.

Run from the repository root::

    .venv/bin/python -m hog26.eval_ppo_smoke
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from royalegym import make_env, play_battle
from royalegym.action import NOOP
from royalelearn import Learner

from .arena import EVO_CARDS_26
from .deck import DECK
from .eval_bot_v2 import BLUE, RED, CountingBot, summarize

RUN_DIR = Path("artifacts/ppo_v1_smoke/run")
BC_V2_POLICY = Path("artifacts/bc_v2/policy")
REPLAY_DIR = Path("artifacts/eval_replays_ppo_smoke")
OUT_PATH = Path("artifacts/ppo_v1_smoke/eval_ppo_smoke.json")
OPPONENTS = ("random", "defend", "push", "patient")


def build_eval_env():
    """Classic 2.6 with Evo Cannon + Evo Skeletons (Stage 1 PPO match setup)."""
    return make_env(deck=DECK, evolved=EVO_CARDS_26)


def make_bot(policy: Path, *, greedy: bool, seed: int, title: str) -> CountingBot:
    bot = Learner.load_policy(policy, greedy=greedy)
    bot._rng = np.random.default_rng(seed)
    return CountingBot(bot, title)


def eval_suite(policy: Path, *, greedy: bool, games: int, base_seed: int = 20261209) -> dict:
    mode = "argmax" if greedy else "sampled"
    env = build_eval_env()
    by_opp: dict[str, list[dict]] = {o: [] for o in OPPONENTS}
    try:
        for idx, opp in enumerate(OPPONENTS):
            for g in range(games):
                seat = "blue" if g % 2 == 0 else "red"
                seed = base_seed + idx * 10_000 + g
                bot = make_bot(policy, greedy=greedy, seed=seed, title=f"ppo_{mode}")
                if seat == "blue":
                    battle = play_battle(env, bot, opp, seed=seed)
                else:
                    battle = play_battle(env, opp, bot, seed=seed)
                by_opp[opp].append(
                    {
                        "opponent": opp,
                        "seat": seat,
                        "seed": seed,
                        "winner": battle.winner,
                        "crowns": list(battle.crowns),
                        "plays": bot.plays,
                    }
                )
            s = summarize(by_opp[opp])
            print(
                f"  [{mode:7s}] vs {opp:7s}: {s['wins']:2d}W-{s['losses']:2d}L-{s['draws']:2d}D "
                f"win={s['win_rate']:.0%} cards/game={s['cards_per_game']:.1f}",
                flush=True,
            )
    finally:
        env.close()
    all_rows = [r for rows in by_opp.values() for r in rows]
    return {
        "policy": str(policy),
        "mode": mode,
        "opponents": {o: summarize(rows) for o, rows in by_opp.items()},
        "total": summarize(all_rows),
        "games": all_rows,
    }


def eval_h2h(
    ppo_policy: Path,
    bc_policy: Path,
    *,
    ppo_greedy: bool,
    bc_greedy: bool,
    games: int,
    base_seed: int = 20261209,
) -> dict:
    env = build_eval_env()
    records: list[dict] = []
    try:
        for g in range(games):
            seat = "blue" if g % 2 == 0 else "red"
            seed = base_seed + 90_000 + g
            ppo_bot = make_bot(ppo_policy, greedy=ppo_greedy, seed=seed, title="ppo")
            bc_bot = make_bot(bc_policy, greedy=bc_greedy, seed=seed + 1, title="bc_v2")
            if seat == "blue":
                battle = play_battle(env, ppo_bot, bc_bot, seed=seed)
            else:
                battle = play_battle(env, bc_bot, ppo_bot, seed=seed)
            records.append(
                {
                    "opponent": "bc_v2",
                    "seat": seat,
                    "seed": seed,
                    "winner": battle.winner,
                    "crowns": list(battle.crowns),
                    "plays": ppo_bot.plays,
                    "bc_plays": bc_bot.plays,
                }
            )
    finally:
        env.close()
    s = summarize(records)
    s["bc_cards_per_game"] = sum(r["bc_plays"] for r in records) / len(records) if records else 0.0
    label = f"ppo({'argmax' if ppo_greedy else 'sampled'}) vs bc_v2({'argmax' if bc_greedy else 'sampled'})"
    print(
        f"  [H2H] {label}: {s['wins']:2d}W-{s['losses']:2d}L-{s['draws']:2d}D "
        f"win={s['win_rate']:.0%} ppo_cards={s['cards_per_game']:.1f} bc_cards={s['bc_cards_per_game']:.1f}",
        flush=True,
    )
    return {"label": label, "summary": s, "games": records}


def save_replays(
    ppo_policy: Path,
    bc_policy: Path,
    h2h_records: list[dict],
    defend_records: list[dict],
    *,
    ppo_greedy: bool,
    bc_greedy: bool,
) -> list[dict]:
    REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[dict] = []

    def our_crowns(r: dict) -> int:
        return r["crowns"][0 if r["seat"] == "blue" else 1]

    def their_crowns(r: dict) -> int:
        return r["crowns"][1 if r["seat"] == "blue" else 0]

    h2h_wins = [
        r
        for r in h2h_records
        if (r["seat"] == "blue" and r["winner"] == BLUE)
        or (r["seat"] == "red" and r["winner"] == RED)
    ]
    h2h_losses = [
        r
        for r in h2h_records
        if (r["seat"] == "blue" and r["winner"] == RED)
        or (r["seat"] == "red" and r["winner"] == BLUE)
    ]
    best_win = max(h2h_wins, key=lambda r: our_crowns(r) - their_crowns(r), default=None)
    worst_h2h_loss = max(h2h_losses, key=lambda r: their_crowns(r) - our_crowns(r), default=None)

    for kind, rec in (("h2h_win_vs_bc_v2", best_win), ("h2h_loss_vs_bc_v2", worst_h2h_loss)):
        if rec is None:
            continue
        path = REPLAY_DIR / f"{kind}_seed{rec['seed']}_{rec['seat']}.msgpack"
        env = build_eval_env()
        try:
            ppo_bot = make_bot(ppo_policy, greedy=ppo_greedy, seed=rec["seed"], title="ppo")
            bc_bot = make_bot(bc_policy, greedy=bc_greedy, seed=rec["seed"] + 1, title="bc_v2")
            if rec["seat"] == "blue":
                replay = play_battle(env, ppo_bot, bc_bot, seed=rec["seed"], save_to=path)
            else:
                replay = play_battle(env, bc_bot, ppo_bot, seed=rec["seed"], save_to=path)
        finally:
            env.close()
        saved.append(
            {
                "kind": kind,
                "seed": rec["seed"],
                "seat": rec["seat"],
                "crowns": rec["crowns"],
                "path": str(path),
                "verified": list(replay.crowns) == rec["crowns"],
            }
        )
        print(f"  saved replay: {path}", flush=True)

    def_losses = [
        r
        for r in defend_records
        if (r["seat"] == "blue" and r["winner"] == RED)
        or (r["seat"] == "red" and r["winner"] == BLUE)
    ]
    worst_def = max(def_losses, key=lambda r: their_crowns(r) - our_crowns(r), default=None)
    if worst_def is not None:
        path = REPLAY_DIR / f"worst_loss_vs_defend_seed{worst_def['seed']}_{worst_def['seat']}.msgpack"
        env = build_eval_env()
        try:
            ppo_bot = make_bot(ppo_policy, greedy=ppo_greedy, seed=worst_def["seed"], title="ppo")
            if worst_def["seat"] == "blue":
                replay = play_battle(env, ppo_bot, "defend", seed=worst_def["seed"], save_to=path)
            else:
                replay = play_battle(env, "defend", ppo_bot, seed=worst_def["seed"], save_to=path)
        finally:
            env.close()
        saved.append(
            {
                "kind": "worst_loss_vs_defend",
                "seed": worst_def["seed"],
                "seat": worst_def["seat"],
                "crowns": worst_def["crowns"],
                "path": str(path),
                "verified": list(replay.crowns) == worst_def["crowns"],
            }
        )
        print(f"  saved replay: {path}", flush=True)
    else:
        print("  note: 0 losses vs defend (no worst_loss replay needed)", flush=True)

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", default=str(RUN_DIR))
    parser.add_argument("--games", type=int, default=50)
    parser.add_argument("--screen-all", action="store_true", help="screen all checkpoints first")
    args = parser.parse_args()

    started = time.monotonic()
    target = Path(args.policy)

    screen: list[dict] = []
    if args.screen_all and (target / "checkpoints").is_dir():
        ckpts = sorted((target / "checkpoints").iterdir())
        print(f"screening {len(ckpts)} checkpoints (20 games vs defend+patient each)...", flush=True)
        env = build_eval_env()
        try:
            for ckpt in ckpts:
                if not (ckpt / "actor_critic" / "actor.safetensors").is_file():
                    continue
                wins, plays = 0, []
                for idx, opp in enumerate(("defend", "patient")):
                    for g in range(10):
                        seat = "blue" if g % 2 == 0 else "red"
                        seed = 50_000 + idx * 100 + g
                        bot = make_bot(ckpt, greedy=False, seed=seed, title=ckpt.name)
                        b = play_battle(env, bot, opp, seed=seed) if seat == "blue" else play_battle(env, opp, bot, seed=seed)
                        if (seat == "blue" and b.winner == BLUE) or (seat == "red" and b.winner == RED):
                            wins += 1
                        plays.append(bot.plays)
                screen.append({"checkpoint": str(ckpt), "wins": wins, "games": 20, "win_rate": wins / 20, "cards": float(np.mean(plays))})
                print(f"  {ckpt.name}: {wins}/20 ({wins*5}%) cards/game={np.mean(plays):.1f}", flush=True)
        finally:
            env.close()
        if screen:
            best = max(screen, key=lambda r: (r["win_rate"], -abs(r["cards"] - 45.0)))
            target = Path(best["checkpoint"])
            print(f"selected best checkpoint: {target}", flush=True)

    print(f"\nBenchmarking {target} ({args.games} games/bot, 25 blue + 25 red)...", flush=True)
    sampled = eval_suite(target, greedy=False, games=args.games)
    argmax = eval_suite(target, greedy=True, games=args.games)

    print("\nHead-to-head vs frozen bc_v2 (50 games, Classic 2.6 Evo mirror)...", flush=True)
    h2h_sampled = eval_h2h(target, BC_V2_POLICY, ppo_greedy=False, bc_greedy=False, games=args.games)
    h2h_sampled_vs_argmax = eval_h2h(target, BC_V2_POLICY, ppo_greedy=False, bc_greedy=True, games=args.games)
    h2h_argmax = eval_h2h(target, BC_V2_POLICY, ppo_greedy=True, bc_greedy=True, games=args.games)

    replays = save_replays(
        target,
        BC_V2_POLICY,
        h2h_sampled_vs_argmax["games"],
        sampled["games"] if any(
            (r["opponent"] == "defend") and ((r["seat"] == "blue" and r["winner"] == RED) or (r["seat"] == "red" and r["winner"] == BLUE))
            for r in sampled["games"]
        ) else argmax["games"],
        ppo_greedy=False,
        bc_greedy=True,
    )

    report = {
        "evaluated_policy": str(target),
        "screen": screen,
        "sampled": sampled,
        "argmax": argmax,
        "h2h_sampled_vs_bc_sampled": h2h_sampled,
        "h2h_sampled_vs_bc_argmax": h2h_sampled_vs_argmax,
        "h2h_argmax_vs_bc_argmax": h2h_argmax,
        "replays": replays,
        "seconds": round(time.monotonic() - started, 1),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
