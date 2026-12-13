"""Benchmark the factorized tile-sharp decoder against ``--mode sampled`` on bc_v3_cal.

Stages:

1. 4-bot suite (random/defend/push/patient) for sampled and each tile temperature
   in {0.0 (argmax), 0.2, 0.35}, same seeds, with the strict 8-card gate
   (Cannon >= 2.0, Musketeer >= 2.0, Fireball >= 1.5, cards/game 35-48).
2. Anti-bridge-spam deck suite (Mega Knight, PEKKA, LavaLoon, Log Bait,
   Valkyrie/Bowler) for the best setting vs sampled, both seats, our 2-Evo deck.
3. 50-game direct H2H: best factorized_tile setting vs sampled on the same
   ``artifacts/bc_v3/policy_cal`` artifact.

Run from the repository root::

    .venv/bin/python -m hog26.eval_factorized_tile
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from royalegym import make_env, play_battle

from .arena import EVO_CARDS_26, EvoDeckCurriculumStateMutator
from .bc_v3_tools import DECK, TrackedBot, run_games
from .deck import DECK as DECK_NAMES
from .eval_ppo_v2 import OPPONENTS, eval_h2h

POLICY = Path("artifacts/bc_v3/policy_cal")
OUT = Path("artifacts/bc_v3/eval_factorized_tile.json")
TILE_TAUS = (0.0, 0.2, 0.35)
MIN_CANNON, MIN_MUSKETEER, MIN_FIREBALL = 2.0, 2.0, 1.5
MIN_CARDS, MAX_CARDS = 35.0, 48.0
TILE_CARDS = ("Cannon", "Musketeer", "Fireball", "HogRider")

ANTI_DECKS: dict[str, tuple[str, ...]] = {
    "mega_knight": ("MegaKnight", "BattleRam", "ElectroWizard", "Bats", "Lightning", "Fireball", "Zap", "Miner"),
    "pekka": ("Pekka", "BattleRam", "Assassin", "ElectroWizard", "Ghost", "Minions", "Poison", "Zap"),
    "lavaloon": ("LavaHound", "Balloon", "MegaMinion", "Minions", "Barbarians", "Tombstone", "Fireball", "Zap"),
    "log_bait": ("GoblinBarrel", "Princess", "Knight", "GoblinGang", "InfernoTower", "Rocket", "Log", "IceSpirits"),
    "valkyrie_bowler": ("Valkyrie", "Bowler", "Tombstone", "Skeletons", "IceSpirits", "Fireball", "Log", "Tornado"),
}


def mode_for(tile_tau: float) -> str:
    return f"factorized_tile:bernoulli:{tile_tau}"


def gate(result: dict) -> dict:
    per = result["per_card_per_game"]
    cpg = result["cards_per_game"]
    checks = {
        "cannon_ge_2.0": per["Cannon"] >= MIN_CANNON,
        "musketeer_ge_2.0": per["Musketeer"] >= MIN_MUSKETEER,
        "fireball_ge_1.5": per["Fireball"] >= MIN_FIREBALL,
        "cards_per_game_35_48": MIN_CARDS <= cpg <= MAX_CARDS,
        "no_tile_collapse": True,
    }
    collapsed = []
    for card, tops in result["top_tiles"].items():
        total = sum(t["n"] for t in tops)
        if total and tops[0]["n"] / total > 0.60:
            checks["no_tile_collapse"] = False
            collapsed.append(card)
    checks["all_pass"] = all(checks.values())
    return {"checks": checks, "collapsed_cards": collapsed}


def suite(mode: str, games: int) -> dict:
    r = run_games(
        POLICY, mode=mode, noop_bias=0.0, opponents=OPPONENTS,
        games_per_opp=games, base_seed=20261211,
    )
    r["gate"] = gate(r)
    return r


def anti_suite(mode: str, games: int) -> dict:
    """Our 2-Evo deck against scripted bots using each archetype's deck, both seats."""
    by_deck: dict[str, list[dict]] = {}
    plays: Counter[str] = Counter()
    for idx, (name, opp_deck) in enumerate(ANTI_DECKS.items()):
        rows: list[dict] = []
        for seat in ("blue", "red"):
            mut = EvoDeckCurriculumStateMutator(
                DECK_NAMES, evolved=EVO_CARDS_26, p=1.0, seat=seat, pool=(opp_deck,)
            )
            env = make_env(state_mutator=mut)
            cards = list(env.engine.cards())
            try:
                for g in range(games):
                    seed = 20261211 + idx * 2000 + (0 if seat == "blue" else 1000) + g
                    bot = TrackedBot(POLICY, mode=mode, noop_bias=0.0, seed=seed, cards=cards)
                    opp = "defend" if g % 2 == 0 else "push"
                    if seat == "blue":
                        battle = play_battle(env, bot, opp, seed=seed)
                    else:
                        battle = play_battle(env, opp, bot, seed=seed)
                    winner = battle.winner
                    won = (seat == "blue" and winner == 0) or (seat == "red" and winner == 1)
                    lost = (seat == "blue" and winner == 1) or (seat == "red" and winner == 0)
                    rows.append({
                        "seat": seat, "opp_bot": opp, "winner": winner,
                        "won": won, "lost": lost, "plays": bot.gate_plays,
                        "cards": {c: bot.plays.get(c, 0) for c in DECK},
                    })
                    plays.update(bot.plays)
            finally:
                env.close()
        n = max(1, len(rows))
        wins, losses = sum(r["won"] for r in rows), sum(r["lost"] for r in rows)
        by_deck[name] = {
            "games": n, "wins": wins, "losses": losses, "draws": n - wins - losses,
            "win_rate": round(wins / n, 4),
            "cards_per_game": round(sum(r["plays"] for r in rows) / n, 2),
        }
    n = sum(d["games"] for d in by_deck.values())
    wins = sum(d["wins"] for d in by_deck.values())
    losses = sum(d["losses"] for d in by_deck.values())
    return {
        "opponents": by_deck,
        "total": {
            "games": n, "wins": wins, "losses": losses, "draws": n - wins - losses,
            "win_rate": round(wins / max(1, n), 4),
        },
        "per_card_per_game": {
            c: round(plays.get(c, 0) / max(1, n), 2) for c in DECK
        },
        "cards_per_game": round(sum(plays.values()) / max(1, n), 2),
    }


def run(args: argparse.Namespace) -> dict:
    global POLICY
    POLICY = Path(args.policy)
    results: dict = {"policy": str(POLICY), "suite_games_per_bot": args.suite_games}
    print(f"== 4-bot suite ({args.suite_games}/bot, identical seeds) ==", flush=True)
    modes = {"sampled": "sampled"}
    for tau in TILE_TAUS:
        modes[f"factorized_tile_tau{tau}"] = mode_for(tau)
    for label, mode in modes.items():
        r = suite(mode, args.suite_games)
        results[label] = {"suite": r}
        t = r["total"]
        print(
            f"  {label:26s} win={t['win_rate']:.0%} c/g={r['cards_per_game']:.2f} "
            f"Cannon={r['per_card_per_game']['Cannon']:.2f} "
            f"Musketeer={r['per_card_per_game']['Musketeer']:.2f} "
            f"Fireball={r['per_card_per_game']['Fireball']:.2f} "
            f"gate={'PASS' if r['gate']['checks']['all_pass'] else 'FAIL'}",
            flush=True,
        )

    candidates = [k for k in modes if k != "sampled" and results[k]["suite"]["gate"]["checks"]["all_pass"]]
    if not candidates:
        candidates = [k for k in modes if k != "sampled"]
    best = max(candidates, key=lambda k: (results[k]["suite"]["total"]["win_rate"], results[k]["suite"]["gate"]["checks"]["all_pass"]))
    results["best"] = best
    print(f"\n== best setting: {best} ==", flush=True)

    print(f"\n== anti-bridge-spam deck suite ({args.anti_games}/deck/seat) ==", flush=True)
    for label in ("sampled", best):
        r = anti_suite("sampled" if label == "sampled" else mode_for(float(best.rsplit("tau", 1)[1])), args.anti_games)
        results[label]["anti_suite"] = r
        print(
            f"  {label:26s} win={r['total']['win_rate']:.0%} c/g={r['cards_per_game']:.2f} "
            + " ".join(f"{d}={v['win_rate']:.0%}" for d, v in r["opponents"].items()),
            flush=True,
        )

    print(f"\n== {args.h2h_games}-game H2H: {best} vs sampled ==", flush=True)
    h = eval_h2h(
        POLICY, mode_for(float(best.rsplit("tau", 1)[1])), POLICY, "sampled",
        games=args.h2h_games, opponent_label="sampled",
    )
    results["h2h"] = {
        "mode_a": h["mode_a"], "mode_b": h["mode_b"], "summary": h["summary"],
        "games": h["games"],
    }
    s = h["summary"]
    print(f"  H2H: {s['wins']}W-{s['losses']}L-{s['draws']}D win={s['win_rate']:.0%}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nreport: {args.out}", flush=True)
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", default=str(POLICY))
    p.add_argument("--suite-games", type=int, default=10)
    p.add_argument("--anti-games", type=int, default=4)
    p.add_argument("--h2h-games", type=int, default=50)
    p.add_argument("--out", type=Path, default=OUT)
    run(p.parse_args())


if __name__ == "__main__":
    main()
