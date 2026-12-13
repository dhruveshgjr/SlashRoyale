"""Compare the factorized sharp decoder against the deployed flat joint sharp_tau025.

Runs both decoders on the 4-bot suite (random/defend/push/patient, 50 games each) and
head-to-head vs bc_v2 (argmax), reporting win rate and per-card play rates. This answers
whether factorizing the decode (slot-marginal argmax -> tile argmax) recovers Cannon/Fireball
plays or changes win rate, on top of the diag_sharp finding that the zero Cannon/Fireball is
policy suppression (total p(card) ~ 0.001/0.000), not a tile-argmax artifact.

Uses LEAGUE_DIR (the run folder) so the flat numbers reproduce artifacts/ppo_v2_league/
eval_ppo_v2.json exactly (same newest checkpoint 000005158528).

Run from the repository root::

    .venv/bin/python -m hog26.eval_factorized
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .eval_ppo_v2 import BC_V2_POLICY, LEAGUE_DIR, eval_h2h, eval_suite

OUT = Path("artifacts/ppo_v2_league/eval_factorized.json")
GAMES = 50


def per_card_rates(games: list[dict]) -> dict[str, float]:
    """Aggregate cards_played across games -> {card: plays_per_game}."""
    total = Counter()
    for g in games:
        for card, n in g.get("cards_played", {}).items():
            total[card] += n
    n_games = max(1, len(games))
    return {card: round(count / n_games, 3) for card, count in total.most_common()}


def main() -> None:
    results: dict[str, dict] = {}

    print("== flat joint sharp (threshold_0.25, argmax tile) — 4-bot suite ==")
    flat_suite = eval_suite(LEAGUE_DIR, "sharp:threshold_0.25:argmax", games=GAMES)
    results["flat_suite"] = {
        "total": flat_suite["total"],
        "per_opponent": flat_suite["opponents"],
        "cards_per_game": per_card_rates(flat_suite["games"]),
    }

    print("\n== factorized sharp (threshold_0.25) — 4-bot suite ==")
    fact_suite = eval_suite(LEAGUE_DIR, "factorized:threshold_0.25", games=GAMES)
    results["factorized_suite"] = {
        "total": fact_suite["total"],
        "per_opponent": fact_suite["opponents"],
        "cards_per_game": per_card_rates(fact_suite["games"]),
    }

    print("\n== H2H: factorized vs bc_v2 (argmax) ==")
    fact_h2h = eval_h2h(
        LEAGUE_DIR, "factorized:threshold_0.25", BC_V2_POLICY, "argmax",
        games=GAMES, opponent_label="bc_v2",
    )
    results["factorized_h2h_vs_bc_v2"] = {
        "summary": fact_h2h["summary"],
        "cards_per_game": per_card_rates(fact_h2h["games"]),
    }

    print("\n== H2H: flat vs bc_v2 (argmax) — baseline check ==")
    flat_h2h = eval_h2h(
        LEAGUE_DIR, "sharp:threshold_0.25:argmax", BC_V2_POLICY, "argmax",
        games=GAMES, opponent_label="bc_v2",
    )
    results["flat_h2h_vs_bc_v2"] = {
        "summary": flat_h2h["summary"],
        "cards_per_game": per_card_rates(flat_h2h["games"]),
    }

    OUT.write_text(json.dumps(results, indent=2))

    print("\n== summary ==")
    rows = [
        ("flat suite", results["flat_suite"]["total"]["win_rate"],
         results["flat_suite"]["total"]["cards_per_game"], results["flat_suite"]["cards_per_game"]),
        ("factorized suite", results["factorized_suite"]["total"]["win_rate"],
         results["factorized_suite"]["total"]["cards_per_game"], results["factorized_suite"]["cards_per_game"]),
        ("flat H2H vs bc_v2", results["flat_h2h_vs_bc_v2"]["summary"]["win_rate"],
         results["flat_h2h_vs_bc_v2"]["summary"]["cards_per_game"], results["flat_h2h_vs_bc_v2"]["cards_per_game"]),
        ("factorized H2H vs bc_v2", results["factorized_h2h_vs_bc_v2"]["summary"]["win_rate"],
         results["factorized_h2h_vs_bc_v2"]["summary"]["cards_per_game"], results["factorized_h2h_vs_bc_v2"]["cards_per_game"]),
    ]
    print(f"{'run':26s} {'win_rate':>9s} {'cards/g':>8s}   per-card (plays/game)")
    for name, wr, cpg, cards in rows:
        card_str = " ".join(f"{c}={v:.2f}" for c, v in list(cards.items())[:6])
        print(f"{name:26s} {wr:9.1%} {cpg:8.2f}   {card_str}")
    print(f"\nreport written to {OUT}")


if __name__ == "__main__":
    main()