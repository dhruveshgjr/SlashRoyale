"""Diagnose zero-Cannon/zero-Fireball plays and tile-attractor behaviour of ckpt-5158528.

Runs 20 eval battles (5 per scripted opponent) and, at every decision, records:

* ``p(NOOP)`` / ``p(play) = 1 - p(NOOP)`` and whether the ``tau=0.25`` gate fires;
* per hand slot: total card probability (marginal over its 576 tiles), the best single-tile
  probability, and the number of legal tiles;
* the action chosen by the deployed flat joint ``sharp_tau025`` (returned to the battle),
  the joint argmax, and the factorized (slot-marginal -> tile) choice;
* the hand (card names) so per-card statistics can be aggregated.

Outputs ``artifacts/ppo_v2_league/diag_sharp_report.json`` and prints a summary that answers:

1. Is Cannon/Fireball suppression a *decoder artifact* (high total ``p(card)`` but the best
   tile loses the joint argmax) or genuine *policy suppression* (low total ``p(card)``)?
2. Where do sharp plays land — is there a tile attractor (e.g. the live ``(16.5, 17.5)``
   = x_idx 16, y_idx 17 = tile index 322)?

Run from the repository root::

    .venv/bin/python -m hog26.diag_sharp
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from royalegym import play_battle
from royalegym.action import NOOP
from royalegym.protocol import CardInfo

from .eval_ppo_v2 import OPPONENTS, _load_actor, build_eval_env
from .sharp_decode import N_SLOTS, N_TILES, sharp_decode_batch, sharp_factorized_decode_batch

BOT_DIR = Path("artifacts/live_bot/ppo_v2_5158528")
OUT = Path("artifacts/ppo_v2_league/diag_sharp_report.json")
TAU = 0.25
GAMES_PER_OPP = 5
BASE_SEED = 20261209
#: royalegym arena grid: 18 tiles wide (x), 32 tall (y); tile index = y_idx * 18 + x_idx.
NX = 18


def decode_action(action: int) -> tuple[int, int, int]:
    """action -> (slot, x_idx, y_idx); reported wire coords are (x_idx + 0.5, y_idx + 0.5).

    action = 1 + slot * N_TILES + y_idx * NX + x_idx  (stride per slot is N_TILES = 576).
    """
    a = int(action) - 1
    slot, rest = divmod(a, N_TILES)
    y_idx, x_idx = divmod(rest, NX)
    return slot, x_idx, y_idx


class DiagBot:
    """Returns the deployed flat sharp_tau025 action; records full per-decision statistics."""

    def __init__(self, policy: Path, cards: list[CardInfo], seed: int) -> None:
        from royalelearn.ladder.actors import EvalActors
        from royalelearn.learn.distribution import MaskedCategorical

        actor, spec, net = _load_actor(policy)
        self.actor = actor
        self.ea = EvalActors(spec, net, None, device="cpu")
        self.cards = cards
        self.rng = np.random.default_rng(seed)
        self.records: list[dict] = []

    def __call__(self, obs) -> int:
        from royalelearn.learn.distribution import MaskedCategorical

        vec = obs["vector"]
        batch = self.ea.obs_batch(obs)
        with torch.inference_mode():
            dist = MaskedCategorical(self.actor.logits(batch).float(), batch.mask)
            log_probs = dist.log_probs
            mask = batch.mask
            probs = log_probs[0].exp()  # (A,) masked -> ~0

            p_noop = float(probs[NOOP])
            p_play = 1.0 - p_noop
            gate = bool(p_play >= TAU)

            hand: list[str | None] = []
            for slot in range(N_SLOTS):
                onehot = vec[2 + slot * 144 : 2 + (slot + 1) * 144]
                cid = int(np.argmax(onehot))
                hand.append(self.cards[cid].name if cid < len(self.cards) else None)

            slot_stats = []
            for slot in range(N_SLOTS):
                lo, hi = 1 + slot * N_TILES, 1 + (slot + 1) * N_TILES
                slot_probs = probs[lo:hi]
                slot_mask = mask[0, lo:hi]
                slot_stats.append(
                    {
                        "card": hand[slot],
                        "total_p": float(slot_probs.sum()),
                        "max_tile_p": float(slot_probs.max()),
                        "legal_tiles": int(slot_mask.sum()),
                    }
                )

            flat_action = int(
                sharp_decode_batch(
                    log_probs, mask, gate="threshold", tau=TAU, tile_mode="argmax"
                ).item()
            )
            fact_action = int(
                sharp_factorized_decode_batch(log_probs, mask, gate="threshold", tau=TAU).item()
            )
            joint_action = int(probs[1:].argmax()) + 1

        flat_slot, flat_x, flat_y = decode_action(flat_action)
        fact_slot, fact_x, fact_y = decode_action(fact_action)
        joint_slot, joint_x, joint_y = decode_action(joint_action)

        self.records.append(
            {
                "p_noop": p_noop,
                "p_play": p_play,
                "gate": gate,
                "hand": hand,
                "slots": slot_stats,
                "flat_action": flat_action,
                "flat_slot": flat_slot,
                "flat_xy": [flat_x, flat_y],
                "fact_action": fact_action,
                "fact_slot": fact_slot,
                "fact_xy": [fact_x, fact_y],
                "joint_action": joint_action,
                "joint_slot": joint_slot,
                "joint_xy": [joint_x, joint_y],
            }
        )
        return flat_action


def aggregate(records: list[dict]) -> dict:
    n = len(records)
    gate_fires = sum(1 for r in records if r["gate"])
    plays = [r for r in records if r["flat_action"] != NOOP]

    per_card: dict[str, dict] = defaultdict(
        lambda: {
            "in_hand_steps": 0,
            "total_p_sum": 0.0,
            "total_p_max": 0.0,
            "max_tile_p_sum": 0.0,
            "max_tile_p_max": 0.0,
            "legal_tiles_sum": 0,
            "flat_picks": 0,
            "fact_picks": 0,
            "joint_picks": 0,
            "gate_fires_in_hand": 0,
            "p_play_sum_in_hand": 0.0,
            "played_tiles": Counter(),
            "played_xy": Counter(),
        }
    )
    flat_tiles = Counter()
    flat_xy = Counter()
    fact_tiles = Counter()
    agree = 0

    for r in records:
        if r["flat_action"] == r["fact_action"]:
            agree += 1
        for slot, s in enumerate(r["slots"]):
            card = s["card"]
            if card is None:
                continue
            c = per_card[card]
            c["in_hand_steps"] += 1
            c["total_p_sum"] += s["total_p"]
            c["total_p_max"] = max(c["total_p_max"], s["total_p"])
            c["max_tile_p_sum"] += s["max_tile_p"]
            c["max_tile_p_max"] = max(c["max_tile_p_max"], s["max_tile_p"])
            c["legal_tiles_sum"] += s["legal_tiles"]
            c["p_play_sum_in_hand"] += r["p_play"]
            if r["gate"]:
                c["gate_fires_in_hand"] += 1
        if r["flat_slot"] is not None and r["flat_action"] != NOOP:
            card = r["hand"][r["flat_slot"]]
            if card:
                per_card[card]["flat_picks"] += 1
                per_card[card]["played_tiles"][r["flat_action"]] += 1
                per_card[card]["played_xy"][tuple(r["flat_xy"])] += 1
                flat_tiles[r["flat_action"]] += 1
                flat_xy[tuple(r["flat_xy"])] += 1
        if r["fact_action"] != NOOP:
            card = r["hand"][r["fact_slot"]]
            if card:
                per_card[card]["fact_picks"] += 1
                fact_tiles[r["fact_action"]] += 1
        if r["joint_action"] != NOOP:
            card = r["hand"][r["joint_slot"]]
            if card:
                per_card[card]["joint_picks"] += 1

    card_summary = {}
    for card, c in sorted(per_card.items()):
        steps = max(1, c["in_hand_steps"])
        card_summary[card] = {
            "in_hand_steps": c["in_hand_steps"],
            "mean_total_p": round(c["total_p_sum"] / steps, 4),
            "max_total_p": round(c["total_p_max"], 4),
            "mean_max_tile_p": round(c["max_tile_p_sum"] / steps, 4),
            "max_max_tile_p": round(c["max_tile_p_max"], 4),
            "mean_legal_tiles": round(c["legal_tiles_sum"] / steps, 1),
            "mean_p_play_when_in_hand": round(c["p_play_sum_in_hand"] / steps, 4),
            "gate_fire_rate_in_hand": round(c["gate_fires_in_hand"] / steps, 4),
            "flat_picks": c["flat_picks"],
            "fact_picks": c["fact_picks"],
            "joint_picks": c["joint_picks"],
            "top_played_xy": [
                {"xy": list(xy), "n": n_} for xy, n_ in c["played_xy"].most_common(5)
            ],
        }

    return {
        "decisions": n,
        "gate_fire_rate": round(gate_fires / max(1, n), 4),
        "flat_plays": len(plays),
        "flat_vs_factorized_agreement": round(agree / max(1, n), 4),
        "per_card": card_summary,
        "flat_top_tiles": [
            {"tile": int(t), "xy": [t % NX, t // NX], "n": n_}
            for t, n_ in flat_tiles.most_common(10)
        ],
        "flat_top_xy": [{"xy": list(xy), "n": n_} for xy, n_ in flat_xy.most_common(10)],
        "factorized_top_xy": [
            {"xy": [t % NX, t // NX], "n": n_} for t, n_ in fact_tiles.most_common(10)
        ],
    }


def main() -> None:
    env = build_eval_env()
    cards = list(env.engine.cards())
    all_records: list[dict] = []
    try:
        for idx, opp in enumerate(OPPONENTS):
            for g in range(GAMES_PER_OPP):
                seat = "blue" if g % 2 == 0 else "red"
                seed = BASE_SEED + idx * 10_000 + g
                bot = DiagBot(BOT_DIR, cards, seed)
                if seat == "blue":
                    battle = play_battle(env, bot, opp, seed=seed)
                else:
                    battle = play_battle(env, opp, bot, seed=seed)
                all_records.extend(bot.records)
                print(
                    f"  vs {opp:7s} seat={seat:4s} winner={battle.winner} "
                    f"decisions={len(bot.records)}",
                    flush=True,
                )
    finally:
        env.close()

    agg = aggregate(all_records)
    report = {
        "policy": str(BOT_DIR),
        "tau": TAU,
        "games": len(OPPONENTS) * GAMES_PER_OPP,
        "summary": agg,
        "sample_records": all_records[:120],
    }
    OUT.write_text(json.dumps(report, indent=2))

    print(f"\n== diag_sharp summary ({agg['decisions']} decisions, {len(OPPONENTS) * GAMES_PER_OPP} games) ==")
    print(f"gate fire rate: {agg['gate_fire_rate']:.1%}   flat plays: {agg['flat_plays']}")
    print(f"flat vs factorized agreement: {agg['flat_vs_factorized_agreement']:.1%}")
    print(f"\n{'card':16s} {'in_hand':>8s} {'mean_tot_p':>11s} {'max_tot_p':>10s} "
          f"{'mean_maxtile_p':>15s} {'mean_tiles':>10s} {'flat':>6s} {'fact':>6s} {'joint':>6s}")
    for card, s in sorted(agg["per_card"].items(), key=lambda kv: -kv[1]["in_hand_steps"]):
        print(f"{card:16s} {s['in_hand_steps']:8d} {s['mean_total_p']:11.4f} "
              f"{s['max_total_p']:10.4f} {s['mean_max_tile_p']:15.4f} "
              f"{s['mean_legal_tiles']:10.1f} {s['flat_picks']:6d} {s['fact_picks']:6d} "
              f"{s['joint_picks']:6d}")
    print("\nflat sharp top positions (x_idx, y_idx):")
    for row in agg["flat_top_xy"]:
        print(f"  {tuple(row['xy'])} (tile {row['xy'][1]*NX+row['xy'][0]}): {row['n']}")
    print(f"\nreport written to {OUT}")


if __name__ == "__main__":
    main()