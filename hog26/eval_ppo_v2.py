"""Two-stage sharp-play decoder evaluation and Stage 2 benchmark + loss triage.

Implements:
1. Two-stage sharp-play decoder (``SharpBot``): decides play vs NOOP from
   ``P(play) = 1 - P(NOOP)`` (threshold ``tau`` or Bernoulli) and selects the
   sharpest legal ``(slot, tile)`` among non-NOOP actions (``argmax`` or
   ``temp=0.3``).
2. ``--sweep-smoke``: benchmarks ``ppo_v1_smoke`` (``ckpt-721216``) across
   threshold/Bernoulli decoder variants vs ``bc_v2 (argmax)`` (50-game H2H).
3. Full Stage 2 benchmark: 50 games/bot (``random``, ``defend``, ``push``,
   ``patient``) in ``sampled`` and ``sharp`` modes, 50-game H2H vs
   ``bc_v2 (argmax)``, 50-game H2H vs ``ppo_v1_smoke``, and exports the 5
   fastest/worst losses to ``artifacts/eval_replays_ppo_v2/`` with per-game
   diagnostics.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import msgspec
import numpy as np
import torch
from royalegym import make_env, play_battle
from royalegym.action import NOOP
from royalegym.protocol import CardInfo
from royalelearn import Learner
from royalelearn import config as cfg
from royalelearn.api.rollout import EnvSpec
from royalelearn.ladder.actors import EvalActors
from royalelearn.ladder.snapshots import _decode_tensors
from royalelearn.learn.distribution import MaskedCategorical
from royalelearn.learn.nets import build_actor
from royalelearn.learner import _bot_files

from .arena import EVO_CARDS_26
from .deck import DECK
from .eval_bot_v2 import BLUE, RED, CountingBot, summarize
from .sharp_decode import (
    factorized_tile_sharp_decode_batch,
    sharp_decode_batch,
    sharp_factorized_decode_batch,
)

BC_V2_POLICY = Path("artifacts/bc_v2/policy")
SMOKE_CKPT = Path("artifacts/ppo_v1_smoke/run/checkpoints/000000721216")
LEAGUE_DIR = Path("artifacts/ppo_v2_league/run")
REPLAY_DIR = Path("artifacts/eval_replays_ppo_v2")
OUT_SMOKE_SHARP = Path("artifacts/ppo_v1_smoke/sharp_decode_h2h.json")
OUT_LEAGUE_EVAL = Path("artifacts/ppo_v2_league/eval_ppo_v2.json")
OPPONENTS = ("random", "defend", "push", "patient")


def build_eval_env():
    """Classic 2.6 with Evo Cannon + Evo Skeletons."""
    return make_env(deck=DECK, evolved=EVO_CARDS_26)


def _load_actor(policy: Path):
    record_file, weights = _bot_files(policy)
    record = msgspec.json.decode(record_file.read_bytes())
    spec = msgspec.convert(record["env_spec"], EnvSpec)
    net = msgspec.convert(record["net"], cfg.NetConfig)
    actor = build_actor(spec, net)
    state = _decode_tensors(weights.read_bytes(), "cpu")
    if state and all(name.startswith("actor.") for name in state):
        state = {name.removeprefix("actor."): val for name, val in state.items()}
    actor.load_state_dict(state)
    actor.eval()
    return actor, spec, net


class SharpBot:
    """Two-stage sharp-play decoder wrapper that counts card plays."""

    def __init__(
        self,
        policy: Path,
        *,
        gate: str = "bernoulli",
        tau: float = 0.45,
        tile_mode: str = "argmax",
        tile_temp: float = 0.3,
        seed: int = 0,
        title: str = "sharp",
        factorized: bool = False,
        tile_tau: float | None = None,
        card_mode: str = "sample",
    ) -> None:
        actor, spec, net = _load_actor(policy)
        self.actor = actor
        self.ea = EvalActors(spec, net, None, device="cpu")
        self.gate = gate
        self.tau = float(tau)
        self.tile_mode = tile_mode
        self.tile_temp = float(tile_temp)
        self.rng = np.random.default_rng(seed)
        self._torch_rng = torch.Generator(device="cpu").manual_seed(int(seed))
        self.title = title
        self.factorized = factorized
        self.tile_tau = tile_tau
        self.card_mode = card_mode
        self.plays = 0
        self.card_counts: dict[int, int] = {}
        self.leaked_steps = 0
        self.total_steps = 0

    def __call__(self, obs) -> int:
        self.total_steps += 1
        vec = obs["vector"]
        # own_elixir is index 0 in SpatialObsBuilder vector (normalized [0, 1] for 0..10 elixir).
        if float(vec[0]) >= 0.999:
            self.leaked_steps += 1
        batch = self.ea.obs_batch(obs)
        with torch.inference_mode():
            dist = MaskedCategorical(self.actor.logits(batch).float(), batch.mask)
            u = torch.tensor([float(self.rng.random())], dtype=torch.float32)
            if self.factorized and self.tile_tau is not None:
                action = int(
                    factorized_tile_sharp_decode_batch(
                        dist.log_probs,
                        batch.mask,
                        gate=self.gate,
                        tau=self.tau,
                        tile_tau=self.tile_tau,
                        card_mode=self.card_mode,
                        uniforms=u,
                        generator=self._torch_rng,
                    ).item()
                )
            elif self.factorized:
                action = int(
                    sharp_factorized_decode_batch(
                        dist.log_probs,
                        batch.mask,
                        gate=self.gate,
                        tau=self.tau,
                    ).item()
                )
            else:
                action = int(
                    sharp_decode_batch(
                        dist.log_probs,
                        batch.mask,
                        gate=self.gate,
                        tau=self.tau,
                        tile_mode=self.tile_mode,
                        tile_temp=self.tile_temp,
                        uniforms=u,
                    ).item()
                )
        if action != NOOP:
            self.plays += 1
            slot = (action - 1) // (32 * 18)
            self.card_counts[slot] = self.card_counts.get(slot, 0) + 1
        return action


class TrackedCountingBot(CountingBot):
    """CountingBot that also tracks per-step full-elixir steps and card plays by name."""

    def __init__(self, act, title: str, *, cards: list[CardInfo] | None = None) -> None:
        super().__init__(act, title)
        self.leaked_steps = 0
        self.total_steps = 0
        self.cards_played: dict[str, int] = {}
        self._cards = cards

    def __call__(self, obs) -> int:
        self.total_steps += 1
        vec = obs["vector"]
        if float(vec[0]) >= 0.999:
            self.leaked_steps += 1
        action = super().__call__(obs)
        if action != NOOP and self._cards is not None:
            # own_hand_cards starts at index 2, 144 wide per slot (143 + 1 empty).
            slot = (action - 1) // (32 * 18)
            if 0 <= slot < 4:
                onehot = vec[2 + slot * 144 : 2 + (slot + 1) * 144]
                cid = int(np.argmax(onehot))
                if cid < len(self._cards):
                    cname = self._cards[cid].name
                    self.cards_played[cname] = self.cards_played.get(cname, 0) + 1
        return action


class TrackedSharpBot(SharpBot):
    """SharpBot that also records card-name play counts from ``own_hand_cards``."""

    def __init__(self, *args, cards: list[CardInfo] | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._cards = cards
        self.cards_played: dict[str, int] = {}

    def __call__(self, obs) -> int:
        action = super().__call__(obs)
        if action != NOOP and self._cards is not None:
            vec = obs["vector"]
            slot = (action - 1) // (32 * 18)
            if 0 <= slot < 4:
                onehot = vec[2 + slot * 144 : 2 + (slot + 1) * 144]
                cid = int(np.argmax(onehot))
                if cid < len(self._cards):
                    cname = self._cards[cid].name
                    self.cards_played[cname] = self.cards_played.get(cname, 0) + 1
        return action


def make_eval_bot(policy: Path, mode: str, seed: int, *, cards: list[CardInfo] | None = None):
    if mode == "sampled":
        bot = Learner.load_policy(policy, greedy=False)
        bot._rng = np.random.default_rng(seed)
        return TrackedCountingBot(bot, "sampled", cards=cards)
    if mode == "argmax":
        bot = Learner.load_policy(policy, greedy=True)
        bot._rng = np.random.default_rng(seed)
        return TrackedCountingBot(bot, "argmax", cards=cards)
    # mode syntax: "sharp:bernoulli:argmax" or "sharp:threshold_0.45:argmax" or "sharp:bernoulli:temp0.3"
    # "factorized:threshold_0.25" uses the factorized decoder (slot-marginal argmax, then tile).
    # "factorized_tile:bernoulli:0.2" keeps P(play) cadence, picks the card by marginal
    # probability, then samples the tile at temperature 0.2 (0 = argmax).
    if mode.startswith("factorized_tile"):
        parts = mode.split(":")
        gate_spec = parts[1] if len(parts) > 1 else "bernoulli"
        if gate_spec.startswith("threshold_"):
            gate, tau = "threshold", float(gate_spec.split("_", 1)[1])
        else:
            gate, tau = "bernoulli", 0.45
        return TrackedSharpBot(
            policy,
            gate=gate,
            tau=tau,
            tile_mode="argmax",
            tile_temp=0.3,
            seed=seed,
            title=mode,
            cards=cards,
            factorized=True,
            tile_tau=float(parts[2]) if len(parts) > 2 else 0.0,
            card_mode=parts[3] if len(parts) > 3 else "sample",
        )
    factorized = mode.startswith("factorized")
    parts = mode.split(":")
    gate_spec = parts[1] if len(parts) > 1 else "bernoulli"
    tile_spec = parts[2] if len(parts) > 2 else "argmax"
    if gate_spec.startswith("threshold_"):
        gate, tau = "threshold", float(gate_spec.split("_", 1)[1])
    else:
        gate, tau = "bernoulli", 0.45
    if tile_spec.startswith("temp"):
        tile_mode, tile_temp = "temp", float(tile_spec[4:])
    else:
        tile_mode, tile_temp = "argmax", 0.3
    return TrackedSharpBot(
        policy,
        gate=gate,
        tau=tau,
        tile_mode=tile_mode,
        tile_temp=tile_temp,
        seed=seed,
        title=mode,
        cards=cards,
        factorized=factorized,
    )


def eval_h2h(
    policy_a: Path,
    mode_a: str,
    policy_b: Path,
    mode_b: str,
    *,
    games: int = 50,
    base_seed: int = 20261209,
    seed_offset: int = 90_000,
    opponent_label: str = "bc_v2",
) -> dict:
    env = build_eval_env()
    cards = list(env.engine.cards())
    records: list[dict] = []
    try:
        for g in range(games):
            seat = "blue" if g % 2 == 0 else "red"
            seed = base_seed + seed_offset + g
            bot_a = make_eval_bot(policy_a, mode_a, seed, cards=cards)
            bot_b = make_eval_bot(policy_b, mode_b, seed + 1, cards=cards)
            if seat == "blue":
                battle = play_battle(env, bot_a, bot_b, seed=seed)
            else:
                battle = play_battle(env, bot_b, bot_a, seed=seed)
            records.append(
                {
                    "opponent": opponent_label,
                    "seat": seat,
                    "seed": seed,
                    "winner": battle.winner,
                    "crowns": list(battle.crowns),
                    "ticks": battle.ticks,
                    "plays": bot_a.plays,
                    "opp_plays": bot_b.plays,
                    "leaked_steps": bot_a.leaked_steps,
                    "total_steps": bot_a.total_steps,
                    "cards_played": bot_a.cards_played,
                }
            )
    finally:
        env.close()
    s = summarize(records)
    s["opp_cards_per_game"] = sum(r["opp_plays"] for r in records) / len(records) if records else 0.0
    print(
        f"  [H2H] {mode_a} vs {opponent_label}({mode_b}): "
        f"{s['wins']:2d}W-{s['losses']:2d}L-{s['draws']:2d}D "
        f"win={s['win_rate']:.0%} cards={s['cards_per_game']:.1f} "
        f"opp_cards={s['opp_cards_per_game']:.1f}",
        flush=True,
    )
    return {"mode_a": mode_a, "mode_b": mode_b, "summary": s, "games": records}


def eval_suite(policy: Path, mode: str, *, games: int = 50, base_seed: int = 20261209) -> dict:
    env = build_eval_env()
    cards = list(env.engine.cards())
    by_opp: dict[str, list[dict]] = {o: [] for o in OPPONENTS}
    try:
        for idx, opp in enumerate(OPPONENTS):
            for g in range(games):
                seat = "blue" if g % 2 == 0 else "red"
                seed = base_seed + idx * 10_000 + g
                bot = make_eval_bot(policy, mode, seed, cards=cards)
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
                        "ticks": battle.ticks,
                        "plays": bot.plays,
                        "leaked_steps": bot.leaked_steps,
                        "total_steps": bot.total_steps,
                        "cards_played": bot.cards_played,
                    }
                )
            s = summarize(by_opp[opp])
            print(
                f"  [{mode:25s}] vs {opp:7s}: {s['wins']:2d}W-{s['losses']:2d}L-{s['draws']:2d}D "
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


def export_worst5_losses(
    policy: Path,
    sharp_mode: str,
    suite_games: list[dict],
    h2h_bc_games: list[dict],
) -> list[dict]:
    """Export the 5 fastest/worst losses across bc_v2 argmax, patient, and defend."""
    REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    candidates: list[dict] = []
    for r in h2h_bc_games + [g for g in suite_games if g["opponent"] in ("patient", "defend")]:
        is_loss = (r["seat"] == "blue" and r["winner"] == RED) or (
            r["seat"] == "red" and r["winner"] == BLUE
        )
        if not is_loss:
            continue
        our_c = r["crowns"][0 if r["seat"] == "blue" else 1]
        their_c = r["crowns"][1 if r["seat"] == "blue" else 0]
        candidates.append({**r, "crown_deficit": their_c - our_c})

    # Sort by largest crown deficit first, then fastest loss (fewest ticks).
    candidates.sort(key=lambda r: (-r["crown_deficit"], r.get("ticks", 999999)))
    worst5 = candidates[:5]
    exported: list[dict] = []

    for idx, rec in enumerate(worst5, start=1):
        opp = rec["opponent"]
        path = REPLAY_DIR / f"worst{idx}_vs_{opp}_seed{rec['seed']}_{rec['seat']}.msgpack"
        env = build_eval_env()
        cards = list(env.engine.cards())
        try:
            bot_a = make_eval_bot(policy, sharp_mode, rec["seed"], cards=cards)
            if opp == "bc_v2":
                opp_player = make_eval_bot(BC_V2_POLICY, "argmax", rec["seed"] + 1, cards=cards)
            else:
                opp_player = opp
            if rec["seat"] == "blue":
                replay = play_battle(env, bot_a, opp_player, seed=rec["seed"], save_to=path)
            else:
                replay = play_battle(env, opp_player, bot_a, seed=rec["seed"], save_to=path)
            state = env.engine.state()
            our_idx = 0 if rec["seat"] == "blue" else 1
            opp_idx = 1 - our_idx
            our_tower_hp = [int(x) for x in state.players[our_idx].tower_hp]
            opp_tower_hp = [int(x) for x in state.players[opp_idx].tower_hp]
            opp_tower_max = [int(x) for x in state.players[opp_idx].tower_max_hp]
            opp_damage_taken = int(sum(opp_tower_max) - sum(opp_tower_hp))
        finally:
            env.close()

        cp = rec.get("cards_played", {})
        entry = {
            "rank": idx,
            "opponent": opp,
            "seed": rec["seed"],
            "seat": rec["seat"],
            "crowns": rec["crowns"],
            "ticks": rec.get("ticks"),
            "cards_played_total": rec["plays"],
            "hog_plays": cp.get("HogRider", 0),
            "cannon_plays": cp.get("Cannon", 0),
            "musketeer_plays": cp.get("Musketeer", 0),
            "cards_played": cp,
            "elixir_leak_step_frac": round(
                rec.get("leaked_steps", 0) / max(1, rec.get("total_steps", 1)), 4
            ),
            "our_final_tower_hp": our_tower_hp,
            "opp_final_tower_hp": opp_tower_hp,
            "opp_tower_damage_taken": opp_damage_taken,
            "path": str(path),
            "verified": list(replay.crowns) == rec["crowns"],
        }
        exported.append(entry)
        print(
            f"  exported {path.name}: crowns={entry['crowns']} ticks={entry['ticks']} "
            f"cards={entry['cards_played_total']} hog={entry['hog_plays']} "
            f"cannon={entry['cannon_plays']} leak={entry['elixir_leak_step_frac']:.3f}",
            flush=True,
        )
    return exported


def sweep_smoke() -> None:
    modes = [
        "sharp:threshold_0.30:argmax",
        "sharp:threshold_0.35:argmax",
        "sharp:threshold_0.45:argmax",
        "sharp:threshold_0.50:argmax",
        "sharp:bernoulli:argmax",
        "sharp:bernoulli:temp0.3",
    ]
    print(f"Sweeping sharp-play decoders on {SMOKE_CKPT} vs bc_v2(argmax) (50 games each)...", flush=True)
    results = []
    for mode in modes:
        res = eval_h2h(SMOKE_CKPT, mode, BC_V2_POLICY, "argmax", games=50, opponent_label="bc_v2")
        results.append(res)
    OUT_SMOKE_SHARP.parent.mkdir(parents=True, exist_ok=True)
    OUT_SMOKE_SHARP.write_text(json.dumps({"policy": str(SMOKE_CKPT), "results": results}, indent=2) + "\n")
    print(f"wrote {OUT_SMOKE_SHARP}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-smoke", action="store_true")
    parser.add_argument("--policy", default=str(LEAGUE_DIR))
    parser.add_argument("--sharp-mode", default="sharp:bernoulli:argmax")
    parser.add_argument("--games", type=int, default=50)
    parser.add_argument("--screen-all", action="store_true")
    args = parser.parse_args()

    if args.sweep_smoke:
        sweep_smoke()
        return

    started = time.monotonic()
    target = Path(args.policy)
    screen: list[dict] = []
    if args.screen_all and (target / "checkpoints").is_dir():
        ckpts = sorted((target / "checkpoints").iterdir())
        print(f"screening {len(ckpts)} checkpoints (20 games vs defend+patient under {args.sharp_mode})...", flush=True)
        env = build_eval_env()
        try:
            for ckpt in ckpts:
                if not (ckpt / "actor_critic" / "actor.safetensors").is_file():
                    continue
                wins, plays = 0, []
                for idx, opp in enumerate(("defend", "patient")):
                    for g in range(10):
                        seat = "blue" if g % 2 == 0 else "red"
                        seed = 60_000 + idx * 100 + g
                        bot = make_eval_bot(ckpt, args.sharp_mode, seed)
                        b = play_battle(env, bot, opp, seed=seed) if seat == "blue" else play_battle(env, opp, bot, seed=seed)
                        if (seat == "blue" and b.winner == BLUE) or (seat == "red" and b.winner == RED):
                            wins += 1
                        plays.append(bot.plays)
                screen.append({"checkpoint": str(ckpt), "wins": wins, "games": 20, "win_rate": wins / 20, "cards": float(np.mean(plays))})
                print(f"  {ckpt.name}: {wins}/20 ({wins*5}%) cards/game={np.mean(plays):.1f}", flush=True)
        finally:
            env.close()
        if screen:
            best = max(screen, key=lambda r: (r["win_rate"], -abs(r["cards"] - 44.0)))
            target = Path(best["checkpoint"])
            print(f"selected best checkpoint: {target}", flush=True)

    print(f"\nBenchmarking {target} ({args.games} games/bot, sampled + {args.sharp_mode})...", flush=True)
    sampled = eval_suite(target, "sampled", games=args.games)
    sharp = eval_suite(target, args.sharp_mode, games=args.games)

    print("\nHead-to-head vs frozen bc_v2(argmax) and ppo_v1_smoke...", flush=True)
    h2h_bc = eval_h2h(target, args.sharp_mode, BC_V2_POLICY, "argmax", games=args.games, seed_offset=90_000, opponent_label="bc_v2")
    h2h_smoke = eval_h2h(target, args.sharp_mode, SMOKE_CKPT, args.sharp_mode, games=args.games, seed_offset=120_000, opponent_label="ppo_v1_smoke")

    print("\nExporting Worst-5 Loss Triage Pack...", flush=True)
    worst5 = export_worst5_losses(target, args.sharp_mode, sharp["games"], h2h_bc["games"])

    report = {
        "evaluated_policy": str(target),
        "sharp_mode": args.sharp_mode,
        "screen": screen,
        "sampled": sampled,
        "sharp": sharp,
        "h2h_vs_bc_v2_argmax": h2h_bc,
        "h2h_vs_ppo_v1_smoke": h2h_smoke,
        "worst5_losses": worst5,
        "seconds": round(time.monotonic() - started, 1),
    }
    OUT_LEAGUE_EVAL.parent.mkdir(parents=True, exist_ok=True)
    OUT_LEAGUE_EVAL.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {OUT_LEAGUE_EVAL}", flush=True)


if __name__ == "__main__":
    main()
