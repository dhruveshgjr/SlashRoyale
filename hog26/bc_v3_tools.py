"""Shared evaluation + calibration tools for ``bc_v3``.

The bot wrapper here supports three decode families with an optional NOOP logit
bias (the calibration knob used by ``bc_v2_cal``/``bc_v3_cal``):

* ``sampled``  — sample the (biased) masked distribution;
* ``argmax``   — joint argmax over all actions;
* ``joint:threshold_T`` / ``joint:bernoulli`` — two-stage sharp decode, argmax tile;
* ``factorized:threshold_T`` / ``factorized:bernoulli`` — gate on P(play), pick the
  highest-marginal card slot first, then its best tile (fixes spell/building dilution).

It records per-card play counts, per-card placement tiles and high-elixir (>= 4)
decision stats so the strict 8-card health gate can be reported from one run.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import msgspec
import numpy as np
import torch
from royalegym import play_battle
from royalegym.action import NOOP
from royalegym.protocol import CardInfo
from royalelearn import config as cfg
from royalelearn.api.rollout import EnvSpec
from royalelearn.ladder.actors import EvalActors
from royalelearn.ladder.snapshots import _decode_tensors
from royalelearn.learn.distribution import MaskedCategorical
from royalelearn.learn.nets import build_actor
from royalelearn.learner import _bot_files

from .eval_ppo_v2 import OPPONENTS, build_eval_env
from .sharp_decode import (
    factorized_tile_sharp_decode_batch,
    sharp_decode_batch,
    sharp_factorized_decode_batch,
)

NX = 18
TILES = N_SLOTS = 576
DECK = (
    "HogRider", "Musketeer", "IceGolemite", "Cannon",
    "Fireball", "Log", "Skeletons", "IceSpirits",
)
BLUE, RED, DRAW = 0, 1, 2


def load_actor(policy: Path):
    """Load a native royalelearn actor artifact (no Learner/env needed)."""
    record_file, weights = _bot_files(Path(policy))
    record = msgspec.json.decode(record_file.read_bytes())
    spec = msgspec.convert(record["env_spec"], EnvSpec)
    net = msgspec.convert(record["net"], cfg.NetConfig)
    actor = build_actor(spec, net)
    state = _decode_tensors(weights.read_bytes(), "cpu")
    if state and all(k.startswith("actor.") for k in state):
        state = {k.removeprefix("actor."): v for k, v in state.items()}
    actor.load_state_dict(state)
    actor.eval()
    return actor, spec, net


class TrackedBot:
    """A deterministic per-battle bot with calibration + full play/til e tracking."""

    def __init__(
        self,
        policy: Path,
        *,
        mode: str = "factorized:threshold_0.25",
        noop_bias: float = 0.0,
        seed: int = 0,
        cards: list[CardInfo] | None = None,
    ) -> None:
        self.mode = mode
        self.noop_bias = float(noop_bias)
        self.policy = str(policy)
        actor, spec, net = load_actor(policy)
        self.actor = actor
        self.ea = EvalActors(spec, net, None, device="cpu")
        self.rng = np.random.default_rng(seed)
        self._torch_rng = torch.Generator(device="cpu").manual_seed(int(seed))
        self.cards = cards
        self.plays: Counter[str] = Counter()
        self.tiles: dict[str, Counter] = defaultdict(Counter)
        self.gate_plays = 0
        self.decisions = 0
        self.hi_elixir_decisions = 0
        self.hi_elixir_plays: Counter[str] = Counter()
        self.hi_elixir_slot_mass: dict[str, list[float]] = defaultdict(list)
        self.hi_elixir_tile_max: dict[str, list[float]] = defaultdict(list)
        self._parse_mode(mode)

    def _parse_mode(self, mode: str) -> None:
        parts = mode.split(":")
        self.family = parts[0]
        if self.family.startswith("factorized_tile"):
            self.family = "factorized_tile"
        elif self.family.startswith("factorized"):
            self.family = "factorized"
        elif self.family.startswith("joint"):
            self.family = "joint"
        gate = parts[1] if len(parts) > 1 else "threshold_0.25"
        if gate.startswith("threshold_"):
            self.gate, self.tau = "threshold", float(gate.split("_", 1)[1])
        else:
            self.gate, self.tau = "bernoulli", 0.45
        # Third component is the tile temperature, fourth the card mode for factorized_tile.
        self.tile_tau = float(parts[2]) if len(parts) > 2 else 0.0
        self.card_mode = parts[3] if len(parts) > 3 else "sample"

    def _logits(self, obs):
        batch = self.ea.obs_batch(obs)
        with torch.inference_mode():
            logits = self.actor.logits(batch).float()
            logits[:, NOOP] += self.noop_bias
            log_probs = torch.log_softmax(logits.masked_fill(~batch.mask, -1e9), dim=-1)
        return log_probs, batch.mask

    def __call__(self, obs) -> int:
        self.decisions += 1
        vec = obs["vector"]
        hi = float(vec[0]) >= 0.4  # own_elixir / 10 >= 0.4
        if hi:
            self.hi_elixir_decisions += 1
        log_probs, mask = self._logits(obs)
        if self.family == "sampled":
            probs = log_probs.exp()
            action = int(torch.multinomial(probs, 1, generator=self._torch_rng).item())
        elif self.family == "argmax":
            action = int(log_probs.argmax(dim=-1).item())
        elif self.family == "factorized_tile":
            u = torch.tensor([float(self.rng.random())], dtype=torch.float32)
            action = int(
                factorized_tile_sharp_decode_batch(
                    log_probs,
                    mask,
                    gate=self.gate,
                    tau=self.tau,
                    tile_tau=self.tile_tau,
                    card_mode=self.card_mode,
                    uniforms=u,
                    generator=self._torch_rng,
                ).item()
            )
        else:
            u = torch.tensor([float(self.rng.random())], dtype=torch.float32)
            if self.family == "factorized":
                action = int(
                    sharp_factorized_decode_batch(
                        log_probs, mask, gate=self.gate, tau=self.tau, uniforms=u
                    ).item()
                )
            else:
                action = int(
                    sharp_decode_batch(
                        log_probs, mask, gate=self.gate, tau=self.tau,
                        tile_mode="argmax", uniforms=u,
                    ).item()
                )
        if action != NOOP:
            self.gate_plays += 1
            self._track(action, vec, hi, log_probs, mask)
        return action

    def _track(self, action, vec, hi, log_probs, mask) -> None:
        slot = (action - 1) // TILES
        rest = (action - 1) % TILES
        y_idx, x_idx = divmod(rest, NX)
        name = f"slot{slot}"
        if self.cards is not None and 0 <= slot < 4:
            onehot = vec[2 + slot * 144 : 2 + (slot + 1) * 144]
            cid = int(np.argmax(onehot))
            if cid < len(self.cards):
                name = self.cards[cid].name
        self.plays[name] += 1
        self.tiles[name][(x_idx, y_idx)] += 1
        if hi:
            self.hi_elixir_plays[name] += 1
            if 0 <= slot < 4:
                probs = log_probs[0, 1:].exp() * mask[0, 1:].float()
                mass = probs.view(4, TILES)[slot]
                if mass.numel():
                    self.hi_elixir_slot_mass[name].append(float(mass.sum()))
                    self.hi_elixir_tile_max[name].append(float(mass.max()))


def _summarize(rows: list[dict]) -> dict:
    games = len(rows)
    wins = sum(
        (r["seat"] == "blue" and r["winner"] == BLUE)
        or (r["seat"] == "red" and r["winner"] == RED)
        for r in rows
    )
    losses = sum(
        (r["seat"] == "blue" and r["winner"] == RED)
        or (r["seat"] == "red" and r["winner"] == BLUE)
        for r in rows
    )
    return {
        "games": games,
        "wins": wins,
        "losses": losses,
        "draws": games - wins - losses,
        "win_rate": round(wins / max(1, games), 4),
        "cards_per_game": round(sum(r["plays"] for r in rows) / max(1, games), 2),
    }


def run_games(
    policy: Path,
    *,
    mode: str = "factorized:threshold_0.25",
    noop_bias: float = 0.0,
    opponents=OPPONENTS,
    games_per_opp: int = 5,
    base_seed: int = 20261211,
    env=None,
) -> dict:
    """Run the bot over the suite; return per-bot + aggregate card/ tile stats."""
    own_env = env is None
    if own_env:
        env = build_eval_env()
    cards = list(env.engine.cards())
    by_opp: dict[str, list[dict]] = {o: [] for o in opponents}
    plays: Counter[str] = Counter()
    tiles: dict[str, Counter] = defaultdict(Counter)
    hi_plays: Counter[str] = Counter()
    hi_slot_mass: dict[str, list[float]] = defaultdict(list)
    hi_tile_max: dict[str, list[float]] = defaultdict(list)
    hi_decisions = 0
    try:
        for idx, opp in enumerate(opponents):
            for g in range(games_per_opp):
                seat = "blue" if g % 2 == 0 else "red"
                seed = base_seed + idx * 10_000 + g
                bot = TrackedBot(
                    policy, mode=mode, noop_bias=noop_bias, seed=seed, cards=cards
                )
                if seat == "blue":
                    battle = play_battle(env, bot, opp, seed=seed)
                else:
                    battle = play_battle(env, opp, bot, seed=seed)
                by_opp[opp].append({"seat": seat, "winner": battle.winner,
                                    "plays": bot.gate_plays, "ticks": battle.ticks})
                plays.update(bot.plays)
                for name, t in bot.tiles.items():
                    tiles[name].update(t)
                hi_plays.update(bot.hi_elixir_plays)
                hi_decisions += bot.hi_elixir_decisions
                for name, vals in bot.hi_elixir_slot_mass.items():
                    hi_slot_mass[name].extend(vals)
                for name, vals in bot.hi_elixir_tile_max.items():
                    hi_tile_max[name].extend(vals)
    finally:
        if own_env:
            env.close()
    total = sum(plays.values())
    games = sum(len(v) for v in by_opp.values())
    per_card = {c: plays.get(c, 0) for c in DECK}
    top_tiles = {
        c: [{"xy": list(xy), "n": n} for xy, n in tiles[c].most_common(5)]
        for c in ("Cannon", "Musketeer", "Fireball", "HogRider")
    }
    return {
        "policy": str(policy),
        "mode": mode,
        "noop_bias": noop_bias,
        "opponents": {o: _summarize(v) for o, v in by_opp.items()},
        "total": _summarize([r for v in by_opp.values() for r in v]),
        "total_plays": total,
        "cards_per_game": round(total / max(1, games), 2),
        "per_card_plays": per_card,
        "per_card_per_game": {c: round(n / max(1, games), 2) for c, n in per_card.items()},
        "top_tiles": top_tiles,
        "hi_elixir": {
            "decisions": hi_decisions,
            "plays": {c: hi_plays.get(c, 0) for c in DECK},
            "slot_mass": {
                c: round(float(np.mean(hi_slot_mass[c])), 4) if hi_slot_mass[c] else 0.0
                for c in DECK
            },
            "tile_max_frac": {
                c: round(float(np.mean(hi_tile_max[c])), 4) if hi_tile_max[c] else 0.0
                for c in DECK
            },
        },
    }
