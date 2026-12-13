"""Dry-run check of artifacts/live_bot/ppo_v2_5158528 inside RoyaleBot.

1. Builds royalebot.bridge.Bridge on the exported bot folder (the exact load path
   royalebot-play uses: Learner.load_env + Bot.load + policy.json env_spec).
2. Feeds a synthetic RoyaleViser Frame through Bridge.step to prove the frame->state->
   action->play path works without a phone.
3. Plays one full battle per decoder on CPU and reports per-decision inference latency
   (ms) and card plays (non-NOOP actions):
     - "royalebot-default" : Bot.load(greedy=False) -> stochastic sampling (what
       royalebot-play does without --greedy)
     - "sharp_tau025"      : the hog26 plugin injected via EvalActors release_mode
     - "argmax"            : Bot.load(greedy=True) -> the mode that froze at 0.0 cards/game

Run from the repository root::

    .venv/bin/python -m hog26.live_bot_dryrun
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import msgspec
import numpy as np
import torch
from royalegym.action import NOOP
from royalelearn import Learner
from royalelearn import config as cfg
from royalelearn.api.rollout import EnvSpec
from royalelearn.ladder.actors import EvalActors
from royalelearn.ladder.snapshots import _decode_tensors
from royalelearn.learn.nets import build_actor
from royalelearn.learner import _bot_files
from royaleviser.model import Frame, Player

from royalebot.bridge import Bridge

BOT_DIR = Path("artifacts/live_bot/ppo_v2_5158528")
OUT = Path("artifacts/live_bot/ppo_v2_5158528/dryrun_report.json")
SEED = 20261210


def _load_actor(bot_dir: Path):
    record_file, weights = _bot_files(bot_dir)
    record = msgspec.json.decode(record_file.read_bytes())
    spec = msgspec.convert(record["env_spec"], EnvSpec)
    net = msgspec.convert(record["net"], cfg.NetConfig)
    actor = build_actor(spec, net)
    state = _decode_tensors(weights.read_bytes(), "cpu")
    if state and all(name.startswith("actor.") for name in state):
        state = {name.removeprefix("actor."): value for name, value in state.items()}
    actor.load_state_dict(state)
    actor.eval()
    return actor, spec, net


class TimedBot:
    """Wraps a callable(obs)->int, timing each decision and counting card plays."""

    def __init__(self, fn) -> None:
        self._fn = fn
        self.plays = 0
        self.calls = 0
        self.latencies_ms: list[float] = []

    def __call__(self, obs) -> int:
        t0 = time.perf_counter()
        action = int(self._fn(obs))
        self.latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        self.calls += 1
        if action != NOOP:
            self.plays += 1
        return action


def synthetic_frame(team: int = 0, tick: int = 0) -> Frame:
    """A minimal battle-start frame: full hands, no units, local_team set."""
    players = []
    for t in (0, 1):
        players.append(
            Player(
                team=t,
                elixir_milli=5000,
                elixir_known=True,
                hand=["HogRider", "Fireball", "Musketeer", "Skeletons"],
                hand_known=True,
                next_card="Cannon",
                cycle=[],
                deck=["HogRider", "Musketeer", "IceGolemite", "Cannon",
                      "Fireball", "Log", "Skeletons", "IceSpirits"],
                deck_known=True,
                crowns=0,
                tower_hp=[2400, 2200, 2200],
                tower_max_hp=[2400, 2200, 2200],
                king_active=False,
            )
        )
    return Frame(
        tick=tick, tick_ms=50, units_per_tile=1000, players=players, units=[],
        spells=[], overtime=False, game_over=False, winner=-1, crowns=[0, 0],
        meta={"local_team": team},
    )


def main() -> None:
    report: dict = {"bot_dir": str(BOT_DIR), "torch": torch.__version__}

    # 1+2. RoyaleBot Bridge load + synthetic frame path.
    bridge = Bridge(BOT_DIR, team=0, greedy=False)
    report["bridge_loaded"] = True
    report["decision_ticks"] = bridge.decision_ticks
    frame = synthetic_frame(team=0, tick=0)
    plays_seen = []
    hand_cycle = ["HogRider", "Fireball", "Musketeer", "Skeletons", "IceSpirits", "Log"]
    for i, tick in enumerate(range(0, 600, bridge.decision_ticks)):
        frame = synthetic_frame(team=0, tick=tick)
        # Vary the hand so each in-flight play registers as "played" and the bot keeps deciding.
        frame.players[0].hand = hand_cycle[i % len(hand_cycle):][:4] or hand_cycle[:4]
        play = bridge.step(frame)
        if play is not None:
            plays_seen.append({"tick": play.tick, "card": play.card, "slot": play.hand_slot})
    report["synthetic_frame_plays"] = plays_seen[:5]
    report["synthetic_frame_play_count"] = len(plays_seen)

    # 3. One battle per decoder on CPU.
    from royalegym import play_battle

    actor, spec, net = _load_actor(BOT_DIR)
    env = Learner.load_env(BOT_DIR)

    def make_default():
        from royalelearn.learner import Bot as RLBot
        # Exactly what royalebot's Bridge does: Bot.load(greedy=False) -> stochastic sampling.
        bot = RLBot.load(BOT_DIR, greedy=False)
        bot._rng = np.random.default_rng(SEED)
        return TimedBot(bot)

    def make_sharp():
        act = EvalActors(
            spec, net, None, release_mode="plugin:hog26.sharp_decode:sharp_tau025"
        ).policy(actor)
        rng = np.random.default_rng(SEED)
        return TimedBot(lambda obs: act(obs, float(rng.random()), rng))

    def make_argmax():
        from royalelearn.learner import Bot as RLBot
        bot = RLBot.load(BOT_DIR, greedy=True)
        return TimedBot(bot)

    makers = {"royalebot-default": make_default, "sharp_tau025": make_sharp, "argmax": make_argmax}
    report["battles"] = {}
    for name, make in makers.items():
        bot = make()
        t0 = time.perf_counter()
        battle = play_battle(env, bot, "random", seed=SEED)
        wall = time.perf_counter() - t0
        lat = sorted(bot.latencies_ms)
        report["battles"][name] = {
            "winner": int(battle.winner),
            "card_plays": bot.plays,
            "decisions": bot.calls,
            "cards_per_game": bot.plays,
            "wall_s": round(wall, 2),
            "latency_ms_mean": round(float(np.mean(lat)), 3) if lat else None,
            "latency_ms_p50": round(float(np.median(lat)), 3) if lat else None,
            "latency_ms_p95": round(float(np.percentile(lat, 95)), 3) if lat else None,
            "latency_ms_max": round(float(np.max(lat)), 3) if lat else None,
        }
        print(f"{name}: winner={battle.winner} plays={bot.plays} decisions={bot.calls} "
              f"latency p50={report['battles'][name]['latency_ms_p50']}ms "
              f"p95={report['battles'][name]['latency_ms_p95']}ms", flush=True)

    OUT.write_text(json.dumps(report, indent=2))
    print(f"report written to {OUT}")


if __name__ == "__main__":
    main()