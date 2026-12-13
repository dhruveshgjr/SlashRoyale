"""Classic 2.6 Hog BC environment helpers shared by bc_v3 dataset build, training and eval.

``build_env_26`` is a TOP-LEVEL function (royalelearn's ``Learner`` rebuilds environments by
dotted name, so nested functions are refused). It is the exact 2-Evo env
(``EVO_CARDS_26 = (Cannon, Skeletons)``) used by eval, PPO and the live bot.
"""

from __future__ import annotations

from pathlib import Path

from royalegym import make_env

from .arena import EVO_CARDS_26
from .deck import DECK


def build_env_26():
    """Classic 2.6 with Evo Cannon + Evo Skeletons — the bc_v3 / ppo_v3 / live env."""
    return make_env(deck=DECK, evolved=EVO_CARDS_26)


def make_learner_26(device: str = "cpu", save_dir: str | Path = "artifacts/bc_v3/run"):
    """The learner whose network ``bc_v3`` trains, on the exact 2-Evo env."""
    from royalelearn import Learner

    return Learner(
        build_env_26,
        n_envs=1,
        device=device,
        save_dir=Path(save_dir),
        seed=0,
        trunk_channels=32,
        trunk_blocks=2,
    )
