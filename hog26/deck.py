"""The deck this pilot plays, in the engine's and the replay dataset's names.

Classic 2.6 Hog, base forms only:

    Hog Rider, Musketeer, Ice Golem, Cannon, Fireball, Log, Skeletons, Ice Spirits

The engine calls three of those ``IceGolemite``, ``Log`` and ``IceSpirits``; the
IL_Replay dataset uses slugs such as ``ice-golem`` and ``the-log``.  Both spellings
live here so the scanner and the environment cannot drift apart.
"""

from __future__ import annotations

#: The eight cards as RoyaleSim's catalogue names them.
DECK = (
    "HogRider",
    "Musketeer",
    "IceGolemite",
    "Cannon",
    "Fireball",
    "Log",
    "Skeletons",
    "IceSpirits",
)

#: The same deck as IL_Replay ``card_key`` slugs, before any ``-ev1`` / ``-hero`` form suffix.
REPLAY_KEYS = frozenset(
    {
        "hog-rider",
        "musketeer",
        "ice-golem",
        "cannon",
        "fireball",
        "the-log",
        "skeletons",
        "ice-spirit",
    }
)

#: The four cards Classic 2.6 can evolve; used for the evolution summary.
EVOLVABLE_REPLAY_KEYS = frozenset({"skeletons", "ice-spirit", "cannon", "musketeer"})
#: The same four in engine spelling, for an evolution-enabled environment.
EVO_CARDS = ("Cannon", "Skeletons", "Musketeer", "IceSpirits")


def build_env_v2():
    """Classic 2.6 with all four evolutions enabled on both seats.

    ``make_env``'s native ``evolved`` argument loads Evo Cannon, Evo Skeletons,
    Evo Musketeer and Evo Ice Spirits through ``MatchSetup.forms``.  Heroes stay
    in base form because the action parser has no ability buttons.
    """
    from royalegym import make_env

    return make_env(deck=DECK, evolved=EVO_CARDS)


def make_learner_v2(device: str = "cpu"):
    """The learner whose network ``bc_v2`` trains, on the evolution-enabled env."""
    from pathlib import Path

    from royalelearn import Learner

    return Learner(
        build_env_v2,
        n_envs=1,
        device=device,
        save_dir=Path("artifacts/bc_v2/run"),
        seed=0,
        trunk_channels=32,
        trunk_blocks=2,
    )


def build_env():
    """The environment a learner and every evaluation battle use.

    Both seats get Classic 2.6.  Replays replace the deal per match anyway, and a
    scripted opponent plays the same eight cards on the red seat.
    """
    from royalegym import make_env

    return make_env(deck=DECK)
