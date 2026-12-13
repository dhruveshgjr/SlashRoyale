"""Evo Classic 2.6 training arena and mixed-deck curriculum for Stage 1 PPO.

Learner always plays Classic 2.6 Hog with Evo Cannon + Evo Skeletons (matching
the 2,090 UC winning sides on the default November card table
``cards-160635007-20261103.2``). Pool and scripted opponents draw from
``FIELD_DECKS`` (Hog Mirror + Giant Beatdown + Log Bait + Golem Beatdown +
PEKKA Bridge Spam) while mirror slots play Classic 2.6 Evo vs Classic 2.6 Evo.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from royalegym import make_env
from royalegym.protocol import CardInfo, MatchSetup, ShuffleMode
from royalegym.state_mutator import DeckCurriculumStateMutator
from royalelearn.rewards import default_potential_reward

from .deck import DECK

#: The two evolution slots for Classic 2.6 in Stage 1 PPO.
EVO_CARDS_26: tuple[str, ...] = ("Cannon", "Skeletons")

#: Opponent field decks for pool and scripted battles (8 meta archetypes).
#: Listing Classic 2.6 twice keeps Hog Mirror representation healthy alongside the 7 other decks.
FIELD_DECKS: tuple[tuple[str, ...], ...] = (
    DECK,  # 1. Classic 2.6 Hog Mirror
    DECK,
    ("Giant", "Prince", "DarkPrince", "MegaMinion", "ElectroWizard", "Miner", "Zap", "Fireball"),  # 2. Giant Double Prince
    ("GoblinBarrel", "Princess", "Knight", "GoblinGang", "InfernoTower", "Rocket", "Log", "IceSpirits"),  # 3. Classic Log Bait
    ("Golem", "DarkWitch", "BabyDragon", "MegaMinion", "RageBarbarian", "Lightning", "BarbLog", "Tornado"),  # 4. Golem Beatdown
    ("Pekka", "BattleRam", "Assassin", "ElectroWizard", "Ghost", "Minions", "Poison", "Zap"),  # 5. PEKKA Bridge Spam
    ("LavaHound", "Balloon", "MegaMinion", "Minions", "Barbarians", "Tombstone", "Fireball", "Zap"),  # 6. LavaLoon Beatdown
    ("Graveyard", "IceWizard", "BabyDragon", "Knight", "Tombstone", "Poison", "BarbLog", "Tornado"),  # 7. Splashyard (Graveyard)
    ("Xbow", "Tesla", "Archer", "Knight", "Skeletons", "IceSpirits", "Fireball", "Log"),  # 8. X-Bow 3.0 Siege
)


class EvoDeckCurriculumStateMutator(DeckCurriculumStateMutator):
    """``DeckCurriculumStateMutator`` that also enables evolutions for Classic 2.6 seats."""

    def __init__(
        self,
        deck: Sequence[str],
        *,
        evolved: Sequence[str] = EVO_CARDS_26,
        p: float = 1.0,
        seat: str = "either",
        mirror_p: float = 0.0,
        pool: Sequence[Sequence[str]] | None = None,
        shuffle: int = ShuffleMode.INDEPENDENT,
    ) -> None:
        super().__init__(
            deck, p=p, seat=seat, mirror_p=mirror_p, pool=pool, shuffle=shuffle
        )
        self.evolved = tuple(evolved)

    def config(self) -> dict[str, object]:
        return {**super().config(), "evolved": list(self.evolved)}

    def build(self, rng: np.random.Generator, cards: Sequence[CardInfo]) -> MatchSetup:
        base = super().build(rng, cards)
        evo_set = set(self.evolved)
        own_ids, _ = self._resolve(cards)
        forms: list[list[int]] = []
        for team_deck in base.decks:
            if list(team_deck) == list(own_ids):
                forms.append([1 if cards[cid].name in evo_set else 0 for cid in team_deck])
            else:
                forms.append([0] * len(team_deck))
        return MatchSetup(decks=base.decks, shuffle=base.shuffle, forms=forms)


def build_ppo_env():
    """Evolution-enabled Classic 2.6 env (Evo Cannon + Evo Skeletons) with potential shaping."""
    return make_env(
        reward=default_potential_reward(),
        deck=DECK,
        evolved=EVO_CARDS_26,
    )
