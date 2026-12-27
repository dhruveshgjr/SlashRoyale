"""League-4 faithful RoyaleSim environment factory (per-seat Evos + Heroes).

Reuses the installed ``royalesim 0.1.73`` + ``royalegym 0.1.38`` Lego stack
without modifying any protected checkpoint or engine files.

Fixes the 5 simulation fidelity gaps discovered in
``artifacts/PHASE2_SIM_UPGRADE_AUDIT.md``:
  1. Independent per-seat Evolutions (non-mirror opponents play real Evos).
  2. Independent per-seat Heroes + ``TileActionParser(ability_buttons=True)``.
  3. Explicit client profile (default ``"16.635"`` matching live Null's Royale;
     also supports ``"17.456"`` / ``"17.456-20261207"``).
  4. Real recurring League-4 boss decks extracted from 98 clean live matches
     (including ``Graveyard``, ``GoblinDrill``, ``Bowler+GiantSkeleton+Ram``,
     ``Giant+ZapMachine+Rage``, ``Lightning+Cannon+MinionGiant``).
  5. Ready for multi-personality opponent pools instead of one passive bot.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from hog26.firstlight_bridge import HOG_DECK_NAMES

DEFAULT_CLIENT = "16.635"
DEFAULT_COMMAND_DELAY_TICKS = 20
DEFAULT_DECISION_MS = 250


@dataclass(frozen=True)
class DeckSpec:
    """One seat's 8-card deck plus its own independent Evo and Hero slots."""

    name: str
    cards: tuple[str, ...]
    evolved: tuple[str, ...] = ()
    heroes: tuple[str, ...] = ()


# Our live Hog 2.6 presets (only the Hero slot differs).
HOG26_BASE = DeckSpec(
    name="hog26_base",
    cards=tuple(HOG_DECK_NAMES),
    evolved=("Skeletons", "Cannon"),
    heroes=(),
)

HOG26_HERO_IG = DeckSpec(
    name="hog26_hero_ig",
    cards=tuple(HOG_DECK_NAMES),
    evolved=("Skeletons", "Cannon"),
    heroes=("IceGolemite",),
)

HOG26_HERO_MUSK = DeckSpec(
    name="hog26_hero_musk",
    cards=tuple(HOG_DECK_NAMES),
    evolved=("Skeletons", "Cannon"),
    heroes=("Musketeer",),
)

# Exact recurring League-4 killer decks from n=98 clean live matches
# (see artifacts/PHASE2_SIM_UPGRADE_AUDIT.md).
LEAGUE4_BOSS_DECKS: dict[str, DeckSpec] = {
    "hog_mirror": DeckSpec(
        name="hog_mirror",
        cards=tuple(HOG_DECK_NAMES),
        evolved=("Skeletons", "Cannon"),
        heroes=("IceGolemite",),
    ),
    # 2W-4L (33.3%, n=6) — most common recurring League-4 opponent deck.
    "l4_bowler_gs_ram": DeckSpec(
        name="l4_bowler_gs_ram",
        cards=("Arrows", "Assassin", "BattleRam", "Bowler",
               "GiantSkeleton", "MiniSparkys", "RageBarbarian", "WitchMother"),
        evolved=("BattleRam", "RageBarbarian"),
        heroes=("Bowler",),
    ),
    # 0W-3L (0.0%, n=3)
    "l4_giant_sparky_rage": DeckSpec(
        name="l4_giant_sparky_rage",
        cards=("AngryBarbarians", "ElectroWizard", "Giant", "Heal",
               "MiniPekka", "Rage", "Zap", "ZapMachine"),
        evolved=("AngryBarbarians",),
        heroes=("Giant",),
    ),
    # 0W-3L (0.0%, n=3)
    "l4_ram_ewiz_hut": DeckSpec(
        name="l4_ram_ewiz_hut",
        cards=("Arrows", "Assassin", "BattleRam", "ElectroWizard",
               "FirespiritHut", "GiantSkeleton", "Heal", "RageBarbarian"),
        evolved=("BattleRam", "RageBarbarian"),
        heroes=("ElectroWizard",),
    ),
    # 0W-3L (0.0%, n=3) — Graveyard overall is 0W-6L (0.0%).
    "l4_gy_huts_poison": DeckSpec(
        name="l4_gy_huts_poison",
        cards=("BarbLog", "FirespiritHut", "GoblinHut", "Graveyard",
               "IceWizard", "Knight", "Poison", "Skeletons"),
        evolved=("Skeletons", "Knight"),
        heroes=("IceWizard",),
    ),
    # 0W-2L (0.0%, n=2) — Cannon 10.0%, Knight 14.3%, Lightning 30.0%.
    "l4_lightning_cannon_mg": DeckSpec(
        name="l4_lightning_cannon_mg",
        cards=("BarbLog", "Bats", "Cannon", "IceWizard",
               "Knight", "Lightning", "MinionGiant", "Skeletons"),
        evolved=("Cannon", "Bats"),
        heroes=("Knight",),
    ),
    # 0W-2L (0.0%, n=2)
    "l4_pekka_bridge": DeckSpec(
        name="l4_pekka_bridge",
        cards=("Assassin", "BattleRam", "ElectroWizard", "EliteArcher",
               "Fireball", "Ghost", "Pekka", "Zap"),
        evolved=("Pekka", "BattleRam"),
        heroes=("ElectroWizard",),
    ),
    # GoblinDrill overall is 0W-5L (0.0%).
    "l4_goblin_drill": DeckSpec(
        name="l4_goblin_drill",
        cards=("GoblinDrill", "Poison", "Knight", "BombTower",
               "Fireball", "Skeletons", "Log", "IceSpirits"),
        evolved=("GoblinDrill", "Knight"),
        heroes=(),
    ),
    # Additional real League-4 loss decks (n=98 clean audit) — brings pool to 16.
    "l4_golem_angrybarbs_hut": DeckSpec(
        name="l4_golem_angrybarbs_hut",
        cards=("AngryBarbarians", "BarbLog", "Berserker", "ElectroWizard",
               "FirespiritHut", "Golem", "MovingCannon", "Zap"),
        evolved=("AngryBarbarians",),
        heroes=("Berserker",),
    ),
    "l4_drill_cannon_snowball": DeckSpec(
        name="l4_drill_cannon_snowball",
        cards=("BarbLog", "Cannon", "ElectroWizard", "GoblinDrill",
               "IceSpirits", "Poison", "Rascals", "Snowball"),
        evolved=("GoblinDrill", "Cannon"),
        heroes=("ElectroWizard",),
    ),
    "l4_gg_sparky_rage": DeckSpec(
        name="l4_gg_sparky_rage",
        cards=("Bats", "DarkPrince", "Firecracker", "GoblinGiant",
               "Log", "Prince", "Rage", "ZapMachine"),
        evolved=("Bats", "Firecracker"),
        heroes=("DarkPrince",),
    ),
    "l4_lumberloon_bowler_freeze": DeckSpec(
        name="l4_lumberloon_bowler_freeze",
        cards=("BabyDragon", "Balloon", "BarbLog", "Bowler",
               "ElectroDragon", "Freeze", "RageBarbarian", "Tornado"),
        evolved=("BabyDragon", "RageBarbarian"),
        heroes=("Bowler",),
    ),
    "l4_mk_miner_valk_witch": DeckSpec(
        name="l4_mk_miner_valk_witch",
        cards=("DarkPrince", "MegaKnight", "Miner", "MiniPekka",
               "Princess", "Valkyrie", "Witch", "Wizard"),
        evolved=("MegaKnight", "Witch"),
        heroes=("Valkyrie",),
    ),
    "l4_giant_gy_bowler_witch": DeckSpec(
        name="l4_giant_gy_bowler_witch",
        cards=("Arrows", "Bowler", "Giant", "Graveyard",
               "MiniPekka", "Minions", "Snowball", "Witch"),
        evolved=("Witch",),
        heroes=("Giant",),
    ),
    "l4_logbait_ghost_prince": DeckSpec(
        name="l4_logbait_ghost_prince",
        cards=("BlowdartGoblin", "Ghost", "GoblinBarrel", "GoblinGang",
               "Log", "Prince", "Princess", "Rascals"),
        evolved=("GoblinBarrel",),
        heroes=(),
    ),
    "l4_hog_eq_tesla": DeckSpec(
        name="l4_hog_eq_tesla",
        cards=("BarbLog", "Earthquake", "ElectroSpirit", "Firecracker",
               "HogRider", "MightyMiner", "Skeletons", "Tesla"),
        evolved=("Firecracker", "Skeletons"),
        heroes=(),
    ),
}


def build_seat_forms(
    cards: Sequence[str],
    evolved: Sequence[str] = (),
    heroes: Sequence[str] = (),
) -> list[int]:
    """Encode one seat's card forms: ``0`` normal, ``1`` Evo, ``2`` Hero.

    Heroes take precedence if a card is listed in both ``evolved`` and ``heroes``.
    Raises ``ValueError`` if any special card is absent from ``cards``.
    """
    card_set = set(cards)
    special: dict[str, int] = {c: 1 for c in evolved}
    for c in heroes:
        special[c] = 2
    missing = sorted(c for c in special if c not in card_set)
    if missing:
        raise ValueError(
            f"special card(s) {', '.join(missing)} must be in deck {list(cards)}"
        )
    return [special.get(c, 0) for c in cards]


def make_league4_env(
    blue: DeckSpec = HOG26_HERO_IG,
    red: DeckSpec | str = "l4_bowler_gs_ram",
    *,
    client: str = DEFAULT_CLIENT,
    command_delay_ticks: int = DEFAULT_COMMAND_DELAY_TICKS,
    decision_ms: int = DEFAULT_DECISION_MS,
    reward: Any = None,
    ability_buttons: bool | None = None,
    **env_kwargs: Any,
):
    """Build a ``royalegym.ClashParallelEnv`` with independent per-seat forms."""
    from royalegym.env import (
        ClashParallelEnv,
        DefaultStateMutator,
        TileActionParser,
        TowerHPReward,
    )
    from royalegym.rust_engine import RustEngine, client_overrides

    if isinstance(red, str):
        if red not in LEAGUE4_BOSS_DECKS:
            raise KeyError(
                f"unknown boss deck {red!r}; choose from {sorted(LEAGUE4_BOSS_DECKS)}"
            )
        red_spec = LEAGUE4_BOSS_DECKS[red]
    else:
        red_spec = red

    engine = RustEngine(calibration_overrides=client_overrides(client))
    ids = {c.name: c.card_id for c in engine.cards()}
    unknown = sorted({c for d in (blue.cards, red_spec.cards) for c in d if c not in ids})
    if unknown:
        raise ValueError(
            f"unknown card(s) for client {client!r}: {', '.join(unknown)}"
        )

    blue_forms = build_seat_forms(blue.cards, blue.evolved, blue.heroes)
    red_forms = build_seat_forms(red_spec.cards, red_spec.evolved, red_spec.heroes)
    mutator = DefaultStateMutator(
        decks=[[ids[c] for c in blue.cards], [ids[c] for c in red_spec.cards]],
        forms=[blue_forms, red_forms],
    )

    want_abilities = (
        bool(blue.heroes or red_spec.heroes)
        if ability_buttons is None
        else bool(ability_buttons)
    )
    if want_abilities and "action_parser" not in env_kwargs:
        env_kwargs["action_parser"] = TileActionParser(ability_buttons=True)

    return ClashParallelEnv(
        engine,
        reward_fn=reward if reward is not None else TowerHPReward(),
        state_mutator=mutator,
        command_delay_ticks=command_delay_ticks,
        decision_ms=decision_ms,
        **env_kwargs,
    )
