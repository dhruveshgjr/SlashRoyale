"""Exact 8-card opponent decks from ladder session ``96179``.

Provenance
----------
The deck for every match is read from the first recorded frame of
``artifacts/matches/losses/M20261215T*_96179_*.jsonl`` (the losing side is
always the non-Hog deck; ``deck_known=True`` with 8 distinct cards, and every
card resolves in the FirstLight catalog).  The session's first 11 losses are
the verified League-2 losing pool used for Stage-A distillation; the next 5
losses are anti-Hog (Anti-Deck) mirrors.  Nothing here is inferred or
synthesised — list order follows match order.

Import from ``hog26.distill_10t``; no FirstLight/torch imports in this module.
"""

from __future__ import annotations

from hog26.firstlight_bridge import HOG_DECK_NAMES

# Our own 2.6 Hog specialist (read-only reference; never modified here).
HOG_MIRROR: list[str] = list(HOG_DECK_NAMES)

# (source match id suffix, deck) in session match order.
_LEAGUE2_SOURCES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("0001", ("Zap", "Giant", "Wizard", "Vines", "MiniPekka", "ZapMachine", "Heal", "Tornado")),
    ("0002", ("Princess", "Valkyrie", "GoblinBarrel", "Rocket", "InfernoTower", "Log", "ElectroSpirit",
              "SkeletonWarriors")),
    ("0004", ("RageBarbarian", "ElectroWizard", "BattleRam", "Assassin", "Heal", "FirespiritHut",
              "Arrows", "GiantSkeleton")),
    ("0005", ("SkeletonBalloon", "Goblins", "Ghost", "BlowdartGoblin", "Rocket", "Log",
              "SuspiciousBush", "Rascals")),
    ("0006", ("SkeletonArmy", "Valkyrie", "GoblinBarrel", "BlowdartGoblin", "Princess", "Cannon",
              "IceSpirits", "Wallbreakers")),
    ("0009", ("MegaKnight", "Valkyrie", "IceWizard", "Firecracker", "GoblinGang", "Arrows",
              "SkeletonBalloon", "Bats")),
    ("0010", ("Zap", "DarkPrince", "Wizard", "GoblinGang", "Bats", "SkeletonBalloon", "Firecracker",
              "MegaKnight")),
    ("0011", ("BattleRam", "ElectroWizard", "RageBarbarian", "Lightning", "Bowler", "Assassin",
              "GiantSkeleton", "FirespiritHut")),
    ("0012", ("AxeMan", "MegaMinion", "Mortar", "Tornado", "Tesla", "Ronin", "BarbLog", "Lightning")),
    ("0013", ("Bomber", "Berserker", "Cannon", "Goblins", "IceSpirits", "Skeletons",
              "SuspiciousBush", "Log")),
    ("0014", ("FirespiritHut", "IceWizard", "Valkyrie", "BarbLog", "Graveyard", "Vines",
              "BombTower", "Poison")),
)

_ANTI_SOURCES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("0016", ("AxeMan", "Knight", "ElectroDragon", "Tornado", "Freeze", "Bowler", "Graveyard", "BarbLog")),
    ("0017", ("GoblinBarrel", "Knight", "Princess", "IceSpirits", "Rocket", "InfernoTower",
              "GoblinGang", "Log")),
    ("0020", ("FirespiritHut", "ElectroWizard", "RageBarbarian", "HogRider", "GiantSkeleton",
              "Assassin", "Heal", "Arrows")),
    ("0021", ("Archer", "Knight", "Tesla", "Skeletons", "Log", "ElectroSpirit", "Fireball", "Xbow")),
    ("0022", ("Mortar", "Goblinstein", "GoblinBarrel", "Arrows", "GoblinGang", "Rascals",
              "MovingCannon", "SkeletonBalloon")),
)

# Live ladder decks that beat the promoted best_league2 bot on 2026-12-18
# (source: artifacts/live_sessions/bias035_fixed.jsonl, recorded live frames).
# Kept separate from the fixed 62-game eval pools so gate comparability is
# preserved; used only as a Stage B curriculum rollout pool.
_CURRICULUM_SOURCES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("barrel_princess", ("GoblinBarrel", "Valkyrie", "Princess", "GoblinGang",
                         "BlowdartGoblin", "Cannon", "Berserker", "Wallbreakers")),
    ("witch_golem", ("Witch", "SkeletonKing", "Zap", "DarkWitch", "Tombstone",
                     "Elixir Collector", "FirespiritHut", "Golem")),
    ("miner_control", ("Snowball", "MightyMiner", "IceWizard", "Cannon",
                       "MinionGiant", "Skeletons", "DarkMagic", "RoyalDelivery")),
    ("electro_giant", ("BabyDragon", "Bowler", "GoblinCage", "ElectroGiant",
                       "Phoenix", "BarbLog", "Tornado", "Lightning")),
    ("witch_giant", ("Witch", "MiniPekka", "AngryBarbarians", "FirespiritHut",
                     "Rage", "Vines", "Giant", "Poison")),
    ("mini_pekka_rocket", ("GoblinCage", "Valkyrie", "Firecracker", "MiniPekka",
                           "FirespiritHut", "Rocket", "SuspiciousBush", "BattleRam")),
    ("graveyard_spawner", ("FirespiritHut", "IceWizard", "Knight", "Graveyard",
                           "GoblinHut", "BarbLog", "Poison", "Skeletons")),
)

CURRICULUM_DECKS: dict[str, list[str]] = {
    f"ladder_{key}": list(deck) for key, deck in _CURRICULUM_SOURCES
}
CURRICULUM_NAMES: tuple[str, ...] = tuple(CURRICULUM_DECKS)

LEAGUE2_MATCH_IDS: tuple[str, ...] = tuple(mid for mid, _ in _LEAGUE2_SOURCES)
ANTI_DECK_MATCH_IDS: tuple[str, ...] = tuple(mid for mid, _ in _ANTI_SOURCES)

LEAGUE2_LOSING_DECKS: dict[str, list[str]] = {
    f"96179_{mid}": list(deck) for mid, deck in _LEAGUE2_SOURCES
}
ANTI_DECKS: dict[str, list[str]] = {
    f"96179_{mid}": list(deck) for mid, deck in _ANTI_SOURCES
}

LEAGUE2_LOSING_DECK_LIST: list[list[str]] = [list(d) for _m, d in _LEAGUE2_SOURCES]
ANTI_DECK_LIST: list[list[str]] = [list(d) for _m, d in _ANTI_SOURCES]

# Smoke/eval opponent pool: 11 League-2 losses + 5 Anti-Decks + Hog mirror.
OPPONENT_POOL: dict[str, list[str]] = {
    **LEAGUE2_LOSING_DECKS,
    **ANTI_DECKS,
    "hog_mirror": list(HOG_MIRROR),
}
OPPONENT_NAMES: tuple[str, ...] = tuple(OPPONENT_POOL)


def pool_cycle() -> list[str]:
    """Deterministic round-robin over all 17 opponent decks."""
    return list(OPPONENT_NAMES)
