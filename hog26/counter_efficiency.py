"""First-principles HOLD/VETO + minimum-sufficient counter selection for Hog 2.6.

Architecture
------------
This module enforces three explicit combat-economy laws *without* retraining:

Law 1 — Zero-Spend Default (Ignore Free/Trivial Threats)
    Lone spawned/free weak units (``Skeleton``, ``TombstoneHeroSkeleton``,
    ``Bat``, ``Goblin_dummy``, ``GoblinCurseGoblin``, singleton
    ``SpearGoblin``, passive/visual dummies) are flagged ``ignore_alone=True``.
    When unassisted by a tank or win-condition and cluster threat cost is
    ``<= 1.5``, the selector hard-vetoes spending ``> 1`` elixir (and NEVER
    plays ``Cannon(3)``, ``Musketeer(4)``, ``Fireball(4)``, or
    ``IceGolemite(2)``) — returning an explicit ``HOLD`` (``hold=True``,
    ``chosen_action=None``) so the Princess Tower clears them for free.

Law 2 — Allocated Defense Ledger (Object Permanence + In-Flight Spell Credit)
    Active defense commitments (in-flight ``Log`` lane strips, ``Fireball``
    splash zones, and recently deployed defenders still alive) are subtracted
    from the threat pool *before* ``counter_efficiency`` or ``bridge_defense``
    evaluate.  A ``Log`` rolling onto a ``Skeleton`` prevents a redundant
    ``Cannon`` 6 ticks later and stops ``defense_no_hog`` from hijacking valid
    counterpushes into already-covered lanes.

Law 3 — Anti-Trickle Wait-to-Afford
    When a real heavy/medium threat (``threat_cost >= 4.0``) is approaching
    (not yet locked on our tower within ``<= 2.5`` tiles), if ALL currently
    affordable cards are ``sufficient=False`` (only 1–2 el cycle cards lit) AND
    a ``sufficient=True`` card is in hand within ``<= 1.5s`` of becoming
    affordable (``elixir_gap <= 1.5`` in 1x or ``<= 2.5`` in 2x/3x), return
    ``HOLD`` (``anti_trickle_wait``) instead of feeding 1-el cards one by one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

# ---------------------------------------------------------------------------
# Defender specs for Classic 2.6 Hog Cycle (fallback costs if catalog omits).
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DefenderSpec:
    name: str
    cost: float
    hits_air: bool
    hits_ground: bool
    is_spell: bool = False
    is_building: bool = False
    is_offensive_only: bool = False
    is_permanent: bool = True  # troop / building committed to the board
    clears_swarm: bool = False
    kites_ground: bool = False
    resets_or_stuns: bool = False


HOG26_DEFENDERS: dict[str, DefenderSpec] = {
    "Skeletons": DefenderSpec(
        "Skeletons", 1.0, hits_air=False, hits_ground=True,
        is_permanent=True, clears_swarm=False, kites_ground=True,
    ),
    "IceSpirits": DefenderSpec(
        "IceSpirits", 1.0, hits_air=True, hits_ground=True,
        is_permanent=True, clears_swarm=True, resets_or_stuns=True,
    ),
    "Log": DefenderSpec(
        "Log", 2.0, hits_air=False, hits_ground=True,
        is_spell=True, is_permanent=False, clears_swarm=True, resets_or_stuns=True,
    ),
    "IceGolemite": DefenderSpec(
        "IceGolemite", 2.0, hits_air=False, hits_ground=True,
        is_permanent=True, clears_swarm=True, kites_ground=True,
    ),
    "Cannon": DefenderSpec(
        "Cannon", 3.0, hits_air=False, hits_ground=True,
        is_building=True, is_permanent=True,
    ),
    "Musketeer": DefenderSpec(
        "Musketeer", 4.0, hits_air=True, hits_ground=True,
        is_permanent=True,
    ),
    "Fireball": DefenderSpec(
        "Fireball", 4.0, hits_air=True, hits_ground=True,
        is_spell=True, is_permanent=False, clears_swarm=True, resets_or_stuns=True,
    ),
    "HogRider": DefenderSpec(
        "HogRider", 4.0, hits_air=False, hits_ground=False,
        is_offensive_only=True, is_permanent=True,
    ),
}

# ---------------------------------------------------------------------------
# Opponent threat classification & canonical costs.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ThreatInfo:
    canonical: str
    cost: float
    is_air: bool = False
    is_swarm: bool = False
    is_heavy: bool = False              # high HP tank / dangerous push requiring DPS
    is_building_wincon: bool = False    # Mortar / XBow / GoblinDrill
    is_instant_tower: bool = False      # Barrel / Graveyard / Miner / Drill
    is_splash_melee: bool = False       # Valkyrie / DarkPrince / MegaKnight / Ghost / Bowler
    is_ranged: bool = False
    is_building_targeter: bool = False  # HogRider / RoyalHogs / BattleRam / Giant / Balloon
    is_dodgeable_cheap: bool = False    # stoppable/neutralized by 1-2 elixir card
    is_spawned: bool = False            # free child unit from a spawner/death/spell
    ignore_alone: bool = False          # Law 1: trivial lone spawn cleared by Princess Tower
    urgent_bridge: bool = False         # allows 2.0-el bridge defense override
    is_dummy: bool = False              # non-combat visual/passive entity


# Live spawned form -> canonical threat name.
THREAT_ALIASES: dict[str, str] = {
    "BarrelGoblin": "GoblinBarrel",
    "Goblin_Stab": "Goblin",
    "Goblin_dummy": "Goblin_dummy",
    "GoblinCurseGoblin": "GoblinCurseGoblin",
    "BabyGoblin": "Goblin",
    "DeadlyGoblin": "Goblin",
    "BushGoblin": "Goblin",
    "BlowdartGoblin": "DartGoblin",
    "BlowdartGoblin_EV1": "DartGoblin",
    "Graveyard_rework_Skeleton": "Graveyard",
    "SkeletonContainerNew": "SkeletonBalloon",
    "SkeletonWarrior": "Guard",
    "Witch_EV1_Skeleton_Interval": "Skeleton",
    "Tombstone_Skeleton": "TombstoneHeroSkeleton",
    "Tombstone_Skeleton_SK": "TombstoneHeroSkeleton",
    "TombstoneHeroSkeleton": "TombstoneHeroSkeleton",
    "TombstoneHero_Monster_Active": "TombstoneHero_Monster_Active",
    "TombstoneHero_Monster_Passive": "TombstoneHero_Monster_Passive",
    "TombstoneHero_visual_dummy": "TombstoneHero_visual_dummy",
    "TombstoneHero_broken_visual_dummy": "TombstoneHero_broken_visual_dummy",
    "TombstoneHero": "TombstoneHero",
    "YetAnotherSkeleton": "Skeleton",
    "YetAnotherBat": "Bat",
    "VoodooHog": "RoyalHog",
    "Event_VoodooHog": "RoyalHog",
    "IceWizardHero": "IceWizard",
    "IceWizardHeroFloatingCube": "IceSpirit",
    "MusketeerHero": "Musketeer",
    "KnightHero": "Knight",
    "MiniPekkaHero": "MiniPekka",
    "BarbLogBarbarianHero": "Barbarian",
    "AngryBarbarian": "Barbarian",
    "MovingCannon": "CannonCart",
    "Ghost_EV1_Summon_Base": "Ghost",
    "MinionGiant": "LavaHound",
    "SuperHogRider": "HogRider",
    "SuperHogRider_Terry": "HogRider",
    "Golemite": "Golem",
    "ElixirGolem2": "ElixirGolem",
    "ElixirGolem3": "ElixirGolem",
    "LavaPups": "LavaPup",
    "RageBarbarian": "Lumberjack",
    "RageBarbarian_EV1": "Lumberjack",
    "RageBarbarianEvoGhost": "Lumberjack",
    "RageBarbarianBottle": "RageBottle",
    "RageBarbarianBottleEvo": "RageBottle",
    "MiniZapMachine": "Zappies",
    "ElectroWizardHero": "ElectroWizard",
    "Cannon_EV1": "Cannon",
    "Skeleton_EV1": "Skeleton",
    "Pekka_EV1": "Pekka",
}

# Exact unit names that are free spawned children (never counted as paid card plays).
SPAWNED_UNIT_NAMES: frozenset[str] = frozenset({
    "Skeleton",
    "Skeleton_EV1",
    "YetAnotherSkeleton",
    "Tombstone_Skeleton",
    "Tombstone_Skeleton_SK",
    "TombstoneHeroSkeleton",
    "TombstoneHero_Monster_Active",
    "TombstoneHero_Monster_Passive",
    "TombstoneHero_visual_dummy",
    "TombstoneHero_broken_visual_dummy",
    "Witch_EV1_Skeleton_Interval",
    "Goblin_dummy",
    "GoblinCurseGoblin",
    "BabyGoblin",
    "LavaPups",
    "RageBarbarianBottle",
    "RageBarbarianBottleEvo",
    "IceWizardHeroFloatingCube",
    "ElixirGolem2",
    "ElixirGolem3",
    "Golemite",
    "Ghost_EV1_Summon_Base",
})

# Spawner buildings/units whose presence means child spawns near them are free.
SPAWNER_SOURCES: frozenset[str] = frozenset({
    "Tombstone", "TombstoneHero", "Witch", "DarkWitch", "NightWitch",
    "GoblinHut", "GoblinHut_Rework", "FirespiritHut", "BarbarianHut",
    "Graveyard", "GoblinCurse",
})

THREAT_DB: dict[str, ThreatInfo] = {
    # Visual / passive non-combat dummies (always ignore)
    "TombstoneHero_visual_dummy": ThreatInfo(
        "TombstoneHero_visual_dummy", 0.0, is_spawned=True, ignore_alone=True, is_dummy=True,
    ),
    "TombstoneHero_broken_visual_dummy": ThreatInfo(
        "TombstoneHero_broken_visual_dummy", 0.0, is_spawned=True, ignore_alone=True, is_dummy=True,
    ),
    "TombstoneHero_Monster_Passive": ThreatInfo(
        "TombstoneHero_Monster_Passive", 0.0, is_spawned=True, ignore_alone=True, is_dummy=True,
    ),
    "RageBottle": ThreatInfo(
        "RageBottle", 0.0, is_spawned=True, ignore_alone=True, is_dummy=True,
    ),
    # Free/trivial spawned units (Law 1: ignore alone when unassisted & cluster cost <= 1.5)
    "Skeleton": ThreatInfo(
        "Skeleton", 1.0, is_swarm=True, is_dodgeable_cheap=True, is_spawned=True, ignore_alone=True,
    ),
    "TombstoneHeroSkeleton": ThreatInfo(
        "TombstoneHeroSkeleton", 1.0, is_swarm=True, is_dodgeable_cheap=True, is_spawned=True, ignore_alone=True,
    ),
    "Goblin_dummy": ThreatInfo(
        "Goblin_dummy", 0.5, is_dodgeable_cheap=True, is_spawned=True, ignore_alone=True,
    ),
    "GoblinCurseGoblin": ThreatInfo(
        "GoblinCurseGoblin", 0.5, is_dodgeable_cheap=True, is_spawned=True, ignore_alone=True,
    ),
    "Bat": ThreatInfo(
        "Bat", 1.0, is_air=True, is_swarm=True, is_dodgeable_cheap=True, ignore_alone=True,
    ),
    "LavaPup": ThreatInfo(
        "LavaPup", 1.0, is_air=True, is_swarm=True, is_dodgeable_cheap=True, is_spawned=True, ignore_alone=True,
    ),
    # 1-elixir spirits & cycle units
    "IceSpirit": ThreatInfo("IceSpirit", 1.0, is_dodgeable_cheap=True, ignore_alone=True),
    "IceSpirits": ThreatInfo("IceSpirits", 1.0, is_dodgeable_cheap=True, ignore_alone=True),
    "FireSpirit": ThreatInfo("FireSpirit", 1.0, is_dodgeable_cheap=True),
    "ElectroSpirit": ThreatInfo("ElectroSpirit", 1.0, is_dodgeable_cheap=True, ignore_alone=True),
    "HealSpirit": ThreatInfo("HealSpirit", 1.0, is_dodgeable_cheap=True, ignore_alone=True),
    # 2-elixir light threats
    "Goblin": ThreatInfo("Goblin", 2.0, is_swarm=True, is_dodgeable_cheap=True),
    "SpearGoblin": ThreatInfo("SpearGoblin", 1.5, is_swarm=True, is_ranged=True, is_dodgeable_cheap=True, ignore_alone=True),
    "WallBreaker": ThreatInfo("WallBreaker", 2.0, is_building_targeter=True, is_dodgeable_cheap=True, urgent_bridge=True),
    "WallBreakers": ThreatInfo("WallBreakers", 2.0, is_building_targeter=True, is_dodgeable_cheap=True, urgent_bridge=True),
    "Bomber": ThreatInfo("Bomber", 2.0, is_ranged=True, is_splash_melee=True, is_dodgeable_cheap=True),
    "IceGolemite": ThreatInfo("IceGolemite", 2.0, is_building_targeter=True, is_dodgeable_cheap=True, ignore_alone=True),
    # 3-elixir threats
    "TombstoneHero": ThreatInfo("TombstoneHero", 3.0, is_building_wincon=False),
    "TombstoneHero_Monster_Active": ThreatInfo(
        "TombstoneHero_Monster_Active", 3.0, is_spawned=True, is_dodgeable_cheap=True,
    ),
    "Cannon": ThreatInfo("Cannon", 3.0, is_building_wincon=False),
    "GoblinBarrel": ThreatInfo(
        "GoblinBarrel", 3.0, is_swarm=True, is_instant_tower=True, is_dodgeable_cheap=True, urgent_bridge=True,
    ),
    "Princess": ThreatInfo("Princess", 3.0, is_ranged=True, is_dodgeable_cheap=True),
    "DartGoblin": ThreatInfo("DartGoblin", 3.0, is_ranged=True, is_dodgeable_cheap=True),
    "Firecracker": ThreatInfo("Firecracker", 3.0, is_ranged=True, is_dodgeable_cheap=True),
    "Archer": ThreatInfo("Archer", 3.0, is_ranged=True, is_dodgeable_cheap=True),
    "Knight": ThreatInfo("Knight", 3.0, is_dodgeable_cheap=True),
    "Bandit": ThreatInfo("Bandit", 3.0, is_dodgeable_cheap=True),
    "Assassin": ThreatInfo("Assassin", 3.0, is_dodgeable_cheap=True),
    "Ghost": ThreatInfo("Ghost", 3.0, is_splash_melee=True, is_dodgeable_cheap=True),
    "Miner": ThreatInfo("Miner", 3.0, is_instant_tower=True, is_dodgeable_cheap=True),
    "IceWizard": ThreatInfo("IceWizard", 3.0, is_ranged=True, is_dodgeable_cheap=True),
    "Minion": ThreatInfo("Minion", 3.0, is_air=True, is_swarm=True, is_dodgeable_cheap=True),
    "MegaMinion": ThreatInfo("MegaMinion", 3.0, is_air=True, is_dodgeable_cheap=True),
    "SkeletonBalloon": ThreatInfo(
        "SkeletonBalloon", 3.0, is_air=True, is_building_targeter=True, is_dodgeable_cheap=True, urgent_bridge=True,
    ),
    "Guard": ThreatInfo("Guard", 3.0, is_swarm=True, is_dodgeable_cheap=True),
    "ElixirGolem": ThreatInfo("ElixirGolem", 3.0, is_building_targeter=True, is_heavy=True),
    "GoblinGang": ThreatInfo("GoblinGang", 3.0, is_swarm=True, is_dodgeable_cheap=True),
    "RascalGirl": ThreatInfo("RascalGirl", 2.0, is_ranged=True, is_swarm=True, is_dodgeable_cheap=True),
    "Fisherman": ThreatInfo("Fisherman", 3.0, is_dodgeable_cheap=True),
    "LittlePrince": ThreatInfo("LittlePrince", 3.0, is_ranged=True, is_dodgeable_cheap=True),
    # 4-elixir threats
    "HogRider": ThreatInfo("HogRider", 4.0, is_building_targeter=True, is_heavy=True, urgent_bridge=True),
    "BattleRam": ThreatInfo("BattleRam", 4.0, is_building_targeter=True, is_heavy=True, urgent_bridge=True),
    "MiniPekka": ThreatInfo("MiniPekka", 4.0, is_heavy=True, is_dodgeable_cheap=True),
    "Valkyrie": ThreatInfo("Valkyrie", 4.0, is_splash_melee=True, is_dodgeable_cheap=True),
    "DarkPrince": ThreatInfo("DarkPrince", 4.0, is_splash_melee=True, is_dodgeable_cheap=True),
    "Musketeer": ThreatInfo("Musketeer", 4.0, is_ranged=True, is_dodgeable_cheap=True),
    "BabyDragon": ThreatInfo("BabyDragon", 4.0, is_air=True, is_ranged=True, is_heavy=True),
    "SkeletonDragon": ThreatInfo("SkeletonDragon", 4.0, is_air=True, is_ranged=True),
    "InfernoDragon": ThreatInfo("InfernoDragon", 4.0, is_air=True, is_heavy=True),
    "FlyingMachine": ThreatInfo("FlyingMachine", 4.0, is_air=True, is_ranged=True),
    "Mortar": ThreatInfo("Mortar", 4.0, is_building_wincon=True, is_heavy=True),
    "GoblinDrill": ThreatInfo("GoblinDrill", 4.0, is_building_wincon=True, is_instant_tower=True, is_heavy=True, urgent_bridge=True),
    "Phoenix": ThreatInfo("Phoenix", 4.0, is_air=True, is_heavy=True),
    "MagicArcher": ThreatInfo("MagicArcher", 4.0, is_ranged=True, is_dodgeable_cheap=True),
    "MotherWitch": ThreatInfo("MotherWitch", 4.0, is_ranged=True),
    "WitchMother": ThreatInfo("WitchMother", 4.0, is_ranged=True),
    "GoblinCage": ThreatInfo("GoblinCage", 4.0, is_dodgeable_cheap=True),
    "GoblinBrawler": ThreatInfo("GoblinBrawler", 4.0, is_dodgeable_cheap=True),
    "ZapMachine": ThreatInfo("ZapMachine", 4.0, is_ranged=True, is_heavy=True),
    "Zappies": ThreatInfo("Zappies", 4.0, is_swarm=True, is_ranged=True),
    "ElectroWizard": ThreatInfo("ElectroWizard", 4.0, is_ranged=True, is_heavy=True),
    "Lumberjack": ThreatInfo("Lumberjack", 4.0, is_heavy=True, is_splash_melee=True),
    # 5+ elixir heavy / dangerous threats
    "Graveyard": ThreatInfo("Graveyard", 5.0, is_swarm=True, is_instant_tower=True, is_heavy=True, urgent_bridge=True),
    "RoyalHog": ThreatInfo("RoyalHog", 5.0, is_swarm=True, is_building_targeter=True, is_heavy=True, urgent_bridge=True),
    "Balloon": ThreatInfo("Balloon", 5.0, is_air=True, is_building_targeter=True, is_heavy=True, urgent_bridge=True),
    "Prince": ThreatInfo("Prince", 5.0, is_heavy=True),
    "Witch": ThreatInfo("Witch", 5.0, is_ranged=True, is_heavy=True, is_splash_melee=True),
    "Wizard": ThreatInfo("Wizard", 5.0, is_ranged=True, is_heavy=True, is_splash_melee=True),
    "Executioner": ThreatInfo("Executioner", 5.0, is_ranged=True, is_heavy=True, is_splash_melee=True),
    "Barbarian": ThreatInfo("Barbarian", 5.0, is_swarm=True, is_heavy=True),
    "RascalBoy": ThreatInfo("RascalBoy", 5.0, is_heavy=True),
    "Giant": ThreatInfo("Giant", 5.0, is_building_targeter=True, is_heavy=True),
    "RamRider": ThreatInfo("RamRider", 5.0, is_building_targeter=True, is_heavy=True, urgent_bridge=True),
    "Bowler": ThreatInfo("Bowler", 5.0, is_ranged=True, is_heavy=True, is_splash_melee=True),
    "CannonCart": ThreatInfo("CannonCart", 5.0, is_ranged=True, is_heavy=True),
    "ElectroDragon": ThreatInfo("ElectroDragon", 5.0, is_air=True, is_ranged=True, is_heavy=True),
    "MinionHorde": ThreatInfo("MinionHorde", 5.0, is_air=True, is_swarm=True, is_heavy=True),
    "Monk": ThreatInfo("Monk", 5.0, is_heavy=True),
    "MergeMaiden_Mounted": ThreatInfo("MergeMaiden_Mounted", 5.0, is_heavy=True),
    "XBow": ThreatInfo("XBow", 6.0, is_building_wincon=True, is_heavy=True),
    "RoyalGiant": ThreatInfo("RoyalGiant", 6.0, is_building_targeter=True, is_heavy=True),
    "EliteBarbarian": ThreatInfo("EliteBarbarian", 6.0, is_swarm=True, is_heavy=True, urgent_bridge=True),
    "BossBandit": ThreatInfo("BossBandit", 6.0, is_heavy=True),
    "Sparky": ThreatInfo("Sparky", 6.0, is_ranged=True, is_heavy=True),
    "SpiritEmpress": ThreatInfo("SpiritEmpress", 6.0, is_air=True, is_heavy=True),
    "Pekka": ThreatInfo("Pekka", 7.0, is_heavy=True),
    "MegaKnight": ThreatInfo("MegaKnight", 7.0, is_splash_melee=True, is_heavy=True),
    "LavaHound": ThreatInfo("LavaHound", 7.0, is_air=True, is_building_targeter=True, is_heavy=True),
    "ElectroGiant": ThreatInfo("ElectroGiant", 7.0, is_building_targeter=True, is_heavy=True),
    "Golem": ThreatInfo("Golem", 8.0, is_building_targeter=True, is_heavy=True),
}


def canonical_threat_name(raw_name: str) -> str:
    """Map live unit/form names onto canonical ThreatDB keys."""
    name = str(raw_name or "").strip()
    if name in THREAT_DB:
        return name
    if name in THREAT_ALIASES:
        return THREAT_ALIASES[name]
    for suffix in ("_EV1", "_EV2", "_Evo", "Hero"):
        if name.endswith(suffix):
            base = name[: -len(suffix)]
            if base in THREAT_DB:
                return base
            if base in THREAT_ALIASES:
                return THREAT_ALIASES[base]
    # Order specific names BEFORE generic substrings ("Skeleton", "Goblin").
    for key in (
        "TombstoneHero_broken_visual_dummy", "TombstoneHero_visual_dummy",
        "TombstoneHero_Monster_Passive", "TombstoneHero_Monster_Active",
        "TombstoneHeroSkeleton", "TombstoneHero",
        "BlowdartGoblin", "SkeletonWarrior", "SkeletonBalloon",
        "BarrelGoblin", "Goblin_dummy", "GoblinCurseGoblin",
        "Graveyard", "RoyalHog", "GoblinDrill", "BabyDragon",
        "MegaKnight", "BattleRam", "MiniPekka", "Firecracker",
        "DartGoblin", "BossBandit", "RageBarbarian", "MiniZapMachine",
        "ElectroWizard", "WitchMother", "Skeleton", "Goblin", "Minion", "Bat",
    ):
        if key in name:
            return THREAT_ALIASES.get(key, key)
    return name


def is_spawned_unit(raw_name: str) -> bool:
    """True if ``raw_name`` is a free spawned child unit (not a paid card play)."""
    name = str(raw_name or "").strip()
    if name in SPAWNED_UNIT_NAMES:
        return True
    info = THREAT_DB.get(canonical_threat_name(name))
    return bool(info and info.is_spawned)


def is_trivial_free_threat(raw_name: str) -> bool:
    """True for units excluded from bridge_defense triggers when lone."""
    info = threat_info(raw_name)
    return bool(info.is_dummy or info.ignore_alone)


def threat_info(raw_name: str, fallback_cost: float | None = None) -> ThreatInfo:
    """Return ThreatInfo for any live enemy unit (conservative if unknown)."""
    canon = canonical_threat_name(raw_name)
    if canon in THREAT_DB:
        return THREAT_DB[canon]
    est_cost = float(fallback_cost) if fallback_cost is not None else 3.0
    is_air = any(tok in canon for tok in ("Dragon", "Balloon", "Bat", "Minion", "Phoenix", "Hound", "Flying"))
    return ThreatInfo(
        canonical=canon or "Unknown",
        cost=est_cost,
        is_air=is_air,
        is_heavy=(est_cost >= 5.0),
        is_dodgeable_cheap=(est_cost <= 3.0),
    )


def defender_spec(card_name: str, cost_override: float | None = None) -> DefenderSpec:
    base = HOG26_DEFENDERS.get(card_name)
    if base is not None:
        if cost_override is not None and abs(float(cost_override) - base.cost) > 1e-6:
            return DefenderSpec(
                name=base.name, cost=float(cost_override),
                hits_air=base.hits_air, hits_ground=base.hits_ground,
                is_spell=base.is_spell, is_building=base.is_building,
                is_offensive_only=base.is_offensive_only, is_permanent=base.is_permanent,
                clears_swarm=base.clears_swarm, kites_ground=base.kites_ground,
                resets_or_stuns=base.resets_or_stuns,
            )
        return base
    cost = float(cost_override) if cost_override is not None else 3.0
    return DefenderSpec(card_name, cost, hits_air=True, hits_ground=True)


# ---------------------------------------------------------------------------
# Law 2: Allocated Defense Ledger (in-flight spells + deployed defenders).
# ---------------------------------------------------------------------------

SPELL_COVER_TICKS: dict[str, int] = {
    "Log": 35,
    "Fireball": 30,
}

DEFENDER_COVER_TICKS: dict[str, int] = {
    "Cannon": 60,
    "Musketeer": 55,
    "IceGolemite": 45,
    "Skeletons": 40,
    "IceSpirits": 40,
}


@dataclass
class DefenseCommitment:
    kind: str            # "spell" | "defender"
    card: str
    cost: float
    x: float             # wire units (0..18000)
    y: float             # wire units (0..32000)
    lane: int            # 0=left (x<9000), 1=right (x>=9000), 2=center/both
    created_tick: int
    expires_tick: int
    radius: float        # wire units coverage radius
    hits_air: bool
    hits_ground: bool
    unit_uid: Any = None
    seen_alive: bool = False


class DefenseLedger:
    """Tracks in-flight spells & live defenders so covered threats are subtracted."""

    def __init__(self) -> None:
        self.commitments: list[DefenseCommitment] = []

    def reset(self) -> None:
        self.commitments.clear()

    @staticmethod
    def _lane_of(x: float) -> int:
        if 7500.0 <= x <= 10500.0:
            return 2
        return 0 if x < 9000.0 else 1

    def record_play(self, *, card: str, cost: float, x: float, y: float, tick: int) -> None:
        spec = defender_spec(card, cost_override=cost)
        if spec.is_offensive_only:
            return
        lane = self._lane_of(float(x))
        if card in SPELL_COVER_TICKS:
            dur = SPELL_COVER_TICKS[card]
            rad = 2500.0 if card == "Fireball" else 3900.0
            self.commitments.append(DefenseCommitment(
                kind="spell", card=card, cost=spec.cost, x=float(x), y=float(y),
                lane=lane, created_tick=int(tick), expires_tick=int(tick) + dur,
                radius=rad, hits_air=spec.hits_air, hits_ground=spec.hits_ground,
            ))
        elif card in DEFENDER_COVER_TICKS:
            dur = DEFENDER_COVER_TICKS[card]
            rad = 6500.0 if card == "Musketeer" else 5500.0
            # Center Cannon covers both lanes.
            if card == "Cannon" and 6500.0 <= float(x) <= 11500.0:
                lane = 2
            self.commitments.append(DefenseCommitment(
                kind="defender", card=card, cost=spec.cost, x=float(x), y=float(y),
                lane=lane, created_tick=int(tick), expires_tick=int(tick) + dur,
                radius=rad, hits_air=spec.hits_air, hits_ground=spec.hits_ground,
            ))

    def sync_frame(self, frame: Any, team: int) -> None:
        """Expire finished windows and clear defenders that have died."""
        tick = int(getattr(frame, "tick", 0) or 0)
        mine = int(team)
        alive_by_uid: dict[Any, Any] = {}
        alive_ours: list[Any] = []
        for u in (getattr(frame, "units", []) or []):
            if int(getattr(u, "team", -1)) != mine:
                continue
            hp = getattr(u, "hp", None)
            if hp is not None and int(hp) <= 0:
                continue
            uid = getattr(u, "uid", None)
            if uid is not None:
                alive_by_uid[uid] = u
            alive_ours.append(u)

        kept: list[DefenseCommitment] = []
        for c in self.commitments:
            if tick >= c.expires_tick:
                continue
            if c.kind == "defender":
                if c.unit_uid is not None:
                    if c.unit_uid not in alive_by_uid:
                        # Defender died — free up the lane immediately.
                        continue
                else:
                    # Match newly spawned friendly unit near commitment point.
                    for u in alive_ours:
                        unm = str(getattr(u, "name", "") or getattr(u, "card", "") or "")
                        if c.card in unm or (c.card == "Skeletons" and "Skeleton" in unm) or (c.card == "IceSpirits" and "IceSpirit" in unm):
                            ux = float(getattr(u, "x", 0.0))
                            uy = float(getattr(u, "y", 0.0))
                            if math.hypot(ux - c.x, uy - c.y) <= 2500.0:
                                c.unit_uid = getattr(u, "uid", None)
                                c.seen_alive = True
                                break
            kept.append(c)
        self.commitments = kept

    def covers_unit(self, unit: Any, *, info: ThreatInfo, tick: int) -> bool:
        """Return True if an active spell or defender already covers ``unit``."""
        ux = float(getattr(unit, "x", 9000.0))
        uy = float(getattr(unit, "y", 16000.0))
        u_lane = self._lane_of(ux)
        for c in self.commitments:
            if tick >= c.expires_tick:
                continue
            if info.is_air and not c.hits_air:
                continue
            if not info.is_air and not c.hits_ground:
                continue
            # Spell strip / splash coverage
            if c.kind == "spell":
                if c.card == "Log":
                    # Log sweeps a 3.9-tile-wide strip forward along its lane.
                    if abs(ux - c.x) <= c.radius:
                        return True
                else:
                    if math.hypot(ux - c.x, uy - c.y) <= c.radius:
                        return True
            else:
                # Heavy multi-unit tanks still require checks beyond a single 1-el troop.
                if info.is_heavy and c.cost <= 1.0:
                    continue
                same_lane = (c.lane == 2 or u_lane == 2 or c.lane == u_lane)
                if same_lane and math.hypot(ux - c.x, uy - c.y) <= c.radius:
                    return True
        return False

    def recent_commitment(self, *, tick: int, lane: int | None = None, window_ticks: int = 50) -> DefenseCommitment | None:
        best: DefenseCommitment | None = None
        for c in reversed(self.commitments):
            if tick - c.created_tick > window_ticks:
                continue
            if lane is not None and c.lane != 2 and lane != 2 and c.lane != lane:
                continue
            best = c
            break
        return best

    def active_count(self, *, tick: int) -> int:
        return sum(1 for c in self.commitments if tick < c.expires_tick)


# ---------------------------------------------------------------------------
# Threat bundle extraction from a live Frame (with Law 1 + Law 2 filtering).
# ---------------------------------------------------------------------------

@dataclass
class ThreatWave:
    canonical: str
    info: ThreatInfo
    count: int
    min_dist_to_river_or_tower: float
    total_hp: float
    in_our_half: bool
    at_bridge: bool


@dataclass
class ThreatBundle:
    waves: list[ThreatWave] = field(default_factory=list)
    total_cost: float = 0.0
    max_threat_cost: float = 0.0
    has_air: bool = False
    has_ground: bool = False
    has_heavy: bool = False
    has_swarm: bool = False
    has_instant_tower: bool = False
    has_building_wincon: bool = False
    has_building_targeter: bool = False
    has_splash_melee: bool = False
    has_ranged: bool = False
    all_dodgeable_cheap: bool = False
    all_ignore_alone: bool = False
    min_dist_to_tower: float = 99999.0
    covered_count: int = 0
    ignored_count: int = 0

    @property
    def is_only_air(self) -> bool:
        return self.has_air and not self.has_ground

    @property
    def is_empty(self) -> bool:
        return not self.waves

    @property
    def is_trivial_free(self) -> bool:
        """Law 1: lone/small free spawn cluster cleared by Princess Tower."""
        return (
            not self.is_empty
            and self.all_ignore_alone
            and not self.has_heavy
            and not self.has_building_wincon
            and not self.has_instant_tower
            and self.total_cost <= 1.5
        )

    @property
    def is_light(self) -> bool:
        return (
            not self.is_empty
            and not self.has_heavy
            and not self.has_building_wincon
            and self.total_cost <= 3.5
            and self.all_dodgeable_cheap
        )

    @property
    def has_urgent_bridge(self) -> bool:
        return any(w.info.urgent_bridge for w in self.waves)

    @property
    def primary_name(self) -> str:
        if not self.waves:
            return "none"
        best = max(self.waves, key=lambda w: (w.info.cost, w.count, w.total_hp))
        return f"{best.canonical}x{best.count}" if best.count > 1 else best.canonical

    def summary(self) -> str:
        if not self.waves:
            return "none"
        return "+".join(
            f"{w.canonical}x{w.count}" if w.count > 1 else w.canonical
            for w in sorted(self.waves, key=lambda x: (-x.info.cost, x.canonical))
        )


def _tower_anchors(team: int) -> tuple[tuple[float, float], tuple[float, float]]:
    if int(team) == 0:
        return (3500.0, 6500.0), (14500.0, 6500.0)
    return (3500.0, 25500.0), (14500.0, 25500.0)


def extract_threat_bundle(
    frame: Any,
    team: int,
    *,
    zone_margin: int = 4000,
    card_costs: Mapping[str, float] | None = None,
    ledger: DefenseLedger | None = None,
) -> ThreatBundle:
    """Group uncovered active enemy units in the defensive/bridge zone into waves."""
    mine = int(team)
    tick = int(getattr(frame, "tick", 0) or 0)
    t_left, t_right = _tower_anchors(mine)
    grouped: dict[str, dict[str, Any]] = {}
    covered_count = 0
    ignored_count = 0

    for u in (getattr(frame, "units", []) or []):
        try:
            if int(getattr(u, "team", -1)) == mine:
                continue
            kind = int(getattr(u, "kind", 0) or 0)
            if kind not in (0, 1):
                continue
            hp = float(getattr(u, "hp", 0) or 0)
            if hp <= 0:
                continue
            x = float(getattr(u, "x", 9000.0))
            y = float(getattr(u, "y", -1))
        except (TypeError, ValueError):
            continue

        in_our_half = (y <= 16000.0) if mine == 0 else (y >= 16000.0)
        at_bridge = (y <= 16000.0 + zone_margin) if mine == 0 else (y >= 16000.0 - zone_margin)
        if not at_bridge:
            continue

        raw_name = str(getattr(u, "name", "") or getattr(u, "card", "") or "")
        fb_cost = card_costs.get(raw_name) if card_costs else None
        info = threat_info(raw_name, fallback_cost=fb_cost)
        if info.is_dummy:
            ignored_count += 1
            continue
        # Law 2: subtract threats already covered by an in-flight spell or live defender.
        if ledger is not None and ledger.covers_unit(u, info=info, tick=tick):
            covered_count += 1
            continue

        dist = min(math.hypot(x - t_left[0], y - t_left[1]), math.hypot(x - t_right[0], y - t_right[1]))
        bucket = grouped.setdefault(info.canonical, {
            "info": info, "count": 0, "min_dist": dist, "hp": 0.0,
            "in_our_half": False, "at_bridge": False,
        })
        bucket["count"] += 1
        bucket["min_dist"] = min(bucket["min_dist"], dist)
        bucket["hp"] += hp
        bucket["in_our_half"] = bucket["in_our_half"] or in_our_half
        bucket["at_bridge"] = bucket["at_bridge"] or at_bridge

    if not grouped:
        return ThreatBundle(covered_count=covered_count, ignored_count=ignored_count)

    waves: list[ThreatWave] = []
    total_cost = 0.0
    for canon, b in grouped.items():
        info: ThreatInfo = b["info"]
        count = int(b["count"])
        waves.append(ThreatWave(
            canonical=canon, info=info, count=count,
            min_dist_to_river_or_tower=float(b["min_dist"]),
            total_hp=float(b["hp"]),
            in_our_half=bool(b["in_our_half"]),
            at_bridge=bool(b["at_bridge"]),
        ))
        if info.canonical == "Bat" and count >= 3:
            total_cost += 2.0
        elif info.is_swarm or info.is_instant_tower or info.canonical in (
            "Skeleton", "TombstoneHeroSkeleton", "Bat", "Goblin", "SpearGoblin",
            "RascalGirl", "Barbarian", "Goblin_dummy", "GoblinCurseGoblin",
        ):
            total_cost += info.cost
        else:
            total_cost += info.cost * min(count, 2)

    total_cost = min(total_cost, 10.0)
    return ThreatBundle(
        waves=waves,
        total_cost=round(total_cost, 2),
        max_threat_cost=max(w.info.cost for w in waves),
        has_air=any(w.info.is_air for w in waves),
        has_ground=any(not w.info.is_air for w in waves),
        has_heavy=any(w.info.is_heavy for w in waves),
        has_swarm=any(w.info.is_swarm or w.count >= 3 for w in waves),
        has_instant_tower=any(w.info.is_instant_tower for w in waves),
        has_building_wincon=any(w.info.is_building_wincon for w in waves),
        has_building_targeter=any(w.info.is_building_targeter for w in waves),
        has_splash_melee=any(w.info.is_splash_melee for w in waves),
        has_ranged=any(w.info.is_ranged for w in waves),
        all_dodgeable_cheap=all(w.info.is_dodgeable_cheap for w in waves),
        all_ignore_alone=all(w.info.ignore_alone for w in waves),
        min_dist_to_tower=min(w.min_dist_to_river_or_tower for w in waves),
        covered_count=covered_count,
        ignored_count=ignored_count,
    )


# ---------------------------------------------------------------------------
# Minimum-sufficient counter logic & elixir-efficiency penalty.
# ---------------------------------------------------------------------------

def is_sufficient_counter(card: DefenderSpec, bundle: ThreatBundle) -> tuple[bool, str]:
    """Return ``(is_sufficient, reason_tag)`` for a single card vs ``bundle``."""
    if bundle.is_empty:
        return True, "no_threat"
    if card.is_offensive_only:
        return False, "offensive_only"
    if bundle.is_only_air and not card.hits_air:
        return False, "cannot_hit_air"

    name = card.name

    # Pure air threats
    if bundle.is_only_air:
        if bundle.has_heavy and not bundle.has_swarm:
            if name in ("Musketeer", "Fireball"):
                return True, "air_heavy_counter"
            if name == "IceSpirits" and bundle.max_threat_cost <= 3.0:
                return True, "air_stall_cheap"
            return False, "weak_vs_heavy_air"
        if bundle.has_swarm or bundle.all_dodgeable_cheap:
            if name in ("IceSpirits", "Musketeer", "Fireball"):
                return True, "air_swarm_or_light_counter"
            return False, "cannot_hit_air"

    # Instant tower win-cons
    if bundle.has_instant_tower:
        names = {w.canonical for w in bundle.waves}
        if "GoblinBarrel" in names and not bundle.has_heavy:
            if name in ("Log", "IceSpirits", "Skeletons", "Fireball"):
                return True, "barrel_counter"
            return False, "barrel_poor_counter"
        if "Miner" in names and len(bundle.waves) == 1:
            if name in ("Skeletons", "IceSpirits", "IceGolemite", "Log", "Cannon", "Musketeer"):
                return True, "miner_counter"
        if "Graveyard" in names:
            if name in ("Log", "Skeletons", "IceGolemite", "IceSpirits", "Musketeer", "Fireball"):
                return True, "graveyard_counter"
        if "GoblinDrill" in names:
            if name in ("Log", "Skeletons", "IceGolemite", "Cannon", "Musketeer", "Fireball"):
                return True, "drill_counter"

    # Heavy beatdown / building targeters
    if bundle.has_heavy:
        names = {w.canonical for w in bundle.waves}
        big_push = bundle.total_cost >= 6.0 or (len(bundle.waves) >= 2 and bundle.has_heavy)
        if "RoyalHog" in names:
            if big_push:
                return (name in ("Fireball", "Cannon", "Musketeer", "IceGolemite", "Log")), "royal_hog_big_counter"
            return (name in ("Fireball", "Cannon", "Log", "IceGolemite", "Musketeer")), "royal_hog_counter"
        if bundle.has_air:
            if big_push:
                if name in ("Musketeer", "Fireball", "Cannon"):
                    return True, "mixed_big_push_counter"
                return False, "weak_vs_mixed_big_push"
            if name in ("Musketeer", "Fireball", "Cannon", "IceGolemite", "IceSpirits"):
                return True, "mixed_push_counter"
            return False, "weak_vs_mixed_push"
        if big_push:
            if name in ("Cannon", "Musketeer", "Fireball"):
                return True, "big_push_counter"
            if name == "IceGolemite" and bundle.total_cost <= 7.0:
                return True, "big_push_kite"
            return False, "too_weak_vs_big_push"
        if bundle.has_splash_melee:
            if name in ("IceGolemite", "Cannon", "Musketeer", "Fireball"):
                return True, "splash_heavy_counter"
            return False, "splashed_by_heavy"
        if bundle.has_building_targeter:
            if name in ("Cannon", "Musketeer", "Fireball", "Skeletons", "IceGolemite"):
                return True, "wincon_counter"
            return False, "poor_vs_wincon"
        if name in ("Skeletons", "IceGolemite", "Cannon", "Musketeer", "Fireball"):
            return True, "heavy_counter"
        return False, "poor_vs_heavy"

    # Light ground / ranged / swarm threats
    if bundle.has_splash_melee:
        if name in ("IceGolemite", "Log", "IceSpirits", "Cannon", "Musketeer", "Fireball"):
            return True, "splash_light_counter"
        return False, "splashed_light"
    if bundle.has_swarm:
        if name in ("Log", "IceSpirits", "Skeletons", "IceGolemite", "Fireball", "Cannon", "Musketeer"):
            return True, "swarm_counter"
    if name in ("Skeletons", "IceSpirits", "Log", "IceGolemite", "Cannon", "Musketeer", "Fireball"):
        return True, "light_counter"
    return False, "unknown_counter"


@dataclass
class CandidateEval:
    card: str
    hand_slot: int
    cost: float
    model_prob: float
    sufficient: bool
    suff_tag: str
    overspend: float
    eff_penalty: float
    other_penalty: float
    final_score: float
    action: dict[str, Any] | None = None


@dataclass
class CounterDecision:
    tick: int
    threat_summary: str
    threat_cost: float
    current_elixir: float
    candidates: list[CandidateEval]
    min_sufficient_card: str | None
    min_sufficient_cost: float | None
    model_card: str | None
    model_cost: float | None
    chosen_card: str | None
    chosen_cost: float | None
    chosen_slot: int | None
    chosen_action: dict[str, Any] | None
    overspend_delta: float
    model_overspend_delta: float
    overrode_model: bool
    reason: str
    source: str = "act"  # "act" | "bridge_defense" | "anti_leak"
    elixir_after: float = 0.0
    deficit_before: float = 0.0
    deficit_after: float = 0.0
    tower_dmg_outcome: int | None = None
    hold: bool = False
    covered_count: int = 0

    def to_log_dict(self) -> dict[str, Any]:
        return {
            "tick": int(self.tick),
            "source": self.source,
            "threat": self.threat_summary,
            "threat_cost": self.threat_cost,
            "covered_count": self.covered_count,
            "hold": self.hold,
            "elixir_before": round(self.current_elixir, 2),
            "elixir_after": round(self.elixir_after, 2),
            "deficit_before": round(self.deficit_before, 2),
            "deficit_after": round(self.deficit_after, 2),
            "tower_dmg_outcome": self.tower_dmg_outcome,
            "candidates": [
                {
                    "card": c.card,
                    "slot": c.hand_slot,
                    "cost": c.cost,
                    "p": round(c.model_prob, 4),
                    "sufficient": c.sufficient,
                    "tag": c.suff_tag,
                    "overspend": round(c.overspend, 2),
                    "eff_pen": round(c.eff_penalty, 3),
                    "other_pen": round(c.other_penalty, 3),
                    "score": round(c.final_score, 3),
                }
                for c in self.candidates
            ],
            "min_sufficient_card": self.min_sufficient_card,
            "min_sufficient_cost": self.min_sufficient_cost,
            "model_card": self.model_card,
            "model_cost": self.model_cost,
            "chosen_card": self.chosen_card,
            "chosen_cost": self.chosen_cost,
            "overspend_delta": round(self.overspend_delta, 2),
            "model_overspend_delta": round(self.model_overspend_delta, 2),
            "overrode_model": self.overrode_model,
            "reason": self.reason,
        }


# Default scoring knobs — first-principles tuned.
DEFAULT_OVERSPEND_PENALTY_PER_ELIXIR = 1.40
LIGHT_THREAT_OVERSPEND_PENALTY_PER_ELIXIR = 1.95
LOW_ELIXIR_BONUS_PENALTY_PER_ELIXIR = 0.45
PERMANENT_OVERSPEND_EXTRA_PENALTY = 0.60
DEFICIT_COMPOUNDING_PENALTY_PER_ELIXIR = 0.55
DEFICIT_SAFE_THRESHOLD = 1.5
RECENT_DEFENSE_WINDOW_TICKS = 50
RECENT_DEFENSE_SUPPRESS_COST = 3.0
TOWER_LOCK_DIST_WIRE = 2500.0  # <= 2.5 tiles


def _hold_decision(
    *,
    tick: int,
    bundle: ThreatBundle,
    current_elixir: float,
    running_deficit: float,
    model_card: str | None,
    model_cost: float | None,
    source: str,
    reason: str,
    candidates: list[CandidateEval] | None = None,
) -> CounterDecision:
    return CounterDecision(
        tick=int(tick),
        threat_summary=bundle.summary(),
        threat_cost=bundle.total_cost,
        current_elixir=float(current_elixir),
        candidates=candidates or [],
        min_sufficient_card=None,
        min_sufficient_cost=None,
        model_card=model_card,
        model_cost=model_cost,
        chosen_card=None,
        chosen_cost=0.0,
        chosen_slot=None,
        chosen_action=None,
        overspend_delta=0.0,
        model_overspend_delta=0.0,
        overrode_model=(model_card is not None),
        reason=reason,
        source=source,
        elixir_after=float(current_elixir),
        deficit_before=float(running_deficit),
        deficit_after=float(running_deficit),
        hold=True,
        covered_count=bundle.covered_count,
    )


def choose_counter_candidate(
    *,
    tick: int,
    bundle: ThreatBundle,
    candidates: Iterable[Mapping[str, Any]],
    model_card: str | None,
    current_elixir: float,
    hand: Iterable[str] | None = None,
    is_double_or_triple_elixir: bool = False,
    card_costs: Mapping[str, float] | None = None,
    source: str = "act",
    recent_def_card: str | None = None,
    recent_def_cost: float = 0.0,
    ticks_since_def: int | None = None,
    running_deficit: float = 0.0,
    overspend_penalty: float = DEFAULT_OVERSPEND_PENALTY_PER_ELIXIR,
) -> CounterDecision:
    """Rank legal candidate cards by model preference + elixir efficiency, or HOLD."""
    cand_list = list(candidates)
    model_spec = defender_spec(model_card, cost_override=(card_costs or {}).get(model_card)) if model_card else None
    model_cost_val = model_spec.cost if model_spec is not None else None

    if bundle.is_empty:
        return CounterDecision(
            tick=int(tick),
            threat_summary=bundle.summary(),
            threat_cost=bundle.total_cost,
            current_elixir=float(current_elixir),
            candidates=[],
            min_sufficient_card=None,
            min_sufficient_cost=None,
            model_card=model_card,
            model_cost=model_cost_val,
            chosen_card=model_card,
            chosen_cost=model_cost_val,
            chosen_slot=None,
            chosen_action=None,
            overspend_delta=0.0,
            model_overspend_delta=0.0,
            overrode_model=False,
            reason="all_threats_covered" if bundle.covered_count > 0 else "no_active_threat",
            source=source,
            elixir_after=max(0.0, float(current_elixir) - (model_cost_val or 0.0)),
            deficit_before=float(running_deficit),
            deficit_after=float(running_deficit),
            covered_count=bundle.covered_count,
        )

    # Law 1 — Zero-Spend Default on trivial free spawns (lone Skeletonx1-5,
    # Bat, Goblin_dummy, etc., cluster cost <= 1.5, unassisted by heavy/win-con).
    if bundle.is_trivial_free:
        # Never hijack an offensive HogRider push into a trivial spawn!
        if model_card == "HogRider" and source == "act":
            return CounterDecision(
                tick=int(tick),
                threat_summary=bundle.summary(),
                threat_cost=bundle.total_cost,
                current_elixir=float(current_elixir),
                candidates=[],
                min_sufficient_card=None,
                min_sufficient_cost=None,
                model_card=model_card,
                model_cost=model_cost_val,
                chosen_card=model_card,
                chosen_cost=model_cost_val,
                chosen_slot=None,
                chosen_action=None,
                overspend_delta=0.0,
                model_overspend_delta=0.0,
                overrode_model=False,
                reason="trivial_threat_allow_offense",
                source=source,
                elixir_after=max(0.0, float(current_elixir) - (model_cost_val or 0.0)),
                deficit_before=float(running_deficit),
                deficit_after=float(running_deficit),
                covered_count=bundle.covered_count,
            )
        # Hard veto: NEVER spend > 1 elixir (Cannon/Musketeer/Fireball/IceGolemite/Log)
        # on lone free spawned units — return HOLD and let the Princess Tower clear them.
        cheap_allowed = [
            raw for raw in cand_list
            if (cname := str(raw.get("card") or ""))
            and defender_spec(cname, cost_override=(card_costs or {}).get(cname)).cost <= 1.0 + 1e-6
            and defender_spec(cname, cost_override=(card_costs or {}).get(cname)).cost <= float(current_elixir) + 1e-6
        ]
        if source == "bridge_defense" or not cheap_allowed:
            return _hold_decision(
                tick=tick, bundle=bundle, current_elixir=current_elixir,
                running_deficit=running_deficit, model_card=model_card,
                model_cost=model_cost_val, source=source,
                reason=f"hold_trivial_spawn:{bundle.summary()}(cost={bundle.total_cost:.1f})",
            )
        # Even on act ticks, veto >1 el plays against lone free spawns.
        if model_cost_val is not None and model_cost_val > 1.0 + 1e-6:
            return _hold_decision(
                tick=tick, bundle=bundle, current_elixir=current_elixir,
                running_deficit=running_deficit, model_card=model_card,
                model_cost=model_cost_val, source=source,
                reason=f"hold_trivial_veto:{model_card}({model_cost_val:.0f})_vs_{bundle.summary()}",
            )
        cand_list = cheap_allowed

    if not cand_list:
        return CounterDecision(
            tick=int(tick),
            threat_summary=bundle.summary(),
            threat_cost=bundle.total_cost,
            current_elixir=float(current_elixir),
            candidates=[],
            min_sufficient_card=None,
            min_sufficient_cost=None,
            model_card=model_card,
            model_cost=model_cost_val,
            chosen_card=None,
            chosen_cost=None,
            chosen_slot=None,
            chosen_action=None,
            overspend_delta=0.0,
            model_overspend_delta=0.0,
            overrode_model=False,
            reason="no_candidates",
            source=source,
            elixir_after=float(current_elixir),
            deficit_before=float(running_deficit),
            deficit_after=float(running_deficit),
            covered_count=bundle.covered_count,
        )

    # First pass: determine defender spec & sufficiency for every affordable legal candidate.
    pre: list[tuple[Mapping[str, Any], DefenderSpec, bool, str]] = []
    for raw in cand_list:
        cname = str(raw.get("card") or "")
        if not cname:
            continue
        cost_ov = card_costs.get(cname) if card_costs else None
        spec = defender_spec(cname, cost_override=cost_ov)
        if spec.cost > float(current_elixir) + 1e-6:
            continue
        suff, tag = is_sufficient_counter(spec, bundle)
        pre.append((raw, spec, suff, tag))

    if not pre:
        return _hold_decision(
            tick=tick, bundle=bundle, current_elixir=current_elixir,
            running_deficit=running_deficit, model_card=model_card,
            model_cost=model_cost_val, source=source,
            reason="no_affordable_candidates",
        )

    suff_entries = [item for item in pre if item[2]]

    # Law 3 — Anti-Trickle Wait-to-Afford:
    # When a real heavy/medium threat (>= 4.0) is approaching (not yet locked
    # on our tower within <= 2.5 tiles), if ALL currently affordable cards are
    # insufficient AND a sufficient card is in hand within <= 1.5s of becoming
    # affordable, HOLD instead of feeding 1-2 el cards one by one.
    if (
        not suff_entries
        and bundle.total_cost >= 4.0
        and bundle.min_dist_to_tower > TOWER_LOCK_DIST_WIRE
        and hand is not None
    ):
        max_gap = 2.5 if is_double_or_triple_elixir else 1.5
        wait_targets: list[tuple[float, str]] = []
        for hcard in hand:
            if not hcard:
                continue
            hspec = defender_spec(str(hcard), cost_override=(card_costs or {}).get(str(hcard)))
            if hspec.cost <= float(current_elixir) + 1e-6:
                continue
            ok, _tag = is_sufficient_counter(hspec, bundle)
            gap = hspec.cost - float(current_elixir)
            if ok and 0.0 < gap <= max_gap + 1e-6:
                wait_targets.append((gap, hspec.name))
        if wait_targets:
            wait_gap, wait_card = min(wait_targets, key=lambda x: x[0])
            return _hold_decision(
                tick=tick, bundle=bundle, current_elixir=current_elixir,
                running_deficit=running_deficit, model_card=model_card,
                model_cost=model_cost_val, source=source,
                reason=f"anti_trickle_wait:{wait_card}(gap={wait_gap:.2f}el)_vs_{bundle.summary()}",
            )

    if suff_entries:
        min_item = min(suff_entries, key=lambda x: (x[1].cost, -float(x[0].get("prob", 0.0))))
        min_suff_card = min_item[1].name
        min_suff_cost = min_item[1].cost
    else:
        valid_tgt = [
            item for item in pre
            if not item[1].is_offensive_only and (not bundle.is_only_air or item[1].hits_air)
        ]
        fallback_pool = valid_tgt or pre
        min_item = min(fallback_pool, key=lambda x: (x[1].cost, -float(x[0].get("prob", 0.0))))
        min_suff_card = min_item[1].name
        min_suff_cost = min_item[1].cost

    # Adaptive penalty multiplier.
    per_el = LIGHT_THREAT_OVERSPEND_PENALTY_PER_ELIXIR if bundle.is_light else float(overspend_penalty)
    if float(current_elixir) < 5.0:
        per_el += LOW_ELIXIR_BONUS_PENALTY_PER_ELIXIR
    if (
        recent_def_card is not None
        and ticks_since_def is not None
        and ticks_since_def < RECENT_DEFENSE_WINDOW_TICKS
        and recent_def_cost >= RECENT_DEFENSE_SUPPRESS_COST
        and not (bundle.has_heavy and bundle.has_air)
    ):
        per_el += 1.00

    evals: list[CandidateEval] = []
    model_eval: CandidateEval | None = None
    for raw, spec, suff, tag in pre:
        prob = max(float(raw.get("prob", 0.0) or 0.0), 1e-6)
        log_p = math.log(prob)
        overspend = max(0.0, spec.cost - min_suff_cost)
        eff_pen = per_el * overspend
        if overspend > 0.0 and spec.is_permanent and suff_entries:
            eff_pen += PERMANENT_OVERSPEND_EXTRA_PENALTY
        if overspend > 0.0 and bundle.is_light and spec.cost > bundle.total_cost + 0.5:
            eff_pen += 0.85
        # Deficit penalty gated on paid-card delta AND low actual elixir reserve (< 3.5).
        proj_deficit = float(running_deficit) + overspend
        if overspend > 0.0 and float(current_elixir) < 3.5 and proj_deficit > DEFICIT_SAFE_THRESHOLD:
            eff_pen += DEFICIT_COMPOUNDING_PENALTY_PER_ELIXIR * overspend * min(3.0, proj_deficit - DEFICIT_SAFE_THRESHOLD)

        other_pen = 0.0
        if bundle.is_only_air and not spec.hits_air:
            other_pen += 8.0
        if spec.is_offensive_only:
            other_pen += 5.0
        if not suff:
            other_pen += 2.8

        min_bonus = 0.35 if (suff and abs(spec.cost - min_suff_cost) < 1e-6) else 0.0
        final_score = log_p + min_bonus - eff_pen - other_pen

        ev = CandidateEval(
            card=spec.name,
            hand_slot=int(raw.get("hand_slot", -1)),
            cost=spec.cost,
            model_prob=prob,
            sufficient=suff,
            suff_tag=tag,
            overspend=overspend,
            eff_penalty=eff_pen,
            other_penalty=other_pen,
            final_score=final_score,
            action=dict(raw["action"]) if raw.get("action") is not None else None,
        )
        evals.append(ev)
        if model_card is not None and spec.name == model_card:
            if model_eval is None or ev.model_prob > model_eval.model_prob:
                model_eval = ev

    evals.sort(key=lambda e: (-e.final_score, e.cost, -e.model_prob))
    best = evals[0]
    if model_eval is None:
        model_eval = max(evals, key=lambda e: e.model_prob)

    overrode = best.card != model_eval.card
    model_overspend = model_eval.overspend
    chosen_overspend = best.overspend

    if not overrode:
        reason = "kept_model_min_sufficient" if chosen_overspend <= 1e-6 else f"kept_model_safe_spend(+{chosen_overspend:.0f}el)"
    elif bundle.is_only_air and not defender_spec(model_eval.card).hits_air:
        reason = f"air_guard:{model_eval.card}({model_eval.cost:.0f})->{best.card}({best.cost:.0f})"
    elif defender_spec(model_eval.card).is_offensive_only:
        reason = f"defense_no_hog:{model_eval.card}({model_eval.cost:.0f})->{best.card}({best.cost:.0f})"
    elif model_overspend > chosen_overspend:
        reason = (
            f"downgraded_overspend:{model_eval.card}({model_eval.cost:.0f})"
            f"->{best.card}({best.cost:.0f})"
            f"(saved_{model_overspend - chosen_overspend:.0f}el)"
        )
    elif not model_eval.sufficient and best.sufficient:
        reason = f"upgraded_sufficient:{model_eval.card}({model_eval.cost:.0f})->{best.card}({best.cost:.0f})"
    else:
        reason = f"efficiency_rerank:{model_eval.card}({model_eval.cost:.0f})->{best.card}({best.cost:.0f})"

    return CounterDecision(
        tick=int(tick),
        threat_summary=bundle.summary(),
        threat_cost=bundle.total_cost,
        current_elixir=float(current_elixir),
        candidates=evals,
        min_sufficient_card=min_suff_card,
        min_sufficient_cost=min_suff_cost,
        model_card=model_eval.card,
        model_cost=model_eval.cost,
        chosen_card=best.card,
        chosen_cost=best.cost,
        chosen_slot=best.hand_slot,
        chosen_action=best.action,
        overspend_delta=chosen_overspend,
        model_overspend_delta=model_overspend,
        overrode_model=overrode,
        reason=reason,
        source=source,
        elixir_after=max(0.0, float(current_elixir) - best.cost),
        deficit_before=float(running_deficit),
        deficit_after=float(running_deficit) + chosen_overspend,
        hold=False,
        covered_count=bundle.covered_count,
    )


class CounterDecisionLogger:
    """Append-only JSONL diagnostic logger for counter-cost decisions."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self._fh = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self.path.open("a", encoding="utf-8")

    def log(self, decision: CounterDecision) -> None:
        if self._fh is None:
            return
        self._fh.write(json.dumps(decision.to_log_dict(), separators=(",", ":")) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            finally:
                self._fh = None
