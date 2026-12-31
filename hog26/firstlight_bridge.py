"""FirstLight_CR (pretrained V4) adapter for the RoyaleBot live bridge.

Wraps a FirstLight checkpoint behind the same duck-typed interface as
``royalebot.bridge.Bridge`` (``step``/``sent``/``reset``/``team``/
``decision_ticks``) so ``hog26.play_live`` can drive a live battle with it:

    .venv/bin/python -m hog26.play_live --bot firstlight:specialist2

Aliases:
    specialist2 -> refs/FirstLight_CR/checkpoints/2_6hog_expert/hog26-specialist2.pt (main tree)
    specialist1 -> refs/FirstLight_CR/checkpoints/2_6hog_expert/hog26-specialist1.pt (main tree)
    general     -> refs/FirstLight_CR/checkpoints/General/checkpoint-step-00000460.pt (main tree)
    everlight   -> refs/FirstLight_CR_yes_delay/checkpoints/Everlight/v15-general-il100-kl5e-2-v80.pt
    <path>.pt   -> that checkpoint; tree inferred (paths under the yes-delay
                   worktree or containing "Everlight" use that tree, else main)

The adapter launches ``native_runner.training.v4.serve_policy`` as a CPU
subprocess in the matching FirstLight tree and translates RoyaleViser
``Frame`` snapshots into V4 ``ObservationV1`` JSON dicts:

* coordinates/tick scale already match (50 ms ticks, 1000 units/tile);
* placement masks are computed through the existing RoyaleBot -> royalesim
  path (``Bridge``-style ``BattleState`` + ``TileActionParser.action_mask``,
  pitch 1 => 32x18 engine-frame planes, flipped back to native for seat 1);
* deploy/``action_executed`` events are synthesized from newly appearing
  entity uids (own plays are confirmed from hand changes) and fed to the
  serve process exactly once, attached to the next observe/act;
* our in-flight plays are tracked as pending actions (hand slot blocked,
  elixir reserved) until the hand changes or 60 ticks pass, so the model
  never double-casts the same slot across the ~1 s live deploy delay;
* entities whose card/form cannot be resolved in FirstLight's catalog
  (``native_data_global_id``) are dropped and logged instead of crashing
  the production tensorizer; hero ability outputs are dropped and logged
  (GameLink has no ability-press op yet), unless ``enable_hero_abilities``
  is set, which synthesizes local Hero presence into ``ability_state`` and
  exposes native ``activate_ability`` emissions via ``ability_emits`` for
  the opt-in async ADB tapper;
* Sprint-2: opponent spell projectiles (Goblin Barrel / Fireball /
  Rocket) are tracked across frames and emitted at LAUNCH as native
  FL projectile entities (``projectile_state`` + native projectile
  global id) with the cast event at launch tick and predicted landing,
  instead of reacting only when BarrelGoblins spawn; all other opponent
  spell casts are synthesized from opponent hand changes so FL's
  tracker deducts the true live enemy elixir.  Serve subprocess is
  warmed up at construction, reconnect-buffer replay frames (identical
  signatures) are skipped, and plays are suppressed after decided
  regulation (tick>=3600, crowns untied);
* the opponent deck is unknown live: the guessed deck (the frame's opponent
  deck when reported, otherwise a mirror of ours) is fixed in the episode
  config because FirstLight's public tracker requires both decks up front.
  A newly revealed opponent card outside the guessed deck triggers an
  episode restart with that slot reconciled and the full play history
  replayed from battle start, so tracker enemy elixir/cycle stay exact
  (``opp_deck_restarts``); plays are never silently discarded;
* every live form/card resolves through audited alias tables
  (``FORM_ALIASES``/``CARD_ALIASES``; ``hog26.audit_firstlight_catalog``) —
  spawned forms (BarrelGoblin, Golemite, ...) and 16.635-only cards map to
  their FirstLight archetype instead of being dropped, with a logged
  kind-based fallback as the last resort;
* live Level-16-era HP is rescaled per-entity onto FirstLight's Level-11
  absolute scale (exact hp/max_hp ratios preserved), and our own
  Cannon/Skeletons play counts drive evolved-form codes/cycle tracking
  because Null's reports ``evo=[[], []]``.

Failure policy: ``step`` never raises into the live loop. Any serve error
ends/restart the episode in the subprocess and that decision becomes a
WAIT; the battle itself is never dropped by this adapter.

Offline validation (no phone)::

    .venv/bin/python -m hog26.play_live --bot firstlight:specialist2 --check

Frame inspection for the first Training Camp diagnostic::

    .venv/bin/python -m hog26.firstlight_bridge --inspect-session session.jsonl
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import time
import traceback
from collections import Counter
from dataclasses import dataclass, field
from types import SimpleNamespace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
MAIN_TREE = ROOT / "refs" / "FirstLight_CR"
YES_TREE = ROOT / "refs" / "FirstLight_CR_yes_delay"
FIRST_DECISION_TICK = 90
DECISION_TICKS = 5
# Bridge-pressure override.  Live audit (18 games, hero_audit_30) showed the
# bot's natural play cadence is ~61 ticks (~6 s), while a threat deployed at
# the bridge crosses the river and hits a tower in ~30-40 ticks.  Slow
# beatdowns from the back were handled fine (14% late, ~174 dmg); bridge
# pressure was not (46% late, ~858 dmg).  This guard does NOT choose a card or
# a tile: it fires the model's own forced-ACT argmax the moment a fresh enemy
# troop reaches the bridge zone.  Default 15 ticks = max one override per
# 0.75 s; 0 disables it.
BRIDGE_DEFENSE_COOLDOWN_TICKS = 15
BRIDGE_DEFENSE_PER_THREAT_TICKS = 60
BRIDGE_DEFENSE_ZONE_MARGIN = 4000
BRIDGE_DEFENSE_MIN_ELIXIR = 2.0
# Sprint-2 (t2 audit): hand-change lag after a made play is a median of
# exactly 40 ticks in fl_everlight_t2_live.jsonl (p99 = 41).  The old flat
# 60-tick timeout could false-timeout a made play whose hand update was
# delayed by a stall, freeing the slot for a doomed re-send (a refusal
# source).  Confirmed plays (play_result ok) get 100 ticks; unconfirmed
# (lost play_result) keep a shorter 70-tick lock.
PENDING_TIMEOUT_TICKS = 70
PENDING_TIMEOUT_CONFIRMED_TICKS = 100
# A refused hand slot is masked out for a short cooldown so a deterministic
# policy cannot re-submit the same refused card every 10-tick decision
# (Game-12: 13 straight IceSpirits refusals t=3471-3589).
REFUSAL_SLOT_COOLDOWN_TICKS = 30
# Enemy spells synthesized from opponent hand changes (Sprint-2 #3):
# cards whose plays already arrive via spawn synthesis (Graveyard,
# Clone) or whose event card is a copy of another card (Mirror) are
# excluded to avoid double-counting in FirstLight's tracker.
SPELL_EVENT_EXCLUDE = {"Graveyard", "Clone", "Mirror"}
# Enemy spell projectiles worth emitting as FL projectile entities.
# Arrows (30-arrow waves) get the tracker event only.
SPELL_PROJECTILE_ENTITIES = {"GoblinBarrel": "GoblinBarrelSpell",
                             "Fireball": "FireballSpell",
                             "Rocket": "RocketSpell"}
# Fallback native projectile global IDs (verified identical in both
# FirstLight trees via build_projectile_catalog); the catalog snippet
# extraction overrides these per-tree when available.
SPELL_PROJECTILE_GIDS_FALLBACK = {"GoblinBarrelSpell": 10000013,
                                  "FireballSpell": 10000000,
                                  "RocketSpell": 10000012,
                                  "ArrowsSpell": 10000004,
                                  "LogProjectile": 10000031}
HOG_DECK_NAMES = (
    "HogRider", "Musketeer", "IceGolemite", "Cannon",
    "Fireball", "Log", "Skeletons", "IceSpirits",
)
ALIASES: dict[str, tuple[Path, str]] = {
    "specialist2": (MAIN_TREE, "checkpoints/2_6hog_expert/hog26-specialist2.pt"),
    "specialist1": (MAIN_TREE, "checkpoints/2_6hog_expert/hog26-specialist1.pt"),
    "general": (MAIN_TREE, "checkpoints/General/checkpoint-step-00000460.pt"),
    "everlight": (YES_TREE, "checkpoints/Everlight/v15-general-il100-kl5e-2-v80.pt"),
}
# Canonical tower geometry in wire units (1000/tile), as in FL fixtures.
TOWER_POS = {
    (0, "king"): (9000, 3000),
    (0, "princess_left"): (3500, 6500),
    (0, "princess_right"): (14500, 6500),
    (1, "king"): (9000, 29000),
    (1, "princess_left"): (3500, 25500),
    (1, "princess_right"): (14500, 25500),
}
TOWER_ENTITY_ID = {
    (0, "king"): 1, (0, "princess_left"): 2, (0, "princess_right"): 3,
    (1, "king"): 4, (1, "princess_left"): 5, (1, "princess_right"): 6,
}
PRINCESS_TROOP_ID = 159_000_000

# ---------------------------------------------------------------------------
# Track-1 (2026-12-11 overnight): catalog aliasing, HP normalization, evo.
#
# FirstLight's catalogs (both trees, identical 122 specs / 222 forms) predate
# some 16.635 forms, and Null's frames report *spawned* form names
# (BarrelGoblin, Golemite, ElixirGolem2, ...) whose parent card is only in
# ``extra.card_id``.  The tables below are the complete bidirectional map,
# verified by ``hog26.audit_firstlight_catalog`` against every unit/card in
# royalesim's 16.635 catalog: no live entity is ever silently dropped.
FORM_ALIASES: dict[str, str] = {
    # Spell-spawned: FL training represents Goblin Barrel's three goblins as
    # Goblins-card entities with the Goblin_Stab archetype (spawn-wave test in
    # FirstLight_CR_yes.../test_training_v4_complex_topologies.py:44).
    "BarrelGoblin": "Goblin_Stab",
    "GoblinCurseGoblin": "Goblin",
    "DeadlyGoblin": "Goblin_Stab",
    "BabyGoblin": "Goblin",
    "GoblinParty": "Goblin_Stab",
    "SpearGoblinParty": "SpearGoblin",
    "GoblinBrawlerParty": "GoblinBrawler",
    "GoblinBrawlerDouble": "GoblinBrawler",
    "GoblinHut": "GoblinHut_Rework",
    "GoblinHut_Rework_SpearGoblin": "SpearGoblin",
    "Fisherbarrel": "Goblin_Stab",
    "ThreeMusketeer": "Musketeer",
    "ThreeMusketeer_Rework": "Musketeer",
    "YetAnotherBat": "Bat",
    "YetAnotherSkeleton": "Skeleton",
    "AxeMan_Small": "AxeMan",
    "DarkPrince_Small": "DarkPrince",
    "Prince_Chess": "Prince",
    "ArcherQueen_Chess": "ArcherQueen",
    "EliteArcher_Chess": "EliteArcher",
    "Bomber_Chess": "Bomber",
    "Recruit_Chess": "Recruit",
    "SkeletonWarrior_SpookyChess": "SkeletonWarrior",
    "SuperArcher": "Archer",
    "SuperEliteArcher": "EliteArcher",
    "SuperHogRider": "HogRider",
    "SuperHogRider_Terry": "HogRider",
    "SuperIceGolemite": "IceGolemite",
    "SuperKnight": "Knight",
    "SuperMiniPekka": "MiniPekka",
    "SuperWitch": "Witch",
    "SuperLavaHound": "LavaHound",
    "SuperLavaHound2": "LavaHound",
    "ElectroGiant_EV1": "ElectroGiant",
    "Giant_EV1": "Giant",
    "Ghost_EV1_Summon_Base": "Ghost",
    "GoblinCannon": "GoblinCage",
    "GoblinPartyHut": "GoblinHut_Rework",
    "MagicBomb": "GiantSkeletonBomb",
    "CommonBomb": "GiantSkeletonBomb",
    "ThrownBomb": "GiantSkeletonBomb",
    "DragonEgg": "BabyDragon",
    "TowerCannoneer": "Cannon",
    "Chef": "Cannon",
    "TowerKnifeThrower": "Cannon",
    "GoblinQueenTower": "Cannon",
    "GoblinQueenTowerTopCharacter": "Cannon",
    "Event_VoodooHog": "HogRider",
    "ElixirCollectorNeutral": "ElixirCollector",
    "DarkElixirCollector": "ElixirCollector",
    "Mortar_Unowned": "Mortar",
    "BushGoblin": "Goblin",
    # MegaMonk (royalesim 0.1.73): hp=3800, dmg=140, speed=45,
    # target_only_buildings=True (boss tank), vs Monk hp=865/speed=60/all-targets.
    "MegaMonk": "Golem",
    # MinionGiant (16.635, card 26000107, not in FL's 122 supported cards):
    # 4-el flying, building-targeting, ranged homing projectile (hp=710,
    # dmg=60, hit_speed_ms=1700, speed=60), NO bomb / NO death damage.
    # Balloon (melee bomb dmg=250, no projectile) caused wrong reactions;
    # LavaHound is the only ranged building-targeting flying troop in FL.
    "MinionGiant": "LavaHound",
    "PrinceBuff": "Prince",
    "TriWizard": "Wizard",
    # BarbarianLauncher (royalesim 0.1.73): 5-el building (hp=575, lifetime=30s).
    "BarbarianLauncher": "BarbarianHut",
    "Neutral_RageBarbarians": "RageBarbarian",
    "CapturableSparky": "ZapMachine",
    "CapturableArcherQueen": "ArcherQueen",
    "ZapMachine_Unowned": "ZapMachine",
    "ZapMachine_Owned": "ZapMachine",
    "Mortar_Owned": "Mortar",
    "Tombstone_Skeleton": "Skeleton",
    "Tombstone_Skeleton_SK": "Skeleton",
    # League-1 (92873 M4/M8/M10, 615 alias fallbacks): TombstoneHero and the
    # Voodoo event spawn forms.  Every one of these names *is* a native
    # FirstLight archetype (TombstoneHeroSkeleton 1545925260,
    # TombstoneHero_Monster_Passive 2709822912, VoodooHog 34000081,
    # Goblin_dummy 1215270468), but their live ``extra.card_id``
    # (#203000088 / #203000002 / -1) names no card spec, so card resolution
    # failed first and the entity fell through to the Knight/Cannon
    # last-resort archetype.  These aliases only supply the owning card; the
    # exact native gid still wins via _form_candidates exact-first ordering.
    "TombstoneHeroSkeleton": "Skeleton",
    "TombstoneHero_Monster_Passive": "Tombstone",
    "TombstoneHero_Monster_Active": "Tombstone",
    # VoodooHog (246 base HP, 1200 ms hits, range 750, mass 2, targets
    # buildings) is literally a weakened hog: its FL form exists, its card is
    # the Hog Rider it was cursed from (same mapping as Event_VoodooHog).
    "VoodooHog": "HogRider",
    "Goblin_dummy": "Goblin",
    # 16.635 ability/subform units seen in the other recorded runs (the same
    # class of unnamed ``#130.../ #203...`` card ids as League 1).  Each name
    # is a native FirstLight archetype already, so the exact gid still wins;
    # the alias only supplies the owning card for the entity's card_id.
    #   Furnace_EV1            = Evo FirespiritHut (deck card FirespiritHut)
    #   electro_dragon_ev1     = Evo Electro Dragon
    #   SpearGoblinGiant_EV1   = Goblin Giant's spear-goblin rider
    #   SkeletonTrooper        = Balloon Hero death spawn (756 live HP, ground
    #                            melee; RoyalRecruits is the closest ground
    #                            troop HP, 547 L11 vs 473 expected)
    #   WizardHero_air         = Wizard Hero's airborne subform
    #   BerserkerHero_BearForm = Berserker Hero ability transform
    #   Wallbreaker_mini       = Evo Wallbreakers' small bomb carrier
    "Furnace_EV1": "FirespiritHut",
    "electro_dragon_ev1": "ElectroDragon",
    "SpearGoblinGiant_EV1": "SpearGoblins",
    "SkeletonTrooper": "RoyalRecruits",
    "WizardHero_air": "Wizard",
    "BerserkerHero_BearForm": "Berserker",
    "Wallbreaker_mini": "Wallbreaker",
    "SkeletonContainer": "Skeleton",
    "SkeletonContainerNew": "Skeleton",
    # ElixirBarrel (royalesim 0.1.73): hp=977 stationary passive elixir structure.
    "ElixirBarrel": "ElixirCollector",
    "SuperMiniPekkaPancakes": "MiniPekka",
    "VinesBottle": "RageBottle",
    "DarkElixir_Bottle": "RageBottle",
    "HealBottle": "RageBottle",
    "InvisibilityBottle": "RageBottle",
    "CloneBottle": "RageBottle",
    "SpellCauldron": "RageBottle",
    "SpellCauldron_effect": "RageBottle",
    "Cannoneer": "Cannon",
    "DaggerDuchess": "Cannon",
    "GoblinRocketSilo": "InfernoTower",
    "GoblinRocketSilo1": "InfernoTower",
    "GoblinRocketSilo2": "InfernoTower",
    # UC Phase-1 (t3 audit): 16.635 Evo/Hero subforms whose FL archetype is
    # the base troop (exact native Evo/Hero gids, where the FL catalog has
    # them, still win via _form_candidates exact-first ordering).
    "ElectroWizardHero": "ElectroWizard",
    # Hero Ice Wizard (u75 live M11): FloatingCube is the hero's attached
    # display cube (SpawnAttach, follows parent, same HP, no attack/target);
    # IceCube is the ability's immobile ground cube (NO_MOVE/NO_ATTACK,
    # 5s life, targetable occluder) -> stationary Cannon building proxy.
    "IceWizardHeroFloatingCube": "IceWizard",
    "IceWizardHero_IceCube": "Cannon",
    "Witch_EV1_Healing_Skeleton": "Skeleton",
    "Witch_EV1_Skeleton_Interval": "Skeleton",
    # Phase-2 hotfix (t4 Match 2): Evo RageBarbarian death ghost is a
    # RageBarbarian-card entity (native ghost gid still wins exact-first);
    # it is a death spawn, never a direct play (see _entity_resolution).
    "RageBarbarianEvoGhost": "RageBarbarian",
}

# Pure visual props that must never become entities.  TombstoneHero deploys
# two 3,719,996-HP ``*_visual_dummy`` sprites (plus a ``broken`` variant) that
# sit at the deploy point forever: no movement, no target, no attack, no card
# (``extra.card_id`` #203000088 names nothing).  Before League 1 they were
# resolved through the Knight/Cannon last-resort archetype, which injected
# phantom 3.7M-HP troops into every observation (615 alias fallbacks across
# M4/M8/M10) and poisoned both the policy and the ``unknown_cards`` audit.
VISUAL_DUMMY_MARKER = "visual_dummy"


def _is_visual_dummy(name: Any) -> bool:
    """True for live render-only dummy entities (TombstoneHero props)."""
    return VISUAL_DUMMY_MARKER in str(name or "").lower()

# UC Phase-1 (t3 audit, 1,996 alias fallbacks over 7 live matches): Null
# reports runtime form names (Cannon_EV1, MegaKnight_EV1, BalloonHero,
# DarkPrinceHero_Walking, SkeletonArmy_EV1_Soldier, plain Goblin, ...)
# whose ``extra.card_id`` is an unnamed ``#13...``/``#203...`` id, and the
# hero/evo status bits are always 0 live (36,090/36,090 units in t3), so
# name-based resolution is the only path.  The old resolver only consulted
# stripped ``_EV1`` stems for the *gid* search, after a card lookup that
# itself failed on those names -- every such unit fell through to the
# Knight/Cannon last-resort archetype.  ``_variant_stems`` generates the
# programmatic stems (exact -> strip subform/_EV1/Hero suffixes ->
# singular/plural) consulted by both card and gid resolution, so future
# unseen 16.635.1 Evo/Hero forms resolve to their base card automatically.
_VARIANT_TRAILING_SUFFIXES = (
    "_Flag_Building", "_Healing_Skeleton", "_Skeleton_Interval",
    "_Walking", "_Mount", "_Bomb", "_Soldier", "_General", "_Spectral",
    "_Base", "_Dummy", "_Chess", "_Small", "_Party", "_Rework",
    "_SpookyChess", "EvoGhost", "Ghost", "BottleEvo", "Bottle", "Evo",
)


def _variant_stems(name: str | None) -> list[str]:
    """Ordered candidate stems for a live form name (exact first)."""
    if not name:
        return []
    out: list[str] = []

    def add(x: str) -> None:
        if x and x not in out:
            out.append(x)

    add(name)
    cur = name
    changed = True
    while changed:
        changed = False
        for suf in _VARIANT_TRAILING_SUFFIXES:
            if cur.endswith(suf) and len(cur) > len(suf):
                cur = cur[: -len(suf)]
                add(cur)
                changed = True
                break
    if "_EV1" in cur:
        cur = cur.split("_EV1", 1)[0]
        add(cur)
    if cur.endswith("Hero") and len(cur) > 4:
        cur = cur[:-4]
        add(cur)
    add(cur)
    for stem in list(out):
        if stem.endswith("s") and len(stem) > 1:
            add(stem[:-1])
        add(stem + "s")
    return out


def _is_musketeer_form(name: Any) -> bool:
    """True for live Musketeer units including the Hero/spawned form names.

    Null's frames report ``MusketeerHero`` (and occasionally form suffixes)
    rather than the card name ``Musketeer``.  Matching the card name only made
    ``enable_hero_abilities`` synthesize no ``ability_state`` and emit no
    ``activate_ability`` for a deployed Hero Musketeer.
    """
    base = str(name or "").split("_", 1)[0]
    if base.endswith("Hero") and len(base) > 4:
        base = base[:-4]
    return base == "Musketeer"


# Live form -> FirstLight *card* overrides for the entity's card_id.  Only
# spell-spawn cases differ from the parent card in extra.card_id.
ENTITY_CARD_ALIASES: dict[str, str] = {
    "BarrelGoblin": "Goblins",
    "Fisherbarrel": "Goblins",
}
# Live form -> FirstLight *tracker event* card (the card whose play spawned
# the unit).  Used only for opponent action_executed synthesis.
SPAWN_EVENT_CARDS: dict[str, str] = {
    "BarrelGoblin": "GoblinBarrel",
    "Fisherbarrel": "GoblinBarrel",
    "Skeleton_Graveyard": "Graveyard",
}
# 16.635 cards absent from FirstLight's 15.535-era spec catalog (event /
# party / chess variants) -> closest mechanical archetype, never dropped.
CARD_ALIASES: dict[str, str] = {
    "SuperWitch": "Witch",
    "SuperLavaHound": "LavaHound",
    "SuperEliteArcher": "EliteArcher",
    "SuperHogRider": "HogRider",
    "SuperHogRiderTerry": "HogRider",
    "SuperIceGolemite": "IceGolemite",
    "SuperArcher": "Archer",
    "SuperMiniPekka": "MiniPekka",
    "SuperKnight": "Knight",
    "PrinceBuff": "Prince",
    "TriWizards": "Wizard",
    "RoyalRecruits_Chess": "RoyalRecruits",
    "SkeletonWarriors_SpookyChess": "SkeletonWarriors",
    # MergeMaiden (28000025) is natively supported in FL; both subforms are
    # native FL forms (410228246 / 503243775) so exact gid wins while card_id
    # maps to their true owning card instead of Witch / BabyDragon.
    "MergeMaiden_Normal": "MergeMaiden",
    "MergeMaiden_Mounted": "MergeMaiden",
    # MinionGiant: 4-el flying ranged building-targeter (see FORM_ALIASES).
    "MinionGiant": "LavaHound",
    # BarbarianLauncher: 5-el building (hp=575, lifetime=30s) -> BarbarianHut.
    "BarbarianLauncher": "BarbarianHut",
    "GoblinPartyHut": "GoblinHut",
    # Consistent with FORM_ALIASES["GoblinRocketSilo*"] = "InfernoTower" (building).
    "GoblinRocketSilo": "InfernoTower",
    "GlobalClone": "Clone",
    "GoblinPartyRocket": "Rocket",
    # WarmSpell (28000021): 1-el zero-damage buff/healing spell -> Heal
    # (28000016, supported in FL), NOT 4-el 269-damage Fireball.
    "WarmSpell": "Heal",
    # GlobalLightning (royalesim 0.1.73): 1-el dmg=10 event spell, NOT 6-el Lightning.
    "GlobalLightning": "Zap",
}
# Level-11 canonical tower HP (FirstLight tensorizer training scale;
# royalesim STAT_BASE_LEVEL provenance: princess 3052 / king 4824 at L11).
TOWER_L11_HP = {"king": 4824.0, "princess_left": 3052.0, "princess_right": 3052.0}
# Live calibrated ladder multipliers: L11 = 256%, live own cards/towers are L15 = 372%
# (measured live own tower max_hp [king 7032, princess 4424, princess 4424] and card
# max_hp: Hog 2466, Musketeer 1049, IceGolemite 1785, Skeletons 119, Cannon 1197,
# IceSpirits 312).  The old fixed 256/409 L16 ratio under-scaled live L15 forms by
# 372/409 and mismatched L11 sim frames; fallback uses the live L15 ratio.
HP_L11_OVER_L15 = 256.0 / 372.0
# Kept for backwards-compatible references; no longer the default fallback.
HP_L11_OVER_L16 = 256.0 / 409.0
_l11_hp_table: dict[str, float] | None = None
_l11_hp_table_version: str | None = None

# Live form aliases for forms absent as exact keys in the 16.635 card table.
L11_FORM_ALIASES: dict[str, str] = {
    "TombstoneHeroSkeleton": "Skeleton",
    "BerserkerHero_BearForm": "Berserker_hero",
}


def l11_hp_table() -> dict[str, float]:
    """Level-11 HP per unit/card/evo/hero form from royalesim's 16.635 table.

    Uses ``royalesim.EMBEDDED_CARDS_160635007_20261103_JSON`` (the live/engine
    16.635 table), NOT the stale 15.535 ``EMBEDDED_CARDS_JSON``.  Includes
    nested ``tables`` carried on hero_forms/evolutions (hero variants such as
    DarkPrinceHero_Walking, MusketeerTurret, TombstoneHero_Monster_Active,
    GoblinHero, SkeletonTrooper, etc.) and canonical camelCase hero aliases
    (IceGolemite_hero -> IceGolemiteHero).  L11 = floor(base * 256 / 100).
    """
    global _l11_hp_table, _l11_hp_table_version
    if _l11_hp_table is not None:
        return _l11_hp_table
    table: dict[str, float] = {}
    version = ""
    try:
        import royalesim

        raw = getattr(royalesim, "EMBEDDED_CARDS_160635007_20261103_JSON", None)
        if not raw:
            raise AttributeError(
                "royalesim missing EMBEDDED_CARDS_160635007_20261103_JSON (16.635 table)"
            )
        data = json.loads(raw)
        version = str(data.get("version") or "")

        def _l11(hp: Any) -> float:
            return float(int(hp) * 256 // 100)

        def add_units(units: Any) -> None:
            if not isinstance(units, dict):
                return
            for name, unit in units.items():
                if not isinstance(unit, dict):
                    continue
                hp = unit.get("hitpoints")
                if hp:
                    table.setdefault(str(name), _l11(hp))

        def add_cards(cards: Any) -> None:
            if not isinstance(cards, list):
                return
            for card in cards:
                if not isinstance(card, dict):
                    continue
                hp = card.get("hitpoints")
                if not hp:
                    continue
                nm = card.get("name")
                if nm:
                    table.setdefault(str(nm), _l11(hp))
                sc = card.get("summon_character")
                if sc:
                    table.setdefault(str(sc), _l11(hp))
                sc2 = card.get("second_summon")
                if sc2:
                    table.setdefault(str(sc2), _l11(hp))

        def add_evos(evos: Any) -> None:
            if not isinstance(evos, list):
                return
            for evo in evos:
                if not isinstance(evo, dict):
                    continue
                hp = evo.get("hitpoints")
                name = str(evo.get("name") or "")
                base = str(evo.get("form_of") or "")
                if hp:
                    val = _l11(hp)
                    keys = [name, f"{base}_EV1" if base else "", evo.get("summon_character")]
                    for k in keys:
                        if k:
                            table.setdefault(str(k), val)
                nested = evo.get("tables") or {}
                if isinstance(nested, dict):
                    add_units(nested.get("units"))
                    add_cards(nested.get("cards"))
                    add_evos(nested.get("evolutions"))
                    add_heroes(nested.get("hero_forms"))

        def add_heroes(heroes: Any) -> None:
            if not isinstance(heroes, list):
                return
            for hero in heroes:
                if not isinstance(hero, dict):
                    continue
                hp = hero.get("hitpoints")
                name = str(hero.get("name") or "")
                base = str(hero.get("form_of") or "")
                if hp:
                    val = _l11(hp)
                    keys = {
                        name,
                        name.replace("_hero", "Hero") if "_hero" in name else "",
                        base + "Hero" if base else "",
                        base + "_hero" if base else "",
                        base + "Hero_Base" if base else "",
                    }
                    for k in keys:
                        if k:
                            table.setdefault(k, val)
                nested = hero.get("tables") or {}
                if isinstance(nested, dict):
                    add_units(nested.get("units"))
                    add_cards(nested.get("cards"))
                    add_evos(nested.get("evolutions"))
                    add_heroes(nested.get("hero_forms"))

        add_units(data.get("units"))
        add_cards(data.get("cards"))
        add_evos(data.get("evolutions"))
        add_heroes(data.get("hero_forms"))
    except Exception:
        table = {}
        version = ""
    _l11_hp_table = table
    _l11_hp_table_version = version
    return table


def l11_hp_for_form(form_name: str | None) -> float | None:
    """Return the 16.635 Level-11 HP reference for a live/engine form name."""
    if not form_name:
        return None
    table = l11_hp_table()
    name = str(form_name)
    for cand in (
        name,
        L11_FORM_ALIASES.get(name),
        FORM_ALIASES.get(name),
        L11_FORM_ALIASES.get(FORM_ALIASES.get(name, "")),
    ):
        if cand and cand in table:
            return table[cand]
    return None

_catalog_cache: dict[str, dict[str, Any]] = {}
_ckpt_meta_cache: dict[tuple[str, int, int], Path | None] = {}


def _tree_from_hint(hint: Any) -> Path | None:
    if hint is None:
        return None
    if isinstance(hint, Path):
        return hint
    text = str(hint).strip()
    if not text:
        return None
    low = text.lower()
    if low in ("yes", "yes_delay", "yes-delay", "everlight", "firstlight_cr_yes_delay"):
        return YES_TREE
    if low in ("main", "firstlight_cr", "no_delay", "no-delay"):
        return MAIN_TREE
    if "FirstLight_CR_yes_delay" in text or "Everlight" in text:
        return YES_TREE
    cand = Path(text).expanduser()
    if cand.is_dir() and (cand / "native_runner").is_dir():
        return cand
    return None


def _tree_from_sidecar(path: Path) -> Path | None:
    """Check lightweight JSON sidecar metadata without calling torch.load."""
    candidates = (
        path.with_suffix(".meta.json"),
        path.parent / "checkpoint_meta.json",
        path.parent / "run_config.json",
    )
    for meta_path in candidates:
        try:
            st = meta_path.stat()
        except OSError:
            continue
        cache_key = (str(meta_path), int(st.st_mtime_ns), int(st.st_size))
        if cache_key in _ckpt_meta_cache:
            hit = _ckpt_meta_cache[cache_key]
            if hit is not None:
                return hit
            continue
        resolved: Path | None = None
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for field_name in ("tree", "firstlight_tree", "tree_root"):
                    resolved = _tree_from_hint(raw.get(field_name))
                    if resolved is not None:
                        break
        except Exception:
            resolved = None
        if len(_ckpt_meta_cache) > 512:
            _ckpt_meta_cache.clear()
        _ckpt_meta_cache[cache_key] = resolved
        if resolved is not None:
            return resolved
    return None


def resolve_checkpoint(spec: str, *, tree: str | Path | None = None) -> tuple[Path, Path]:
    """Return (tree_root, checkpoint_path) for an alias or a .pt path."""
    key = spec.strip()
    if key in ALIASES:
        alias_tree, rel = ALIASES[key]
        explicit = _tree_from_hint(tree)
        return (explicit or alias_tree), (explicit or alias_tree) / rel
    if key.startswith("firstlight:"):
        return resolve_checkpoint(key.split(":", 1)[1], tree=tree)
    path = Path(key).expanduser()
    if not path.is_absolute():
        path = (ROOT / path).resolve()
    explicit = _tree_from_hint(tree)
    if explicit is not None:
        return explicit, path
    sidecar = _tree_from_sidecar(path)
    if sidecar is not None:
        return sidecar, path
    text = str(path)
    inferred = YES_TREE if ("FirstLight_CR_yes_delay" in text or "Everlight" in text) else MAIN_TREE
    return inferred, path


_CATALOG_SNIPPET = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
from native_runner.training.v4.factory import production_semantic_bundle
from native_runner.arena import native_building_footprint
import native_runner.contracts as C
b = production_semantic_bundle()
forms = {form: gid for gid, form in b.entity_archetype_catalog.character_global_ids}
specs = {}
footprints = {}
for cid, spec in sorted(b.card_specs.items()):
    specs[str(cid)] = {
        "name": spec.name,
        "kind": str(spec.kind.value if hasattr(spec.kind, "value") else spec.kind),
        "cost": float(spec.elixir_cost) if spec.elixir_cost is not None else None,
        "summoned": list(spec.summoned_forms),
        "evo_form": spec.evolution.evolution_form_id if spec.evolution else None,
        "ability_ids": list(spec.ability_ids),
    }
    if specs[str(cid)]["kind"] == "building":
        try:
            fp = native_building_footprint(spec)
            if fp is not None:
                off = fp.model_subcell_offset
                footprints[str(cid)] = [fp.width_tiles, fp.height_tiles, off[0], off[1]]
        except Exception:
            pass
versions = {
    "observation": C.OBSERVATION_VERSION,
    "action": C.ACTION_VERSION,
    "episode": C.EPISODE_CONFIG_VERSION,
    "causal_group": C.CAUSAL_GROUP_REF_VERSION,
    "evolution_runtime": C.EVOLUTION_RUNTIME_STATE_VERSION,
    "projectile_state": C.PROJECTILE_STATE_VERSION,
}
projectiles = {}
try:
    from native_runner.card_logic import build_static_card_logic_catalog
    from native_runner.projectile_catalog import build_projectile_catalog
    _pcat = build_projectile_catalog(build_static_card_logic_catalog())
    projectiles = {str(n): int(e.projectile_global_id) for n, e in _pcat.by_name.items()}
except Exception:
    projectiles = {}
print(json.dumps({"forms": forms, "specs": specs, "versions": versions, "footprints": footprints, "projectiles": projectiles}))
"""


def extract_catalog(tree: Path) -> dict[str, Any]:
    """Load FirstLight's catalog data for one tree via a throwaway subprocess.

    Running the import in a subprocess keeps the main and yes-delay trees'
    ``native_runner`` packages from colliding in this process.
    """
    key = str(tree)
    if key in _catalog_cache:
        return _catalog_cache[key]
    proc = subprocess.run(
        [sys.executable, "-c", _CATALOG_SNIPPET, str(tree)],
        capture_output=True, text=True, timeout=300, cwd=str(tree),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"FirstLight catalog extraction failed for {tree}:\n{proc.stderr[-2000:]}")
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    _catalog_cache[key] = data
    return data


@dataclass(frozen=True)
class Play:
    """Same shape as ``royalebot.bridge.Play`` (wire units, 1000/tile)."""

    hand_slot: int
    card: str
    x: int
    y: int
    tick: int


@dataclass
class _Pending:
    slot: int
    card_id: int
    card_name: str
    tick: int
    grid: tuple[int, int]
    confirmed: bool = False


# --------------------------------------------------------------------------
# Frame inspection (Training Camp diagnostic)

def describe_frame(frame: Any) -> dict[str, Any]:
    """Summarize the form/hero/deploy fields Null's source populates."""
    from royaleviser.model import status_bits

    players = []
    for p in getattr(frame, "players", []) or []:
        players.append({
            "team": getattr(p, "team", None),
            "hand": list(getattr(p, "hand", []) or []),
            "next_card": getattr(p, "next_card", None),
            "deck_known": getattr(p, "deck_known", None),
            "deck": list(getattr(p, "deck", []) or []),
            "heroes": list(getattr(p, "heroes", []) or []),
            "evo": [list(row) for row in (getattr(p, "evo", []) or [])],
            "abilities": [list(row) for row in (getattr(p, "abilities", []) or [])],
            "ability_cooldowns": list(getattr(p, "ability_cooldowns", []) or []),
            "elixir_known": getattr(p, "elixir_known", None),
        })
    hero_units = evo_units = 0
    deploy_ticks_seen: list[int] = []
    for u in getattr(frame, "units", []) or []:
        bits = status_bits(u) or 0
        hero_units += bool(bits & 16)
        evo_units += bool(bits & 8)
        deploy_ticks_seen.append(int(getattr(u, "deploy_ticks", 0) or 0))
    return {
        "tick": getattr(frame, "tick", None),
        "players": players,
        "hero_units": hero_units,
        "evo_units": evo_units,
        "unit_count": len(getattr(frame, "units", []) or []),
        "deploy_ticks_max": max(deploy_ticks_seen) if deploy_ticks_seen else None,
        "events_sample": list(getattr(frame, "events", []) or [])[:5],
    }


class FrameInspector:
    """Tracks first-seen deploy ticks and hero/evo reporting for one battle."""

    def __init__(self) -> None:
        self.first_seen_tick: dict[Any, int] = {}
        self.deploy_at_first_seen: list[int] = []
        self.heroes_reported: set[str] = set()
        self.evo_reported: set[str] = set()
        self.battle_start_tick: int | None = None

    def observe(self, frame: Any) -> None:
        if self.battle_start_tick is None:
            self.battle_start_tick = int(frame.tick)
        for p in getattr(frame, "players", []) or []:
            self.heroes_reported.update(getattr(p, "heroes", []) or [])
            for row in getattr(p, "evo", []) or []:
                try:
                    self.heroes_reported.update()
                    self.evo_reported.add(str(row[0]))
                except Exception:
                    pass
        for u in getattr(frame, "units", []) or []:
            uid = getattr(u, "uid", None)
            if uid not in self.first_seen_tick:
                self.first_seen_tick[uid] = int(frame.tick)
                self.deploy_at_first_seen.append(int(getattr(u, "deploy_ticks", 0) or 0))

    def summary(self) -> dict[str, Any]:
        return {
            "heroes_reported": sorted(self.heroes_reported),
            "evo_reported": sorted(self.evo_reported),
            "units_seen": len(self.first_seen_tick),
            "deploy_ticks_at_first_seen_max": max(self.deploy_at_first_seen) if self.deploy_at_first_seen else None,
            "deploy_ticks_at_first_seen_sample": self.deploy_at_first_seen[:10],
        }


def frame_signature(frame: Any) -> tuple:
    """Content signature for replay/phantom detection (Sprint-2 #2).

    Null's link replays buffered frames after a reconnect with the old
    game's ticks restarted at ~0 (t2: 15 tick-reset segments for ~9 real
    battles, incl. 24-frame partial replays).  A frame whose signature
    was already seen is a replay, never a new battle: genuine new-battle
    frames differ in hands/elixir/unit positions.
    """
    players = tuple(
        (int(p.elixir_milli), tuple(p.hand or ()), tuple(int(v) for v in (p.tower_hp or ())))
        for p in (getattr(frame, "players", []) or [])
    )
    units = tuple(sorted(
        (u.uid if isinstance(u.uid, int) else str(u.uid), int(u.x), int(u.y),
         int(u.hp) if u.hp is not None else -1, str(u.name or ""))
        for u in (getattr(frame, "units", []) or [])
    ))
    return (int(frame.tick), players, units)


class SessionRecorder:
    """Append-only JSONL log of raw frames + plays (off unless --record-session)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")
        self.frames = 0
        self.duplicates_skipped = 0
        self._seen_sigs: set[tuple] = set()

    def record_frame(self, frame: Any) -> bool:
        """Write frame unless it is a reconnect-buffer replay duplicate."""
        try:
            sig = frame_signature(frame)
            if sig in self._seen_sigs:
                self.duplicates_skipped += 1
                return False
            if len(self._seen_sigs) > 40000:
                self._seen_sigs.clear()
            self._seen_sigs.add(sig)
        except Exception:
            pass
        try:
            import msgspec
            from royaleviser.model import encode_frame, scalar_of

            raw = encode_frame(frame)
            obj = {"kind": "frame", "tick": int(frame.tick), "msgpack_b64": base64.b64encode(raw).decode()}
            self._fh.write(msgspec.json.encode(obj, enc_hook=scalar_of).decode() + "\n")
            self.frames += 1
            return True
        except Exception:
            return False  # recording must never disturb the live loop

    def record_play(self, play: Any) -> None:
        try:
            self._fh.write(json.dumps({
                "kind": "play", "tick": int(play.tick), "card": str(play.card),
                "hand_slot": int(play.hand_slot), "x": int(play.x), "y": int(play.y),
            }) + "\n")
            self._fh.flush()
        except Exception:
            pass

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass


def _as_int_list(value: Any) -> list[int | None]:
    """Normalize crowns-like fields: live ``Player.crowns`` is an int, sim/Frame
    crowns is a list.  Iterating an int raised TypeError, silently dropping
    the whole decision context live (Task 19.5)."""
    if value is None:
        return []
    if isinstance(value, (int, float)):
        return [int(value)]
    try:
        return [int(c) if c is not None else None for c in value]  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return []


def decision_context(frame: Any) -> dict[str, Any]:
    """Training context at a decision frame: both players' hands/resources + board."""
    def as_int(value: Any) -> int | None:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    players = []
    for p in (getattr(frame, "players", []) or []):
        milli = as_int(getattr(p, "elixir_milli", None))
        players.append({
            "team": as_int(getattr(p, "team", -1)),
            "elixir": round(milli / 1000, 2) if milli is not None else None,
            "hand": [str(c) for c in (getattr(p, "hand", []) or [])],
            "deck": [str(c) for c in (getattr(p, "deck", []) or [])],
            "next": str(getattr(p, "next_card", "") or "") or None,
            "cycle": [str(c) for c in (getattr(p, "cycle", []) or [])],
            "crowns": _as_int_list(getattr(p, "crowns", [])),
            "tower_hp": [as_int(v) for v in (getattr(p, "tower_hp", []) or [])],
        })
    tick = int(getattr(frame, "tick", 0) or 0)
    try:
        from hog26.match_clock import phase_at_tick

        phase = phase_at_tick(tick)
    except Exception:
        phase = "overtime" if tick >= 3600 else "regulation"
    return {
        "players": players,
        "units": len(getattr(frame, "units", []) or []),
        "spells": len(getattr(frame, "spells", []) or []),
        "tick": tick,
        "phase": phase,
        "overtime": bool(getattr(frame, "overtime", False)) or tick >= 3600,
        "crowns": _as_int_list(getattr(frame, "crowns", [])),
    }


class MatchRecorder:
    """Store every live battle as its own training-ready JSONL file.

    Layout under ``root`` (default ``<project>/artifacts/matches``)::

        index.jsonl              one summary line per finished battle
        matches/<id>.jsonl       raw frames + plays for each battle
        losses/<id>.jsonl        link/copy of the battles we lost

    Every battle stays in ``matches/`` so a training loader can read all games
    from one place; ``losses/`` is only a review shortcut — the "study your
    losses like a pro" folder.  Files are flushed per line so a crash during
    a match cannot lose frames already seen.
    """

    def __init__(self, root: str | Path | None = None,
                 run_config: dict[str, Any] | None = None) -> None:
        self.root = Path(root) if root is not None else ROOT / "artifacts" / "matches"
        self.all_dir = self.root / "matches"
        self.loss_dir = self.root / "losses"
        self.index_path = self.root / "index.jsonl"
        for d in (self.root, self.all_dir, self.loss_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._fh: Any = None
        self._path: Path | None = None
        self._id: str | None = None
        self._seq = 0
        self._frames = 0
        self._plays = 0
        self._play_ok = 0
        self._play_failures = 0
        self._decisions_logged = 0
        self._opp_plays_detected = 0
        self._frame_events_seen = 0
        self._our_team: int | None = None
        self._prev_snap: dict[str, Any] | None = None
        self._forms_seen: dict[int, dict[str, set[str]]] = {}
        self._player_decks: dict[str, list[str]] = {}
        self._start = ""
        self._seen_sigs: set[tuple] = set()
        # Task 19.5: every session carries its run config (sidecar file +
        # first line of each match file + index summary) and final stats.
        self._run_config: dict[str, Any] | None = dict(run_config) if run_config else None
        self._final_stats: dict[str, Any] | None = None
        self.run_config_path = self.root / "run_config.json"
        if self._run_config:
            self.write_run_config_sidecar()

    def set_run_config(self, config: dict[str, Any]) -> Path:
        self._run_config = dict(config)
        return self.write_run_config_sidecar()

    def write_run_config_sidecar(self) -> Path:
        """Persist ``run_config.json`` next to this session's index (Task 19.5)."""
        self.root.mkdir(parents=True, exist_ok=True)
        self.run_config_path.write_text(
            json.dumps(self._run_config or {}, indent=2, default=str) + "\n", encoding="utf-8")
        return self.run_config_path

    def set_our_team(self, team: int | None) -> None:
        """Hint which seat is ours so inline opp_play deltas track the opponent."""
        self._our_team = int(team) if team in (0, 1) else None

    def set_final_stats(self, stats: dict[str, Any] | None) -> None:
        if stats:
            self._final_stats = {str(k): int(v) for k, v in dict(stats).items()}

    @property
    def active(self) -> bool:
        return self._fh is not None

    def start_match(self) -> None:
        """Begin a new battle file (called at the first in-battle frame)."""
        self.close_current()
        self._seq += 1
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
        self._id = f"M{stamp}_{os.getpid()}_{self._seq:04d}"
        self._path = self.all_dir / f"{self._id}.partial.jsonl"
        self._fh = self._path.open("w", encoding="utf-8")
        self._frames = self._plays = 0
        self._play_ok = self._play_failures = 0
        self._play_failure_reasons: dict[str, int] = {}
        self._decisions_logged = self._opp_plays_detected = 0
        self._frame_events_seen = 0
        self._prev_snap = None
        self._forms_seen = {}
        self._player_decks = {}
        self._tower_troops: dict[str, set[str]] = {}
        self._card_levels: dict[str, Any] = {}
        self._start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self._seen_sigs.clear()
        if self._run_config:
            try:
                self._fh.write(json.dumps(
                    {"kind": "run_config", "config": self._run_config}, default=str) + "\n")
                self._fh.flush()
            except Exception:
                pass

    def _track_frame_deltas(self, frame: Any) -> None:
        """Extract inline opp_play deltas, Evo/Hero unit evidence, and frame.events."""
        tick = int(getattr(frame, "tick", 0) or 0)
        events = list(getattr(frame, "events", None) or ())
        if events:
            self._frame_events_seen += len(events)
            self._fh.write(json.dumps({"kind": "frame_events", "tick": tick, "events": events}, default=str) + "\n")
            self._fh.flush()

        # Deck & Evo/Hero form evidence (wire players[].evo/heroes are empty on live APK).
        classify_unit = None
        try:
            from hog26 import live_pool_v2 as _lpv2

            classify_unit = _lpv2.classify_unit
        except Exception:
            pass
        players_now: dict[int, dict[str, Any]] = {}
        for p in (getattr(frame, "players", None) or ()):
            t = int(getattr(p, "team", -1))
            if t not in (0, 1):
                continue
            deck = [str(c) for c in (getattr(p, "deck", None) or ())]
            if deck and str(t) not in self._player_decks:
                self._player_decks[str(t)] = deck
            clevels = getattr(p, "card_levels", None) or getattr(p, "levels", None)
            if clevels is not None and str(t) not in self._card_levels:
                self._card_levels[str(t)] = [int(v) for v in clevels] if isinstance(clevels, (list, tuple)) else clevels
            milli = getattr(p, "elixir_milli", None)
            players_now[t] = {
                "hand": [str(c) for c in (getattr(p, "hand", None) or ())],
                "cycle": [str(c) for c in (getattr(p, "cycle", None) or ())],
                "next": str(getattr(p, "next_card", "") or ""),
                "elixir": round(int(milli) / 1000.0, 3) if milli is not None else None,
            }

        units_now: dict[Any, dict[str, Any]] = {}
        for u in (getattr(frame, "units", None) or ()):
            uid = getattr(u, "uid", None)
            t = int(getattr(u, "team", -1))
            name = str(getattr(u, "name", "") or "")
            if uid is not None:
                units_now[uid] = {
                    "team": t, "name": name,
                    "x": int(getattr(u, "x", 0) or 0),
                    "y": int(getattr(u, "y", 0) or 0),
                }
            if t in (0, 1) and name and int(getattr(u, "kind", -1)) in (2, 3):
                self._tower_troops.setdefault(str(t), set()).add(name)
            if t in (0, 1) and name and classify_unit is not None:
                kind = classify_unit(name)
                if kind is not None:
                    form, _base = kind
                    bucket = self._forms_seen.setdefault(t, {"evolved": set(), "heroes": set()})
                    bucket["heroes" if form == "hero" else "evolved"].add(name)

        spells_now: dict[Any, dict[str, Any]] = {}
        for sp in (getattr(frame, "spells", None) or ()):
            sid = getattr(sp, "uid", None)
            if sid is None:
                sid = (int(getattr(sp, "team", -1)), str(getattr(sp, "name", "") or ""),
                       int(getattr(sp, "x", 0) or 0), int(getattr(sp, "y", 0) or 0))
            spells_now[sid] = {
                "team": int(getattr(sp, "team", -1)),
                "name": str(getattr(sp, "name", "") or ""),
                "x": int(getattr(sp, "x", 0) or 0),
                "y": int(getattr(sp, "y", 0) or 0),
            }

        prev = self._prev_snap
        self._prev_snap = {
            "tick": tick, "players": players_now, "units": units_now, "spells": spells_now,
        }
        if prev is None:
            return
        opp_teams = (
            [1 - int(self._our_team)] if self._our_team in (0, 1) else [0, 1]
        )
        prev_units = prev["units"]
        prev_spells = prev["spells"]
        for t in opp_teams:
            pp = prev["players"].get(t)
            cp = players_now.get(t)
            if not pp or not cp:
                continue
            hand_changed = (pp["hand"] != cp["hand"] or pp["cycle"] != cp["cycle"]
                            or pp["next"] != cp["next"])
            new_u = [info for uid, info in units_now.items() if uid not in prev_units and info["team"] == t]
            new_s = [info for sid, info in spells_now.items() if sid not in prev_spells and info["team"] == t]
            if not (hand_changed or new_s):
                continue
            prev_hand_set = set(pp["hand"])
            curr_hand_set = set(cp["hand"])
            left_hand = [c for c in pp["hand"] if c not in curr_hand_set]
            entered_hand = [c for c in cp["hand"] if c not in prev_hand_set]
            evt = {
                "kind": "opp_play",
                "prev_tick": prev["tick"],
                "tick": tick,
                "team": t,
                "elixir_before": pp["elixir"],
                "elixir_after": cp["elixir"],
                "card_left_hand": left_hand,
                "card_entered_hand": entered_hand,
                "hand_changed": hand_changed,
                "new_units": new_u[:16],
                "new_spells": new_s[:8],
            }
            self._fh.write(json.dumps(evt) + "\n")
            self._fh.flush()
            self._opp_plays_detected += 1

    def _forms_seen_summary(self) -> dict[str, dict[str, list[str]]]:
        return {
            str(t): {
                "evolved": sorted(b.get("evolved", ())),
                "heroes": sorted(b.get("heroes", ())),
            }
            for t, b in sorted(self._forms_seen.items())
        }

    def record_frame(self, frame: Any) -> bool:
        """Append a raw frame to the active battle (skips reconnect replays)."""
        if self._fh is None:
            return False
        try:
            sig = frame_signature(frame)
            if sig in self._seen_sigs:
                return False
            if len(self._seen_sigs) > 40000:
                self._seen_sigs.clear()
            self._seen_sigs.add(sig)
        except Exception:
            pass
        try:
            import msgspec
            from royaleviser.model import encode_frame, scalar_of

            raw = encode_frame(frame)
            obj = {"kind": "frame", "tick": int(frame.tick),
                   "msgpack_b64": base64.b64encode(raw).decode()}
            self._fh.write(msgspec.json.encode(obj, enc_hook=scalar_of).decode() + "\n")
            self._fh.flush()
            self._frames += 1
        except Exception:
            return False
        try:
            self._track_frame_deltas(frame)
        except Exception:
            pass
        return True

    def record_play(self, play: Any, frame: Any = None, play_id: int | None = None,
                    decision: dict[str, Any] | None = None) -> None:
        """Record a decision with the full board context and optional policy telemetry."""
        if self._fh is None:
            return
        row: dict[str, Any] = {
            "kind": "play", "id": play_id, "tick": int(play.tick), "card": str(play.card),
            "hand_slot": int(play.hand_slot), "x": int(play.x), "y": int(play.y),
        }
        if frame is not None:
            try:
                row["context"] = decision_context(frame)
            except Exception:
                pass
        if decision is not None:
            row["decision"] = decision
        try:
            self._fh.write(json.dumps(row) + "\n")
            self._fh.flush()
            self._plays += 1
        except Exception:
            pass

    def record_decision(self, decision: dict[str, Any]) -> None:
        """Record a notable non-play decision (e.g., model ACT dropped/vetoed)."""
        if self._fh is None or not decision:
            return
        try:
            row = {"kind": "decision", **decision}
            self._fh.write(json.dumps(row) + "\n")
            self._fh.flush()
            self._decisions_logged += 1
        except Exception:
            pass

    def confirm_play(self, play_id: int | None, ok: bool, reason: str = "",
                     *, commit_mode: str | None = None) -> None:
        """Append the engine's play_result: failed plays can be dropped at training time."""
        if self._fh is None or play_id is None:
            return
        row: dict[str, Any] = {
            "kind": "play_result", "id": int(play_id), "ok": bool(ok),
            "reason": str(reason),
        }
        if commit_mode is not None:
            row["commit_mode"] = str(commit_mode)
        try:
            self._fh.write(json.dumps(row) + "\n")
            self._fh.flush()
            if ok:
                self._play_ok += 1
            else:
                self._play_failures += 1
                rk = str(reason or "unknown")
                self._play_failure_reasons[rk] = self._play_failure_reasons.get(rk, 0) + 1
        except Exception:
            pass

    def end_match(self, winner: str, crowns: Any = None, ticks: int | None = None,
                  our_team: int | None = None, winner_id: int | None = None,
                  stats: dict[str, Any] | None = None,
                  run_config: dict[str, Any] | None = None) -> None:
        """Finish the active battle: index it, and file a copy of a loss."""
        if self._fh is None or self._path is None or self._id is None:
            return
        forms_seen = self._forms_seen_summary()
        tower_troops = {k: sorted(v) for k, v in getattr(self, "_tower_troops", {}).items()}
        card_levels = dict(getattr(self, "_card_levels", {}))
        play_failure_reasons = dict(getattr(self, "_play_failure_reasons", {}))
        try:
            self._fh.write(json.dumps({
                "kind": "match_meta",
                "our_team": our_team,
                "winner_id": winner_id,
                "outcome": "win" if winner == "us" else "loss" if winner == "them" else "draw",
                "player_decks": self._player_decks,
                "forms_seen": forms_seen,
                "tower_troops": tower_troops,
                "card_levels": card_levels,
                "opp_plays_detected": self._opp_plays_detected,
                "decisions_logged": self._decisions_logged,
                "play_ok": self._play_ok,
                "play_failures": self._play_failures,
                "play_failure_reasons": play_failure_reasons,
                "frame_events_seen": self._frame_events_seen,
            }) + "\n")
            self._fh.flush()
        except Exception:
            pass
        self._fh.close()
        self._fh = None
        final = self.all_dir / f"{self._id}.jsonl"
        try:
            os.replace(self._path, final)  # complete matches only get the final name
            self._path = final
        except OSError:
            pass
        _stats = stats if stats is not None else self._final_stats
        summary = {
            "id": self._id,
            "started_utc": self._start,
            "ended_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "winner": winner,  # "us" | "them" | "nobody"
            "winner_id": winner_id,  # native engine seat that won, when known
            "our_team": our_team,  # native engine seat the bot played on
            "outcome": "win" if winner == "us" else "loss" if winner == "them" else "draw",
            "frames": self._frames,
            "plays": self._plays,
            "play_ok": self._play_ok,
            "play_failures": self._play_failures,
            "play_failure_reasons": play_failure_reasons,
            "opp_plays_detected": self._opp_plays_detected,
            "decisions_logged": self._decisions_logged,
            "frame_events_seen": self._frame_events_seen,
            "player_decks": self._player_decks,
            "forms_seen": forms_seen,
            "tower_troops": tower_troops,
            "card_levels": card_levels,
            "crowns": [int(c) for c in _as_int_list(crowns) if c is not None],
            "ticks": int(ticks) if ticks is not None else None,
            "file": str(self._path.relative_to(self.root)),
            "run_config": run_config if run_config is not None else self._run_config,
            "final_stats": ({str(k): int(v) for k, v in dict(_stats).items()}
                            if _stats else None),
        }
        try:
            with self.index_path.open("a", encoding="utf-8") as idx:
                idx.write(json.dumps(summary) + "\n")
        except Exception:
            pass
        if winner == "them":
            try:
                dst = self.loss_dir / self._path.name
                try:
                    os.link(self._path, dst)  # zero-copy where supported
                except (OSError, AttributeError):
                    import shutil
                    shutil.copy2(self._path, dst)
            except Exception:
                pass
        self._path = self._id = None

    def close_current(self) -> None:
        """Close an in-progress battle without an outcome (e.g. disconnect)."""
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        self._path = self._id = None

    def close(self) -> None:
        self.close_current()


def write_run_config_json(path: str | Path, config: dict[str, Any]) -> Path:
    """Write a session ``run_config.json`` sidecar (Task 19.5 preamble)."""
    p = Path(path)
    if p.suffix != ".json":
        p = p / "run_config.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(config, indent=2, default=str) + "\n", encoding="utf-8")
    return p


def inspect_session(path: str | Path) -> dict[str, Any]:
    """Replay a recorded session and report what the live source populated."""
    import msgspec
    from royaleviser.model import Frame, scalar_of

    inspector = FrameInspector()
    first_describe: dict[str, Any] | None = None
    plays = 0
    heroes_seen = evo_seen = False
    last: dict[str, Any] | None = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = msgspec.json.decode(line.encode())
        if obj.get("kind") == "play":
            plays += 1
            continue
        if obj.get("kind") != "frame":
            continue
        frame = msgspec.msgpack.decode(base64.b64decode(obj["msgpack_b64"]), type=Frame)
        inspector.observe(frame)
        last = describe_frame(frame)
        if first_describe is None:
            first_describe = last
        for p in last["players"]:
            heroes_seen = heroes_seen or bool(p["heroes"] or p["abilities"])
            evo_seen = evo_seen or bool(p["evo"])
    summary = inspector.summary()
    return {
        "file": str(path),
        "plays": plays,
        **summary,
        "heroes_populated": heroes_seen,
        "evo_populated": evo_seen,
        "first_frame": first_describe,
        "last_frame": last,
    }


# --------------------------------------------------------------------------

class AntiLeakGuard:
    """Pure state tracker for the post-lockout full-elixir freeze guard.

    Counts consecutive *frames* (50 ms each in live play) on which our elixir
    is at a full bar (>= 9.8) and the model reports at least one legal
    candidate, once the early lockout (tick < 120) is over.  When the count
    reaches ``ticks`` (default 40 = 2.0 s of leaking) and the gate selected
    WAIT, the caller forces the model's own argmax ACT.  Kept free of any
    FirstLight/serve dependency so it can be unit-tested in isolation.
    """

    def __init__(self, ticks: int, *, threshold_milli: int = 9800,
                 start_tick: int = 120) -> None:
        self.ticks = int(ticks)
        self.threshold_milli = int(threshold_milli)
        self.start_tick = int(start_tick)
        self.count = 0
        self._last_n_legal = 0
        self._last_tick: int | None = None

    def observe(self, *, tick: int, elixir_milli: int,
                n_legal: int | None = None) -> None:
        """Update the consecutive-leak counter for one frame.

        Counts *match ticks* (50 ms each), not frames: live frames are one
        tick apart but recorded sessions are typically sampled every ~10
        ticks.  Accumulating ``tick`` deltas keeps 40 == 2.0 s in both.
        """
        if n_legal is not None:
            self._last_n_legal = int(n_legal)
        dt = 1 if self._last_tick is None else max(1, int(tick) - int(self._last_tick))
        self._last_tick = int(tick)
        if (self.ticks <= 0 or int(tick) < self.start_tick
                or int(elixir_milli) < self.threshold_milli
                or self._last_n_legal < 1):
            self.count = 0
            return
        self.count += dt

    def set_n_legal(self, n_legal: int) -> None:
        """Record the legal-candidate count reported by the most recent act."""
        self._last_n_legal = int(n_legal)

    def should_force(self, *, gate_wait: bool) -> bool:
        """True (and reset) when the guard must override a WAIT gate."""
        if self.ticks <= 0 or self.count < self.ticks:
            return False
        if not gate_wait:
            # The model already acted on its own: no longer leaking, and the
            # next frame's elixir spend would reset us anyway.  Reset now so
            # the counter can never fire from a stale pre-ACT run.
            self.count = 0
            return False
        self.count = 0
        return True

    def reset(self) -> None:
        self.count = 0
        self._last_n_legal = 0
        self._last_tick = None


def bridge_threat_uids(frame: Any, team: int, *, margin: int = BRIDGE_DEFENSE_ZONE_MARGIN) -> list[Any]:
    """Enemy *troops* that have reached the bridge approach zone.

    The river is at y=16000 in wire units.  Team 0 is the top seat (own towers
    at low y) and team 1 the bottom seat (own towers at high y), so an enemy
    approach is "y <= 16000 + margin" for team 0 and "y >= 16000 - margin" for
    team 1.  Deployable enemy *buildings* count too: Goblin Drill is kind=1 and
    spawns Goblins straight onto our tower (live: 9 plays, 9 tower hits, 3572
    damage), so excluding it left the guard blind until the Goblins appeared.
    Only towers (kind 2/3) are excluded.
    """
    out: list[Any] = []
    mine = int(team)
    for u in (getattr(frame, "units", []) or []):
        try:
            if int(getattr(u, "team", -1)) == mine:
                continue
            if int(getattr(u, "kind", 0) or 0) not in (0, 1):
                continue
            hp = getattr(u, "hp", None)
            if hp is not None and int(hp) <= 0:
                continue
            y = float(getattr(u, "y", -1))
        except (TypeError, ValueError):
            continue
        reached = (y <= 16000 + margin) if mine == 0 else (y >= 16000 - margin)
        if reached:
            out.append(getattr(u, "uid", id(u)))
    return out


class BridgeDefenseGuard:
    """Fire the model's own forced-ACT the moment a fresh bridge threat lands.

    Pure state tracker (no FirstLight/serve dependency, so it is unit-testable
    in isolation).  ``observe`` is fed every frame; ``should_force`` is polled
    only on act ticks.  A threat uid is "armed" the first frame it appears in
    the zone and consumed once the caller fires; a per-threat re-arm delay
    allows a persistent tank to ask for help again later.  A global cooldown
    bounds the extra play rate, and a small elixir floor avoids firing a
    useless 0-2 elixir candidate.
    """

    def __init__(self, cooldown_ticks: int = BRIDGE_DEFENSE_COOLDOWN_TICKS, *,
                 per_threat_ticks: int = BRIDGE_DEFENSE_PER_THREAT_TICKS,
                 min_elixir: float = BRIDGE_DEFENSE_MIN_ELIXIR,
                 min_gap_since_play: int = 10) -> None:
        self.cooldown_ticks = int(cooldown_ticks)
        self.per_threat_ticks = int(per_threat_ticks)
        self.min_elixir = float(min_elixir)
        self.min_gap_since_play = int(min_gap_since_play)
        self.reset()

    def reset(self) -> None:
        self._armed: dict[Any, int] = {}
        self._present: set[Any] = set()
        self._elixir_ok = True
        self._last_fire_tick: int | None = None

    def observe(self, *, tick: int, uids: Any, elixir_milli: int) -> None:
        t = int(tick)
        present = set(uids or ())
        self._present = present
        self._elixir_ok = int(elixir_milli) / 1000.0 >= self.min_elixir
        for uid in present:
            self._armed.setdefault(uid, t)
        # Drop stale per-threat state (killed / left the zone long ago).
        if len(self._armed) > 128:
            for uid in [k for k, v in self._armed.items() if v < t - 600]:
                del self._armed[uid]

    def should_force(self, *, tick: int, gate_wait: bool,
                     last_play_tick: int | None = None) -> bool:
        if self.cooldown_ticks <= 0 or not gate_wait or not self._elixir_ok:
            return False
        t = int(tick)
        if self._last_fire_tick is not None and t - self._last_fire_tick < self.cooldown_ticks:
            return False
        # Never stack a second card on top of a just-submitted one: the hand
        # slot may still be pending and the client would refuse a double send.
        if (last_play_tick is not None
                and t - int(last_play_tick) < self.min_gap_since_play):
            return False
        return any(self._armed.get(uid, t + 1) <= t for uid in self._present)

    def mark_fired(self, *, tick: int) -> None:
        t = int(tick)
        for uid in self._present:
            self._armed[uid] = t + self.per_threat_ticks
        self._last_fire_tick = t


class FirstLightBridge:
    """RoyaleBot-Bridge-compatible driver around a FirstLight serve subprocess."""

    def __init__(self, spec: str, *, team: int | None = None, device: str = "cpu",
                 gate_bias: float | None = None, ot_gate_bias: float | None = None,
                 sample: bool | None = None,
                 enable_hero_abilities: bool = False,
                 anti_leak_ticks: int = 40,
                 bridge_defense_ticks: int = BRIDGE_DEFENSE_COOLDOWN_TICKS,
                 counter_efficiency: bool = False,
                 commit_sync: bool = False,
                 hero_coding: bool | str = False,
                 equipped_evo: Any | None = None) -> None:
        # Path-1 live decode calibration: the stock serve_policy gate is a
        # binary WAIT/ACT argmax whose p(WAIT) sits at ~0.77 (everlight) to
        # ~0.93 (specialist2) on live frames, freezing at full elixir.
        # gate_bias adds to the ACT gate logit (verified dose +1.5); sample
        # switches the server to its stochastic decode.  Env overrides:
        # FIRSTLIGHT_GATE_BIAS / FIRSTLIGHT_SAMPLE=1.  Explicit args win.
        if gate_bias is None:
            gate_bias = float(os.environ.get("FIRSTLIGHT_GATE_BIAS", "0") or 0.0)
        if sample is None:
            sample = os.environ.get("FIRSTLIGHT_SAMPLE", "") not in ("", "0", "false", "False")
        self.gate_bias = float(gate_bias)
        # Task 19 (Phase 2A Proposal B): OT-specific ACT-gate bias, used from
        # tick>=3600 (or an explicit frame overtime flag) via active_gate_bias.
        self.ot_gate_bias = None if ot_gate_bias is None else float(ot_gate_bias)
        self.sample = bool(sample)
        # Task 19.1/19.2: counter rules-engine stays OFF by default (prior
        # ablations failed); diag_eval_compat pops this kwarg for sim/diag
        # entrypoints.  commit_sync is honoured by SyncedFirstLightBridge
        # (play_live selects it); on the stock bridge it only forces the
        # enhanced server so a later class swap keeps commit_action available.
        self.counter_efficiency = bool(counter_efficiency)
        self.commit_sync = bool(commit_sync)
        # Task 19.4: hero/evo coding mode: False/"off" = historical coding,
        # "shadow" = compute corrected coding, log divergence, send historical,
        # "on"/True = send corrected coding.  Default off; shadow first.
        _hc = str(hero_coding).lower() if isinstance(hero_coding, str) else hero_coding
        if _hc is True or _hc == "on":
            self.hero_coding = "on"
        elif _hc == "shadow":
            self.hero_coding = "shadow"
        elif _hc in (False, "off", "", "false"):
            self.hero_coding = "off"
        else:
            raise ValueError(f"hero_coding must be off|shadow|on, got {hero_coding!r}")
        # Opt-in Hero abilities: synthesize local Hero presence + 22s cooldown
        # into ability_state so the V4 policy can natively select a Hero
        # ability candidate.  OFF by default (existing CLI behaviour is exact).
        self.enable_hero_abilities = bool(enable_hero_abilities)
        # Optional caller-supplied equipped evolutions (normalized card names).
        # None preserves the historical Hog 2.6 fallback {"Cannon", "Skeletons"}.
        if equipped_evo is None:
            self._equipped_evo_override: set[str] | None = None
        else:
            self._equipped_evo_override = {
                str(c).replace(" ", "") for c in equipped_evo if str(c).strip()
            }
        # Anti-leak freeze guard: 0 disables it entirely.  It needs the debug
        # server (gate / legal-candidate counts + forced-ACT decode), so any
        # positive value opts into the enhanced subprocess too.
        self.anti_leak_ticks = int(anti_leak_ticks)
        self._anti_leak_guard = AntiLeakGuard(self.anti_leak_ticks)
        # Bridge-pressure timing override: 0 disables.  Uses the same
        # forced-ACT decode as the anti-leak guard, so it needs the enhanced
        # debug server too.
        self.bridge_defense_ticks = int(bridge_defense_ticks)
        self._bridge_guard = BridgeDefenseGuard(self.bridge_defense_ticks)
        self._enhanced_server = bool(self.gate_bias or self.ot_gate_bias is not None
                                     or self.sample or self.commit_sync
                                     or self.anti_leak_ticks > 0
                                     or self.bridge_defense_ticks > 0)
        self._counter_logger = None
        self._recent_def_card: str | None = None
        self._recent_def_cost = 0.0
        self._recent_def_tick: int | None = None
        self._hero_shadow_last: dict[str, Any] = {}
        self.spec = spec
        self.tree, self.checkpoint = resolve_checkpoint(spec)
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"FirstLight checkpoint not found: {self.checkpoint}")
        if not (self.tree / "native_runner").is_dir():
            raise FileNotFoundError(f"FirstLight tree not found: {self.tree}")
        self.device = device
        self.catalog = extract_catalog(self.tree)
        self.forms: dict[str, int] = {str(k): int(v) for k, v in self.catalog["forms"].items()}
        self.specs: dict[int, dict[str, Any]] = {
            int(cid): specd for cid, specd in self.catalog["specs"].items()
        }
        self.versions: dict[str, str] = dict(self.catalog["versions"])
        self.projectile_gids: dict[str, int] = dict(SPELL_PROJECTILE_GIDS_FALLBACK)
        for _n, _g in (self.catalog.get("projectiles") or {}).items():
            self.projectile_gids[str(_n)] = int(_g)
        # Reverse indexes for spawned-form resolution: form -> owning cards.
        self._form_to_cards: dict[str, list[int]] = {}
        for cid, specd in self.specs.items():
            for form in specd.get("summoned") or []:
                self._form_to_cards.setdefault(str(form), []).append(int(cid))
            self._form_to_cards.setdefault(str(specd.get("name") or ""), []).append(int(cid))
            if specd.get("evo_form"):
                self._form_to_cards.setdefault(str(specd["evo_form"]), []).append(int(cid))
        self._hp_scale_cache: dict[tuple[str, float], float] = {}
        self.footprints: dict[int, tuple[int, int, float, float]] = {}
        for cid, v in self.catalog.get("footprints", {}).items():
            w, h = int(v[0]), int(v[1])
            ox = float(v[2]) if len(v) > 2 else (0.5 if w % 2 == 0 else 0.0)
            oy = float(v[3]) if len(v) > 3 else (0.5 if h % 2 == 0 else 0.0)
            self.footprints[int(cid)] = (w, h, ox, oy)
        self.team = team
        self._fixed_team = team is not None
        self.decision_ticks = DECISION_TICKS
        self._proc: subprocess.Popen | None = None
        self._parent_unit_types: dict[str, int] = {}
        self._mask_parser = None
        self._mask_cards: dict[str, Any] = {}
        self._mask_failed = False
        self.stats: Counter = Counter()
        self.stats["alias_resolutions"] = 0
        self.alias_counts: Counter = Counter()
        self._error_log_count = 0
        # Persistent across reset()/sessions: reconnect-buffer replays must
        # stay recognizable after a tick-reset (Sprint-2 #2).  reset()
        # deliberately never clears this set.
        self._seen_sigs: set[tuple] = set()
        self._init_mask_path()
        self.reset()
        self._warmup()

    def _warmup(self) -> None:
        """Launch the serve subprocess and block until the checkpoint is
        loaded (Sprint-2 #2 cold start).

        t2 evidence: segment 1 (first full game) shows a 47-tick tick gap
        right after tick 0 (idx115: tick 0 -> 47) while torch/policy load
        blocked the first act; early frames then arrive 15 ticks apart.
        The bridge is constructed before the game link connects, so
        paying the load cost here removes it from battle time entirely.
        A failed ping is non-fatal: _request retries on first real use.
        """
        try:
            t0 = time.perf_counter()
            self._launch()
            resp = self._request({"op": "end"})
            self.stats["warmup_ok" if resp and resp.get("ok") else "warmup_failed"] += 1
            print(f"firstlight[{self.spec}]: serve warmup "
                  f"{(time.perf_counter() - t0) * 1000:.0f} ms ok={bool(resp and resp.get('ok'))}", flush=True)
        except Exception:
            self.stats["warmup_failed"] += 1
            self._error_log_count += 1
            if self._error_log_count <= 3:
                traceback.print_exc()

    # -- subprocess handling ------------------------------------------------

    def _launch(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if self._enhanced_server:
            # hog26.fl_debug_server: stock-equivalent decode plus gate_bias /
            # sampling knobs (argmax when both unset; verified identical
            # decisions on recorded live sessions at bias 0).
            server = Path(__file__).with_name("fl_debug_server.py")
            cmd = [sys.executable, str(server), str(self.tree), str(self.checkpoint)]
        else:
            cmd = [sys.executable, "-m", "native_runner.training.v4.serve_policy",
                   "--checkpoint", str(self.checkpoint), "--device", self.device]
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(self.tree), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1,
        )
        self.stats["launches"] += 1

    def active_gate_bias(self, frame: Any) -> float:
        """Gate bias in effect for ``frame``: OT bias from tick>=3600 onward.

        Tick-derived (Task 19.3): live frames never set ``overtime``, so the
        tick is authoritative; an explicit flag only advances regulation->OT.
        """
        ot = getattr(self, "ot_gate_bias", None)
        if ot is not None:
            try:
                tick = int(getattr(frame, "tick", 0) or 0)
            except Exception:
                tick = 0
            if tick >= 3600 or bool(getattr(frame, "overtime", False)):
                return float(ot)
        return float(getattr(self, "gate_bias", 0.0) or 0.0)

    def _active_gate_bias_for_payload(self, payload: dict[str, Any]) -> float:
        obs = payload.get("observation") or {}
        probe = SimpleNamespace(
            tick=obs.get("tick", 0), overtime=obs.get("phase") == "overtime"
            or obs.get("phase") == "tiebreak")
        return self.active_gate_bias(probe)

    def _request(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        if payload.get("op") == "act" and getattr(self, "_enhanced_server", False):
            payload = dict(payload)
            # Preserve an explicit gate_bias (incl. 0.0); otherwise inject the
            # bias active for this observation (regulation vs OT).
            if "gate_bias" not in payload:
                _ab = self._active_gate_bias_for_payload(payload)
                if _ab:
                    payload["gate_bias"] = _ab
            if getattr(self, "sample", False):
                payload["sample"] = True
        for _attempt in range(2):
            try:
                self._launch()
                assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
                self._proc.stdin.write(json.dumps(payload) + "\n")
                self._proc.stdin.flush()
                line = self._proc.stdout.readline()
                if not line:
                    self._kill()
                    continue
                return json.loads(line)
            except Exception:
                self._error_log_count += 1
                if self._error_log_count <= 3:
                    traceback.print_exc()
                self._kill()
        return None

    def _kill(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def close(self) -> None:
        try:
            if self._proc is not None and self._proc.poll() is None:
                self._request({"op": "end"})
        except Exception:
            pass
        self._kill()

    # -- mask path (existing RoyaleBot -> royalesim state/mask) ------------

    def _init_mask_path(self) -> None:
        try:
            from royalegym import make_env

            env = make_env(deck=list(HOG_DECK_NAMES))
            self._mask_parser = env.action_parser
            # Outside a simulator battle there is no engine battle to judge
            # taps against (same as royalebot.bridge.Bridge): placement rules only.
            for attr in ("_engine", "_judge", "_button_judge"):
                if hasattr(self._mask_parser, attr):
                    setattr(self._mask_parser, attr, None)
            self._mask_cards = {c.name: c for c in self._mask_parser.cards}
        except Exception:
            self._mask_failed = True
            self._error_log_count += 1
            if self._error_log_count <= 3:
                traceback.print_exc()

    def _mask_state(self, frame: Any, team: int) -> Any:
        from royalegym.obs import MatchClock
        from royalegym.protocol import BattleState, EntityState, PlayerState

        S = 18
        clock = MatchClock.at(int(frame.tick))
        players = []
        for p in frame.players:
            hp = [int(v) if int(v) > 0 else int(p.tower_max_hp[i]) for i, v in enumerate(p.tower_hp)]
            players.append(PlayerState(
                team=int(p.team), elixir_milli=int(p.elixir_milli),
                hand=[self._mask_cards[c].card_id if c in self._mask_cards else -1 for c in p.hand],
                next_card=self._mask_cards[p.next_card].card_id if p.next_card in self._mask_cards else -1,
                crowns=int(p.crowns), tower_hp=hp, tower_max_hp=[int(v) for v in p.tower_max_hp],
                king_active=bool(p.king_active) if p.king_active is not None else (hp[0] < p.tower_max_hp[0]),
                deck=[self._mask_cards[c].card_id for c in p.deck if c in self._mask_cards]
                if getattr(p, "deck_known", False) and len(p.deck) == 8 else [],
            ))
        entities = []
        for u in frame.units:
            if u.kind not in (1, 2, 3) or (u.hp is not None and int(u.hp) <= 0 and u.kind == 1):
                continue
            x, y = int(u.x) * S, int(u.y) * S
            if u.kind in (2, 3):
                radius, half = (25200, 36000) if u.kind == 2 else (18000, 27000)
                # Own-frame tower slot (Bridge._tower_slot parity): team 1's
                # native-left princess is its own-frame right tower.
                slot = 0 if u.kind == 2 else (1 if (int(u.team) == 0) == (int(u.x) < 9000) else 2)
                entities.append(EntityState(
                    uid=self._entity_id(u.uid), team=int(u.team), kind=int(u.kind), card_id=-1,
                    tower_slot=slot, x=x, y=y, hp=int(u.hp), max_hp=int(u.max_hp),
                    radius=radius, flying=False, deploy_ticks=0,
                    footprint=(x - half, y - half, x + half, y + half), unit_type=-1,
                ))
            else:
                card_name = self._unit_card_name(u)
                card = self._mask_cards.get(card_name) if card_name else None
                # Bridge parity: only buildings carry a footprint; troops don't block taps.
                footprint = None
                if u.kind == 1:
                    half = int((card.footprint_tiles or 3) * 18000 // 2) if card is not None else 27000
                    footprint = (x - half, y - half, x + half, y + half)
                entities.append(EntityState(
                    uid=self._entity_id(u.uid), team=int(u.team), kind=int(u.kind),
                    card_id=card.card_id if card is not None else -1, tower_slot=-1,
                    x=x, y=y, hp=int(u.hp), max_hp=int(u.max_hp),
                    radius=int(card.radius or 9000) if card is not None else 9000,
                    flying=bool(getattr(card, "flying", False)) if card is not None else False,
                    deploy_ticks=int(u.deploy_ticks),
                    footprint=footprint, unit_type=-1,
                ))
        return BattleState(
            tick=int(frame.tick), tick_ms=50, regular_ticks=clock.regular_ticks,
            overtime_ticks=clock.overtime_ticks, elixir_rate=clock.elixir_rate,
            overtime=clock.overtime, players=players, entities=entities,
            game_over=bool(frame.game_over), winner=int(frame.winner),
        )

    def _placement_masks(self, frame: Any, team: int, hand_fl: list[int],
                         form_codes: list[int], costs: list[float]) -> tuple[list[bool], dict[str, Any]]:
        """Per-slot 32x18 native-frame masks via the royalesim parser."""
        planes: list[list[list[bool]]] | None = None
        if not self._mask_failed:
            try:
                state = self._mask_state(frame, team)
                mask = self._mask_parser.action_mask(state, team)
                shape = self._mask_parser.mask_plane_shape()
                if shape is not None and mask.size >= 1 + 4 * shape[1] * shape[2]:
                    planes_raw = mask[1:1 + 4 * shape[1] * shape[2]].reshape(shape)
                    planes = []
                    for slot in range(4):
                        plane = planes_raw[slot]
                        if team == 1:  # parser mask is in the acting seat's own frame
                            plane = plane[::-1, ::-1]
                        planes.append(plane.astype(bool).tolist())
            except Exception:
                self._mask_failed = True
                self.stats["mask_fallbacks"] += 1
                self._error_log_count += 1
                if self._error_log_count <= 3:
                    traceback.print_exc()
        if planes is None:  # own-half fallback (still native frame)
            planes = []
            for _slot in range(4):
                rows = []
                for ry in range(32):
                    own_row = ry < 16 if team == 0 else ry >= 16
                    rows.append([own_row] * 18)
                planes.append(rows)
        hand_slots: list[bool] = []
        entries: dict[str, Any] = {}
        for slot in range(4):
            plane = planes[slot] if slot < len(planes) else [[False] * 18 for _ in range(32)]
            legal = any(any(row) for row in plane)
            hand_slots.append(bool(legal))
            entry: dict[str, Any] = {
                "card_id": hand_fl[slot] if slot < len(hand_fl) else 0,
                "effective_cost": float(costs[slot]) if slot < len(costs) else 0.0,
                "form_code": int(form_codes[slot]) if slot < len(form_codes) else 0,
                "shape": [32, 18],
                "row_major": plane,
            }
            cid = hand_fl[slot] if slot < len(hand_fl) else -1
            if cid in self.footprints:
                entry["footprint_width_tiles"] = float(self.footprints[cid][0])
                entry["footprint_height_tiles"] = float(self.footprints[cid][1])
                entry["model_subcell_offset"] = [self.footprints[cid][2], self.footprints[cid][3]]
            entries[str(slot)] = entry
        return hand_slots, entries

    # -- per-battle state ----------------------------------------------------

    def reset(self) -> None:
        if getattr(self, "_started", False):
            try:
                self._request({"op": "end"})
            except Exception:
                pass
        self._started = False
        self._last_tick = -1
        self._battle_seq = getattr(self, "_battle_seq", 0) + 1
        self._episode_id = f"fl-live-{self.spec.replace('/', '_')}-{self._battle_seq}"
        self._entity_ids: dict[Any, int] = {}
        self._next_entity_id = 1000
        self._first_seen: dict[Any, int] = {}
        self._evo_uids: dict[Any, bool] = {}
        self._equipped_evo_by_team: dict[int, set[str]] = {}
        self._pending: list[_Pending] = []
        self._last_play_tick: int | None = None
        self._queued: list[dict[str, Any]] = []
        self._refused_slot_until: dict[int, int] = {}
        self._pending_events: list[dict[str, Any]] = []
        self._opp_played_tick: dict[int, int] = {}
        self._revealed_opp: list[int] = []
        self._play_history: list[dict[str, Any]] = []
        self._own_play_counts: Counter = Counter()
        self._opp_play_counts: Counter = Counter()
        self._opp_deck_dirty = False
        self._opp_restarts = 0
        self._replay_pending = False
        self._battle_start_tick: int | None = None
        self._decks: tuple[tuple[int, ...], tuple[int, ...]] | None = None
        self._form_tags: tuple[tuple[int, ...], tuple[int, ...]] | None = None
        self._initial_elixir: dict[int, float] = {0: 5.0, 1: 5.0}
        self._next_observe_tick = 0
        self._next_act_tick = FIRST_DECISION_TICK
        self._first_frame_tick: int | None = None
        self._inspector = FrameInspector()
        self._inspector_printed = False
        self._end_printed = False
        self._last_valid_hand: list[str] | None = None
        self._last_mask_entries: dict[str, Any] = {}
        # Opt-in Hero ability tracking (emitted actions are exposed to
        # hog26.play_live / hero_ability instead of being silently dropped).
        self.ability_emits: list[dict[str, Any]] = []
        self._hero_ability_uid: Any = None
        self._hero_ability_last_tick: int | None = None
        # Sprint-2 #1/#3: opponent projectile tracks + hand-change spell
        # synthesis state (per battle; _seen_sigs intentionally survives).
        self._proj_tracks: list[dict[str, Any]] = []
        self._proj_finished: list[dict[str, Any]] = []
        self._next_proj_id = 1
        self._prev_opp_hand: list[str] | None = None
        self._dropped_names: Counter = Counter()
        self.alias_counts: Counter = Counter()
        self._dropped_uids: set[Any] = set()
        self._visual_dummy_uids: set[Any] = set()
        self._anti_leak_guard.reset()
        self._bridge_guard.reset()
        # Task 19.3: tick-derived phase latch (recreated per battle).
        try:
            from hog26.match_clock import MatchPhaseTracker

            self._phase_tracker = MatchPhaseTracker()
        except Exception:
            self._phase_tracker = None  # type: ignore[assignment]
        self._recent_def_card = None
        self._recent_def_cost = 0.0
        self._recent_def_tick = None
        self._hero_shadow_last = {}
        self._stats_at_reset: dict[str, int] = dict(getattr(self, "stats", {}) or {})
        if not self._fixed_team:
            self.team = None

    def sent(self, ok: bool, play: Any = None) -> None:
        """Mirror of ``Bridge.sent``: a refused play frees its pending slot.

        Path-1 fix: when the caller identifies the play (play_live tracks
        GameLink ids), roll back *that* pending instantly — the legacy
        blind ``_pending[-1]`` removal could free a different in-flight
        play and leave the refused one locking its slot + reserving
        elixir for the full 60-tick timeout.
        """
        if not self._pending:
            return
        target: _Pending | None = None
        if play is not None:
            for pend in self._pending:
                if (pend.slot == int(play.hand_slot) and pend.card_name == str(play.card)
                        and pend.tick == int(play.tick)):
                    target = pend
                    break
            if target is None:  # fall back: oldest unconfirmed on that slot
                for pend in self._pending:
                    if pend.slot == int(play.hand_slot) and not pend.confirmed:
                        target = pend
                        break
        if target is None:
            target = self._pending[-1]
        target.confirmed = bool(ok)
        if not ok:
            self._pending.remove(target)
            self.stats["refused_rollback"] += 1
            self.stats[f"refused:{target.card_name}"] += 1
            tick = max(int(getattr(play, "tick", 0) or 0), int(self._last_tick or 0))
            slot = int(getattr(play, "hand_slot", target.slot))
            self._refused_slot_until[slot] = tick + REFUSAL_SLOT_COOLDOWN_TICKS
            self.stats["refusal_cooldown_armed"] += 1

    # -- helpers ---------------------------------------------------------------

    def _entity_id(self, uid: Any) -> int:
        if uid not in self._entity_ids:
            self._entity_ids[uid] = self._next_entity_id
            self._next_entity_id += 1
        return self._entity_ids[uid]

    def _live_name(self, live_id: int) -> str | None:
        from royaleviser.model import Names

        try:
            name = Names.live().name_of(int(live_id))
        except Exception:
            return None
        return name if name and not name.startswith("#") else None

    def _unit_card_name(self, u: Any) -> str | None:
        extra = getattr(u, "extra", None) or {}
        cid = extra.get("card_id", -1)
        name = self._live_name(int(cid)) if cid is not None and int(cid) >= 0 else None
        return name or (str(u.name) if getattr(u, "name", None) else None)

    def _note_alias_resolution(self, raw_name: Any, target: str | None = None) -> None:
        """Record a unit/card/name resolved through an alias table.

        Visibility only: never changes which id is returned.  ``stats`` is
        cumulative across battles; ``alias_counts`` is per-battle (reset()).
        """
        try:
            stats = getattr(self, "stats", None)
            if stats is None:
                stats = Counter()
                self.stats = stats
            stats["alias_resolutions"] = int(stats.get("alias_resolutions", 0)) + 1
            counts = getattr(self, "alias_counts", None)
            if counts is None:
                counts = Counter()
                self.alias_counts = counts
            key = str(raw_name) if raw_name not in (None, "") else "?"
            counts[key] += 1
        except Exception:
            pass

    def _fl_card_id(self, name: str | None) -> int | None:
        if not name or name == "?":
            return None
        from royaleviser.model import Names

        def _lookup(card_name: str) -> int | None:
            try:
                raw = Names.live().id_of(card_name)
            except Exception:
                return None
            if raw is None:
                return None
            cid = int(raw)
            return cid if cid in self.specs else None

        # Prefer native FL catalog lookup before falling back to CARD_ALIASES
        # so an alias can never shadow a natively supported card.
        cid = _lookup(name)
        if cid is not None:
            return cid
        if name in CARD_ALIASES:
            alias_name = CARD_ALIASES[name]
            cid = _lookup(alias_name)
            if cid is not None:
                self._note_alias_resolution(name, alias_name)
                return cid
        # Name may be a spawned form (e.g. BarrelGoblin): resolve via the
        # form->card reverse index / explicit form alias instead of dropping.
        return self._card_for_form(name)

    def _card_for_form(self, form_name: str | None) -> int | None:
        if not form_name:
            return None
        target = ENTITY_CARD_ALIASES.get(form_name)
        if target:
            cid = self._fl_card_id_direct(target)
            if cid is not None:
                self._note_alias_resolution(form_name, target)
                return cid
        owners = self._form_to_cards.get(form_name)
        if not owners:
            # League-1: the alias target is itself often a *form* rather than a
            # card name (Goblin -> Goblins, Skeleton -> Skeletons), so give it
            # the same singular/plural stem treatment as the live name.
            alias = FORM_ALIASES.get(form_name, "")
            for stem in [alias, *_variant_stems(alias)]:
                owners = self._form_to_cards.get(stem)
                if owners:
                    if alias:
                        self._note_alias_resolution(form_name, alias)
                    break
        if owners:
            return owners[0]
        # UC Phase-1: programmatic Evo/Hero/subform stems (MegaKnight_EV1 ->
        # MegaKnight, BalloonHero_Bomb -> Balloon, Goblin -> Goblins, ...).
        for stem in _variant_stems(form_name):
            cid = self._fl_card_id_direct(stem, _alias_raw=form_name)
            if cid is not None:
                return cid
            owners = self._form_to_cards.get(stem) or self._form_to_cards.get(
                FORM_ALIASES.get(stem, "")
            )
            if owners:
                if (stem not in self._form_to_cards
                        and FORM_ALIASES.get(stem)):
                    self._note_alias_resolution(form_name, FORM_ALIASES.get(stem))
                return owners[0]
        return None

    def _fl_card_id_direct(self, name: str, *, _alias_raw: str | None = None) -> int | None:
        from royaleviser.model import Names

        alias_name = CARD_ALIASES.get(name)
        try:
            raw = Names.live().id_of(alias_name if alias_name is not None else name)
        except Exception:
            raw = None
        if raw is None:
            return None
        cid = int(raw)
        if cid not in self.specs:
            return None
        if alias_name is not None:
            self._note_alias_resolution(_alias_raw or name, alias_name)
        return cid

    def _form_candidates(self, fl_id: int, unit_name: str | None, *, hero: bool, evo: bool) -> list[str]:
        spec = self.specs.get(fl_id) or {}
        summoned = [str(s) for s in (spec.get("summoned") or [])]
        card_name = str(spec.get("name") or "").replace(" ", "")
        # UC Phase-1: stems include the programmatic variant stems of the
        # live name, so e.g. Skeleton_EV1 finds FL's native
        # Skeleton_EV1 gid (139000010; spec evo_form is the plural
        # 'Skeletons_EV1', absent from the form catalog) and
        # ElectroWizardHero (no native hero form) finds ElectroWizard.
        stems: list[str | None] = [
            unit_name, FORM_ALIASES.get(unit_name or ""), *_variant_stems(unit_name),
            card_name, *summoned,
        ]
        cands: list[str | None] = []
        if evo:
            cands += [spec.get("evo_form")]
            for stem in stems:
                if stem:
                    cands.append(f"{stem}_EV1")
        if hero:
            for stem in stems:
                if stem:
                    cands += [f"{stem}Hero", f"{stem}_hero", f"{stem}Hero_Base"]
        # Exact live form next (Golemite/ElixirGolem2/Bat/... and the
        # native Evo forms Cannon_EV1/MegaKnight_EV1/... and Hero forms
        # BalloonHero/DarkPrinceHero_Walking/... are real FL forms), then
        # its alias and variant stems, then the card's summoned forms.
        cands += [unit_name, FORM_ALIASES.get(unit_name or ""), *_variant_stems(unit_name)]
        cands += [*summoned, card_name]
        out: list[str] = []
        for c in cands:
            if c and c not in out:
                out.append(str(c))
        return out

    def _global_id(self, fl_id: int, unit_name: str | None, *, hero: bool, evo: bool) -> int | None:
        if fl_id not in self.specs:
            return None
        alias_cand = FORM_ALIASES.get(unit_name or "")
        for cand in self._form_candidates(fl_id, unit_name, hero=hero, evo=evo):
            if cand in self.forms:
                if alias_cand and cand == alias_cand and cand != unit_name:
                    self._note_alias_resolution(unit_name, alias_cand)
                return self.forms[cand]
        return None

    def _hp_scale(self, form_name: str | None, live_max_hp: float) -> float:
        """Scale live (L15-era) HP onto FirstLight's Level-11 absolute scale.

        ``l11_hp_for_form`` resolves base/evo/hero/nested 16.635 forms; unknown
        auxiliary forms fall back to the calibrated live L11/L15 ratio
        ``256/372`` (not the stale L16 256/409 ratio).
        """
        if not live_max_hp or live_max_hp <= 0:
            return HP_L11_OVER_L15
        key = (str(form_name or ""), round(float(live_max_hp)))
        hit = self._hp_scale_cache.get(key)
        if hit is not None:
            return hit
        ref = l11_hp_for_form(form_name)
        scale = (ref / float(live_max_hp)) if ref else HP_L11_OVER_L15
        scale = max(0.05, min(4.0, scale))
        self._hp_scale_cache[key] = scale
        return scale

    def _deck_ids(self, frame: Any, team: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        def deck_of(player: Any, fallback: tuple[int, ...]) -> tuple[int, ...]:
            names = list(getattr(player, "deck", []) or [])
            if getattr(player, "deck_known", False) and len(names) == 8:
                ids = [self._fl_card_id(n) for n in names]
                if all(v is not None for v in ids) and len(set(ids)) == 8:
                    return tuple(int(v) for v in ids if v is not None)
            return fallback

        own_fallback = tuple(
            cid for cid in (self._fl_card_id(n) for n in HOG_DECK_NAMES) if cid is not None
        )
        own = deck_of(frame.players[team], own_fallback)
        if len(own) != 8:  # last-resort: pad from the known Hog deck ids
            own = (own + tuple(c for c in own_fallback if c not in own))[:8]
        opp = deck_of(frame.players[1 - team], own)
        decks: list[tuple[int, ...]] = [(), ()]
        decks[team] = own
        decks[1 - team] = opp
        return (decks[0], decks[1])

    def _hero_mode(self) -> str:
        return str(getattr(self, "hero_coding", "off") or "off")

    def _hero_card_names(self) -> set[str]:
        """Cards whose FL spec declares ability_ids (hero cards), by name.

        For the Hog deck this is {Musketeer, IceGolemite} — the two hero
        forms the corrected coding (Task 19.4) must cover, not Musketeer only.
        """
        cached = getattr(self, "_hero_card_names_cache", None)
        if cached is not None:
            return cached
        names: set[str] = set()
        for spec in (getattr(self, "specs", {}) or {}).values():
            if spec.get("ability_ids"):
                nm = str(spec.get("name") or "").replace(" ", "")
                if nm:
                    names.add(nm)
        try:
            self._hero_card_names_cache = names
        except Exception:
            pass
        return names

    def _hero_card_names_exact(self) -> set[str]:
        """Hero cards whose spec declares EXACTLY ONE ability contract.

        The tensorizer rejects episode start ("an enabled hero card needs
        exactly one ability contract") when a deck-tagged hero card's spec
        has 0 or >1 ability_ids — e.g. ElectroWizard in boss decks.  Only
        exactly-one specs may ever carry a hero bit / hand code 2 in on-mode.
        """
        cached = getattr(self, "_hero_card_names_exact_cache", None)
        if cached is not None:
            return cached
        names: set[str] = set()
        for spec in (getattr(self, "specs", {}) or {}).values():
            if len(spec.get("ability_ids") or []) == 1:
                nm = str(spec.get("name") or "").replace(" ", "")
                if nm:
                    names.add(nm)
        try:
            self._hero_card_names_exact_cache = names
        except Exception:
            pass
        return names

    def _normalize_evo_rows(self, rows: Any) -> set[str]:
        out: set[str] = set()
        if not rows:
            return out
        live = None
        for row in rows:
            try:
                raw = row[0]
                if isinstance(raw, int):
                    if live is None:
                        from royaleviser.model import Names

                        live = Names.live()
                    out.add(str(live.name_of(raw)).replace(" ", ""))
                else:
                    nm = str(raw).replace(" ", "")
                    if nm:
                        out.add(nm)
            except Exception:
                continue
        return out

    def _resolve_own_equipped_evo(self, player: Any) -> set[str]:
        override = getattr(self, "_equipped_evo_override", None)
        if override is not None:
            evo_names = set(override)
        elif getattr(self, "stage3_equipped_evo", None) is not None:
            evo_names = {str(c).replace(" ", "") for c in self.stage3_equipped_evo if str(c).strip()}
        else:
            evo_names = {"Cannon", "Skeletons"}
        evo_names.update(self._normalize_evo_rows(getattr(player, "evo", []) or []))
        return evo_names

    def _equipped_evo_for_team(self, unit_team: int, own_team: int) -> set[str]:
        by_team = getattr(self, "_equipped_evo_by_team", None) or {}
        if int(unit_team) in by_team:
            return by_team[int(unit_team)]
        if int(unit_team) == int(own_team):
            override = getattr(self, "_equipped_evo_override", None)
            if override is not None:
                return set(override)
            if getattr(self, "stage3_equipped_evo", None) is not None:
                return {str(c).replace(" ", "") for c in self.stage3_equipped_evo if str(c).strip()}
            return {"Cannon", "Skeletons"}
        return set()

    def _corrected_form_tags(self, player: Any, deck: tuple[int, ...],
                             equipped_evo: set[str] | None = None) -> tuple[int, ...]:
        from hog26.hero_evo_shadow import corrected_deck_tags
        from royaleviser.model import Names

        live = Names.live()
        names = [str(live.name_of(int(cid))).replace(" ", "") for cid in deck]
        evo_names = {str(c).replace(" ", "") for c in (equipped_evo or ())}
        evo_names.update(self._normalize_evo_rows(getattr(player, "evo", []) or []))
        has_evo = {}
        for cid, nm in zip(deck, names):
            spec = (getattr(self, "specs", {}) or {}).get(int(cid)) or {}
            has_evo[nm] = bool(spec.get("evo_form"))
        return corrected_deck_tags(
            names, hero_cards=self._hero_card_names_exact(), equipped_evo=evo_names,
            has_evo_form_by_name=has_evo)

    def _form_tags_for(self, player: Any, deck: tuple[int, ...], equipped_evo: set[str] | None = None) -> tuple[int, ...]:
        if self._hero_mode() == "on":
            return self._corrected_form_tags(player, deck, equipped_evo)
        from royaleviser.model import Names

        # Historical (off/shadow) coding: NO hero bits.  Every historical
        # run sent none — live player.heroes is always [] and sim frames
        # carried int ids that never matched a name.  (Task 20: sim now
        # emits hero names per 19.4; honoring them here set hero bits for
        # specs without exactly one ability contract and episode start
        # failed: "an enabled hero card needs exactly one ability
        # contract".)  Corrected bits are sent only in hero_coding="on".
        heroes: set[str] = set()
        evo_names = {str(c).replace(" ", "") for c in (equipped_evo or ())}
        evo_names.update(self._normalize_evo_rows(getattr(player, "evo", []) or []))
        live = Names.live()
        tags = []
        evo_count = 0
        for cid in deck:
            name = live.name_of(int(cid))
            norm_name = str(name).replace(" ", "")
            mask = 0
            spec = self.specs.get(int(cid)) or {}
            if name in heroes:
                mask |= 2
            # Bit 1 = equipped evolution for this episode (contract: at
            # most 2 evolved + hero/evo total <= 3 per deck).  Frame evo
            # rows are empty live; callers pass known equipped evos.
            if (name in evo_names or norm_name in evo_names) and spec.get("evo_form") and evo_count < 2:
                mask |= 1
                evo_count += 1
            tags.append(mask)
        return tuple(tags)

    def _hand_form_code(self, player: Any, card_name: str) -> int:
        if self._hero_mode() == "on" and str(card_name).replace(" ", "") in self._hero_card_names_exact():
            return 2
        # Historical modes never returned 2 from player.heroes (always []
        # live; int ids in sim never matched a name) — intentionally not
        # honored here; corrected hero codes are on-mode only (Task 19.4).
        # Frame-reported evo state wins when Null's actually populates it.
        try:
            from royaleviser.model import hand_evolved

            idx = list(player.hand).index(card_name)
            if any(row for row in (getattr(player, "evo", []) or [])):
                return 1 if hand_evolved(player)[idx] == 1 else 0
        except Exception:
            pass
        # Live 16.635 reports evo=[[], []]: evolve counts ourselves, restricted
        # to the own team's equipped evolution set.  FL's tracker semantics:
        # after `cycle_required` (2) plays the next play is evolved, then the
        # cycle restarts (plays 3, 6, 9, ... evolved).
        fl = self._fl_card_id(card_name)
        spec = self.specs.get(fl) if fl else None
        if spec and spec.get("evo_form"):
            norm_name = str(card_name).replace(" ", "")
            own_team = int(getattr(self, "team", 0) or 0)
            own_evo = self._equipped_evo_for_team(own_team, own_team)
            if norm_name in own_evo or card_name in own_evo:
                played = int(self._own_play_counts.get(card_name, 0))
                if played >= 2 and played % 3 == 2:
                    return 1
        return 0

    def _tower_rows(self, frame: Any, team: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        seen_towers: set[tuple[int, str]] = set()
        unit_by_pos: dict[tuple[int, str], Any] = {}
        for u in frame.units:
            if u.kind == 2:
                unit_by_pos[(int(u.team), "king")] = u
            elif u.kind == 3:
                low = int(u.x) < 9000
                unit_by_pos[(int(u.team), "princess_left" if low else "princess_right")] = u
        for owner in (0, 1):
            p = frame.players[owner]
            hp_list = list(p.tower_hp)
            max_list = list(p.tower_max_hp)
            for idx, kind in enumerate(("king", "princess_left", "princess_right")):
                u = unit_by_pos.get((owner, kind))
                if u is not None:
                    pos = (float(u.x), float(u.y))
                    hp = float(u.hp)
                    max_hp = float(u.max_hp) if u.max_hp else hp
                    self._entity_ids[u.uid] = TOWER_ENTITY_ID[(owner, kind)]
                    seen_towers.add((owner, kind))
                else:
                    pos = (float(TOWER_POS[(owner, kind)][0]), float(TOWER_POS[(owner, kind)][1]))
                    hp_raw = hp_list[idx] if idx < len(hp_list) else -1
                    max_raw = max_list[idx] if idx < len(max_list) else -1
                    max_hp = float(max_raw) if max_raw and max_raw > 0 else 3000.0
                    hp = float(hp_raw) if hp_raw is not None and hp_raw >= 0 else max_hp
                hp = max(0.0, min(hp, max_hp))
                # Level-16 -> Level-11 absolute rescale (ratio-preserving):
                # tensorizer tower features use hp/max AND hp/5000, so raw
                # L16 HP (4858 princess) saturates the absolute channel vs
                # the ~3052 Princess HP FirstLight trained on.
                ref = TOWER_L11_HP.get(kind, 0.0)
                if ref and max_hp > 0:
                    scale = ref / max_hp
                    hp = min(hp * scale, ref)
                    max_hp = ref
                active = hp > 0
                if kind == "king" and p.king_active is not None:
                    active = bool(p.king_active) and hp > 0
                rows.append({
                    "version": "tower-state.v1",
                    "entity_id": TOWER_ENTITY_ID[(owner, kind)],
                    "owner": owner,
                    "tower_kind": kind,
                    "position": [pos[0], pos[1]],
                    "hitpoints": hp,
                    "max_hitpoints": max_hp,
                    "tower_troop_id": None if kind == "king" else PRINCESS_TROOP_ID,
                    "shield": 0.0,
                    "active": active,
                    "status": (),
                })
        return rows

    # -- observation building --------------------------------------------------

    def _entity_resolution(self, u: Any) -> tuple[int | None, int | None, int | None, bool]:
        """(entity_card_id, archetype_gid, event_card_id, is_direct_deploy).

        Direct deploys are units whose live form is the card's primary
        summoned form (plus spell-spawned forms like BarrelGoblin, whose
        event card is the spell).  Periodic/death spawns (Witch skeletons,
        Golemite, DarkWitch bats, ...) are *entities* but never plays.
        """
        from royaleviser.model import status_bits

        unit_name = str(u.name) if getattr(u, "name", None) else None
        card_name = self._unit_card_name(u)
        bits = status_bits(u) or 0
        hero = bool(bits & 16)
        evo = bool(bits & 8)
        # Entity card: parent card from extra.card_id, with spell-spawn form
        # overrides (BarrelGoblin units are Goblins-card entities in FL).
        fl: int | None = None
        if unit_name in ENTITY_CARD_ALIASES:
            fl = self._fl_card_id(ENTITY_CARD_ALIASES[unit_name])
            if fl is not None:
                self._note_alias_resolution(unit_name, ENTITY_CARD_ALIASES[unit_name])
        if fl is None and card_name:
            fl = self._fl_card_id(card_name)
        if fl is None:
            fl = self._card_for_form(unit_name)
        gid = self._global_id(fl, unit_name, hero=hero, evo=evo) if fl else None
        if gid is None and fl:
            gid = self._global_id(fl, unit_name, hero=hero, evo=False)
        spec = self.specs.get(fl) if fl else None
        summoned = [str(s) for s in ((spec or {}).get("summoned") or [])]
        primary_forms = set(summoned) | {str((spec or {}).get("name") or "").replace(" ", "")}
        event_card: int | None = None
        is_direct = False
        spawn_event = SPAWN_EVENT_CARDS.get(unit_name or "")
        extra_card = (getattr(u, "extra", None) or {}).get("card_id")
        if spawn_event:
            event_card = self._fl_card_id(spawn_event)
            is_direct = event_card is not None
        elif unit_name == "Skeleton" and extra_card is not None and int(extra_card) in (28000010,):
            event_card = self._fl_card_id("Graveyard")
            is_direct = event_card is not None
            if fl == event_card:  # entity card for graveyard skeletons = Skeletons
                fl = self._fl_card_id("Skeletons")
        elif (
            unit_name in primary_forms
            or unit_name == FORM_ALIASES.get(unit_name or "")
            or (
                # UC Phase-1: Evo/Hero/subform deployments are direct plays
                # of their base card (MegaKnight_EV1 -> MegaKnight event),
                # so the opponent tracker sees the cast/elixir spend.
                # Death bombs and periodic spawnlets are not plays.
                any(stem in primary_forms for stem in _variant_stems(unit_name))
                and not any(x in (unit_name or "") for x in ("_Bomb", "Healing", "Interval"))
                # Phase-2 hotfix: death-spawn ghosts (RageBarbarianEvoGhost)
                # are entities, never plays.  The Royal Ghost card's own
                # primary form is exactly "Ghost" and stays direct.
                and not ((unit_name or "").endswith("Ghost") and unit_name != "Ghost")
            )
        ):
            event_card = fl
            is_direct = fl is not None
        return fl, gid, event_card, is_direct

    def _record_history_event(self, tick: int, owner: int, card_id: int, entity_id: int | None,
                              pos: tuple[float, float], source: str) -> dict[str, Any]:
        ev = {
            "version": "event.v1", "tick": int(tick),
            "event_type": "action_executed", "owner": int(owner),
            "entity_id": entity_id, "card_id": int(card_id),
            "position": [float(pos[0]), float(pos[1])], "visible": True,
            "data": {"source": source},
        }
        self._play_history.append(ev)
        return ev

    def _opp_deck_is_fixed(self, frame: Any, team: int) -> bool:
        """True when the opponent deck is frame-known AND equals the fixed
        episode deck (Phase-2 hotfix guard precondition).  A guessed mirror
        deck (deck_known=False at episode start) does not qualify, so the
        deck-reconciliation restart path still works for hidden decks."""
        if self._decks is None:
            return False
        p = frame.players[1 - team]
        if not getattr(p, "deck_known", False):
            return False
        names = list(getattr(p, "deck", []) or [])
        if len(names) != 8:
            return False
        ids = {self._fl_card_id(n) for n in names}
        return None not in ids and ids == set(self._decks[1 - team])

    def _track_entities_and_events(self, frame: Any, team: int) -> None:
        """Synthesize action_executed events from newly appearing uids."""
        new_by_key: dict[tuple[int, int, bool], list[Any]] = {}
        for u in frame.units:
            if _is_visual_dummy(getattr(u, "name", None)):
                continue  # render-only prop: never an entity, never an event
            uid = u.uid
            if uid not in self._first_seen:
                self._first_seen[uid] = int(frame.tick)
                if u.kind in (0, 1) and int(u.team) in (0, 1):
                    _fl, _gid, event_card, is_direct = self._entity_resolution(u)
                    if is_direct and event_card is not None:
                        spell_spawn = str(u.name) in SPAWN_EVENT_CARDS or event_card not in (
                            _fl, self._fl_card_id(self._unit_card_name(u))
                        )
                        new_by_key.setdefault((int(u.team), int(event_card), spell_spawn), []).append(u)
        if self._decks is not None:
            opp_deck = set(self._decks[1 - team])
        else:
            opp_deck = set()
        opp_fixed = self._opp_deck_is_fixed(frame, team)
        for (owner, event_card, spell_spawn), members in new_by_key.items():
            if owner == team:
                continue  # own plays are confirmed via hand changes below
            if opp_fixed and event_card not in opp_deck:
                # Phase-2 hotfix (t4 M2 crash loop): a death-spawn/resolution
                # artifact outside the known deck must never enter tracker
                # history -- serve_policy rejects it on every restart replay
                # (59 act failures / 67 episodes).  Entity stays on board.
                self.stats["opp_out_of_deck_event_suppressed"] += 1
                continue
            last = self._opp_played_tick.get(event_card, -10_000)
            # Direct replays can't recur inside 40 ticks; spell spawn waves
            # (Graveyard over ~10 s) dedupe over a longer window.
            window = 240 if spell_spawn else 40
            if int(frame.tick) - last < window:
                continue
            self._opp_played_tick[event_card] = int(frame.tick)
            if event_card not in self._revealed_opp:
                self._revealed_opp.append(event_card)
            from royaleviser.model import Names as _Names

            self._opp_play_counts[_Names.live().name_of(int(event_card))] += 1
            m = members[0]
            ev = self._record_history_event(
                int(frame.tick), owner, int(event_card), self._entity_id(m.uid),
                (float(m.x), float(m.y)), "firstlight_bridge:new_uid",
            )
            if event_card not in opp_deck:
                # Never silently discard: mark deck reconciliation; the event
                # is replayed into the restarted tracker (see _step).
                self.stats["opp_unknown_deck_plays"] += 1
                self._opp_deck_dirty = True
                continue
            self._pending_events.append(ev)

    # -- Sprint-2 #1/#3: opponent projectiles + spell hand-change events --
    #
    # t2 evidence (artifacts/fl_everlight_t2_live.jsonl): frame.projectiles
    # IS populated live (2,814 shots, always name=None/target=None), and a
    # thrown Goblin Barrel appears there as a long straight opponent track
    # from the opponent's backline to our tower ~50-70 ticks before the
    # BarrelGoblins spawn (e.g. seg11 launch ~t4550, spawn t4611; launch
    # ~t1820, spawn t1880).  frame.spells never carries spell *cards*
    # (only death/area effects, motion=0).  The bridge previously dropped
    # both lists entirely, so Everlight only reacted at spawn (~1.5-3 s
    # late).  We now (a) track opponent projectiles across frames,
    # (b) corroborate GoblinBarrel/Fireball/Rocket casts with the opponent
    # hand change in the same frame window, (c) emit the cast event at
    # LAUNCH with the predicted landing point and a projectile entity
    # (native projectile global id) while it flies, and (d) synthesize
    # tracker events for every other opponent spell cast (Rocket/Zap/
    # Snowball/... evidence in t2: hand change + exact-cost elixir drop),
    # which is also how true live enemy elixir reaches FL's tracker —
    # the observation contract forbids elixir_exact for a hidden
    # opponent and the v4 tensorizer ignores elixir_visible.

    def _update_proj_tracks(self, frame: Any, team: int) -> None:
        tick = int(frame.tick)
        for tr in self._proj_tracks:
            tr["missed"] += 1
        used: set[int] = set()
        for p in (getattr(frame, "projectiles", []) or []):
            if int(p.team) == team:
                continue
            best_i, best_d = -1, float("inf")
            for i, tr in enumerate(self._proj_tracks):
                if i in used:
                    continue
                dt = max(1, tick - int(tr["tick"]))
                px = float(tr["x"]) + float(tr["vx"]) * dt
                py = float(tr["y"]) + float(tr["vy"]) * dt
                d = ((float(p.x) - px) ** 2 + (float(p.y) - py) ** 2) ** 0.5
                if d < best_d:
                    best_i, best_d = i, d
            matched = None
            if best_i >= 0:
                tr = self._proj_tracks[best_i]
                dt = tick - int(tr["tick"])
                thresh = 3000.0 + 600.0 * max(1, dt)
                if best_d <= thresh:
                    matched = tr
                    used.add(best_i)
            if matched is not None:
                dt = max(1, tick - int(matched["tick"]))
                vx = (float(p.x) - float(matched["x"])) / dt
                vy = (float(p.y) - float(matched["y"])) / dt
                # aim-pos is a 1-tick velocity hint in some live captures,
                # or full landing displacement in royalesim; only blend when
                # its magnitude is a plausible single-tick displacement.
                if dt <= 2:
                    hx, hy = float(p.aim_x - p.x), float(p.aim_y - p.y)
                    if (hx * hx + hy * hy) ** 0.5 <= 1500.0:
                        vx = 0.5 * (vx + hx)
                        vy = 0.5 * (vy + hy)
                pname = str(getattr(p, "name", "") or "")
                matched.update(x=float(p.x), y=float(p.y), vx=vx, vy=vy,
                               tick=tick, missed=0)
                if pname and not matched.get("name"):
                    matched["name"] = pname
            else:
                tid = self._next_proj_id
                self._next_proj_id += 1
                self._proj_tracks.append({
                    "tid": tid, "entity_id": self._entity_id(f"proj:{tid}"),
                    "team": int(p.team), "x": float(p.x), "y": float(p.y),
                    "vx": float(p.aim_x - p.x), "vy": float(p.aim_y - p.y),
                    "first_tick": tick, "tick": tick, "missed": 0,
                    "name": str(getattr(p, "name", "") or ""),
                    "card": None, "landing": None, "impact_tick": None,
                })
        # prune stale tracks (projectile impacted / vanished)
        keep = []
        for tr in self._proj_tracks:
            if tr["missed"] > 2:
                self._proj_finished.append(tr)
            else:
                keep.append(tr)
        self._proj_tracks = keep
        if len(self._proj_finished) > 40:
            self._proj_finished = self._proj_finished[-40:]

    def _predict_landing(self, tr: dict[str, Any], frame: Any, team: int) -> tuple[tuple[float, float], int]:
        """Extrapolate a track to our nearest princess-tower row."""
        x, y, vx, vy = float(tr["x"]), float(tr["y"]), float(tr["vx"]), float(tr["vy"])
        speed = max(1.0, (vx * vx + vy * vy) ** 0.5)
        # `team` is the bot's seat; spells fly toward the bot's towers.
        target_y = 6500.0 if team == 0 else 25500.0
        if abs(vy) > 1e-6:
            t_hit = (target_y - y) / vy
        else:
            t_hit = 0.0
        if t_hit < 0:  # already past the tower row: nearest point on ray
            lx, ly = x, y
            remain = 0
        else:
            remain = int(round(t_hit))
            lx = max(0.0, min(17999.0, x + vx * t_hit))
            ly = max(0.0, min(31999.0, y + vy * t_hit))
        return (lx, ly), int(frame.tick) + max(0, remain)

    def _spell_fallback_pos(self, frame: Any, team: int) -> tuple[float, float]:
        """Nearest own tower to our troop centroid (event position guess)."""
        own = team
        xs, ys = [], []
        for u in frame.units:
            if int(u.team) == own and u.kind == 0:
                xs.append(float(u.x)); ys.append(float(u.y))
        cx = sum(xs) / len(xs) if xs else 9000.0
        cy = sum(ys) / len(ys) if ys else (6500.0 if own == 0 else 25500.0)
        cands = [(3500.0, 6500.0), (14500.0, 6500.0), (9000.0, 3000.0)] if own == 0 \
            else [(3500.0, 25500.0), (14500.0, 25500.0), (9000.0, 29000.0)]
        return min(cands, key=lambda t: (t[0] - cx) ** 2 + (t[1] - cy) ** 2)

    def _emit_opp_spell_event(self, frame: Any, team: int, card_name: str,
                              fl: int, pos: tuple[float, float], entity_id: int | None,
                              source: str, track: dict[str, Any] | None = None) -> None:
        opp = 1 - team
        if self._opp_deck_is_fixed(frame, team) and int(fl) not in set(self._decks[1 - team]):
            # Phase-2 hotfix hard guard (see _track_entities_and_events).
            self.stats["opp_out_of_deck_event_suppressed"] += 1
            return
        self._opp_played_tick[int(fl)] = int(frame.tick)
        if int(fl) not in self._revealed_opp:
            self._revealed_opp.append(int(fl))
        self._opp_play_counts[card_name] += 1
        ev = self._record_history_event(int(frame.tick), opp, int(fl), entity_id,
                                        pos, source)
        if track is not None:
            track["card"] = card_name
            track["landing"] = [float(pos[0]), float(pos[1])]
        opp_deck = set(self._decks[1 - team]) if self._decks is not None else set()
        if int(fl) not in opp_deck:
            self.stats["opp_unknown_deck_plays"] += 1
            self._opp_deck_dirty = True
            return
        self._pending_events.append(ev)
        self.stats[f"spell_event:{card_name}"] += 1

    def _track_opp_spells(self, frame: Any, team: int) -> None:
        """Opponent spell casts from hand changes (+ projectile tracks)."""
        opp_player = frame.players[1 - team]
        hand_now = [str(c) for c in (list(getattr(opp_player, "hand", []) or [])[:4])]
        prev = self._prev_opp_hand
        self._prev_opp_hand = list(hand_now)
        tick = int(frame.tick)
        # Trajectory-only Goblin Barrel fallback (hand change missed):
        # long opponent track in barrel speed band landing on our tower.
        barrel_fl = self._fl_card_id("GoblinBarrel")
        opp_deck_set = set(self._decks[1 - team]) if self._decks is not None else set()
        if barrel_fl is not None and barrel_fl in opp_deck_set:
            last_barrel = self._opp_played_tick.get(int(barrel_fl), -10_000)
            if prev is not None and "GoblinBarrel" in prev and tick - last_barrel >= 240:
                pass  # hand-change path below handles it this frame
            else:
                for tr in self._proj_tracks:
                    if tick - last_barrel < 240:
                        break
                    if tr["card"] is not None or tr["missed"] > 0:
                        continue
                    if tick - int(tr["first_tick"]) < 20:
                        continue
                    speed = (float(tr["vx"]) ** 2 + float(tr["vy"]) ** 2) ** 0.5
                    if not (250.0 <= speed <= 550.0):
                        continue
                    landing, impact = self._predict_landing(tr, frame, team)
                    own_towers = [(3500, 6500), (14500, 6500), (9000, 3000)] if team == 0 \
                        else [(3500, 25500), (14500, 25500), (9000, 29000)]
                    if min(((landing[0] - tx) ** 2 + (landing[1] - ty) ** 2) ** 0.5
                           for tx, ty in own_towers) > 3000.0:
                        continue
                    tr["impact_tick"] = impact
                    self._emit_opp_spell_event(frame, team, "GoblinBarrel", barrel_fl,
                                               landing, tr["entity_id"],
                                               "firstlight_bridge:barrel_trajectory", tr)
                    self.stats["barrel_trajectory_only"] += 1
                    break
        if prev is None or len(prev) != 4 or len(hand_now) != 4:
            return
        for slot in range(4):
            before, after = prev[slot], hand_now[slot]
            if not before or before == after:
                continue
            fl = self._fl_card_id(before)
            if fl is None:
                continue
            spec = self.specs.get(int(fl)) or {}
            if str(spec.get("kind")) != "spell" or before in SPELL_EVENT_EXCLUDE:
                continue
            last = self._opp_played_tick.get(int(fl), -10_000)
            if tick - last < 40:
                continue
            # match a fresh opponent projectile track started around now,
            # filtering out troop/tower shots (arrows, bullets, darts).
            best_tr, best_age = None, None
            for tr in list(self._proj_tracks) + list(self._proj_finished):
                if tr["card"] is not None:
                    continue
                pname = str(tr.get("name") or "")
                pname_l = pname.lower()
                if pname_l and any(tok in pname_l for tok in (
                    "tower", "princess", "musket", "archer", "dart", "blowdart",
                    "spear", "wizard", "witch", "hunter", "cannonball", "tesla",
                )) and "spell" not in pname_l and "barrel" not in pname_l:
                    continue
                # If projectile explicitly names a card/spell, reject mismatched names.
                if pname_l and before.lower() not in pname_l and "spell" in pname_l:
                    continue
                vx, vy = float(tr.get("vx", 0.0)), float(tr.get("vy", 0.0))
                speed = (vx * vx + vy * vy) ** 0.5
                if before in ("GoblinBarrel", "Rocket", "Fireball", "Snowball", "BarbBarrel") and not (80.0 <= speed <= 1500.0):
                    continue
                # Reject tracks moving away from our half of the arena.
                if (team == 0 and vy > 50.0) or (team == 1 and vy < -50.0):
                    continue
                age = tick - int(tr["first_tick"])
                if -15 <= age <= 45 and (best_age is None or abs(age) < abs(best_age)):
                    best_tr, best_age = tr, age
            if best_tr is not None:
                landing, impact = self._predict_landing(best_tr, frame, team)
                best_tr["impact_tick"] = impact
                pos = landing
                entity_id = best_tr["entity_id"] if before in SPELL_PROJECTILE_ENTITIES else None
            else:
                best_tr = None
                pos = self._spell_fallback_pos(frame, team)
                entity_id = None
                self.stats["spell_event_pos_fallback"] += 1
            self._emit_opp_spell_event(frame, team, before, int(fl), pos, entity_id,
                                       "firstlight_bridge:opp_hand_spell", best_tr)

    def _retire_pending(self, frame: Any, team: int) -> None:
        hand = list(frame.players[team].hand)
        keep: list[_Pending] = []
        for pend in self._pending:
            played = pend.slot >= len(hand) or hand[pend.slot] != pend.card_name
            _limit = PENDING_TIMEOUT_CONFIRMED_TICKS if pend.confirmed else PENDING_TIMEOUT_TICKS
            timed_out = int(frame.tick) - pend.tick >= _limit
            if played and not timed_out:
                ev = self._record_history_event(
                    int(frame.tick), team, int(pend.card_id), None,
                    (float(pend.grid[0] * 1000 + 500), float(pend.grid[1] * 1000 + 500)),
                    "firstlight_bridge:hand_change",
                )
                ev["data"]["hand_slot"] = pend.slot
                self._pending_events.append(ev)
                self._own_play_counts[pend.card_name] += 1
            elif not timed_out:
                keep.append(pend)
            else:
                self.stats["pending_timeouts"] += 1
        self._pending = keep

    def _ensure_episode_meta(self, frame: Any, team: int) -> None:
        if self._battle_start_tick is None:
            self._battle_start_tick = int(frame.tick)
        if self._decks is None:
            self._decks = self._deck_ids(frame, team)
            _own_evo = self._resolve_own_equipped_evo(frame.players[team])
            _opp_evo = self._normalize_evo_rows(getattr(frame.players[1 - team], "evo", []) or [])
            self._equipped_evo_by_team = {team: set(_own_evo), 1 - team: set(_opp_evo)}
            _tags: list[tuple[int, ...]] = [(), ()]
            _tags[team] = self._form_tags_for(frame.players[team], self._decks[team],
                                              equipped_evo=_own_evo)
            _tags[1 - team] = self._form_tags_for(frame.players[1 - team], self._decks[1 - team],
                                                  equipped_evo=_opp_evo or None)
            self._form_tags = (_tags[0], _tags[1])
            p0, p1 = frame.players[0], frame.players[1]
            self._initial_elixir = {
                0: float(p0.elixir_milli) / 1000.0 if p0.elixir_known else 5.0,
                1: float(p1.elixir_milli) / 1000.0 if p1.elixir_known else 5.0,
            }

    def _sanitized_hand(self, player: Any) -> tuple[list[str], list[int]] | None:
        """Return (hand_names, substituted_slots) safe for the FL contract, or None to hold.

        Live frames transiently report ''/unmapped/duplicate hand slots (e.g. seg2
        t=381: ['', 'IceSpirits', 'Cannon', 'Log']); sending -1 to serve_policy
        raises ``hand contains an invalid card ID`` and discards the episode.
        Substitute the last fully-valid hand for bad slots (callers force those
        slots illegal) and hold the tick when no substitute exists yet.
        """
        names = list(getattr(player, "hand", []) or [])
        if len(names) > 4:
            return None
        # Pad a transiently short hand from next/deck so slot indices stay 0..3.
        if len(names) < 4:
            pool: list[str] = []
            if getattr(player, "next_card", None):
                pool.append(str(player.next_card))
            live_names = [n for n in names if n]
            for cand in HOG_DECK_NAMES:
                if cand not in live_names and cand not in pool:
                    pool.append(cand)
            padded = list(names)
            while len(padded) < 4 and pool:
                padded.append(pool.pop(0))
            names = padded
            if len(names) < 4:
                return None
            fl = [self._fl_card_id(n) for n in names]
            bad = [i for i in range(len(names)) if i >= len(list(getattr(player, "hand", []) or [])) or fl[i] is None]
        else:
            fl = [self._fl_card_id(n) for n in names]
            bad = [i for i, c in enumerate(fl) if c is None]
        seen: dict[int, int] = {}
        for i, c in enumerate(fl):
            if c is None:
                continue
            if c in seen and i not in bad:
                bad.append(i)
            seen[c] = i
        bad = sorted(set(bad))
        if not bad:
            self._last_valid_hand = list(names)
            return names, []
        if not self._last_valid_hand:
            return None
        taken = {fl[i] for i in range(len(fl)) if i not in bad and fl[i] is not None}
        out = list(names)
        for i in bad:
            cand_found = None
            order: list[str] = []
            if i < len(self._last_valid_hand):
                order.append(self._last_valid_hand[i])
            order += [n for n in self._last_valid_hand if n not in order]
            for n in order:
                cid = self._fl_card_id(n)
                if cid is not None and cid not in taken:
                    cand_found = n
                    break
            if cand_found is None:
                return None
            out[i] = cand_found
            taken.add(int(self._fl_card_id(cand_found)))  # type: ignore[arg-type]
        return out, bad

    def _phase_at(self, frame: Any) -> str:
        """Tick-derived match phase (Task 19.3), latching via MatchPhaseTracker.

        Falls back to the plain tick rule for bare instances without a tracker.
        """
        tick = int(getattr(frame, "tick", 0) or 0)
        tracker = getattr(self, "_phase_tracker", None)
        if tracker is not None:
            try:
                return tracker.observe(tick, frame_overtime=bool(getattr(frame, "overtime", False)))
            except Exception:
                pass
        if bool(getattr(frame, "overtime", False)) or tick >= 3600:
            return "tiebreak" if tick >= 6000 else "overtime"
        return "regulation"

    def _build_observation(self, frame: Any, team: int) -> dict[str, Any]:
        from royaleviser.model import status_bits

        self._ensure_episode_meta(frame, team)
        own = frame.players[team]
        opp = frame.players[1 - team]
        own_deck = self._decks[team]
        sanitized = self._sanitized_hand(own)
        if sanitized is None:
            # No valid substitute yet: raise so step() holds this tick as WAIT
            # without contacting serve (never send an invalid hand).
            raise ValueError("hand transiently invalid and no last-valid substitute")
        hand_names, bad_hand_slots = sanitized
        if bad_hand_slots:
            self.stats["hand_substituted"] += 1
        hand_fl: list[int] = []
        for n in hand_names:
            cid = self._fl_card_id(n)
            hand_fl.append(int(cid) if cid is not None else -1)
        # cycle: next + remaining deck cards not in hand (partitions the deck)
        cycle_names: list[str] = []
        if own.next_card:
            cycle_names.append(own.next_card)
        for n in list(getattr(own, "cycle", []) or []):
            if n not in cycle_names and n not in hand_names:
                cycle_names.append(n)
        from royaleviser.model import Names
        live = Names.live()
        for cid in own_deck:
            n = live.name_of(int(cid))
            if n not in hand_names and n not in cycle_names:
                cycle_names.append(n)
        cycle_fl = [cid for cid in (self._fl_card_id(n) for n in cycle_names) if cid is not None]
        cycle_fl = cycle_fl[: 8 - len([c for c in hand_fl if c > 0])]
        if len(set(cycle_fl)) != len(cycle_fl):
            cycle_fl = list(dict.fromkeys(cycle_fl))
        # If the synthesized cycle does not partition the deck, fall back to
        # the deck complement in deck order.
        hand_set = {c for c in hand_fl if c > 0}
        if set(cycle_fl) | hand_set != set(own_deck) or len(hand_set) + len(cycle_fl) != 8:
            cycle_fl = [c for c in own_deck if c not in hand_set]

        form_codes = [self._hand_form_code(own, n) for n in hand_names]
        # Task 19.4 hero coding: shadow computes corrected codes + divergence
        # stats (observation unchanged); "on" sends corrected codes.  The
        # correction is by card NAME against spec ability_ids (Musketeer AND
        # IceGolemite), since live player.heroes is always [].
        _hero_shadow: dict[str, Any] = {}
        if self._hero_mode() in ("shadow", "on"):
            try:
                from hog26.hero_evo_shadow import corrected_hand_form_code

                _hero_names = self._hero_card_names()
                _corrected: list[int] = []
                for _n in hand_names:
                    _fl = self._fl_card_id(_n)
                    _spec = self.specs.get(_fl) if _fl else None
                    _corrected.append(corrected_hand_form_code(
                        str(_n).replace(" ", ""), hero_cards=_hero_names,
                        own_play_count=int(self._own_play_counts.get(_n, 0)),
                        has_evo_form=bool(_spec and _spec.get("evo_form"))))
                _diff = [i for i in range(min(len(_corrected), len(form_codes)))
                         if _corrected[i] != form_codes[i]]
                _hero_shadow["hand_form_codes"] = list(_corrected)
                _hero_shadow["hand_diff_slots"] = _diff
                if _diff:
                    self.stats["hero_shadow_hand_diff"] += 1
                    self.stats["hero_shadow_hand_diff_slots"] += len(_diff)
                if self._hero_mode() == "on":
                    form_codes = list(_corrected)
            except Exception:
                pass
        costs = []
        for cid in hand_fl:
            spec = self.specs.get(cid)
            costs.append(float(spec["cost"]) if spec and spec.get("cost") is not None else 0.0)
        while len(costs) < 4:  # sanitized hand is always length 4; defensive only
            costs.append(0.0)
            hand_fl.append(hand_fl[-1] if hand_fl else -1)
            form_codes.append(0)
        hand_fl = hand_fl[:4]
        form_codes = form_codes[:4]
        costs = costs[:4]

        hand_slots, entries = self._placement_masks(frame, team, hand_fl, form_codes, costs)
        self._last_mask_entries = entries
        pending_slots = {p.slot for p in self._pending}
        reserved = 0.0
        for slot in range(4):
            if slot in pending_slots:
                hand_still = slot < len(hand_names) and hand_names[slot] == next(
                    (p.card_name for p in self._pending if p.slot == slot), None)
                hand_slots[slot] = False
                if hand_still:
                    reserved += costs[slot]
        effective = max(0.0, float(own.elixir_milli) / 1000.0 - reserved)
        for slot in range(4):
            if hand_fl[slot] <= 0 or effective < costs[slot]:
                hand_slots[slot] = False
        # Short per-slot refusal backoff (Game-12 retry storm guard): a card
        # slot the phone just refused stays masked for 30 ticks instead of
        # being re-emitted on every 10-tick decision while the hand is frozen.
        _tick = int(frame.tick)
        expired = [s for s, until in self._refused_slot_until.items() if until <= _tick]
        for s in expired:
            self._refused_slot_until.pop(s, None)
        for s in list(self._refused_slot_until):
            if 0 <= s < 4:
                if hand_slots[s]:
                    self.stats["refusal_slot_blocked"] += 1
                hand_slots[s] = False
        for slot in bad_hand_slots:  # substituted slots are placeholders, never playable
            if 0 <= slot < 4:
                hand_slots[slot] = False

        # Opt-in Hero ability state: filled below (after entity ids exist) and
        # attached to OUR player only when enable_hero_abilities is set.
        hero_ability_state: dict[str, Any] = {}
        hero_runtime_states: list[dict[str, Any]] = []
        hero_provenance: dict[str, Any] | None = None
        hero_sources: list[int] = []

        def player_dict(owner: int) -> dict[str, Any]:
            p = frame.players[owner]
            base: dict[str, Any] = {
                "owner": owner,
                "crowns": int(p.crowns),
                "tower_ids": [TOWER_ENTITY_ID[(owner, k)] for k in ("king", "princess_left", "princess_right")],
                "revealed_cards": [],
                "evolution_state": {},
                "ability_state": dict(hero_ability_state) if owner == team else {},
            }
            if owner == team and hero_runtime_states:
                base["ability_runtime_states"] = [dict(s) for s in hero_runtime_states]
                base["runtime_provenance"] = dict(hero_provenance or {})
            if owner == team:
                base.update({
                    "elixir_exact": float(p.elixir_milli) / 1000.0,
                    "elixir_visible": float(p.elixir_milli) / 1000.0,
                    "hand": hand_fl,
                    # Transient ''/unmapped next_card -> first cycle card (or None).
                    "next_card": self._fl_card_id(p.next_card)
                    or next((c for c in cycle_fl if c not in hand_fl), None),
                    "deck": list(own_deck),
                    "cycle": cycle_fl,
                    "private_state_visible": True,
                    "metadata": {
                        "hand_slot_by_card": {str(hand_fl[s]): s for s in range(4) if hand_fl[s] > 0},
                        "hand_runtime_by_slot": {str(s): {"form_code": int(form_codes[s])} for s in range(4)},
                    },
                })
            else:
                base["private_state_visible"] = False
                base["revealed_cards"] = [
                    c for c in self._revealed_opp if c in self.specs
                ][:8]
            return base

        entities: list[dict[str, Any]] = []
        for u in frame.units:
            if u.kind in (2, 3):
                continue
            if _is_visual_dummy(getattr(u, "name", None)):
                # TombstoneHero visual props: counted once per uid for the
                # audit, then dropped before any alias/fallback accounting.
                if u.uid not in self._visual_dummy_uids:
                    self._visual_dummy_uids.add(u.uid)
                    self.stats["visual_dummies_ignored"] += 1
                continue
            _bottle = u.kind == 1 and (u.hp is None or int(u.hp) <= 0) and (u.max_hp is None or int(u.max_hp) <= 0)
            if u.hp is not None and int(u.hp) <= 0 and not _bottle:
                continue
            fl, gid, _event_card, _direct = self._entity_resolution(u)
            card_name = self._unit_card_name(u)
            if fl is None or gid is None:
                # Last-resort mechanical archetype (audited alias tables cover
                # the full 16.635 catalog; this only guards unknown future
                # forms): never drop an entity silently.
                self.stats["alias_fallbacks"] += 1
                _key = str(card_name or getattr(u, "name", None) or (u.extra or {}).get("card_id"))
                self._dropped_names[_key] += 1
                if u.kind == 1:
                    fl = self._fl_card_id("Cannon") or fl
                    gid = self.forms.get("Cannon", gid)
                else:
                    fl = self._fl_card_id("Knight") or fl
                    gid = self.forms.get("Knight", gid)
                if fl is None or gid is None:
                    self._dropped_uids.add(u.uid)
                    continue
            bits = status_bits(u) or 0
            hero = bool(bits & 16)
            evo = bool(bits & 8)
            if self._hero_mode() in ("shadow", "on"):
                # Task 19.4: live status_bits are always 0; the unit NAME
                # carries the form (IceGolemiteHero, Cannon_EV1, ...).
                try:
                    from hog26.hero_evo_shadow import detect_form_kind

                    _fk = detect_form_kind(str(getattr(u, "name", "") or ""))
                    if _fk.is_hero != hero or _fk.is_evo != evo:
                        _hero_shadow.setdefault("entity_diff_units", 0)
                        _hero_shadow["entity_diff_units"] += 1
                        self.stats["hero_shadow_entity_diff_units"] += 1
                    if self._hero_mode() == "on" and (_fk.is_hero or _fk.is_evo):
                        hero = hero or _fk.is_hero
                        evo = evo or _fk.is_evo
                        _gid2 = self._global_id(fl, str(u.name) if u.name else None,
                                               hero=hero, evo=evo)
                        if _gid2 is not None:
                            gid = _gid2
                except Exception:
                    pass
            _evo_uids = getattr(self, "_evo_uids", None)
            if _evo_uids is None:
                _evo_uids = {}
                self._evo_uids = _evo_uids
            _uid = getattr(u, "uid", None)
            if not hero:
                if _uid is not None and _uid in _evo_uids:
                    _cached_evo = bool(_evo_uids[_uid])
                    if _cached_evo and not evo:
                        evo_gid = self._global_id(fl, str(u.name) if u.name else None, hero=False, evo=True)
                        if evo_gid is not None:
                            gid = evo_gid
                            evo = True
                    elif not _cached_evo and evo:
                        _evo_uids[_uid] = True
                else:
                    if not evo:
                        # Evo-by-cycle inference (frame evo bit empty live): plays
                        # 3, 6, 9, ... of an EQUIPPED evolution card are evolved.
                        # Latch per-uid at first observation so older basic units
                        # never retroactively flip into Evo on play #3.
                        _spec = self.specs.get(fl) or {}
                        if _spec.get("evo_form"):
                            _unit_team = int(u.team)
                            _raw_name = str(_spec.get("name") or "")
                            _norm_name = _raw_name.replace(" ", "")
                            _team_evo = self._equipped_evo_for_team(_unit_team, team)
                            if _norm_name in _team_evo or _raw_name in _team_evo:
                                _counts = self._own_play_counts if _unit_team == team else self._opp_play_counts
                                _n = int(_counts.get(_raw_name, 0))
                                if _norm_name != _raw_name:
                                    _n += int(_counts.get(_norm_name, 0))
                                if _n >= 3 and _n % 3 == 0:
                                    evo_gid = self._global_id(fl, str(u.name) if u.name else None, hero=False, evo=True)
                                    if evo_gid is not None:
                                        gid = evo_gid
                                        evo = True
                    if _uid is not None:
                        _evo_uids[_uid] = bool(evo)
            kind_str = "hero" if hero else ("building" if u.kind == 1 else "troop")
            first = self._first_seen.get(u.uid, int(frame.tick))
            age_ms = max(0, (int(frame.tick) - int(first)) * 50)
            deploy_ticks = int(getattr(u, "deploy_ticks", 0) or 0)
            batch = self._first_seen.get(u.uid, int(frame.tick))
            _scale = self._hp_scale(str(u.name) if u.name else None, float(u.max_hp or 0))
            if _bottle:  # e.g. RageBarbarianBottle: hp=-1 sentinel upstream
                _nominal = l11_hp_for_form(str(u.name)) or 600.0
                self.stats["bottle_nominal_hp"] += 1
                _hp_val: float | None = _nominal
                _max_val: float | None = _nominal
            else:
                _max_val = float(u.max_hp) * _scale if u.max_hp else None
                _hp_val = float(u.hp) * _scale if u.hp is not None and int(u.hp) > 0 else None
                if _hp_val is not None and _max_val is not None:
                    _hp_val = min(_hp_val, _max_val)
            ent: dict[str, Any] = {
                "entity_id": self._entity_id(u.uid),
                "owner": int(u.team),
                "card_id": fl,
                "entity_kind": kind_str,
                "position": [float(max(0, min(17999, int(u.x)))), float(max(0, min(31999, int(u.y))))],
                "hitpoints": _hp_val,
                "max_hitpoints": _max_val,
                "shield": float((u.extra or {}).get("shield", 0) or 0) * _scale,
                "age_ms": age_ms,
                "visible_target": None,
                "native_data_global_id": gid,
                "causal_group": {
                    "version": self.versions.get("causal_group", "causal-group-ref.v1"),
                    "kind": "deployment",
                    "handle": f"deploy:{int(u.team)}:{batch}:{fl}",
                    "source_card_id": fl,
                    "parent_entity_id": None,
                },
            }
            target = getattr(u, "target", None)
            if target is not None and target in self._entity_ids:
                ent["visible_target"] = self._entity_ids[target]
            entities.append(ent)
        # Sprint-2 #1: in-flight opponent spell projectiles (Goblin Barrel
        # first) as native FL projectile entities, so the policy sees the
        # barrel mid-air with target/impact ticks instead of only reacting
        # to the spawned BarrelGoblins.
        for tr in self._proj_tracks:
            card_name = tr.get("card")
            if card_name not in SPELL_PROJECTILE_ENTITIES or tr["missed"] > 0:
                continue
            if int(tr["tick"]) != int(frame.tick):
                continue
            fl_p = self._fl_card_id(card_name)
            gid_p = self.projectile_gids.get(SPELL_PROJECTILE_ENTITIES[card_name])
            if fl_p is None or gid_p is None:
                continue
            landing = tr.get("landing") or [float(tr["x"]), float(tr["y"])]
            impact = tr.get("impact_tick")
            if impact is None:
                _landing, impact = self._predict_landing(tr, frame, team)
                landing = [_landing[0], _landing[1]]
                tr["landing"], tr["impact_tick"] = landing, impact
            entities.append({
                "entity_id": int(tr["entity_id"]),
                "owner": int(tr["team"]),
                "card_id": int(fl_p),
                "entity_kind": "projectile",
                "position": [float(max(0, min(17999, int(tr["x"])))),
                             float(max(0, min(31999, int(tr["y"]))))],
                "hitpoints": None,
                "max_hitpoints": None,
                "shield": 0.0,
                "age_ms": max(0, (int(frame.tick) - int(tr["first_tick"])) * 50),
                "visible_target": None,
                "native_data_global_id": int(gid_p),
                "causal_group": {
                    "version": self.versions.get("causal_group", "causal-group-ref.v1"),
                    "kind": "deployment",
                    "handle": f"projectile:{int(tr['team'])}:{int(tr['first_tick'])}:{int(fl_p)}",
                    "source_card_id": int(fl_p),
                    "parent_entity_id": None,
                },
                "projectile_state": {
                    "version": self.versions.get("projectile_state", "projectile-state.v1"),
                    "projectile_id": f"projectile:{int(tr['entity_id'])}",
                    "phase": "in_flight",
                    "source_entity": None,
                    "source_card_id": int(fl_p),
                    "target_entity": None,
                    "target_position": [float(landing[0]), float(landing[1])],
                    "spawn_tick": int(tr["first_tick"]),
                    "expected_impact_tick": int(impact),
                    "velocity": [float(tr["vx"]), float(tr["vy"])],
                    "homing": False,
                    "attributes": {"native_projectile_data_global_id": int(gid_p)},
                },
                # Entity contract requires positive provenance for the
                # projectile_state domain (coverage = full field universe).
                "runtime_provenance": {
                    "version": "semantic-provenance.v1",
                    "field_evidence": {
                        "shield_state": "unknown", "effect_states": "unknown",
                        "attack_state": "unknown", "projectile_state": "native_derived",
                        "visibility_state": "unknown", "ability_states": "unknown",
                        "evolution_state": "unknown", "movement_runtime": "unknown",
                        "deployment_runtime": "unknown", "resource_states": "unknown",
                        "capture_runtime": "unknown",
                        "threshold_relocation_runtime": "unknown",
                        "periodic_attack_modifier": "unknown",
                    },
                    "source_fields": {"projectile_state": ["frame.projectiles"]},
                    "observed_tick": int(frame.tick),
                },
            })
            self.stats["projectile_entities_emitted"] += 1
        # resolve visible_target now that all ids exist (two-pass friendly):
        # (ids were assigned above in frame order; targets later in the list
        #  for earlier entities are patched on the next frame at the latest)

        if self.enable_hero_abilities:
            _tick = int(frame.tick)
            _musks = [
                u for u in frame.units
                if _is_musketeer_form(getattr(u, "name", ""))
                and int(u.team) == team
                and not (u.hp is not None and int(u.hp) <= 0)
            ]
            if self._hero_mode() == "on":
                # Task 19.4: ANY hero card (spec ability_ids: Musketeer AND
                # IceGolemite), detected from the unit-name suffix.
                try:
                    from hog26.hero_evo_shadow import detect_form_kind

                    _hero_names = self._hero_card_names()
                    _extra = [
                        u for u in frame.units
                        if int(u.team) == team
                        and not (u.hp is not None and int(u.hp) <= 0)
                        and detect_form_kind(str(getattr(u, "name", "") or "")).base_name.replace(" ", "") in _hero_names
                        and u not in _musks
                    ]
                    _musks = _extra + _musks
                except Exception:
                    pass
        if self._hero_mode() in ("shadow", "on"):
            # Shadow divergence for abilities: corrected availability (any
            # hero card alive + cooldown + elixir) vs the Musketeer-only path.
            try:
                from hog26.hero_evo_shadow import ability_shadow_state, detect_form_kind

                _hero_names = self._hero_card_names()
                _avail = []
                for _hn in sorted(_hero_names):
                    _alive = sum(
                        1 for u in frame.units
                        if int(u.team) == team
                        and not (u.hp is not None and int(u.hp) <= 0)
                        and detect_form_kind(str(getattr(u, "name", "") or "")).base_name.replace(" ", "") == _hn)
                    _ticks_since = (
                        None if self._hero_ability_last_tick is None
                        else int(frame.tick) - int(self._hero_ability_last_tick)
                    )
                    _st = ability_shadow_state(
                        hero_card=_hn, alive_hero_units=_alive,
                        ticks_since_last_use=_ticks_since,
                        elixir=float(own.elixir_milli) / 1000.0)
                    _st.pop("available", None)
                    _avail.append({**_st, "alive": _alive,
                                   "available": bool(_st["present"] and _st["cooldown_ok"] and _st["elixir_ok"])})
                _hero_shadow["abilities"] = _avail
                # Divergence vs the (Musketeer-only) synthesis below is
                # counted after synthesis, once hero_sources is populated.
            except Exception:
                pass
        if self.enable_hero_abilities:
            if not _musks:
                self._hero_ability_uid = None
                self._hero_ability_last_tick = None
            else:
                # Prefer a unit carrying the native Hero bit; live Null reports
                # sometimes omit it, so a plain alive Musketeer is also valid.
                _u = next((u for u in _musks if (status_bits(u) or 0) & 16), _musks[0])
                if self._hero_ability_uid != getattr(_u, "uid", None):
                    self._hero_ability_uid = getattr(_u, "uid", None)
                    self._hero_ability_last_tick = None
                _cd_ok = (self._hero_ability_last_tick is None
                          or _tick - self._hero_ability_last_tick >= 22_000 // 50)
                _elixir_ok = float(own.elixir_milli) / 1000.0 >= 3.0
                _eid = self._entity_ids.get(getattr(_u, "uid", None))
                _fl = self._fl_card_id("Musketeer")
                if self._hero_mode() == "on":
                    _cn = self._unit_card_name(_u)
                    _cand = self._fl_card_id(str(_cn).replace(" ", "")) if _cn else None
                    if _cand is not None and (self.specs.get(_cand) or {}).get("ability_ids"):
                        _fl = _cand
                if _cd_ok and _elixir_ok and _eid is not None and _fl is not None:
                    _aid = str(((self.specs.get(_fl) or {}).get("ability_ids")
                                or ["Musketeer_hero_Ability"])[0])
                    _state = {
                        "version": "ability-runtime-state.v1",
                        "ability_id": _aid,
                        "source_entity": int(_eid),
                        "phase": "ready",
                        "elixir_cost": 3.0,
                        "available": True,
                        "charges": 1,
                        "attributes": {"source_card_id": int(_fl), "controller_slot": 0},
                    }
                    hero_ability_state[_aid] = _state
                    hero_runtime_states = [_state]
                    hero_provenance = {
                        "version": "semantic-provenance.v1",
                        "field_evidence": {
                            "ability_runtime_states": "native_derived",
                            "evolution_runtime_states": "not_applicable",
                        },
                    }
                    hero_sources = [int(_eid)]
        if self._hero_mode() in ("shadow", "on"):
            try:
                _avail = _hero_shadow.get("abilities") or []
                if any(a.get("available") for a in _avail) != bool(hero_sources):
                    self.stats["hero_shadow_ability_diff"] += 1
                _hero_shadow["mode"] = self._hero_mode()
                _hero_shadow["tick"] = int(frame.tick)
                self._hero_shadow_last = dict(_hero_shadow)
            except Exception:
                pass

        pending_actions = []
        for pend in self._pending:
            pending_actions.append({
                "action": {
                    "version": self.versions.get("action", "action.v1"),
                    "owner": team, "kind": "play_card", "hand_slot": pend.slot,
                    "card_id": pend.card_id, "target_kind": "grid",
                    "target_grid": [pend.grid[0], pend.grid[1]],
                    "execute_offset_ticks": 1, "next_decision_ticks": DECISION_TICKS,
                },
                "requested_tick": pend.tick,
                "expected_execution_tick": pend.tick + int(getattr(self, "deploy_delay_ticks", 20)),
                "status": "queued",
            })

        obs: dict[str, Any] = {
            "version": self.versions.get("observation", "observation.v1"),
            "tier": "fair",
            "owner": team,
            "tick": int(frame.tick),
            # Native BattleEnv time: remaining_ms counts down from tick 6000
            # (so it extends through the 120 s overtime: 120000 at tick 3600).
            # Omitting it made the tensorizer scalar constant 300000 (match
            # always at its start), which froze the policy into WAIT-until-10.
            # Task 19.3: phase/elapsed are tick-derived (>=3600 => overtime);
            # live frames never set frame.overtime.
            "time": {
                "elapsed_ms": int(frame.tick) * 50,
                "remaining_ms": max(0, (6000 - int(frame.tick)) * 50),
                "tick_ms": 50,
                "elixir_multiplier": 1.0 if int(frame.tick) < 2400 else (2.0 if int(frame.tick) < 4800 else 28000.0 / 9300.0),
            },
            "phase": self._phase_at(frame),
            "players": [player_dict(0), player_dict(1)],
            "towers": self._tower_rows(frame, team),
            "entities": entities,
            "events": list(self._pending_events),
            "action_mask": {
                "kinds": {"wait": True, "play_card": any(hand_slots),
                          **({"activate_ability": True} if hero_sources else {})},
                "hand_slots": hand_slots,
                "placement_masks": entries,
                "ability_sources": list(hero_sources),
                "target_entities": [],
                "reasons": {
                    "effective_elixir": effective,
                    "reserved_elixir": reserved,
                    "raw_elixir": float(own.elixir_milli) / 1000.0,
                },
            },
            "pending_actions": pending_actions,
            "episode_id": self._episode_id,
        }
        if getattr(frame, "game_over", False):
            winner = int(frame.winner) if int(frame.winner) in (0, 1) else None
            results = [0.0, 0.0]
            if winner is not None:
                results[winner] = 1.0
                results[1 - winner] = -1.0
            obs["terminal"] = {
                "version": "terminal.v1", "ended": True, "winner": winner,
                "result_by_owner": results, "terminal_tick": int(frame.tick),
            }
        return obs

    def _reconcile_opp_deck(self, frame: Any, team: int) -> bool:
        """Replace unrevealed opponent placeholders with revealed cards.

        FL's tracker fixes both decks at episode start and raises on
        out-of-deck plays, so a newly revealed card requires an episode
        restart with the reconciled deck; _step replays the full play
        history (real ticks, battle-start elixir) so the fresh tracker's
        enemy elixir/cycle state is exact.  Returns True if restarted.
        """
        if self._decks is None or self._opp_restarts >= 8:
            return False
        opp = 1 - team
        revealed = [int(c) for c in self._revealed_opp if int(c) in self.specs][:8]
        old = [int(c) for c in self._decks[opp]]
        placeholders = [c for c in old if c not in revealed]
        new_opp = (revealed + placeholders)[:8]
        if len(new_opp) < 8:  # pad from own deck ids (distinctness preserved)
            for c in self._decks[team]:
                if int(c) not in new_opp:
                    new_opp.append(int(c))
                if len(new_opp) == 8:
                    break
        if len(new_opp) != 8 or set(new_opp) != set(new_opp) or len(set(new_opp)) != 8:
            return False
        if tuple(new_opp) == tuple(old):
            return False
        decks: list[tuple[int, ...]] = [(), ()]
        decks[team] = tuple(int(c) for c in self._decks[team])
        decks[opp] = tuple(new_opp)
        self._decks = (decks[0], decks[1])
        tags = [self._form_tags[0], self._form_tags[1]] if self._form_tags else [(), ()]
        _opp_evo = {str(n).replace(" ", "") for n, c in self._opp_play_counts.items() if int(c) >= 2}
        _opp_evo.update(self._normalize_evo_rows(getattr(frame.players[opp], "evo", []) or []))
        _opp_evo = {n for n in _opp_evo if any(
            str(s.get("name") or "").replace(" ", "") == n and s.get("evo_form")
            for s in self.specs.values()
        )}
        _opp_evo = set(sorted(_opp_evo)[:2])
        if hasattr(self, "_equipped_evo_by_team"):
            self._equipped_evo_by_team[opp] = set(_opp_evo)
        tags[opp] = self._form_tags_for(frame.players[opp], self._decks[opp], equipped_evo=_opp_evo)
        self._form_tags = (tags[0], tags[1])
        self._opp_restarts += 1
        self.stats["opp_deck_restarts"] += 1
        return True

    def _episode_dict(self, team: int) -> dict[str, Any]:
        assert self._decks is not None and self._form_tags is not None
        return {
            "version": self.versions.get("episode", "episode-config.v1"),
            "ruleset_id": "firstlight-live-adapter",
            "deck0": list(self._decks[0]),
            "deck1": list(self._decks[1]),
            "seed": 42,
            "observation_tier": "fair",
            "tags": {
                "deck0_form_availability": list(self._form_tags[0]),
                "deck1_form_availability": list(self._form_tags[1]),
            },
        }

    # -- main step ---------------------------------------------------------------

    def consume_ability_emits(self) -> list[dict[str, Any]]:
        """Return (and clear) native ``activate_ability`` actions from the last step."""
        out = list(getattr(self, "ability_emits", []))
        self.ability_emits = []
        return out

    def step(self, frame: Any) -> Play | None:
        self.ability_emits = []  # per-step emissions for the Hero tapper
        try:
            return self._step(frame)
        except Exception:
            self.stats["step_exceptions"] += 1
            self._error_log_count += 1
            if self._error_log_count <= 3:
                traceback.print_exc()
            return None

    def _regulation_decided(self, frame: Any) -> bool:
        """True once regulation (tick 3600) has ended with a crown leader.

        t2 evidence: tied-at-3600 games continue into real overtime
        (82 plays at tick>3600 were made), but decided games flip
        game_over only ~11 ticks later and plays sent at tick>=3600
        in that window are refused/no-ops while post-game frames freeze
        the hand.  Live frames never set the overtime flag, so crowns
        are the discriminator.
        """
        if int(frame.tick) < 3600:
            return False
        try:
            crowns = [int(c) for c in (getattr(frame, "crowns", []) or [])]
        except Exception:
            return False
        return len(crowns) >= 2 and crowns[0] != crowns[1]

    def _step(self, frame: Any) -> Play | None:
        # Sprint-2 #2: reconnect-buffer replays (identical content, ticks
        # restarted) must never spawn phantom episodes or plays.
        try:
            _sig = frame_signature(frame)
            if _sig in self._seen_sigs:
                self.stats["replay_frames_skipped"] += 1
                return None
            if len(self._seen_sigs) > 40000:
                self._seen_sigs.clear()
            self._seen_sigs.add(_sig)
        except Exception:
            pass
        if int(frame.tick) < self._last_tick - 100:
            self.reset()
        self._last_tick = int(frame.tick)
        if self._first_frame_tick is None:
            self._first_frame_tick = int(frame.tick)
            self._next_observe_tick = int(frame.tick)
            if int(frame.tick) > FIRST_DECISION_TICK:
                self._next_act_tick = int(frame.tick)
        self._inspector.observe(frame)
        if not self._inspector_printed:
            self._inspector_printed = True
            try:
                d = describe_frame(frame)
                heroes = [p["heroes"] for p in d["players"]]
                print(f"firstlight[{self.spec}]: frame inspector tick={frame.tick} "
                      f"heroes={heroes} evo={[p['evo'] for p in d['players']]} "
                      f"abilities={[p['abilities'] for p in d['players']]} "
                      f"hero_units={d['hero_units']} evo_units={d['evo_units']}", flush=True)
            except Exception:
                pass
        if frame.game_over:
            if self._started:
                self._request({"op": "end"})
                self._started = False
            if not self._end_printed:  # once per battle, not per post-game frame
                self._end_printed = True
                diff = {k: int(v) - int(self._stats_at_reset.get(k, 0))
                        for k, v in self.stats.items()
                        if int(v) - int(self._stats_at_reset.get(k, 0))}
                print(f"firstlight[{self.spec}]: battle end inspector {self._inspector.summary()} "
                      f"dropped_entities={len(self._dropped_uids)} "
                      f"unknown_cards={dict(self._dropped_names)} "
                      f"alias_counts={dict(getattr(self, 'alias_counts', {}) or {})} "
                      f"stats={diff}", flush=True)
            return None
        if self.team is None:
            try:
                from royalebot.bridge import Bridge

                self.team = Bridge.detect_team(frame)
            except Exception:
                return None
        team = int(self.team)
        if self.anti_leak_ticks > 0:
            # Count leaking frames even on ticks where the gate is not polled:
            # live frames are 50 ms apart, so 40 frames == 2.0 s of full bar.
            try:
                self._anti_leak_guard.observe(
                    tick=int(frame.tick), elixir_milli=int(frame.players[team].elixir_milli),
                )
            except Exception:
                self._anti_leak_guard.reset()
        self._ensure_episode_meta(frame, team)
        if self._sanitized_hand(frame.players[team]) is None:
            # Transient invalid hand with no substitute: hold this tick as WAIT
            # without contacting serve, so the episode/recurrent state survives.
            self.stats["hand_holds"] += 1
            return None
        self._update_proj_tracks(frame, team)
        self._track_opp_spells(frame, team)
        self._track_entities_and_events(frame, team)
        self._retire_pending(frame, team)
        if self.bridge_defense_ticks > 0:
            # Per-frame detect: a fresh enemy troop at the river arms an
            # immediate defensive ACT at the next decision poll.
            try:
                self._bridge_guard.observe(
                    tick=int(frame.tick),
                    uids=bridge_threat_uids(frame, team),
                    elixir_milli=int(frame.players[team].elixir_milli),
                )
            except Exception:
                self._bridge_guard.reset()
        if self._opp_deck_dirty and self._started:
            self._opp_deck_dirty = False
            if self._reconcile_opp_deck(frame, team):
                self._request({"op": "end"})
                self._started = False
                self._pending_events = [dict(ev) for ev in self._play_history]
                self._replay_pending = True

        # Drain queued extra plays from a multi-action decision first.
        if self._queued and self._started:
            return self._pop_queued(frame, team)

        obs = self._build_observation(frame, team)
        if not self._started:
            start_obs = obs
            if self._replay_pending and self._battle_start_tick is not None:
                # Tracker reset must precede replayed history ticks so enemy
                # elixir regen/spend replay exactly from battle start.
                start_obs = dict(obs)
                start_obs["tick"] = int(self._battle_start_tick)
            resp = self._request({
                "op": "start", "episode": self._episode_dict(team),
                "observation": start_obs,
                "initial_elixir": {str(k): float(v) for k, v in self._initial_elixir.items()},
            })
            if resp and resp.get("ok"):
                self._started = True
                if not self._replay_pending:
                    self._pending_events = []
                self.stats["episodes_started"] += 1
            else:
                self.stats["start_failures"] += 1
                self._log_once(f"start failed: {resp}")
                return None

        tick = int(frame.tick)
        if tick < self._next_act_tick:
            if tick >= self._next_observe_tick:
                resp = self._request({"op": "observe", "observation": obs})
                if resp and resp.get("ok"):
                    self._pending_events = []
                    self._replay_pending = False
                elif resp is not None:
                    self._started = False
                self._next_observe_tick = tick + DECISION_TICKS
            return None

        if self._regulation_decided(frame):
            self.stats["regulation_suppressed"] += 1
            return None
        resp = self._request({"op": "act", "observation": obs})
        self._next_act_tick = tick + DECISION_TICKS
        if not resp or not resp.get("ok"):
            self.stats["act_failures"] += 1
            self._log_once(f"act failed: {resp}")
            self._started = False  # server discarded the episode; restart next step
            return None
        self._pending_events = []
        self._replay_pending = False
        self.stats["acts"] += 1
        actions = resp.get("actions") or []
        debug = resp.get("debug") or {}
        n_legal = int(debug.get("n_legal_candidates", 0) or 0)
        if "gate" in debug:
            gate_wait = int(debug["gate"]) == 0  # GATE_WAIT == 0
        else:  # older debug servers: WAIT decodes to no actions
            gate_wait = not actions
        # The enhanced server also returns ``forced_actions``: the model's own
        # argmax legal candidate + tile under a forced ACT gate.  Both timing
        # overrides below replay that action; neither substitutes a policy.
        forced = list(debug.get("forced_actions") or resp.get("forced_actions") or [])

        # Bridge pressure first: a fresh threat at the river must not wait for
        # the policy's ~60-tick natural cadence.  Consume the armed threats
        # even when no legal forced action exists, so we never spin every act.
        if (self.bridge_defense_ticks > 0
                and self._bridge_guard.should_force(
                    tick=tick, gate_wait=gate_wait,
                    last_play_tick=self._last_play_tick)):
            self._bridge_guard.mark_fired(tick=tick)
            _forced_bd = self._apply_counter_efficiency(frame, team, forced, debug, source="bridge_defense")
            override = self._actions_to_play(frame, team, _forced_bd) if _forced_bd else None
            if override is not None:
                self.stats["bridge_defense_forced"] += 1
                self._note_recent_def(override)
                return override

        if self.anti_leak_ticks > 0:
            # Keep per-frame tracking aware of candidate availability; the
            # server reports it on every act (with gate_bias/sample or the
            # anti-leak guard enabled the enhanced debug server is in use).
            self._anti_leak_guard.set_n_legal(n_legal)
            if self._anti_leak_guard.should_force(gate_wait=gate_wait):
                _forced_al = self._apply_counter_efficiency(frame, team, forced, debug, source="anti_leak")
                override = self._actions_to_play(frame, team, _forced_al) if _forced_al else None
                if override is not None:
                    self.stats["anti_leak_forced"] += 1
                    return override
        return self._actions_to_play(
            frame, team,
            self._apply_counter_efficiency(frame, team, actions, debug, source="act"))

    def _log_once(self, msg: str) -> None:
        self._error_log_count += 1
        if self._error_log_count <= 5:
            print(f"firstlight[{self.spec}]: {msg}", file=sys.stderr, flush=True)

    def _building_blocked(self, frame: Any, fl_id: int, gx: int, gy: int) -> bool:
        """True if a *structure* (building/tower) footprint overlaps the tile.

        Live evidence (t1 sessions): Cannon deploys fine with troops inside
        its footprint, so troops never block; structure overlap is the
        remaining client-refusal candidate (sim masks already exclude it,
        but frame/mask races at deploy delay can reintroduce it).
        """
        w, h = self.footprints.get(int(fl_id), (3, 3, 0.0, 0.0))[:2]
        cx, cy = gx + 0.5, gy + 0.5
        for u in frame.units:
            if u.kind not in (1, 2, 3):
                continue
            if u.hp is not None and int(u.hp) <= 0:
                continue
            if u.kind == 2:
                uw, uh = 4, 4
            elif u.kind == 3:
                uw, uh = 3, 3
            else:
                fl_u, _gid, _ev, _d = self._entity_resolution(u)
                uw, uh = self.footprints.get(int(fl_u), (3, 3, 0.0, 0.0))[:2] if fl_u else (3, 3)
            if abs(int(u.x) / 1000.0 - cx) < (w + uw) / 2 and abs(int(u.y) / 1000.0 - cy) < (h + uh) / 2:
                return True
        return False

    def _adjust_building_tile(self, frame: Any, slot: int, fl_id: int, gx: int, gy: int) -> tuple[int, int] | None:
        spec = self.specs.get(int(fl_id)) or {}
        if spec.get("kind") != "building":
            return (gx, gy)
        if not self._building_blocked(frame, int(fl_id), gx, gy):
            return (gx, gy)
        plane = (self._last_mask_entries.get(str(slot)) or {}).get("row_major") or []
        for ring in range(1, 5):
            for dy in range(-ring, ring + 1):
                for dx in range(-ring, ring + 1):
                    if max(abs(dx), abs(dy)) != ring:
                        continue
                    nx, ny = gx + dx, gy + dy
                    if not (0 <= nx < 18 and 0 <= ny < 32):
                        continue
                    if plane and plane[ny][nx] and not self._building_blocked(frame, int(fl_id), nx, ny):
                        self.stats["building_tile_nudged"] += 1
                        return (nx, ny)
        self.stats["building_blocked_dropped"] += 1
        return None

    def _pop_queued(self, frame: Any, team: int) -> Play | None:
        if self._regulation_decided(frame):
            self._queued = []
            self.stats["regulation_suppressed"] += 1
            return None
        hand = list(frame.players[team].hand)
        # Sprint-2 #2: queued second actions re-check elixir against the
        # CURRENT frame minus already-pending reservations.  The model
        # decided both actions on an older frame; without this re-check a
        # queued Fireball/Hog can be sent below its cost (refusal).
        raw_elixir = float(frame.players[team].elixir_milli) / 1000.0
        reserved = 0.0
        for pend in self._pending:
            _spec = self.specs.get(int(pend.card_id)) or {}
            if _spec.get("cost") is not None:
                reserved += float(_spec["cost"])
        while self._queued:
            item = self._queued.pop(0)
            slot = int(item["hand_slot"])
            if slot < len(hand) and hand[slot] == item["card_name"]:
                if any(p.slot == slot for p in self._pending):
                    continue
                _spec = self.specs.get(int(item["card_id"])) or {}
                _cost = float(_spec["cost"]) if _spec.get("cost") is not None else 0.0
                if raw_elixir - reserved < _cost - 1e-6:
                    self.stats["queued_elixir_dropped"] += 1
                    continue
                adj = self._adjust_building_tile(frame, slot, int(item["card_id"]), *item["grid"])
                if adj is None:
                    continue
                item["grid"] = adj
                return self._make_play(frame, team, slot, item)
        return None

    def _make_play(self, frame: Any, team: int, slot: int, item: dict[str, Any]) -> Play:
        grid = (int(item["grid"][0]), int(item["grid"][1]))
        x = max(0, min(17999, grid[0] * 1000 + 500))
        y = max(0, min(31999, grid[1] * 1000 + 500))
        fl = int(item["card_id"])
        self._pending.append(_Pending(
            slot=slot, card_id=fl, card_name=str(item["card_name"]),
            tick=int(frame.tick), grid=grid,
        ))
        self._last_play_tick = int(frame.tick)
        return Play(slot, str(item["card_name"]), x, y, int(frame.tick))

    # Task 19.1: minimum-sufficient counter suppression guard.  DEFAULT OFF
    # and only ever suppresses a redundant bridge-defense stack fired within
    # RECENT_DEFENSE_WINDOW_TICKS of a >=3-elixir defensive play of the same
    # card (hog26.counter_efficiency constants).  It never substitutes a card
    # or tile, never touches activate_ability, and passes every other action
    # through unchanged — no rules-engine over the policy.
    def _apply_counter_efficiency(self, frame: Any, team: int, actions: list[dict[str, Any]],
                                  debug: dict[str, Any] | None = None,
                                  source: str = "act") -> list[dict[str, Any]]:
        if not getattr(self, "counter_efficiency", False) or not actions:
            return actions
        if any(str(a.get("kind")) == "activate_ability" for a in actions if isinstance(a, dict)):
            return actions
        if source != "bridge_defense":
            return actions
        recent_tick = getattr(self, "_recent_def_tick", None)
        recent_card = getattr(self, "_recent_def_card", None)
        recent_cost = float(getattr(self, "_recent_def_cost", 0.0) or 0.0)
        if recent_tick is None or not recent_card or recent_cost < 3.0:
            return actions
        tick = int(getattr(frame, "tick", 0) or 0)
        if not (0 <= tick - int(recent_tick) < 50):
            return actions
        # Card the model wants to stack: trust the live hand slot, as
        # _actions_to_play does.
        hand: list[str] = []
        try:
            hand = [str(c) for c in frame.players[team].hand]  # type: ignore[index]
        except Exception:
            hand = []
        for act in actions:
            if not isinstance(act, dict) or str(act.get("kind")) != "play_card":
                continue
            slot = act.get("hand_slot")
            card = hand[int(slot)] if slot is not None and 0 <= int(slot) < len(hand) else None
            if card is not None and str(card) == str(recent_card):
                try:
                    self.stats["bridge_defense_suppressed_recent"] += 1
                except Exception:
                    pass
                return []
            break
        return actions

    def _note_recent_def(self, play: Any) -> None:
        """Record a defensive play for the counter-efficiency suppression window."""
        try:
            card = str(play.card)
            cost = 0.0
            for spec in (getattr(self, "specs", {}) or {}).values():
                if str(spec.get("name") or "").replace(" ", "") == card.replace(" ", ""):
                    cost = float(spec.get("cost") or 0.0)
                    break
            self._recent_def_card = card
            self._recent_def_cost = cost
            self._recent_def_tick = int(play.tick)
        except Exception:
            pass

    def _actions_to_play(self, frame: Any, team: int, actions: list[dict[str, Any]]) -> Play | None:
        from royaleviser.model import Names

        live = Names.live()
        hand = list(frame.players[team].hand)
        made: Play | None = None
        for act in actions:
            kind = str(act.get("kind"))
            if kind == "activate_ability":
                # Opt-in Hero abilities: expose the native emission to the
                # async ADB tapper instead of only counting it as dropped.
                if self.enable_hero_abilities:
                    self.ability_emits.append({
                        "tick": int(frame.tick),
                        "ability_id": str(act.get("ability_id") or ""),
                        "action": dict(act),
                    })
                    if "Musketeer" in str(act.get("ability_id") or "") or self._hero_mode() == "on":
                        self._hero_ability_last_tick = int(frame.tick)
                self.stats["dropped_ability"] += 1
                continue
            if kind != "play_card":
                continue
            slot = act.get("hand_slot")
            grid = act.get("target_grid")
            if slot is None or grid is None:
                self.stats["bad_action"] += 1
                continue
            slot = int(slot)
            gx, gy = int(grid[0]), int(grid[1])
            if not (0 <= slot < 4 and 0 <= gx < 18 and 0 <= gy < 32):
                self.stats["bad_action"] += 1
                continue
            if act.get("target_kind") not in (None, "grid", "area_center", "direction"):
                self.stats["dropped_target_action"] += 1
                continue
            fl_id = act.get("card_id")
            card_name = live.name_of(int(fl_id)) if fl_id else (hand[slot] if slot < len(hand) else "")
            if slot < len(hand) and card_name and hand[slot] != card_name:
                # Trust the live hand slot over the decoded id on any drift.
                card_name = hand[slot]
                fl_id = self._fl_card_id(card_name)
            if not card_name or fl_id is None:
                self.stats["bad_action"] += 1
                continue
            _spec_cost = (self.specs.get(int(fl_id)) or {}).get("cost")
            _cost = float(_spec_cost) if _spec_cost is not None else 0.0
            _reserved = sum(
                float((self.specs.get(int(p.card_id)) or {}).get("cost") or 0.0)
                for p in self._pending
            )
            _raw_elixir = float(frame.players[team].elixir_milli) / 1000.0
            if _cost > _raw_elixir - _reserved + 1e-6:
                self.stats["elixir_sanity_dropped"] += 1
                continue
            adj = self._adjust_building_tile(frame, slot, int(fl_id), gx, gy)
            if adj is None:
                continue
            item = {"hand_slot": slot, "grid": adj, "card_id": int(fl_id), "card_name": card_name}
            if made is None:
                made = self._make_play(frame, team, slot, item)
                self.stats["plays"] += 1
            else:
                self._queued.append(item)
        return made


# --------------------------------------------------------------------------
# Offline check + session inspection CLI

def _check_spec(spec: str, *, anti_leak_ticks: int = 0) -> int:
    from royaleviser.model import Unit
    from hog26.live_bot_dryrun import synthetic_frame

    bridge = FirstLightBridge(spec, team=0, anti_leak_ticks=anti_leak_ticks)
    try:
        hand_cycle = ["HogRider", "Fireball", "Musketeer", "Skeletons", "IceSpirits", "Log", "Cannon", "IceGolemite"]
        plays: list[Play] = []
        latencies: list[float] = []
        errors0 = int(bridge.stats.get("step_exceptions", 0))

        def unit(uid, team, kind, name, x, y, hp=1000, max_hp=1000, card_id=-1, deploy=0):
            return Unit(uid=uid, team=team, kind=kind, name=name, x=x, y=y, hp=hp, max_hp=max_hp,
                        radius=500, flying=False, deploy_ticks=deploy, stun_ticks=0, target=None,
                        path=[], direction=None, state=None,
                        extra={"card_id": card_id} if card_id >= 0 else {})

        for i, tick in enumerate(range(0, 600, 5)):
            frame = synthetic_frame(team=0, tick=tick)
            start = i % len(hand_cycle)
            frame.players[0].hand = [hand_cycle[(start + k) % len(hand_cycle)] for k in range(4)]
            frame.players[0].elixir_milli = 10000
            frame.players[1].elixir_milli = 8000
            units = [
                unit("hog1", 0, 0, "HogRider", 9000, 17000, card_id=26000021),
                unit("musk1", 1, 0, "Musketeer", 8000, 20000, hp=282, max_hp=282, card_id=26000014),
                unit("cannon1", 0, 1, "Cannon", 9000, 9000, hp=500, max_hp=500, card_id=27000000),
                unit("skel1", 1, 0, "Skeleton", 6000, 16000, hp=70, max_hp=70, card_id=26000010),
            ]
            if tick >= 200:
                units.append(unit("enemyhog", 1, 0, "HogRider", 10000, 15000, card_id=26000021, deploy=20))
            if tick >= 250:  # Goblin Barrel spawn: must resolve (Goblins/Goblin_Stab), never drop
                units.append(unit("barrelg1", 1, 0, "BarrelGoblin", 7000, 19000, hp=323, max_hp=323, card_id=28000004, deploy=15))
                units.append(unit("barrelg2", 1, 0, "BarrelGoblin", 7600, 19300, hp=323, max_hp=323, card_id=28000004, deploy=15))
            if tick >= 300:  # unknown future entity: archetype fallback, never crash/drop
                units.append(unit("mystery", 1, 0, "MysteryCard", 5000, 18000, card_id=99999999))
            frame.units = units
            t0 = time.perf_counter()
            play = bridge.step(frame)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if tick >= FIRST_DECISION_TICK:
                latencies.append(dt_ms)
            if play is not None:
                plays.append(play)
                bridge.sent(True)
        bridge.close()
        lat_sorted = sorted(latencies)
        p50 = lat_sorted[len(lat_sorted) // 2] if lat_sorted else float("inf")
        legal = all(0 <= p.x < 18000 and 0 <= p.y < 32000 and 0 <= p.hand_slot < 4 for p in plays)
        dist = Counter(p.card for p in plays)
        errors = int(bridge.stats.get("step_exceptions", 0)) - errors0
        print(f"firstlight check {spec}: plays={len(plays)} distinct={len(dist)} {dict(dist)} "
              f"p50={p50:.1f}ms max={lat_sorted[-1] if lat_sorted else 0:.1f}ms legal={legal} "
              f"exceptions={errors} dropped_entities={len(bridge._dropped_uids)} ball={bridge._dropped_names} "
              f"stats={dict(bridge.stats)}")
        ok = bool(plays) and legal and p50 < 100.0 and errors == 0 and len(bridge._dropped_uids) == 0
        if len(dist) < 2:
            print("  WARNING: degenerate card distribution on the synthetic board")
        return 0 if ok else 1
    except Exception:
        traceback.print_exc()
        try:
            bridge.close()
        except Exception:
            pass
        return 1


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="firstlight_bridge", description=__doc__)
    parser.add_argument("--inspect-session", help="summarize a --record-session JSONL log")
    parser.add_argument("--check", action="store_true", help="offline synthetic check for --bot spec")
    parser.add_argument("--bot", default="firstlight:specialist2")
    parser.add_argument("--anti-leak-ticks", type=int, default=40,
                        help="consecutive full-elixir frames before overriding a WAIT gate (0 disables)")
    args = parser.parse_args(argv)
    if args.inspect_session:
        print(json.dumps(inspect_session(args.inspect_session), indent=2, default=str))
        return 0
    if args.check:
        spec = args.bot.split(":", 1)[1] if args.bot.startswith("firstlight:") else args.bot
        return _check_spec(spec, anti_leak_ticks=int(args.anti_leak_ticks))
    parser.error("pass --check or --inspect-session")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
