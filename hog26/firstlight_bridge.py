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
  (GameLink has no ability-press op yet);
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
import math
import os
import subprocess
import sys
import time
import traceback
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
MAIN_TREE = ROOT / "refs" / "FirstLight_CR"
YES_TREE = ROOT / "refs" / "FirstLight_CR_yes_delay"
FIRST_DECISION_TICK = 90
DECISION_TICKS = 5
# Sprint-2 (t2 audit): hand-change lag after a made play is a median of
# exactly 40 ticks in fl_everlight_t2_live.jsonl (p99 = 41).  The old flat
# 60-tick timeout could false-timeout a made play whose hand update was
# delayed by a stall, freeing the slot for a doomed re-send (a refusal
# source).  Confirmed plays (play_result ok) get 100 ticks; unconfirmed
# (lost play_result) keep a shorter 70-tick lock.
PENDING_TIMEOUT_TICKS = 70
PENDING_TIMEOUT_CONFIRMED_TICKS = 100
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
    "Recruit_Chess": "RoyalRecruit",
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
    "FirespiritHut": "GoblinHut_Rework",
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
    "Neutral_RageBarbarians": "RageBarbarians",
    "Event_VoodooHog": "HogRider",
    "ElixirCollectorNeutral": "ElixirCollector",
    "DarkElixirCollector": "ElixirCollector",
    "Mortar_Unowned": "Mortar",
    "BushGoblin": "Goblin",
    "MegaMonk": "Monk",
    "MinionGiant": "Balloon",
    "PrinceBuff": "Prince",
    "TriWizard": "Wizard",
    "BarbarianLauncher": "Barbarian",
    "Neutral_RageBarbarians": "RageBarbarian",
    "CapturableSparky": "ZapMachine",
    "CapturableArcherQueen": "ArcherQueen",
    "ZapMachine_Unowned": "ZapMachine",
    "ZapMachine_Owned": "ZapMachine",
    "Mortar_Owned": "Mortar",
    "Tombstone_Skeleton": "Skeleton",
    "Tombstone_Skeleton_SK": "Skeleton",
    "SkeletonContainer": "Skeleton",
    "SkeletonContainerNew": "Skeleton",
    "ElixirBarrel": "Goblin_Stab",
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
    "RoyalDelivery": "Cannon",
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
def _normalize_live_variant(name: str | None) -> str | None:
    """Convert a live snake_case variant to FirstLight CamelCase form name.

    royalesim reports some live evolutions as ``electro_dragon_ev1`` while the
    FirstLight catalog and alias tables use ``ElectroDragon_EV1``. Normalising
    here keeps unseen Evo/Hero forms resolvable instead of falling back to a
    generic archetype.
    """
    if not name or "_" not in name:
        return None
    low = name.lower()
    suffix = ""
    for candidate in ("_ev1", "_ev2", "_hero", "_rework"):
        if low.endswith(candidate):
            low = low[: -len(candidate)]
            suffix = {"_ev1": "_EV1", "_ev2": "_EV2",
                      "_hero": "Hero", "_rework": ""}[candidate]
            break
    parts = [p for p in low.split("_") if p]
    if not parts:
        return None
    camel = "".join(p[:1].upper() + p[1:] for p in parts) + suffix
    return camel if camel and camel != name else None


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
# Live form -> FirstLight *card* overrides for the entity's card_id.  Only
# spell-spawn cases differ from the parent card in extra.card_id.
ENTITY_CARD_ALIASES: dict[str, str] = {
    "BarrelGoblin": "Goblins",
    "Fisherbarrel": "Goblins",
    # 2026-12-19 live audit: GoblinCurse spawnlings (card_id -1) and the
    # Hero Goblin dummy building (card_id 203000002) have no live card
    # name, so they previously fell through to the Knight last-resort.
    "GoblinCurseGoblin": "Goblins",
    "Goblin_dummy": "Goblins",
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
    # Live evolution names are snake_case/lowercase; FirstLight uses the
    # older CamelCase catalog names (Furnace == FirespiritHut).
    "electro_dragon_ev1": "ElectroDragon",
    "ElectroDragon_EV1": "ElectroDragon",
    "Furnace_EV1": "FirespiritHut",
    "furnace_ev1": "FirespiritHut",
    "Furnace": "FirespiritHut",
    "Furnace_rework": "FirespiritHut",
    # Hero variants seen in live ladder losses; map to their FirstLight base
    # card so the bot stops substituting a random archetype for them.
    "TombstoneHero_visual_dummy": "Tombstone",
    "TombstoneHero_broken_visual_dummy": "Tombstone",
    "TombstoneHero_Monster_Passive": "Tombstone",
    "TombstoneHero_Monster_Active": "Tombstone",
    "TombstoneHeroSkeleton": "Tombstone",
    "VoodooHog": "HogRider",
    "WizardHero_air": "Wizard",
    "BerserkerHero_BearForm": "Berserker",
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
    "MergeMaiden_Normal": "Witch",
    "MergeMaiden_Mounted": "BabyDragon",
    "MinionGiant": "Balloon",
    "BarbarianLauncher": "Barbarians",
    "GoblinPartyHut": "GoblinHut",
    "GoblinRocketSilo": "Rocket",
    "GlobalClone": "Clone",
    "GoblinPartyRocket": "Rocket",
    "WarmSpell": "Fireball",
    "GlobalLightning": "Lightning",
    "DarkWitch": "DarkWitch",
    "GoblinDemolisher": "GoblinDemolisher",
}
# Level-11 canonical tower HP (FirstLight tensorizer training scale;
# royalesim STAT_BASE_LEVEL provenance: princess 3052 / king 4824 at L11).
TOWER_L11_HP = {"king": 4824.0, "princess_left": 3052.0, "princess_right": 3052.0}
# Common-ladder ratio L11/L16 = 256/409 from royalesim rarities table.
HP_L11_OVER_L16 = 256.0 / 409.0
_l11_hp_table: dict[str, float] | None = None


def l11_hp_table() -> dict[str, float]:
    """Level-11 HP per unit/card/evo form from royalesim's 15.535 table.

    Stats are unified level-1 bases; L11 = floor(base * 256 / 100) on the
    Common object ladder (royalesim STAT_BASE_LEVEL).  Keyed by form name.
    """
    global _l11_hp_table
    if _l11_hp_table is not None:
        return _l11_hp_table
    table: dict[str, float] = {}
    try:
        import royalesim

        data = json.loads(royalesim.EMBEDDED_CARDS_JSON)
        for name, unit in (data.get("units") or {}).items():
            hp = unit.get("hitpoints")
            if hp:
                table[str(name)] = float(int(hp) * 256 // 100)
        for card in data.get("cards") or []:
            hp = card.get("hitpoints")
            if hp and card.get("name") not in table:
                table[str(card["name"])] = float(int(hp) * 256 // 100)
        for evo in data.get("evolutions") or []:
            hp = evo.get("hitpoints")
            if hp:
                table[str(evo["name"])] = float(int(hp) * 256 // 100)
                sc = evo.get("summon_character")
                if sc and sc not in table:
                    table[str(sc)] = float(int(hp) * 256 // 100)
    except Exception:
        table = {}
    _l11_hp_table = table
    return table

_catalog_cache: dict[str, dict[str, Any]] = {}


def resolve_checkpoint(spec: str) -> tuple[Path, Path]:
    """Return (tree_root, checkpoint_path) for an alias or a .pt path."""
    key = spec.strip()
    if key in ALIASES:
        tree, rel = ALIASES[key]
        return tree, tree / rel
    if key.startswith("firstlight:"):
        return resolve_checkpoint(key.split(":", 1)[1])
    path = Path(key).expanduser()
    if not path.is_absolute():
        path = (ROOT / path).resolve()
    text = str(path)
    tree = YES_TREE if ("FirstLight_CR_yes_delay" in text or "Everlight" in text) else MAIN_TREE
    return tree, path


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
abilities = {}
for aid, spec in sorted(b.ability_specs.items()):
    abilities[str(aid)] = {
        "source_card_id": int(spec.source_card_id) if spec.source_card_id is not None else None,
        "elixir_cost": float(spec.elixir_cost) if spec.elixir_cost is not None else None,
        "charges": int(spec.charges) if spec.charges is not None else None,
        "cast_time_ms": int(spec.cast_time_ms) if spec.cast_time_ms is not None else None,
    }
print(json.dumps({"forms": forms, "specs": specs, "versions": versions, "footprints": footprints, "projectiles": projectiles, "abilities": abilities}))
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

class FirstLightBridge:
    """RoyaleBot-Bridge-compatible driver around a FirstLight serve subprocess."""

    def __init__(self, spec: str, *, team: int | None = None, device: str = "cpu",
                 gate_bias: float | None = None, sample: bool | None = None) -> None:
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
        self.sample = bool(sample)
        self._enhanced_server = bool(self.gate_bias or self.sample)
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
        # GameLink has no ability-press op; play_live may install a tapper
        # that verifies and taps the calibrated on-screen ability button.
        self.ability_tapper = None
        # When the V4 policy never samples activate_ability (it assigns it
        # ~1e-3), a safe WAIT-tick fallback taps a ready hero ability while a
        # threat is in our half. Only active when a tapper is installed.
        self.auto_ability = True
        self._ability_candidates: list[dict[str, Any]] = []
        self._ability_auto_last_try = -999
        self.abilities: dict[str, dict[str, Any]] = dict(self.catalog.get("abilities") or {})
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

    def _request(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        if payload.get("op") == "act" and self._enhanced_server:
            payload = dict(payload)
            if self.gate_bias:
                payload["gate_bias"] = self.gate_bias
            if self.sample:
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
        self._ability_used_entities: set[int] = set()
        self._ability_candidates: list[dict[str, Any]] = []
        self._ability_auto_last_try = -999
        self._first_seen: dict[Any, int] = {}
        self._pending: list[_Pending] = []
        self._queued: list[dict[str, Any]] = []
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
        # Sprint-2 #1/#3: opponent projectile tracks + hand-change spell
        # synthesis state (per battle; _seen_sigs intentionally survives).
        self._proj_tracks: list[dict[str, Any]] = []
        self._proj_finished: list[dict[str, Any]] = []
        self._next_proj_id = 1
        self._prev_opp_hand: list[str] | None = None
        self._dropped_names: Counter = Counter()
        self._dropped_uids: set[Any] = set()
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

    def _fl_card_id(self, name: str | None) -> int | None:
        if not name or name == "?":
            return None
        from royaleviser.model import Names

        candidates = [name]
        alt = _normalize_live_variant(name)
        if alt and alt not in candidates:
            candidates.append(alt)
        # UC Phase-1 root cause: id_of() returns None (not an exception)
        # for runtime form names (MegaKnight_EV1, BalloonHero, Goblin, ...);
        # int(None) raised TypeError and the old code returned None here,
        # so _card_for_form was unreachable for exactly those units.
        for cand in candidates:
            cand = CARD_ALIASES.get(cand, cand)
            try:
                raw = Names.live().id_of(cand)
            except Exception:
                raw = None
            if raw is not None and int(raw) in self.specs:
                return int(raw)
        # Name may be a spawned form (e.g. BarrelGoblin): resolve via the
        # form->card reverse index / explicit form alias instead of dropping.
        for cand in candidates:
            cid = self._card_for_form(cand)
            if cid is not None:
                return cid
        return None

    def _card_for_form(self, form_name: str | None) -> int | None:
        if not form_name:
            return None
        target = ENTITY_CARD_ALIASES.get(form_name)
        if target:
            cid = self._fl_card_id_direct(target)
            if cid is not None:
                return cid
        owners = self._form_to_cards.get(form_name) or self._form_to_cards.get(
            FORM_ALIASES.get(form_name, "")
        )
        if owners:
            return owners[0]
        # UC Phase-1: programmatic Evo/Hero/subform stems (MegaKnight_EV1 ->
        # MegaKnight, BalloonHero_Bomb -> Balloon, Goblin -> Goblins, ...).
        for stem in _variant_stems(form_name):
            cid = self._fl_card_id_direct(stem)
            if cid is not None:
                return cid
            owners = self._form_to_cards.get(stem) or self._form_to_cards.get(
                FORM_ALIASES.get(stem, "")
            )
            if owners:
                return owners[0]
        return None

    def _fl_card_id_direct(self, name: str) -> int | None:
        from royaleviser.model import Names

        try:
            raw = Names.live().id_of(CARD_ALIASES.get(name, name))
        except Exception:
            raw = None
        if raw is None:
            return None
        cid = int(raw)
        return cid if cid in self.specs else None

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
        for cand in self._form_candidates(fl_id, unit_name, hero=hero, evo=evo):
            if cand in self.forms:
                return self.forms[cand]
        return None

    def _hp_scale(self, form_name: str | None, live_max_hp: float) -> float:
        """Scale live (L16-era) HP onto FirstLight's Level-11 absolute scale."""
        if not live_max_hp or live_max_hp <= 0:
            return HP_L11_OVER_L16
        key = (str(form_name or ""), round(float(live_max_hp)))
        hit = self._hp_scale_cache.get(key)
        if hit is not None:
            return hit
        table = l11_hp_table()
        ref = table.get(str(form_name or "")) or table.get(FORM_ALIASES.get(str(form_name or ""), ""))
        scale = (ref / float(live_max_hp)) if ref else HP_L11_OVER_L16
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

    def _form_tags_for(self, player: Any, deck: tuple[int, ...], equipped_evo: set[str] | None = None) -> tuple[int, ...]:
        from royaleviser.model import Names

        heroes = set(getattr(player, "heroes", []) or [])
        evo_names = set(equipped_evo or ())
        for row in getattr(player, "evo", []) or []:
            try:
                evo_names.add(str(row[0]))
            except Exception:
                pass
        live = Names.live()
        tags = []
        evo_count = 0
        for cid in deck:
            name = live.name_of(int(cid))
            mask = 0
            spec = self.specs.get(int(cid)) or {}
            if name in heroes:
                mask |= 2
            # Bit 1 = equipped evolution for this episode (contract: at
            # most 2 evolved + hero/evo total <= 3 per deck).  Frame evo
            # rows are empty live; callers pass known equipped evos.
            if name in evo_names and spec.get("evo_form") and evo_count < 2:
                mask |= 1
                evo_count += 1
            tags.append(mask)
        return tuple(tags)

    def _hand_form_code(self, player: Any, card_name: str) -> int:
        if card_name in (getattr(player, "heroes", []) or []):
            return 2
        # Frame-reported evo state wins when Null's actually populates it.
        try:
            from royaleviser.model import hand_evolved

            idx = list(player.hand).index(card_name)
            if any(row for row in (getattr(player, "evo", []) or [])):
                return 1 if hand_evolved(player)[idx] == 1 else 0
        except Exception:
            pass
        # Live 16.635 reports evo=[[], []]: evolve counts ourselves.  FL's
        # tracker semantics: after `cycle_required` (2) plays the next play
        # is evolved, then the cycle restarts (plays 3, 6, 9, ... evolved).
        fl = self._fl_card_id(card_name)
        spec = self.specs.get(fl) if fl else None
        if spec and spec.get("evo_form"):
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
                # aim-pos is a 1-tick velocity hint; blend when dt is tiny
                if dt <= 2:
                    vx = 0.5 * (vx + float(p.aim_x - p.x))
                    vy = 0.5 * (vy + float(p.aim_y - p.y))
                matched.update(x=float(p.x), y=float(p.y), vx=vx, vy=vy,
                               tick=tick, missed=0)
            else:
                tid = self._next_proj_id
                self._next_proj_id += 1
                self._proj_tracks.append({
                    "tid": tid, "entity_id": self._entity_id(f"proj:{tid}"),
                    "team": int(p.team), "x": float(p.x), "y": float(p.y),
                    "vx": float(p.aim_x - p.x), "vy": float(p.aim_y - p.y),
                    "first_tick": tick, "tick": tick, "missed": 0,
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
            # match a fresh opponent projectile track started around now
            best_tr, best_age = None, None
            for tr in list(self._proj_tracks) + list(self._proj_finished):
                if tr["card"] is not None:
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
            _tags: list[tuple[int, ...]] = [(), ()]
            _tags[team] = self._form_tags_for(frame.players[team], self._decks[team],
                                              equipped_evo={"Cannon", "Skeletons"})
            _tags[1 - team] = self._form_tags_for(frame.players[1 - team], self._decks[1 - team])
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

    def _build_observation(self, frame: Any, team: int) -> dict[str, Any]:
        from royaleviser.model import status_bits

        self._ability_candidates = []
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
        for slot in bad_hand_slots:  # substituted slots are placeholders, never playable
            if 0 <= slot < 4:
                hand_slots[slot] = False

        def player_dict(owner: int) -> dict[str, Any]:
            p = frame.players[owner]
            base: dict[str, Any] = {
                "owner": owner,
                "crowns": int(p.crowns),
                "tower_ids": [TOWER_ENTITY_ID[(owner, k)] for k in ("king", "princess_left", "princess_right")],
                "revealed_cards": [],
                "evolution_state": {},
                "ability_state": {},
            }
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
        ability_sources: list[int] = []
        ability_runtime_states: list[dict[str, Any]] = []
        for u in frame.units:
            if u.kind in (2, 3):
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
            # Live status_flags are absent, so hero bits are always 0; the
            # frame still names hero forms explicitly (MusketeerHero, ...).
            hero = bool(bits & 16) or ("Hero" in str(getattr(u, "name", "") or ""))
            evo = bool(bits & 8)
            if not evo and not hero:
                # Evo-by-cycle inference (frame evo bit empty live): plays
                # 3, 6, 9, ... of an evolution card are evolved.
                _spec = self.specs.get(fl) or {}
                if _spec.get("evo_form"):
                    _counts = self._own_play_counts if int(u.team) == team else self._opp_play_counts
                    _n = int(_counts.get(str(_spec.get("name")), 0))
                    if _n >= 3 and _n % 3 == 0:
                        evo_gid = self._global_id(fl, str(u.name) if u.name else None, hero=False, evo=True)
                        if evo_gid is not None:
                            gid = evo_gid
                            evo = True
            kind_str = "hero" if hero else ("building" if u.kind == 1 else "troop")
            first = self._first_seen.get(u.uid, int(frame.tick))
            age_ms = max(0, (int(frame.tick) - int(first)) * 50)
            deploy_ticks = int(getattr(u, "deploy_ticks", 0) or 0)
            batch = self._first_seen.get(u.uid, int(frame.tick))
            _scale = self._hp_scale(str(u.name) if u.name else None, float(u.max_hp or 0))
            if _bottle:  # e.g. RageBarbarianBottle: hp=-1 sentinel upstream
                _nominal = l11_hp_table().get(str(u.name), 600.0)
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
            # Live frames carry no player.abilities/ability_cooldowns; expose
            # the hero ability contract from the live hero entity so the V4
            # decoder can consider activate_ability at all.  One charge per
            # deployed hero (catalog MaxCharges=1, e.g. Musketeer 3 elixir).
            if int(u.team) == team and kind_str == "hero" and (_hp_val is None or _hp_val > 0):
                _spec_a = self.specs.get(int(fl)) or {}
                _aids = list(_spec_a.get("ability_ids") or [])
                if _aids:
                    _aid = str(_aids[0])
                    _aspec = self.abilities.get(_aid) or {}
                    _cost = float(_aspec.get("elixir_cost") if _aspec.get("elixir_cost") is not None else 0.0)
                    _charges = int(_aspec.get("charges") if _aspec.get("charges") is not None else 1)
                    _eid = int(ent["entity_id"])
                    _used = _eid in self._ability_used_entities
                    _afford = float(own.elixir_milli) / 1000.0 >= _cost - 1e-6
                    _avail = (not _used) and deploy_ticks <= 0 and _afford
                    ability_runtime_states.append({
                        "version": "ability-runtime-state.v1",
                        "ability_id": _aid,
                        "source_entity": _eid,
                        "phase": "ready" if _avail else ("cooldown" if _used else "unavailable"),
                        "elixir_cost": _cost,
                        "cooldown_ms": None,
                        "remaining_cooldown_ms": 0 if _avail else None,
                        "charges": 0 if _used else _charges,
                        "available": bool(_avail),
                        "attributes": {
                            "source_card_id": int(fl),
                            "controller_slot": len(ability_runtime_states),
                        },
                    })
                    if _avail:
                        ability_sources.append(_eid)
                        self._ability_candidates.append({
                            "source_entity": _eid,
                            "ability_id": _aid,
                            "elixir_cost": _cost,
                        })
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
                "expected_execution_tick": pend.tick + 20,
                "status": "queued",
            })

        obs: dict[str, Any] = {
            "version": self.versions.get("observation", "observation.v1"),
            "tier": "fair",
            "owner": team,
            "tick": int(frame.tick),
            # Native BattleEnv time: remaining_ms counts down from tick 6000.
            # Omitting it made the tensorizer scalar constant 300000 (match
            # always at its start), which froze the policy into WAIT-until-10.
            "time": {
                "elapsed_ms": int(frame.tick) * 50,
                "remaining_ms": max(0, (6000 - int(frame.tick)) * 50),
                "tick_ms": 50,
                "elixir_multiplier": 1.0 if int(frame.tick) < 2400 else (2.0 if int(frame.tick) < 4800 else 28000.0 / 9300.0),
            },
            "phase": "overtime" if getattr(frame, "overtime", False) else "regulation",
            "players": [player_dict(0), player_dict(1)],
            "towers": self._tower_rows(frame, team),
            "entities": entities,
            "events": list(self._pending_events),
            "action_mask": {
                "kinds": {"wait": True, "play_card": any(hand_slots)},
                "hand_slots": hand_slots,
                "placement_masks": entries,
                "ability_sources": [],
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
        if ability_runtime_states:
            obs["players"][team]["ability_runtime_states"] = ability_runtime_states
            obs["players"][team]["runtime_provenance"] = {
                "version": "semantic-provenance.v1",
                "field_evidence": {
                    "ability_runtime_states": "native_derived",
                    "evolution_runtime_states": "unknown",
                },
                "source_fields": {"ability_runtime_states": ["frame.units"]},
                "observed_tick": int(frame.tick),
            }
        if ability_sources:
            obs["action_mask"]["ability_sources"] = ability_sources
            self.stats["ability_sources_offered"] = int(self.stats.get("ability_sources_offered", 0)) + len(ability_sources)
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
        _opp_evo = {str(n) for n, c in self._opp_play_counts.items() if int(c) >= 2}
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

    def step(self, frame: Any) -> Play | None:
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
                      f"stats={diff}", flush=True)
            return None
        if self.team is None:
            try:
                from royalebot.bridge import Bridge

                self.team = Bridge.detect_team(frame)
            except Exception:
                return None
        team = int(self.team)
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
        play = self._actions_to_play(frame, team, actions)
        if (
            self.ability_tapper is not None
            and self.auto_ability
            and not any(str(a.get("kind")) == "activate_ability" for a in actions)
            and not any(str(a.get("kind")) == "play_card" for a in actions)
        ):
            self._maybe_auto_ability(frame, team)
        return play

    def _ability_threat(self, frame: Any, team: int) -> bool:
        """True when a live opponent unit is in our half or near our towers."""
        own_towers = [(float(u.x), float(u.y)) for u in frame.units
                      if int(u.team) == team and u.kind in (2, 3)]
        if not own_towers:
            return True
        # Team 0 towers sit at y < 16000 (top half); team 1 at y > 16000.
        own_top = (sum(y for _, y in own_towers) / len(own_towers)) < 16000
        for u in frame.units:
            if int(u.team) == team or u.kind in (2, 3):
                continue
            if u.hp is not None and int(u.hp) <= 0:
                continue
            y = float(u.y)
            if (y < 16000) if own_top else (y > 16000):
                return True
            if any(math.hypot(float(u.x) - tx, y - ty) <= 7500.0 for tx, ty in own_towers):
                return True
        return False

    def _maybe_auto_ability(self, frame: Any, team: int) -> None:
        if not self._ability_candidates:
            return
        tick = int(frame.tick)
        if tick - self._ability_auto_last_try < 20:
            return
        if not self._ability_threat(frame, team):
            return
        self._ability_auto_last_try = tick
        cand = self._ability_candidates[0]
        act = {
            "kind": "activate_ability",
            "ability_id": cand["ability_id"],
            "source_entity": int(cand["source_entity"]),
        }
        if self.ability_tapper is not None and self.ability_tapper(act):
            self._ability_used_entities.add(int(cand["source_entity"]))
            self._ability_candidates = []
            self.stats["ability_auto_taps"] = int(self.stats.get("ability_auto_taps", 0)) + 1
        else:
            self.stats["ability_auto_failed"] = int(self.stats.get("ability_auto_failed", 0)) + 1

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
        return Play(slot, str(item["card_name"]), x, y, int(frame.tick))

    def _actions_to_play(self, frame: Any, team: int, actions: list[dict[str, Any]]) -> Play | None:
        from royaleviser.model import Names

        live = Names.live()
        hand = list(frame.players[team].hand)
        made: Play | None = None
        for act in actions:
            kind = str(act.get("kind"))
            if kind == "activate_ability":
                self.stats["ability_emitted"] = int(self.stats.get("ability_emitted", 0)) + 1
                sid = act.get("source_entity")
                if sid is not None:
                    try:
                        self._ability_used_entities.add(int(sid))
                    except Exception:
                        pass
                if self.ability_tapper is not None and self.ability_tapper(act):
                    self.stats["ability_taps"] = int(self.stats.get("ability_taps", 0)) + 1
                else:
                    self.stats["dropped_ability"] = int(self.stats.get("dropped_ability", 0)) + 1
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

def _check_spec(spec: str) -> int:
    from royaleviser.model import Unit
    from hog26.live_bot_dryrun import synthetic_frame

    bridge = FirstLightBridge(spec, team=0)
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
    args = parser.parse_args(argv)
    if args.inspect_session:
        print(json.dumps(inspect_session(args.inspect_session), indent=2, default=str))
        return 0
    if args.check:
        spec = args.bot.split(":", 1)[1] if args.bot.startswith("firstlight:") else args.bot
        return _check_spec(spec)
    parser.error("pass --check or --inspect-session")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
