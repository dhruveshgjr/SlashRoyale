"""Sim-to-real fidelity invariants (CPU-only, no live play/GPU).

Checked against fixed observed-opponent lists (derived from the 180-game
card-coverage audit) plus royalesim's embedded 16.635 card data and the
FirstLight bridge tables.  Never depends on ignored artifacts being present:
the cached coverage report is only used for an extra end-to-end assertion
when it exists.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_AUDIT_PATH = ROOT / "scripts" / "audit_sim_fidelity.py"
_spec = importlib.util.spec_from_file_location("audit_sim_fidelity", _AUDIT_PATH)
assert _spec is not None and _spec.loader is not None
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)

# Observed opponent cards / forms from the 180-game r5/r3 coverage scan.
OBSERVED_CARDS = frozenset({
    "AngryBarbarians", "Archer", "ArcherQueen", "Arrows", "Assassin", "AxeMan", "BabyDragon",
    "Balloon", "BarbLog", "BarbarianHut", "Barbarians", "Bats", "BattleHealer", "BattleRam",
    "Berserker", "BlowdartGoblin", "BombTower", "Bomber", "BossBandit", "Bowler", "Cannon",
    "Clone", "DarkMagic", "DarkPrince", "DarkWitch", "DartBarrell", "Earthquake", "ElectroDragon",
    "ElectroGiant", "ElectroSpirit", "ElectroWizard", "EliteArcher", "Elixir Collector",
    "ElixirGolem", "FireSpirits", "Fireball", "Firecracker", "FirespiritHut", "Fisherman",
    "Freeze", "Ghost", "Giant", "GiantBuffer", "GiantSkeleton", "GoblinBarrel", "GoblinCage",
    "GoblinCurse", "GoblinDemolisher", "GoblinDrill", "GoblinGang", "GoblinGiant", "GoblinHut",
    "Goblins", "Goblinstein", "GoldenKnight", "Golem", "Graveyard", "Heal", "HogRider", "Hunter",
    "IceGolemite", "IceSpirits", "IceWizard", "InfernoDragon", "InfernoTower", "Knight",
    "LavaHound", "Lightning", "LittlePrince", "Log", "MegaKnight", "MegaMinion", "MergeMaiden",
    "MightyMiner", "Miner", "MiniPekka", "MiniSparkys", "MinionGiant", "MinionHorde", "Minions",
    "Mirror", "Monk", "Mortar", "MovingCannon", "Musketeer", "Pekka", "Phoenix", "Poison",
    "Prince", "Princess", "Rage", "RageBarbarian", "RamRider", "Rascals", "Rocket", "Ronin",
    "RoyalDelivery", "RoyalGiant", "RoyalHogs", "RoyalRecruits", "SkeletonArmy", "SkeletonBalloon",
    "SkeletonDragons", "SkeletonKing", "SkeletonWarriors", "Skeletons", "Snowball", "SpearGoblins",
    "SuspiciousBush", "Tesla", "ThreeMusketeers", "Tombstone", "Tornado", "Valkyrie", "Vines",
    "Wallbreakers", "Witch", "WitchMother", "Wizard", "Xbow", "Zap", "ZapMachine",
})

OBSERVED_HERO_FORMS = frozenset({
    "BalloonHero", "BalloonHero_Bomb", "BarbLogBarbarianHero", "BerserkerHero", "BowlerHero",
    "DarkPrinceHero", "DarkPrinceHero_Mount", "DarkPrinceHero_Walking", "ElectroWizardHero",
    "EliteArcherHero", "GiantHero", "GoblinHero", "GoblinHero_Flag_Building", "IceGolemiteHero",
    "IceWizardHero", "IceWizardHeroFloatingCube", "IceWizardHero_IceCube", "KnightHero",
    "MegaMinionHero", "MiniPekkaHero", "MusketeerHero", "Musketeer_hero_DummyBuilding",
    "TombstoneHero", "TombstoneHeroSkeleton", "TombstoneHero_Monster_Active",
    "TombstoneHero_Monster_Passive", "TombstoneHero_broken_visual_dummy",
    "TombstoneHero_visual_dummy", "ValkyrieHero", "WizardHero", "WizardHero_air",
})

OBSERVED_EVO_FORMS = frozenset({
    "AngryBarbarian_EV1", "AngryBarbarian_EV1_2", "Archer_EV1", "AxeMan_EV1", "BabyDragon_EV1",
    "Bat_EV1", "BattleRam_EV1", "Cannon_EV1", "ElectroGiant_EV1", "Firecracker_EV1", "Furnace_EV1",
    "Ghost_EV1", "Giant_EV1", "GoblinDrill_EV1", "GoblinDrill_EV1_Dig", "GoblinGiant_EV1",
    "Hunter_EV1", "IceSpirits_EV1", "InfernoDragon_EV1", "Knight_EV1", "MegaKnight_EV1",
    "MinionHorde_EV1", "Mortar_EV1", "Musketeer_EV1", "Pekka_EV1", "Princess_EV1",
    "RageBarbarian_EV1", "Recruit_EV1", "RoyalHog_EV1", "RoyalHog_EV1_Grounded",
    "SkeletonArmy_EV1_General", "SkeletonArmy_EV1_Soldier", "SkeletonArmy_EV1_Spectral",
    "SkeletonBalloon_EV1", "Skeleton_EV1", "Tesla_EV1", "Wallbreaker_EV1", "Witch_EV1",
    "Wizard_EV1", "electro_dragon_ev1",
})

# Live-client-only visual props with no royalesim 16.635 entry: filtered by
# the bridge's _is_visual_dummy (resolved as native FirstLight forms).
EXPECTED_LIVE_ONLY_VISUAL_DUMMIES = frozenset({
    "TombstoneHero_broken_visual_dummy",
    "TombstoneHero_visual_dummy",
})

# Explicit alias-table mappings actually observed (including entries present
# while the exact native form still wins exact-first in the bridge).
EXPECTED_OBSERVED_CARD_ALIASES = {"MinionGiant": "LavaHound"}
EXPECTED_OBSERVED_FORM_ALIASES = {
    "IceWizardHeroFloatingCube": "IceWizard",
    "IceWizardHero_IceCube": "Cannon",
    "ElectroWizardHero": "ElectroWizard",
    "ElectroGiant_EV1": "ElectroGiant",
    "Giant_EV1": "Giant",
    "TombstoneHeroSkeleton": "Skeleton",
    "TombstoneHero_Monster_Active": "Tombstone",
    "TombstoneHero_Monster_Passive": "Tombstone",
    "WizardHero_air": "Wizard",
    "Furnace_EV1": "FirespiritHut",
    "electro_dragon_ev1": "ElectroDragon",
}
EXPECTED_OBSERVED_VARIANT_STEMS = {"IceWizardHero": "IceWizard"}
EXPECTED_OBSERVED_ALIAS_RESOLVED_HERO_FORMS = frozenset({
    "IceWizardHeroFloatingCube",
    "IceWizardHero_IceCube",
    "ElectroWizardHero",
})
EXPECTED_OBSERVED_ALIAS_RESOLVED_EVO_FORMS = frozenset({
    "ElectroGiant_EV1",
    "Giant_EV1",
})


def _engine() -> dict:
    return audit.load_engine_data()


def _bridge() -> dict:
    return audit.load_bridge_tables()


def _mapped_hero_form_cards() -> dict[str, str]:
    hero_base_to_card, hero_subvariant_to_base, _ = audit.ACC.load_live_pool_tables()
    out: dict[str, str] = {}
    for form in sorted(OBSERVED_HERO_FORMS):
        _base, card = audit.ACC.hero_form_to_card(
            form, hero_subvariant_to_base, hero_base_to_card
        )
        out[form] = card
    return out


def test_observed_cards_and_forms_engine_presence() -> None:
    engine = _engine()
    assert len(OBSERVED_CARDS) == 122
    assert len(OBSERVED_HERO_FORMS) == 31
    assert len(OBSERVED_EVO_FORMS) == 40

    for card in sorted(OBSERVED_CARDS):
        pres = audit.engine_presence(engine, card, is_card=True)
        assert pres["present"], f"observed card {card!r} missing from engine 16.635/Names.live"

    absent: set[str] = set()
    for form in sorted(OBSERVED_HERO_FORMS | OBSERVED_EVO_FORMS):
        pres = audit.engine_presence(engine, form, is_card=False)
        if not pres["present"]:
            absent.add(form)
    assert absent <= EXPECTED_LIVE_ONLY_VISUAL_DUMMIES, (
        f"unexpected observed forms absent from engine data: {sorted(absent)}"
    )
    bridge = _bridge()
    for form in EXPECTED_LIVE_ONLY_VISUAL_DUMMIES:
        assert bridge["is_visual_dummy"](form), form


def test_all_observed_cards_and_forms_resolve_without_silent_gaps() -> None:
    engine = _engine()
    bridge = _bridge()
    engine_names = engine["name_universe"]
    embedded_cards = engine["embedded_cards"]
    unresolved: list[tuple[str, str]] = []

    for card in sorted(OBSERVED_CARDS):
        if card in embedded_cards:
            continue
        if card in bridge["card_aliases"]:
            target = bridge["card_aliases"][card]
            assert target in engine_names or target.replace(" ", "") in embedded_cards, (
                f"card alias target missing from engine data: {card} -> {target}"
            )
            continue
        unresolved.append(("card", card))

    for form in sorted(OBSERVED_HERO_FORMS | OBSERVED_EVO_FORMS):
        if form in engine_names:
            continue
        if bridge["is_visual_dummy"](form):
            continue
        if form in bridge["entity_card_aliases"]:
            target = bridge["entity_card_aliases"][form]
            assert target in engine_names, f"entity alias target missing: {form} -> {target}"
            continue
        if form in bridge["form_aliases"]:
            target = bridge["form_aliases"][form]
            assert target in engine_names or target.replace(" ", "") in embedded_cards, (
                f"form alias target missing from engine data: {form} -> {target}"
            )
            continue
        if any(stem in engine_names for stem in bridge["variant_stems"](form)):
            continue
        unresolved.append(("form", form))

    assert not unresolved, f"observed names with no engine/alias/variant resolution: {unresolved}"


def test_observed_alias_usage_is_explicit_and_current() -> None:
    engine = _engine()
    bridge = _bridge()
    engine_names = engine["name_universe"]

    # Explicit CARD_ALIASES used by observed deck cards.
    assert EXPECTED_OBSERVED_CARD_ALIASES
    for name, target in EXPECTED_OBSERVED_CARD_ALIASES.items():
        assert name in OBSERVED_CARDS
        assert bridge["card_aliases"][name] == target
        assert target in engine_names or target.replace(" ", "") in engine["embedded_cards"]

    # Explicit FORM_ALIASES observed on hero/evolutions.
    observed_forms = OBSERVED_HERO_FORMS | OBSERVED_EVO_FORMS
    for name, target in EXPECTED_OBSERVED_FORM_ALIASES.items():
        assert name in observed_forms
        assert bridge["form_aliases"][name] == target
        assert target in engine_names, f"alias target not in engine data: {name} -> {target}"

    # Explicit programmatic variant-stem resolution.
    for name, target in EXPECTED_OBSERVED_VARIANT_STEMS.items():
        assert name in observed_forms
        assert target in bridge["variant_stems"](name)
        assert target in engine_names

    # No observed form may hide behind an unnamed table: anything in an alias
    # table must have a concrete target, and alias-resolved sets are explicit.
    for name in observed_forms:
        if name in bridge["form_aliases"]:
            assert bridge["form_aliases"][name]
        if name in bridge["entity_card_aliases"]:
            assert bridge["entity_card_aliases"][name]
    assert EXPECTED_OBSERVED_ALIAS_RESOLVED_HERO_FORMS <= OBSERVED_HERO_FORMS
    assert EXPECTED_OBSERVED_ALIAS_RESOLVED_EVO_FORMS <= OBSERVED_EVO_FORMS


def test_observed_hero_cards_have_spec_or_explicit_unsupported_reason() -> None:
    from hog26 import hero_coding_v2 as hc

    specs = hc.HERO_ABILITY_SPECS
    unsupported = hc.UNSUPPORTED_HERO_ABILITIES
    assert set(specs).isdisjoint(unsupported)

    engine = _engine()
    engine_abilities = audit.engine_hero_abilities(engine)
    mapped = _mapped_hero_form_cards()

    # Every observed hero form maps to an engine ability-bearing card and is
    # covered by a spec or an explicit non-empty unsupported reason.
    for form, card in sorted(mapped.items()):
        norm = hc.normalize_card_name(card)
        assert norm in engine_abilities, f"hero form {form} -> {norm} has no engine ability"
        assert norm in specs or norm in unsupported, (
            f"hero form {form} -> {norm} has neither spec nor unsupported reason"
        )
        if norm in unsupported:
            assert unsupported[norm].strip(), norm

    # Observed opponent deck cards that are ability-bearing engine cards
    # (standalone Champions etc.) are covered too; GoldenKnight must stay
    # explicitly unsupported rather than silently skipped.
    observed_ability_cards = {
        hc.normalize_card_name(card)
        for card in OBSERVED_CARDS
        if hc.normalize_card_name(card) in engine_abilities
    }
    assert observed_ability_cards, "expected observed deck abilities"
    for name in sorted(observed_ability_cards):
        assert name in specs or name in unsupported, name
        if name in unsupported:
            assert unsupported[name].strip(), name
    assert "GoldenKnight" in observed_ability_cards
    assert "GoldenKnight" in unsupported
    assert "dash" in unsupported["GoldenKnight"]


def test_ability_specs_crosscheck_engine_16_635_data() -> None:
    from hog26 import hero_coding_v2 as hc

    engine = _engine()
    crosscheck = audit.crosscheck_ability_specs(
        hc.HERO_ABILITY_SPECS,
        hc.UNSUPPORTED_HERO_ABILITIES,
        audit.engine_hero_abilities(engine),
    )
    assert crosscheck["ok"], json.dumps(crosscheck, indent=2)
    assert crosscheck["engine_ability_count"] == 26
    assert crosscheck["spec_count"] == len(hc.HERO_ABILITY_SPECS) == 25
    assert crosscheck["unsupported_count"] == 1
    assert not crosscheck["missing_from_specs_and_unsupported"]
    assert not crosscheck["unknown_not_in_engine"]
    assert not crosscheck["overlap_spec_and_unsupported"]
    assert not crosscheck["field_mismatches"]


def test_sim_live_flag_defaults_and_opponent_gap_are_reported() -> None:
    flags = audit.extract_flags()

    lf = flags["live_pool_eval"]
    assert lf["hero_coding_default"] == "off"
    assert lf["snowstorm_default"] == "off"
    assert lf["opponent_bridge"]["func"] == "FirstLightBridge"
    assert lf["opponent_bridge_enable_hero_abilities"] is False
    assert lf["opponent_bridge_sets_enable_hero_abilities"] is False
    assert lf["opponent_bridge_hero_abilities_gap"] is True
    assert lf["our_legacy_bridge_enable_hero_abilities"] is False

    v2 = flags["firstlight_bridge_v2"]
    assert v2["stage3_hero_coding_default"] == "off"
    assert v2["snowstorm_default"] == "off"
    assert v2["synced_stage3_hero_coding_default"] == "off"
    assert v2["synced_snowstorm_default"] == "off"
    assert v2["parent_kwargs_forced"]["hero_coding"] == ["off"]
    assert v2["parent_kwargs_forced"]["enable_hero_abilities"] == [False]

    fb = flags["firstlight_bridge"]
    assert fb["hero_coding_default"] is False
    assert fb["hero_coding_default_normalized"] == "off"
    assert fb["enable_hero_abilities_default"] is False


def test_cached_coverage_report_end_to_end_if_present() -> None:
    coverage_path = next(
        (
            p
            for p in (audit.WORKTREE_COVERAGE_JSON, audit.MAIN_COVERAGE_JSON)
            if p.is_file()
        ),
        None,
    )
    if coverage_path is None:
        pytest.skip("no cached card-coverage coverage.json available")

    coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
    report = audit.build_report(
        coverage,
        coverage_source=str(coverage_path),
        coverage_regenerated=False,
    )
    assert report["overall_status"] == "PASS"
    for name, check in report["checks"].items():
        assert check["status"] == "PASS", f"{name}: {check}"
        assert check["passed"] is True
    details = report["checks"]["all_observed_cards_forms_resolvable"]["details"]
    assert not any(details.values()), details

    for row in report["cards"] + report["hero_forms"] + report["evo_forms"]:
        resolution = str(row.get("resolution") or "")
        if resolution.startswith("alias"):
            assert row.get("resolution_mechanism") in (
                "CARD_ALIASES",
                "FORM_ALIASES",
                "ENTITY_CARD_ALIASES",
            )
        elif resolution.startswith("variant_stem"):
            assert row.get("resolution_mechanism") == "_variant_stems"

    gap_ids = {g["id"] for g in report["gaps"]}
    assert "opponent_bridge_enable_hero_abilities_disabled" in gap_ids
    assert "flag_live_pool_eval_hero_coding_off" in gap_ids
    assert "flag_live_pool_eval_snowstorm_off" in gap_ids
    assert "flag_firstlight_bridge_v2_defaults_off" in gap_ids
    assert "alias_card_MinionGiant" in gap_ids
    assert "variant_stem_hero_form_IceWizardHero" in gap_ids
    assert "unsupported_ability_GoldenKnight" in gap_ids
    assert "engine_absent_TombstoneHero_visual_dummy" in gap_ids
    assert not any(g["severity"] == "critical" for g in report["gaps"])
