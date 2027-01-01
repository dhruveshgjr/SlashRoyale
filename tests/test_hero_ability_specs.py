"""Contract tests for HERO_ABILITY_SPECS / UNSUPPORTED_HERO_ABILITIES.

Verifies that every hero ability in the embedded 16.635 card data is either
explicitly specified with engine-verified fields or explicitly listed as
unsupported with a reason (no silent gaps).
"""

from __future__ import annotations

import json

import pytest

from hog26 import hero_coding_v2 as hc


def _cards_160635() -> dict:
    import royalesim

    raw = royalesim.EMBEDDED_CARDS_160635007_20261103_JSON
    return json.loads(raw) if isinstance(raw, str) else raw


def _engine_hero_abilities() -> dict[str, dict]:
    """Map normalized hero card name -> engine ability block.

    Covers both ``hero_forms`` (``*_hero`` cards mapped via ``form_of``) and
    standalone Champion cards in ``cards`` that carry an ``ability`` block.
    """
    data = _cards_160635()
    out: dict[str, dict] = {}
    for hero in data.get("hero_forms") or []:
        ability = hero.get("ability")
        if not ability:
            continue
        card_name = hc.normalize_card_name(hero.get("form_of") or "")
        assert card_name, f"hero form {hero.get('name')!r} has no form_of"
        assert card_name not in out, f"duplicate engine hero ability for {card_name}"
        out[card_name] = ability
    for card in data.get("cards") or []:
        ability = card.get("ability")
        if not ability:
            continue
        card_name = hc.normalize_card_name(card.get("name") or "")
        assert card_name not in out, f"duplicate engine hero ability for {card_name}"
        out[card_name] = ability
    return out


def test_engine_has_expected_ladder_hero_abilities() -> None:
    engine = _engine_hero_abilities()
    # 18 hero_forms + 8 standalone Champion cards in 16.635 card data.
    assert len(engine) == 26
    for name in ("Bowler", "ArcherQueen", "BossBandit", "LittlePrince"):
        assert name in engine


def test_specs_have_unique_names_and_nonempty_ability_ids() -> None:
    names = list(hc.HERO_ABILITY_SPECS)
    assert len(names) == len(set(names))
    ability_ids = [spec.ability_id for spec in hc.HERO_ABILITY_SPECS.values()]
    assert all(ability_ids), "every spec must have a non-empty ability_id"
    assert len(ability_ids) == len(set(ability_ids)), f"duplicate ability_id: {ability_ids}"

    for key, spec in hc.HERO_ABILITY_SPECS.items():
        assert hc.normalize_card_name(key) == spec.card_name
        assert 0.0 < spec.elixir_cost <= 10.0
        assert spec.max_charges >= 1
        assert spec.cooldown_ms >= 0
        assert spec.radius_tiles >= 0.0
        assert spec.min_alive_ticks >= 0
        assert 0.0 <= spec.min_hp_frac <= 1.0
        if spec.single_use:
            assert spec.max_charges == 1
            assert spec.cooldown_ms == 0
        else:
            assert spec.max_charges > 1 or spec.cooldown_ms > 0


def test_every_engine_hero_ability_is_spec_or_explicitly_unsupported() -> None:
    engine = _engine_hero_abilities()
    specs = set(hc.HERO_ABILITY_SPECS)
    unsupported = set(hc.UNSUPPORTED_HERO_ABILITIES)
    assert specs.isdisjoint(unsupported), f"overlap: {specs & unsupported}"

    missing = set(engine) - specs - unsupported
    assert not missing, f"silent hero ability gaps: {sorted(missing)}"
    unknown = (specs | unsupported) - set(engine)
    assert not unknown, f"names not in 16.635 engine hero data: {sorted(unknown)}"

    for name, reason in hc.UNSUPPORTED_HERO_ABILITIES.items():
        assert isinstance(reason, str) and reason.strip(), f"{name} needs a reason"


def test_spec_fields_match_embedded_16_635_engine_data() -> None:
    engine = _engine_hero_abilities()
    for name, spec in hc.HERO_ABILITY_SPECS.items():
        ability = engine[name]
        assert spec.ability_id == ability["name"], name
        assert spec.elixir_cost == float(ability["mana_cost"]), name
        assert spec.max_charges == int(ability["max_charges"]), name
        expected_cd = int(ability.get("cooldown_ms") or 0)
        assert spec.cooldown_ms == expected_cd, name
        expected_single_use = (
            int(ability["max_charges"]) == 1 and ability.get("cooldown_ms") is None
        )
        assert spec.single_use is expected_single_use, name


def test_common_ladder_hero_specs_are_verified() -> None:
    bowe = hc.HERO_ABILITY_SPECS["Bowler"]
    assert bowe.ability_id == "BowlerHeroAbility"
    assert bowe.elixir_cost == 2.0
    assert bowe.max_charges == 1
    assert bowe.single_use is True
    assert bowe.radius_tiles == 2.0

    aq = hc.HERO_ABILITY_SPECS["ArcherQueen"]
    assert aq.ability_id == "ArcherQueenRapid"
    assert aq.elixir_cost == 1.0
    assert aq.max_charges == 1
    assert aq.single_use is True
    assert aq.radius_tiles == 0.0

    boss = hc.HERO_ABILITY_SPECS["BossBandit"]
    assert boss.ability_id == "BossBandit_ability"
    assert boss.elixir_cost == 1.0
    assert boss.max_charges == 2
    assert boss.cooldown_ms == 3000
    assert boss.single_use is False
    assert boss.radius_tiles == 0.0

    lp = hc.HERO_ABILITY_SPECS["LittlePrince"]
    assert lp.ability_id == "ChampGuardianAbility"
    assert lp.elixir_cost == 3.0
    assert lp.max_charges == 1
    assert lp.single_use is True
    assert lp.radius_tiles == 4.0

    # GoldenKnight's ability is held until dashing: must be visible, not silent.
    assert "GoldenKnight" in hc.UNSUPPORTED_HERO_ABILITIES
    assert "dash" in hc.UNSUPPORTED_HERO_ABILITIES["GoldenKnight"]


def test_ice_golemite_thresholds_match_live_tactical_guard() -> None:
    ig = hc.HERO_ABILITY_SPECS["IceGolemite"]
    assert ig.min_alive_ticks == 20
    assert ig.min_hp_frac == 0.35

    base = dict(
        hero_card="IceGolemite",
        source_entity=7,
        source_card_id=hc.HOG26_LIVE_CARD_IDS["IceGolemite"],
        alive=True,
        current_tick=500,
        last_used_tick=None,
        elixir=2.0,
        snowstorm="on",
    )
    # 19 alive ticks -> still gated; 20 ticks with 35% HP -> ready.
    assert hc.build_ability_runtime_state(**base, alive_ticks=19, hp_frac=1.0) is None
    assert hc.build_ability_runtime_state(**base, alive_ticks=20, hp_frac=0.34) is None
    st = hc.build_ability_runtime_state(**base, alive_ticks=20, hp_frac=0.35)
    assert st is not None
    assert st["ability_id"] == "IceGolemiteHero_Ability"
    assert st["elixir_cost"] == 2.0


def test_boss_bandit_cooldown_runtime_state_respects_3000ms() -> None:
    base = dict(
        hero_card="BossBandit",
        source_entity=9,
        source_card_id=12345,
        alive=True,
        current_tick=1000,
        last_used_tick=900,
        elixir=1.0,
        snowstorm="on",
    )
    # 100 ticks elapsed < 60-tick cooldown? No: 100 >= 60 -> ready.
    # Under cooldown (50 ticks elapsed) -> unavailable.
    assert (
        hc.build_ability_runtime_state(**{**base, "current_tick": 950, "last_used_tick": 900})
        is None
    )
    st = hc.build_ability_runtime_state(**base)
    assert st is not None
    assert st["ability_id"] == "BossBandit_ability"
    assert st["elixir_cost"] == 1.0
    assert st["charges"] == 2
    assert st["attributes"]["single_use"] is False
    assert st["attributes"]["cooldown_ticks"] == 60
