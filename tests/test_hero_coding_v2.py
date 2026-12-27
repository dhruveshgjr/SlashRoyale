"""Unit tests for hog26.hero_coding_v2 (pure Python, fast, zero sim load)."""

from __future__ import annotations

import pytest

from hog26 import hero_coding_v2 as hc


def test_hog26_hero_ig_deck_tags_off_vs_on() -> None:
    tags_off = hc.compute_deck_tags(
        hc.HOG26_HERO_IG_CARDS,
        equipped_evo=hc.HOG26_HERO_IG_EVOLVED,
        equipped_hero=hc.HOG26_HERO_IG_HEROES,
        hero_coding="off",
    )
    # Historical off mode sets evo bits only (Skeletons index 6, Cannon index 3).
    assert tags_off == (0, 0, 0, 1, 0, 0, 1, 0)

    tags_on = hc.compute_deck_tags(
        hc.HOG26_HERO_IG_CARDS,
        equipped_evo=hc.HOG26_HERO_IG_EVOLVED,
        equipped_hero=hc.HOG26_HERO_IG_HEROES,
        hero_coding="on",
    )
    # On mode sets ONLY IceGolemite (index 2) as hero; Musketeer (index 1) MUST stay 0.
    assert tags_on == (0, 0, 2, 1, 0, 0, 1, 0)
    assert tags_on[1] == 0
    assert tags_on[2] == 2


def test_v4_role_contract_rejects_excess_roles(monkeypatch: pytest.MonkeyPatch) -> None:
    # Exactly 2 evos + 1 hero = 3 roles is legal under V4 contract.
    hc.validate_role_contract((1, 1, 2, 0, 0, 0, 0, 0))
    with pytest.raises(ValueError, match="evo_count"):
        hc.validate_role_contract((1, 1, 1, 0, 0, 0, 0, 0))
    with pytest.raises(ValueError, match="hero_count"):
        hc.validate_role_contract((0, 2, 2, 0, 0, 0, 0, 0))
    monkeypatch.setattr(hc, "MAX_DECK_ROLES", 2)
    with pytest.raises(ValueError, match="role_count"):
        hc.validate_role_contract((1, 1, 2, 0, 0, 0, 0, 0))


def test_evo_cycle_gate_matches_live_audit() -> None:
    evo_set = {"Skeletons", "Cannon"}
    # evo_cycle=2 => plays 1,2 basic (count 0,1), play 3 evolved (count 2), play 6 evolved (count 5).
    got = [
        hc.is_next_play_evolved("Skeletons", equipped_evo=evo_set, own_play_count=n)
        for n in range(7)
    ]
    assert got == [False, False, True, False, False, True, False]
    # Engine truth overrides play-count fallback when present.
    assert hc.is_next_play_evolved(
        "Skeletons", equipped_evo=evo_set, own_play_count=0, engine_next_evo=True
    ) is True
    assert hc.is_next_play_evolved(
        "Skeletons", equipped_evo=evo_set, own_play_count=2, engine_next_evo=False
    ) is False


def test_hand_form_code_distinguishes_hero_and_musketeer() -> None:
    # Even with hero_coding="on", Musketeer must NOT receive hero code 2.
    assert hc.compute_hand_form_code(
        "Musketeer",
        equipped_evo=hc.HOG26_HERO_IG_EVOLVED,
        equipped_hero=hc.HOG26_HERO_IG_HEROES,
        hero_coding="on",
    ) == 0
    assert hc.compute_hand_form_code(
        "IceGolemite",
        equipped_evo=hc.HOG26_HERO_IG_EVOLVED,
        equipped_hero=hc.HOG26_HERO_IG_HEROES,
        hero_coding="on",
    ) == 2
    assert hc.compute_hand_form_code(
        "IceGolemite",
        equipped_evo=hc.HOG26_HERO_IG_EVOLVED,
        equipped_hero=hc.HOG26_HERO_IG_HEROES,
        hero_coding="off",
    ) == 0
    assert hc.compute_hand_form_code(
        "Cannon",
        equipped_evo=hc.HOG26_HERO_IG_EVOLVED,
        equipped_hero=hc.HOG26_HERO_IG_HEROES,
        own_play_count=2,
        hero_coding="on",
    ) == 1


def test_snowstorm_pricing_and_single_use_contract() -> None:
    # Snowstorm OFF cleanly suppresses IceGolemite ability.
    assert hc.build_ability_runtime_state(
        hero_card="IceGolemite",
        source_entity=7,
        source_card_id=hc.HOG26_LIVE_CARD_IDS["IceGolemite"],
        alive=True,
        current_tick=500,
        last_used_tick=None,
        elixir=10.0,
        snowstorm="off",
    ) is None

    # Snowstorm ON requires 2.0 elixir (NOT 3.0!) and is single-use per deployment.
    assert hc.build_ability_runtime_state(
        hero_card="IceGolemite",
        source_entity=7,
        source_card_id=hc.HOG26_LIVE_CARD_IDS["IceGolemite"],
        alive=True,
        current_tick=500,
        last_used_tick=None,
        elixir=1.9,
        snowstorm="on",
    ) is None

    st = hc.build_ability_runtime_state(
        hero_card="IceGolemite",
        source_entity=7,
        source_card_id=hc.HOG26_LIVE_CARD_IDS["IceGolemite"],
        alive=True,
        current_tick=500,
        last_used_tick=None,
        elixir=2.0,
        snowstorm="on",
    )
    assert st is not None
    assert st["ability_id"] == "IceGolemiteHero_Ability"
    assert st["elixir_cost"] == 2.0
    assert st["charges"] == 1
    assert st["attributes"]["cooldown_ticks"] == 0
    assert st["attributes"]["single_use"] is True
    assert st["attributes"]["charges"] == 1
    assert st["attributes"]["radius_tiles"] == 4.0

    # Negative elapsed tick raises loudly even for single-use specs.
    with pytest.raises(ValueError, match="current_tick"):
        hc.build_ability_runtime_state(
            hero_card="IceGolemite",
            source_entity=7,
            source_card_id=hc.HOG26_LIVE_CARD_IDS["IceGolemite"],
            alive=True,
            current_tick=100,
            last_used_tick=500,
            elixir=5.0,
            snowstorm="on",
        )

    # Single-use enforcement: after last_used_tick is set, no second cast even after 1000 ticks.
    for hero_card, expected_id, expected_cost, snowstorm_mode in (
        ("IceGolemite", "IceGolemiteHero_Ability", 2.0, "on"),
        ("Musketeer", "Musketeer_hero_Ability", 3.0, "off"),
        ("Wizard", "WizardHeroAbility", 1.0, "off"),
    ):
        assert hc.build_ability_runtime_state(
            hero_card=hero_card,
            source_entity=9,
            source_card_id=12345,
            alive=True,
            current_tick=500,
            last_used_tick=None,
            elixir=expected_cost - 0.1,
            snowstorm=snowstorm_mode,
        ) is None
        ready = hc.build_ability_runtime_state(
            hero_card=hero_card,
            source_entity=9,
            source_card_id=12345,
            alive=True,
            current_tick=500,
            last_used_tick=None,
            elixir=expected_cost,
            snowstorm=snowstorm_mode,
        )
        assert ready is not None
        assert ready["ability_id"] == expected_id
        assert ready["elixir_cost"] == expected_cost
        assert ready["attributes"]["single_use"] is True
        assert ready["attributes"]["charges"] == 1
        assert ready["attributes"]["cooldown_ticks"] == 0
        # Spent on this deployment: still None even 1000 ticks later.
        assert hc.build_ability_runtime_state(
            hero_card=hero_card,
            source_entity=9,
            source_card_id=12345,
            alive=True,
            current_tick=1500,
            last_used_tick=500,
            elixir=10.0,
            snowstorm=snowstorm_mode,
        ) is None


def test_non_single_use_cooldown_still_respected(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = hc.HeroAbilitySpec(
        card_name="IceGolemite",
        ability_id="IceGolemiteHero_Ability",
        elixir_cost=2.0,
        cooldown_ms=17_000,
        radius_tiles=4.0,
        min_alive_ticks=12,
        min_hp_frac=0.25,
        single_use=False,
        max_charges=1,
    )
    monkeypatch.setitem(hc.HERO_ABILITY_SPECS, "IceGolemite", spec)
    assert hc.build_ability_runtime_state(
        hero_card="IceGolemite",
        source_entity=7,
        source_card_id=hc.HOG26_LIVE_CARD_IDS["IceGolemite"],
        alive=True,
        current_tick=839,
        last_used_tick=500,
        elixir=5.0,
        snowstorm="on",
    ) is None
    st = hc.build_ability_runtime_state(
        hero_card="IceGolemite",
        source_entity=7,
        source_card_id=hc.HOG26_LIVE_CARD_IDS["IceGolemite"],
        alive=True,
        current_tick=840,
        last_used_tick=500,
        elixir=5.0,
        snowstorm="on",
    )
    assert st is not None
    assert st["attributes"]["single_use"] is False
    assert st["attributes"]["cooldown_ticks"] == 340


def test_sim_live_parity_passes_when_matching_and_flags_drift() -> None:
    common = dict(
        deck_names=hc.HOG26_HERO_IG_CARDS,
        hand_names=("HogRider", "IceGolemite", "Skeletons", "Cannon"),
        equipped_evo=hc.HOG26_HERO_IG_EVOLVED,
        equipped_hero=hc.HOG26_HERO_IG_HEROES,
        own_play_counts={"Skeletons": 2, "Cannon": 1},
        hero_coding="on",
        snowstorm="on",
        hero_unit_present=True,
        hero_entity_id=42,
        hero_card_id=hc.HOG26_LIVE_CARD_IDS["IceGolemite"],
        current_tick=900,
        last_ability_tick=500,
        elixir=4.0,
    )
    sim_view = hc.encode_observation_forms(
        **common, engine_next_evo_by_card={"Skeletons": True, "Cannon": False}
    )
    live_view = hc.encode_observation_forms(**common, engine_next_evo_by_card=None)
    res = hc.check_sim_live_parity(sim_view, live_view)
    assert res.passed is True
    assert res.diffs == ()

    drifted = hc.encode_observation_forms(**{**common, "snowstorm": "off"})
    res_bad = hc.check_sim_live_parity(sim_view, drifted)
    assert res_bad.passed is False
    assert any("snowstorm" in d for d in res_bad.diffs)


def test_proof_counters_record_rollback_and_merge() -> None:
    a = hc.Stage3ProofCounters()
    a.record_play("Skeletons", form_code=0)
    a.record_play("Skeletons", form_code=1)
    a.record_play("IceGolemite", form_code=2)
    a.record_ability_press("IceGolemite", tick=400, elixir_cost=2.0)
    a.record_ability_press("IceGolemite", tick=800, elixir_cost=2.0)
    # Refused press rolls back cleanly including inter-press ticks.
    a.record_ability_press("IceGolemite", tick=950, elixir_cost=2.0)
    a.rollback_ability_press("IceGolemite", 2.0, tick=950)

    b = hc.Stage3ProofCounters()
    b.record_play("Cannon", form_code=1)
    b.record_ability_press("IceGolemite", tick=1200, elixir_cost=2.0)

    a.merge(b)
    d = a.to_dict()
    assert d["total_card_plays"] == 4
    assert d["total_evo_plays"] == 2
    assert d["evo_plays_by_card"] == {"Cannon": 1, "Skeletons": 1}
    assert d["total_hero_plays"] == 1
    assert d["total_ability_presses"] == 3
    assert d["ability_elixir_debited"] == 6.0
    assert d["mean_ability_inter_press_ticks"] == 400.0


def test_hero_ability_specs_match_royalesim() -> None:
    ig = hc.HERO_ABILITY_SPECS["IceGolemite"]
    assert ig.ability_id == "IceGolemiteHero_Ability"
    assert ig.elixir_cost == 2.0
    assert ig.max_charges == 1
    assert ig.single_use is True
    assert ig.radius_tiles == 4.0

    musk = hc.HERO_ABILITY_SPECS["Musketeer"]
    assert musk.ability_id == "Musketeer_hero_Ability"
    assert musk.elixir_cost == 3.0
    assert musk.max_charges == 1
    assert musk.single_use is True
    assert musk.radius_tiles == 0.0

    wiz = hc.HERO_ABILITY_SPECS["Wizard"]
    assert wiz.ability_id == "WizardHeroAbility"
    assert wiz.elixir_cost == 1.0
    assert wiz.max_charges == 1
    assert wiz.single_use is True
    assert wiz.radius_tiles == 4.0
