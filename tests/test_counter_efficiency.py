"""Tests for minimum-sufficient elixir counter selection & bridge integration."""

from __future__ import annotations

import json
from types import SimpleNamespace

from hog26.counter_efficiency import (
    CounterDecisionLogger,
    choose_counter_candidate,
    extract_threat_bundle,
)
from hog26.firstlight_bridge import FirstLightBridge


def _unit(uid: int, team: int, name: str, x: int, y: int, *, hp: int = 500, kind: int = 0):
    return SimpleNamespace(uid=uid, team=team, name=name, card=name, x=x, y=y, hp=hp, kind=kind)


def _frame(tick: int, units, hand, *, elixir_milli: int = 7000, team: int = 1):
    players = [
        SimpleNamespace(team=0, elixir_milli=5000, hand=[]),
        SimpleNamespace(team=1, elixir_milli=elixir_milli, hand=list(hand)),
    ]
    if team == 0:
        players.reverse()
    return SimpleNamespace(tick=tick, units=list(units), players=players)


def _cands(spec_list):
    out = []
    for slot, (card, prob) in enumerate(spec_list):
        out.append({
            "card": card,
            "hand_slot": slot,
            "prob": prob,
            "action": {
                "kind": "play_card",
                "hand_slot": slot,
                "card_id": 100 + slot,
                "target_grid": [9, 20],
                "target_kind": "grid",
            },
        })
    return out


def test_downgrades_musketeer_to_log_vs_goblin_barrel():
    frame = _frame(500, [_unit(1, 0, "BarrelGoblin", 3500, 25000, hp=200)] * 3,
                   ["Musketeer", "Log", "Cannon", "Fireball"], elixir_milli=6000)
    bundle = extract_threat_bundle(frame, team=1)
    assert bundle.has_instant_tower and bundle.is_light
    dec = choose_counter_candidate(
        tick=500, bundle=bundle,
        candidates=_cands([("Musketeer", 0.72), ("Log", 0.18), ("Cannon", 0.06), ("Fireball", 0.04)]),
        model_card="Musketeer", current_elixir=6.0,
    )
    assert dec.min_sufficient_card == "Log"
    assert dec.min_sufficient_cost == 2.0
    assert dec.chosen_card == "Log"
    assert dec.overspend_delta == 0.0
    assert dec.model_overspend_delta == 2.0
    assert dec.overrode_model is True
    assert "downgraded_overspend" in dec.reason


def test_downgrades_cannon_to_skeletons_vs_light_ground_threat():
    frame = _frame(600, [_unit(2, 0, "DartGoblin", 3500, 14500, hp=260)],
                   ["Cannon", "Skeletons", "Musketeer", "HogRider"], elixir_milli=5000)
    bundle = extract_threat_bundle(frame, team=1)
    assert bundle.is_light
    dec = choose_counter_candidate(
        tick=600, bundle=bundle,
        candidates=_cands([("Cannon", 0.68), ("Skeletons", 0.15), ("Musketeer", 0.12), ("HogRider", 0.05)]),
        model_card="Cannon", current_elixir=5.0,
    )
    assert dec.min_sufficient_card == "Skeletons"
    assert dec.chosen_card == "Skeletons"
    assert dec.overspend_delta == 0.0
    assert dec.overrode_model is True


def test_air_guard_replaces_cannon_with_ice_spirits_vs_bats():
    frame = _frame(700, [
        _unit(10, 0, "Bat", 3500, 15000, hp=80),
        _unit(11, 0, "Bat", 3800, 15000, hp=80),
        _unit(12, 0, "Bat", 3200, 15000, hp=80),
    ], ["Cannon", "IceSpirits", "IceGolemite", "Musketeer"], elixir_milli=6000)
    bundle = extract_threat_bundle(frame, team=1)
    assert bundle.is_only_air
    dec = choose_counter_candidate(
        tick=700, bundle=bundle,
        candidates=_cands([("Cannon", 0.60), ("IceSpirits", 0.18), ("IceGolemite", 0.12), ("Musketeer", 0.10)]),
        model_card="Cannon", current_elixir=6.0,
    )
    assert dec.min_sufficient_card == "IceSpirits"
    assert dec.chosen_card == "IceSpirits"
    assert dec.overspend_delta == 0.0
    assert dec.overrode_model is True
    assert "air_guard" in dec.reason


def test_preserves_musketeer_vs_heavy_air_balloon():
    frame = _frame(800, [_unit(20, 0, "Balloon", 3500, 15500, hp=1600)],
                   ["Cannon", "IceSpirits", "Musketeer", "Skeletons"], elixir_milli=6000)
    bundle = extract_threat_bundle(frame, team=1)
    assert bundle.is_only_air and bundle.has_heavy
    dec = choose_counter_candidate(
        tick=800, bundle=bundle,
        candidates=_cands([("Cannon", 0.30), ("IceSpirits", 0.25), ("Musketeer", 0.40), ("Skeletons", 0.05)]),
        model_card="Musketeer", current_elixir=6.0,
    )
    assert dec.min_sufficient_card == "Musketeer"
    assert dec.chosen_card == "Musketeer"
    assert dec.overspend_delta == 0.0
    assert dec.overrode_model is False


def test_does_not_throw_skeletons_alone_at_megaknight():
    frame = _frame(900, [_unit(30, 0, "MegaKnight", 3500, 15000, hp=3300)],
                   ["Skeletons", "Cannon", "IceGolemite", "HogRider"], elixir_milli=6000)
    bundle = extract_threat_bundle(frame, team=1)
    assert bundle.has_heavy and bundle.has_splash_melee
    dec = choose_counter_candidate(
        tick=900, bundle=bundle,
        candidates=_cands([("Skeletons", 0.25), ("Cannon", 0.45), ("IceGolemite", 0.25), ("HogRider", 0.05)]),
        model_card="Cannon", current_elixir=6.0,
    )
    # IceGolemite (2) is the cheapest sufficient answer to kite MK (Skeletons get splashed).
    assert dec.chosen_card in ("IceGolemite", "Cannon")
    assert dec.chosen_card != "Skeletons"
    assert dec.chosen_card != "HogRider"


def test_blocks_hog_rider_as_defensive_counter():
    frame = _frame(1000, [_unit(40, 0, "BattleRam", 3500, 14500, hp=900)],
                   ["HogRider", "Cannon", "Fireball", "Musketeer"], elixir_milli=5000)
    bundle = extract_threat_bundle(frame, team=1)
    dec = choose_counter_candidate(
        tick=1000, bundle=bundle,
        candidates=_cands([("HogRider", 0.70), ("Cannon", 0.15), ("Fireball", 0.08), ("Musketeer", 0.07)]),
        model_card="HogRider", current_elixir=5.0,
    )
    assert dec.chosen_card == "Cannon"
    assert dec.overrode_model is True
    assert "defense_no_hog" in dec.reason


def test_no_threat_leaves_model_offense_untouched():
    frame = _frame(1100, [], ["HogRider", "Skeletons", "Log", "IceSpirits"], elixir_milli=9000)
    bundle = extract_threat_bundle(frame, team=1)
    assert bundle.is_empty
    dec = choose_counter_candidate(
        tick=1100, bundle=bundle,
        candidates=_cands([("HogRider", 0.90), ("Skeletons", 0.10)]),
        model_card="HogRider", current_elixir=9.0,
    )
    assert dec.chosen_card == "HogRider"
    assert dec.overrode_model is False
    assert dec.reason == "no_active_threat"


def test_diagnostic_logger_writes_required_fields(tmp_path):
    log_file = tmp_path / "counters.jsonl"
    logger = CounterDecisionLogger(log_file)
    frame = _frame(1200, [_unit(50, 0, "Firecracker", 3500, 14500, hp=300)],
                   ["Musketeer", "Log", "Cannon", "Skeletons"], elixir_milli=5000)
    bundle = extract_threat_bundle(frame, team=1)
    dec = choose_counter_candidate(
        tick=1200, bundle=bundle,
        candidates=_cands([("Musketeer", 0.65), ("Log", 0.20), ("Cannon", 0.10), ("Skeletons", 0.05)]),
        model_card="Musketeer", current_elixir=5.0,
    )
    logger.log(dec)
    logger.close()
    row = json.loads(log_file.read_text().strip())
    for key in (
        "threat", "threat_cost", "candidates", "min_sufficient_card",
        "min_sufficient_cost", "chosen_card", "chosen_cost",
        "overspend_delta", "reason", "elixir_before", "elixir_after",
        "deficit_before", "deficit_after", "tower_dmg_outcome",
    ):
        assert key in row
    assert row["overspend_delta"] == 0.0
    assert row["chosen_card"] in ("Skeletons", "Log")


def test_under_defense_guard_rejects_lone_ice_spirits_vs_prince_and_mortar():
    for threat_name in ("Prince", "Mortar", "BattleRam", "RageBarbarian"):
        frame = _frame(500, [_unit(80, 0, threat_name, 3500, 14500, hp=1400)],
                       ["IceSpirits", "Cannon", "Musketeer", "HogRider"], elixir_milli=6000)
        bundle = extract_threat_bundle(frame, team=1)
        dec = choose_counter_candidate(
            tick=500, bundle=bundle,
            candidates=_cands([("IceSpirits", 0.45), ("Cannon", 0.35), ("Musketeer", 0.15), ("HogRider", 0.05)]),
            model_card="IceSpirits", current_elixir=6.0,
        )
        assert dec.chosen_card in ("Cannon", "Musketeer"), (threat_name, dec.chosen_card)
        assert dec.chosen_card != "IceSpirits"


def test_deficit_compounding_penalty_forces_cheaper_sufficient_counter():
    frame = _frame(900, [_unit(90, 0, "Knight", 3500, 14500, hp=1400)],
                   ["Musketeer", "IceGolemite", "Cannon", "Fireball"], elixir_milli=6000)
    bundle = extract_threat_bundle(frame, team=1)
    dec = choose_counter_candidate(
        tick=900, bundle=bundle,
        candidates=_cands([("Musketeer", 0.85), ("IceGolemite", 0.08), ("Cannon", 0.05), ("Fireball", 0.02)]),
        model_card="Musketeer", current_elixir=6.0, running_deficit=4.0,
    )
    assert dec.chosen_card == "IceGolemite"
    assert dec.overspend_delta == 0.0
    assert dec.deficit_before == 4.0
    assert dec.deficit_after == 4.0
    assert dec.elixir_after == 4.0


def test_splash_melee_bowler_never_downgraded_to_skeletons():
    frame = _frame(2721, [_unit(95, 0, "Bowler", 3500, 14500, hp=1700)],
                   ["Skeletons", "IceGolemite", "Cannon", "Musketeer"], elixir_milli=8000)
    bundle = extract_threat_bundle(frame, team=1)
    assert bundle.has_splash_melee and bundle.has_heavy
    dec = choose_counter_candidate(
        tick=2721, bundle=bundle,
        candidates=_cands([("Skeletons", 0.15), ("IceGolemite", 0.20), ("Cannon", 0.25), ("Musketeer", 0.40)]),
        model_card="Musketeer", current_elixir=8.0,
    )
    assert dec.chosen_card != "Skeletons"
    assert dec.chosen_card in ("IceGolemite", "Cannon", "Musketeer")


def test_bridge_suppresses_redundant_bridge_defense_stack():
    b = object.__new__(FirstLightBridge)
    b.counter_efficiency = True
    b.specs = {
        1: {"name": "Cannon", "cost": 3.0},
        2: {"name": "Musketeer", "cost": 4.0},
        3: {"name": "Fireball", "cost": 4.0},
        4: {"name": "HogRider", "cost": 4.0},
    }
    b._pending = []
    b._refused_slot_until = {}
    b._counter_logger = None
    b._recent_def_card = "Cannon"
    b._recent_def_cost = 3.0
    b._recent_def_tick = 1000
    b.stats = {}
    from collections import Counter
    b.stats = Counter()

    frame = _frame(1020, [_unit(60, 0, "Prince", 3500, 14500, hp=1800)],
                   ["Cannon", "Musketeer", "Fireball", "HogRider"], elixir_milli=4500)
    debug = {"candidate_actions": _cands([
        ("Cannon", 0.4), ("Musketeer", 0.35), ("Fireball", 0.2), ("HogRider", 0.05),
    ])}
    out = b._apply_counter_efficiency(frame, 1, [debug["candidate_actions"][0]["action"]], debug, source="bridge_defense")
    assert out == []
    assert b.stats["bridge_defense_suppressed_recent"] == 1


def test_bridge_preserves_activate_ability_untouched():
    b = object.__new__(FirstLightBridge)
    b.counter_efficiency = True
    b.specs = {}
    b._pending = []
    b._refused_slot_until = {}
    b._counter_logger = None
    from collections import Counter
    b.stats = Counter()

    frame = _frame(1020, [_unit(60, 0, "Prince", 3500, 14500, hp=1800)],
                   ["Cannon", "Musketeer", "Log", "Skeletons"], elixir_milli=6000)
    ability_act = [{"kind": "activate_ability", "ability_id": "Musketeer_hero_Ability"}]
    assert b._apply_counter_efficiency(frame, 1, ability_act, {}, source="act") == ability_act


def test_big_multi_unit_push_never_marks_1el_cycle_as_sufficient():
    frame = _frame(530, [
        _unit(70, 0, "Prince", 3500, 15000, hp=1800),
        _unit(71, 0, "WitchMother", 3200, 14500, hp=600),
    ], ["Skeletons", "IceSpirits", "Cannon", "Musketeer"], elixir_milli=6000)
    bundle = extract_threat_bundle(frame, team=1)
    assert bundle.total_cost >= 8.0 and bundle.has_heavy
    dec = choose_counter_candidate(
        tick=530, bundle=bundle,
        candidates=_cands([("Skeletons", 0.15), ("IceSpirits", 0.15), ("Cannon", 0.35), ("Musketeer", 0.35)]),
        model_card="Musketeer", current_elixir=6.0,
    )
    assert dec.min_sufficient_card == "Cannon"
    assert dec.chosen_card in ("Cannon", "Musketeer")
    assert dec.chosen_card not in ("Skeletons", "IceSpirits")

