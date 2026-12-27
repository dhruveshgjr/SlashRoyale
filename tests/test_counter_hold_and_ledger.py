"""Unit tests for first-principles HOLD/VETO + Defense Ledger architecture."""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

from hog26.counter_efficiency import (
    DefenseLedger,
    canonical_threat_name,
    choose_counter_candidate,
    extract_threat_bundle,
    threat_info,
)
from hog26.firstlight_bridge import (
    BRIDGE_DEFENSE_MIN_ELIXIR,
    BRIDGE_DEFENSE_URGENT_MIN_ELIXIR,
    BridgeDefenseGuard,
    FirstLightBridge,
    Play,
    bridge_threat_uids,
)


def _unit(uid: int, team: int, name: str, x: int, y: int, *, hp: int = 500, kind: int = 0):
    return SimpleNamespace(uid=uid, team=team, name=name, card=name, x=x, y=y, hp=hp, kind=kind)


def _frame(tick: int, units, hand, *, elixir_milli: int = 6000, team: int = 1, overtime: bool = False):
    players = [
        SimpleNamespace(team=0, elixir_milli=5000, hand=[]),
        SimpleNamespace(team=1, elixir_milli=elixir_milli, hand=list(hand)),
    ]
    if team == 0:
        players.reverse()
    return SimpleNamespace(tick=tick, units=list(units), players=players, overtime=overtime)


def _cands(spec_list):
    return [
        {
            "card": card,
            "hand_slot": slot,
            "prob": prob,
            "action": {
                "kind": "play_card",
                "hand_slot": slot,
                "card_id": 100 + slot,
                "target_grid": [13, 20],
                "target_kind": "grid",
            },
        }
        for slot, (card, prob) in enumerate(spec_list)
    ]


def _bare_bridge() -> FirstLightBridge:
    b = object.__new__(FirstLightBridge)
    b.counter_efficiency = True
    b.specs = {
        1: {"name": "Log", "cost": 2.0},
        2: {"name": "Cannon", "cost": 3.0},
        3: {"name": "Musketeer", "cost": 4.0},
        4: {"name": "HogRider", "cost": 4.0},
        5: {"name": "Skeletons", "cost": 1.0},
        6: {"name": "IceSpirits", "cost": 1.0},
        7: {"name": "IceGolemite", "cost": 2.0},
        8: {"name": "Fireball", "cost": 4.0},
    }
    b._pending = []
    b._refused_slot_until = {}
    b._counter_logger = None
    b._recent_def_card = None
    b._recent_def_cost = 0.0
    b._recent_def_tick = None
    b._last_counter_decision = None
    b._bot_elixir_spent = 0.0
    b._opp_elixir_spent = 0.0
    b._seen_opp_deficit_uids = set()
    b._last_opp_wave = {}
    b._pending_counter_outcomes = []
    b._defense_ledger = DefenseLedger()
    b._active_opp_spawners = set()
    b.stats = Counter()
    b._enhanced_server = False
    b._proc = None
    return b


def test_t360_log_covers_skeleton_so_t366_hog_rider_is_not_hijacked():
    """Exact counter_live_5 replay bug: Log at t=360 covers Skeleton for 35t."""
    b = _bare_bridge()
    skel = _unit(1, 0, "Skeleton", 13500, 17500, hp=81)
    f360 = _frame(360, [skel], ["Log", "Cannon", "Musketeer", "HogRider"], elixir_milli=8000)
    b._note_defensive_play(f360, 1, Play(0, "Log", 13500, 20500, 360))
    assert b._defense_ledger.active_count(tick=366) == 1

    f366 = _frame(366, [skel], ["Cannon", "Musketeer", "HogRider", "Skeletons"], elixir_milli=6090)
    hog_act = [{"kind": "play_card", "hand_slot": 2, "card_id": 4, "target_grid": [16, 17], "target_kind": "grid"}]
    dbg = {"candidate_actions": _cands([("Cannon", 0.0001), ("Musketeer", 0.0007), ("HogRider", 0.9992), ("Skeletons", 0.0)])}
    out = b._apply_counter_efficiency(f366, 1, hog_act, dbg, source="act")
    # HogRider MUST pass through untouched — NOT replaced with Cannon!
    assert out == hog_act
    # And bridge_defense must NOT fire on the covered Skeleton either.
    assert bridge_threat_uids(f366, 1, ledger=b._defense_ledger) == []


def test_t2221_skeletonx5_with_only_cannon_affordable_returns_hold():
    """Exact counter_live_5 bug: Cannon(3) must NEVER be fired on lone Skeletonx5."""
    skels = [_unit(10 + i, 0, "Skeleton", 13500 + i * 100, 17500, hp=81) for i in range(5)]
    f = _frame(2221, skels, ["Cannon", "Musketeer", "Fireball", "HogRider"], elixir_milli=3110)
    bundle = extract_threat_bundle(f, team=1)
    assert bundle.is_trivial_free is True
    assert bundle.total_cost == 1.0
    dec = choose_counter_candidate(
        tick=2221, bundle=bundle,
        candidates=_cands([("Cannon", 1.0)]),
        model_card="Cannon", current_elixir=3.11,
        hand=["Cannon", "Musketeer", "Fireball", "HogRider"],
        source="act", running_deficit=2.5,
    )
    assert dec.hold is True
    assert dec.chosen_action is None
    assert dec.chosen_cost == 0.0
    assert dec.deficit_before == 2.5
    assert dec.deficit_after == 2.5
    assert "hold_trivial" in dec.reason


def test_pekka_anti_trickle_wait_holds_for_cannon():
    """Approaching Pekka(7) at el=2.1 with Cannon(3) in hand -> HOLD, don't feed Skeletons."""
    pekka = _unit(50, 0, "Pekka", 14500, 14500, hp=3900)
    f = _frame(780, [pekka], ["Skeletons", "Cannon", "Musketeer", "HogRider"], elixir_milli=2100)
    bundle = extract_threat_bundle(f, team=1)
    assert bundle.total_cost == 7.0
    assert bundle.min_dist_to_tower > 2500.0
    dec = choose_counter_candidate(
        tick=780, bundle=bundle,
        candidates=_cands([("Skeletons", 1.0)]),
        model_card="Skeletons", current_elixir=2.1,
        hand=["Skeletons", "Cannon", "Musketeer", "HogRider"],
        source="act", running_deficit=1.0,
    )
    assert dec.hold is True
    assert dec.chosen_action is None
    assert "anti_trickle_wait:Cannon" in dec.reason
    assert dec.deficit_before == 1.0 and dec.deficit_after == 1.0


def test_spawned_units_add_zero_opp_elixir_and_turret_adds_three():
    b = _bare_bridge()
    # Opponent plays TombstoneHero (3.0) + spawns 4 TombstoneHeroSkeleton + Witch skeleton + dummy
    f1 = _frame(200, [
        _unit(1, 0, "TombstoneHero", 9000, 10000, hp=450, kind=1),
        _unit(2, 0, "TombstoneHero_visual_dummy", 9000, 10000, hp=1, kind=0),
        _unit(3, 0, "TombstoneHeroSkeleton", 9000, 12000, hp=81, kind=0),
        _unit(4, 0, "Skeleton", 9200, 12500, hp=81, kind=0),
        _unit(5, 0, "TombstoneHero_Monster_Active", 9000, 14000, hp=600, kind=0),
        _unit(6, 0, "TombstoneHero_Monster_Passive", 9000, 10000, hp=600, kind=0),
    ], ["Log", "Cannon", "Musketeer", "HogRider"])
    b._update_deficit_and_outcomes(f1, 1)
    # ONLY TombstoneHero (3.0) counts — ALL spawned/dummy units add 0.0!
    assert b._opp_elixir_spent == 3.0

    # Wave 2 of free spawned Skeletons 60 ticks later still adds 0.0!
    f2 = _frame(260, [
        _unit(7, 0, "TombstoneHeroSkeleton", 9000, 13000, hp=81, kind=0),
        _unit(8, 0, "Skeleton", 9100, 13200, hp=81, kind=0),
    ], ["Log", "Cannon", "Musketeer", "HogRider"])
    b._update_deficit_and_outcomes(f2, 1)
    assert b._opp_elixir_spent == 3.0

    # Hero turret tap adds +3.0 to _bot_elixir_spent!
    assert b._bot_elixir_spent == 0.0
    b.record_ability_spend(3.0)
    assert b._bot_elixir_spent == 3.0


def test_bridge_threat_uids_excludes_free_spawns_and_raises_floor():
    assert BRIDGE_DEFENSE_MIN_ELIXIR == 3.5
    assert BRIDGE_DEFENSE_URGENT_MIN_ELIXIR == 2.0
    f = _frame(500, [
        _unit(1, 0, "Skeleton", 3500, 16500, hp=81),
        _unit(2, 0, "TombstoneHeroSkeleton", 3700, 16500, hp=81),
        _unit(3, 0, "Bat", 3800, 16500, hp=81),
        _unit(4, 0, "Goblin_dummy", 3900, 16500, hp=81),
        _unit(5, 0, "TombstoneHero_Monster_Passive", 3900, 16500, hp=600),
    ], ["Log", "Cannon", "Musketeer", "HogRider"])
    assert bridge_threat_uids(f, 1) == []

    guard = BridgeDefenseGuard()
    guard.observe(tick=500, uids=[99], elixir_milli=2500, has_urgent=False)
    assert guard.should_force(tick=500, gate_wait=True) is False
    guard.observe(tick=500, uids=[99], elixir_milli=2500, has_urgent=True)
    assert guard.should_force(tick=500, gate_wait=True) is True


def test_missing_league2_aliases_resolved_accurately():
    assert canonical_threat_name("BlowdartGoblin") == "DartGoblin"
    assert canonical_threat_name("BlowdartGoblin_EV1") == "DartGoblin"
    assert canonical_threat_name("SkeletonWarrior") == "Guard"
    assert threat_info("TombstoneHero_Monster_Active").cost == 3.0
    assert threat_info("TombstoneHero_Monster_Active").is_spawned is True
    assert threat_info("TombstoneHero_Monster_Active").ignore_alone is False
    assert threat_info("TombstoneHero_Monster_Passive").is_dummy is True


def test_commit_action_syncs_wait_and_slot_overrides():
    b = _bare_bridge()
    b._enhanced_server = True
    b._proc = object()
    sent_ops = []
    b._request = lambda req: (sent_ops.append(req) or {"ok": True})  # type: ignore[method-assign]

    b._last_counter_decision = SimpleNamespace(overrode_model=False, hold=True)
    b._commit_server_action(None, source="wait")
    assert sent_ops[-1] == {"op": "commit_action", "mode": "wait"}

    b._last_counter_decision = SimpleNamespace(overrode_model=True, hold=False)
    b._commit_server_action(Play(2, "Cannon", 9500, 22500, 500), source="act")
    assert sent_ops[-1] == {"op": "commit_action", "mode": "slot", "hand_slot": 2}


def test_no_candidates_preserves_real_running_deficit():
    f = _frame(1000, [_unit(1, 0, "Pekka", 14500, 14500, hp=3900)], ["Cannon", "Musketeer"])
    bundle = extract_threat_bundle(f, team=1)
    dec = choose_counter_candidate(
        tick=1000, bundle=bundle, candidates=[], model_card=None,
        current_elixir=1.5, running_deficit=3.5,
    )
    assert dec.deficit_before == 3.5
    assert dec.deficit_after == 3.5
