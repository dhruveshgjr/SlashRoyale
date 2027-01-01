"""Network-free unit tests for the ghost-opponent runner (hog26/ghost_runner.py).

No long sim runs: synthetic masks/hands only, plus reconciliation with the
pre-registered config / orientation evidence / pilot outputs when present.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hog26 import ghost_runner as gr
from hog26.replay_corpus import HOG26_SLUGS, slug_to_engine_card

DECK = sorted(slug_to_engine_card(c) for c in HOG26_SLUGS)
CARD_TO_ID = {c: i + 1 for i, c in enumerate(DECK)}


def _script() -> list[dict[str, object]]:
    return [
        {"tick": 100, "card": "Cannon", "x": 9500, "y": 22500},       # red own half
        {"tick": 100, "card": "Musketeer", "x": 9500, "y": 24500},    # same step, second due (legal tile)
        {"tick": 120, "card": "HogRider", "x": 12500, "y": 500},      # red enemy half (illegal)
        {"tick": 140, "card": "IceSpirits", "x": 12500, "y": 31500},  # not in hand
        {"tick": 160, "card": "Fireball", "x": 14500, "y": 24500},    # played later (legal tile)
    ]


def _mask() -> np.ndarray:
    """Own-frame legal mask: NO-OP + all tiles in own half (ty <= 14)."""
    m = np.zeros(1 + 4 * 18 * 32, dtype=np.int8)
    m[0] = 1
    for slot in range(4):
        for ty in range(15):
            for tx in range(18):
                m[_encode(slot, tx, ty)] = 1
    return m


def _encode(slot: int, tx: int, ty: int) -> int:
    return 1 + slot * 576 + ty * 18 + tx


def test_coordinate_transform_both_recorded_sides() -> None:
    # Recorded red own-half (y >= 17000) -> legal red own-frame y <= 14.
    assert gr.red_action_tile("red", 9500, 22500) == (8, 9)
    assert gr.red_action_tile("red", 9500, 14500) == (8, 17)  # enemy half -> own-frame y > 14
    # Recorded blue own-half (y <= 14000) -> identity into red own-frame y <= 14.
    assert gr.red_action_tile("blue", 9500, 6500) == (9, 6)
    assert gr.red_action_tile("blue", 12500, 24500) == (12, 24)  # enemy half -> y > 14
    with pytest.raises(ValueError):
        gr.red_action_tile("red", 19000, 500)


def test_ghost_deck_and_archetype() -> None:
    script = [{"card": c, "tick": i * 10, "x": 5000, "y": 14500} for i, c in enumerate(DECK)]
    assert gr.ghost_deck_from_script(script) == DECK
    assert gr.script_archetype(script) == "Hog Cycle"
    assert gr.script_archetype([{"card": c, "tick": 0, "x": 5000, "y": 14500}
                                for c in ("RoyalHogs", "Fireball", "Zap", "Skeletons",
                                          "IceGolemite", "Musketeer", "Cannon", "Log")]) == "Royal Hogs"
    with pytest.raises(AssertionError):
        gr.ghost_deck_from_script(script[:7])


def test_scheduler_due_same_step_and_skips() -> None:
    sched = gr.GhostScheduler(_script(), "red")
    mask = _mask()
    hand = ["Cannon", "Musketeer", "HogRider", "Fireball"]  # IceSpirits absent
    # Tick 100: two due steps; first played, second skipped_same_step.
    due = sched.due(100)
    assert [s["card"] for s in due] == ["Cannon", "Musketeer"]
    a = sched.decide(due, hand, mask, CARD_TO_ID, _encode)
    assert a == _encode(0, 8, 9)
    assert (sched.n_played, sched.n_skipped_same_step) == (1, 1)
    # Tick 120: HogRider at y=500 -> own-frame (17-0, 31-0)=(17,31) illegal.
    due = sched.due(120)
    assert sched.decide(due, hand, mask, CARD_TO_ID, _encode) == 0
    assert sched.n_skipped_illegal == 1
    # Tick 140: IceSpirits not in hand.
    assert sched.decide(sched.due(140), hand, mask, CARD_TO_ID, _encode) == 0
    assert sched.n_skipped_not_in_hand == 1
    # Tick 160: Fireball in hand, legal -> played.
    assert sched.decide(sched.due(160), hand, mask, CARD_TO_ID, _encode) == _encode(3, 3, 7)
    assert (sched.n_played, sched.cursor, sched.n_unprocessed_after_gameover) == (2, 5, 0)
    # Skipped steps never retried.
    assert sched.due(9999) == []


def test_scheduler_recorded_blue_rotation() -> None:
    script = [{"tick": 10, "card": "Cannon", "x": 9500, "y": 6500}]
    sched = gr.GhostScheduler(script, "blue")
    a = sched.decide(sched.due(10), ["Cannon"], _mask(), CARD_TO_ID, _encode)
    assert a == _encode(0, 9, 6)  # identity into red own frame (y <= 14 legal)


def test_pilot_config_and_evidence_reconcile() -> None:
    out = gr.default_out()
    cfg_path, ev_path = out / "PILOT_CONFIG.json", out / "ORIENTATION_VALIDATION.json"
    if not cfg_path.is_file() or not ev_path.is_file():
        pytest.skip("pilot config / orientation evidence not present")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    ev = json.loads(ev_path.read_text(encoding="utf-8"))
    assert cfg["config_seed"] == 20261226
    assert cfg["n_battles"] == len(cfg["battles"]) == 76
    assert [b["pilot_id"] for b in cfg["battles"]] == list(range(76))
    assert [b["seed"] for b in cfg["battles"]] == list(range(80000, 80076))
    assert all(len(b["ghost_deck"]) == 8 for b in cfg["battles"])
    assert sum(1 for b in cfg["battles"] if b["group"] == "hog26") == 40
    assert sum(1 for b in cfg["battles"] if b["group"].startswith("weak:")) == 36
    assert ev["passed"] is True
    assert ev["legal_y_range"] == [0, 14]
    assert ev["recorded_red_check"]["enemy_half_legal"] == 0
    assert ev["recorded_blue_check"]["enemy_half_legal"] == 0


@pytest.mark.parametrize("raw,expected", [
    ("HogRider", "HogRider"),
    ("Furnace", "FirespiritHut"),
    ("NightWitch", "DarkWitch"),
    ("Sparky", "ZapMachine"),
    ("Executioner", "AxeMan"),
    ("Lumberjack", "RageBarbarian"),
    ("Archers", "Archer"),
    ("Guards", "SkeletonWarriors"),
    ("SkeletonBarrel", "SkeletonBalloon"),
    ("DartGoblin", "BlowdartGoblin"),
    ("EliteBarbarians", "AngryBarbarians"),
    ("FlyingMachine", "DartBarrell"),
    ("CannonCart", "MovingCannon"),
    ("Bandit", "Assassin"),
    ("ElixirCollector", "Elixir Collector"),
    ("WallBreakers", "Wallbreakers"),
    ("BarbarianBarrel", "BarbLog"),
    ("FireSpirit", "FireSpirits"),
    ("GiantSnowball", "Snowball"),
    ("HealSpirit", "Heal"),
    ("MotherWitch", "WitchMother"),
    ("Zappies", "MiniSparkys"),
    ("RoyalGhost", "Ghost"),
    ("MagicArcher", None),
    ("RuneGiant", None),
    ("SpiritEmpress", None),
    ("Void", None),
])
def test_engine_card_name_mapping(raw: str, expected: str | None) -> None:
    assert gr.map_ghost_card_name(raw) == expected


def test_map_ghost_script_unsupported() -> None:
    script = [{"tick": 10, "card": "GiantSnowball", "x": 5000, "y": 14500}]
    mapped, resolved, unsup = gr.map_ghost_script(script)
    assert mapped == [{"tick": 10, "card": "Snowball", "x": 5000, "y": 14500}]
    assert resolved == {"GiantSnowball": "Snowball"} and unsup == []
    bad = script + [{"tick": 20, "card": "Void", "x": 5000, "y": 14500}]
    mapped, _, unsup = gr.map_ghost_script(bad)
    assert mapped is None and unsup == ["Void"]


def test_infer_order_fifo_queue() -> None:
    deck = sorted(DECK)
    # Repeat at distance 4 is feasible under the FIFO queue (played card returns after 4 plays).
    ok_seq = list(deck) + [deck[0]]  # D0 returns at distance 8, all 8 cards appear
    got = gr.infer_order(ok_seq)
    assert got["order"][:4] == ok_seq[:4]
    assert sorted(got["order"]) == deck
    assert gr.queue_cycle_ok(got["order"], ok_seq)
    # Repeat at distance < 4 is impossible (with all 8 cards present).
    bad = [deck[0], deck[1], deck[2], deck[0], deck[4], deck[5], deck[6], deck[7]]
    assert gr.infer_order(bad) == {}
    assert gr.infer_order([deck[0], deck[0]]) == {}
    assert gr.infer_deck_order(deck, ok_seq)[0] == got["order"]
    assert gr.infer_deck_order(deck, bad) == (None, 0)


def test_fifo_probe_reproduces_engine_observed_hand_and_next() -> None:
    deck = list(gr.FIFO_PROBE_DECK)
    order = list(deck)  # engine's ShuffleMode.NONE deck order in the probe
    # Simulate queue over the probe sequence and compare to engine-observed hands/next.
    from collections import deque
    hand, queue = list(order[:4]), deque(order[4:])
    expected = [
        (1, "IceSpirits", ["Skeletons", "SpearGoblins", "Goblins", "FireSpirits"], "Bats"),
        (0, "Skeletons", ["Bats", "SpearGoblins", "Goblins", "FireSpirits"], "Archer"),
        (0, "Bats", ["Archer", "SpearGoblins", "Goblins", "FireSpirits"], "Knight"),
        (0, "Archer", ["Knight", "SpearGoblins", "Goblins", "FireSpirits"], "IceSpirits"),
    ]
    for slot, card, eng_hand, eng_next in expected:
        assert hand[slot] == card
        queue.append(card)
        hand[slot] = queue.popleft()
        assert hand == eng_hand and queue[0] == eng_next
    assert queue[0] == "IceSpirits" != deck[0]  # FIFO, not ring
    probe_seq = ["IceSpirits", "Skeletons", "Bats", "Archer", "SpearGoblins", "Goblins", "FireSpirits", "Knight"]
    got = gr.infer_order(probe_seq)
    assert got["order"][:4] == probe_seq[:4]
    assert gr.queue_cycle_ok(got["order"], probe_seq)


def test_pilot_v2_config_reconciles_with_b2() -> None:
    v2_path, b2_path = gr.default_out_v2() / "PILOT_CONFIG.json", gr.default_out() / "PILOT_CONFIG.json"
    if not v2_path.is_file() or not b2_path.is_file():
        pytest.skip("v2 config not present")
    v2 = json.loads(v2_path.read_text(encoding="utf-8"))
    b2 = json.loads(b2_path.read_text(encoding="utf-8"))
    assert v2["n_battles"] == 76
    assert [(b["pilot_id"], b["source_battle_id"], b["seed"], b["group"]) for b in v2["battles"]] == [
        (b["pilot_id"], b["source_battle_id"], b["seed"], b["group"]) for b in b2["battles"]
    ]
    a = v2["audit"]
    assert a["supported_rows"] == 73 and a["unsupported_rows_total"] == 3
    assert a["order_consistent"] == 4 and a["no_consistent_order"] == 69
    assert all(len(b["mapped_deck"]) == 8 or b["skip_reason"] == "unsupported_deck" for b in v2["battles"])


def test_orientation_inference_low_high_ambiguous_and_spell_exclusion() -> None:
    # Low-y own: 5 non-spell placements in y<16000 -> identity transform.
    low = [{"tick": i * 10, "card": "Cannon", "x": 9500, "y": 5000 + i * 1000} for i in range(5)]
    got_low = gr.infer_orientation(low)
    assert got_low["own_low"] is True and got_low["low"] == 5 and got_low["high"] == 0
    assert got_low["ambiguous"] is False and got_low["first5_own_half"] == 5
    assert gr.own_frame_tile_v4(True, 9500, 5000) == (9, 5)
    # High-y own: 5 non-spell placements in y>=16000 -> 180-degree rotation.
    high = [{"tick": i * 10, "card": "Cannon", "x": 9500, "y": 20000 + i * 1000} for i in range(5)]
    got_high = gr.infer_orientation(high)
    assert got_high["own_low"] is False and got_high["low"] == 0 and got_high["high"] == 5
    assert got_high["ambiguous"] is False and got_high["first5_own_half"] == 5
    assert gr.own_frame_tile_v4(False, 9500, 25000) == (8, 6)
    # Spell exclusion: 5 fireball placements in low y must not sway majority of high-y troops.
    mixed = [{"tick": i * 10, "card": "Fireball", "x": 9500, "y": 5000} for i in range(5)] + high
    got_mixed = gr.infer_orientation(mixed)
    assert got_mixed["n_non_spell"] == 5 and got_mixed["own_low"] is False and got_mixed["high"] == 5
    # Ambiguous: too few non-spell steps or majority margin < 20%.
    assert gr.infer_orientation(high[:3])["ambiguous"] is True
    tied = [{"tick": i * 10, "card": "Cannon", "x": 9500, "y": 5000 if i < 5 else 25000} for i in range(10)]
    assert gr.infer_orientation(tied)["margin"] == 0.0 and gr.infer_orientation(tied)["ambiguous"] is True


def test_pilot_v4_config_reconciles_with_b2() -> None:
    v4_path, b2_path = gr.default_out_v4() / "PILOT_CONFIG.json", gr.default_out() / "PILOT_CONFIG.json"
    if not v4_path.is_file() or not b2_path.is_file():
        pytest.skip("v4 config not present")
    v4 = json.loads(v4_path.read_text(encoding="utf-8"))
    b2 = json.loads(b2_path.read_text(encoding="utf-8"))
    assert v4["n_battles"] == 76
    assert [(b["pilot_id"], b["source_battle_id"], b["seed"], b["group"]) for b in v4["battles"]] == [
        (b["pilot_id"], b["source_battle_id"], b["seed"], b["group"]) for b in b2["battles"]
    ]
    assert v4["audit"] == {"unsupported_deck": 3, "orientation_low": 35, "orientation_high": 38,
                           "orientation_ambiguous": 0, "consistent_and_unambiguous": 73}
    for b in v4["battles"]:
        if b["skip_reason"] is None:
            assert b["orientation"]["ambiguous"] is False
            assert gr.queue_cycle_ok(b["red_order"], [s["card"] for s in b["mapped_script"]])


def test_pilot_v3_config_reconciles_with_b2() -> None:
    v3_path, b2_path = gr.default_out_v3() / "PILOT_CONFIG.json", gr.default_out() / "PILOT_CONFIG.json"
    if not v3_path.is_file() or not b2_path.is_file():
        pytest.skip("v3 config not present")
    v3 = json.loads(v3_path.read_text(encoding="utf-8"))
    b2 = json.loads(b2_path.read_text(encoding="utf-8"))
    assert v3["n_battles"] == 76
    assert [(b["pilot_id"], b["source_battle_id"], b["ghost_recorded_side"], b["seed"], b["group"]) for b in v3["battles"]] == [
        (b["pilot_id"], b["source_battle_id"], b["ghost_recorded_side"], b["seed"], b["group"]) for b in b2["battles"]
    ]
    a = v3["audit"]
    assert (a["unsupported_rows"], a["supported_rows"], a["order_consistent"], a["no_consistent_order"]) == (3, 73, 73, 0)
    for b in v3["battles"]:
        if b["skip_reason"] is None:
            assert gr.queue_cycle_ok(b["red_order"], [s["card"] for s in b["mapped_script"]])
    ev_path = gr.default_out_v3() / "CYCLE_VALIDATION.json"
    if ev_path.is_file():
        ev = json.loads(ev_path.read_text(encoding="utf-8"))
        assert ev["all_agree"] is True and ev["fifo_distinguished_from_ring"] is True


def test_pilot_stats_matches_report_if_present() -> None:
    out = gr.default_out()
    stats_path, report_path = out / "pilot_stats.json", out / "PILOT_REPORT.md"
    if not stats_path.is_file() or not report_path.is_file():
        pytest.skip("pilot outputs not present")
    s = json.loads(stats_path.read_text(encoding="utf-8"))
    text = report_path.read_text(encoding="utf-8")
    assert s["completed"] + s["errors"] == 76
    assert s["verdict"] == "NO-GO"
    assert s["any_stop_fired"] is True
    assert s["pre_registered_rule"] in text
    assert s["verdict_arithmetic"] in text
    assert s["verdict"] in text
