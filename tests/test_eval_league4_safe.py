"""Phase 2A P0-B: safe evaluator units (no simulator games launched)."""

from types import SimpleNamespace

from hog26.eval_league4_safe import (
    _encode_action,
    build_matrix,
    build_smoke_suite,
    summarize,
    wilson,
)


def test_smoke_suite_pairing_and_seeds():
    suite = build_smoke_suite(["l4_bowler_gs_ram", "l4_goblin_drill"], seed_base=9100)
    assert [(s["seat"], s["opp_bias"], s["seed"]) for s in suite] == [
        (0, 0.50, 9100), (1, 0.80, 9101), (0, 0.50, 9102), (1, 0.80, 9103),
    ]
    assert all(s["decision_ms"] == 500 for s in suite)


def test_wilson_and_summarize():
    lo, hi = wilson(14, 30)
    assert lo < 46.7 < hi
    rows = [
        {"deck": "a", "win": 1, "avg_el": 6.0, "acts": 10, "decisions": 100,
         "lt3_acts": 1, "lt3_decisions": 20, "net_dmg": 500, "mean_step_ms": 40.0},
        {"deck": "a", "win": 0, "avg_el": 5.0, "acts": 12, "decisions": 100,
         "lt3_acts": 3, "lt3_decisions": 20, "net_dmg": -300, "mean_step_ms": 42.0},
    ]
    s = summarize(rows)
    assert s["games"] == 2 and s["wins"] == 1 and s["wr_pct"] == 50.0
    assert s["by_deck"] == {"a": "1W-1L"}
    assert s["lt3_act_rate"] == round(4 / 40, 4)


def test_matrix_labels_synchronization_conditions():
    cells = build_matrix()
    assert len(cells) == 3 * 3 * 2 * 2
    anti = [c for c in cells if c["anti_leak_ticks"] == 40]
    assert all(c["synchronization"] == "requires_synced_bridge" for c in anti)
    assert all(c["recommended_bridge"] == "synced" for c in anti)
    off = [c for c in cells if c["anti_leak_ticks"] == 0]
    assert all(c["synchronization"] == "none_needed" for c in off)
    assert {c["checkpoint"] for c in cells} == {"r2", "r3", "stageC3_upd012"}
    assert {c["gate_bias"] for c in cells} == {0.0, 0.5, 0.8}


def test_encode_action_flip_for_seat1():
    parser = SimpleNamespace(
        ability_buttons=False, n_tile_actions=999,
        encode=lambda slot, gx, gy: slot * 100000 + gx * 100 + gy,
    )
    env = SimpleNamespace(action_parser=parser)
    play = SimpleNamespace(button=None, hand_slot=2, x=1500, y=14500)
    assert _encode_action(env, play, 0) == 2 * 100000 + 1 * 100 + 14
    assert _encode_action(env, play, 1) == 2 * 100000 + 16 * 100 + 17  # 17-1, 31-14
    assert _encode_action(env, None, 0) == 0
