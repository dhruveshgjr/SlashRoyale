"""Phase 2A P0-A: recurrent action-history synchronization tests.

Uses bare instances (``object.__new__``) with only the attributes the
parent conversion path touches, stdlib fakes, and a recording ``_request``
stub.  No server subprocess, no model, no live device.
"""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

from hog26.firstlight_bridge import Play
from hog26.synced_firstlight_bridge import SyncedFirstLightBridge, decide_commit

HOG_ID, MUSK_ID, CANNON_ID, LOG_ID = 26000021, 26000014, 27000000, 28000011


def _act(slot: int, card_id: int, gx: int, gy: int) -> dict:
    return {"kind": "play_card", "hand_slot": slot, "card_id": card_id,
            "target_grid": [gx, gy], "target_kind": "grid"}


def _play(slot: int, card: str, gx: int, gy: int, tick: int = 500) -> Play:
    return Play(slot, card, gx * 1000 + 500, gy * 1000 + 500, tick)


# -- pure decision table -----------------------------------------------------

def test_wait_plus_no_override_no_commit():
    assert decide_commit([], True, None) is None


def test_wait_plus_forced_hog_commits_forced():
    assert decide_commit([], True, _play(0, "HogRider", 1, 14)) == ("forced", None, "forced_act")


def test_act_plus_bridge_drop_commits_wait():
    assert decide_commit([_act(0, HOG_ID, 1, 14)], False, None) == ("wait", None, "dropped")


def test_act_plus_successful_matching_play_no_commit():
    assert decide_commit([_act(0, HOG_ID, 1, 14)], False, _play(0, "HogRider", 1, 14)) is None


def test_act_plus_different_slot_commits_slot():
    out = decide_commit([_act(0, HOG_ID, 1, 14)], False, _play(2, "Cannon", 9, 9))
    assert out == ("slot", 2, "slot_substituted")


def test_act_plus_adjusted_tile_commits_slot():
    out = decide_commit([_act(1, CANNON_ID, 9, 9)], False, _play(1, "Cannon", 5, 9))
    assert out == ("slot_cell", 1, "tile_adjusted")


def test_ability_only_drop_no_commit():
    m = [{"kind": "activate_ability", "ability_id": "Musketeer_hero_Ability"}]
    assert decide_commit(m, False, None) is None


# -- bare-instance integration through the real parent conversion ------------

def _bare_bridge(*, resp: dict, elixir_milli: int = 9000, units=(), hand=None):
    b = object.__new__(SyncedFirstLightBridge)
    b._synced = True
    b._last_act_resp = resp
    b._act_serial = 1
    b._commit_pending_serial = 1
    b._play_act_serial = {}
    b.specs = {
        HOG_ID: {"name": "HogRider", "cost": 4.0, "kind": "troop"},
        MUSK_ID: {"name": "Musketeer", "cost": 4.0, "kind": "troop"},
        CANNON_ID: {"name": "Cannon", "cost": 3.0, "kind": "building"},
        LOG_ID: {"name": "Log", "cost": 2.0, "kind": "spell"},
    }
    b.footprints = {CANNON_ID: (3, 3, 0.0, 0.0)}
    b._pending = []
    b._refused_slot_until = {}
    b._last_tick = 500
    b._last_play_tick = None
    _plane = [[True] * 18 for _ in range(32)]
    b._last_mask_entries = {s: {"row_major": _plane} for s in ("0", "1", "2", "3")}
    b.stats = Counter()
    sent: list[dict] = []

    def fake_request(payload):
        sent.append(dict(payload))
        return {"ok": True}

    b._request = fake_request  # instance stub (test isolation only)
    frame = SimpleNamespace(
        tick=500, units=list(units),
        players=[SimpleNamespace(team=0, elixir_milli=elixir_milli,
                                 hand=list(hand or ["HogRider", "Musketeer", "Cannon", "Log"]))],
    )
    return b, frame, sent


def _resp(actions, gate):
    return {"ok": True, "actions": actions, "debug": {"gate": gate}}


def test_model_wait_forced_hog_commits_forced_and_never_resets():
    b, frame, sent = _bare_bridge(resp=_resp([], 0))
    play = b._actions_to_play(frame, 0, [_act(0, HOG_ID, 1, 14)])
    assert play is not None and play.card == "HogRider"
    assert sent == [{"op": "commit_action", "mode": "forced"}]
    assert all(p["op"] == "commit_action" for p in sent)  # no start/end/reset ops
    assert b.stats["commit_forced"] == 1


def test_model_act_matching_play_no_commit():
    b, frame, sent = _bare_bridge(resp=_resp([_act(0, HOG_ID, 1, 14)], 1))
    play = b._actions_to_play(frame, 0, [_act(0, HOG_ID, 1, 14)])
    assert play is not None
    assert sent == []


def test_model_act_elixir_drop_commits_wait():
    b, frame, sent = _bare_bridge(resp=_resp([_act(0, HOG_ID, 1, 14)], 1), elixir_milli=1000)
    play = b._actions_to_play(frame, 0, [_act(0, HOG_ID, 1, 14)])
    assert play is None  # parent elixir-sanity drop
    assert sent == [{"op": "commit_action", "mode": "wait"}]


def test_building_tile_nudge_commits_slot():
    king = SimpleNamespace(uid=99, team=1, kind=2, name="KingTower", x=9500, y=9500, hp=3000)
    b, frame, sent = _bare_bridge(resp=_resp([_act(2, CANNON_ID, 9, 9)], 1), units=[king])
    play = b._actions_to_play(frame, 0, [_act(2, CANNON_ID, 9, 9)])
    assert play is not None
    assert (play.x // 1000, play.y // 1000) != (9, 9)  # nudged off the king footprint
    gx, gy = play.x // 1000, play.y // 1000
    assert sent == [{"op": "commit_action", "mode": "slot_cell", "hand_slot": 2,
                     "target_cell": gy * 18 + gx}]
    assert b.stats["commit_slot_cell"] == 1
    assert b.stats.get("commit_tile_approx", 0) == 0


def test_refusal_while_same_batch_commits_wait():
    b, frame, sent = _bare_bridge(resp=_resp([_act(0, HOG_ID, 1, 14)], 1))
    play = b._actions_to_play(frame, 0, [_act(0, HOG_ID, 1, 14)])
    assert play is not None and sent == []
    b.sent(False, play)
    assert sent == [{"op": "commit_action", "mode": "wait"}]
    assert b.stats["commit_refused"] == 1
    assert b._pending == []  # parent rollback still applied


def test_refusal_after_newer_act_is_not_committed():
    b, frame, sent = _bare_bridge(resp=_resp([_act(0, HOG_ID, 1, 14)], 1))
    play = b._actions_to_play(frame, 0, [_act(0, HOG_ID, 1, 14)])
    b._act_serial = 2  # a newer act overwrote the server batch
    b.sent(False, play)
    assert sent == []
    assert b.stats["refusal_commit_missed"] == 1


def test_unsynced_bridge_never_commits():
    b, frame, sent = _bare_bridge(resp=_resp([], 0))
    b._synced = False
    play = b._actions_to_play(frame, 0, [_act(0, HOG_ID, 1, 14)])
    assert play is not None
    assert sent == []
