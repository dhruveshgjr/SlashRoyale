"""Fast unit tests for per-match live storage (no simulator/torch needed)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from royaleviser.model import Frame, Player, Unit

from hog26.firstlight_bridge import MatchRecorder, decision_context


def _player(team: int) -> Player:
    return Player(team=team, elixir_milli=7800, elixir_known=True,
                  hand=["HogRider", "Fireball"], hand_known=True,
                  next_card="Log", cycle=["Skeletons"],
                  deck=["HogRider", "Fireball", "Cannon", "Log", "Musketeer",
                        "Skeletons", "IceGolemite", "IceSpirits"],
                  deck_known=True, tower_hp=[3000, 2000, 4800],
                  tower_max_hp=[3000, 3000, 4800], king_active=False, crowns=[1, 0],
                  evo=[], abilities=[], ability_cooldowns=[], heroes=[])


def _frame(tick: int, over: bool = False, winner: int = -1) -> Frame:
    return Frame(tick=tick, tick_ms=tick * 50, units_per_tile=1000,
                 players=[_player(0), _player(1)], units=[], spells=[], overtime=False,
                 game_over=over, winner=winner, crowns=[1, 2], events=[], meta={},
                 projectiles=[])


def _play(tick: int) -> SimpleNamespace:
    return SimpleNamespace(tick=tick, card="HogRider", hand_slot=0, x=1500, y=14500)


def test_every_match_indexed_and_losses_mirrored(tmp_path):
    rec = MatchRecorder(tmp_path)
    rec.start_match()
    assert rec.record_frame(_frame(90))
    rec.record_play(_play(100))
    assert rec.record_frame(_frame(3600, True, 0))
    rec.end_match("us", crowns=(3, 1), ticks=3600)

    rec.start_match()
    rec.record_frame(_frame(90))
    rec.record_play(_play(120))
    rec.record_frame(_frame(2400, True, 1))
    rec.end_match("them", crowns=(1, 3), ticks=2400)
    rec.close()

    index = [json.loads(line) for line in (tmp_path / "index.jsonl").read_text().splitlines()]
    assert [row["outcome"] for row in index] == ["win", "loss"]
    assert [row["frames"] for row in index] == [2, 2]
    assert [row["plays"] for row in index] == [1, 1]
    files = [Path(row["file"]).name for row in index]
    assert all(name.endswith(".jsonl") and not name.endswith(".partial.jsonl") for name in files)
    assert not list((tmp_path / "matches").glob("*.partial.jsonl"))
    assert [p.name for p in (tmp_path / "losses").glob("*.jsonl")] == [files[1]]


def test_play_records_carry_context_and_confirmation(tmp_path):
    frame = _frame(192)
    rec = MatchRecorder(tmp_path)
    rec.start_match()
    rec.record_frame(frame)
    rec.record_play(_play(192), frame=frame, play_id=7)
    rec.confirm_play(7, False, "blocked")
    rec.record_frame(_frame(3600, True, 0))
    rec.end_match("us", crowns=(3, 1), ticks=3600, our_team=0, winner_id=0)
    rec.close()

    rows = [json.loads(line) for line in next((tmp_path / "matches").glob("*.jsonl")).read_text().splitlines()]
    play = next(r for r in rows if r["kind"] == "play")
    result = next(r for r in rows if r["kind"] == "play_result")
    ctx = play["context"]
    assert play["id"] == 7
    assert ctx["players"][0]["elixir"] == 7.8
    assert ctx["players"][0]["hand"] == ["HogRider", "Fireball"]
    assert len(ctx["players"][0]["deck"]) == 8
    assert ctx["players"][0]["tower_hp"] == [3000, 2000, 4800]
    assert result == {"kind": "play_result", "id": 7, "ok": False, "reason": "blocked"}
    idx = json.loads((tmp_path / "index.jsonl").read_text().strip())
    assert idx["our_team"] == 0 and idx["winner_id"] == 0
    assert decision_context(frame)["units"] == 0


def test_interrupted_match_stays_partial(tmp_path):
    rec = MatchRecorder(tmp_path)
    rec.start_match()
    rec.record_frame(_frame(90))
    rec.close()
    partials = list((tmp_path / "matches").glob("*.partial.jsonl"))
    assert len(partials) == 1
    assert not (tmp_path / "index.jsonl").exists()
    assert not list((tmp_path / "losses").glob("*"))


def test_enriched_extraction_opp_play_forms_decision_and_events(tmp_path):
    rec = MatchRecorder(tmp_path)
    rec.start_match()
    rec.set_our_team(0)

    f1 = _frame(100)
    f2_players = [
        _player(0),
        Player(team=1, elixir_milli=4800, elixir_known=True,
               hand=["Log", "Fireball"], hand_known=True,
               next_card="Cannon", cycle=["HogRider"],
               deck=["HogRider", "Fireball", "Cannon", "Log", "Musketeer",
                     "Skeletons", "IceGolemite", "IceSpirits"],
               deck_known=True, tower_hp=[3000, 2000, 4800],
               tower_max_hp=[3000, 3000, 4800], king_active=False, crowns=[1, 0],
               evo=[], abilities=[], ability_cooldowns=[], heroes=[]),
    ]
    evo_unit = Unit(uid=42, team=1, kind=0, name="Skeletons_EV1", x=9000, y=15000,
                    hp=81, max_hp=81, radius=500, flying=False, deploy_ticks=20,
                    stun_ticks=0, target=None, path=[], direction=None, state=0)
    f2 = Frame(tick=105, tick_ms=105 * 50, units_per_tile=1000,
               players=f2_players, units=[evo_unit], spells=[], overtime=False,
               game_over=False, winner=-1, crowns=[1, 2],
               events=[{"name": "test_ev", "tick": 105}], meta={}, projectiles=[])

    assert rec.record_frame(f1)
    assert rec.record_frame(f2)
    dec = {
        "act_serial": 1, "tick": 105, "team": 0, "value": 0.62,
        "gate": 1, "p_wait": 0.2, "p_act": 0.8, "commit_mode": "slot_cell",
        "commit_reason": "tile_adjusted", "executed": True,
    }
    rec.record_play(_play(105), frame=f2, play_id=1, decision=dec)
    rec.confirm_play(1, False, "not_enough_elixir", commit_mode="wait")
    rec.record_decision({
        "act_serial": 2, "tick": 110, "team": 0, "value": 0.55,
        "gate": 1, "commit_mode": "wait", "commit_reason": "dropped", "executed": False,
    })
    rec.end_match("us", crowns=(2, 0), ticks=3600, our_team=0, winner_id=0)
    rec.close()

    rows = [json.loads(line) for line in next((tmp_path / "matches").glob("*.jsonl")).read_text().splitlines()]
    opp_plays = [r for r in rows if r["kind"] == "opp_play"]
    assert len(opp_plays) == 1
    assert opp_plays[0]["team"] == 1
    assert opp_plays[0]["card_left_hand"] == ["HogRider"]
    assert opp_plays[0]["card_entered_hand"] == ["Log"]
    assert opp_plays[0]["elixir_before"] == 7.8
    assert opp_plays[0]["elixir_after"] == 4.8
    assert opp_plays[0]["new_units"][0]["name"] == "Skeletons_EV1"

    evs = [r for r in rows if r["kind"] == "frame_events"]
    assert len(evs) == 1 and evs[0]["events"] == [{"name": "test_ev", "tick": 105}]

    play = next(r for r in rows if r["kind"] == "play")
    assert play["decision"]["value"] == 0.62
    assert play["decision"]["commit_reason"] == "tile_adjusted"

    res = next(r for r in rows if r["kind"] == "play_result")
    assert res["commit_mode"] == "wait" and res["ok"] is False

    dropped = [r for r in rows if r["kind"] == "decision"]
    assert len(dropped) == 1 and dropped[0]["commit_reason"] == "dropped"

    meta = next(r for r in rows if r["kind"] == "match_meta")
    assert meta["opp_plays_detected"] == 1
    assert meta["decisions_logged"] == 1
    assert meta["play_failures"] == 1
    assert meta["frame_events_seen"] == 1
    assert meta["forms_seen"]["1"]["evolved"] == ["Skeletons_EV1"]

    idx = json.loads((tmp_path / "index.jsonl").read_text().strip())
    assert idx["opp_plays_detected"] == 1
    assert idx["decisions_logged"] == 1
    assert idx["play_failures"] == 1
    assert idx["forms_seen"]["1"]["evolved"] == ["Skeletons_EV1"]
    assert len(idx["player_decks"]["0"]) == 8
    assert len(idx["player_decks"]["1"]) == 8

