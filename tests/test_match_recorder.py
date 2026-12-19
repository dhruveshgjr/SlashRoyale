"""Fast unit tests for per-match live storage (no simulator/torch needed)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from royaleviser.model import Frame, Player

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
