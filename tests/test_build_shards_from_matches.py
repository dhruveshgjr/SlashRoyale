"""Fast tests for the detailed decisions export (no simulator/torch needed)."""

from __future__ import annotations

import base64
import json

import msgspec
from royaleviser.model import Frame, Player, encode_frame, scalar_of

from hog26.build_shards_from_matches import export_decisions, load_matches, slug


def _frame() -> Frame:
    def player(team: int) -> Player:
        return Player(team=team, elixir_milli=9000, elixir_known=True,
                      hand=["HogRider", "Fireball"], hand_known=True,
                      next_card="Log", cycle=["Skeletons"],
                      deck=["HogRider", "Fireball", "Cannon", "Log", "Musketeer",
                            "Skeletons", "IceGolemite", "IceSpirits"],
                      deck_known=True, tower_hp=[3000, 2500, 4800],
                      tower_max_hp=[3000, 3000, 4800], king_active=False,
                      crowns=[0, 0], evo=[], abilities=[], ability_cooldowns=[],
                      heroes=[])
    return Frame(tick=200, tick_ms=10000, units_per_tile=1000,
                 players=[player(0), player(1)], units=[], spells=[], overtime=False,
                 game_over=False, winner=-1, crowns=[0, 0], events=[], meta={},
                 projectiles=[])


def test_slug_mapping():
    assert slug("HogRider") == "hog-rider"
    assert slug("IceSpirits") == "ice-spirit"
    assert slug("TheLog") == "the-log"


def test_detailed_decisions_export(tmp_path):
    frame = _frame()
    frame_json = msgspec.json.encode({
        "kind": "frame", "tick": frame.tick,
        "msgpack_b64": base64.b64encode(encode_frame(frame)).decode(),
    }, enc_hook=scalar_of).decode()
    plays = [
        json.dumps({"kind": "play", "id": 1, "tick": 200, "card": "HogRider",
                    "hand_slot": 0, "x": 1500, "y": 14500,
                    "context": {
                        "players": [
                            {"team": 0, "elixir": 9.0, "hand": ["HogRider", "Fireball"],
                             "deck": ["HogRider"] * 8, "cycle": ["Skeletons"],
                             "next": "Log", "crowns": [0, 0], "tower_hp": [3000, 2500, 4800]},
                            {"team": 1, "elixir": 8.0, "hand": ["Golem"], "deck": ["Golem"] * 8,
                             "cycle": [], "next": "Zap", "crowns": [0, 0],
                             "tower_hp": [3000, 3000, 4800]},
                        ],
                        "units": 6, "spells": 1, "overtime": False,
                    }}),
        json.dumps({"kind": "play_result", "id": 1, "ok": False, "reason": "blocked"}),
    ]
    (tmp_path / "matches").mkdir()
    (tmp_path / "matches" / "m1.jsonl").write_text("\n".join([frame_json, *plays]) + "\n")
    (tmp_path / "index.jsonl").write_text(json.dumps({
        "id": "m1", "outcome": "loss", "winner_id": 1, "our_team": 0,
        "crowns": [1, 3], "ticks": 3600, "file": "matches/m1.jsonl",
    }) + "\n")

    loaded = load_matches(tmp_path)
    report = export_decisions(tmp_path, loaded)
    rows = [json.loads(line) for line in (tmp_path / "training" / "decisions.jsonl").read_text().splitlines()]
    assert report["decisions"] == 1 and report["labels"] == {"loss": 1}
    row = rows[0]
    assert row["card"] == "HogRider" and row["made"] is False and row["reason"] == "blocked"
    assert row["elixir_before"] == 9.0 and row["hand_before"] == ["HogRider", "Fireball"]
    assert row["opp_elixir_before"] == 8.0 and row["units_before"] == 6
    assert row["final_crowns"] == [1, 3] and row["label"] == "loss"
