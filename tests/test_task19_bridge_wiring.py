"""Task 19 bridge wiring: diag shim, tick phase in context, recorder sidecar."""

from __future__ import annotations

import json
from collections import Counter
from types import SimpleNamespace

from hog26.diag_eval_compat import install, uninstall
from hog26.firstlight_bridge import (
    FirstLightBridge,
    MatchRecorder,
    decision_context,
    write_run_config_json,
)


def _player(crowns):
    return SimpleNamespace(
        team=0, elixir_milli=5000, hand=[], deck=[], next_card="",
        cycle=[], crowns=crowns, tower_hp=[3000, 2000, 4800])


def test_decision_context_crowns_int_and_ot_phase():
    # Live Player.crowns is an int; iterating it used to crash the context.
    frame = SimpleNamespace(
        tick=3700, overtime=False, crowns=[0, 1],
        players=[_player(1), _player(0)], units=[], spells=[])
    ctx = decision_context(frame)
    assert ctx["players"][0]["crowns"] == [1]
    assert ctx["crowns"] == [0, 1]
    assert ctx["phase"] == "overtime" and ctx["overtime"] is True
    reg = decision_context(SimpleNamespace(
        tick=100, overtime=False, crowns=2,
        players=[_player(2)], units=[1], spells=[]))
    assert reg["phase"] == "regulation" and reg["crowns"] == [2]


def test_diag_shim_pops_counter_efficiency():
    seen: dict = {}

    def fake_init(self, *args, **kwargs):
        seen.update(kwargs)
        self.counter_efficiency = bool(kwargs.get("counter_efficiency", False))

    orig = FirstLightBridge.__init__
    FirstLightBridge.__init__ = fake_init  # type: ignore[method-assign]
    try:
        assert install() is True
        assert install() is False  # idempotent
        b = object.__new__(FirstLightBridge)
        b.__init__("spec", gate_bias=0.5, counter_efficiency=False)  # type: ignore[misc]
        assert "counter_efficiency" not in seen  # popped before delegating
        assert seen["gate_bias"] == 0.5
        assert b.counter_efficiency is False
        assert b._counter_efficiency_popped is False
    finally:
        uninstall()
        FirstLightBridge.__init__ = orig  # type: ignore[method-assign]


def test_recorder_persists_run_config_and_final_stats(tmp_path):
    from royaleviser.model import Frame, Player

    def player(team):
        return Player(team=team, elixir_milli=7800, elixir_known=True,
                      hand=["HogRider"], hand_known=True, next_card="Log",
                      cycle=[], deck=["HogRider"], deck_known=True,
                      tower_hp=[3000], tower_max_hp=[3000], king_active=False,
                      crowns=1, evo=[], abilities=[], ability_cooldowns=[], heroes=[])

    def frame(tick, over=False, winner=-1):
        return Frame(tick=tick, tick_ms=tick * 50, units_per_tile=1000,
                     players=[player(0), player(1)], units=[], spells=[],
                     overtime=False, game_over=over, winner=winner,
                     crowns=[1, 0], events=[], meta={}, projectiles=[])

    rec = MatchRecorder(tmp_path)
    cfg = {"gate_bias": 0.5, "fl_commit_sync": True, "fl_hero_coding": "shadow"}
    rec.set_run_config(cfg)
    assert json.loads((tmp_path / "run_config.json").read_text()) == cfg
    rec.start_match()
    assert rec.record_frame(frame(90))
    rec.record_frame(frame(3600, True, 0))
    rec.end_match("us", crowns=[1, 0], ticks=3600, stats=Counter({"acts": 7, "commit_forced": 2}))
    rec.close()
    idx = json.loads((tmp_path / "index.jsonl").read_text().strip())
    assert idx["run_config"] == cfg
    assert idx["final_stats"] == {"acts": 7, "commit_forced": 2}
    match_file = tmp_path / idx["file"]
    first = json.loads(match_file.read_text().splitlines()[0])
    assert first == {"kind": "run_config", "config": cfg}


def test_write_run_config_json_sidecar(tmp_path):
    p = write_run_config_json(tmp_path, {"a": 1})
    assert p.name == "run_config.json" and json.loads(p.read_text()) == {"a": 1}


def test_corrected_deck_tags_role_caps():
    # V4 contract: <=1 hero bit, <=2 evo bits, <=3 role bits total.  Marking
    # both Musketeer and IceGolemite hero + 2 evos made episode start fail.
    from hog26.hero_evo_shadow import corrected_deck_tags

    deck = ["Musketeer", "IceGolemite", "Cannon", "Skeletons", "HogRider"]
    tags = corrected_deck_tags(
        deck, hero_cards={"Musketeer", "IceGolemite"},
        equipped_evo={"Cannon", "Skeletons"},
        has_evo_form_by_name={"Cannon": True, "Skeletons": True})
    assert sum(1 for t in tags if t & 2) == 1  # first hero in deck order
    assert sum(1 for t in tags if t & 1) == 2
    assert sum(bin(t).count("1") for t in tags) <= 3


def test_bridge_phase_at_tick_derived():
    b = object.__new__(FirstLightBridge)
    b._phase_tracker = None
    assert b._phase_at(SimpleNamespace(tick=3599, overtime=False)) == "regulation"
    assert b._phase_at(SimpleNamespace(tick=3600, overtime=False)) == "overtime"
    assert b._phase_at(SimpleNamespace(tick=6000, overtime=False)) == "tiebreak"
