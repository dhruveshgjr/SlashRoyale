"""Bridge-pressure timing override.

The live audit (hero_audit_30, 18 games) found the bot's natural play cadence
is ~61 ticks while a bridge-deployed threat reaches a tower in ~30-40 ticks.
The fix is a *timing-only* override: on a fresh bridge threat the guard asks
the caller to replay the model's own forced-ACT argmax immediately.  These
tests pin that contract and make sure it cannot spam or fire on harmless
states.
"""

from __future__ import annotations

from types import SimpleNamespace

from hog26.firstlight_bridge import (
    BridgeDefenseGuard,
    bridge_threat_uids,
)


def _guard() -> BridgeDefenseGuard:
    return BridgeDefenseGuard(15, per_threat_ticks=60)


def test_fires_on_a_fresh_threat_in_the_zone() -> None:
    g = _guard()
    g.observe(tick=100, uids=["u1"], elixir_milli=6000)
    assert g.should_force(tick=102, gate_wait=True) is True


def test_does_not_fire_when_the_model_already_acted() -> None:
    g = _guard()
    g.observe(tick=100, uids=["u1"], elixir_milli=6000)
    assert g.should_force(tick=102, gate_wait=False) is False


def test_does_not_fire_below_the_elixir_floor() -> None:
    g = _guard()
    g.observe(tick=100, uids=["u1"], elixir_milli=1500)
    assert g.should_force(tick=102, gate_wait=True) is False


def test_global_cooldown_bounds_the_extra_play_rate() -> None:
    g = _guard()
    g.observe(tick=100, uids=["u1"], elixir_milli=6000)
    g.mark_fired(tick=102)
    g.observe(tick=110, uids=["u2"], elixir_milli=6000)
    # u2 is fresh but only 8 ticks after the last override.
    assert g.should_force(tick=110, gate_wait=True) is False
    g.observe(tick=117, uids=["u2"], elixir_milli=6000)
    assert g.should_force(tick=117, gate_wait=True) is True


def test_one_shot_per_threat_until_its_rearm_delay() -> None:
    g = _guard()
    g.observe(tick=100, uids=["u1"], elixir_milli=6000)
    g.mark_fired(tick=102)
    # Same uid stays in the zone: no re-fire for 60 ticks.
    g.observe(tick=140, uids=["u1"], elixir_milli=6000)
    assert g.should_force(tick=140, gate_wait=True) is False
    g.observe(tick=163, uids=["u1"], elixir_milli=6000)
    assert g.should_force(tick=163, gate_wait=True) is True


def test_does_not_stack_on_a_just_submitted_play() -> None:
    g = _guard()
    g.observe(tick=100, uids=["u1"], elixir_milli=6000)
    assert g.should_force(tick=102, gate_wait=True, last_play_tick=98) is False
    assert g.should_force(tick=110, gate_wait=True, last_play_tick=98) is True


def test_zero_disables_completely() -> None:
    g = BridgeDefenseGuard(0)
    g.observe(tick=100, uids=["u1"], elixir_milli=10000)
    assert g.should_force(tick=102, gate_wait=True) is False


def test_reset_clears_armed_state() -> None:
    g = _guard()
    g.observe(tick=100, uids=["u1"], elixir_milli=6000)
    g.mark_fired(tick=102)
    g.reset()
    g.observe(tick=200, uids=["u1"], elixir_milli=6000)
    assert g.should_force(tick=200, gate_wait=True) is True


def _unit(uid, team, kind, y, hp=100):
    return SimpleNamespace(uid=uid, team=team, kind=kind, y=y, hp=hp)


def test_threat_detector_only_flags_enemy_troops_at_the_bridge() -> None:
    frame = SimpleNamespace(units=[
        _unit("enemy_at_bridge", 1, 0, 18000),   # team-0 seat: threat (y<=20000)
        _unit("enemy_in_back", 1, 0, 31000),     # still in enemy back: not yet
        _unit("enemy_building", 1, 1, 18000),    # deployable building (e.g. Drill)
        _unit("enemy_tower", 1, 2, 18000),       # towers are never threats
        _unit("dead", 1, 0, 18000, hp=0),        # dead unit
        _unit("mine", 0, 0, 18000),              # our own troop
    ])
    assert bridge_threat_uids(frame, 0) == ["enemy_at_bridge", "enemy_building"]


def test_threat_detector_mirrors_for_the_bottom_seat() -> None:
    frame = SimpleNamespace(units=[
        _unit("bottom_threat", 0, 0, 14000),     # team-1 seat: threat (y>=12000)
        _unit("bottom_back", 0, 0, 1000),        # still far away
    ])
    assert bridge_threat_uids(frame, 1) == ["bottom_threat"]
