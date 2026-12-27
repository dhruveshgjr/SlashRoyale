from __future__ import annotations

from types import SimpleNamespace

from hog26.hero_ability import HeroAbilityTapper


def _unit(uid, name, team, y, hp=1000.0, max_hp=1000.0, kind=0, age_ms=1000):
    return SimpleNamespace(uid=uid, name=name, team=team, y=y, x=9000.0,
                           hp=hp, max_hp=max_hp, kind=kind, age_ms=age_ms)


def _frame(tick, elixir, units, team=0):
    players = [SimpleNamespace(elixir_milli=0), SimpleNamespace(elixir_milli=0)]
    players[team].elixir_milli = int(round(elixir * 1000))
    return SimpleNamespace(tick=tick, players=players, units=units, game_over=False, winner=-1)


def test_min_elixir_override_blocks_all_paths_below_floor() -> None:
    # Priority tank (Golem) within range: blocked at 7.9, fires at 8.0.
    t = HeroAbilityTapper(mode="auto", min_elixir=8.0, runner=lambda _c: None, log=lambda _m: None)
    t.set_in_battle(True)
    f_low = _frame(100, 7.9, [
        _unit(1, "MusketeerHero", 0, 8000.0),
        _unit(2, "Golem", 1, 13000.0),
    ])
    assert t.decide(f_low, 0)[0] is False
    f_ok = _frame(120, 8.0, [
        _unit(1, "MusketeerHero", 0, 8000.0),
        _unit(2, "Golem", 1, 13000.0),
    ])
    fired, req = t.decide(f_ok, 0)
    assert fired is True and req is not None and req.elixir == 8.0

    # Bridge defender: blocked at 7.9, fires at 8.0.
    t2 = HeroAbilityTapper(mode="tactical", min_elixir=8.0, runner=lambda _c: None, log=lambda _m: None)
    t2.set_in_battle(True)
    assert t2.decide(_frame(100, 7.9, [
        _unit(10, "MusketeerHero", 0, 15000.0, 700.0, 1000.0),
        _unit(11, "Archer", 1, 17000.0),
    ]), 0)[0] is False
    assert t2.decide(_frame(120, 8.0, [
        _unit(10, "MusketeerHero", 0, 15000.0, 700.0, 1000.0),
        _unit(11, "Archer", 1, 17000.0),
    ]), 0)[0] is True

    # Crowd: blocked at 7.9, fires at 8.0.
    t3 = HeroAbilityTapper(mode="tactical", min_elixir=8.0, runner=lambda _c: None, log=lambda _m: None)
    t3.set_in_battle(True)
    crowd_units = [
        _unit(20, "MusketeerHero", 0, 8000.0),
        _unit(21, "Knight", 1, 11000.0),
        _unit(22, "Knight", 1, 11500.0),
    ]
    assert t3.decide(_frame(100, 7.9, crowd_units), 0)[0] is False
    assert t3.decide(_frame(120, 8.0, crowd_units), 0)[0] is True


def test_min_elixir_override_gates_brain_emit() -> None:
    class _FakeBridge:
        def __init__(self):
            self.emits = [{"ability_id": "MusketeerHero"}]

        def consume_ability_emits(self):
            out = self.emits
            self.emits = []
            return out

    t = HeroAbilityTapper(mode="auto", min_elixir=8.0, runner=lambda _c: None, log=lambda _m: None)
    t.set_in_battle(True)
    f_low = _frame(100, 7.9, [_unit(1, "MusketeerHero", 0, 8000.0), _unit(2, "Golem", 1, 13000.0)])
    assert t.on_frame(f_low, _FakeBridge(), team=0, allow_auto=False) is None

    f_ok = _frame(120, 8.0, [_unit(1, "MusketeerHero", 0, 8000.0), _unit(2, "Golem", 1, 13000.0)])
    req = t.on_frame(f_ok, _FakeBridge(), team=0, allow_auto=False)
    assert req is not None and req.reason.startswith("brain:")
