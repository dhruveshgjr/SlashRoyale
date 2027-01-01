from __future__ import annotations

from types import SimpleNamespace

from hog26.hero_ability import HeroAbilityTapper


def _unit(uid, name, team, y, x=9000.0, hp=1000.0, max_hp=1000.0, kind=0, age_ms=1000):
    return SimpleNamespace(uid=uid, name=name, team=team, y=y, x=x,
                           hp=hp, max_hp=max_hp, kind=kind, age_ms=age_ms)


def _frame(tick, elixir, units, team=0, hand=()):
    players = [SimpleNamespace(elixir_milli=0), SimpleNamespace(elixir_milli=0)]
    players[team].elixir_milli = int(round(elixir * 1000))
    f = SimpleNamespace(tick=tick, players=players, units=units, game_over=False, winner=-1)
    for p in players:
        p.hand = list(hand) if p is players[team] else []
    return f


def _pull_units():
    # Hero at y=8.0, Golem at y=13.0 -> turret spawn at y=10.5 (ahead 5.0,
    # d_spawn=2.5, eta=2.5/0.9=2.78 s -> valid T0 pull).
    return [
        _unit(1, "MusketeerHero", 0, 8000.0),
        _unit(2, "Golem", 1, 13000.0, hp=4000.0, max_hp=4000.0),
    ]


def test_visible_and_effective_elixir_floor() -> None:
    t = HeroAbilityTapper(mode="auto", min_elixir=8.0, runner=lambda _c: None, log=lambda _m: None)
    t.set_in_battle(True)
    assert t.decide(_frame(100, 7.9, _pull_units()), 0)[0] is False
    fired, req = t.decide(_frame(120, 8.0, _pull_units()), 0)
    assert fired is True and req is not None
    assert req.elixir == 8.0
    assert req.reason.startswith("pull:Golem")

    # Pending card spend makes 8.0 visible only 5.0 effective -> blocked.
    t2 = HeroAbilityTapper(mode="tactical", min_elixir=8.0, runner=lambda _c: None, log=lambda _m: None)
    t2.set_in_battle(True)
    t2.note_card_play(100, 3.0)
    assert t2.decide(_frame(120, 8.0, _pull_units()), 0)[0] is False
    fired, req = t2.decide(_frame(140, 10.0, _pull_units()), 0)
    assert fired is True and req is not None  # 10.0 - 3.0 = 7.0 effective


def test_low_value_targets_do_not_fire() -> None:
    t = HeroAbilityTapper(mode="tactical", runner=lambda _c: None, log=lambda _m: None)
    t.set_in_battle(True)
    # Lone Archer / lone air / lone Knight with Cannon in hand -> no fire.
    for units, hand in [
        ([_unit(1, "MusketeerHero", 0, 8000.0), _unit(2, "Archer", 1, 13000.0)], ()),
        ([_unit(1, "MusketeerHero", 0, 8000.0), _unit(2, "BabyDragon", 1, 13000.0)], ()),
        ([_unit(1, "MusketeerHero", 0, 8000.0),
          _unit(2, "Knight", 1, 13000.0, hp=2500.0, max_hp=2500.0)], ("Cannon",)),
    ]:
        tt = HeroAbilityTapper(mode="tactical", runner=lambda _c: None, log=lambda _m: None)
        tt.set_in_battle(True)
        assert tt.decide(_frame(100, 8.0, units, hand=hand), 0)[0] is False


def test_high_value_ground_wave_can_fire() -> None:
    t = HeroAbilityTapper(mode="tactical", runner=lambda _c: None, log=lambda _m: None)
    t.set_in_battle(True)
    # 3 ground troops same lane ahead 4-5 tiles, no Log in hand -> cluster.
    units = [
        _unit(1, "MusketeerHero", 0, 8000.0),
        _unit(2, "RoyalRecruits", 1, 12000.0, hp=1200.0, max_hp=1200.0),
        _unit(3, "RoyalRecruits", 1, 12500.0, hp=1200.0, max_hp=1200.0),
        _unit(4, "RoyalRecruits", 1, 13000.0, hp=1200.0, max_hp=1200.0),
    ]
    fired, req = t.decide(_frame(120, 8.0, units), 0)
    assert fired is True and req is not None
    assert req.reason.startswith("cluster:")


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
