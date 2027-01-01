from __future__ import annotations

from types import SimpleNamespace

from hog26.hero_ability import (
    ABILITY_ICE_GOLEM,
    ICE_GOLEM_ABILITY_COST,
    ICE_GOLEM_COOLDOWN_TICKS,
    HeroAbilityTapper,
)


def _unit(uid, name, team, x=9000.0, y=15000.0, hp=1000.0, max_hp=1000.0, kind=0, age_ms=1000):
    return SimpleNamespace(uid=uid, name=name, team=team, x=x, y=y,
                           hp=hp, max_hp=max_hp, kind=kind, age_ms=age_ms)


def _frame(tick, elixir, units, team=0):
    players = [SimpleNamespace(elixir_milli=0), SimpleNamespace(elixir_milli=0)]
    players[team].elixir_milli = int(round(elixir * 1000))
    return SimpleNamespace(tick=tick, players=players, units=units, game_over=False, winner=-1)


def _surround(count, dist=2500.0, hero_name="IceGolemiteHero", hp=0.8, elixir=7.0, tick=100, age_ms=1000):
    units = [_unit(1, hero_name, 0, x=9000.0, y=15000.0, hp=hp * 1000.0, max_hp=1000.0, age_ms=age_ms)]
    for i in range(count):
        units.append(_unit(100 + i, "Skeleton", 1, x=9000.0 + dist, y=15000.0 + (i - count / 2) * 100.0))
    return _frame(tick, elixir, units)


def test_regular_ice_golem_never_triggers() -> None:
    t = HeroAbilityTapper(mode="tactical", hero="ice_golem", runner=lambda _c: None, log=lambda _m: None)
    t.set_in_battle(True)
    assert t.decide(_surround(8, hero_name="IceGolemite"), 0)[0] is False


def test_ice_golem_snowstorm_threshold_and_radius() -> None:
    t = HeroAbilityTapper(mode="tactical", hero="ice_golem", ig_min_enemies=6,
                          runner=lambda _c: None, log=lambda _m: None)
    t.set_in_battle(True)
    # 5 enemies inside 4.0 tiles -> wait
    assert t.decide(_surround(5, dist=2000.0), 0)[0] is False
    # 6 enemies outside 4.0 tiles (4.5 tiles) -> wait
    assert t.decide(_surround(6, dist=4500.0, tick=120), 0)[0] is False
    # 6 enemies inside 4.0 tiles -> FIRE (2.0 elixir, snowstorm:6@4.0)
    fired, req = t.decide(_surround(6, dist=3000.0, tick=140, elixir=7.0), 0)
    assert fired is True and req is not None
    assert req.ability == ABILITY_ICE_GOLEM
    assert req.cost == ICE_GOLEM_ABILITY_COST == 2.0
    assert req.reason == "snowstorm:6@4.0"


def test_ice_golem_elixir_hp_age_and_cooldown_guards() -> None:
    t = HeroAbilityTapper(mode="tactical", hero="ice_golem", min_elixir=7.0,
                          runner=lambda _c: None, log=lambda _m: None)
    t.set_in_battle(True)
    assert t.decide(_surround(7, elixir=6.9), 0)[0] is False
    assert t.decide(_surround(7, hp=0.24, tick=110), 0)[0] is False
    # Fresh tapper so spawn uid=1 starts at tick=115 with age_ms=200 (4 ticks < 20)
    t_age = HeroAbilityTapper(mode="tactical", hero="ice_golem", min_elixir=7.0,
                              runner=lambda _c: None, log=lambda _m: None)
    t_age.set_in_battle(True)
    assert t_age.decide(_surround(7, age_ms=200, tick=115), 0)[0] is False
    fired, req = t.decide(_surround(7, elixir=7.0, hp=0.35, age_ms=1000, tick=120), 0)
    assert fired is True and req is not None
    # Single-use & 17s (340 tick) cooldown
    assert t.decide(_surround(7, tick=120 + ICE_GOLEM_COOLDOWN_TICKS - 1), 0)[0] is False


def test_ice_golem_pending_card_spend_blocks_trigger() -> None:
    t = HeroAbilityTapper(mode="tactical", hero="ice_golem", runner=lambda _c: None, log=lambda _m: None)
    t.set_in_battle(True)
    # 4-elixir card submitted 10 ticks ago: visible 5.0, effective 1.0 < 2.5.
    t.note_card_play(190, 4.0)
    assert t.decide(_surround(6, tick=200, elixir=5.0), 0)[0] is False
    # Pending window (45 ticks) expired -> effective back to visible 5.0.
    fired, req = t.decide(_surround(6, tick=250, elixir=5.0), 0)
    assert fired is True and req is not None


def test_ice_golem_min_alive_ticks_blocks_early_cast_death() -> None:
    t = HeroAbilityTapper(mode="tactical", hero="ice_golem", runner=lambda _c: None, log=lambda _m: None)
    t.set_in_battle(True)
    # age_ms=300 -> first seen 6 ticks ago (< 20): blocks early-death tap.
    assert t.decide(_surround(6, tick=200, age_ms=300, elixir=7.0), 0)[0] is False
    # Fresh tapper, age_ms=1000 -> 20 ticks alive: allowed.
    t2 = HeroAbilityTapper(mode="tactical", hero="ice_golem", runner=lambda _c: None, log=lambda _m: None)
    t2.set_in_battle(True)
    fired, req = t2.decide(_surround(6, tick=200, age_ms=1000, elixir=7.0), 0)
    assert fired is True and req is not None


def test_ice_golem_virtual_elixir_uses_2_cost() -> None:
    t = HeroAbilityTapper(mode="tactical", hero="ice_golem",
                          runner=lambda _c: None, log=lambda _m: None)
    t.set_in_battle(True)
    fired, req = t.decide(_surround(6, tick=100, elixir=7.2), 0)
    assert fired and req is not None
    assert t.queue_tap(req) is True
    assert t.last_trigger_cost == 2.0

    nxt = _frame(105, 7.2, [])
    assert t.apply_virtual_elixir(nxt, team=0) == 2000
    assert nxt.players[0].elixir_milli == 5200

    # Real 2.0 debit visible (7.2 -> 5.4, drop=1.8 >= 1.5 clear threshold)
    paid = _frame(110, 5.4, [])
    assert t.apply_virtual_elixir(paid, team=0) == 0
    assert paid.players[0].elixir_milli == 5400


def test_ice_golem_mode_ignores_musketeer_hero() -> None:
    t = HeroAbilityTapper(mode="tactical", hero="ice_golem",
                          runner=lambda _c: None, log=lambda _m: None)
    t.set_in_battle(True)
    f = _frame(100, 9.5, [
        _unit(1, "MusketeerHero", 0, y=8000.0),
        _unit(2, "Golem", 1, y=13000.0),
    ])
    assert t.decide(f, 0)[0] is False
