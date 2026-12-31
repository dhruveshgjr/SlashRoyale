"""Hero ability tapper tests: no phone / no live ADB server required.

Pins the safety contract: cooldown, HP/elixir/target-distance guards, zero
taps outside battle, calibration artifacts, and every ADB subprocess argv
carrying an explicit ``-P 5039``.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from PIL import Image

from hog26.hero_ability import (
    ABILITY_ICE_GOLEM,
    ABILITY_MUSKETEER,
    DEFAULT_SERIAL,
    HERO_ADB_PORT,
    HeroAbilityTapper,
    TapRequest,
    calibrate,
    hero_adb_cmd,
    load_profile,
    run_hero_adb,
)


class Recorder:
    def __init__(self):
        self.cmds: list[list[str]] = []

    def __call__(self, cmd):
        self.cmds.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout=b"Physical size: 1080x2400")


def assert_all_port_5039(cmds):
    assert cmds, "expected at least one ADB command"
    for cmd in cmds:
        assert cmd[1:3] == ["-P", "5039"], cmd
        assert "-s" in cmd and DEFAULT_SERIAL in cmd, cmd
        assert cmd[0].endswith("Library/Android/platform-tools/adb"), cmd


def unit(uid, name, team, y, hp=100.0, max_hp=100.0, kind=0, age_ms=1000):
    return SimpleNamespace(uid=uid, name=name, team=team, y=y, x=9000,
                           hp=hp, max_hp=max_hp, kind=kind, age_ms=age_ms)


def frame(tick, team, elixir, units):
    players = [SimpleNamespace(elixir_milli=0), SimpleNamespace(elixir_milli=0)]
    players[team].elixir_milli = int(round(elixir * 1000))
    return SimpleNamespace(tick=tick, players=players, units=units,
                           game_over=False, winner=-1)


def push(tick=100, uid=1, elixir=8.0, tank="Golem", ahead_tiles=5.0,
         my_y=8000.0, team=0, hp=1.0, age_ms=1000):
    """Musketeer (team) + one enemy tank `ahead_tiles` tiles in front."""
    return frame(
        tick, team, elixir,
        # Live Null frames report the Hero form name "MusketeerHero".
        [unit(uid, "MusketeerHero", team, my_y, hp * 1000, 1000, age_ms=age_ms),
         unit(uid + 1000, tank, 1 - team, my_y + ahead_tiles * 1000)],
    )


def tactical(rec=None):
    return HeroAbilityTapper(
        mode="tactical", runner=rec or (lambda cmd: None),
        log=lambda _m: None,
    )


# ------------------------------------------------------------------- ADB


def test_adb_cmd_strict_port_and_serial():
    cmd = hero_adb_cmd("shell", "input", "tap", "1", "2")
    assert cmd[1:5] == ["-P", "5039", "-s", DEFAULT_SERIAL]
    assert HERO_ADB_PORT == 5039
    rec = Recorder()
    run_hero_adb("shell", "wm", "size", runner=rec)
    assert_all_port_5039(rec.cmds)
    assert rec.cmds[0][-3:] == ["shell", "wm", "size"]


def test_worker_tap_uses_strict_adb_and_logs():
    rec = Recorder()
    tapper = HeroAbilityTapper(runner=rec, log=lambda _m: None, mode="tactical")
    tapper._screen_size = (1080, 2400)
    tapper.set_in_battle(True)
    req = TapRequest(ABILITY_MUSKETEER, 100, 6.0, "tank:Golem@5.0", 1.0)
    assert tapper.queue_tap(req) is True
    tapper.start()
    for _ in range(50):
        if tapper.taps:
            break
        import time

        time.sleep(0.02)
    tapper.stop()
    assert len(tapper.taps) == 1
    assert tapper.taps[0]["ability"] == ABILITY_MUSKETEER
    assert tapper.taps[0]["tick"] == 100
    assert_all_port_5039(rec.cmds)
    taps = [c for c in rec.cmds if "tap" in c]
    assert len(taps) == 1
    # Correct fallback now lands on the bottom-right ability button, not the Hero.
    assert taps[0][-2:] == [str(round(0.90 * 1080)), str(round(0.82 * 2400))]


# -------------------------------------------------------------- safety


def test_zero_taps_outside_battle():
    rec = Recorder()
    tapper = tactical(rec)
    tapper._screen_size = (1080, 2400)
    tapper.set_in_battle(False)
    req = TapRequest(ABILITY_MUSKETEER, 100, 6.0, "tank:Golem@5.0")
    assert tapper.queue_tap(req) is False
    assert tapper.fire_now(req) is None
    fired, out = tapper.decide(push(), 0)
    assert fired is False and out is None
    assert rec.cmds == []


# ------------------------------------------------------------ guards


def test_elixir_guard():
    # Trusty Turret: visible >= 8.0 AND effective (visible - pending card spend)
    # >= 7.0.  A building-targeting Hog Rider in front is a valid T0 pull.
    t = tactical()
    t.set_in_battle(True)
    assert t.decide(push(elixir=7.9, tank="HogRider"), 0)[0] is False
    fired, req = t.decide(push(elixir=8.0, tick=120, tank="HogRider"), 0)
    assert fired is True and req is not None
    assert req.reason.startswith("pull:HogRider"), req.reason

    # Pending 3-elixir Cannon play must be subtracted: 8.0 visible -> 5.0
    # effective, below the 7.0 standard floor.
    t2 = tactical()
    t2.set_in_battle(True)
    t2.note_card_play(100, 3.0)
    assert t2.decide(push(elixir=8.0, tick=100, tank="HogRider"), 0)[0] is False
    # 10.5 visible - 3 pending = 7.5 effective -> allowed.
    fired, req = t2.decide(push(elixir=10.5, tick=120, tank="HogRider"), 0)
    assert fired is True and req is not None


def test_hp_guard():
    t = tactical()
    t.set_in_battle(True)
    assert t.decide(push(hp=0.49, tank="HogRider"), 0)[0] is False
    fired, req = t.decide(push(hp=0.50, tick=120, tank="HogRider"), 0)
    assert fired is True and req is not None


def test_alive_ticks_and_target_distance():
    t = tactical()
    t.set_in_battle(True)
    # Musketeer alive for < 20 ticks -> no fire.
    assert t.decide(push(tick=10, uid=1, age_ms=100, tank="HogRider"), 0)[0] is False
    assert t.decide(push(tick=30, uid=1, tank="HogRider"), 0)[0] is True
    # Too far ahead (outside the new T0 pull window / distance) -> no fire.
    t2 = tactical()
    t2.set_in_battle(True)
    assert t2.decide(push(uid=2, ahead_tiles=8.0, tank="HogRider"), 0)[0] is False
    # 5.0 ahead, 2.5 from the spawn point, ETA ~1.0 s -> fires.
    t3 = tactical()
    t3.set_in_battle(True)
    fired, req = t3.decide(push(uid=2, ahead_tiles=5.0, tank="HogRider"), 0)
    assert fired is True and req is not None


def test_golem_and_mega_knight_push_frame():
    for tank in ("Golem", "HogRider", "RoyalHogs"):
        t = tactical()
        t.set_in_battle(True)
        fired, req = t.decide(push(tick=100, uid=3, tank=tank), 0)
        assert fired is True
        assert req is not None and req.reason.startswith("pull:"), (tank, req)
    # Mega Knight is not in BT_PULL and is not a valid intercept for a default
    # 1000-HP hero/test enemy here -> must not trigger through the old path.
    t2 = tactical()
    t2.set_in_battle(True)
    assert t2.decide(push(tick=100, uid=4, tank="MegaKnight"), 0)[0] is False


def test_live_hero_form_name_is_recognized():
    """Regression: live frames report MusketeerHero, not the card name.

    The exact-name check made the tactical tapper blind to a deployed Hero and
    was the reason no ability tap ever fired in a real live match.
    """
    from hog26.firstlight_bridge import _is_musketeer_form

    assert _is_musketeer_form("MusketeerHero") is True
    assert _is_musketeer_form("Musketeer") is True
    assert _is_musketeer_form("MusketeerHero_Base") is True
    assert _is_musketeer_form("BowlerHero") is False
    assert _is_musketeer_form("ThreeMusketeer") is False
    for name in ("Musketeer", "MusketeerHero"):
        t = tactical()
        t.set_in_battle(True)
        f = push()
        f.units[0].name = name
        assert t.decide(f, 0)[0] is True, name


def test_cooldown_and_single_use_spawn_reset():
    t = tactical()
    t.set_in_battle(True)
    assert t.decide(push(tick=100, uid=10), 0)[0] is True
    # Same spawn, 100 ticks later: per-uid single-use blocks it.
    assert t.decide(push(tick=200, uid=10), 0)[0] is False
    # Fresh Musketeer deployment: allowed after the 20-tick debounce (no stale
    # 22 s global ability cooldown since the Aug-2026 single-use change).
    assert t.decide(push(tick=105, uid=11), 0)[0] is False  # inside debounce
    fired, req = t.decide(push(tick=125, uid=11), 0)
    assert fired is True and req is not None
    # ...but the old spawn still cannot fire.
    assert t.decide(push(tick=200, uid=10), 0)[0] is False


# ---------------------------------------------------------- calibration


def test_calibrate_saves_profile_and_overlay(tmp_path):
    img = Image.new("RGB", (200, 400), (10, 10, 10))
    profile_path = tmp_path / "ability_profile.json"
    calib_dir = tmp_path / "requeue_calib"
    answers = iter(["0.50,0.735", "0.72,0.735"])
    calibrate(profile_path=profile_path, calib_dir=calib_dir,
              screenshot=None, screencap_fn=lambda: img,
              input_fn=lambda _p: next(answers), log=lambda _m: None)
    data = json.loads(profile_path.read_text())
    assert data["screen"] == {"width": 200, "height": 400}
    assert data["abilities"][ABILITY_MUSKETEER]["rgb"] == [10.0, 10.0, 10.0]
    assert data["abilities"][ABILITY_MUSKETEER]["rx"] == 0.50
    assert data["abilities"][ABILITY_ICE_GOLEM]["ry"] == 0.735
    assert (calib_dir / f"{ABILITY_MUSKETEER}_annotated.png").is_file()
    assert (calib_dir / f"{ABILITY_ICE_GOLEM}_annotated.png").is_file()
    # fallback profile loads without a file (no stray ADB call)
    fallback = load_profile(tmp_path / "missing.json")
    assert fallback["abilities"][ABILITY_MUSKETEER]["rx"] == 0.90
    assert fallback["abilities"][ABILITY_MUSKETEER]["ry"] == 0.82


# --------------------------------------------------- button auto-detection


def battle_like_image():
    """Synthetic 1080x2460 frame with a magenta cost badge + cyan ability ring."""
    from PIL import ImageDraw

    img = Image.new("RGB", (1080, 2460), (70, 140, 50))
    d = ImageDraw.Draw(img)
    # Badge (upper-left of the button) — the real screenshot is at (913, 1940).
    d.rectangle((888, 1911, 937, 1969), fill=(200, 30, 190))
    # Cyan ring bbox matching a real 1080x2460 battle screenshot.
    d.rectangle((904, 1922, 1040, 2058), fill=(10, 180, 230))
    return img


def test_detect_ability_button_from_screenshot():
    from hog26.hero_ability import detect_ability_button

    rx, ry = detect_ability_button(battle_like_image())
    assert rx is not None and abs(rx - 0.90) < 0.02, rx
    assert abs(ry - 0.81) < 0.02, ry
    # A lobby-style frame has no button and must not be mistaken for one.
    assert detect_ability_button(Image.new("RGB", (1080, 2460), (90, 70, 140))) is None


def test_calibrate_empty_answer_accepts_detected_button(tmp_path):
    profile_path = tmp_path / "ability_profile.json"
    logs: list[str] = []
    calibrate(
        profile_path=profile_path, calib_dir=tmp_path / "requeue_calib",
        screencap_fn=battle_like_image, input_fn=lambda _p: "",
        log=logs.append,
    )
    data = json.loads(profile_path.read_text())
    entry = data["abilities"][ABILITY_MUSKETEER]
    assert abs(entry["rx"] - 0.90) < 0.02, entry
    assert abs(entry["ry"] - 0.81) < 0.02, entry
    assert any("detected ability button" in line for line in logs)


# --------------------------------------------------------- trigger reliability


def test_heavy_intercept_requires_front_spawn_and_elixir():
    """r8g1 lesson: never spawn behind an enemy within 2.5 tiles."""
    def heavy_frame(tick, elixir, knight_ahead_tiles, hand=()):
        hero = unit(20, "MusketeerHero", 0, 8000.0, 1000, 1000)
        knight = unit(21, "Knight", 1, 8000.0 + knight_ahead_tiles * 1000.0,
                      2500, 2500)
        f = frame(tick, 0, elixir, [hero, knight])
        f.players[0].hand = list(hand)
        return f

    t = tactical()
    t.set_in_battle(True)
    # Knight 2.3 tiles ahead -> turret would spawn 2.5 ahead (behind it): NO.
    assert t.decide(heavy_frame(100, 8.0, 2.3), 0)[0] is False
    # Knight 4.0 tiles ahead, 1.5 tiles from spawn, elixir 8.0 -> intercept.
    fired, req = t.decide(heavy_frame(120, 8.0, 4.0), 0)
    assert fired is True and req is not None
    assert req.reason.startswith("intercept:Knight"), req
    # Cannon in hand (reusable answer) blocks the heavy intercept.
    t2 = tactical()
    t2.set_in_battle(True)
    assert t2.decide(heavy_frame(100, 8.0, 4.0, hand=("Cannon",)), 0)[0] is False
    # Below visible 8.0 -> blocked.
    t3 = tactical()
    t3.set_in_battle(True)
    assert t3.decide(heavy_frame(100, 7.9, 4.0), 0)[0] is False


def test_no_blind_ready_timeout_fallback():
    """League-1 fix: an idle Hero on an empty board must never fire.

    The old ``ready:timeout@200`` path burned 3 elixir for zero value in every
    League-1 match; there is no target, so there is no reason to spend.
    """
    from hog26.hero_ability import MIN_ALIVE_TICKS

    t = tactical()
    t.set_in_battle(True)
    assert MIN_ALIVE_TICKS == 20
    for tick in (100, 300, 900, 3600):
        fired, req = t.decide(push(tick=tick, uid=1, elixir=8.0,
                                   ahead_tiles=20.0, age_ms=tick * 50), 0)
        assert fired is False and req is None, tick
    assert t.stats["triggers"] == 0
    assert t.triggers == []
    # A real target at the same age still fires (the Hero is not disabled).
    t2 = tactical()
    t2.set_in_battle(True)
    fired, req = t2.decide(push(tick=900, uid=2, elixir=8.0, age_ms=45_000), 0)
    assert fired is True and req is not None
    assert req.reason.startswith("pull:"), req


def test_cross_lane_target_is_rejected():
    """Old y-only geometry fired at an enemy 12.6 tiles sideways (r7g2)."""
    t = tactical()
    t.set_in_battle(True)
    f = frame(100, 0, 9.0, [
        unit(1, "MusketeerHero", 0, 8000.0, 1000, 1000),
        SimpleNamespace(uid=2, name="GiantHero", team=1, y=13000.0,
                        x=9000.0 + 12600.0, hp=4000, max_hp=4000, kind=0,
                        age_ms=1000),
    ])
    assert t.decide(f, 0)[0] is False


def test_cannon_in_hand_defers_single_building_targeter():
    t = tactical()
    t.set_in_battle(True)
    f = push(elixir=8.0, tank="HogRider", ahead_tiles=5.0)
    f.players[0].hand = ["Cannon", "Fireball", "Log", "Skeletons"]
    assert t.decide(f, 0)[0] is False
    # Two same-lane Royal Hogs still justify the turret even with Cannon in hand.
    t2 = tactical()
    t2.set_in_battle(True)
    f2 = frame(100, 0, 8.0, [
        unit(1, "MusketeerHero", 0, 8000.0, 1000, 1000),
        unit(2, "RoyalHogs", 1, 13000.0, 1000, 1000),
        unit(3, "RoyalHogs", 1, 13000.0, 1000, 1000),
    ])
    f2.players[0].hand = ["Cannon"]
    fired, req = t2.decide(f2, 0)
    assert fired is True and req is not None and req.reason.startswith("pull:RoyalHogs")


def test_log_cover_skips_cheap_swarm():
    t = tactical()
    t.set_in_battle(True)
    f = frame(100, 0, 8.0, [
        unit(1, "MusketeerHero", 0, 8000.0, 1000, 1000),
        unit(2, "Skeletons", 1, 12000.0, 200, 200),
        unit(3, "Skeletons", 1, 12200.0, 200, 200),
        unit(4, "Skeletons", 1, 12400.0, 200, 200),
    ])
    f.players[0].hand = ["Log"]
    assert t.decide(f, 0)[0] is False


# ------------------------------------------------------- virtual elixir


def test_virtual_elixir_deducts_until_the_real_charge_lands():
    t = tactical()
    t.set_in_battle(True)
    assert t.queue_tap(TapRequest(ABILITY_MUSKETEER, 100, 7.0, "tank:Golem@5.0"))
    assert t.stats["virtual_elixir_armed"] == 1
    # The client has not charged the ability yet: plan with 3 elixir less.
    nxt = push(tick=110, elixir=7.2)
    assert t.apply_virtual_elixir(nxt, team=0) == 3000
    assert nxt.players[0].elixir_milli == 4200
    # The real debit appears (7.0 -> 4.3): stop deducting, never double-count.
    paid = push(tick=120, elixir=4.3)
    assert t.apply_virtual_elixir(paid, team=0) == 0
    assert paid.players[0].elixir_milli == 4300
    assert t.stats["virtual_elixir_cleared"] == 1
    later = push(tick=130, elixir=5.0)
    assert t.apply_virtual_elixir(later, team=0) == 0
    assert later.players[0].elixir_milli == 5000


def test_virtual_elixir_window_expires_after_twenty_ticks():
    from hog26.hero_ability import VIRTUAL_ELIXIR_TICKS

    assert VIRTUAL_ELIXIR_TICKS == 20
    t = tactical()
    t.set_in_battle(True)
    t.queue_tap(TapRequest(ABILITY_MUSKETEER, 100, 7.0, "tank:Golem@5.0"))
    last = push(tick=120, elixir=7.0)
    assert t.apply_virtual_elixir(last, team=0) == 3000
    assert last.players[0].elixir_milli == 4000
    expired = push(tick=121, elixir=7.0)
    assert t.apply_virtual_elixir(expired, team=0) == 0
    assert expired.players[0].elixir_milli == 7000
    assert t.stats["virtual_elixir_expired"] == 1


def test_virtual_elixir_second_arm_keeps_the_true_baseline():
    """A tap queued inside an open window must not re-base on the debit."""
    t = tactical()
    t.set_in_battle(True)
    t.queue_tap(TapRequest(ABILITY_MUSKETEER, 100, 7.0, "tank:Golem@5.0"))
    first = push(tick=105, elixir=7.0)
    assert t.apply_virtual_elixir(first, team=0) == 3000
    t.queue_tap(TapRequest(ABILITY_MUSKETEER, 108, 4.0, "brain:activate_ability"))
    paid = push(tick=112, elixir=4.4)  # the client charged the first tap
    assert t.apply_virtual_elixir(paid, team=0) == 0
    assert paid.players[0].elixir_milli == 4400


def test_virtual_elixir_resets_with_the_battle():
    t = tactical()
    t.set_in_battle(True)
    t.queue_tap(TapRequest(ABILITY_MUSKETEER, 100, 7.0, "tank:Golem@5.0"))
    t.set_in_battle(False)
    t.set_in_battle(True)
    nxt = push(tick=110, elixir=7.0)
    assert t.apply_virtual_elixir(nxt, team=0) == 0
    assert nxt.players[0].elixir_milli == 7000


def test_tap_uses_calibrated_screen_size():
    # The on-disk profile was calibrated from the real 1080x2460 battle photo;
    # its coords must map to the turret button, not the stale Hero-position tap.
    from hog26.hero_ability import DEFAULT_PROFILE_PATH

    profile = load_profile(DEFAULT_PROFILE_PATH)
    t = HeroAbilityTapper(profile, runner=lambda _cmd: None, mode="tactical",
                          log=lambda _m: None)
    assert t._screen_size == (1080, 2460)
    t.set_in_battle(True)
    xy = t.fire_now(TapRequest(ABILITY_MUSKETEER, 100, 6.0, "tank:Golem@5.0"))
    assert xy == (972, 1990), xy


def test_high_priority_air_threat_within_7500_of_tower():
    """New safe policy: lone air threats are not priority-fired (save turret)."""
    # A single BabyDragon ahead of our hero must NOT trigger the old
    # priority: BabyDragon@7.4 waste path.
    t = tactical()
    t.set_in_battle(True)
    f = frame(100, 0, 9.0, [
        unit(1, "MusketeerHero", 0, 8000.0, 1000, 1000),
        SimpleNamespace(uid=2, name="BabyDragon", team=1, y=16000.0, x=9000.0,
                        hp=1500, max_hp=1500, kind=0, age_ms=1000, flying=True),
    ])
    assert t.decide(f, 0)[0] is False


def test_never_fires_when_game_over_even_if_in_battle():
    t = tactical()
    t.set_in_battle(True)
    f = push(elixir=9.0)
    f.game_over = True
    assert t.decide(f, 0)[0] is False
    assert t.on_frame(f, None) is None
    assert t.triggers == []


def test_active_adb_port_reads_env_and_compatibility_module(monkeypatch):
    import os

    from hog26 import ability_tap
    from hog26.hero_ability import active_adb_port, hero_adb_cmd

    monkeypatch.delenv("ROYALEBOT_ADB_PORT", raising=False)
    assert active_adb_port() == 5039
    assert ability_tap.AbilityTapper is HeroAbilityTapper
    monkeypatch.setenv("ROYALEBOT_ADB_PORT", "5037")
    assert active_adb_port() == 5037
    assert hero_adb_cmd("shell", "input", "tap", "1", "2")[1:3] == ["-P", "5037"]


def test_auto_ability_only_fires_on_wait_ticks():
    t = tactical()
    t.set_in_battle(True)
    f = push(elixir=8.0, tank="HogRider")
    assert t.on_frame(f, None, allow_auto=False) is None
    assert t.stats["ability_auto_taps"] == 0
    req = t.on_frame(f, None, allow_auto=True)
    assert req is not None
    assert t.stats["ability_auto_taps"] == 1
