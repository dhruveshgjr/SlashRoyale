"""``play_live._play_session`` must debit the ability cost before the brain.

League-1 bug: the Hero tapper fired the Trusty Turret, the client charged the
3 elixir a few ticks later, but ``bridge.step`` kept seeing the pre-tap balance
and submitted Cannon/Fireball plays the game then refused ("not enough
elixir" / "client's submit refused it").  The fix folds the pending cost into
the frame *before* ``bridge.step`` while recorder/publisher still see the wire
truth.
"""

from __future__ import annotations

from types import SimpleNamespace

from hog26.hero_ability import ABILITY_MUSKETEER, HeroAbilityTapper, TapRequest
from hog26.play_live import _play_session


def _frame(tick, elixir_milli):
    players = [SimpleNamespace(elixir_milli=0), SimpleNamespace(elixir_milli=0)]
    players[0].elixir_milli = elixir_milli
    return SimpleNamespace(tick=tick, players=players, units=[],
                           game_over=False, winner=-1, crowns=[0, 0])


class _Msg:
    def __init__(self, frame):
        self.kind = "frame"
        self.body = {}
        self.frame = frame


class _Link:
    def __init__(self, frames):
        self.sock = SimpleNamespace(settimeout=lambda _t: None)
        self._frames = frames
        self.sent: list[tuple] = []
        self.closed = False

    def messages(self):
        for f in self._frames:
            yield _Msg(f)

    def send_play(self, *args):
        self.sent.append(args)

    def close(self):
        self.closed = True


class _Bridge:
    team = 0

    def __init__(self):
        self.seen_milli: list[int] = []
        self.resets = 0

    def reset(self):
        self.resets += 1

    def step(self, frame):
        self.seen_milli.append(int(frame.players[0].elixir_milli))
        return None

    def sent(self, ok, play=None):  # pragma: no cover - no plays in this test
        pass


class _Recorder:
    def __init__(self):
        self.seen_milli: list[int] = []

    def record_frame(self, frame):
        self.seen_milli.append(int(frame.players[0].elixir_milli))

    def record_play(self, play):  # pragma: no cover
        pass


def _tapper():
    t = HeroAbilityTapper(mode="tactical", runner=lambda _cmd: None,
                          log=lambda _m: None)
    t.set_in_battle(True)
    return t


def test_brain_sees_the_debited_balance_recorder_sees_the_wire():
    tapper = _tapper()
    assert tapper.queue_tap(TapRequest(ABILITY_MUSKETEER, 90, 7.0, "tank:Golem@5.0"))
    frames = [_frame(95, 7000), _frame(105, 7400)]
    bridge, rec, link = _Bridge(), _Recorder(), _Link(frames)
    _play_session(link, bridge, dry_run=True, publisher=None,
                  decode_frame=lambda f: f, frame_bytes=lambda msg: msg.frame,
                  recorder=rec, ability_tapper=tapper)
    # The brain planned with 3 elixir already spent...
    assert bridge.seen_milli == [4000, 4400], bridge.seen_milli
    # ...while the recording kept the values the phone actually sent.
    assert rec.seen_milli == [7000, 7400], rec.seen_milli
    assert link.closed is True
    assert link.sent == []


def test_no_deduction_without_a_tap():
    tapper = _tapper()
    frames = [_frame(95, 7000)]
    bridge = _Bridge()
    _play_session(_Link(frames), bridge, dry_run=True, publisher=None,
                  decode_frame=lambda f: f, frame_bytes=lambda msg: msg.frame,
                  ability_tapper=tapper)
    assert bridge.seen_milli == [7000]


def test_deduction_stops_once_the_client_charges_it():
    tapper = _tapper()
    assert tapper.queue_tap(TapRequest(ABILITY_MUSKETEER, 90, 7.0, "tank:Golem@5.0"))
    # 7.0 -> 4.3 is the real 3-elixir debit (+ regen): stop deducting.
    frames = [_frame(95, 7000), _frame(105, 4300), _frame(115, 4700)]
    bridge = _Bridge()
    _play_session(_Link(frames), bridge, dry_run=True, publisher=None,
                  decode_frame=lambda f: f, frame_bytes=lambda msg: msg.frame,
                  ability_tapper=tapper)
    assert bridge.seen_milli == [4000, 4300, 4700], bridge.seen_milli


def test_virtual_elixir_uses_bridge_team_for_both_seats():
    """Team 1 must be debited too (mirror/other seat), not guessed by deck."""
    tapper = _tapper()
    assert tapper.queue_tap(TapRequest(ABILITY_MUSKETEER, 90, 7.0, "tank:Golem@5.0"))
    f = _frame(95, 7000)
    f.players[1].elixir_milli = 7000
    f.players[0].elixir_milli = 3000

    class _TeamBridge(_Bridge):
        team = 1

    bridge = _TeamBridge()
    _play_session(_Link([f]), bridge, dry_run=True, publisher=None,
                  decode_frame=lambda x: x, frame_bytes=lambda m: m.frame,
                  ability_tapper=tapper)
    assert f.players[1].elixir_milli == 4000
    assert f.players[0].elixir_milli == 3000


def test_refusal_arms_short_per_slot_cooldown():
    from collections import Counter
    from types import SimpleNamespace

    from hog26.firstlight_bridge import (
        REFUSAL_SLOT_COOLDOWN_TICKS,
        FirstLightBridge,
        _Pending,
    )

    b = FirstLightBridge.__new__(FirstLightBridge)
    b._pending = [_Pending(1, 26000030, "IceSpirits", 3471, (7, 22))]
    b.stats = Counter()
    b._last_tick = 3471
    b._refused_slot_until = {}
    b.sent(False, SimpleNamespace(hand_slot=1, card="IceSpirits", tick=3471))
    assert b.stats["refused_rollback"] == 1
    assert b._refused_slot_until[1] == 3471 + REFUSAL_SLOT_COOLDOWN_TICKS
