"""Unit tests for the anti-leak live freeze guard.

The guard is deliberately framework-free (``hog26.firstlight_bridge.AntiLeakGuard``)
so these tests never spawn the FirstLight serve subprocess.  They pin the four
contracts from the live-freeze fix: no trigger below 9.8 elixir, no trigger
before tick 120, a clean reset after an ACT override, and a hard off switch
at ``anti_leak_ticks=0``.
"""

from __future__ import annotations

from hog26.firstlight_bridge import AntiLeakGuard


def _feed(guard: AntiLeakGuard, *, n: int, tick0: int = 120,
          elixir_milli: int = 10000, n_legal: int = 1,
          gate_wait: bool = True, step: int = 1) -> int:
    """Feed n frames; return the number of times the guard fired."""
    fired = 0
    for i in range(n):
        guard.observe(tick=tick0 + i * step, elixir_milli=elixir_milli, n_legal=n_legal)
        if guard.should_force(gate_wait=gate_wait):
            fired += 1
    return fired


def test_no_trigger_below_9_8_elixir() -> None:
    guard = AntiLeakGuard(40)
    assert _feed(guard, n=200, elixir_milli=9799) == 0
    assert guard.count == 0
    # 9.8 exactly is the threshold and does count.
    guard2 = AntiLeakGuard(40)
    assert _feed(guard2, n=39) == 0
    assert _feed(guard2, n=1) == 1


def test_no_trigger_before_tick_120() -> None:
    guard = AntiLeakGuard(40)
    # Ticks 0..119 are inside the early lockout and never accumulate.
    assert _feed(guard, n=120, tick0=0, elixir_milli=10000) == 0
    assert guard.count == 0
    # From tick 120 the counter starts; 39 frames still do not fire.
    assert _feed(guard, n=39, tick0=120) == 0
    assert guard.count == 39
    assert _feed(guard, n=1, tick0=159) == 1


def test_no_trigger_without_a_legal_candidate() -> None:
    guard = AntiLeakGuard(40)
    assert _feed(guard, n=200, n_legal=0) == 0
    assert guard.count == 0


def test_clean_reset_after_act() -> None:
    guard = AntiLeakGuard(40)
    assert _feed(guard, n=40) == 1
    assert guard.count == 0
    # A second full 40-frame leak must be required for the next override.
    assert _feed(guard, n=39) == 0
    assert guard.count == 39
    assert _feed(guard, n=1) == 1
    assert guard.count == 0
    # An ACT at the threshold also clears a stale counter (no phantom fire).
    guard.reset()
    assert _feed(guard, n=39) == 0
    assert _feed(guard, n=1, gate_wait=False) == 0
    assert guard.count == 0


def test_counts_match_ticks_not_frames() -> None:
    # Recorded sessions sample ~10 ticks/frame: 4 full-bar frames == 40 ticks.
    guard = AntiLeakGuard(40)
    guard.observe(tick=110, elixir_milli=10000, n_legal=1)  # establish cadence
    assert _feed(guard, n=3, tick0=120, step=10) == 0  # 120/130/140 -> 30 ticks
    assert guard.count == 30
    assert _feed(guard, n=1, tick0=150, step=10) == 1  # 150 -> 40 ticks
    assert guard.count == 0


def test_disabled_when_zero() -> None:
    guard = AntiLeakGuard(0)
    assert _feed(guard, n=1000, elixir_milli=10000) == 0
    assert guard.count == 0
    guard.set_n_legal(4)
    assert guard.should_force(gate_wait=True) is False


def test_reset_clears_count_and_legal_cache() -> None:
    guard = AntiLeakGuard(10)
    guard.observe(tick=200, elixir_milli=10000, n_legal=2)
    assert guard.count == 1
    guard.reset()
    assert guard.count == 0
    assert guard._last_n_legal == 0
    assert guard.should_force(gate_wait=True) is False
