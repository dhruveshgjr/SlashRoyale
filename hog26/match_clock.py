"""Tick-derived match phase for FirstLight observations (Phase 2A, P0-E).

Verified contract (Phase 2A investigation, no invented timing):
- FL ``BattleTimelineV1.phase`` (refs/.../native_runner/timeline.py:84-95):
  sections from the patch timeline; past the last section => ``"tiebreak"``.
  Standard ladder timeline: 180 s regulation + 120 s overtime at 20 Hz
  => regulation = ticks [0, 3600), overtime = [3600, 6000), tiebreak >= 6000.
- FL ``BattleEnvV1.observe`` (battle_env.py:5083,5101): 
  ``remaining_ms = max(0, NATIVE_GAMEPLAY_END_TICK - tick) * 50`` with
  ``NATIVE_GAMEPLAY_END_TICK = 6000`` (match_factory.py:25) — this is exactly
  what the live bridge already sends; only its ``phase`` string is wrong
  live because ``frame.overtime`` is never populated by the Null's link.
- Tensorizer scalars (tensorizer.py:2104-2107): [0] remaining_ms/300000,
  [2] phase in {"overtime", "sudden_death"}, [3] phase == "tiebreak".
- Cross-check: ``royalegym`` ``MatchClock.at`` (installed obs.py:1556-1569)
  gives regular=3600, overtime_ticks=2400, overtime = tick >= 3600.

This module is an isolated helper.  It is **not** wired into the protected
bridge by Phase 2A; the exact one-line adoption patch is proposed in the
Phase 2A report.  The elixir multiplier is deliberately not derived here:
the bridge's breakpoints were not diffed against the FL timeline CSV rates
in this phase, and inventing a replacement is out of scope.
"""

from __future__ import annotations

TICK_MS = 50
REGULATION_END_TICK = 3600  # 180 s * 20 Hz
GAMEPLAY_END_TICK = 6000  # regulation + overtime (120 s), then tiebreak

PHASE_REGULATION = "regulation"
PHASE_OVERTIME = "overtime"
PHASE_TIEBREAK = "tiebreak"


def phase_at_tick(tick: int) -> str:
    """Phase string the FL tensorizer expects, derived from tick alone."""
    t = max(0, int(tick))
    if t < REGULATION_END_TICK:
        return PHASE_REGULATION
    if t < GAMEPLAY_END_TICK:
        return PHASE_OVERTIME
    return PHASE_TIEBREAK


def remaining_ms_at_tick(tick: int) -> int:
    """Matches BattleEnv (battle_env.py:5083) and the current bridge."""
    return max(0, GAMEPLAY_END_TICK - int(tick)) * TICK_MS


def elapsed_ms_at_tick(tick: int) -> int:
    return max(0, int(tick)) * TICK_MS


class MatchPhaseTracker:
    """Latching phase tracker for a frame stream with reconnect artefacts.

    - Tick-derived phase is authoritative once observed (overtime/tiebreak
      latch forward; small tick jitter/replays cannot rewind the phase).
    - An explicit ``frame_overtime=True`` can only *advance* regulation to
      overtime, never rewind it.
    - A large tick regression (``tick < last_tick - reset_regression_ticks``,
      mirroring the bridge's own episode-reset rule at
      firstlight_bridge.py:2767) starts a new match and clears the latch.
    """

    def __init__(self, *, reset_regression_ticks: int = 100) -> None:
        self.reset_regression_ticks = int(reset_regression_ticks)
        self._phase = PHASE_REGULATION
        self._last_tick: int | None = None

    def reset(self) -> None:
        self._phase = PHASE_REGULATION
        self._last_tick = None

    @property
    def phase(self) -> str:
        return self._phase

    def observe(self, tick: int, *, frame_overtime: bool = False, game_over: bool = False) -> str:
        t = int(tick)
        if self._last_tick is not None and t < self._last_tick - self.reset_regression_ticks:
            self.reset()
        derived = phase_at_tick(t)
        rank = {PHASE_REGULATION: 0, PHASE_OVERTIME: 1, PHASE_TIEBREAK: 2}
        if rank[derived] > rank[self._phase]:
            self._phase = derived
        if frame_overtime and self._phase == PHASE_REGULATION:
            self._phase = PHASE_OVERTIME
        self._last_tick = t
        # game_over does not change the phase string the tensorizer expects
        # (terminal state travels in the separate terminal field); the flag
        # is accepted so callers can pass the frame through unchanged.
        _ = game_over
        return self._phase
