"""Phase 2A P0-E: tick-derived match phase (contract-verified constants)."""

from hog26.match_clock import (
    MatchPhaseTracker,
    phase_at_tick,
    remaining_ms_at_tick,
)


def test_regulation():
    assert phase_at_tick(0) == "regulation"
    assert phase_at_tick(3599) == "regulation"


def test_overtime_start_and_continuation():
    assert phase_at_tick(3600) == "overtime"
    assert phase_at_tick(5999) == "overtime"


def test_tiebreak_after_gameplay_end():
    assert phase_at_tick(6000) == "tiebreak"
    assert phase_at_tick(8400) == "tiebreak"


def test_remaining_matches_battleenv_formula():
    assert remaining_ms_at_tick(0) == 300_000
    assert remaining_ms_at_tick(3600) == 120_000
    assert remaining_ms_at_tick(6000) == 0
    assert remaining_ms_at_tick(9000) == 0


def test_tracker_latches_forward_through_replay_jitter():
    t = MatchPhaseTracker()
    assert t.observe(3600) == "overtime"
    assert t.observe(3650) == "overtime"
    assert t.observe(3640) == "overtime"  # small regression: latch holds
    assert t.observe(6001) == "tiebreak"


def test_tracker_large_tick_regression_resets_for_new_match():
    t = MatchPhaseTracker()
    t.observe(5000)
    assert t.observe(10) == "regulation"  # regression > 100 ticks => new match


def test_tracker_explicit_frame_flag_only_advances():
    t = MatchPhaseTracker()
    assert t.observe(100, frame_overtime=True) == "overtime"
    assert t.observe(200) == "overtime"  # latched, flag absence does not rewind
