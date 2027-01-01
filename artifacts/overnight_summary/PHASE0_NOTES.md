# Overnight run — Phase 0 notes (written during Stage A, read-only)

## Stage A health (at last check)
- Progress: 575/1000 games, elapsed 11887 s in-runner → pace ≈ 2.90 games/min (aggregate, 6 workers).
- Start failures in run log: 0. Workers alive (progress advancing).
- Remaining estimate at that pace: 425 games ≈ 147 min.

## (a) OT vs regulation WR split — 30 indexed r3 games
Source: index.jsonl of blue_league_r3_canary10 (7) + _part2 (3) + blue_league_r3_live30 (20).
Detail: r3_ot_split.json (same dir). Outcome field authoritative.

- Regulation (last_tick < 3600): 2W-1L, WR 66.7%, Wilson90 [25.4, 92.2], n=3
- Overtime (last_tick >= 3600): 12W-15L, WR 44.4%, Wilson90 [29.9, 60.0], n=27
- All: 14W-16L, WR 46.7%, Wilson90 [32.6, 61.3], n=30

27/30 recorded r3 games reached overtime (ticks 3601–5740) — the 19.3
tick-phase fix touches the large majority of live games. Regulation
sample is tiny (n=3); do not over-read the split.

## (b) hog26/diag_live_eval_r3.py
NOT PRESENT in tree. Not run. Creating it during Stage A would violate
the overnight rule "NO edits to any hog26/*.py while Stage A is running"
(subprocess re-import contamination), so it is deferred: morning action
is to create/run it after Stage A lands if still wanted. Recorded as
"not measured" for tonight.

## Task-18 live games decision
If the 10 Task-18 live games were never played, they are NOT played
during Stage A (CPU contention would corrupt sim latency metrics) and
are superseded by the Stage C baseline arm (same fixed build, n=20+ in
ABAB blocks). No separate Task-18 live block tonight.

## Constraints honored tonight
- No training, no protected-file edits (Task-19 edits predate tonight's
  instructions and were owner-approved in the previous session, plus the
  pre-Stage-A launch fix to hero-bit gating in _form_tags_for /
  _hand_form_code / corrected deck tags, made before relaunch).
- No hog26/*.py edits while Stage A runs.
- No live play until Phase 3 pre-flight passes.
