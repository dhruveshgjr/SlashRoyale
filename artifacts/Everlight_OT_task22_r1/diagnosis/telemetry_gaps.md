# Telemetry Gaps — Post-Closure Data Hygiene (Read-Only)

Generated 2026-12-26 · **read-only**: no protected recorder code fixed, no live games, no training, no promotion, `gate.json` untouched.

## 1. `artifacts/climb_last30.json` is STALE (pre-b11) — do not use as current source

- File contents: `{"games": 30, "wins": 14}` (46.7%); last row `M20261225T060054_65621_0010` in `artifacts/matches/task20E_climb_b10` — written **before** `task20E_climb_b11`'s 11 games.
- Current authoritative live climb (`artifacts/matches/*/index.jsonl`):
  - `task20E_climb_b1..b10`: **46W / 100 = 46.0%**, Wilson90 [38.0, 54.2].
  - `task20E_climb_b1..b11`: **52W / 111 = 46.85%**, Wilson90 [39.2, 54.6].
  - Current last-30 across b1–b11: **15W / 30 = 50.0%**, Wilson90 [35.6, 64.4].
- Marker: **`STALE (pre-b11)`**. Superseded by index-based decoding; left on disk unmodified (no protected recorder changes).

## 2. Recorder `'converted'` flag never true / not emitted

- `artifacts/matches/*/index.jsonl`: **0 / 569** rows contain a `converted` key (keys are `id`, `started_utc`, `ended_utc`, `winner`, `winner_id`, `our_team`, `outcome`, `frames`, `plays`, `crowns`, `ticks`, `file`, plus `run_config` on 178 rows and `final_stats` on 178 rows).
- Decoded frame payloads of all 141 r3 live games: **0 / 65,567** frames contain a `converted` key. Likewise the raw frame `overtime` flag is `False` in **65,567 / 65,567** frames, so OT is derived from `ticks >= 3600` (`hog26/diag_live_eval_r3.py:104`; `diagnosis/loss_review_by_archetype.md`).
- The only `converted` / `enemy_lt1000_converted` boolean fields in the repo are **diagnostic sim-audit** artifacts (`hog26/task22_diagnose.py:292`, `artifacts/Everlight_OT_task22_r1/diagnosis/d3_lava_rows.jsonl`, `lava_audit.json`), not live-recorder fields. There is no live recorder `'converted'` flag and therefore it is **never true** in live telemetry.
- Workaround (already used in `diagnosis/loss_review_by_archetype.md`): reconstruct lethal conversion from opponent princess tower HP trajectories (`min_opp < 1000` → tower HP `<= 0`): 103/141 reached <1000, 85 converted (82.5%).
- Protected recorder code **not fixed**; recorded as a telemetry gap only.

## 3. Live latency p99 absent

- `artifacts/matches/*/index.jsonl`: **0 / 569** rows contain `lat_p50`, `lat_p99`, or any latency field.
- `artifacts/overnight_summary/MORNING3_REPORT.md:58,100` states: *"Live latency p99: not measured (bridge does not emit it)"* and *"Live latency p99 not measured (not emitted by recorder); solo sim p99 ≈41 ms is the only latency evidence."*
- `hog26/play_live.py:232-242` computes step latency p50/max only inside `--check` (offline synthetic-frame check), not during live play; the `p99 < 200 ms` note at `hog26/play_live.py:711` refers to solo sim replay regression (`artifacts/task19_replay_regression/report.json`, p99 ≈41 ms), **not** live-session telemetry.
- Consequence: live decision latency distribution (including p99) cannot be audited from existing recordings; no live p99 claim should be made.

## Disposition

All three items are **observation / metadata gaps**, not code fixes. Leave `artifacts/climb_last30.json` and the protected recorder untouched; derive live metrics from `index.jsonl` + decoded match frames, and treat live p99 as unmeasured until an owner-approved recorder/harness change.
