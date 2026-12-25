# Task-22 Diagnosis Report (inference-only)

Base `/Users/dhruveshgujar/Desktop/Slash_royale/artifacts/Everlight_blue_league_r3/best_blue.pt` vs candidate `/Users/dhruveshgujar/Desktop/Slash_royale/artifacts/Everlight_OT_task22_r1/upd_060.pt`. Gate result was FAIL (pooled −4.0pp). No training, no live games.

## D0 harness gap

- disaster: lockstep Δ 23.1pp vs bridge Δ -8.78pp → harness gap 31.88pp
- general: lockstep Δ 2.5pp vs bridge Δ 6.58pp → harness gap -4.08pp
- Bridge reference cells reuse gate_eval rows (documented in diagnosis_config.json).

## D1 anti-leak/commit-sync ablation (candidate, disaster)

- arm1_live_matched_synced_al40: WR 44.2% (lava 53.3%)
- arm2_synced_al0: WR 43.3% (lava 53.3%), vs arm1 Δ -0.83pp
- arm3_stock_al40: WR 44.2% (lava 53.3%), vs arm1 Δ 0.0pp
- arm4_stock_al0: WR 43.3% (lava 56.7%), vs arm1 Δ -0.83pp
  - arm1_live_matched_synced_al40 stats: anti_leak_forced=0 refused_rollback=0 hand_substituted=0 pending_timeouts=0 spell_fallback=0
  - arm2_synced_al0 stats: anti_leak_forced=0 refused_rollback=0 hand_substituted=23 pending_timeouts=202 spell_fallback=1066
  - arm3_stock_al40 stats: anti_leak_forced=16 refused_rollback=0 hand_substituted=35 pending_timeouts=197 spell_fallback=1044
  - arm4_stock_al0 stats: anti_leak_forced=0 refused_rollback=0 hand_substituted=23 pending_timeouts=197 spell_fallback=1028

## D2 opponent mode

- status: NOT_RUN_CAP — not run (180-min cap consumed by D1+D3); H2 cannot be confirmed
- Lockstep opp-sampling BLOCKER: finetune_everlight._lockstep_games hardcodes opp BatchedPolicy(mode=argmax); sampled lockstep opponents require protected edit -> BLOCKER arm

## D3 Lava mechanism

- Candidate losses (n=10): enemy <1000 reached 9, converted 5; building plays/g 5.5, spell plays/g 7.8; first damage on-me tick 818.0 (base same seeds 784.0), on-enemy 469.0 (base 482.0).
- Opp first Lava/Balloon at tick 516.0 with 9.9 elixir (base games: 538.0). Stats candidate: {'anti_leak_forced': 0, 'bridge_defense_forced': 0, 'refused_rollback': 0, 'hand_substituted': 3, 'pending_timeouts': 22, 'spell_event_pos_fallback': 58, 'building_blocked_dropped': 0, 'building_tile_nudged': 2, 'elixir_sanity_dropped': 0, 'refusal_commit_missed': 0, 'commit_failed': 0, 'commit_refused': 0, 'commit_slot_fallback': 0, 'commit_tile_approx': 0, 'start_failures': 0, 'act_failures': 0}

## Verdicts

- H1 (wrapper suppression): not confirmed — arm4_stock_al0: disaster -0.83pp lava 3.33pp
- H2 (opponent mode): not confirmed — sampled-opp vs ref paired delta Nonepp
- H3 (policy-level errors): supported — candidate losses: lt1000 reached 9/10 converted 5; mean first-damage-on-me tick 818.0 vs base 784.0

## Recommendation: STOP_TRAINING

Neither H1 nor H2 recovered performance at threshold; keep r3 as live default. (Lockstep opp-sampling remains BLOCKER-documented.)
