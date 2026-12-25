# Task-22 Final Probe (H2 mirror) — Report

Generated 2026-12-25T19:19:59Z · inference-only · no training · no live games · no promotion · gate.json untouched.

## 1. Pre-registration & capability

- Pre-registered: `2026-12-25T18:12:49Z` (before any primary game).
- Base: `/Users/dhruveshgujar/Desktop/Slash_royale/artifacts/Everlight_blue_league_r3/best_blue.pt` sha256 `55a2c60f60ca3b42`
- Candidate: `/Users/dhruveshgujar/Desktop/Slash_royale/artifacts/Everlight_OT_task22_r1/upd_060.pt` sha256 `65c843341019161a`
- Seeds: exact D1 arm-1 disaster specs (gate seeds 50000+, 30/style sorted by seed; drill/lava/siege/graveyard; n=120 paired).
- Forced opponent argmax: explicit `FirstLightBridge(..., sample=False)` in new `hog26/task22_final_probe.py` → `fl_debug_server` `decode_plan(gate_bias, False)` = `biased_argmax`; no protected edits. Agent unchanged: SyncedFirstLightBridge, gate_bias 0.5, anti-leak 40, bridge-defense 0, hero off, commit-sync ON.
- Replay/capability check: opponent argmax runtime verified = **True**; gate-row deterministic replay all-match = **True** (n=4).

## 2. H2 mirror — bridge-argmax vs bridge-live (D1 arm 1)

Partial: **True** achieved paired n < 120 (stop-launch cap); verdict computed on achieved paired rows and marked partial
Opponent argmax runtime verified: **True** (probe totals {'opp_acts': 104321, 'payload_sample_true': 0, 'echo_debug_sample_true': 0, 'gate_bias_min': 0.5, 'gate_bias_max': 0.5})

| Pool | Candidate argmax | Candidate bridge-live (D1 arm1) | Δ paired [CI90] | Base argmax | Base bridge-live | Base Δ paired [CI90] |
|---|---|---|---|---|---|---|
| Disaster pooled | 47/112 (42.0%) | 47/112 (42.0%) | +0.00pp [+0.00, +0.00] | 56/112 (50.0%) | 56/112 (50.0%) | +0.00pp [+0.00, +0.00] |
| Lava | 14/28 (50.0%) | 14/28 (50.0%) | +0.00pp [+0.00, +0.00] | 21/28 (75.0%) | 21/28 (75.0%) | +0.00pp [+0.00, +0.00] |
| Drill | 13/28 (46.4%) | 13/28 (46.4%) | +0.00pp [+0.00, +0.00] | 13/28 (46.4%) | 13/28 (46.4%) | +0.00pp [+0.00, +0.00] |
| Siege | 20/28 (71.4%) | 20/28 (71.4%) | +0.00pp [+0.00, +0.00] | 21/28 (75.0%) | 21/28 (75.0%) | +0.00pp [+0.00, +0.00] |
| Graveyard | 0/28 (0.0%) | 0/28 (0.0%) | +0.00pp [+0.00, +0.00] | 1/28 (3.6%) | 1/28 (3.6%) | +0.00pp [+0.00, +0.00] |

- **Candidate swing** = +0.00pp (CI90 [0.0, 0.0]); **Base swing** = +0.00pp (CI90 [0.0, 0.0]).
- Lava swings: candidate +0.00pp, base +0.00pp (reported separately; not gated alone).
- Candidate vs base paired under bridge-argmax: -8.04pp CI90 [-16.92, 0.85] (n=112); under bridge-live ref: -5.00pp CI90 [-13.67, 3.67].
- Deterministic identity vs gate rows (same config): candidate {'shared_specs': 112, 'identical_deterministic_fields': 112}, base {'shared_specs': 112, 'identical_deterministic_fields': 112}.
- Agent bridge stats totals: {'anti_leak_forced': 25, 'bridge_defense_forced': 0, 'refused_rollback': 0, 'hand_substituted': 80, 'pending_timeouts': 421, 'spell_event_pos_fallback': 1922, 'building_blocked_dropped': 0, 'building_tile_nudged': 206, 'elixir_sanity_dropped': 0, 'refusal_commit_missed': 0, 'commit_failed': 0, 'commit_refused': 0, 'commit_slot_fallback': 0, 'commit_tile_approx': 0, 'start_failures': 0, 'act_failures': 0}
- Opponent bridge stats totals: {'anti_leak_forced': 197, 'bridge_defense_forced': 0, 'refused_rollback': 0, 'hand_substituted': 167, 'pending_timeouts': 861, 'spell_event_pos_fallback': 2415, 'building_blocked_dropped': 0, 'building_tile_nudged': 618, 'elixir_sanity_dropped': 0, 'refusal_commit_missed': 0, 'commit_failed': 0, 'commit_refused': 0, 'commit_slot_fallback': 0, 'commit_tile_approx': 0, 'start_failures': 0, 'act_failures': 0}
- **Pre-registered H2 verdict: `H2_REFUTED`** — H2 REFUTED: forcing bridge opponent to argmax does not recover candidate disaster WR beyond the pre-registered +10pp threshold -> STOP_TRAINING_FINAL; r3 remains live default

## 3. Optional arm — NOT RUN

Skipped per owner rule (only if ≥30 min remain after primary) and/or 75-min stop-launch cap. D0 harness gap remains seed-confounded; disclosed.

## 4. Binding recommendation

**STOP_TRAINING_FINAL.** H2 is refuted (or blocker): forcing the bridge opponent to argmax does not recover candidate disaster WR. r3 stays the live default. No third training attempt without a genuinely new hypothesis + owner approval.

### Plateau summary & cheapest non-training options

The r3 fixed build is the settled live default (champion n=100 46.0%); Task-22 OT-targeted training improved lockstep training-eval disaster WR (28.8→51.9%) but failed the live-matched bridge gate (pooled −4.0pp, disaster −8.8pp, Lava −21.6pp) with no best_blue promotion. Diagnosis cleared the agent wrappers (H1 refuted), showed GY is clean, and supported a policy-level closing/OT failure (H3: candidate reaches <1000 HP but converts less; Cannon spam 5.5/g vs 4.1/g). This probe closes H2 by forcing the bridge opponent to argmax (explicit sample=False, runtime-verified) on the exact D1 arm-1 specs. Cheapest non-training options for owner consideration: (1) accept r3 as-is and focus on live exploit/deck-specific mulligan/opening-line adjustments outside training; (2) pure inference-time guardrails on r3 (e.g., building usage cap / Cannon-spam guard) gated on fresh bridge seeds before any live trial; (3) stricter pre-death conversion heuristic at enemy <1000 HP — all inference-only, no training; any live trial needs explicit owner approval.

## 5. Cap compliance

- Session start epoch 1798221794 (23:33:14 IST); stop-launch epoch 1798226294 (00:48:14 IST); hard cap epoch 1798227194 (01:03:14 IST).
- Report generated at epoch 1798226399 (2026-12-25T19:19:59Z); elapsed 76.8 min.
- Primary arm: n_rows={'base_r3': 112, 'candidate': 112} partial=True.
- Optional lockstep arm: NOT RUN (time).
- Disclosures: any partial n is reported honestly above; no training; no live games launched by this probe; no checkpoint promotion; gate.json untouched.

## 6. Git proof

- HEAD at pre-registration: `9b10a15da5aa462de4e2953a3f9b9c5f8880aa39`
- Modified tracked files at baseline (expected 6 owner-modified): `['hog26/auto_requeue.py', 'hog26/finetune_everlight.py', 'hog26/firstlight_bridge.py', 'hog26/fl_tournament.py', 'hog26/hero_ability.py', 'hog26/play_live.py']`
- Modified tracked files now: `['hog26/auto_requeue.py', 'hog26/finetune_everlight.py', 'hog26/firstlight_bridge.py', 'hog26/fl_tournament.py', 'hog26/hero_ability.py', 'hog26/play_live.py']`
- Identical modified-tracked set: **True**
- gate.json sha256 unchanged: **True** (`bfbd754de835d99d`)
- New files allowed: `hog26/task22_final_probe.py`; `artifacts/Everlight_OT_task22_r1/diagnosis/final_probe/*`.

