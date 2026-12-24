# OVERNIGHT MORNING REPORT — SlashRoyale Task 20 (Dec 23–24, 2026)

No training ran. No champion was promoted. No hero arm was played live.
All sim batches and live blocks have run_config.json sidecars (checkpoint
sha256 included; git HEAD/diff-sha included from Stage B sidecars onward).

## 1. Timeline + budget actuals

| Phase | Wall | Games | Pace |
|---|---|---|---|
| Stage A (relaunch after hero-bit fix) | 20,382 s (5.66 h) | 1,000 (10 arms × 100 paired) | 2.94 games/min |
| Stage B (fresh seeds 30000+) | 7,224 s (2.00 h) | 420 (3 arms × 140) | 3.49/min |
| Stage B fresh baseline | 2,355 s (39 min) | 140 | 3.57/min |
| Stage C live ABAB | ~2.6 h incl. gaps | 40 (8 blocks × 5) | ~3.5 min/game |

Stage B n=140/arm was computed from the pre-registered formula
(clamp((T_rem−60m−StageC)×pace/3,120,240)≈155) rounded down to 140 to
preserve report buffer; T_rem at Stage A landing ≈373 min.

## 2. Results

### Stage A — paired sims, n=100/arm (seeds 20000+, multi-style opponents)
Baseline anchor: r3, gate 0.5, anti-leak 40, commit-sync OFF, OT OFF, hero OFF.
All arms: 0 start failures. Refusals structural 0 in-sim (sent(True) assumed).

| Arm | WR% | Wilson90 | Paired Δ vs base [90% CI] | Act-rate | lt3 TV | netHP/g | p99 ms | Gate |
|---|---|---|---|---|---|---|---|---|
| baseline | 39.0 | [31.4,47.2] | — | .123 | 0 | −490 | 184 | valid |
| A1 commit-sync | 41.0 | [33.3,49.2] | +2.0 [−3.2,+7.2] | .124 | .002 | −367 | 188 | valid |
| A2 OT-phase | 39.0 | [31.4,47.2] | 0.0 (identical) | .123 | 0 | −490 | 175 | sim no-op* |
| A3 both | 41.0 | [33.3,49.2] | +2.0 [−3.2,+7.2] | .124 | .002 | −367 | 175 | valid |
| A4 anti-leak 0 | 38.0 | [30.4,46.2] | −1.0 [−5.3,+3.3] | .123 | .001 | −686 | 170 | valid |
| A5 gate 0.8 | 41.0 | [33.3,49.2] | +2.0 [−8.1,+12.1] | .128 | .006 | −608 | 175 | valid |
| A6 sample | 39.0 | [31.4,47.2] | 0.0 (identical) | .123 | 0 | −490 | 193 | sim no-op† |
| A7 r2+both | 54.0 | [45.8,62.0] | +15.0 [+4.8,+25.2] | .124 | .004 | −104 | 191 | valid |
| A8 hero-on | 48.0 | [39.9,56.2] | +9.0 [−1.4,+19.4] | .123 | .004 | −129 | **231** | **INVALID p99>200** |
| A9 tapper | 39.0 | [31.4,47.2] | 0.0 (identical) | .123 | 0 | −490 | 181 | no-op‡ |

\* Sim frames set `overtime` themselves, so old/new phase rules coincide in sim; the OT fix is live-only measurable.
† fl_debug_server takes the gate_bias branch before the sample branch, so sample=True is inert at gate 0.5.
‡ Tactical IG tapper fired **once in 100 games** in sim.

Per-style (baseline): bs_pekka 32%, bs_ram 52%, v80@.5 40%, v80@.8 32%.
Per-archetype n=6 each for GY/Drill/Sparky (see STAGE_A_ANALYSIS.md):
baseline GY 17%, Drill 83%, Sparky 0%; A7 GY 17%, Sparky 67%.

### Stage B — fresh seeds 30000+, n=140/arm + fresh baseline n=140
Promotion rule (pre-registered): paired Δ ≥ +5pp, Wilson90 excl. 0.

| Arm | WR% | Wilson90 | Paired Δ vs fresh baseline |
|---|---|---|---|
| baseline (fresh) | 52.9 | [45.9,59.7] | — |
| A3 both | 55.7 | [48.8,62.4] | **+2.9 [−1.2,+6.9]** — does not clear +5, does not clear +3 |
| A7 r2+both | 47.1 | [40.3,54.1] | −5.7 [−15.2,+3.8] |
| A5 gate 0.8 | 42.1 | [35.5,49.1] | −10.7 [−20.1,−1.4] |

A7-vs-A3 paired flips sign across seed sets (Stage A +13.0pp, Stage B −8.6pp; pooled ≈ +0.4pp): Stage A's r2 win was winner's-curse noise.
**No arm promoted. Stage C became the fixes test per Phase 2.**

### Stage C — live ABAB fixes test (r3, gate .5, anti-leak 40, hero OFF)
Challenger A = commit-sync ON; Baseline B = commit-sync OFF. OT-phase is ON in
both live builds (no live toggle without a protected edit — deviation, §3).
Blocks of 5, alternating, auto-requeue, sidecar per block. Phone d35df4cb4692.

| Arm | Record | WR% | Wilson90 | Blocks (W) | Refusals/game | OT split |
|---|---|---|---|---|---|---|
| A (fixes ON) | 7W-13L | 35.0 | [20.2,53.3] | 2/2/1/2 | 0.15 | 7W-13L in OT (20/20 games OT) |
| B (fixes OFF) | 9W-11L | 45.0 | [28.4,62.8] | 2/3/2/2 | 0.20 | OT 8W-10L; regulation 1W-1L |

Live latency p99: **not measured live** (bridge does not emit step latency to the recorder; sim p99s above are under 6-worker contention, not live-comparable). Act-failure loops: none observed in logs.

Reference (pre-tonight): indexed r3 live games (30): overall 46.7%, OT 44.4% (n=27), regulation 66.7% (n=3) — `r3_ot_split.json`.

## 3. Kills / aborts / fallbacks triggered

1. **Arm A live KILL**: 35% < 40% over its first 20 games (Stage C kill criterion). A blocks were already complete; no further A play. Directionally opposite to sim (+2.9pp A3 fresh paired) — n=20/arm, CIs overlap; not conclusive, but the pre-registered kill fired.
2. **A8 hero-on INVALID** (Stage A): p99 231 ms > 200 ms gate; also would need owner sign-off for live (never requested/played).
3. **Stage A first launch aborted by operator** (pre-overnight-instructions): sim hero-name change leaked hero bits into historical deck tags → episode-start failures ("an enabled hero card needs exactly one ability contract"). Fixed before relaunch (hero-off/shadow = historical tags; hero-on = exactly-one-ability specs only). Relaunch: 0 start failures in 1,000 games.
4. **No Stage B promotion** → Phase 2 fallback (fixes test) executed instead of winner-vs-baseline.
5. **Deviation — OT toggle**: Stage C "OT OFF" baseline not implementable live tonight (phase is unconditional in the current bridge; toggling needs a protected-file edit, forbidden tonight). Live A/B therefore isolates commit-sync only, with the OT fix on in both. Mitigating fact: in sim the OT toggle is exactly a no-op.
6. **Phase 4 not executed**: champion-directional ≥55% false for both live arms; remaining window after Stage C was reserved for this report. No extension games, no n=300 sim extension tonight.
7. `hog26/diag_live_eval_r3.py` does not exist; not created (no hog26 edits during Stage A). Recorded as not measured.
8. Task-18 live games (if unplayed): superseded by Stage C B arm; not played during Stage A (documented Phase 0).

## 4. Git

Selective commits tonight (no history rewrite, no force-push; large sim
report.json files and recorded match frames are referenced by path, not
committed). Pre-existing dirty files from before tonight were left untouched.

## 5. RECOMMENDATION

**Do not promote any arm. Next: Task 21 BCTS shadow (sim, shadow-first);
in parallel, owner decision on reverting the live commit-sync default.**

Exact evidence lines:
- Sim (fresh seeds, paired): A3 fixes +2.9pp, 90% CI [−1.2,+6.9] — correctness fixes do not reliably move WR.
- Live (n=20/arm): fixes-ON 35% (kill fired) vs fixes-OFF 45%; CIs overlap, so this is directional evidence against the Task-19 default flip, not proof of harm.
- r2 (A7): +15pp Stage A → −5.7pp fresh Stage B. Not a reliable champion.
- Nothing reached the ≥55% live-directional bar; the pre-registered 45–50% branch points to Task 21 / Task 22, and Task 22 (training) is gated on owner-awake evidence review — tonight's evidence (sim noise across seed sets, live n=20) does not justify spending the one targeted training run yet.

Concrete owner decisions for the morning:
(a) commit-sync live default: keep ON (correctness-first) or revert to OFF (tonight's B build) pending a larger live sample;
(b) approve Task 21 BCTS shadow harness in sim (value-head exposure + depth-1/2 top-3 rollouts, shadow gates p99<200ms);
(c) only after (b) shadows cleanly, consider the single Task-22 targeted training.

## 6. Owner's first morning actions (copy-paste)

```bash
cd ~/Desktop/Slash_royale
cat artifacts/overnight_summary/MORNING_REPORT.md
cat artifacts/overnight_summary/STAGE_A_ANALYSIS.md
# Stage C live aggregates straight from the recorded indexes:
cat artifacts/matches/task20_stageC_A_b*/index.jsonl | head -3
# If reverting the live default to tonight's B build (commit-sync OFF) — flag only, no code edit:
#   play_live already supports it: add --no-fl-commit-sync to the usual live command.
# Re-run the Stage A headline table from the stored report:
python3 -c "import json; r=json.load(open('artifacts/task20_stageA/report.json')); print({k:(v['wr_pct'],v['ci90']) for k,v in r['summary'].items()})"
```

## 7. Anomalies & unknowns

- Seed-set variance is large: identical A3 arm = 41% (seeds 20000+, n=100) vs 55.7% (seeds 30000+, n=140); fresh baseline on the latter seeds = 52.9%. Raw WRs are not comparable across seed sets; only paired deltas are.
- A2/A6/A9 sim arms are provable no-ops for the reasons in §2 — their "results" measure nothing about OT/sample/tapper.
- Live Stage C opponent decks/archetypes unknown (hidden information live); per-archetype live WR not measured. Sim per-archetype n=6 cells are indicative only.
- Live step-latency p99 not measured (not recorded by MatchRecorder); sim p99 under 6-worker load is not a live estimate.
- Refusals in sim are structural 0 (by construction); live refusals tonight: A 0.15/g, B 0.20/g.
- Whether commit-sync truly hurts live WR is unresolved (n=20/arm, overlapping CIs, possible time-of-day/opponent drift despite ABAB blocking).
- `diag_live_eval_r3.py` absent from tree (pre-existing gap, not created tonight).
