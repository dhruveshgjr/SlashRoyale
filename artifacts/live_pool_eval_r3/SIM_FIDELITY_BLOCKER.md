# SIM FIDELITY CLOSER — Blocker & Standing Rule

Read-only closure. No training, no live games, no protected edits, no promotion, no `gate.json` change, no hook implementation.
`artifacts/live_pool/pool.json` sha256 unchanged: `ec59dd505594ca90295bbd906a3cf080c82e879c634e84e5071b8ce30796c30d`.

## Standing rule: `LIVE_ONLY_GATES`

**Sim WR is an uncalibrated upper bound: S1 live-pool base 194/300 = 64.7% [60.0, 69.1] vs live r3 66/141 = 46.8% [40.0, 53.7], delta +17.9 pp, non-overlapping 90% CIs.** It must not be used as primary fitness, candidate-selection criterion, or gate evidence. `LIVE_ONLY_GATES` supersedes the earlier Task-22 closure rule "Primary fitness = bridge live-matched pool" (`artifacts/Everlight_OT_task22_r1/TASK22_CLOSURE.md:118`); see `DECISION_LOG.md` in this directory.

## Root blocker (why sim cannot be calibrated within standing constraints)

- **Zero Evo/Hero forms on sim opponents:** all 120 observed live decks are constructed with `DeckSpec(..., evolved=(), heroes=())` because live recordings do not expose opponent Evo/Hero states; live ladder opponents use real Evos/Heroes.
- **No refusals / commit cascades:** the sim bridge calls `sent(True)` on every emitted play, so sim refusals are structurally 0; live had 100/6816 play failures, `commit_forced` 52, tower-nudge 44, and one b5 Siege game with 85 failures dominating `refusal_slot_blocked` 90 / `pending_timeouts` 54.
- **v80 never concedes a regulation tower:** **0/300 regulation wins** in S1 (1/300 games ended before tick 3600, and it was a loss at 3309); live r3 won **9/141 games before 3600** (6.4%) by destroying an enemy princess tower in regulation. v80@0.50 defense is too passive in regulation yet too beatable once OT starts.
- **OT conversion gap:** sim won **194/299 OT games = 64.9%** vs live **66/131 OT games = 50.4%**; 74/75 live losses were OT-unconverted. Sim reaches <1000 HP in 260/300 (86.7%) and converts 201/300 (67.0%) vs live 103/141 (73.0%) reached and 85/141 (60.3%) converted.
- **OT-share excess:** sim 299/300 = 99.7% vs live 131/141 = 92.9% (non-overlapping 90% CIs), driven by regulation-close behavior, **not** by an OT-transition-tick mismatch (`client_overrides("16.635")` is empty; 3600-tick boundary matches live convention).

## Refuted levers (none explain the +17.9 pp)

| Lever | Evidence | Verdict |
|---|---|---|
| Opponent-strength mix | Gate per-style WRs reweighted to live-pool quotas = 52.4% vs gate 51.7%; replacing 2 exploiters + `v80_080` with `v80_050` = 52.3% (**<1 pp**); H2 argmax mirror swing **0.00 pp** (n=112); D1 wrapper ablation ≤0.83 pp | **Refuted** as prime lever |
| Elixir handicap | Task 5 `diag_red_handicap.json`: `start_elixir +1` moves mean to 50.0% (abs err 1.40 pp) but `handicap_calibrates=false`, max loss-driver shift 50 pp; shifts mean only, not pattern | **Refuted** as calibration path |
| Deck fidelity | 10/10 spot-checked pool decks exact 8-card multiset matches to source frames; 120 decks / 116 cards all known to engine 16.635; 141/141 games decoded | **Refuted** (no deck-ID error) |
| OT boundary | `client_overrides("16.635")={}` → default 3600-tick regulation; same convention as `loss_review_by_archetype.md` §1 | **Refuted** (boundary correct) |

## Coincidences flagged (do not read as validation)

1. **Lockstep disaster 28.8% ≈ live disaster 29.4%:** lockstep `15/52` (eval@0, seeds 885000+, in-process argmax `gate_bias=1.5`, 13 decks = Drill/Lava/Siege/Sparky/GY/BS-Pekka) vs live `10/34` (Royal Hogs/Sparky/Elixir Golem/Drill/GY/Lava). Different archetype strata, different opponent, different dynamics — mean coincidence only.
2. **Bridge-gate disaster 52.0% ≈ S1 disaster 52.1%:** gate `77/148` (4 styles drill/lava/siege/graveyard = 49.3% of gate pool) vs S1 `38/73` (6 live archetypes incl. Royal Hogs 13/26, Elixir Golem 8/9, Sparky 6/15, Lava 2/4). Different strata — mean coincidence only.

## Only calibration paths — both BLOCKED

1. **Protected bridge/env edits:** add live-fidelity refusal/commit cascade, Evo/Hero forms, and conversion dynamics in `hog26/firstlight_bridge.py`, `hog26/fl_debug_server.py`, `hog26/play_live.py`, `hog26/league4_sim.py` — all protected/approval-gated (`PHASE2A_IMPLEMENTATION_REPORT.md:266`, `PHASE1_DEEP_INVESTIGATION.md:625`). **BLOCKED** (no protected edits).
2. **Live-BC red policy (`build_red_seat_from_live_bc`):** train a live-opponent BC policy to replace v80 as the sim opponent (Task 5 recommended gate). **BLOCKED** (no training; requires owner approval and a new hypothesis).

No third path exists that calibrates both mean and per-archetype pattern without one of these.

## Live-gate cost table (unpaired, @3.5 min/game)

Detectable half-width Δ on a two-arm unpaired WR comparison at p≈0.468, 90% CI (z=1.6449): `n_total ≈ 2·z²·p(1−p)/Δ² × 2 arms ≈ 1078·(5/Δ)²` games; wall = `n_total × 3.5 min`.

| Detectable WR gap Δ | total live games (both arms) | wall time @3.5 min/game |
|---:|---:|---:|
| +5 pp | ≈ 1080 | **≈ 63 h** |
| +10 pp | ≈ 270 | **≈ 16 h** |
| +14 pp | ≈ 138 | **≈ 8 h** |

A +5 pp live-confirmable improvement is economically infeasible under the current plateau; even +14 pp costs ~8 h of live play and still cannot be screened by sim first.

## Conversion-hook check (read-only)

**ABSENT.** No approved inference conversion hook (`enemy princess <1000 → prioritize lethal`) exists in `hog26/firstlight_bridge.py`, `hog26/play_live.py`, `hog26/synced_firstlight_bridge.py`, `hog26/fl_debug_server.py`, or `hog26/counter_efficiency.py` (independently confirmed; matches `artifacts/Everlight_OT_task22_r1/diagnosis/conversion_hook_audit.md`). Closest existing flag is **`--fl-ot-gate-bias` / `ot_gate_bias` + `active_gate_bias()`** (`firstlight_bridge.py:1221,1359-1380`; `play_live.py:294,447,759`), which is **time-gated (`tick >= 3600`), not tower-HP-gated**, and is `null` in all live climb `run_config.json`. Other flags (`--fl-gate-bias` / `FIRSTLIGHT_GATE_BIAS`, `--fl-sample`, `--anti-leak-ticks`, `--bridge-defense-ticks`, `--counter-efficiency`, `--fl-commit-sync`, `--fl-hero-coding`) contain no enemy-HP threshold. `tower_hp` appears only in observation/context/tensorizer code, never in a decision branch. **Not implemented; guardrail remains BLOCKED.**

## Decision

**Accept the ~46% live plateau; keep r3 (`best_blue.pt`, 66/141 = 46.8%) as the live default; no sim-gated training, no promotion, no third training attempt.** Standing rule: `LIVE_ONLY_GATES`. Any future sim-based gate requires an owner-approved live-fidelity opponent + refusal/Evo-Hero modeling first, or direct live evidence at the cost table above.
