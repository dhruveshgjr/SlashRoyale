# Project Decision Log — methodological amendment (closure)

Read-only amendment recorded as a **new artifact**; no pre-existing decision/closure file was modified.
Supplements `artifacts/Everlight_OT_task22_r1/TASK22_CLOSURE.md` and `artifacts/live_pool_eval_r3/CALIBRATION_DIAGNOSIS.md`.

## Amendment (effective S1 calibration closure)

**`LIVE_ONLY_GATES` supersedes "Primary fitness = bridge live-matched pool (paired, seeds disjoint from training)"** at `artifacts/Everlight_OT_task22_r1/TASK22_CLOSURE.md:118`, and also supersedes using the S0 corrected live-matched pool (`hog26/live_pool.py`, `pool.json` sha `ec59dd50…30796c30d`) as a primary fitness or gate signal.

| Field | Prior rule (Task-22 closure §5.1) | Corrected rule |
|---|---|---|
| Primary fitness / gate | Bridge live-matched pool (seeds 50000+) | **`LIVE_ONLY_GATES`** — live recorded/default performance only (r3 = 66/141 = 46.8%) |
| Sim role | Primary paired candidate selection | Diagnostic/upper bound only (uncalibrated **+17.9 pp** on live-matched pool, 64.7% vs 46.8%) |
| Lockstep suite | Smoke/regression only | Unchanged (smoke/regression only; 28.8% disaster ≈ live 29.4% is a coincidence) |
| Training / promotion | Gate on bridge paired Δ/CI | **No sim-gated training or promotion**; r3 remains live default; no third training without owner-approved live-fidelity fix |
| Inference guardrails | — | Lethal-conversion hook **ABSENT**; guardrail **BLOCKED** (no protected edits / no unapproved hook) |

## Basis
- S1 base on `pool.json`: **194/300 = 64.7%** [60.0, 69.1] vs live **66/141 = 46.8%** [40.0, 53.7]; OT **99.7%** vs **92.9%**.
- Refuted calibration levers: opponent-strength mix (<1 pp), elixir handicap (mean-only), deck fidelity (10/10 exact), OT boundary (3600 ticks correct).
- Root blocker: all-zero opponent Evo/Hero forms, no sim refusals/commit cascades, v80 0/300 regulation wins conceded, OT win 64.9% vs live 50.4%.
- Only calibration paths (protected bridge/env edits, or live-BC red policy training) are both blocked under standing constraints.
- Live evidence cost for +5 / +10 / +14 pp unpaired @3.5 min/game: ≈63 h / ≈16 h / ≈8 h.

Full reasoning: `artifacts/live_pool_eval_r3/SIM_FIDELITY_BLOCKER.md`, `artifacts/live_pool_eval_r3/CALIBRATION_DIAGNOSIS.md`, `artifacts/live_pool_eval_r3/report.md`.
