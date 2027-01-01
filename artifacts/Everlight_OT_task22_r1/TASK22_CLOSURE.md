# Task-22 Closure — Verification, Verdicts & Standing Rule

Generated 2026-12-26 · **analysis / verification only**: no training, no live games, no protected edits, `gate.json` untouched, **no promotion**.

Base/live default: `artifacts/Everlight_blue_league_r3/best_blue.pt` sha256 `55a2c60f60ca3b426331beadf015d674eb1f2cd48012d11c92ab402aaccd3e30`
Candidate: `artifacts/Everlight_OT_task22_r1/upd_060.pt` sha256 `65c843341019161a874b989edcfc4fd7d3575a2bbafad20ecdd05eabfeb2a392`
Gate spec: `artifacts/Everlight_OT_task22_r1/gate.json` sha256 `bfbd754de835d99dbac312981bfe4dc9fccb34c9d01a8bf22298955433414a7e`

## 1. Final state

| Item | Value |
|---|---|
| Live default | **r3** (`artifacts/Everlight_blue_league_r3/best_blue.pt`); unchanged |
| Climb WR (n=100: `task20E_climb_b1..b10`) | **46W / 100 = 46.0%**, Wilson90 **[38.0%, 54.2%]** |
| Climb n=111 (b1..b11, for completeness) | 52W / 111 = 46.85% [39.2%, 54.6%] |
| Task-22 gate | **FAIL** — pooled paired **−4.0pp** CI90 [−9.9, +1.9], base 155W vs candidate 143W (n=300) |
| Promotion | **None**; `best_blue.pt` not replaced; no live exam |
| Training status | **STOP_TRAINING_FINAL**; r3 is settled live default |

Gate check breakdown (`gate_result.json`): pooled Δ ≥ +5.0pp **fail** (−4.0); CI90 lower ≥ 0 **fail** (−9.9); disaster cells ≥ −5.0pp **fail** (−8.78); general retention ≥ −3.5pp pass (+6.58); elixir avg ≥ 5.45 pass (5.789); under-3-el rate ≤ 0.145 pass (0.1157); usage gate pass; NaN trips ≤ 0 pass.
By style Δpp: bs_pekka −10.53, bs_ram 0.00, drill −8.11, graveyard 0.00, lava −21.62, siege −5.41, v80_050 −2.63, v80_080 +15.79. Disaster pool −8.78pp (base 77/148 vs cand 64/148); general pool +6.58pp (base 37/76 vs cand 42/76).
GY audit (`gy_audit.json`, 60 games): 14/60 = 23.3% [15.6, 33.3]; sim-spec 13.3%, live-extracted 33.3% — **CLEAN**, not the failure locus.

## 2. Step 1 — Reconciliation of the "~60% live climb WR" claim

> **VERDICT: "~60% live climb WR" is UNSUPPORTED and is formally STRUCK.**

### 2.1 Input gap (BLOCKER for the literal snippet)

- **No `artifacts/matches/*/rows.jsonl` exists anywhere.** `artifacts/matches/**/rows.jsonl` matches nothing; the only `rows.jsonl` under `artifacts/` is `artifacts/Everlight_OT_task22_r1/gate_eval/rows.jsonl` (gate eval rows, not live sessions).
- The owner-provided rows-scan snippet is not present in the available context, so it could not be run literally.
- **Substitute executed**: equivalent scan over every `artifacts/matches/*/index.jsonl` (the authoritative per-session live records written alongside the match files) with the same metrics: per-session n, W, WR, Wilson 90% CI (z = 1.6449). Nothing was fabricated; this is a disclosed substitution, not the literal requested input.

### 2.2 Climb sessions — per-session n / W / WR / Wilson90

| Session | n | W | WR | Wilson90 |
|---|---|---|---|---|
| `task20E_climb_b1` | 10 | 4 | 40.0% | [19.4, 64.8] |
| `task20E_climb_b2` | 10 | 5 | 50.0% | [26.9, 73.1] |
| `task20E_climb_b3` | 10 | 5 | 50.0% | [26.9, 73.1] |
| `task20E_climb_b4` | 10 | 5 | 50.0% | [26.9, 73.1] |
| `task20E_climb_b5` | 10 | 5 | 50.0% | [26.9, 73.1] |
| `task20E_climb_b6` | 10 | 3 | 30.0% | [12.7, 55.8] |
| `task20E_climb_b7` | 10 | 5 | 50.0% | [26.9, 73.1] |
| `task20E_climb_b8` | 10 | 5 | 50.0% | [26.9, 73.1] |
| `task20E_climb_b9` | 10 | 4 | 40.0% | [19.4, 64.8] |
| `task20E_climb_b10` | 10 | 5 | 50.0% | [26.9, 73.1] |
| `task20E_climb_b11` | 11 | 6 | 54.5% | [31.5, 75.8] |
| **b1–b10 aggregate (n=100)** | **100** | **46** | **46.0%** | **[38.0, 54.2]** |
| **b1–b11 aggregate (n=111)** | **111** | **52** | **46.9%** | **[39.2, 54.6]** |

- No climb session reaches 60%; the highest is b11 at 54.5% (11 games, CI includes <50%). Current last-30 games across b1–b11: **15/30 = 50.0%** [35.6, 64.4].
- `artifacts/climb_last30.json` is stale (pre-b11; 14/30) and was not used.
- All 48 recorded sessions (569 games, 239W, 42.0% [38.6, 45.4]) were scanned; the full table is in Appendix A. Only four small sessions show 60.0% — `bias_ab_050_10` 6/10, `blue_league_r2_canary10` 6/10, `ig_hero_10` 6/10, `task20_stageC_B_b2` 3/5 — none is climb and none is r3 (their CIs are wide and span far below 60%). `raw_clean_10` 55.0% (11/20) and `stageC3_live40` 56.2% (9/16) are also non-climb, small.
- In the repo, "60%" appears only as a **target/aspiration** (`artifacts/overnight_summary/MORNING3_REPORT.md`: rolling 45.7% n=70 "will not reach 60% without new capability"; `TASK22_OT_TRAINING_DRAFT.md`), never as a measured climb result.

### 2.3 Claim disposition

| Claim | Status | Evidence |
|---|---|---|
| "~60% live climb WR" | **STRUCK — unsupported** | Climb b1–b10 46/100 = 46.0% [38.0, 54.2]; b1–b11 52/111 = 46.85% [39.2, 54.6]; no climb session > 54.5% |

## 3. Task-22 hypothesis verdicts

### H1 — wrapper suppression: **REFUTED** (ablation ≈ 0)

D1 anti-leak / commit-sync ablation on candidate, disaster pool, n=120 per arm, same seeds. Arm 1 (live-matched synced, anti-leak 40) = 53/120 **44.2%** (Lava 16/30 53.3%).
| Arm | Disaster WR | vs arm1 Δpp [CI90] | Lava WR | Lava Δpp [CI90] |
|---|---|---|---|---|
| arm2 synced, anti-leak 0 | 52/120 43.3% | **−0.83** [−3.91, 2.24] | 16/30 53.3% | 0.00 [0.00, 0.00] |
| arm3 stock, anti-leak 40 | 53/120 44.2% | **0.00** [−4.35, 4.35] | 16/30 53.3% | 0.00 [0.00, 0.00] |
| arm4 stock, anti-leak 0 | 52/120 43.3% | **−0.83** [−4.47, 2.81] | 17/30 56.7% | +3.33 [−2.15, 8.82] |

Arm1 ran with zero `anti_leak_forced`, `refused_rollback`, `hand_substituted`, `pending_timeouts`, `spell_fallback`; turning wrappers off/on changes nothing beyond noise → wrapper ablations are **~0**, H1 refuted.

### H2 — opponent-mode mismatch: **REFUTED** (`H2_REFUTED` → `STOP_TRAINING_FINAL`)

Final probe (`diagnosis/final_probe/`, pre-registered, inference-only) on the exact D1 arm-1 disaster specs with the bridge opponent forced to explicit `sample=False` argmax:
- **Capability/reproducibility**: opponent argmax runtime verified = **True** (104,321 opponent acts; payload `sample=true` count 0; server debug echo `sample=true` count 0; `gate_bias` min=max=0.5). Replay check 4/4 deterministic match against gate rows.
- **Deterministic mirror identity vs gate rows**: **112/112 identical** deterministic fields for candidate **and** 112/112 for base.
- **Result** (partial paired n=112/120; partial due to stop-launch cap): candidate argmax **47/112 42.0%** = candidate bridge-live ref **47/112 42.0%** (swing **+0.00pp**); base argmax **56/112 50.0%** = base bridge-live ref **56/112 50.0%** (swing **+0.00pp**); per-style swings all 0.00pp. Candidate vs base under mirror: −8.04pp CI90 [−16.92, +0.85].
- The bridge-live opponent was **already biased-argmax**; forcing argmax recovers nothing → **H2 refuted**.
- Optional lockstep-argmax arm: **NOT RUN** (owner time rule / cap); D0 gap disclosed below.

### H3 — policy-level closing/OT failure: **SUPPORTED**

- **Cannon/building spam (candidate, not r3)**: paired Lava audit (D3; candidate 10 losses vs base 10 same-seed games) — candidate building plays **5.5/g** vs r3 **4.1/g** (`Cannon`/`Tesla` building definition; r3 deck building is Cannon).
- **Paired Lava discordance**: candidate **0/10** vs base **8/10** wins (Δ −80.0pp CI90 [−101.93, −58.07]).
- Candidate reached enemy <1000 in **9/10** but converted only **5** (base same seeds: 8/10 wins, reached 9/10, converted 6); mean first damage on us tick 818.0 (base 784.0); first opponent Lava/Balloon tick 516.0 with 9.9 elixir (base 538.0).
- Combined with H1 ≈ 0 (not wrappers) and GY audit clean, this points to policy-level closing/conversion errors under OT pressure.

## 4. Key finding: bridge eval is deterministic → score future gates with exact paired discordance

Because the bridge opponent is already biased-argmax (and the agent is deterministic at eval), the bridge gate is a **deterministic paired experiment**: the H2 mirror reproduced 112/112 rows exactly. Re-running opponent-mode swaps or mirror arms adds no information; **future gates should report exact paired discordance counts** — b = base-win/candidate-loss, c = base-loss/candidate-win — alongside the paired Δ and CI.

Gate discordance examples (from `gate_eval/rows.jsonl`):
| Pool | n | Base W | Cand W | b (base-only) | c (cand-only) | Δpp |
|---|---|---|---|---|---|---|
| Pooled | 300 | 155 | 143 | 64 | 52 | −4.0 |
| Disaster | 148 | 77 | 64 | 32 | 19 | −8.78 |
| Lava | 37 | 28 | 20 | 13 | 5 | −21.62 |

Any non-determinism on identical specs should be treated as a harness bug, not as opponent-sampling noise.

## 5. Root cause (leading hypothesis; 2×2 NOT RUN)

**Leading explanation: training-eval distribution overfit, not harness decode.** The sign of the candidate effect reverses between suites:

| Suite (disaster) | Base (r3) | Candidate | Δ |
|---|---|---|---|
| Lockstep training-eval (seeds 880000+; argmax opp, no bridge wrapper) | **28.8%** | 51.9% | **+23.1pp** |
| Bridge live-matched gate (seeds 50000+) | **50.0%** (56/112 paired mirror; 52.0% = 77/148 on full gate rows) | 43.2% (64/148; 42.0% = 47/112 paired mirror) | **−8.8pp** |

Candidate improved the training-like lockstep distribution (+23.1pp disaster; general +2.5pp) but regressed on the live-matched bridge distribution (−8.8pp disaster; general +6.6pp). The fresh-seed lockstep **2×2** (lockstep-argmax vs bridge × base vs candidate) was **not run** — the D0 fresh-seed run was cut by the diagnosis sprint cap, and the optional lockstep-argmax arm was not run in the final probe. The comparison above crosses seed families and subsets (880000+ vs 50000+; 120 vs 148/112 rows), so it is **seed/subset-confounded** and remains a leading hypothesis, not a proven mechanism.

## 6. Lessons & operating rules

1. **Primary fitness = bridge live-matched pool** (paired, seeds disjoint from training); the lockstep suite is a **smoke/regression check only** and must not be used for candidate selection.
2. **Future gates use exact paired discordance** (b/c counts + paired CI); deterministic bridge eval makes mirror/sampling arms unnecessary.
3. **No third training attempt without a genuinely new hypothesis + explicit owner approval** (standing rule).
4. Do not promote: r3 remains the settled live default.

## 7. Corrections register

| Item | Correction |
|---|---|
| "~60% live climb WR" | **STRUCK** — unsupported. Verified climb WR is 46.0% (n=100, [38.0, 54.2]) / 46.85% (n=111, [39.2, 54.6]); no climb session exceeds 54.5%. 60% existed only as an aspiration. |
| Cannon-cap misattribution | The over-played building/Cannon (5.5/g vs 4.1/g in paired Lava audit) is a **candidate** (Task-22) behavior, **not an r3 defect**. Do not attribute Cannon spam to r3 or apply a Cannon cap to r3 on this evidence. |
| `climb_last30.json` | Stale (pre-b11, 14/30); current decoded last-30 across b1–b11 is 15/30 = 50.0% [35.6, 64.4]. Not used as a source in this closure. |

## 8. Deliverables & Git proof

- New artifacts (this closure commit only):
  - `artifacts/Everlight_OT_task22_r1/TASK22_CLOSURE.md` (this file)
  - `artifacts/Everlight_OT_task22_r1/diagnosis/loss_review_by_archetype.md` (Task-22 Step 3; 141 existing r3 live games; see §9)
- Both are force-added because `artifacts/` is gitignored (disclosed); no other artifact, checkpoint, config, or source file is staged/committed.
- Pre-closure HEAD: `1bebed8defe8280ce8d21963066c395fbae24008` (task22 final probe).
- Modified tracked set unchanged: the 6 pre-existing owner-modified files (`hog26/auto_requeue.py`, `hog26/finetune_everlight.py`, `hog26/firstlight_bridge.py`, `hog26/fl_tournament.py`, `hog26/hero_ability.py`, `hog26/play_live.py`) — verified before and after this commit; none staged.
- `gate.json` sha256 unchanged (`bfbd754de8…14a7e`); r3 base sha256 unchanged (`55a2c60f…d3e30`); candidate sha256 unchanged (`65c84334…2a392`); no `best_blue.pt` change.
- No training, no live games, no protected edits; `pgrep` confirms no live games running at closure time.

## 9. Loss-review pointer

`diagnosis/loss_review_by_archetype.md` decodes the 141 existing r3 games (30 r3_eval + 111 climb; partial b11 file excluded; no new games): 66W/141 (46.8% [40.0, 53.7]); 103/141 reached enemy <1000, 85 converted (82.5%); 74/75 losses are OT-unconverted (`ticks >= 3600`). Focus cells: Lava Hound n=2 (1W), Graveyard n=6 (1W; 5 OT losses, 2 losses fell a tower), Royal Hogs n=12 (4W; 50% reach, 8 OT-unconverted losses), Goblin Drill n=3 (1W), Siege n=9 (4W; refusal counters dominated by one b5 game with 85 failed play submissions). All per-archetype refusal/forced counts, definitions, and caveats are in that file.

## 10. Blockers / limitations disclosed

- **BLOCKER (literal Step 1 input)**: no `artifacts/matches/*/rows.jsonl` files exist and the owner's snippet is unavailable; Step 1 was executed via an equivalent scan of `artifacts/matches/*/index.jsonl`. No rows were fabricated.
- **Partial probe**: H2 mirror achieved paired n=112/120 (stop-launch cap); marked partial, identity/verdict computed on achieved paired rows.
- **D0 / 2×2 NOT RUN**: fresh-seed lockstep 2×2 not executed; root cause is leading, seed/subset-confounded.
- **Small focus samples** in the loss review: Lava 2, Drill 3, GY 6, Siege 9, Royal Hogs 12; `r3_eval` has no `final_stats`, so refusal/forced patterns cover climb only.

## Appendix A — All recorded sessions scan (substitute for missing `rows.jsonl`)

Source: `artifacts/matches/*/index.jsonl` (48 sessions, 569 games, 239W, 42.0% [38.6, 45.4]); Wilson 90%.

| Session | n | W | WR | Wilson90 |
|---|---|---|---|---|
| `bias_ab_050_10` | 10 | 6 | 60.0% | [35.2, 80.6] |
| `bias_ab_080_10` | 10 | 4 | 40.0% | [19.4, 64.8] |
| `blue_league_r2_canary10` | 10 | 6 | 60.0% | [35.2, 80.6] |
| `blue_league_r2_live40` | 40 | 18 | 45.0% | [32.8, 57.8] |
| `blue_league_r3_canary10` | 7 | 4 | 57.1% | [28.9, 81.4] |
| `blue_league_r3_canary10_part2` | 3 | 1 | 33.3% | [7.8, 74.6] |
| `blue_league_r3_live30` | 20 | 9 | 45.0% | [28.4, 62.8] |
| `bridge_fix_10` | 5 | 0 | 0.0% | [0.0, 35.1] |
| `counter_fix_5` | 1 | 0 | 0.0% | [0.0, 73.0] |
| `drill_fix_5` | 5 | 1 | 20.0% | [4.6, 56.5] |
| `hero_audit_30` | 30 | 5 | 16.7% | [8.4, 30.5] |
| `ig_hero_10` | 10 | 6 | 60.0% | [35.2, 80.6] |
| `ig_hero_btn_10` | 6 | 0 | 0.0% | [0.0, 31.1] |
| `ig_hero_el5_10` | 2 | 1 | 50.0% | [12.1, 87.9] |
| `ladder_r3_push` | 16 | 7 | 43.8% | [25.8, 63.5] |
| `live_blue_bc_canary10` | 10 | 3 | 30.0% | [12.7, 55.8] |
| `live_smartest` | 11 | 2 | 18.2% | [6.2, 42.7] |
| `ot030_turret8_20` | 7 | 1 | 14.3% | [3.3, 45.2] |
| `ot_bias030_20` | 20 | 10 | 50.0% | [32.7, 67.3] |
| `raw_bias080_10` | 10 | 3 | 30.0% | [12.7, 55.8] |
| `raw_clean_10` | 20 | 11 | 55.0% | [37.2, 71.6] |
| `raw_clean_30` | 31 | 12 | 38.7% | [25.8, 53.4] |
| `stageC3_live20` | 9 | 4 | 44.4% | [21.8, 69.7] |
| `stageC3_live40` | 16 | 9 | 56.2% | [36.5, 74.2] |
| `stageC3_upd12_confirm20` | 20 | 9 | 45.0% | [28.4, 62.8] |
| `stageC3_upd12_live15` | 15 | 8 | 53.3% | [33.3, 72.3] |
| `stageC_upd16_clean20` | 6 | 0 | 0.0% | [0.0, 31.1] |
| `stageF2_upd008_live40` | 44 | 19 | 43.2% | [31.6, 55.5] |
| `stageF_upd012_live40` | 24 | 12 | 50.0% | [34.1, 65.9] |
| `task20E_climb_b1` | 10 | 4 | 40.0% | [19.4, 64.8] |
| `task20E_climb_b2` | 10 | 5 | 50.0% | [26.9, 73.1] |
| `task20E_climb_b3` | 10 | 5 | 50.0% | [26.9, 73.1] |
| `task20E_climb_b4` | 10 | 5 | 50.0% | [26.9, 73.1] |
| `task20E_climb_b5` | 10 | 5 | 50.0% | [26.9, 73.1] |
| `task20E_climb_b6` | 10 | 3 | 30.0% | [12.7, 55.8] |
| `task20E_climb_b7` | 10 | 5 | 50.0% | [26.9, 73.1] |
| `task20E_climb_b8` | 10 | 5 | 50.0% | [26.9, 73.1] |
| `task20E_climb_b9` | 10 | 4 | 40.0% | [19.4, 64.8] |
| `task20E_climb_b10` | 10 | 5 | 50.0% | [26.9, 73.1] |
| `task20E_climb_b11` | 11 | 6 | 54.5% | [31.5, 75.8] |
| `task20_stageC_A_b1` | 5 | 2 | 40.0% | [14.3, 72.8] |
| `task20_stageC_A_b2` | 5 | 2 | 40.0% | [14.3, 72.8] |
| `task20_stageC_A_b3` | 5 | 1 | 20.0% | [4.6, 56.5] |
| `task20_stageC_A_b4` | 5 | 2 | 40.0% | [14.3, 72.8] |
| `task20_stageC_B_b1` | 5 | 2 | 40.0% | [14.3, 72.8] |
| `task20_stageC_B_b2` | 5 | 3 | 60.0% | [27.2, 85.7] |
| `task20_stageC_B_b3` | 5 | 2 | 40.0% | [14.3, 72.8] |
| `task20_stageC_B_b4` | 5 | 2 | 40.0% | [14.3, 72.8] |
