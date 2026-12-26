# SlashRoyale — 60% Live Win-Rate Roadmap & Owner Decision Memo

Generated: 2026-12-26 · **Read-only analysis & planning artifact.** No training, no live games, no protected edits, no checkpoint promotion, no `gate.json` or `pool.json` modifications.

**HEAD at verification:** `ba0a0fa` (`SIM fidelity closure: LIVE_ONLY_GATES standing rule and decision log amendment`)  
**Live default:** `artifacts/Everlight_blue_league_r3/best_blue.pt` (`sha256 55a2c60f60ca3b426331beadf015d674eb1f2cd48012d11c92ab402aaccd3e30`)  
**Task-22 candidate (NOT promoted):** `artifacts/Everlight_OT_task22_r1/upd_060.pt` (`sha256 65c843341019161a874b989edcfc4fd7d3575a2bbafad20ecdd05eabfeb2a392`)  
**Gate spec (untouched):** `artifacts/Everlight_OT_task22_r1/gate.json` (`sha256 bfbd754de835d99dbac312981bfe4dc9fccb34c9d01a8bf22298955433414a7e`)  
**Live pool (untouched):** `artifacts/live_pool/pool.json` (`sha256 ec59dd505594ca90295bbd906a3cf080c82e879c634e84e5071b8ce30796c30d`)  
**Live processes:** none (`pgrep -fl "hog26.play_live"` empty).

---

## 1. Executive Summary

- **Verified baseline:** r3 live default is at **46.0%** on climb b1–b10 (`46W/100`, Wilson90 `[38.0, 54.2]`), **46.85%** on climb b1–b11 (`52W/111`, `[39.2, 54.6]`), **50.0%** on chronological last-30 across b1–b11 (`15/30`, `[35.6, 64.4]`), and **46.8%** on the full 141-game r3 corpus (`66W/141`, `[40.0, 53.7]`). All 48 sessions on disk: `239W/569 = 42.0%` `[38.6, 45.4]`.
- **Target gap:** reaching 60% requires **+13.2 to +14.0 pp** (~14 extra wins per 100 games).
- **Constraint wall:** `LIVE_ONLY_GATES` + `STOP_TRAINING_FINAL` + no protected edits + fixed 2.6 Hog Cycle deck leaves **zero viable cheap levers** to reach 60%.
- **Two new verified findings from this read-only audit:**
  1. **One-sided Evo/Hero sim asymmetry is observable in existing live logs.** While `players[].evo` and `players[].heroes` are empty in `0/65,567` frames (even for our own player), **`units[].name` on the board exposes opponent Hero forms in `119/141` (84.4%) games and Evo forms (`_EV1`/`Evo`) in `130/141` (92.2%) games.** In S1 `live_pool_eval`, our bot ran `HOG26_HERO_IG` (`evolved=("Skeletons","Cannon"), heroes=("IceGolemite",)`) against opponents stripped to `evolved=(), heroes=()` — a structural one-sided power handicap favoring our bot in sim.
  2. **True live OT WR correction (reporting hygiene).** `SIM_FIDELITY_BLOCKER.md:15` computed live OT WR as `66/131 = 50.4%`, dividing *all* 66 wins (including 9 regulation wins) by 131 OT games. Independent re-scan of `index.jsonl` gives: **131/141 OT (92.9%)**, regulation `9W-1L`, **OT `57W-74L = 43.5%`** (climb b1–b11: `104/111` OT, reg `7W-0L`, OT `45W-59L = 43.3%`). The S1 sim OT WR gap (`194/299 = 64.9%`) is therefore **+21.4 pp**, larger than previously stated.
- **Prior BC attempt checked:** `artifacts/red_seat_bc/` (Tasks 8–9) already ran a head-only v80 BC fine-tune on 1,897 opponent plays and **failed validation** (`best_league2` `31.2%` vs live `47.5%`, `stageC4` `50.0%` vs `<=42%`, ranking wrong). However, the repo now holds **569 recorded games (~26,850 our plays, ~260,198 frames)** — roughly an order of magnitude more opponent-play data than Task 8 used.
- **Recommendation:** Do **not** blindly launch training or spend 16–63 h on small live A/Bs. Request **one bounded owner decision**: approve **Path C-sim first** (a cheap CPU-only Evo/Hero reconstruction probe on existing recorded frames to measure how much of the +17.9 pp sim→live gap closes), **paired with** deciding which capability path (**B** live-grounded training, **C2** targeted hook/policy, or **D** deck/counter-pick) you are willing to fund if/when you want to chase +14 pp live. **R1 (`LIVE_ONLY_GATES`) stays binding for every promotion** regardless.

---

## 2. Verified State & Ledger Reconciliation

Re-scanned directly from all 48 `artifacts/matches/*/index.jsonl` files (did **not** use absent `rows.jsonl` or stale `artifacts/climb_last30.json`):

| Subset | Games | Wins | WR | Wilson90 CI | Notes |
|---|---:|---:|---:|---|---|
| All recorded sessions (48) | 569 | 239 | 42.0% | [38.6, 45.4] | matches `TASK22_CLOSURE.md` |
| `task20E_climb_b1..b10` | 100 | 46 | 46.0% | [38.0, 54.2] | commit `63b0556` |
| `task20E_climb_b1..b11` | 111 | 52 | 46.85% | [39.2, 54.6] | b11 = 6W/11 (54.5%; partial excluded) |
| Last-30 across b1–b11 (`started_utc` order) | 30 | 15 | 50.0% | [35.6, 64.4] | `climb_last30.json` is stale (14/30 pre-b11) |
| `r3_eval` (canary 7 + part2 3 + live30 20) | 30 | 14 | 46.7% | [32.6, 61.3] | no `final_stats` |
| **Combined r3 corpus (`r3_eval` + b1–b11)** | **141** | **66** | **46.8%** | **[40.0, 53.7]** | **131 OT (92.9%); reg 9W-1L; OT 57W-74L (43.5%)** |

Per-batch climb: b1 4/10, b2 5/10, b3 5/10, b4 5/10, b5 5/10, b6 3/10, b7 5/10, b8 5/10, b9 4/10, b10 5/10, b11 6/11. No climb session exceeds 54.5%. The "~60% live climb WR" claim remains **STRUCK**.

### Git baseline note
`git status --porcelain` shows exactly the **6 expected owner-modified protected files**, untouched:
`hog26/auto_requeue.py`, `hog26/finetune_everlight.py`, `hog26/firstlight_bridge.py`, `hog26/fl_tournament.py`, `hog26/hero_ability.py`, `hog26/play_live.py`.
(`hog26/fl_debug_server.py` was already committed cleanly at `18ac6ca` and shows no uncommitted diff.)

### Pre-existing audits confirmed (no fixes applied)
Already committed at `442c64f` and verified on disk:
- `artifacts/Everlight_OT_task22_r1/diagnosis/b5_siege_audit.md`: b5 Siege `M20261225T014445_61697_0002` is a one-off live client/frame freeze cascade (85 failed `play_result`s: 64 `stale`, 21 `replaced by a newer play`; hand frozen 259 frames, elixir pinned at 10k for 224 frames). Only occurrence across 141 games / 65,567 frames; ~1 game impact.
- `artifacts/Everlight_OT_task22_r1/diagnosis/conversion_hook_audit.md`: no HP-gated (`enemy princess < 1000`) conversion hook exists. Only time-gated `--fl-ot-gate-bias` (`tick >= 3600`, `null` in all climb configs).
- `artifacts/Everlight_OT_task22_r1/diagnosis/telemetry_gaps.md`: `climb_last30.json` stale (pre-b11); recorder `'converted'` / `'overtime'` flags never true; live latency p99 not emitted (solo sim p99 ≈ 41 ms only).

---

## 3. The +14 pp Math & Live Validation Cost Floor

### Loss anatomy (`n=141`, 75 losses; 74/75 in OT)
| Loss bucket | Count | Share of corpus | Ceiling if fixed completely | Type of fix required |
|---|---:|---:|---:|---|
| **Never reached enemy `<1000` HP** | ~38 | 27.0% | ~+27 pp (theoretical) | **Policy / matchup / deck improvement** (chip & defense) |
| **Fell a tower but out-converted** (crown race loss) | ~19 | 13.5% | ~+13 pp (theoretical) | Defense + OT race / pacing |
| **Reached `<1000` HP but never converted** | ~18 | 12.8% | ~+13 pp (theoretical; realistic ~+3–6 pp) | Closing / lethal conversion |

**Key strategic fact:** an inference-only conversion guardrail touches *at most* the ~18 reached-but-unconverted losses (realistic gain: low-to-mid single-digit pp). It does **zero** for the **~38 never-reached losses**. Reaching 60% (+14 pp) realistically requires lifting **disaster cells (~25% → ~50%, ≈ +8–10 pp)** *plus* **closing/race gains (+4–6 pp)** — i.e., a policy-level or matchup/deck-level jump, not a micro-tweak.

### Live-gate cost table (unpaired two-arm, baseline `p0 = 0.468`, @3.5 min/game)
| Target lift Δ | CI90 half-width (`z=1.645`, ~50% power at Δ) | 80%-power (`α=0.05` 1-sided, `β=0.20`) |
|---:|---|---|
| **+5 pp** | 540/arm = **1,080 games (≈63 h)** | 1,234/arm = **2,468 games (≈144 h)** |
| **+8 pp** | 210/arm = **420 games (≈24.5 h)** | 480/arm = **960 games (≈56 h)** |
| **+10 pp** | 134/arm = **268 games (≈15.6 h)** | 306/arm = **612 games (≈35.7 h)** |
| **+14 pp** | 68/arm = **136 games (≈7.9 h)** | 154/arm = **308 games (≈18.0 h)** |

*Single-arm confirmation that absolute WR exceeds 50% (Wilson90 lower > 50%):* at observed 60% WR requires **~65 games (~3.8 h)**; at 57% requires **~103 games (~6.0 h)**.  
*Implication:* Effects under ~+8 pp cannot be reliably validated live on a reasonable single-device budget. Only large capability jumps justify live spend.

---

## 4. The Constraint Wall & Four Paths (A / B / C / D)

Standing rules currently block every path to +14 pp:
`R1 LIVE_ONLY_GATES` + `R2 STOP_TRAINING_FINAL` + `R3 NO protected edits` + `R6 Fixed 2.6 deck`.

To move toward 60%, the owner must explicitly relax **one** constraint:

| Path | Constraint relaxed | Expected WR lift (honest) | Cost (games / time) | Key risk | Required approvals |
|---|---|---|---|---|---|
| **A — Accept plateau** | None (goal relaxed from 60%) | **0 pp** (stays ~46–47%) | **0 games / 0 h** | Gives up 60% target for now | None (status quo) |
| **B — Live-in-the-loop training + full-corpus red-BC** | `R2` (`STOP_TRAINING_FINAL`); large live budget | **Unknown** (plausible ceiling +5 to +14 pp *if* training signal matches live; unproven) | **Phase B1 CPU/offline:** ~4–12 h. **Phase B2 live A/B:** 268–612 games (**16–36 h**) + optional pilot training | High: prior Task-22 overfit sim (+23 pp lockstep, −8.8 pp bridge); Task-8 red-BC (1,897 rows) failed ranking | Owner approval for new hypothesis, training run, and live budget |
| **C1 — Sim fidelity calibration (Evo/Hero + refusal model)** | Eval-only `live_pool` update; optionally `R3` if adding refusal model / decoder fields | **0 pp directly** (diagnostic/enabler — unlocks trustworthy screening for B/C2) | **~0 live games**; CPU **~2.1 h** (300 games @ workers=8, 7,589 s) | May shrink gap partially without matching OT/ranking; still requires live gate for promotion | Owner approval to build a **new** versioned pool (`pool_v2.json`, leaving `pool.json` untouched) & run sim; `R3` if touching bridge |
| **C2 — Protected-edit HP-gated conversion hook** | `R3` (`NO protected edits`) | **Low: ~+1 to +5 pp** (ceiling bounded by ~18 reached-unconverted losses; **cannot reach 60% alone**) | **Engineering:** small diff + tests. **Live validation:** **16–63+ h** (unfeasible to prove small Δ!) | Risk of hurting defense/elixir timing; effect likely below live cost floor | Owner `R3` diff sign-off + live A/B budget |
| **D — Deck / counter-pick change** | `R6` (fixed 2.6 Hog Cycle deck) | **Unknown** (targets ~38 never-reached losses; **best theoretical single lever** for matchup-limited cells, but policy must generalize to new deck!) | **Pilot screen:** 100–136+ games (**6–8 h** per candidate deck); **80%-power A/B:** 308–612 games (**18–36 h**) | Policy checkpoints are 2.6-specialized (`best_blue.pt` trained on 2.6); switching decks likely requires general `v80` or fresh training (`R2`) | Owner `R6` relaxation (+ `R2` if new deck needs fine-tuning) + live budget |

**No secret fifth option exists.**

---

## 5. Detailed Designs for Paths B, C, and D

### Path B — Live-in-the-Loop Program (Opponent Modeling + Live A/B)

Why prior attempts failed and what must be **genuinely new** (to satisfy `R2`):
1. **Why Task-22 failed:** optimized on lockstep training-eval (`v80` passive defense, zero Evos/Heroes, zero refusals) → overfit lockstep (+23.1 pp disaster) and regressed on bridge (−8.8 pp disaster, Lava 0/10 vs 8/10, Cannon spam 5.5/g vs 4.1/g).
2. **Why Task-8 `red_seat_bc` failed:** head-only fine-tune on just **1,897 plays** (`train_and_eval.json`) crushed `best_league2` (`31.2%` vs live `47.5%`) and mis-ranked `stageC4` (`50.0%` vs `<=42%`).

**Proposed new hypothesis (only if Path C1 shows Evo/Hero calibration helps, OR run directly with live gating):**
- *Hypothesis B-H1:* Live-ladder opponents play materially differently from `v80@0.50` across **full-corpus** recorded trajectories (now **569 games / ~26,850 our plays / ~260,198 frames**, ~14× larger than Task-8's corpus) AND run real Evo/Hero forms (92.2% / 84.4% of games). Training blue policy against an **ensemble** of: (i) full-corpus multi-archetype red-BC policy (validated on held-out live sessions for WR + ranking + per-archetype error, NOT just 32 games), (ii) existing `v80` + red exploiters, and (iii) Evo/Hero-equipped opponent decks (`C1`) will transfer to live without Task-22's lockstep overfit or Cannon-spam collapse.
- **Stage B0 (offline validation gate, no blue training yet):**
  - Extract opponent plays from all 569 games (disjoint train/val split by session).
  - Train archetype-aware / full-corpus red-BC (compare head-only vs LoRA/partial-unfreeze).
  - **Pass gate (pre-registered):** held-out `r3` + `stageC3` + `best_league2` + `stageC4` evaluation matches live WR within ±5 pp on ≥2 checkpoints AND preserves ranking order AND improves Spearman `ρ` over S1's `0.23` (all-16) / `0.74` (n≥6). If Stage B0 fails, **STOP** — do not train blue on an uncalibrated opponent.
- **Stage B1 (blue PPO training — only if B0 passes):**
  - Fresh seeds disjoint from validation and training; KL ceiling `≤0.025`; LR bounded; retention floors on general pool, elixir avg (`≥5.45`), under-3-el rate (`≤0.145`), **and building-play floor/ceiling** (Cannon plays/game within `[0.8×, 1.2×]` of r3's `4.1/g` on Lava/disaster to catch Task-22's 5.5/g spam signature immediately).
  - Resume checkpointing every 10 updates; wall cap pre-registered.
- **Stage B2 (live A/B gate — binding per `R1`):**
  - Arms: `r3` (`best_blue.pt`) vs candidate, identical flags (`--fl-gate-bias 0.5 --anti-leak-ticks 40 --bridge-defense-ticks 0`, hero OFF, commit-sync ON).
  - Randomization: **interleaved blocks of 5–10 games** (A/B/B/A) to neutralize time-of-day / trophy-band / meta drift; log `started_utc`, league/trophy band, archetype.
  - Sample size: minimum **136 games (68/arm, ~8 h)** for a +14 pp screen; **268 games (134/arm, ~15.6 h)** for +10 pp CI90; **308 games (154/arm, ~18 h)** for +14 pp at 80% power.
  - Kill switches: abort immediately if rolling 20-game candidate refusals `≥2/game` (excluding one-off client-freeze signatures), systemic play loops, or rolling 40-game WR trails r3 by `>−12 pp`.
  - Promotion rule: unpaired two-proportion diff + Wilson90 CI lower bound `> 0` (exact discordance NOT used for live, since live opponents are unpaired).

**Budget summary (Path B):** ~10–20 h CPU/training + **16–36 h live** (single device @3.5 min/game). **High cost, moderate-to-low success probability unless B0/C1 solves calibration first.**

---

### Path C — Minimal Protected-Edit / Fidelity Exception

Two distinct sub-options — **do not conflate them**:

#### C1: Sim Fidelity Upgrade (Recommended First Probe)
*Directly attacks the newly verified 84.4% Hero / 92.2% Evo asymmetry discovered in this audit:*
- **Data source (already on disk, no live games needed):** across all 141 r3 live games, `units[].name` exposes opponent forms:
  - **Hero forms in `119/141` (84.4%) games** (`ElectroWizardHero` 21, `ValkyrieHero` 15, `BowlerHero` 15, `IceWizardHero` 14, `MiniPekkaHero` 10, `KnightHero` 8, `BerserkerHero` 8, `DarkPrinceHero` 7, …).
  - **Evo forms in `130/141` (92.2%) games** (`BattleRam_EV1` 19, `Barbarian_EV1` 18, `RageBarbarian_EV1` 15, `AngryBarbarian_EV1` 13, `Witch_EV1` 12, …).
- **Minimal diff scope (new versioned files first, zero protected edits for step 1!):**
  - New `hog26/live_pool_v2.py` (or flag in a new runner) creating `artifacts/live_pool_v2/pool_v2.json` — leaving `artifacts/live_pool/pool.json` untouched — mapping observed `*_EV1` / `*Evo*` and `*Hero` unit names back to each opponent's 8-card deck to populate `DeckSpec(..., evolved=tuple(...), heroes=tuple(...))` (matching `league4_sim.py`'s existing support).
  - Note: **only if** owner also approves simulating refusals / commit-delay jitter or fixing `players[].evo`/`heroes` decoding in live frames does C1 touch protected files (`hog26/firstlight_bridge.py`, `hog26/play_live.py`, `hog26/fl_debug_server.py`).
- **Expected outcome:** directly tests how much of S1's **+17.9 pp WR gap** (`64.7%` vs `46.8%`) and **+21.4 pp OT-WR gap** (`64.9%` vs `43.5%`) comes from our one-sided `2 Evo + 1 Hero vs 0/0` sim handicap.
- **Cost:** ~2.1 h CPU (300 games @ workers=8, ~25.3 s/game from S1 benchmark); **0 live games**.
- **Risk:** low (read-only on live data; new versioned pool; easy rollback by deletion). Caveat: `live_pool_eval` **still** cannot certify promotion (`R1` stands) even if the gap shrinks; it only tells us whether sim screening becomes trustworthy enough to unlock B1!

#### C2: HP-Gated Lethal Conversion Hook (NOT Recommended as Standalone 60% Plan)
- **Exact protected files/functions to touch (verified on disk):**
  - `hog26/firstlight_bridge.py`:
    - `__init__` (around lines 1200–1260): add optional `lethal_hp_threshold: int = 0` and `lethal_gate_bias: float | None = None` (default OFF → exact backward compatibility).
    - `active_gate_bias(self, frame)` (lines 1359–1380): add enemy princess HP check (`min(p for p in opp_tower_hp[1:3] if p > 0) < threshold`) alongside the existing `tick >= 3600` OT check; emit telemetry counter `lethal_hook_active`.
    - Optional spell-only lethal override would additionally require modifying `_apply_counter_efficiency` / `step` around lines 3245–3295 **and** `hog26/fl_debug_server.py` (`handle()` lines 100–400, payload `gate_bias` / candidate bias) — substantially higher risk.
  - `hog26/play_live.py`:
    - CLI flags + `_make_bridge()` (lines 277–310): pass new opt-in flags through and record them in `run_config.json`.
- **Rollback plan:** default flags = `0` / `None` (no-op); git revert of the isolated commit restores exact prior behavior.
- **Why C2 does NOT solve 60%:** touches **at most ~18 games** (reached `<1000` HP without converting). Realistic lift is **+1 to +5 pp**, which costs **~63–144 h** to prove live and leaves the **~38 never-reached losses** completely untouched.

---

### Path D — Deck / Counter-Pick Change (`R6` Relaxation)

- **Problem targeted:** the **~38 never-reached losses** (27% of the corpus) where 2.6 Hog Cycle cannot crack the opponent's tower.
- **Weakest live cells (corpus `n=141`, small samples flagged):**
  - **Graveyard:** `1/6 = 16.7%` `[3.8, 50.2]` (2/5 losses never reached, 2/5 out-converted)
  - **Elixir Golem:** `1/4 = 25.0%` `[5.8, 64.4]` (4/4 reached & fell — pure crown-race/defense collapse!)
  - **Sparky:** `2/7 = 28.6%` `[10.0, 59.1]` (only 3/7 reached `<1000`!)
  - **Royal Hogs:** `4/12 = 33.3%` `[15.9, 56.9]` (lowest multi-game reach: **6/12 = 50%**; 8 OT losses!)
  - **Goblin Drill:** `1/3 = 33.3%` `[7.8, 74.6]` (1/3 reached)
  - **Siege (X-Bow/Mortar):** `4/9 = 44.4%` `[21.8, 69.7]` (6/9 reached)
  *(Note: strong cells to preserve: Hog Cycle `8/10 = 80%`, Golem `9/15 = 60%`, Bridge Spam/PEKKA `15/29 = 51.7%`.)*
- **Candidate deck-change families (concept-level — NOT certified without live test):**
  1. **Splash/anti-swarm upgrade over 2.6** (e.g., **Hog EQ + Firecracker/Bomb Tower** or **Royal Hogs EQ**) — attacks Royal Hogs/Drill/Siege matchup holes where Cannon + Log + Ice Spirit lack consistent splash/building-break.
  2. **Heavy spell / splash-control** (e.g., **Miner/Poison** or **Splashyard**) — targets Graveyard, Sparky, Royal Hogs defensive ceilings and turns never-reached chip stalls into reliable spell-cycle wins.
- **Critical technical constraint:** `best_blue.pt` (`r3`) was **fine-tuned specifically for Classic 2.6 Hog Cycle** (`HOG26_HERO_IG`). Playing a completely different 8-card deck with `r3` is out-of-distribution; you must either evaluate the **general** `v80` policy (`v15-general-il100-kl5e-2-v80.pt`) on the new deck (no training needed, fast pilot) **or** relax `R2` to fine-tune on the new deck.
- **Live validation cost:**
  - **Cheap kill-screen pilot (v80 + new deck vs r3 2.6):** 60–80 games total (~3.5–4.7 h) — only to abort obvious losers (`<35%`).
  - **Decision-grade A/B (+14 pp CI90 / 80% power):** **136 games (~8 h)** to **308 games (~18 h)** interleaved.
- **Note on fixed-deck Hero swap:** swapping Hero slot (`HOG26_HERO_MUSK` vs `HOG26_HERO_IG`) is technically a deck/Evo-Hero change; current Hero ability already failed gate (+4.0 pp incl. 0), so do not treat Hero swap as a substitute for a matchup-changing archetype swap without pre-registration.

---

## 6. Explicitly Rejected Ideas (Settled — Do Not Re-Open)

| Idea | Reason rejected |
|---|---|
| **Sim-gated promotion** | Violates `R1 LIVE_ONLY_GATES`. Sim is +17.9 pp optimistic (+21.4 pp OT-WR optimistic). |
| **Resurrecting Hero abilities** | Failed fixed-base gate (+4.0 pp `[-2.0, +10.0]`, required `≥+5 pp` excl. 0). Post-hoc Drill/Lava/Siege subpool is not gate-grade. |
| **Applying a Cannon cap to r3** | Misattribution: Cannon spam (`5.5/g` vs `4.1/g`) was the **Task-22 candidate's** behavior on Lava, not r3's defect. |
| **Treating `--fl-ot-gate-bias` as the conversion hook** | It is **time-gated** (`tick >= 3600`), not tower-HP-gated, and `null` in all climb configs. Validating it live costs 16–63 h for a likely small effect. |
| **Small tweaks below the live cost floor (<+8 pp)** | +5 pp requires ~1,080–2,468 live games (~63–144 h) unpaired. Economically unvalidatable on 1 device. |
| **Opponent-mode mirror arms / lockstep selection** | Bridge opponent is already deterministic biased-argmax (`0.00 pp` swing, 112/112 identical rows); lockstep 28.8% ≈ live 29.4% is a strata coincidence. |

---

## 7. Recommended Sequence (Pending Owner Decision)

1. **Immediate (recommended): Approve `C1-eval` (0 live hours, ~2.1 h CPU).**
   - Build versioned `artifacts/live_pool_v2/pool_v2.json` reconstructing opponent `evolved` and `heroes` tuples from the already-recorded `units[].name` fields (`92.2%` Evo / `84.4%` Hero presence). Leave `pool.json` and all 6 protected files untouched.
   - Run S1-equivalent r3 base eval (300 games, `workers=8`, ~7,589 s) to measure how much of the **+17.9 pp WR gap** and **+21.4 pp OT-WR gap** closes.
   - **Decision rule (pre-registered before running):**
     - If sim WR drops within `±6 pp` of live `46.8%` *and* `n≥6` Spearman `ρ ≥ 0.70`, sim becomes credible enough to screen **Path B** (full-corpus red-BC + blue PPO) before live spend.
     - If gap remains `> +8 pp`, sim-side Evo/Hero alone is insufficient → skip further sim tweaking and choose directly between **A (accept ~46%)**, **D (new deck live pilot)**, or **B (direct live-gated training)**.
2. **Parallel owner choice on the +14 pp target:**
   - Choose **A** (ship r3 at ~46%), **B** (budget 16–36 h live + new training run), **C2** (only if accepting <+5 pp ceiling — not recommended), or **D** (relax fixed 2.6 deck for a live v80/new-deck pilot).

**Stop condition:** Nothing from Paths B, C1, C2, or D has been launched. Waiting for explicit owner sign-off.
