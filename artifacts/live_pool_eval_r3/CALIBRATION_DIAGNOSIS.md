# S1 Calibration Diagnosis — live-matched pool vs bridge gate vs live r3

Read-only diagnosis. No training, no live games, no protected edits, no promotion, no gate changes, no simulator runs.
`artifacts/live_pool/pool.json` sha256 verified unchanged: `ec59dd505594ca90295bbd906a3cf080c82e879c634e84e5071b8ce30796c30d`.

## 1. Opponent configuration

### 1a. `hog26/live_pool_eval.py` + `artifacts/live_pool/pool.json` (S1, n=300, seeds 60000..60299)

Every one of the 300 specs uses the **same general v80 policy**: `opp_style="v80_050"`, `opp_ckpt=/Users/dhruveshgujar/Desktop/Slash_royale/refs/FirstLight_CR_yes_delay/checkpoints/Everlight/v15-general-il100-kl5e-2-v80.pt`, `opp_gate=0.50`. **Zero exploiter `best_red.pt` / `last_red.pt` slots and zero other opponent policies.** Engine `client="16.635"`, `command_delay_ticks=20`, `decision_ms=spec["decision_ms"]=500`, `max_steps=ceil(315000/500)=630`. **No elixir handicaps**: `_run_one` calls `make_league4_env` directly without a mutator override, so default `MatchSetup.elixir_milli=[6000,6000]` (6/6) applies; no `_make_handicap_mutator`. Our bridge = `SyncedFirstLightBridge(r3 best_blue.pt, gate_bias=0.50, ot_gate_bias=None, sample=False, anti_leak_ticks=40, bridge_defense_ticks=0, hero_coding="off", enable_hero_abilities=False, synced=True)`; opponent bridge = `FirstLightBridge(V80_CKPT, gate_bias=0.50, anti_leak_ticks=40, bridge_defense_ticks=0)`.

| Archetype | pool specs | opp policy | checkpoint | opp_gate | decision_ms | command_delay | elixir handicap |
|---|---:|---|---|---:|---:|---:|---|
| Bridge Spam / Pekka | 62 | v80 general | v15-…-v80.pt | 0.50 | 500 | 20 ticks | none (6/6) |
| Golem | 32 | v80 general | v15-…-v80.pt | 0.50 | 500 | 20 ticks | none (6/6) |
| Other / Off-Meta | 32 | v80 general | v15-…-v80.pt | 0.50 | 500 | 20 ticks | none (6/6) |
| Log Bait | 30 | v80 general | v15-…-v80.pt | 0.50 | 500 | 20 ticks | none (6/6) |
| Royal Hogs | 26 | v80 general | v15-…-v80.pt | 0.50 | 500 | 20 ticks | none (6/6) |
| Hog Cycle | 21 | v80 general | v15-…-v80.pt | 0.50 | 500 | 20 ticks | none (6/6) |
| Siege (X-Bow/Mortar) | 19 | v80 general | v15-…-v80.pt | 0.50 | 500 | 20 ticks | none (6/6) |
| Giant Beatdown | 17 | v80 general | v15-…-v80.pt | 0.50 | 500 | 20 ticks | none (6/6) |
| Sparky | 15 | v80 general | v15-…-v80.pt | 0.50 | 500 | 20 ticks | none (6/6) |
| Graveyard | 13 | v80 general | v15-…-v80.pt | 0.50 | 500 | 20 ticks | none (6/6) |
| Elixir Golem | 9 | v80 general | v15-…-v80.pt | 0.50 | 500 | 20 ticks | none (6/6) |
| Goblin Drill | 6 | v80 general | v15-…-v80.pt | 0.50 | 500 | 20 ticks | none (6/6) |
| LumberLoon / Balloon | 6 | v80 general | v15-…-v80.pt | 0.50 | 500 | 20 ticks | none (6/6) |
| Miner Control | 6 | v80 general | v15-…-v80.pt | 0.50 | 500 | 20 ticks | none (6/6) |
| Lava Hound | 4 | v80 general | v15-…-v80.pt | 0.50 | 500 | 20 ticks | none (6/6) |
| Royal Giant | 2 | v80 general | v15-…-v80.pt | 0.50 | 500 | 20 ticks | none (6/6) |

### 1b. Comparison configurations (why the three base numbers differ)

| Eval | specs / seeds | opponent policy mix | decision_ms / delay | elixir handicap | agent / opp bridge |
|---|---|---|---|---|---|
| **S1 live_pool_eval base** | 300 / 60000..60299; 120 observed live decks at live archetype frequencies | **100% v80 general @0.50** | 500 / 20 | none (6/6) | Synced (ours) / FirstLightBridge (v80) @0.50, al40, bd0, hero off |
| **Task-22 bridge gate base** (`gate_result.json`, `task20_screen.OPP_STYLES` + `train_ot_targeted._bridge_run_one`) | 300 / 50000..50299; 8 styles × 37–38, 16 curated boss/custom decks | v80 @0.50 (38), v80 @0.80 (38), **red specialist exploiters** `bs_pekka` = `artifacts/Everlight_red_exploiters_bs/l4_pekka_bridge/best_red.pt` (38) and `bs_ram` = `…/l4_ram_ewiz_hut/best_red.pt` (38) — v80-template fine-tuned red exploiters (`last_red.pt` also exists on disk but the gate points to `best_red.pt`); plus 4 v80@0.50 hard styles (drill/lava/siege/graveyard = 148 specs) | 500 / 20 | none (6/6) | Synced (ours) @0.50 / FirstLightBridge (opp) @style gate, al40, bd0, hero off; `sample=False` |
| **Lockstep training-eval disaster** (`report.json` eval@0, `train_ot_targeted._eval_suites`) | 52 = 13 disaster decks × 4 / 885000..885051 (eval seed 880000+5000+idx) | in-process `BatchedPolicy(anchor, mode="argmax", gate_bias=1.5)` on both sides; **no bridge wrapper**; `opp_elixir_delta=0.0` for disaster (1.0 for general), `ShuffleMode.INDEPENDENT` | 500 / 20 | none for disaster (6/6) | none (direct tensorizer) |

### 1c. Deck/archetype reconstruction from live logs
`hog26.live_pool.decode_live_corpus()` reads the 14 indexed r3 live-default sessions (30 `r3_eval` + 111 `task20E_climb_b1..b11`, 2 `*.partial.jsonl` excluded), loads `index.jsonl` for `our_team` and `outcome`, and parses the first informative `kind="frame"` line of each `matches/*.jsonl`: `base64.b64decode(msgpack_b64)` → `msgspec.msgpack.decode` → `players[1 - our_team].deck` → sorted 8-card multiset. Archetype uses `classify_archetype` copied verbatim from `hog26/diag_matchup_profile.py` (which itself crashes on the current bridge and was left untouched). Result: **141 games, 66W/75L = 46.8%, 120 distinct decks, 116 distinct card names**, exact reconciliation to `loss_review_by_archetype.md` §2 (n and W per archetype). Quotas use deterministic largest-remainder apportionment on archetype counts then on deck counts within each archetype; all 120 decks are passed directly to `make_league4_env` as `DeckSpec(name=live_<hash12>, cards=tuple(deck), evolved=(), heroes=())` — no boss-deck registry edit and no modal fallback.

## 2. Pool reconciliation — why 64.7% vs 51.7% vs 46.8%, and 28.8% vs 29.4% vs 52.1%

**Baseline numbers (all base / r3 arm):**
- S1 live-pool base: **194/300 = 64.7% [60.0, 69.1]**
- Task-22 bridge-gate base: **155/300 = 51.7% [46.9, 56.4]**
- Live r3 corpus: **66/141 = 46.8% [40.0, 53.7]**

**Opponent-strength lever: REFUTED as the prime lever.** Quantitative checks from existing artifacts:
1. Reweight the gate's 8 per-style base WRs (`gate_result.json::by_style`) onto the S1 live-pool archetype quotas (S0 `calibration.json` mapping): **52.4%**, only **+0.7 pp** above gate's 51.7%. Archetype *frequency* differences explain almost none of the +13.0 pp gate→S1 sim gap.
2. Replace the gate's two exploiter specialist styles (`bs_pekka` 21/38, `bs_ram` 20/38) and `v80_080` (17/38) with the `v80_050` rate (20/38): gate base becomes **52.3% (+0.7 pp)**. Opponent checkpoint/bias mix explains <1 pp.
3. `FINAL_PROBE.md` (H2 mirror, runtime-verified `sample=False` biased_argmax): forcing the bridge opponent to argmax gives **0.00 pp** paired swing (base 56/112 = 50.0%, candidate 47/112 = 42.0%, identical to bridge-live rows) — opponent decode mode is not the lever.
4. `DIAGNOSIS_REPORT.md` D1 anti-leak/commit-sync ablation: arms differ by at most **0.83 pp** — agent/opponent wrapper config is not the lever.
5. `diag_red_handicap.json` (Task 5): `start_elixir +1` to red moves mean WR to 50.0% (abs err 1.40 pp) but shifts individual loss drivers by up to 50 pp (`handicap_calibrates=false`, recommended `build_red_seat_from_live_bc`) — a handicap calibrates the mean only, not the pattern, and a live-BC red policy requires training (out of scope).

**What actually drives the 13.0 pp gate→S1 sim gap:** deck×policy interaction, not frequencies. The gate over-weights 4 hard styles at **148/300 = 49.3%** (drill 37, lava 37, siege 37, graveyard 37) plus 2 red-exploiter cells (76/300 = 25.3%), all on 16 curated boss/custom decks; S1 has those 4 archetypes at only **42/300 = 14.0%** and uses **120 real ladder decks** against a single general v80@0.50 policy. On matched archetypes the deck/policy change is large: BS/Pekka 55.3% (`bs_pekka` exploiter on `l4_pekka_bridge`) → 72.6% (v80@0.50 on 62 specs spanning observed live decks); Drill 48.6% (`l4_goblin_drill`) → 100.0% (6/6 on 3 observed live decks); Graveyard 5.4% → 23.1%; Siege 78.4% → 68.4%; Lava 75.7% → 50.0%. S1's easiest large cells (Golem 81.2% 32 specs, Other/Off-Meta 78.1% 32, BS/Pekka 72.6% 62, Hog Cycle 85.7% 21) make up 147/300 = 49% of the pool.

**What drives the 17.9 pp S1→live gap:** structural sim-vs-live dynamics, not opponent checkpoint selection. Live opponents use real Evo/Hero forms and live client/bridge behavior; S1 constructs every opponent `DeckSpec` with `evolved=(), heroes=()` (all-zero forms) and the sim calls `sent(True)` on every play (refusals structurally 0). Live: **103/141 reached <1000, 85 converted**, **74/75 losses were OT-unconverted**; S1: **260/300 reached <1000 (86.7%), 201 converted**, 106 losses all in OT. Sim v80@0.50 is simultaneously too passive in regulation defense (0/300 regulation wins by r3) and too beatable once OT conversion begins (194 OT wins / 299 OT games = 64.9% vs live 66/131 OT wins = 50.4%).

**Lockstep disaster 28.8% ≈ live disaster 29.4% — coincidence of two different strata, not validation:**
- Lockstep `28.8%` = **15/52** (`report.json` eval@0, seeds 885000..885051), covering 13 decks whose archetypes are {Goblin Drill, Lava Hound, Siege, Sparky, Graveyard, Bridge Spam/Pekka} — it **includes Siege and BS/Pekka, excludes Royal Hogs and Elixir Golem**, and runs in-process argmax `gate_bias=1.5` with no bridge wrapper.
- Live disaster stratum = **10/34 = 29.4%** {Royal Hogs 4/12, Sparky 2/7, Elixir Golem 1/4, Goblin Drill 1/3, Graveyard 1/6, Lava Hound 1/2} — a different 6-archetype set.
- Bridge-gate `disaster_pool` = **77/148 = 52.0%** (drill/lava/siege/graveyard styles at 49.3% of the gate pool), which coincidentally matches S1's live-defined disaster stratum **38/73 = 52.1%**; again these are different strata (S1's includes Royal Hogs 13/26, Elixir Golem 8/9, Sparky 6/15, Lava 2/4).
- Therefore the near-equality `28.8% ≈ 29.4%` is **not** evidence that lockstep matches live; it is two unrelated combinations landing at the same mean, with different decks, opponents, and conversion dynamics.

## 3. OT-share cause hypothesis (sim 299/300 = 99.7% vs live 131/141 = 92.9%)

1. **Not an engine OT-transition bug.** `client_overrides("16.635")` returns `{}`, so the engine uses default calibration (3600-tick regulation boundary, 20 ticks/s); S1 `overtime = ticks >= 3600` matches the live convention in `loss_review_by_archetype.md` §1. Both corpora measure the same boundary.
2. **Regulation-close behavior is the main cause.** Live has **10/141 games ending before tick 3600** (9 wins, 1 loss; all decided by a fallen princess tower, crowns `[0,1]/[0,2]/[1,0]`), i.e. r3 converts a regulation tower in **6.4%** of live games. Sim has **1/300 regulation game** (3309 ticks, a loss) and **0/300 regulation wins**: v80@0.50 on 6/6 elixir never allows r3 to destroy a princess tower in 3:00, so virtually every game drags into OT.
3. **Opponent aggression is asymmetric across phases.** Sim damage is back-loaded: 86.7% of sim games reach <1000 HP and 67.0% fell a tower, yet 0 regulation wins — the damage lands in OT/crown-race, where v80 general (no Evo/Hero, no refusals, no tower-nudge/commit cascade) loses 64.9% of OT games. Live opponents are more lethal/harder to convert in OT (74/75 live losses OT-unconverted; only 50.4% of live OT games won by r3) but occasionally concede a regulation tower (9 times).
4. **Missing live wrapper dynamics amplify OT persistence and losses.** Sim has no client play refusals (`sent(True)` always; live 100/6816 play failures, 1 b5 Siege game with 85 failures driving 90 `refusal_slot_blocked` / 54 `pending_timeouts`), no `anti_leak_forced`/`commit_forced` cascade, and zero Evo/Hero card forms.

**Hypothesis:** the +6.8 pp sim OT excess is caused primarily by **v80@0.50's regulation defense never conceding a tower (0/300) combined with OT-only damage conversion**, not by an OT-transition-tick mismatch; the +17.9 pp sim WR excess additionally requires **live client/refusal/Evo-Hero fidelity** that the current simulator lacks.

## 4. Deck fidelity spot-check (10 decks vs source live frames)

Independent re-decode of the 10 selected pool specs from `live_pool.decode_live_corpus()` and comparison against `pool.json` (sorted 8-card multiset) and `RustEngine(calibration_overrides=client_overrides("16.635")).cards()`.

| seed | archetype | live source session / match_id | cards | exact multiset match | all cards engine-known |
|---:|---|---|---:|---|---|
| 60240 | Royal Hogs | `blue_league_r3_live30/M20261223T125934_1756_0011` | 8 | yes | yes |
| 60285 | Sparky | `blue_league_r3_canary10/M20261223T105318_7280_0001` | 8 | yes | yes |
| 60062 | Elixir Golem | `task20E_climb_b1/M20261224T230747_54757_0002` | 8 | yes | yes |
| 60266 | Siege (X-Bow/Mortar) | `task20E_climb_b4/M20261225T011641_61291_0005` | 8 | yes | yes |
| 60126 | Graveyard | `task20E_climb_b3/M20261225T003203_60874_0004` | 8 | yes | yes |
| 60088 | Goblin Drill | `task20E_climb_b3/M20261225T003919_60874_0006` | 8 | yes | yes |
| 60160 | Lava Hound | `task20E_climb_b7/M20261225T031603_62409_0005` | 8 | yes | yes |
| 60094 | Golem | `task20E_climb_b3/M20261225T002849_60874_0003` | 8 | yes | yes |
| 60164 | Log Bait | `task20E_climb_b5/M20261225T020023_61697_0006` | 8 | yes | yes |
| 60000 | Bridge Spam / Pekka | `task20E_climb_b4/M20261225T012832_61291_0008` | 8 | yes | yes |

Example decoded decks: seed 60240 `ArcherQueen, Berserker, Cannon, Earthquake, IceSpirits, Log, RoyalDelivery, RoyalHogs`; seed 60062 `ArcherQueen, DarkMagic, ElectroDragon, ElixirGolem, MiniPekka, MinionHorde, Rage, SkeletonDragons`; seed 60285 `AngryBarbarians, ElectroWizard, Giant, Heal, MiniPekka, Rage, Zap, ZapMachine`.

**Result: 10/10 exact multiset matches, 0 missing/mis-ID cards, 80/80 card names known to engine 16.635.** Full-corpus check (S0) also found all 116 distinct card names across all 120 decks valid; 141/141 games decoded with 8 distinct cards each. Notation quirks in live names (`DartBarrell`, `Elixir Collector`, `FireSpirits`) are genuine engine card IDs, not decode errors.

## 5. Recommendation: `LIVE_ONLY_GATES`

- **Not `CALIBRATE_CONFIG`:** the opponent-strength lever is refuted (≤0.7 pp from gate style-mix replacement, 0.00 pp from H2 argmax ablation, ≤0.83 pp from D1 wrapper ablation). The only config knob known to move the mean (`start_elixir +1`) does not calibrate per-archetype loss patterns (Task 5 `handicap_calibrates=false`), and the recommended fix (`build_red_seat_from_live_bc`) requires training — forbidden here. Adding specialist exploiters or handicaps would also be inventing opponent policies that do not match live ladder opponents.
- **Not `CALIBRATE_ENGINE`:** the OT boundary is already correct (3600 ticks), 120/120 observed decks and 116/116 cards are faithful, and the missing dynamics (client refusals, Evo/Hero forms, tower-nudge/commit cascades, OT conversion) live in protected bridge/env code (`firstlight_bridge.py`, `league4_sim.py`, `play_live.py`) or require new policy training. No engine-level bug or calibration parameter explains the 17.9 pp WR / 6.8 pp OT gap.
- **Therefore `LIVE_ONLY_GATES`:** treat S1's 64.7% sim base as an **uncalibrated upper-bound artifact** of v80@0.50 on all-zero-form live decks, not a live-equivalent baseline. Do not train, gate-promote, or rank checkpoints against `live_pool_eval` (or the Task-22 bridge gate) until a live-fidelity opponent policy + refusal/Evo-Hero modeling exists; use live-only evaluation gates (r3 remains live default, 46.8% on the 141-game corpus) for any go/no-go decision.

## 6. Git proof
Modified-tracked set before and after this diagnosis (and after committing new artifacts below) is identical — the 6 owner-modified protected files only:
`hog26/auto_requeue.py`, `hog26/finetune_everlight.py`, `hog26/firstlight_bridge.py`, `hog26/fl_tournament.py`, `hog26/hero_ability.py`, `hog26/play_live.py`.
Commit hash and post-commit proof recorded in the final report.
