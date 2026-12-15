# ULTIMATE CHAMPION — INDEPENDENT RESEARCH REPORT

**Date:** 2026-12-15
**Research branch/worktree:** `research/ultimate-champion` at `/Users/dhruveshgujar/Desktop/ClashRoyaleSeries/ultimate_champion_research` (from immutable `5c434d7862a8fcdd4cd1a48d235716ae4efdb757`)
**Canonical repository (read-only during this investigation):** `/Users/dhruveshgujar/Desktop/ClashRoyaleSeries/Slash_royale_phase0`
**Live repository (read-only):** `/Users/dhruveshgujar/Desktop/Slash_royale`
**Classification:** VERIFIED = directly observed in code/logs with a path; EVIDENCE = prior report with reproducible command; HYPOTHESIS = plausible but untested; PROPOSED = designed experiment, not executed.

No training job was launched. No production checkpoint was opened for writing. No canonical training code was modified. No live-game automation, no anti-cheat work, no APK/.so patching was performed. All implementation is isolated in the research worktree; even there, only this report and the experiment registry have been created so far.

---

## 1. Executive findings

1. **There is no live Stage 1 training process to wait for on this machine.** `ps -Ao ... | grep -i python` shows only idle `pdf-index` and `mcp-for-blender` servers; no screen/tmux session and no LaunchAgent. Stage 1 produced completed artifacts (`artifacts/stage1_throughput/full_*/result.json`) and a report, not a running job. I did not launch or interfere with anything. (VERIFIED)
2. **Stage 1 did not and could not improve playing strength.** It was a throughput experiment: it wrote no policy checkpoint. It achieved +34.8 % PPO-update throughput and +10.2 % complete-iteration throughput with pre-collated PPO chunks, with zero NaNs, zero non-finite gradients, zero rollbacks, zero trunk drift, peak RSS 6.74 GB. Compared with the pre-training warm start (`upd_075.pt`, SHA `b409baab…`), there is no new checkpoint to compare — the policy weight file is byte-identical because nothing was saved. (VERIFIED — `STAGE1_THROUGHPUT_REPORT.md`, `artifacts/stage1_throughput/full_precollate_v4/result.json`)
3. **The dominant live risk is deployment/observation parity, not model capacity or step count.** The v80 checkpoint contract is `decision_ticks=5` (250 ms), but recorded live frames arrive at a median of 10 ticks (500 ms): the recurrent state advances at half the trained cadence. Independently, a nearly identical lineage (RoyaleFish) measured a 68.2 % → 36.2 % collapse when a 1.5 s command-delay bug was fixed — timing parity alone can create a hard trophy ceiling. (VERIFIED contract; EVIDENCE from external project; HYPOTHESIS for our exact magnitude)
4. **Defensive card failure is a selection problem, not a volume or activation problem.** Live post-mortems (M4/M7) show Fireball 0–2 and Cannon 1–3 per game under pressure; after fixing perception/alias bugs, Fireball/Cannon counts improve but still do not produce winning defensive sequences. The bridge work explicitly concludes: "Fireball needs candidate-head work, not more bias." Gate bias 0→1.75 changes play volume but not selection. (EVIDENCE — `UC_PHASE1_REPORT.md §2`, `PATH1_SPRINT2_REPORT.md §3–4`)
5. **The policy is trained and evaluated against an opponent pool that is too narrow to expose its real weakness.** FirstLight itself discarded a checkpoint with 80.10 % wins because 296/306 wins came against opponents making ≤3 non-WAIT actions; RoyaleFish's 99 % specialist win rate was against an in-pool opponent. Our 8-deck anti/meta pool and self-play snapshot mix can produce the same hollow certainty. (EVIDENCE from external projects; HYPOTHESIS for our exact number)
6. **True opponent information exists in live frames but is deliberately hidden from the policy.** `elixir_known=True` and `deck_known=True` for both teams on all 5,571 recorded frames, yet `elixir_exact` is dropped when `private_state_visible=false`, and the FirstLight tracker only learns opponent elixir via synthesized events. This is a fair-play observation constraint, **not something to circumvent in deployment**; UC-E06 is an offline ceiling measurement only. (VERIFIED — `PATH1_SPRINT2_REPORT.md §3`, `contracts.py:1903`)
6b. **The Hero ability path is severed end-to-end in the live bridge.** Live observation sets `ability_state={}` and `ability_sources=[]`, and `_actions_to_play` explicitly increments `dropped_ability` and discards every `activate_ability` action (`firstlight_bridge.py:1871,2091,2429-2431`). The fixed deck's Hero Ice Golem therefore cannot use Snowstorm live, irrespective of training. Implementing it needs a GameLink ability op and explicit authorization; it is reported as a blocker, not implemented. (VERIFIED)
7. **The optimizer is healthy.** Stage 1 and Phase 2 run3 show bounded anchor KL (0.002–0.005 in Stage 1; gate/candidate <0.03 in run3), finite grad norms, zero NaNs, no rollbacks, pooled EV 0.59–0.73. "Train longer / tune KL" is not supported by evidence. (VERIFIED)
8. **Conclusion: the neural architecture is not fundamentally inadequate; the surrounding system is.** The V4 recurrent policy already has the right factored action space, exact own-elixir/cycle features, a working KL anchor and a healthy optimizer. Three *integration* defects dominate: 10-vs-5-tick cadence, a completely severed Hero-ability actuation path, and an evaluation pool that cannot detect held-out counter-decks. Proving inadequacy of the network itself would require the diagnostics in §6 to come back negative; none has been run yet, so that claim is NOT made. The smallest reliable change is an inference-side cadence-parity correction, followed if needed by a candidate-level defensive re-ranker; both are testable offline with paired seeds and no training.

**Do not:** train longer, unfreeze the LSTM, migrate to async/PufferLib/RLlib, replace the trunk with a world model, add more hierarchy, or deploy a new checkpoint without a held-out deck gate.

---

## 2. Open-source project comparison

_Compiled from primary sources fetched during this investigation; see §10 for links. Claims are marked VERIFIED (source documentation/paper) or INFERENCE (our transfer analysis)._

| Project | What it actually implements | Transferable | Incompatible | Cost | Solves a real weakness? |
|---|---|---|---|---|---|
| **Hasty-CR** (github.com/hastylmao/Hasty-CR) | Integer-exact Hog 2.6 sim; transformer policy; 2,321 masked outputs; PPO from BC; KL anchor target 0.02; value warmup; ghost winners; tile search. VERIFIED | KL anchor (already have), value warmup (already have: upd1–2 critic-only), **near-greedy gate decode + wait-bias recalibration**; ghost replay of losses. VERIFIED findings | Transformer trunk replacement; tile search on approximate board (they prove it loses). VERIFIED | Near-zero for decode/KL; ghost replay cheap | **YES** — gate/wait decoding is our exact architecture |
| **Clasher** (github.com/samdickson22/clash-simulator) | Python + Rust engine; fidelity 72.3 % train / 74.5 % validation unit position within quarter tile, HP exact 80.5/81.1 on 577 recordings of native 15.535 client. VERIFIED | Evaluation scepticism ("lower imitation loss ≠ stronger policy"), fidelity ceiling concept. INFERENCE | Engine swap at 16.635.1; version-specific calibration | High | NO — discipline lesson only |
| **RoyaleGym / RoyaleSim / RoyaleLearn / RoyaleImitate** | Deterministic Rust sim; env API with `action_masks()`; `OpponentPool` (uniform/latest/prioritised PFSP, Elo, H2H records); RoyaleLearn ladder with win-rate admission gate and checkpoints carrying pool+seeds. VERIFIED | Admission gate, PFSP, Elo, **measurably ordered ladder**, legality-mask audit, Wilson intervals. INFERENCE | "RoyaleLearn closed its training loop 2026-09-22, nobody trained a bot with it" — not a proven recipe. VERIFIED | Low (CPU bookkeeping, ~1.4 GB for 20 snapshots) | **YES** if our pool is latest-self-dominated |
| **RoyaleFish** | V4 recurrent actor-critic, 16.635 data; ghost review of 3,216 real lost games; contrast finishing examples; ~300 RL rounds; 70→77.4 % vs generalist. VERIFIED | **Ghost review of losses**; delay parity bug (68.2 % vs 36.2 % with real 1.5 s delay); "in-pool specialist 99 % overstates strength". VERIFIED | CUDA requirement | Ghost replay cheap | **YES — highest prior** for the trophy ceiling |
| **FirstLight CR** | IL → Active IL → General → two Hog 2.6 specialists; 1,528 concurrent matches; 40 s recurrent segments; mirrored eval; 382/760 games per opponent. VERIFIED | Log opponent non-WAIT action counts; hard-deck quota; remove hand-specific shaping after behaviour is learned. VERIFIED | Their distributed CUDA cluster | Near-zero for logging/quota | **YES** — directly explains hollow win rates |
| **OpenSpiel** | Extensive-form API, CFR/MCTS, exploitability metrics, batch Elo, league/population JAX stack. VERIFIED | Exploitability / full K×K H2H diagnostics, batch Elo. INFERENCE | CFR needs enumerable infostates; MCTS needs µs fork/rollback — impossible here | Diagnostics low; algorithms prohibitive | Partial — diagnostics only |
| **RLlib** | EnvRunners/Learners, PPO/APPO (v-trace), DreamerV3, custom RLModules. VERIFIED | v-trace only if async; custom module could host frozen trunk. INFERENCE | Ray overhead on one M6; same PPO algorithm | High | NO — pure plumbing |
| **Sample Factory** | Single-machine async APPO, GPU sampler >10⁵ FPS, self-play+PBT. VERIFIED | Warning: "LSTM/GRU training usually more susceptible to policy-lag than non-recurrent policies" → **keep synchronous rollouts**. VERIFIED | Full rewrite; async would hurt recurrent belief | High | NO — argument against migration |
| **PufferLib** | Env vectorisation, Puffer 4 CUDA-C trainer 15–20M sps, MinGRU+highway replacing LSTM. VERIFIED | Lesson: less-optimised libraries make researchers overestimate needed network size → keep heads small. INFERENCE | CUDA/NVIDIA only; MinGRU replaces trunk; API rewrite | High | NO — throughput is not our bottleneck |
| **CleanRL** | Single-file PPO incl. `ppo_atari_lstm.py` with explicit LSTM reset at boundaries; "37 details" checklist. VERIFIED | Audit checklist: boundary reset, GAE λ, value clipping, clip fraction, EV logging. INFERENCE | None (reference only) | One afternoon | MAYBE — boundary-masking bug is a hypothesis |
| **PSRO / league** (PSRO 2017, P2SRO 2020, XDO/NXDO 2021, ADO/SP-PSRO 2024) | Empirical game over growing policy population, meta-solver, best responses; ADO proves exploitability never increases (plain PSRO often increases it). VERIFIED | K-policy archive + PFSP + admission gate + full K×K matrix. INFERENCE | NE meta-solver needs every cell; XDO needs game tree | K=12 → 66 pairs × 200 games ≈ 13,200 games (INFERENCE) | **YES** but later — population is the principled fix for narrow pools |
| **PBT** (Jaderberg 1711.09846) | 10–80 workers, exploit/explore hyperparameter schedules. VERIFIED | Head-only PBT: 4M trainable → ~16 MB weights + 32 MB Adam each; 8 workers ≈0.4 GB. INFERENCE | Full-copy PBT over 12.8M trunk wasteful; noisy short-horizon fitness | Low | PLAUSIBLE — cheap multiplier, not first |
| **Opponent modelling** (DRON ICML 2016, MBOM NeurIPS 2022, 2026 boundary study) | Mixture-of-experts opponent encoding; recursive imagined opponent improvement; benefit conditional on partial observability. VERIFIED | Auxiliary head predicting enemy elixir/next card from existing LSTM hidden state, trained on logged games. INFERENCE | MBOM-style recursive best-response inside learned model | Small | MAYBE — test with a linear probe first (UC-E08) |
| **Counterfactual / OPE** (SNIS/PDIS, doubly robust, marginalized IS) | Off-policy evaluation with importance weighting; IS variance exponential in horizon; DR can be worse under Q misspecification. VERIFIED | Per-decision SNIS to pre-screen head variants from stored behaviour probabilities. INFERENCE | Full-trajectory IS over ~900 decisions unusable; DR with unreliable critic | Low | NO — evaluator, not a fix |
| **Recurrent state estimation** (DreamerV3 Nature 2025, RSSM) | Belief b_t = p(s_t | o≤t, a<t); deterministic h_t + stochastic z_t; prior/posterior split. VERIFIED | Self-supervised auxiliary losses on the trainable head to sharpen belief. INFERENCE | Full world-model + imagined rollout replaces PPO; model error compounds; stochastic latent can't enter frozen trunk | Very high | MAYBE — only if probes show poor belief |
| **Hierarchical RL** (option-critic, DHRL, HiTS; Jaso1024 CR project) | Options ⟨I,π,β⟩; Jaso1024 used 3 PPO agents (card / 48-tile / 9-tile) — action-space factoring. VERIFIED | **Our gate/candidate/target/delay/continue decomposition is already the factored hierarchy**; spend effort on cross-head credit, not more levels. INFERENCE | End-to-end option gradients through frozen trunk | High | NO — explicitly advise against |

**Ranked transferable shortlist:** (1) opponent-pool/evaluation discipline (PFSP, Elo, hard-decks, Wilson intervals); (2) sim↔deployment parity (cadence and delay); (3) ghost review of real losses; (4) near-greedy gate decoding + wait-bias calibration; (5) opponent-belief auxiliary head, only after a linear probe. Do not migrate the framework or replace the trunk.

---

## 3. Actual capability gaps

_The 14-capability matrix below was completed in Workstream B. Every row distinguishes OBSERVED / INFERABLE / NOT INFERABLE; the leading paragraph records structural facts verified directly in the read-only code._

### Verified structural facts

- `UniversalSemanticBatchV4` exposes `match_scalars`, `own_cards`, `opponent_cards`, `towers`, `groups`, `active_effects`, `events`, `relation_edges`, `explicit_spatial_planes`, `previous_action`, `candidates` (`refs/.../tensors.py:778`). `ActionCandidatesV4` includes `elixir`, `cost`, `uid`, `variant`, `target_mode`, `placement`, building geometry and native hand slot (`:646`). The model consumes an `EncodedObservationV4` with token/candidate/spatial memories and a `previous_action_summary`; the LSTM core is `LSTMCell(768)`, frozen in Stage 0.6 (`model.py:197`, `fe.freeze_trunk`).
- The bridge constructs `opponent_cards` from frame-reported deck when `deck_known`, else a mirror of our own deck; a newly revealed enemy card triggers a deck-reconciliation restart (`firstlight_bridge.py:1204-1223`, `:1408-1474`). So the policy sees *which enemy cards have been seen*, but the true hidden hand/cycle is only approximated.
- Enemy elixir is **true in the frame** (`elixir_known=True` on 5,571/5,571 frames) but `elixir_exact` is dropped for hidden-state opponents; the tracker receives only synthesized spell events (`contracts.py:1903`, `PATH1_SPRINT2_REPORT.md §3`).
- Projectile casts (Fireball/Rocket/Goblin Barrel) were invisible until the Sprint-2 bridge fix: `frame.projectiles` had 2,814 shots with `name=None`, never read by the old bridge (`PATH1_SPRINT2_REPORT.md §1`). Fixed by emitting launch-time events/entities; replay detected 4/4 barrel launches 50–70 ticks before spawn.
- Live frames never set `overtime` (0/5,571) although tied games continue past tick 3600 (`PATH1_SPRINT2_REPORT.md §2`) → overtime spell-cycle competence cannot be verified from observations.

### Full 14-capability audit matrix

Abbreviations: `FB` = `hog26/firstlight_bridge.py`, `FE` = `hog26/finetune_everlight.py`, `V4/` = `refs/FirstLight_CR_yes_delay/native_runner/training/v4/`, `TR` = `native_runner/training/tracking.py`, `RV` = `royaleviser/model.py`, `RG` = `royalegym/obs.py` (all read-only).

| # | Capability | Actually observed | Can infer | Cannot infer / verified limitation | Deterministic competence test |
|---|---|---|---|---|---|
| 1 | Own elixir estimation | `own.elixir_exact` (`FB:1875`), `match_scalars[4,14]`, `candidates.elixir` (`V4/config.py:193,203`) | Exact affordance incl. 20-tick in-flight reservations, x2/x3 overtime rate | Nothing material — this path is FULL | Elixir 4.0→5.0 sweep with 5-cost Hog: WAIT below 5, ACT at 5.0; illegal plays = 0 |
| 2 | Opponent elixir uncertainty | `enemy_elixir_upper_over_10`, `enemy_elixir_uncertainty_over_10` (`config.py:204-205`, `TR:716-721`) | Upper bound and width only | Exact enemy elixir; lower bound forced to 0 (`TR:294,392`); unobservable ability spends (`TR:566-575`). Fair-by-design; simulator has truth but contract hides it | Bound-containment on 100 rollouts; must contain true value |
| 3 | Card-cycle tracking | Own `hand/next_card/cycle`, `in_hand`, `is_next_card`, `public_cycle_distance` (`FB:1808-1822`, `config.py:19-26`); opponent `revealed_cards` only | Own exact; opponent revealed-card cycle distance | Unrevealed opponent cards/order; unknown-deck guess + restart (`FB:45-51,2114-2148`) | Cycle-distance MAE vs ground truth after 4 plays |
| 4 | Opponent counter availability | Revealed enemy card rows (`FB:1891-1893`), `public_availability_over_3`, board units/events | Whether a *revealed* counter is cycling/on board | Counters among unrevealed cards (`feature[15]` gives only a count), enemy hand slots. `RG:321,395-401` has `enemy_possible_hand` but V4 never uses it | Counter-in-hand precision on labeled sim frames |
| 5 | Hog punish timing | Hog in hand, exact own elixir, enemy elixir upper, placement masks, towers (`FB:1844,2084-2097`) | Play when enemy upper is low and counters are cycling | Opponent hand/next card; "punish" has no explicit event or reward label | Mirrored board, enemy upper=3, no defender: % Hog into least-defended lane over 100 boards |
| 6 | Defensive placements | `placement_masks` (`FB:930-969`), `explicit_spatial_planes`, spatial memory, entity positions (`FB:1952-1975`) | Legal cells, threat proximity, HP ratios | Enemy spell aim before a projectile exists (`Reveal.enemy_spell_aim` off, `RG:207`) | Fixed Musketeer/Hog geometry: defensive-cell hit-rate within 2 tiles |
| 7 | Counterpush recognition | Board tokens, `causal_group.handle=deploy:…` (`FB:1964-1970`), `events` | Surviving friendly units after a defense | Opponent intent; **no "counterpush" field/label exists** | Survivor vs no-survivor control: ACT precision within 5 ticks |
| 8 | Fireball/Log value | Fireball/Rocket/Barrel projectile entities with impact tick (`FB:1980-2047`); Log only as tracker event (`FB:102-106`); HP ratios | Immediate HP/damage signal after the fact | No spell-value or damage-avoidance label; Log has no in-flight entity | 3 clustered enemies: mean damage-per-elixir vs greedy oracle |
| 9 | Overtime spell-cycle decisions | `match_scalars[0-3]` (time, multiplier, overtime, tiebreak), `phase` (`FB:2080-2082`) | Time pressure and x2/x3 rates; legality uses multiplier (`model.py:731`) | Opponent spell holdings; **live frames never set `overtime` (0/5,571) though tied games continue** (`PATH1_SPRINT2 §2`) | Tick-4900 tie freeze: illegal-play rate 0, win-rate delta |
| 10 | Hero ability (Ice Golem Snowstorm) | Architecture supports `CANDIDATE_ABILITY` (`V4/tensors.py:19`), but live observation sets `ability_state={}` (`FB:1871`) and `ability_sources=[]` (`FB:2091`) | Nothing live — **decoded `activate_ability` actions are explicitly dropped** (`FB:2429-2431`) | Zero live capability regardless of training; needs GameLink ability op (out of scope / would require authorization) | Place hero with ability available: `dropped_ability` counter >0 proves the severed path |
| 11 | Evolution timing | Own `played % 3 == 2` form code (`FB:1265-1274`) → `runtime_form=FORM_EVOLUTION`; opponent inferred from play counts (`FB:1924-1935`) | Own evolution exactly | Opponent synthesized events carry no `form_code` (`FB:1398-1404`), so opponent evolution features stay 0 | Own: form_code=1 on third play; opponent: evo-miss rate |
| 12 | Matchup adaptation | Revealed opponent cards, `unknown_opponent_card_fraction`, board units | Deck identity/order after plays reveal it | Pre-play matchup; `Reveal.enemy_deck` exists but is off (`RG:206`) | Two decks sharing 6 cards: deck-classification accuracy at tick 1200 |
| 13 | Recurrent memory failures | One-step `previous_action` (`V4/tensorizer.py:411-466`) + LSTM h/c; reset via `episode_start` (`FE:732-733`) | Short action/reward history | `visible_target` patched one frame late (`FB:2049-2051`). **Note:** cached PPO eval passes zero *cell* (`FE:1198-1201`) but `_policy_context` uses cell only for `next_state`, not logits/value (`V4/model.py:585-604`) — VERIFIED BENIGN, not a train/infer mismatch for the PPO objective | Argmax action divergence between carried and zero-cell contexts after 200 ticks (expected ~0) |
| 14 | Predictability / exploitable patterns | Deterministic argmax with `gate_bias=1.5` live (`FE:749-763`) | Fully reproducible decisions | No anti-exploit or entropy regularizer at decode; deterministic patterns are observable to opponents | Replay 50 identical frames: action entropy = 0 → exploitable |

**Top verified bottlenecks:** (1) recurrent cadence mismatch (deployment), (2) candidate-head selection for Fireball/Cannon (policy/action-space), (3) opponent-state information bounded by fair-play contract (observation — *do not circumvent fairness*), (4) ability path severed end-to-end (actuation, out of scope without authorization), (5) narrow opponent pool (evaluation). Capabilities #1, #3(own), #6, #9 are structurally well-observed; **do not claim the remaining ones work — no competence tests exist in the repository.**

---

## 4. Simulator fidelity concerns

Simulator source: installed `royalesim 0.1.68` at `/Users/dhruveshgujar/Desktop/Slash_royale/.venv/lib/python3.12/site-packages/royalesim/`; the readable specification is `data/calibration.json` (9,281 lines), derived card tables and `royalegym/`. The engine core is compiled Rust. **The table itself labels every number "EVIDENCE, NOT SPEC".**

### Version separation — critical

| Evidence era | What it supports | Evidence for our target? |
|---|---|---|
| **15.535.29** (Aug 2025) | movement (`TICK_MS=50` L101, `SPEED_TO_SUBTILES_PER_TICK=18` L127, A* L1474), targeting (`SCAN_REACH` L444, `CHASE_DROP_RANGE` L528), projectile step L3663, Evo Cannon barrage L4717, Evo Skeletons `EVO_COPY_COUNT` L7285, Hero storm clock | **No** — explicitly pre-2025 pathfinding is "archaeology" per the table's own `target_note` |
| **16.402.x** (Sep–Nov 2025) | contact law L1065, tap snap L1238, elixir rates L4050/4070/4278, spell reach L4694, attack order | **No** — older client |
| **16.635.8** (build 160635007, 2026-11-03) | **shipped card table** L9176; parity set `il-mg-16635` (450 battles) + 79 live 16.635 battles | **Close but not equal** to target 16.635.1 (shipped 2026-10-27; later 16.635.3, then 16.635.8) |
| **16.635.1** | No direct measurement found in sim evidence or independent sources for exact mechanics | **Target — unverified** |

Links for version history: [crforge Game Versions](https://voonhous.github.io/crforge/game-versions/), [App Store version history](https://apps.apple.com/us/app/clash-royale/id1053012308), [Null's Royale 16.635.1](https://nulls-ios.com/nulls-royale-ios-16-635/).

### Mechanic audit

| Mechanic | royalesim 0.1.68 implements | Evidence era | Uncertainty | Deterministic test |
|---|---|---|---|---|
| Movement/pathing | 50 ms tick, 18 millitiles/tick, weighted A*, `PATH_SEARCH=client16402`, spawn-anchored first step (L8282) | 15.535 | PARTIAL | Hog from fixed tap: per-tick positions + river-jump landing tick vs 16.635.1 trace |
| Targeting/aggro | `range_plus_both_radii` L372, `SCAN_REACH=client15535_plus_own_radius` L444, `TARGET_RANK_DISTANCE=client16402_centre` L421, `CHASE_DROP_RANGE` L528 | 15.535 + 16.402 parity | PARTIAL | Hog vs Knight at fixed coordinates: exact target-switch tick/standoff |
| Attack intervals | Per-card table (Hog 1600/1000, Skeletons 1100/**600**, Cannon 1000/100 ms); `LOAD_FIRST_HIT_HOLD` | 16.635.8 + web | PARTIAL; possible 2-tick Skeletons first-hit error ([RoyaleTools](https://www.royaletools.com/cards/skeletons)) | Undefended tower: hit count/ticks in 600 ticks |
| Projectiles/spells | Speed 18 subticks, launch from king tower L4667, `AOE_HIT_TEST=edge_inclusive` L4694, `ROLLING_HIT_SHAPE=client16635...` L4805; Fireball 688/159, Log 268/35 | Fireball/crown VERIFIED on 16.402+web; Log roll PARTIAL | PARTIAL | Fireball landing tick `ceil(dist/600)` + 159 crown damage; Log first-hit tick on static Knight |
| Collision/hitboxes | `CONTACT_LAW=client16402` L1065 **measured**; `PUSH_MODEL=mass_weighted` L1099, `BUILDING_FOOTPRINT_MODEL=collision_radius_circle` L1122, `SEPARATION_ITERATIONS=1` L1114 are **guesses (LOW)** | 16.402 measured; guesses admitted | **UNKNOWN for body-block** | Two Hogs vs Cannon: avoidance offsets/stop distance tick-by-tick |
| Deployment | `DEPLOY_LOCKOUT_TICKS=90` L4219 third-party only; tap snap L1238; Hog/Cannon/Skeletons deploy 1000 ms | 16.402/web | PARTIAL | Deploy at ticks 0/45/89/90: accept tick + first move |
| Elixir regen | 28 s / 14 s / 9.3 s; x2 at remaining 2:00, x3 after 60 s OT; **START_MANA=6** L4090, MAX 10 | rates VERIFIED on web ([Supercell](https://support.clashroyale.com/hc/en-us/articles/49484936933403-Elixir)); start **contested** (public docs say 5) | start PARTIAL | `reset(seed=0)`, read tick-0 elixir; verified locally: sim returns **6000 milli for both players** |
| Building lifetime | Linear drain L7646 (92.2 % of 31,113 frames), Cannon 30 s | 15.535 measured + web | VERIFIED law, PARTIAL rate | Cannon HP linear to 0 at tick 600 |
| Evolutions | Evo Cannon 9 bombs/2-tile/261 at L11 after Oct-2026 nerf, 2 cycles; Evo Skeletons 3→8, `hits:1,buff_ms:500,spawn_interval_ms:50` | 15.535 timing + 16.635.8 stats | PARTIAL | 3rd-cycle Cannon: 9 bombs/261 scaling; Evo Skeletons 3→8 spawn ticks |
| Hero Ice Golem Snowstorm | 2 mana, 1 charge, pulses at press+1/+31/+61 ticks, slow not freeze, 69 dmg/blast; matches Aug-2026 rework ([Liquipedia](https://liquipedia.net/clashroyale/Hero_Ice_Golem), [CrownStats](https://crownstats.com/cards/ice-golem-hero)) | 16.635.8 + web | stats VERIFIED, timing PARTIAL | Press ability: assert 3 pulses and no knockback |
| Card catalogue | 145 rows (143 base + 2 event cards refused), 45 evolutions, 18 hero forms; FL catalogue 122 specs/222 forms/429 archetypes; 145/145 royalesim cards resolve after alias fixes but some approximate | 16.635.8 | PARTIAL | Diff `catalogue_json()` vs 16.635.1 client export |
| Overtime | 180 s + 120 s OT, x2 then x3 L4186/L4204/L4293 | VERIFIED direction | PARTIAL exact | Tick 4800 no crowns: OT live + third-rate regen |
| Tiebreakers | HP drain L4239, `THREE_CROWN_INSTANT_WIN=True` L4233 (**guess LOW**), mock engine drain at 3350 ms past OT, draw after 4000 ms | 15.535/16.402 | PARTIAL on 16.635.1 | Six tower-HP values at OT end: drain steps/winner/draw |

### Top 5 fidelity risks for Hog 2.6 (ranked)

1. **Version mismatch 16.635.1 vs shipped 16.635.8 table** — Evo Giant/Mirror and Oct-19 balance numbers can differ from the target; highest severity.
2. **Starting elixir 6 vs documented 5** — shifts the entire 2.6 cycle clock and first-Hog timing; compounded by unverified `DEPLOY_LOCKOUT_TICKS=90`.
3. **Collision guesses** (`PUSH_MODEL`, `BUILDING_FOOTPRINT_MODEL`, `SEPARATION_ITERATIONS`) decide Hog-vs-Cannon body-block and jump landing — exactly where 2.6 wins/loses.
4. **Evo Cannon barrage / Evo Skeletons first-hit timing** — core 2.6 cards, key timings mostly measured on 15.535.
5. **Targeting rules from 15.535** — small radius/tick errors flip Hog targeting tower vs defending unit.

Lowest risk: Hero Snowstorm stats (they match 16.635 web evidence) — but our *bridge* severs its actuation entirely (§3, capability 10). Independently, Clasher measured only 72–75 % unit-position and ~80 % HP agreement on 15.535 recordings, so treat all sim-only win rates as provisional until UC-E02/UC-E10 pass.

---

## 5. Proposed architecture (evaluate, do not implement in production yet)

| Option | Expected benefit | Complexity | Risks | Compute | Small falsifiable experiment |
|---|---|---|---|---|---|
| **A. Frozen encoder + partially trainable LSTM** | Temporal adaptation; risk of losing stable recurrent basis | Medium (grad flags only) | Drift, catastrophic forgetting, violates Stage-1 freeze contract | 4.7M extra params ≈19 MB + Adam | 3-update head+LSTM run with anchor KL; abort if gKL/cKL >0.02 or card health drops |
| **B. LoRA/adapters in recurrent representations** | Adapt candidate/spatial context without touching trunk | Medium-high (native model edits) | Checkpoint format changes; trunk no longer byte-identical | ~0.1–1 % params | Linear probe + low-rank adapter on candidate encoder; measure Fireball logit recovery |
| **C. Explicit opponent-state estimator** | Better counter availability and matchup adaptation | Medium | Needs supervision; sim-to-real if labels unavailable from live | Small head | UC-E06 oracle injection; UC-E08 probe |
| **D. Explicit elixir/card-cycle belief tracker** | Strongest for a 2.6 cycle deck; deterministic, no training | Low-medium | Integration into observation schema | Negligible | Count opponent cycle prediction accuracy on recorded frames |
| **E. Hierarchical strategic policy + tactical specialists** | Explicit defend/counterpush/race modes | High | Relearn temporal abstraction; needs gradients through trunk | High | Not recommended — our action space is already factored |
| **F. Hybrid learned policy + deterministic legality/safety layer** | Recover missed Fireball/Cannon without changing weights | **Low** | Override can hurt in-distribution play | Negligible | UC-E09 paired A/B on held-out decks |
| **G. Population-based opponent training** | Removes narrow-pool overfit | High (K checkpoints, schedules) | 66-pair evaluation cost; needs infra | ~1.4 GB for 20 snapshots; 13k games | UC-E04 first; then 4-policy league |
| **H. Historical opponent league + exploiters** | Human-like counter-decks | High | Needs recorded games; live-data provenance | Medium | UC-E12 ghost review |
| **I. Counterfactual action evaluation** | Better spell placement at inference | Medium | Multiple forwards per decision within 250 ms budget | Batched ~10 candidates | UC-E03 one-step value audit |
| **J. Reward decomposition** | Credit for defensive cards | Medium | Changes strategic behaviour; Phase 0.6 froze reward | Low | UC-E07 advantage diagnostic |

**Recommended smallest reliable change:** (1) inference-side 5-tick cadence emulation (no training, no weight change), (2) if held-out eval still shows Fireball/Cannon deficit, inference-only candidate re-ranking (F), (3) only then consider C/D as trained auxiliary heads. A/B/E/G/H/J are deferred pending the diagnostics.

---

## 6. Ranked experiments

See `experiment_registry.json` for full machine-readable definitions. Ranking by (leverage × confidence) / cost:

1. **UC-E01** cadence-parity replay — HYPOTHESIS → decisive, 30 min, inference only.
2. **UC-E02** sim-vs-live observation tensor parity — fidelity, 45 min.
3. **UC-E03** candidate-head Fireball/Cannon audit — policy/action-space, 60 min.
4. **UC-E04** held-out counter-deck eval with Wilson intervals — opponent diversity, 45 min.
5. **UC-E05** decode/wait-bias sweep — decode, 40 min.
6. **UC-E06** oracle opponent-state injection — observation, 60 min.
7. **UC-E09** deterministic tactical safety layer — action space, 90 min (implementation in worktree only).
8. **UC-E12** ghost review of losses — opponent diversity, 120 min.
9. **UC-E07** reward/advantage diagnostic — reward, 30 min.
10. **UC-E08** opponent-belief probe — observation, 45 min.
11. **UC-E10** Hero/Evo/overtime simulator tests — fidelity, 120 min.
12. **UC-E11** head-only PBT/sweep — optimization, 240 min (lowest priority; optimizer already healthy).
13. **UC-E13** Hero-ability actuation audit — **already evidence-complete** (verified severed path; remedy requires authorization, not a training fix).
14. **UC-E14** version/elixir parity check — **already evidence-complete for tick-0 elixir (sim 6000/6000 vs documented 5)**; card-table diff to 16.635.1 remains an open evidence gap.

Every **proposed diagnostic** (UC-E01…E12) uses paired seeds, the same checkpoint, both seats, fixed held-out opponents where evaluation is involved, and reports Wilson 95 % intervals where a win rate is claimed; no conclusion uses only training opponents. UC-E13/E14 are evidence-complete read-only audits, not training or evaluation runs.

---

## 7. Expected resource requirements

- **Hardware:** Mac mini M6 / 32 GB is sufficient for all experiments. Inference-only audits: 1–4 GB RSS, 1–4 CPU cores. 40-lane held-out evaluation: ~6 GB RSS, MPS inference, ≈142 s per 40 full games (from Phase 2 run3), so 600 games ≈35 min; paired A/B ≈70 min.
- **Disk:** each research snapshot ≤100 MB (checkpoint read-only); logs/replays ≤2 GB. Worktree has 33 GB free on the data volume.
- **Head-only PBT (UC-E11):** 8 workers × (16 MB weights + 32 MB Adam) ≈0.4 GB for state; 8 cores; 4 h.
- **Windows PC:** not required for any ranked experiment. No SSH host for it exists in `~/.ssh/config` (only `github.com`), its specs are not recorded in the repository, and a Windows royalesim 0.1.68 wheel plus LAN latency would have to be verified first. Do not assume it is usable.
- **No new GPU hardware, no overnight run, no checkpoint deployment.**

---

## 8. Risks and failure conditions

1. **Cadence emulation could change which action is legal at a given tick** → abort if legality mismatch >0 or win rate drops >5 pp on held-out decks.
2. **Tactical override could reintroduce the old "dead cheap-cycle" regression** → abort if cards/game falls or refusals/timeout rise.
3. **Oracle injection is research-only** → never ship; it uses private state unavailable under the deployment contract.
4. **Simulator-fidelity findings may invalidate sim-only tuning** → require replay on recorded live frames before any change is trusted.
5. **Ghost review risks overfitting to a handful of losses** → require out-of-sample held-out decks.
6. **Checkpoint integrity:** SHA-256 of v80 `39e3a6e9…` and warm start `b409baab…` must remain unchanged; verify after every phase.
7. **No live deployment** without an explicit separate authorization and a passed held-out gate.

---

## 9. Recommended next 24-hour engineering plan

| Hours | Action | Output / gate |
|---|---|---|
| 0–2 | Re-verify process/checkpoint state; freeze evidence; confirm UC-E13/E14 blockers; run UC-E01 and UC-E02 offline | Cadence/observation parity verdict; abort if >10 % action divergence; escalate Hero-ability remedy for authorization, do not implement |
| 2–5 | UC-E03 candidate-head audit on recorded losses + paired sim games | Quantify Fireball/Cannon counterfactual gap; go/no-go for re-ranker |
| 5–8 | UC-E04 held-out 30-deck suite, paired seeds, Wilson CIs, current checkpoint | Honest baseline; detect pool overfit |
| 8–12 | UC-E05 decode/bias sweep on that suite | Choose decode config; keep bias 1.5 unless ≥5 pp gain |
| 12–16 | Implement cadence emulation and, only if justified, candidate re-ranker in the **research worktree** | Diff confined to research branch; production untouched |
| 16–20 | Paired A/B evaluation on held-out decks + recorded loss replays | No regression in win rate, card health, legality, or trunk drift |
| 20–24 | Re-verify checkpoint hashes; write decision memo; commit research report/registry | GO/HOLD decision; **no new training stage launched** |

The plan deliberately contains **no training run**. If diagnostics show policy intelligence is the binding constraint after parity fixes, the next authorized step would be a small head-only experiment — but only after the above evidence and a separate approval.

---

## 10. Exact evidence and citations

### Local evidence (all read-only; paths absolute)
- Canonical repo: `/Users/dhruveshgujar/Desktop/ClashRoyaleSeries/Slash_royale_phase0`, worktree `/Users/dhruveshgujar/Desktop/ClashRoyaleSeries/ultimate_champion_research`.
- Stage 1: `artifacts/stage1_throughput/full_baseline_fp32/result.json`, `full_precollate_v4/result.json`, `full_fp16/result.json`, `full_fp16_precollate/result.json`; report `STAGE1_THROUGHPUT_REPORT.md` (branch `stage1-throughput`, commits `ed48b10…`, `97a6713…`, `d0bd1b2…`).
- `artifacts/PATH1_SPRINT2_REPORT.md` §1–4 (projectiles, refusals, live elixir, bias sweep).
- `artifacts/UC_PHASE1_REPORT.md` §1–4 (alias fix, M4/M7 post-mortem, cadence, Phase 2 feasibility).
- `artifacts/PHASE2_FORENSIC_AUDIT.md` §1–4 (KL gradient bug, noise-dominated advantages, freeze feasibility).
- `artifacts/PHASE2_RUN3_REPORT.md` (75-update run, gate, card health, eval).
- `docs/STAGE3_PLAN.md` §1–3 (dead Cannon/Fireball, catalog gaps).
- `hog26/finetune_everlight.py:1698,3883` (env `command_delay_ticks=20, decision_ms=250`); `:661-916` (BatchedPolicy); `:1557-1581` (freeze_trunk / trunk_drift_vs).
- `refs/FirstLight_CR_yes_delay/native_runner/training/v4/tensors.py:646,778` (candidate/batch schema).
- `refs/FirstLight_CR_yes_delay/native_runner/training/v4/config.py:254,403` (`decision_ticks=5`).
- `hog26/firstlight_bridge.py:1204-1223,1408-1474` (opponent deck guess/restart); `frame_signature` at `:580`.
- `contracts.py:1903` and `training/tracking.py:540,620,648-658` (elixir_exact drop / tracker bounds).

### External primary sources
- Hasty-CR: https://github.com/hastylmao/Hasty-CR ; README https://raw.githubusercontent.com/hastylmao/Hasty-CR/main/README.md ; env https://raw.githubusercontent.com/hastylmao/Hasty-CR/main/sim/env.py
- Clasher: https://github.com/samdickson22/clash-simulator
- RoyaleGym family: https://github.com/RoyaleGym/RoyaleGym , https://royalegym.github.io/RoyaleGym/repos/royalegym/architecture , https://royalegym.github.io/RoyaleGym/repos/royalelearn/ladder/ , https://github.com/RoyaleGym/RoyaleSim , https://github.com/RoyaleGym/RoyaleLearn
- RoyaleFish: https://github.com/fabiospalla9-tech/RoyaleFish
- FirstLight CR training history: https://github.com/kqnan/FirstLight_CR/blob/main/docs/training_history.md
- OpenSpiel: https://github.com/google-deepmind/open_spiel , arXiv:1908.09453 , v2.0 release https://github.com/google-deepmind/open_spiel/releases/tag/v2.0
- RLlib: https://docs.ray.io/en/latest/rllib/rllib-algorithms.html , Liang et al. PMLR 80
- Sample Factory: https://proceedings.mlr.press/v119/petrenko20a , https://www.samplefactory.dev/07-advanced-topics/sync-async
- PufferLib: https://arxiv.org/html/2406.12905 , https://puffer.ai/blog/2.0/
- CleanRL: https://github.com/vwxyzjn/cleanrl , PPO details https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/
- PSRO: https://proceedings.neurips.cc/paper/2017/file/3323fe11e9595c09af38fe67567a9394-Paper.pdf ; ADO: https://proceedings.iclr.cc/paper_files/paper/2024/file/a6ab94e907d24814e3a3ceda39a2ec64-Paper-Conference.pdf
- PBT: Jaderberg et al. arXiv:1711.09846 https://arxiv.org/abs/1711.09846
- Opponent modelling: DRON http://proceedings.mlr.press/v48/he16.html ; MBOM arXiv:2610.18229 https://arxiv.org/html/2610.18229v1
- OPE: https://arxiv.org/html/2212.06355 ; Jiang & Li ICML 2016 https://proceedings.mlr.press/v48/jiang16.html
- Recurrent state estimation: DreamerV3 Nature 2025 https://www.nature.com/articles/s41586-025-08744-2 ; arXiv:2301.04104
- Hierarchical RL: options survey https://arxiv.org/html/2506.14045 ; CR factored-PPO example https://github.com/Jaso1024/Real-Time-Strategy-RL-Clash-Royale

### Reproducible commands
```bash
# process / parity evidence
ps -Ao pid,ppid,pcpu,rss,etime,command | grep -i python | grep -v grep
cd /Users/dhruveshgujar/Desktop/ClashRoyaleSeries/Slash_royale_phase0
git status --short --branch
git log --oneline -6
shasum -a 256 refs/FirstLight_CR_yes_delay/checkpoints/Everlight/v15-general-il100-kl5e-2-v80.pt \
  /Users/dhruveshgujar/Desktop/Slash_royale/artifacts/Everlight_phase2_run2/upd_075.pt
python3 - <<'PY'
import json, pathlib
r=pathlib.Path('artifacts/stage1_throughput')
for t in ['full_baseline_fp32','full_precollate_v4','full_fp16','full_fp16_precollate']:
 d=json.loads((r/t/'result.json').read_text())
 print(t, [(h['update'],h[f"upd{h['update']}_total_s"],h['trunk_drift']) for h in d['history']])
PY
```
