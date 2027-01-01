# MORNING 2 REPORT — Tasks 20D → 21 → 22-GATE (2026-12-24)

No training ran. No protected files edited. Hero coding was **not** played
live. Every sim batch has a run_config.json sidecar; all runs caffeinated;
all deltas paired on identical fresh-seed spec lists.

## Recommendation (one line)

**Owner decision needed: sign off (or not) on a 20-game live ABAB of hero-coding ON vs the fixed build — hero-on is the only gate-clearing lever (+11.4pp fresh paired sims); everything else (OT bias, sample, BCTS v1) failed, and the Task-22 training draft stays unrun until that live test answers.**

## 20D.1 Live archaeology (`hog26/diag_live_eval_r3.py` → `artifacts/live_eval_40.json`)

Owner's pasted script had not arrived; an implementation from the described
spec was written instead (overwrite freely with the paste when ready).
Opponent decks decoded from recorded frames (deck_known from tick 0).

Stage C (40 live games, archetype × OT):
- Overall 16W-24L (40.0%), OT fraction 95.0%, OT-WR 39.5%, regulation 50% (n=2)
- Worst cells: Goblin Drill 1W-6L (14%), Lava Hound 0W-3L, Siege 1W-2L
- Best cells: Bridge Spam/Pekka 4W-2L, Golem 2W-1L (n=3)
- By arm: A (commit-sync ON) 35% with Drill 0W-3L; B (OFF) 45%

r3 indexed (30):
- Overall 14W-16L (46.7%), OT fraction 90.0%, OT-WR 44.4%, regulation 66.7% (n=3)
- Graveyard 0W-2L, Bridge Spam/Pekka 2W-5L, Royal Hogs 3W-3L, Hog Cycle 2W-1L

## 20D.2 Sim OT concentration (Stage A/B logs, ticks ≥ 3600)

Every Stage A arm: OT fraction 99–100% (one arm 99/100). Stage B: 97–100%.
Regulation games in sim: ≤4 per 140. **~90% OT concentration confirmed — in sim it is ~99%.** OT-conditional WR ≈ overall WR in all arms (trivially, since nearly all games are OT games). Live concentration is 90–95%.

## 20D.3 OT-gate-bias sweep (seeds 40000+, n=140/arm, fixed build = r3 synced+OT)

| Arm | WR% | Wilson90 | Paired Δ vs fixed_build [90%] | OT-only Δ | p99 ms |
|---|---|---|---|---|---|
| fixed_build (OT bias = reg 0.5) | 50.7 | [43.8,57.6] | — | — | 163 |
| OT −0.5 | 48.6 | [41.7,55.5] | −2.1 [−8.0,+3.7] | same | 163 |
| OT 0.0 | 49.3 | [42.4,56.2] | −1.4 [−7.2,+4.3] | same | 158 |
| OT +1.0 | 43.6 | [36.9,50.5] | **−7.1 [−12.8,−1.5]** | same | 158 |

**Verdict: no OT-bias lever.** The fixed build's implicit OT bias (+0.5) is best; pushing OT act-rate up (+1.0) significantly hurts. 0 start failures all arms.

## 20D.4 Hero-on (solo latency → fresh Stage B)

- Solo idle-Mac latency (3 games, seeds 41000+): p50≈36 ms, **p99 38–50 ms < 200 ms PASS** (Stage A's 231 ms was 6-worker contention).
- Fresh paired Stage B (seeds 41000+, n=140/arm, stock OT-off arms):
  hero-on **+11.4pp [+2.9,+19.9]** vs baseline (60.7% vs 49.3%, 54 discordant pairs), 0 start failures.
  Per style: bs_pekka 65.7%, bs_ram 57.1%, v80@.5 48.6%, v80@.8 71.4%.
  Stage A directional was also +9pp (latency-invalid under contention). Two independent seed sets, same direction.
- **Gate: CLEARS (≥+5pp, CI excl. 0).** Hero remains **sim-only until explicit owner sign-off** — no live hero games were played. Caveat: the paired baseline here is stock/OT-off; a live candidate would be fixed-build + hero-on, which has not been paired-measured (next sim step if owner wants: fixed_build vs fixed_build+hero_on, seeds 44000+).

## 20D.5 Sample precedence fix + arm

- `hog26/fl_debug_server.py` (unprotected): `decode_plan()` — sample now takes precedence; gate bias applied to ACT logit before sampling the gate. Regression tests added (`tests/test_fl_debug_server_retarget.py`, 2 new tests pass). Value-head exposure (Task 21.1) added in the same edit window.
- **Note:** `fl_debug_server.py` also contains pre-existing uncommitted owner modifications from before this session; it is therefore **not** in tonight's commit (owner to review/commit whole file).
- Fresh paired arm (seeds 42000+, n=140): sample **−50.0pp [−57.3,−42.7]**, WR 6.4% vs baseline 56.4%, netHP −4377/g. **KILLED.** Stochastic decode at PPO temperatures is far too noisy for this argmax-tuned policy; the previous Stage A "sample" arm measured nothing (bug), and the fixed arm is catastrophic. Do not use sample live.

## Task 21 — BCTS shadow (OT-scoped, shadow-only)

- Value head exposed in act debug (`debug.value`) — verified non-null in shadow logs.
- `hog26/bcts_shadow.py`: snapshot-branch rollouts (depth 2, top-3 candidates, opponent action held fixed, importance ratio logged). Main game untouched.
- Solo smoke (2 games, 59 OT events): shadow decision p99 ≈11 ms (gate <200 ms **pass** on latency).
- **Divergence gate FAIL (empty signal):** with tie-aware proposal rule (unique max beating executed by ≥200 HP), **0/59 divergences**. Depth-2 tower-HP swing is 0 for all candidates in nearly every OT state — the horizon is too short for HP to move. Meaningful BCTS needs value-after-candidate scoring (tensorizer/recurrent-state cloning server-side), which is future work requiring owner approval to build.
- Paired-sim OT-WR gain: **not measured** (shadow changes no actions by design). No live enable. Rollback = flag off (nothing was ever on).

## 22-GATE

Trigger condition ("20D and 21 both fail") is **not met**: hero-on cleared the sim gate (pending owner live sign-off), so training stays gated off. Draft ready at `TASK22_OT_TRAINING_DRAFT.md` (sudden-death starts, OT elixir economics, BS/GY oversample, KL 0.03, heads 2.5e-5 / LSTM 1.5e-6 optional, 2–4 h cap, commit-sync matched live+train). **No training was run. Owner explicit OK required.**

## Gates / kills summary

| Lever | Fresh paired Δ | Verdict |
|---|---|---|
| OT bias −0.5 / 0 / +1.0 | −2.1 / −1.4 / −7.1pp | no lever (fixed build best) |
| Hero-on | **+11.4pp [+2.9,+19.9]** | **CLEARS sim gate; live needs owner sign-off** |
| Sample (fixed) | −50.0pp | killed |
| BCTS shadow v1 | 0/59 divergences | no signal at depth-2 HP; not enableable |

## Anomalies & unknowns

- Server restart ~11:51 IST killed the first sim chain at OT-sweep game 125/560 (no per-game checkpointing in the pool); chain relaunched from scratch cleanly. ~35 min compute lost.
- Hero-on paired baseline is stock/OT-off (Stage A arm definition); fixed-build+hero-on still unmeasured paired — the eventual live candidate configuration.
- Commit-sync live default question from Morning 1 is still open (Stage C live A 35% vs B 45%, n=20/arm, overlapping CIs).
- `hog26/diag_live_eval_r3.py` in tree is this session's implementation from spec, not the owner's pasted version.
- Live OT fraction (90–95%) vs sim (97–100%): sim games almost never end in regulation, so sim regulation-WR estimates are meaningless (n≤4/arm); OT-conditional ≈ overall in sim.
