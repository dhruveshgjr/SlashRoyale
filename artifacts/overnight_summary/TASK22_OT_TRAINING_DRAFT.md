# TASK 22-GATE — DRAFT ONLY. DO NOT RUN WITHOUT EXPLICIT OWNER OK.

Status: DRAFT prepared 2026-12-24 (morning session). No training has been
started. Owner approval (explicit, in chat) is required before any command
below is executed. This draft exists so the owner can approve/edit it as-is.

## Trigger condition (filled at 20D+21 landing, 2026-12-24)
Per Task 20 decision rules: training is considered only if 20D config levers
and Task 21 BCTS shadow both fail to produce a paired Δ ≥ +5pp (Wilson90
excl. 0, fresh seeds).
- 20D OT sweep: all biases ≤ fixed build (OT_p10 −7.1pp excl. 0 negative). FAIL.
- 20D sample (fixed): −50.0pp. FAIL (killed).
- 20D hero-on: **+11.4pp [+2.9,+19.9] fresh seeds 41000 — CLEARS the sim gate**,
  but hero is sim-only until explicit owner sign-off for live. Trigger NOT met
  while the hero live ABAB (20/arm) remains untested.
- Task 21 BCTS shadow v1: 0/59 true divergences (depth-2 HP-swing ties),
  latency gate passes, OT-WR gain not measurable in shadow. FAIL for enable.
- Sim OT fraction 97–100% (Stage A/B/20D), live OT fraction 90–95% (r3/Stage C):
  nearly every game is decided in overtime/sudden death.

**Gate outcome: do NOT start training yet.** Sequence: owner sign-off decision
on hero live ABAB → if hero live fails, this draft activates (owner OK required).

## Campaign design (single targeted training, 2–4 h cap)

Warm-start: owner-approved checkpoint (default r3 `best_blue.pt`; r2 only if
owner prefers on pooled evidence: A7-vs-A3 pooled paired ≈ +0.4pp over
240 paired games — coin flip; r3 is the live-proven artifact).

Unfreeze (per spec): LSTM lr 1.5e-6 (optional leg), heads lr 2.5e-5, KL 0.03.
Freeze trunk otherwise. KL early-stop + NaN guard (abort run, keep last good
checkpoint). Per-card usage gate on every eval (Fireball-collapse lesson:
reject checkpoints that collapse any deck card vs warm-start baseline).

Curriculum (rollouts in league4_sim, 500 ms decisions, delay 20):
- ~40% sudden-death episode starts: episodes initialized at tick ≥3600
  (OT elixir multiplier phases, tied crowns) so gradient concentrates where
  games are actually decided.
- OT elixir economics oversample: states at tick 2400–3600 (2x phase) and
  tick ≥4800 (3x) — learning when to spend vs hold at ramping elixir.
- BS/GY oversample: l4_pekka_bridge + l4_ram_ewiz_hut (BS exploiter
  checkpoints as opponents) and l4_gy_huts_poison + l4_giant_gy_bowler_witch
  at ≥2× their natural frequency.
- ~35% general retention: full 16-deck boss rotation vs v80@0.5/0.8 so the
  policy does not forget regulation play.

Matchmaking of the fix settings (critical): rollouts MUST use the exact live
build — commit-sync ON (or OFF if owner reverts the live default after
Stage C; whichever is chosen live must be chosen in training), tick-derived
OT phase (already current), hero coding OFF (matches live; hero stays
sim-only until owner sign-off), gate_bias 0.5, anti-leak 40 in eval only
(training rollouts use the policy's native gate; anti-leak is a live guard,
not a policy feature — document choice in run_config).

Multi-style opponents in rollouts: v80@0.5, v80@0.8, BS exploiters
(best_red.pt ×2), r3 self-play minority slice.

## Gates (pre-registered)

1. Sim gate: paired n≥200 fresh seeds (never used in 20D) vs warm-start
   baseline on the fixed build. Promote-to-live-candidate only if paired
   Δ ≥ +5pp AND Wilson90 excludes 0. OT-conditional WR reported alongside.
2. Live gate (owner awake): canary 10 games (sidecar on) → extend to 40
   only if canary ≥40% and refusals ≤2/game. Kill rules from Stage C apply.
3. No checkpoint is auto-promoted. Rollback = previous checkpoint + flags.

## Budget / stop rules

- Hard cap 4 h wall; checkpoint every eval cycle; abort on KL trip >0.03
  sustained, NaN, or per-card usage-gate failure ×2 consecutive evals.
- run_config.json sidecar (checkpoint sha256, git HEAD/diff-sha, full flags,
  curriculum mix, seeds) written at launch and per eval.

## Command template (DO NOT RUN — owner edits/approves first)

```bash
# PLACEHOLDER — owner to approve exact script/flags first.
# Intended shape (existing finetune entrypoint, OT curriculum flags TBD by owner):
caffeinate -i .venv/bin/python -m hog26.finetune_everlight \
  --warm-start artifacts/Everlight_blue_league_r3/best_blue.pt \
  --ot-curriculum --bs-gy-oversample 2 --kl 0.03 \
  --lr-heads 2.5e-5 --lr-lstm 1.5e-6 --max-hours 4 \
  --out artifacts/Everlight_OT_targeted_v1
```

## Revision 2026-12-24 (Overnight #2 P4 audits — lethal conversion + disaster cells)

Evidence from 140 decoded live games (r3 30 + Stage C 40 + climb 70):
- Enemy princess reached <1000 HP in 97/140 games (69%); it fell in 80 (82%).
- BUT: 35/78 losses (45%) also reached <1000, and 18 of those fell — we
  convert and still lose (opponent takes 2 towers or wins tiebreak).
- Non-conversion concentrated in OT: regulation <1000 games 6/6 fell;
  OT <1000 games 74/91 fell (81%), 17 never fell.
- Disaster cells (live n≥4): Goblin Drill 2W-8L (20%), Graveyard 1W-5L (17%),
  Lava Hound 1W-4L (20%), Sparky 2W-6L (25%), Siege 3W-4L (43%).
- Sim corroboration: Graveyard 5.4% WR in BOTH S2 builds with 0/37 discordant
  pairs (deterministic loss matchup in sim); fixed-vs-old paired +1.7pp only.

Revised oversample weights (owner to confirm):
- Sudden-death/OT starts (tick≥3600, tied crowns): 40% of rollouts.
- Regulation-closing scenarios (start tick 3000–3600, one tower <1500 HP,
  lethal spell/chip conversion rewarded): 15%.
- Drill decks ×3 weight; LavaHound ×3; Siege ×2.5; Graveyard ×3;
  Sparky ×2.5; BS/PEKKA ×2; general retention 35%.
- Opponents: v80@0.5/0.8 + BS exploiter checkpoints + live-extracted
  Lava/Siege decks (task20_screen CUSTOM_DECKS) under v80.

Trigger status at revision: champion climb rolling WR 45.7% (n=70) — below
the 52% P5 bar but the formal trigger evaluates at n=100 champion games.
Drill+Lava+Siege live cells are already <35% combined (5W-16L, 24%).

## Amendment A — GY sim-artifact audit BEFORE any ×3 oversample (2026-12-25)

Audit (S1/S2 reports + live frame decks):
- Sim GY spec (l4_gy_huts_poison): BarbLog, FirespiritHut, GoblinHut,
  Graveyard, IceWizard (hero), Knight (evo), Poison, Skeletons (evo) —
  double-hut + poison, played by v80. Result: 5.4% WR both builds,
  0/37 discordant pairs, −1524…−1822 netHP/g, 3318 dmg taken/g, 0.08 crowns/g.
- Live GY decks decoded from frames are DIFFERENT decks (no huts):
  [Wizard, Knight, GoblinCage, Skeletons, Poison, MiniSparkys, Graveyard, BarbLog]
  and [Witch, Giant, MiniPekka, Tornado, MiniSparkys, BarbLog, Graveyard, Bowler]
  — live GY WR 1W-5L (17%) over 6 games: bad, but not the sim artifact.
- Conclusion: sim GY is a harder/different matchup than live GY. A ×3
  oversample against ONLY the sim GY deck would over-train a phantom.
- Amendment: before launch, add the two live-extracted GY decks as sim
  styles (CUSTOM_DECKS in task20_screen.py, code edit after climb ends),
  split GY weight: sim-spec GY ×1.5, live-deck GY ×1.5. Re-measure baseline
  WR per GY variant in the training eval suites separately.

## Amendment B — pre-registered fresh-seed success gate (2026-12-25)

- Evaluation seeds: 50000+ (never used in any prior screen; S2=45000, S1=44000, 20D=40000–42000, StageB=30000).
- Paired n=200/arm minimum: candidate vs warm-start fixed_build (identical spec list, 8 styles incl. live Lava/Siege/GY decks once added, Drill, BS×2, v80@.5/.8).
- PASS iff ALL of: pooled paired Δ ≥ +5pp with Wilson90 excluding 0; per-style
  Δ on Drill/Lava/Siege/GY not significantly negative (CI90 lower bound > −10pp);
  0 start failures; solo p99 < 200 ms; per-card usage gate passes (no deck card <50% of warm-start rate).
- PASS → owner-awake live canary 10 → 40 (Stage C kill rules). FAIL → discard
  candidate, no second training without new owner approval.
- Rollouts must match live build exactly (commit-sync setting = live default
  at launch time; hero OFF; OT tick phase current) — recorded in run_config.

## Runner reality check (2026-12-25)

The draft's placeholder command (finetune_everlight --ot-curriculum …) does
NOT exist: finetune_everlight subcommands (smoke2–5/overnight) have no such
flags. The real runner family is hog26/train_blue_league_r3.py (KL 0.03,
lr-heads 2.5e-5 defaults match spec) but it is protected (existing train_*)
and lacks sudden-death starts / regulation-closing scenarios / revised
oversample weights. Starting Task-22 therefore requires a NEW runner file
(own script, copied spec builder + OT-start mutator + weights), smoke-tested,
before any training launches. Do not launch the placeholder command.

## Open owner decisions before launch
1. Warm-start r3 vs r2.
2. Commit-sync live default for training matching (ON per Task 19 flip, or OFF per Stage C live signal).
3. LSTM unfreeze leg (1.5e-6) on/off.
4. Sudden-death start fraction (~40% proposed).
