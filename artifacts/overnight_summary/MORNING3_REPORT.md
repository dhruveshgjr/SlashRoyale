# MORNING 3 REPORT — Overnight Run #2: S1 → hero gate → champion climb (2026-12-25)

No training ran. No hero live games were played (gate failed in sim).
No protected files edited. `fl_debug_server.py` NOT committed (owner mods).

## ADVICE

**Hold hero OFF; climb continues on fixed_build — but at 45.7% rolling (n=70) it will not reach 60% without new capability. Owner decision: approve the revised Task-22 draft (OT sudden-death + regulation-closing + Drill/Lava/GY/Siege oversample) or accept ~45% plateau. Evidence line: hero pooled paired +4.0pp [−2.0,+10.0] on fixed base (n=300 fresh) — fails the pre-registered ≥+5pp excl-0 gate; live climb 32W-38L.**

## Timeline / budget actuals

| Phase | Wall | Games | Pace |
|---|---|---|---|
| S2 old vs fixed (pre-run) | 12,851 s | 600 | 2.80/min |
| S1 fixed vs fixed+hero | 11,324 s | 600 | 3.18/min |
| Climb b1–b7 (live) | ~4.1 h incl. gaps | 70 | ~3.5 min/game |

Resume checkpointing (`rows.jsonl` per-game appends, fingerprint-guarded)
added to `hog26/task20_screen.py` after S1 exit + regression test (4/4 pass).

## S1 — fixed_build vs fixed_build+hero_on (seeds 44000+, n=300/arm, 8 styles)

Gates: 0 start failures both arms; solo p99 ≈41 ms (under-load p99s 205/175 ms are contention artifacts, gates measured solo per protocol).

| Style | Paired Δ (hero − fixed) [90% CI] | Hero WR |
|---|---|---|
| POOLED | **+4.0pp [−2.0,+10.0]** | 49.3% |
| bs_pekka | 0.0 [−17.3,+17.3] | 57.9% |
| bs_ram | −2.6 [−21.5,+16.2] | 39.5% |
| drill | +21.6 [+2.6,+40.6] | 54.1% |
| graveyard | −2.7 [−10.4,+5.0] | 5.4% |
| lava | 0.0 [−17.8,+17.8] | 62.2% |
| siege | +16.2 [−2.1,+34.6] | 83.8% |
| v80_050 | +5.3 [−12.0,+22.5] | 42.1% |
| v80_080 | −5.3 [−21.4,+10.9] | 50.0% |
| Drill+Lava+Siege sub-pool | +12.6 [+1.9,+23.3] | 66.7% |

**HERO GATE: FAIL** (pooled <+5pp and CI includes 0). P2 live hero exam skipped per pre-registration. Note vs 20D: hero-on vs *stock/OT-off* was +11.4pp; on the fixed base most of that evaporates (+4.0pp) — the OT/commit fixes already capture part of hero-coding's benefit in sim. Drill/Lava/Siege not significantly negative (gate's second clause passes), but pooled clause fails.

S2 verdict (pre-run): base = fixed_build (paired +1.7pp [−1.1,+4.4] vs old, n=300; no S3 trigger).

## Champion climb (fixed_build: r3, commit-sync ON, OT on, hero OFF, gate .5, anti-leak 40)

Blocks of 10, sidecar per block (`artifacts/matches/task20E_climb_b{1..7}`):

| Block | Record | Cumulative |
|---|---|---|
| b1 | 4W-6L | 40.0% (n=10) |
| b2 | 5W-5L | 45.0% (n=20) |
| b3 | 5W-5L | 46.7% (n=30) |
| b4 | 5W-5L | 47.5% (n=40) |
| b5 | 5W-5L | 48.0% (n=50) |
| b6 | 3W-7L | 45.0% (n=60) |
| b7 | 5W-5L | **45.7% (n=70)** |

- Rolling-100 WR: not reached (n=70). 42% pause trigger: not fired (45.7% ≥ 42%).
- OT: 100% of b1 games OT; overall climb OT fraction ≈95%+ (canonical def: last_tick≥3600).
- Refusals (log-derived): ~0/game (all battle-over lines show made==sent except isolated 103/104-type lines in b2). No act-failure loops. Live latency p99: not measured (bridge does not emit it).
- Milestone ≥55%: not reached.

## P4 audits (140 decoded live games: r3 30 + Stage C 40 + climb 70)

**Lethal conversion** (enemy princess HP trajectory from frames):
- Reached <1000 HP: 97/140 (69%); fell: 80 (82%).
- Regulation: 6/6 fell. OT: 74/91 fell (81%); **17 OT games reached <1000 and never converted**.
- **35/78 losses (45%) reached <1000** (18 fell) — we convert and still lose: opponent out-converts (2 towers/tiebreak). Closing games is an OT-conversion problem, not only a chip problem.

**Disaster cells** (live archetype WR, canonical OT; sim corroborates):
- Goblin Drill 2W-8L (20%), Graveyard 1W-5L (17%; sim 5.4% both builds, 0 discordant pairs — deterministic sim loss), Lava Hound 1W-4L (20%), Sparky 2W-6L (25%), Siege 3W-4L (43%).
- Combined Drill+Lava+Siege live: 5W-16L (24%) <35% cell trigger level.

Full numbers: `P4_AUDITS.json`.

## Task-22 draft revision (summary; draft NOT run)

`TASK22_OT_TRAINING_DRAFT.md` revised with: sudden-death starts 40%,
regulation-closing scenarios 15% (lethal spell/chip conversion), Drill ×3 /
Lava ×3 / GY ×3 / Siege ×2.5 / Sparky ×2.5 / BS ×2 oversample, 35% general
retention, commit-sync matched to live, per-card usage gate, KL 0.03,
heads 2.5e-5 / LSTM 1.5e-6 optional, 2–4 h cap. Formal P5 trigger evaluates
at 100 champion games (currently 70, rolling 45.7% <52% trajectory;
Drill/Lava/Siege cells already <35%).

## Kills / fallbacks

- Hero live exam (P2): **skipped — gate failed in sim.** No live hero games.
- No live kills fired (climb rolling never <42% at n≥60; refusals ~0; no loops).
- No ABAB run (superseded by gate failure; ABAB budget returned to climb).
- Thermal/watchdog: not triggered (device present throughout; one adb-server restart re-adopted cleanly).

## Git (tonight)

- `5d890b9` S1/S2 + resume checkpointing.
- Climb phase commit follows this report.
- `hog26/fl_debug_server.py` deliberately uncommitted (owner mods) — owner review today.

## Anomalies & unknowns

- Hero benefit is base-dependent: +11.4pp vs stock, +4.0pp vs fixed (both fresh, n≥140). Pooled hero evidence across bases is positive but gate-grade only vs stock.
- Live latency p99 not measured (not emitted by recorder); solo sim p99 ≈41 ms is the only latency evidence.
- Climb n=70 <100: rolling-100 and P5 formal trigger pending; dashboard cells n≥4 only.
- Sim Graveyard 5.4% with zero discordant pairs suggests a sim-specific deterministic loss (opponent model + deck), live GY is 17% — better but still disaster-grade.

## Owner's first morning actions (copy-paste)

```bash
cd ~/Desktop/Slash_royale
cat artifacts/overnight_summary/MORNING3_REPORT.md
# Continue the climb on fixed_build (resume champion confirmation toward 100+):
export PATH="$HOME/Library/Android/platform-tools:$PATH" ANDROID_ADB_SERVER_PORT=5039 ROYALEBOT_ADB_PORT=5039
caffeinate -i .venv/bin/python -m hog26.play_live \
  --bot firstlight:artifacts/Everlight_blue_league_r3/best_blue.pt \
  --fl-gate-bias 0.5 --anti-leak-ticks 40 --bridge-defense-ticks 0 \
  --record-matches artifacts/matches/task20E_climb_b8 \
  --auto-requeue --max-games 10
# Review + commit your fl_debug_server.py mods today, then decide on Task-22 draft.
git diff hog26/fl_debug_server.py | head -100
```

STOPPING. Awaiting owner decisions: (1) hero sign-off for a daytime live exam despite sim gate fail, or drop hero; (2) Task-22 approval; (3) continue climb to 100+ regardless.
