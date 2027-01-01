# Opening-Defense Forensics — `arm1` (150g) & `r3` (141g)

Read-only CPU analysis of **291 recorded live games** (`150` arm1 + `141` r3) using `.venv/bin/python` (`msgspec.msgpack` + `base64` only). Zero edits to `hog26/`, `refs/`, `pyproject.toml`, checkpoints, or existing artifacts.

- **Reproducible script:** [`analyze_opening_forensics.py`](file:///Users/dhruveshgujar/Desktop/Slash_royale/artifacts/path_a/r5_calibration/agent_opening/analyze_opening_forensics.py)
- **Full JSON output:** [`opening_forensics_stats.json`](file:///Users/dhruveshgujar/Desktop/Slash_royale/artifacts/path_a/r5_calibration/agent_opening/opening_forensics_stats.json)

---

## 1. Plain-English Summary (5 Lines)

1. Both `arm1` and `r3` routinely trade early chip (`68%` of wins and `80%` of losses take *some* princess damage before tick 1000), so "any hit `<1000`" is not the real separator — **damage magnitude is**: eating **`>= 500` HP before tick 1000** drops win rate from **`58.8%` to `36.6%`** (`-22.2 pp`), identically in both cohorts (`36.7%` arm1, `36.6%` r3).
2. Losses take **2.6× more median damage** (`625` vs `242.5` HP, `p = 0.00017`) and **1.9× more mean damage** (`970` vs `500` HP) in the first 50 seconds while dealing the **same median damage back** (`461` vs `461` HP — one Hog swing).
3. **Blind first-play Hog Rider** (at median tick `202` = `10.1 s`, before seeing the opponent's deck) correlates with a **`-13.2 pp` win-rate penalty** (`41.4%` vs `54.6%`, `p = 0.022`) consistently in both cohorts (`-10.7 pp` arm1, `-16.4 pp` r3).
4. Once normalized for game length, **winning games cycle more Hogs per 1000 ticks** (`1.55` vs `1.43`, `p = 0.015`); raw elixir bank, cards played `<1000`, leaked elixir, and `first tower damaged` are **flat**.
5. **What a stronger practice opponent must punish:** blind 4-elixir opening Hog commits (immediate opposite-lane/counterpush for `>= 500` HP before tick 1000), early Log Bait / Bridge Spam / Graveyard / Royal Hogs / Elixir Golem pressure that forces reactive Log cycles, and slow post-opening Hog cycle recovery.

---

## 2. Verified Game Counts & Methodology

| Cohort | Sessions | Games | W-L-D | WR% | Seats (`0 / 1`) | Decode errors | Refused `<1000` / Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`arm1`** | `r5_live_arm1_b1..b15` (15) | **150** | **76-73-1** | 50.67% | 90 / 60 | 0 | 1 / 70 |
| **`r3`** | `hog26/live_pool.py:LIVE_SESSIONS` (14) | **141** | **66-75-0** | 46.81% | 57 / 84 | 0 | 0 / 100 |
| **Combined** | 29 sessions | **291** | **142-148-1** | 48.80% | 147 / 144 | 0 | 1 / 170 |

- Counts match the expected totals exactly (`150 / 76W-73L-1D` and `141 / 66W-75L-0D`), with zero unindexed non-partial files and zero `our_team` mismatches (verified that `{"HogRider", "Musketeer", "IceGolemite"} ⊆ players[our_team].deck` in all 291 games).
- **Frame decoding:** Reuses `track_live_batch.py`'s `msgspec.msgpack.decode(base64.b64decode(row["msgpack_b64"]))` convention. First frame tick is `0..18` in all 291 games; frame cadence in `[0, 1000)` is ~10 ticks (`0.5 s` at `20 ticks/s`, max gap `27` ticks in arm1 / `22` ticks in r3).
- **Tower HP tracking:** Compares `tower_hp[i] < tower_max_hp[i]` per tower (never hardcoded to `4424`). Princess towers are indices `[1, 2]`; King tower is index `0`. This handles lower-level opponent towers (22 arm1 games / 44 princess towers and 10 r3 games / 20 princess towers have `tower_max_hp` in `{3792, 3918, 4013}`). All 291 games have `len(tower_hp) == len(tower_max_hp) == 3` and zero pre-damaged towers on frame 0.
- **Play filtering:** Primary metrics count **accepted plays only** (`play_result.ok == True`). Zero plays are missing `play_result`. All `13,782` plays (`6,966` arm1 + `6,816` r3) use strictly the 8 canonical base card names (`HogRider`, `Musketeer`, `Cannon`, `Fireball`, `Log`, `IceGolemite`, `IceSpirits`, `Skeletons`) — zero alternate/evo/hero card-name variants in `play.card` (though internal engine spell names like `IceGolemiteHero_Death_Aeo` appear in `frame.spells`).
- **Elixir definitions:**
  - *Elixir at play moment:* `play.context.players[our_team].elixir` when present; fallback to latest preceding frame `elixir_milli / 1000.0` (used for the `169` r3 plays missing `context`; verified max rounding difference `0.0050` elixir on same-tick overlaps).
  - *Frame time-weighted elixir `<1000`:* trapezoidal integral of `elixir_milli / 1000.0` over `[first_frame, 1000)`.
  - *Approx leaked elixir `<1000`:* two cross-checks — (a) **cap-time** `ticks_at_elixir>=9.95 / 56.0` (empirically verified 1x regen = `17.857` milli-elixir/tick = `1 / 56` ticks) and (b) **mass-balance** `max(0, start + regen − spent − end)` over `[first_frame, last_frame<1000]`.
- **Single draw (excluded from W-vs-L, kept in WR denominators):** `r5_live_arm1_b4/M20261228T195928_93378_0008` (`Other / Off-Meta`, `6070` ticks, first princess dmg taken at tick `442`, first dealt at tick `582`, `8` cards / `20` elixir `<1000`, `2` Hogs `<1000`, first Hog at tick `442`, `12` Hogs total).

---

## 3. Core Comparison Tables (Wins vs Losses)

### 3A. Opening Princess-Tower Damage Taken & Dealt (`tick < 1000` = `0..49.95 s`)

| Metric | arm1 W (76) | arm1 L (73) | arm1 p | r3 W (66) | r3 L (75) | r3 p | Comb W (142) | Comb L (148) | Comb p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| First dmg taken tick — med `[Q1, Q3]` | 796.5 `[518, 1218]` | 722.0 `[542, 991]` | 0.401 | 726.0 `[508, 973]` | 580.0 `[421, 762]` | **0.030** | 755.0 `[512, 1132]` | 621.0 `[488, 914]` | **0.034** |
| Took princess dmg `<1000` (% of all) | 49/76 (64.5%) | 55/73 (75.3%) | 0.149 | 48/66 (72.7%) | 63/75 (84.0%) | 0.103 | 97/142 (68.3%) | 118/148 (79.7%) | **0.026** |
| Took NO princess dmg (all game) | 4/76 (5.3%) | 0/73 (0.0%) | — | 2/66 (3.0%) | 0/75 (0.0%) | — | 6/142 (4.2%) | 0/148 (0.0%) | — |
| **Our dmg taken by t=1000 — med** | **239.0** | **556.0** | **0.024** | **350.0** | **780.0** | **0.0017** | **242.5** | **625.0** | **0.00017** |
| **Our dmg taken by t=1000 — mean** | **505.9** | **849.6** | — | **494.2** | **1087.6** | — | **500.5** | **970.2** | — |
| Opp dmg taken by t=1000 — med (mean) | 461.0 (826.3) | 461.0 (729.1) | 0.980 | 486.5 (817.8) | 461.0 (616.8) | 0.243 | 461.0 (822.4) | 461.0 (672.2) | 0.429 |
| **Net dmg by t=1000 (`opp − our`) — med (mean)** | +168.0 (+320.4) | +51.0 (−120.5) | 0.125 | +114.0 (+323.6) | −230.0 (−470.8) | **0.00017** | +129.5 (+321.9) | −99.5 (−298.0) | **0.00019** |

*Note on `17/20` replication:* In arm1's **first 20 chronological losses**, exactly **`17/20` (`85.0%`)** took princess damage before tick 1000 (`b1–b2`: `4/5`, `b3–b15`: `51/68`). Across **all 73 arm1 losses**, it is **`55/73` (`75.3%`)**; across **all 75 r3 losses**, **`63/75` (`84.0%`)**. Among losses that *never* reached opponent princess `<1000` HP, **`33/45` (`73.3%`)** in arm1 and **`31/38` (`81.6%`)** in r3 took princess damage before tick 1000.

*Win-rate dose-response by damage taken before tick 1000 (consistent cliff at `500` HP):*

| Our princess dmg by `tick < 1000` | arm1 WR (W-L / n) | r3 WR (W-L / n) | Combined WR (W-L / n) |
|---|---:|---:|---:|
| **`0` HP (clean opening)** | **60.0%** (27-18 / 45) | **60.0%** (18-12 / 30) | **60.0%** (45-30 / 75) |
| **`< 500` HP** | **60.0%** (54-35 / 90)* | **57.1%** (40-30 / 70) | **58.8%** (94-65 / 160)* |
| **`>= 500` HP** | **36.7%** (22-38 / 60) | **36.6%** (26-45 / 71) | **36.6%** (48-83 / 131) |
| **`>= 1000` HP** | 43.3% (13-17 / 30) | 27.5% (11-29 / 40) | **34.3%** (24-46 / 70) |
| **`>= 1500` HP** | 38.1% (8-13 / 21) | 20.0% (5-20 / 25) | **28.3%** (13-33 / 46) |

*\*Includes the 1 arm1 draw (which took `< 500` HP before tick 1000).*

*Damage-source hint at first-damage frame (`<1000`, heuristic only — spells/projectiles can expire between frames):* Across all 216 games taking princess damage `<1000`, `152` (`70.4%`) had only opponent units visible (`74` W / `78` L), `53` (`24.5%`) had both units and spells (`19` W / `34` L — higher in losses), `1` (`0.5%`) had spell only (`1` W), and `9` (`4.2%`) had neither visible (`3` W / `6` L).

### 3B. First Tower Damaged (Princess Towers)

| First princess damaged | arm1 W | arm1 L | r3 W | r3 L | Comb W | Comb L | Comb WR |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Ours first** | 30.3% (23) | 27.4% (20) | 39.4% (26) | 46.7% (35) | 34.5% (49) | 37.2% (55) | 46.7% (49-55-1) |
| **Theirs first** | 69.7% (53) | 71.2% (52) | 60.6% (40) | 52.0% (39) | 65.5% (93) | 61.5% (91) | 50.5% (93-91-0) |
| **Simultaneous (same frame)** | 0.0% (0) | 1.4% (1) | 0.0% (0) | 1.3% (1) | 0.0% (0) | 1.4% (2) | 0.0% (0-2-0) |
| **None (all game)** | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) | 0.0% (0) | — |

Combined median tick when **ours** was damaged first: `451` (W) vs `422` (L). When **theirs** was damaged first: `450` (W) vs `380` (L). **Flat and not predictive** — we chip first ~63% of the time in both wins and losses because of early Hog deploys. *(One game in 291 had King damaged before Princess: `r5_live_arm1_b6/M20261228T210033_95903_0003`, win, King −52 HP at tick `761`, zero princess damage all game.)*

### 3C. Elixir Bank & Activity (First 20 Plays & First 1000 Ticks)

| Metric | arm1 W | arm1 L | r3 W | r3 L | Comb W | Comb L | Comb p |
|---|---:|---:|---:|---:|---:|---:|---:|
| First-20 plays elixir (game mean) | 6.95 (med 7.02) | 6.65 (med 6.71) | 6.94 (med 6.82) | 6.84 (med 6.85) | 6.94 (med 6.91) | 6.75 (med 6.79) | 0.074 |
| Tick of 20th play — med | 2521 | 2521 | 2490 | 2510 | 2509 | 2520 | 0.888 |
| First play tick — med `[Q1, Q3]` | 202 `[201, 212]` | 202 `[202, 204]` | 202 `[201, 212]` | 202 `[202, 212]` | 202 `[201, 212]` | 202 `[202, 211]` | — |
| Cards played `<1000` — mean (med) | 7.51 (7) | 7.71 (8) | 7.76 (8) | 7.40 (7) | 7.63 (8) | 7.55 (8) | 0.664 |
| Elixir spent `<1000` — mean (med) | 18.49 (19) | 18.88 (19) | 18.26 (19) | 18.16 (18) | 18.38 (19) | 18.51 (19) | 0.616 |
| Frame TW elixir `<1000` — mean (med) | 7.06 (7.09) | 6.92 (7.02) | 7.03 (7.37) | 6.95 (7.17) | 7.05 (7.20) | 6.94 (7.15) | 0.348 |
| Approx leaked `<1000` (cap-time / mass-bal) | 0.68 / 0.33 | 0.60 / 0.28 | 0.70 / 0.37 | 0.62 / 0.33 | 0.69 / 0.35 | 0.61 / 0.31 | — |
| Opp spend proxy `<1000` — mean (med) | 17.46 (17.99) | 17.52 (17.95) | 17.16 (16.98) | 17.80 (17.91) | 17.32 (17.86) | 17.66 (17.94) | 0.353 |

Every single game had `>= 20` accepted plays. **No large or consistent opening activity/elixir difference** separates wins from losses.

### 3D. Hog Rider Plays & Timing

| Metric | arm1 W | arm1 L | r3 W | r3 L | Comb W | Comb L | Comb p |
|---|---:|---:|---:|---:|---:|---:|---:|
| Game length (ticks) — med (mean) | 3796 (4103) | 3970 (4230) | 3610 (4030) | 4261 (4487) | 3616 (4069) | 4178 (4360) | **0.0028** |
| Hog total/game — mean (med) | 6.46 (6) | 6.15 (6) | 6.35 (6) | 6.63 (6) | 6.41 (6) | 6.39 (6) | 0.705 |
| **Hog per 1000 ticks — mean (med)** | **1.545 (1.567)** | **1.412 (1.385)** | **1.552 (1.522)** | **1.449 (1.385)** | **1.548 (1.552)** | **1.431 (1.385)** | **0.015** |
| Hog `<1000`/game — mean (`>=1`%) | 1.30 (93.4%) | 1.36 (90.4%) | 1.35 (92.4%) | 1.24 (88.0%) | 1.32 (93.0%) | 1.30 (89.2%) | 0.837 |
| First Hog tick — med `[Q1, Q3]` | 265.5 `[202, 464]` | 211.0 `[202, 431]` | 331.0 `[202, 539]` | 251.0 `[202, 591]` | 280.0 `[202, 526]` | 212.5 `[202, 559]` | 0.229 |
| Avg Hog tick (game mean) — mean (med) | 2275 (2153) | 2225 (2224) | 2240 (2058) | 2464 (2322) | 2259 (2132) | 2346 (2266) | 0.144 |
| Median inter-Hog gap (ticks) | 638.1 | 664.7 | 631.8 | 671.0 | 638.1 | 664.8 | — |
| **Hog as 1st play (%)** | **40.8%** | **52.1%** | **33.3%** | **49.3%** | **37.3%** | **50.7%** | **0.022** |
| Hog in first 2 plays (%) | 55.3% | 63.0% | 45.5% | 56.0% | 50.7% | 59.5% | — |

- **When our very first play is Hog Rider (median tick `202`):** WR is **`44.9%` vs `55.6%`** in arm1 (`-10.7 pp`), **`37.3%` vs `53.7%`** in r3 (`-16.4 pp`), **`41.4%` vs `54.6%`** combined (`-13.2 pp`, `n=128` vs `163`).
- `avg_hog_tick` is lower in r3 wins (`2240` vs `2464`, `p=0.028`) **only because r3 losses ran `457` ticks longer** (`p=0.0008`); arm1 shows no gap (`2275` vs `2225`).

### 3E. Card Mix in First 1000 Ticks (Plays/Game, Wins vs Losses)

| Card | arm1 W / L (Δ%) | arm1 p | r3 W / L (Δ%) | r3 p | Comb W / L (Δ%) | Comb p | Consistent? |
|---|---:|---:|---:|---:|---:|---:|---|
| **HogRider** | 1.303 / 1.356 (−4.0%) | 0.487 | 1.349 / 1.240 (+8.8%) | 0.335 | 1.324 / 1.297 (+2.1%) | 0.837 | No (flat) |
| **Musketeer** | 1.026 / 1.000 (+2.6%) | 0.751 | 0.970 / 1.027 (−5.6%) | 0.529 | 1.000 / 1.014 (−1.3%) | 0.815 | No (flat) |
| **Cannon** | 0.895 / 0.712 (**+25.6%**) | 0.057 | 0.651 / 0.787 (**−17.2%**) | 0.145 | 0.782 / 0.750 (+4.2%) | 0.729 | **DIVERGES (flips sign)** |
| **Fireball** | 0.197 / 0.288 (−31.4%) | 0.200 | 0.151 / 0.227 (−33.2%) | 0.261 | 0.176 / 0.257 (**−31.4%**) | 0.096 | Direction consistent (rare) |
| **Log** | 0.553 / 0.753 (**−26.7%**) | 0.031 | 0.697 / 0.707 (−1.4%) | 0.816 | 0.620 / 0.730 (−15.1%) | 0.082 | **DIVERGES in opening** |
| **IceGolemite** | 1.053 / 1.055 (−0.2%) | 0.994 | 1.091 / 1.000 (+9.1%) | 0.379 | 1.070 / 1.027 (+4.2%) | 0.518 | No (flat) |
| **IceSpirits** | 1.158 / 1.247 (−7.1%) | 0.461 | 1.394 / 1.187 (+17.5%) | 0.031 | 1.268 / 1.216 (+4.2%) | 0.355 | **DIVERGES (flips sign)** |
| **Skeletons** | 1.329 / 1.301 (+2.1%) | 0.869 | 1.454 / 1.227 (+18.6%) | 0.026 | 1.387 / 1.264 (+9.8%) | 0.098 | Mild (driven by r3) |

**Full-game context — checking the `Log +49% / Cannon +18%` note:**
- Across **full games**, **`Log`** is played **consistently MORE in losses** in both cohorts: arm1 `W 4.145 vs L 5.411` (`L/W = 1.306`, **`+30.6%` more in losses**; per 1000 ticks **`+26.6%`**), r3 `W 4.394 vs L 5.853` (`L/W = 1.332`, **`+33.2%`**; per 1000 ticks **`+19.6%`**), combined `W 4.261 vs L 5.635` (`L/W = 1.323`, **`+32.3%`**; per 1000 ticks **`+23.4%`**).
- Full-game **`Cannon`** is flat once normalized (`per 1000 ticks`: arm1 `W 1.110 vs L 1.056`, r3 `W 1.075 vs L 1.203`, combined `W 1.094 vs L 1.133`, `−3.5%`).
- Stratifying **opening `<1000` plays by whether we took damage `<1000`** shows **reactive defense** directly: when hit `<1000` (`n=216`), opening **`Log` rises `+31.3%`** (`0.718` vs `0.547`) and **`Cannon` rises `+17.1%`** (`0.796` vs `0.680`). Thus `+49% Log / +18% Cannon` does **not** appear as a live win-vs-loss advantage in either cohort; it matches defensive Log/Cannon reactivity under pressure (or an external baseline comparison).

---

## 4. Archetype Pressure in the Opening (Combined, `n >= 8`)

| Archetype | n | WR% | Dmg `<1000`% | Median dmg `<1000` | Mean dmg `<1000` | Hog 1st-play% |
|---|---:|---:|---:|---:|---:|---:|
| **Log Bait** | 20 | 55.0% | **95.0%** | **1058** | **1158** | 40.0% |
| **Bridge Spam / Pekka** | 48 | 52.1% | 64.6% | **825** | **956** | 45.8% |
| **Elixir Golem** | 8 | 62.5% | 75.0% | 628 | **1158** | 25.0% |
| **Royal Hogs** | 22 | 50.0% | 77.3% | 626 | 768 | 45.5% |
| **Hog Cycle** | 28 | 60.7% | 75.0% | 485 | 604 | 50.0% |
| **Goblin Drill** | 8 | 37.5% | **100.0%** | 396 | 429 | 75.0% |
| **LumberLoon / Balloon** | 10 | 50.0% | 70.0% | 369 | **989** | 10.0% |
| **Graveyard** | 17 | **17.6%** | **88.2%** | 357 | **972** | 47.1% |
| **Other / Off-Meta** | 30 | 36.7% | 70.0% | 263 | 547 | 46.7% |
| **Siege (X-Bow/Mortar)** | 17 | 58.8% | 70.6% | 238 | 572 | 47.1% |
| **Giant Beatdown** | 18 | 50.0% | 72.2% | 226 | 474 | 50.0% |
| **Golem** | 31 | 54.8% | 64.5% | 222 | 604 | 48.4% |
| **Sparky** | 14 | 28.6% | 71.4% | 183 | 825 | 14.3% |

---

## 5. Correlation vs Causation (Explicit Labels)

- **Large opening damage taken (`>= 500` HP `<1000` → `36.6%` WR vs `58.8%`) — *CORRELATION (partially causal, heavily confounded by opponent matchup/skill)*:** Losing `>= 500` HP early directly hurts the HP race, *and* strong/aggressive opponents and tough archetypes (Log Bait, Bridge Spam, Graveyard, Elixir Golem, Royal Hogs) simultaneously cause high early damage and higher loss probability. Still, the cliff is identical across both cohorts (`arm1` `36.7%`, `r3` `36.6%`).
- **Blind first-play Hog Rider (`41.4%` vs `54.6%` WR, `p = 0.022`) — *CORRELATION (plausible causal mechanism, confounded by starting hand & opponent reaction)*:** First-play card depends on the random starting hand (not opponent behavior yet, since median tick is `202` = `10.1 s`, *before* most opponents commit). That makes starting-hand Hog close to a natural experiment! However, note it only modestly raised mean damage taken (`775.5` vs `709.4` HP) while raising damage dealt (`881.7` vs `637.2` HP), so part of the `-13.2 pp` gap may reflect losing elixir-tempo control after an answered blind Hog rather than raw opening tower HP alone.
- **More `Log` (`+32.3%` full game) and `Cannon` (`+17.1%` after early dmg) in losses — *CORRELATION (classic reactive-defense reverse causality)*:** Do **not** interpret extra Logs as causing losses. Getting hit early forces reactive defensive Logs (`0.718` vs `0.547` when hit `<1000`), and bait/swarm/Graveyard matchups force repeated defensive Log cycles all game.
- **Higher `HogRider / 1000 ticks` in wins (`1.55` vs `1.43`, `p = 0.015`) — *CORRELATION (bidirectional)*:** Winning lets Hog 2.6 stay on offense and cycle back to Hog faster; defending a deficit slows the cycle. Raw total Hogs/game is confounded by game length (`losses` run `291` ticks longer combined, `457` ticks longer in r3).
- **Full-game play refusals (`13` in wins vs `157` in losses) — *NOT an opening factor, outlier-dominated*:** Only `1` refusal occurred `<1000` across all 291 games. Two outlier losses account for `132/170` (`77.6%`) of all refusals: `task20E_climb_b5/M20261225T014445_61697_0002` (Siege, `85`) and `r5_live_arm1_b15/M20261229T032414_11266_0008` (Log Bait, `47`).
- **Cohort divergences (do NOT generalize across arms):** `Cannon <1000` flips sign (`+25.6%` W>L arm1 vs `−17.2%` r3); `Log <1000` is `−26.7%` W<L in arm1 (`p=0.031`) vs flat in r3 (`−1.4%`); `IceSpirits <1000` flips sign (`−7.1%` arm1 vs `+17.5%` r3); `avg_hog_tick` gap is r3-only (game-length artifact).

---

## 6. Edge-Case Caveats

- **Unpaired cohorts:** `arm1` (League 5, Dec 28–29) and `r3` (Dec 23–25, never League 5) face different ladders, card levels, and opponent mixes; they are analyzed separately first and pooled only for consistent W-vs-L patterns.
- **Frame quantization:** First-damage tick resolution is ~`10` ticks (`0.5 s`). `opp_elixir_spent_proxy_lt1000` detects frame-to-frame negative deltas `>= 0.75` elixir (works identically on arm1 and r3, since `opp_play` rows exist only in arm1), so small spells/simultaneous regen slightly undercount opponent spend.
- **Attribution limit:** `frame` rows do not carry an explicit damage-source ID per HP drop; the unit-vs-spell hint is strictly visibility at the first-damage frame.
