# Task-22 — Loss Review by Archetype (r3 live default)

Generated 2026-12-26 · analysis only · **no training, no live games launched, no protected edits, no promotion, `gate.json` untouched**.

Scope: **existing recorded r3 live-default games only** (decode of match files already on disk; no new games). Deliverable for Task-22 closure Step 3.

## 1. Source & scope

- Live default: `artifacts/Everlight_blue_league_r3/best_blue.pt` (sha256 `55a2c60f60ca3b426331beadf015d674eb1f2cd48012d11c92ab402aaccd3e30`). No promotion; r3 remains live default.
- Corpus: **141 existing r3 live games** = 30 `r3_eval` games (`blue_league_r3_canary10` 7 + `blue_league_r3_canary10_part2` 3 + `blue_league_r3_live30` 20) + 111 climb games (`task20E_climb_b1..b11`: b1–b10 = 10 each, b11 = 11).
- Excluded: 1 partial b11 recording (`artifacts/matches/task20E_climb_b11/matches/M20261225T161621_96542_0002.partial.jsonl`), not in any session `index.jsonl`.
- Decoding: match `*.jsonl` frames (msgpack/base64) → opponent deck + tower HP trajectories; archetype via `hog26/diag_matchup_profile.py::classify_archetype`; `final_stats` present **only in climb** (ongoing-process cumulative counters, diffed per PID/launch).
- Composite: 141 games, 66W, **46.8%**, Wilson90 [40.0, 53.7] (r3_eval 30 games 14W 46.7% [32.6, 61.3]; climb 111 games 52W 46.8% [39.2, 54.6]).
- `climb_last30.json` is stale (pre-b11, 14/30) and was **not** used; current index last-30 across b1–b11 is 15/30 = 50.0% [35.6, 64.4].

### Metric definitions (fixed before aggregation)

- **Win / WR**: session `index.jsonl` `outcome == "win"`; Wilson 90% CI (z = 1.6449).
- **Reached <1000**: any opponent princess tower HP (`tower_hp[1]` or `tower_hp[2]`) dropped to **< 1000** at any point in the match (min over all decoded frames).
- **Conversion**: opponent princess tower **fell** (HP ≤ 0) / games that reached <1000.
- **Wins after reach**: wins / games that reached <1000.
- **OT game**: `ticks >= 3600` (same convention as `hog26/diag_live_eval_r3.py`; raw frame `overtime` flag is never true in recordings).
- **OT-unconverted loss**: loss with `ticks >= 3600`.
- **Refusal/forced patterns**: raw per-game event counts from `final_stats` diffs, **climb only** (111 games; `r3_eval` rows carry no `final_stats`). One game (b5 `…_0002`, Siege) dominates refusal counters; see §4.

## 2. Combined per-archetype table (141 games)

Pattern column = climb-subset raw event counts (top events; keys: `refused_rollback`, `refusal_slot_blocked`, `refusal_commit_missed`, `commit_refused`, `commit_forced`, `pending_timeouts`, `hand_substituted`, `building_tile_nudged`, `refused:<card>`). `commit_forced == anti_leak_forced` in all 111 climb games.

| Archetype | n | W | WR% [90% CI] | Reached <1000 | Conversion (fell / reached) | Wins after reach | OT games | OT-unconverted losses | Top refusal/forced (climb stats; raw events) |
|---|---|---|---|---|---|---|---|---|---|
| Bridge Spam / Pekka | 29 | 15 | 51.7 [37.0, 66.2] | 22/29 (75.9%) | 19/22 (86.4%) | 15/22 | 28 | 13 | building_tile_nudged 5, commit_forced 4, hand_substituted 4, refused_rollback 2 |
| Golem | 15 | 9 | 60.0 [39.3, 77.7] | 15/15 (100.0%) | 14/15 (93.3%) | 9/15 | 13 | 6 | building_tile_nudged 16, hand_substituted 4, pending_timeouts 1 |
| Other / Off-Meta | 15 | 6 | 40.0 [22.3, 60.7] | 10/15 (66.7%) | 8/10 (80.0%) | 6/10 | 14 | 9 | commit_forced 3, hand_substituted 2 |
| Log Bait | 14 | 7 | 50.0 [29.9, 70.1] | 12/14 (85.7%) | 7/12 (58.3%) | 7/12 | 12 | 7 | building_tile_nudged 3, hand_substituted 3, refused_rollback 2, commit_refused 2 |
| **Royal Hogs** | 12 | 4 | **33.3** [15.9, 56.9] | 6/12 (50.0%) | 5/6 (83.3%) | 4/6 | 11 | **8** | building_tile_nudged 6, refused_rollback 2, commit_refused 2, hand_substituted 2, refused:Cannon 1, refused:HogRider 1 |
| Hog Cycle | 10 | 8 | 80.0 [54.1, 93.1] | 9/10 (90.0%) | 8/9 (88.9%) | 8/9 | 8 | 2 | commit_forced 2, hand_substituted 2, building_tile_nudged 1, refused_rollback 1 |
| **Siege (X-Bow/Mortar)** | 9 | 4 | 44.4 [21.8, 69.7] | 6/9 (66.7%) | 4/6 (66.7%) | 4/6 | 8 | 5 | refusal_slot_blocked 90, refusal_commit_missed 85, refused_rollback 54, pending_timeouts 54 (dominated by 1 game, see §4) |
| Giant Beatdown | 8 | 4 | 50.0 [24.9, 75.1] | 6/8 (75.0%) | 4/6 (66.7%) | 4/6 | 8 | 4 | hand_substituted 1, pending_timeouts 1, building_tile_nudged 1 |
| Sparky | 7 | 2 | 28.6 [10.0, 59.1] | 3/7 (42.9%) | 3/3 (100.0%) | 2/3 | 7 | 5 | commit_forced 4, hand_substituted 1, building_tile_nudged 1 |
| **Graveyard** | 6 | 1 | **16.7** [3.8, 50.2] | 4/6 (66.7%) | 3/4 (75.0%) | 1/4 | 6 | 5 | commit_forced 1, pending_timeouts 1, hand_substituted 1 |
| Elixir Golem | 4 | 1 | 25.0 [5.8, 64.4] | 4/4 (100.0%) | 4/4 (100.0%) | 1/4 | 4 | 3 | building_tile_nudged 4, commit_forced 1, hand_substituted 1 |
| **Goblin Drill** | 3 | 1 | 33.3 [7.8, 74.6] | 1/3 (33.3%) | 1/1 (100.0%) | 1/1 | 3 | 2 | building_tile_nudged 4, refused_rollback 1, commit_refused 1, refused:Log 1 |
| LumberLoon / Balloon | 3 | 2 | 66.7 [25.4, 92.2] | 3/3 (100.0%) | 3/3 (100.0%) | 2/3 | 3 | 1 | commit_forced 2, building_tile_nudged 2, refused_rollback 1, commit_refused 1 |
| Miner Control | 3 | 1 | 33.3 [7.8, 74.6] | 1/3 (33.3%) | 1/1 (100.0%) | 1/1 | 3 | 2 | commit_forced 2 |
| **Lava Hound** | 2 | 1 | 50.0 [12.1, 87.9] | 1/2 (50.0%) | 1/1 (100.0%) | 1/1 | 2 | 1 | building_tile_nudged 1 |
| Royal Giant | 1 | 0 | 0.0 [0.0, 73.0] | 0/1 (0.0%) | 0/0 | 0/0 | 1 | 1 | — (no climb game; no `final_stats`) |

Climb-subset n per archetype (stats coverage): Bridge Spam 22, Golem 14, Other 12, Log Bait 14, Royal Hogs 6, Hog Cycle 7, Siege 8, Giant Beatdown 8, Sparky 4, Graveyard 4, Elixir Golem 3, Goblin Drill 2, LumberLoon 3, Miner 2, Lava Hound 2, Royal Giant 0.

Overall: 66W / 141; **103/141 (73.0%) reached <1000**, **85 converted (82.5% of reached)**; of 75 losses, **37 reached <1000** (18 reached without falling a tower, 19 fell a tower but still lost; 38 never reached); 131/141 games went to `ticks >= 3600`; **74 of 75 losses are OT-unconverted losses** (the 75th is an r3_eval loss at ticks < 3600).

## 3. Focus archetypes (hidden problem cells)

Small samples: treat as directional, not as definitive matchup rates.

### Lava Hound — n=2 (1W 1L; both climb)
- Win: b4 `…_0006`, 1–0, 3610 ticks, reached 0 / fell, OT.
- Loss: b7 `…_0005`, 0–1, 3610 ticks, **minOpp 1190** (never reached <1000), OT; only event = 1 building nudge.
- No refusal/forced events in either game. Sample too small to characterize the archetype from live climb alone; the paired **D3 Lava audit** (10 candidate losses + 10 base same-seed games, gate seeds 50157+) is the stronger Lava evidence: **candidate 0/10 vs base 8/10**; candidate reached <1000 in 9/10, converted 5; building plays 5.5/g vs base 4.1/g; first damage on us tick 818.0 (base 784.0).

### Graveyard — n=6 (1W 5L; 2 r3_eval + 4 climb)
- Reached <1000 4/6, converted 3/4; **6/6 OT**; 5 OT-unconverted losses.
- r3_eval losses (no `final_stats`): `…_0001` (4290 ticks, minOpp 391 — reached, no fall, 0–1) and `…_0016` (3610 ticks, minOpp 2529 — never reached, 0–1).
- Climb: win b1 `…_0008` (2–1, reached+fallen); loss b3 `…_0004` (3610, minOpp 1774, 0–1, no events); loss b6 `…_0001` (6131 ticks, 1–2, fell a tower but lost on crowns; `commit_forced 1`, `pending_timeouts 1`); loss b6 `…_0010` (4540 ticks, 1–2, fell a tower but lost on crowns; `hand_substituted 1`).
- Read: 2 of 5 losses fell a tower but still lost extended OT crown races; 1 loss reached <1000 without falling the tower; 2 losses never reached <1000. Wrapper/refusal events are essentially absent (2 events total). Consistent with `gy_audit.json` finding GY clean and H3 closing/conversion focus.

### Royal Hogs — n=12 (4W 8L; 6 r3_eval + 6 climb)
- **Lowest reach rate among multi-game archetypes: reached 6/12 (50.0%)**; conversion 5/6 (83.3%); wins after reach 4/6; **OT 11/12; 8 OT-unconverted losses** (most in corpus).
- Climb (1W 5L): win b1 `…_0007` (6091 ticks, reached+fallen, `hand_substituted 2`, `pending_timeouts 1`); loss b1 `…_0004` (4980, reached+fallen but lost on crowns, `refused_rollback 1`, `refused:Cannon 1`, `commit_refused 1`, `commit_wait 1`, 1 nudge); losses b6 `…_0003` (5090, minOpp 2659), b8 `…_0005` (3610, minOpp 2299), b10 `…_0002` (5980, minOpp 3197; `refused_rollback 1`, `refused:HogRider 1`, `commit_refused 1`, 2 nudges), b10 `…_0009` (5010, minOpp 3191) — **4 of 5 climb losses never reached <1000**.
- Read: failure is upstream of closing — cannot break through to a princess tower in most losses, then loses on OT time/crowns. Building nudges (6 events / 4 games) and 2 refusals (`Cannon`, `HogRider`) are sparse.

### Goblin Drill — n=3 (1W 2L; 1 r3_eval + 2 climb)
- OT 3/3; reached 1/3 (only the win converted).
- r3_eval loss `…_0009` (live30, 4670 ticks, minOpp 2070, no `final_stats`).
- Climb: win b3 `…_0006` (3830 ticks, reached+fallen; 2 nudges); loss b3 `…_0007` (4500 ticks, minOpp 1961; 2 nudges; `refused_rollback 1`, `refused:Log 1`, `commit_refused 1`, `commit_wait 1`).
- Read: sample of 3; pattern is "never reaches <1000 then loses OT".

### Siege (X-Bow/Mortar) — n=9 (4W 5L; 1 r3_eval + 8 climb)
- Reached 6/9 (66.7%), converted 4/6, wins after reach 4/6; OT 8/9; 5 OT-unconverted losses.
- Aggregate refusal counters are **not representative**: 1 game — climb b5 `…_0002`, loss, 6121 ticks, minOpp 2578, 123 plays — contributes `refusal_slot_blocked 90`, `refusal_commit_missed 85`, `refused_rollback 53` of 54, `refused:IceSpirits 25`, `refused:HogRider 25`, `refused:Musketeer 3`, `commit_forced 30`, `pending_timeouts 54` of 58. Its play log shows **123 `play_result`s, 85 failures** (64 `stale`, 21 `replaced by a newer play`; failed cards: HogRider 40, IceSpirits 33, Musketeer 11, Log 1). Mechanism: repeated refused/expired play submissions in a long OT game — a distinct candidate-side loop, not typical for the archetype.
- Other 7 climb Siege games: wins b4 `…_0005` (5880, fallen), b8 `…_0007` (2730, fallen), b11 `…_0006` (5471, fallen, `commit_forced 1`); losses b1 `…_0006` (4231, **minOpp 959 — reached but no fall**), b10 `…_0004` (3880, minOpp 1147; `refused_rollback 1`, `refused:IceGolemite 1`, `hand_substituted 2`, `commit_refused 1`), b10 `…_0008` (6160, **minOpp 149 — reached but no fall**), b11 `…_0001` (4912, minOpp 1378; `hand_substituted 1`). The r3_eval win `…_0014` (3660, fallen) has no `final_stats`.
- Excluding b5 `…_0002`, Siege climb stats are light (1–2 events per game).

## 4. Refusal / forced event totals (climb 111 games; `final_stats` diffs)

| Signal | Total events | Games affected | Notes |
|---|---|---|---|
| `refused_rollback` = `refusal_cooldown_armed` | 63 | 11 | 53 of 63 in b5 `…_0002`; 10 across 10 other games (1 each) |
| `refusal_slot_blocked` | 90 | 1 | all in b5 `…_0002` |
| `refusal_commit_missed` | 85 | 1 | all in b5 `…_0002` |
| `commit_forced` = `anti_leak_forced` | 52 | 21 | identical per game (111/111); 30 in b5 `…_0002` |
| `refused:<card>` | 63 | 11 | IceSpirits 28, HogRider 26, Musketeer 3, IceGolemite 2, Cannon 1, Fireball 1, Log 1, Skeletons 1 |
| `pending_timeouts` | 58 | 5 | 54 in b5 `…_0002`; 1 each in 4 others |
| `hand_substituted` | 24 | 20 | 3 in b5 `…_0002`; spread elsewhere |
| `building_tile_nudged` = `commit_slot_cell` | 44 | 29 | positional nudge, not a refusal; widespread |
| `commit_refused` = `commit_wait` | 10 | 10 | 1 per game |

- `play_result` failures across the 141 games: **100 / 6816** (1.5%): climb 95/5437 (85 in b5 `…_0002`; 10 single failures in 9 other games), r3_eval 5/1379 (5 single "client's submit refused it" failures in 5 different games). Reasons overall: `stale` 64, `replaced by a newer play` 21, `the client's submit refused it` 15.
- **Interpretation limits**: refusal/forced counters are sparse once the one b5 Siege game is excluded (11 games with rollback across 111 climb games; most loss games have zero refusal events). They do not show a broad wrapper failure pattern in live play — consistent with **H1 refuted** (D1 ablation ≤ 0pp) and **H3** (closing/conversion/policy-level issue) in the Task-22 closure. No causal claim is made from these correlations.

## 5. Caveats

- Small per-archetype samples: Lava 2, Drill 3, GY 6, Siege 9, Royal Hogs 12; Wilson intervals are wide and overlap substantially. Do not rank archetypes as significant without more games.
- `r3_eval` rows have no `final_stats`; refusal/forced patterns cover climb only. `final_stats` are cumulative per live process and were diffed by PID/launch (b11 row 2 starts a new PID).
- One game (b5 Siege `…_0002`) dominates aggregate refusal/pending-timeout totals; archetype summaries should be read with it called out.
- Archetype is classified from the opponent deck via `classify_archetype`; "Other / Off-Meta" is a catch-all.
- OT = `ticks >= 3600` (raw frame flag never true).
- Analysis of already-recorded games only; no new live games, no training, no protected edits, no promotion.
