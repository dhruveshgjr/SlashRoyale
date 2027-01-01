# Live-pool evaluation — r3 base arm (300/300 games)

Eval-side only: no training, no live games, no gate.json change, no promotion.

## 1. Run metadata

- Checkpoint: `/Users/dhruveshgujar/Desktop/Slash_royale/artifacts/Everlight_blue_league_r3/best_blue.pt` (base arm only)
- Pool: `hog26.live_pool.build_live_specs(n=300, seed_base=60000)`; seeds 60000..60299; arms: base; workers=8.
- Wall time: **7589.0 s**; **25.3 s/game** (wall / completed new games); start_failures / errors: **0**; resumed rows skipped: **0**; completed: **300/300**.
- Bridge: `SyncedFirstLightBridge` (ours, gate_bias=0.50, ot_gate_bias=None, sample=False, anti_leak_ticks=40, bridge_defense_ticks=0, hero_coding=off, commit_sync=True) vs `FirstLightBridge` (V80_CKPT, opp_gate=0.50). `make_league4_env` client=16.635, command_delay_ticks=20, decision_ms=500.
- Workers benchmark (`--limit 2`, same 2 specs): workers=2 wall=112.0s s/game=56.0; workers=2 wall=101.0s s/game=50.5; workers=8 wall=103.0s s/game=51.5; selected **workers=8**.

## 2. Per-archetype coverage (sim vs live)

Wilson90 z=1.64485 for both arms; delta = sim WR − live WR (pp).

| Archetype | live n | live WR (+Wilson90) | sim n | sim WR (+Wilson90) | delta pp | CI90 overlap |
|---|---:|---|---:|---|---:|---|
| Bridge Spam / Pekka | 29 | 51.7 [37.0, 66.2] | 62 | 72.6 [62.5, 80.8] | +20.9 | yes |
| Golem | 15 | 60.0 [39.3, 77.7] | 32 | 81.2 [67.6, 90.0] | +21.2 | yes |
| Other / Off-Meta | 15 | 40.0 [22.3, 60.7] | 32 | 78.1 [64.2, 87.7] | +38.1 | **no** |
| Log Bait | 14 | 50.0 [29.9, 70.1] | 30 | 33.3 [21.1, 48.3] | -16.7 | yes |
| Royal Hogs | 12 | 33.3 [15.9, 56.9] | 26 | 50.0 [34.6, 65.4] | +16.7 | yes |
| Hog Cycle | 10 | 80.0 [54.1, 93.1] | 21 | 85.7 [69.1, 94.1] | +5.7 | yes |
| Siege (X-Bow/Mortar) | 9 | 44.4 [21.8, 69.7] | 19 | 68.4 [49.6, 82.7] | +24.0 | yes |
| Giant Beatdown | 8 | 50.0 [24.9, 75.1] | 17 | 52.9 [34.0, 71.0] | +2.9 | yes |
| Sparky | 7 | 28.6 [10.0, 59.1] | 15 | 40.0 [22.3, 60.7] | +11.4 | yes |
| Graveyard | 6 | 16.7 [3.8, 50.2] | 13 | 23.1 [9.6, 45.8] | +6.4 | yes |
| Elixir Golem | 4 | 25.0 [5.8, 64.4] | 9 | 88.9 [62.3, 97.5] | +63.9 | yes |
| Goblin Drill | 3 | 33.3 [7.8, 74.6] | 6 | 100.0 [68.9, 100.0] | +66.7 | yes |
| LumberLoon / Balloon | 3 | 66.7 [25.4, 92.2] | 6 | 66.7 [34.7, 88.3] | +0.0 | yes |
| Miner Control | 3 | 33.3 [7.8, 74.6] | 6 | 83.3 [49.8, 96.2] | +50.0 | yes |
| Lava Hound | 2 | 50.0 [12.1, 87.9] | 4 | 50.0 [18.2, 81.8] | +0.0 | yes |
| Royal Giant | 1 | 0.0 [0.0, 73.0] | 2 | 50.0 [12.1, 87.9] | +50.0 | yes |

## 3. Pooled, disaster stratum, overtime

- **Pooled WR**: sim 194/300 = **64.7%** [60.0, 69.1] vs live 66/141 = **46.8%** [40.0, 53.7]; delta +17.9 pp; CI90 overlap: no.
- **Live-defined disaster stratum** (Royal Hogs + Sparky + Elixir Golem + Goblin Drill + Graveyard + Lava Hound): live **10/34** = 29.4% [18.5, 43.4] (summed from loss_review_by_archetype.md §2: 4/12 + 2/7 + 1/4 + 1/3 + 1/6 + 1/2); sim **38/73** = 52.1% [42.5, 61.4]; delta +22.7 pp; CI90 overlap: yes.
- **Overtime share** (ticks >= 3600): sim **299/300** = 99.7% [98.5, 99.9] vs live **131/141** = 92.9% [88.5, 95.7]; delta +6.8 pp; CI90 overlap: no.

| Archetype | live OT n/n | live OT% + Wilson90 | sim OT n/n | sim OT% + Wilson90 | delta pp | CI90 overlap |
|---|---:|---|---:|---|---:|---|
| Bridge Spam / Pekka | 28/29 | 96.6 [85.9, 99.2] | 62/62 | 100.0 [95.8, 100.0] | +3.4 | yes |
| Golem | 13/15 | 86.7 [66.6, 95.5] | 31/32 | 96.9 [87.1, 99.3] | +10.2 | yes |
| Other / Off-Meta | 14/15 | 93.3 [74.9, 98.5] | 32/32 | 100.0 [92.2, 100.0] | +6.7 | yes |
| Log Bait | 12/14 | 85.7 [64.7, 95.2] | 30/30 | 100.0 [91.7, 100.0] | +14.3 | yes |
| Royal Hogs | 11/12 | 91.7 [69.9, 98.1] | 26/26 | 100.0 [90.6, 100.0] | +8.3 | yes |
| Hog Cycle | 8/10 | 80.0 [54.1, 93.1] | 21/21 | 100.0 [88.6, 100.0] | +20.0 | yes |
| Siege (X-Bow/Mortar) | 8/9 | 88.9 [62.3, 97.5] | 19/19 | 100.0 [87.5, 100.0] | +11.1 | yes |
| Giant Beatdown | 8/8 | 100.0 [74.7, 100.0] | 17/17 | 100.0 [86.3, 100.0] | +0.0 | yes |
| Sparky | 7/7 | 100.0 [72.1, 100.0] | 15/15 | 100.0 [84.7, 100.0] | +0.0 | yes |
| Graveyard | 6/6 | 100.0 [68.9, 100.0] | 13/13 | 100.0 [82.8, 100.0] | +0.0 | yes |
| Elixir Golem | 4/4 | 100.0 [59.7, 100.0] | 9/9 | 100.0 [76.9, 100.0] | +0.0 | yes |
| Goblin Drill | 3/3 | 100.0 [52.6, 100.0] | 6/6 | 100.0 [68.9, 100.0] | +0.0 | yes |
| LumberLoon / Balloon | 3/3 | 100.0 [52.6, 100.0] | 6/6 | 100.0 [68.9, 100.0] | +0.0 | yes |
| Miner Control | 3/3 | 100.0 [52.6, 100.0] | 6/6 | 100.0 [68.9, 100.0] | +0.0 | yes |
| Lava Hound | 2/2 | 100.0 [42.5, 100.0] | 4/4 | 100.0 [59.7, 100.0] | +0.0 | yes |
| Royal Giant | 1/1 | 100.0 [27.0, 100.0] | 2/2 | 100.0 [42.5, 100.0] | +0.0 | yes |

## 4. Spearman rank correlations (sim vs live)

| Subset | n archetypes | Spearman rho (WR) | Spearman rho (OT share) |
|---|---:|---:|---:|
| all 16 archetypes | 16 | +0.2285 | +0.3395 |
| live n >= 6 | 10 | +0.7416 | +0.2937 |
| 5 matched Task-22 gate by_style cells | 5 | +0.3000 | n/a |

Matched gate `by_style` cells: Bridge Spam / Pekka (`bs_pekka`), Goblin Drill (`drill`), Graveyard (`graveyard`), Lava Hound (`lava`), Siege (X-Bow/Mortar) (`siege`).

## 5. Errors

None (0 errors / 0 start failures).
