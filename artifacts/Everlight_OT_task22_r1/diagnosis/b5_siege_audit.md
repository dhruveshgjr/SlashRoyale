# b5 Siege Pathology Audit — Post-Closure (Read-Only)

Generated 2026-12-26 · **read-only**: decode of existing recordings + source inspection only; no training, no live games, no protected edits, no promotion, `gate.json` untouched. **No causal WR claim** is made: this audit characterizes a recording/cascade mechanism, not its effect on win rate.

## 1. Verdict

**ONE-OFF client/frame-state freeze with downstream refusal cascade — NOT a reproducible placement/commit cascade.**

- Across all 9 recorded Siege games (8 climb + 1 r3_eval) and all 141 r3 live games / 65,567 decoded frames, `task20E_climb_b5 / M20261225T014445_61697_0002` is the **only** game with `stale` / `replaced by a newer play` play failures, `refusal_slot_blocked`, `refusal_commit_missed`, or a sustained frozen hand/elixir.
- All 6 climb batches containing Siege games used an identical `run_config.json` (r3 checkpoint, `gate_bias 0.5`, `anti_leak_ticks 40`, `bridge_defense_ticks 0`, `counter_efficiency false`, `fl_commit_sync true`, `SyncedFirstLightBridge`, `fl_ot_gate_bias null`, `fl_sample false`); 8/8 other Siege games under that config show normal hand/elixir progression and 0–1 failures.
- The cascade is a **downstream consequence of a stalled live client/observation state** (our hand frozen from tick 1871 and elixir pinned at 10,000 from tick 2369 while the match clock kept running), not a deterministic policy placement loop. The underlying stall could in principle recur if the same live-client state recurs, but **no second occurrence exists in the recorded corpus**.

## 2. Target game (decoded facts)

`artifacts/matches/task20E_climb_b5/matches/M20261225T014445_61697_0002.jsonl`; index record: `started_utc 2026-12-25T01:44:45Z`, `ended_utc 01:49:50Z` (305 s), `ticks 6121`, `frames 455`, `plays 123`, `crowns [0, 1]` (loss), `our_team 0`, archetype `Siege (X-Bow/Mortar)` (opponent hand/deck: `Fireball`, `MovingCannon`, `BarbLog`, `Mortar`, `IceWizard`, `GoblinGang`). Our deck: `Cannon`, `IceGolemite`, `Skeletons`, `Fireball`, `HogRider`, `Musketeer`, `IceSpirits`, `Log`. Min opponent princess HP **2578** (never reached <1000).

Bridge `final_stats` (cumulative process counter; the process's first game accounts for play IDs 1–39, so this game's IDs are 40–162): `plays 162`, `acts 761`, `episodes_started 2`, `launches 1`, `commit_forced 30 = anti_leak_forced 30`, `pending_timeouts 54`, `refusal_commit_missed 85`, `refused_rollback 53`, `refusal_cooldown_armed 53`, `refusal_slot_blocked 90`, `refused:IceSpirits 25`, `refused:HogRider 25`, `refused:Musketeer 3`.

Recorded `play_result`s: **123 total — 38 ok, 85 failed** (IDs 40–56 and 142–162 ok; **every play in IDs 57–141 failed**). Failure reasons: `stale` **64**, `replaced by a newer play` **21**; by card: HogRider 40, IceSpirits 33, Musketeer 11, Log 1. `refusal_commit_missed` **85 = 85 failed play_results** (exact 1:1).

## 3. Timeline of the freeze and cascade

| Phase | Ticks | Observation |
|---|---|---|
| A — normal | 0–1871 | Hand cycles normally (16 changes through tick 1871); our right princess takes damage to 2494 by tick 1740; 39 plays made (IDs 1–39 prior game + 40–56 this game). |
| Freeze onset | 1871–2529 | Our hand last changes at **tick 1871** → `['Log','Musketeer','IceSpirits','HogRider']` with `cycle=['Cannon','IceGolemite','Skeletons']`, `next=Fireball` — unchanged for the remaining **4250 ticks / 259 consecutive frames**. Our elixir last changes at **tick 2369** → pinned at **10,000** for **3752 ticks / 224 consecutive frames**. Opponent hand last changes tick 2289; opponent elixir pinned at 10,000 from tick 2529. Frame gap median rises from 10 to 20 ticks (max 61). |
| B — refusal cascade | 2389–5108 | **85 consecutive failed plays** (IDs 57–141), all targeting the frozen hand at 10.0 elixir (`hand_slot` 3 HogRider, 2 IceSpirits, 1 Musketeer, 0 Log; coordinates repeat at `(16500,14500)` / `(14500,14500)`). 64 `stale`, 21 `replaced by a newer play`. Bridge rolls back 53 pending plays, arms 53 slot cooldowns, records 90 slot blocks, times out 54 pending plays, forces 30 anti-leak ACTs, and misses 85 commit reconciliations. Our right princess HP drops 4108 → 592 near tick 3019 while both hands/elixir remain frozen. |
| C — client accepts again | 5132–5981 | **21 consecutive plays succeed** (IDs 142–162) with the same frozen hand and 10.0 elixir (alternating HogRider / IceSpirits / Musketeer), yet frame hand/elixir never update. Battle ends at tick 6121: our towers `[6440, 1902, 0]`, opponent `[6440, 2578, 3832]`, 0–1 crowns loss. |

Note `episodes_started = 2` with `launches = 1` — one in-process episode restart occurred; recorded here as context, **not** proven as the cause of the stall.

## 4. Mechanism from read-only source inspection

- `stale`, `replaced by a newer play`, and `the client's submit refused it` are **client-side** `play_result` reasons (the strings do not exist in Python sources); `hog26/play_live.py:323-337` forwards `ok=False` to `bridge.sent(ok, play_obj)` and `match_recorder.confirm_play(pid, ok, reason)`.
- `hog26/firstlight_bridge.py:1640-1662` (`sent` / rollback path): on `ok=False` removes the pending play, increments `refused_rollback` and `refused:<card>`, and arms `REFUSAL_SLOT_COOLDOWN_TICKS = 30` (`:111`) on that hand slot.
- `hog26/firstlight_bridge.py:2594-2608`: per-slot refusal backoff masks recently refused slots (`refusal_slot_blocked`), with an explicit comment: *"a card slot the phone just refused stays masked for 30 ticks instead of being re-emitted on every 10-tick decision while the hand is frozen"* (Game-12 retry storm guard).
- `hog26/firstlight_bridge.py:112-113, 2385-2401`: unconfirmed pending plays time out at `PENDING_TIMEOUT_TICKS = 70` / confirmed at `100` (`pending_timeouts`), while `AntiLeakGuard` forces the model's own ACT during WAIT (`commit_forced = anti_leak_forced = 30`).
- `hog26/synced_firstlight_bridge.py:199-210`: `refusal_commit_missed` increments when the refused act's serial is no longer the server's last batch — explaining the exact 85 = 85 failed plays correspondence.

So the observed loop is: frozen client hand/elixir → client rejects play intents as stale/replaced → bridge rolls back pending, masks slots for 30 ticks, times out pending entries, forces anti-leak ACTs → deterministic policy keeps selecting from the frozen hand → repeated rejections until the client accepts again at tick 5132. **No placement/card-selection defect is required to explain it**, and no causal WR effect is asserted.

## 5. Nearest Siege games (all other Siege games, decoded)

All 8 other Siege games show elixir changing nearly every frame and normal hand cycling; none has a `stale` / `replaced` cascade. Nearest by duration and stats are b10 `…_0008` (6160 ticks), b4 `…_0005` (5880), b11 `…_0006` (5471), b11 `…_0001` (4912), b1 `…_0006` (4231), b10 `…_0004` (3880, only other Siege with a refusal event — 1 isolated `the client's submit refused it` + 1 `refused_rollback`).

| Session / game | Outcome | Ticks | Frames | Median / max frame gap | Hand changes | Elixir changes | Failures | Max same-hand frame run | Max 10k-elixir frame run | Notable stats | Min opp HP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **b5 `…_0002` (target)** | **loss 0–1** | **6121** | **455** | **10 / 61** | **16** | **231** | **85 (64 stale, 21 replaced)** | **259** | **224** | rollback 53, slot_blocked 90, commit_missed 85, pending_to 54, forced 30 | 2578 |
| b10 `…_0008` | loss 0–1 | 6160 | 668 | 10 / 16 | 77 | 648 | 0 | 32 | 2 | none | 149 |
| b4 `…_0005` | win 1–0 | 5880 | 641 | 10 / 15 | 76 | 638 | 0 | 26 | 2 | none | 0 |
| b11 `…_0006` | win 1–0 | 5471 | 593 | 10 / 20 | 64 | 589 | 0 | 39 | 3 | commit_forced 1 | 0 |
| b11 `…_0001` | loss 0–1 | 4912 | 533 | 10 / 17 | 59 | 532 | 0 | 43 | 1 | hand_substituted 1 | 1378 |
| b1 `…_0006` | loss 0–1 | 4231 | 465 | 10 / 16 | 44 | 464 | 0 | 51 | 1 | none | 959 |
| b10 `…_0004` | loss 0–1 | 3880 | 420 | 10 / 16 | 42 | 416 | 1 (client submit refused) | 30 | 3 | refused_rollback 1, hand_substituted 2 | 1147 |
| r3_eval live30 `…_0014` | win 1–0 | 3660 | 401 | 10 / 17 | 35 | 397 | 0 | 32 | 3 | no stats | 0 |
| b8 `…_0007` | win 1–0 | 2730 | 309 | 10 / 17 | 24 | 307 | 0 | 56 | 2 | none | 0 |

In non-target Siege games, `elixir changes ≈ frames − 1` (normal per-frame regeneration) and `hand changes` scale with plays; in the target, elixir changes in only 231/454 frame intervals and hand in 16/454.

## 6. Corpus-wide uniqueness check (141 games / 65,567 frames)

- **Only** game with `stale` / `replaced by a newer play` failures: b5 `…_0002` (85). All other 15 games with any failed `play_result` have exactly **1** `the client's submit refused it` each (5 r3_eval + 10 climb), with no follow-on cascade.
- **Only** game with `refusal_slot_blocked` (90) or `refusal_commit_missed` (85); 10 other climb games have exactly 1 `refused_rollback` each.
- Longest same-hand frame run: **259** (next highest across all 141 games = 62, b9 `…_0006` Golem; typical 26–57). Longest 10k-elixir frame run: **224** (next highest = 17). Longest frame gap within Siege: **61** (others ≤ 20).

## 7. Limitations & standing constraints

- Recordings alone cannot distinguish app-side stall, ADB/game-link stall, or recorder decode stall as the root of the frozen hand/elixir; no replay or live re-run was performed (read-only).
- No causal WR claim: this audit does not estimate how many wins/losses the cascade caused, and does not attribute Siege or OT win rate to it.
- No protected edits, no harness change, no promotion; any guardrail for repeated stale submissions would require owner-approved code work outside this audit.
