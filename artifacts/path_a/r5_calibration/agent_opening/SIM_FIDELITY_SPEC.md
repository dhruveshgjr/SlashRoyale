# Sim Fidelity Audit & Pre-Registered 40-Game `--hero-coding` Smoke Spec

**Scope:** Read-only code audit of `hog26/live_pool_eval.py`, `hog26/firstlight_bridge.py`, `hog26/live_pool.py`, and directly imported helpers (`firstlight_bridge_v2.py`, `hero_coding_v2.py`, `synced_firstlight_bridge.py`, `accurate_gym_v2.py`, `accurate_gym.py`, `league4_sim.py`, `fl_tournament.py`, `match_clock.py`, `hero_evo_shadow.py`, `play_live.py`, `build_live_loss_pool.py`, `track_live_batch.py`, `royalegym/obs.py`, `royalegym/protocol.py`).

**Constraints honored:** Zero GPU/MPS usage, zero training, zero simulator evals, zero live games, zero edits to `hog26/`, `refs/`, `pyproject.toml`, or any `.pt` checkpoint. Smoke commands below are **NOT executed** and must wait until MPS/compute is free.

---

## Executive Summary — Fidelity Gaps Ranked by Likely Impact on the 3 Target Live Metrics

Live calibration targets (`artifacts/path_a/r5_calibration/LIVE_TRACKER.md:36-46`, `track_live_batch.py:21-27`):
- **Target 1 (`tie_0_0_at_3600`):** ~**52.0%** of games tied 0–0 at tick 3600 (`arm1`: 78/150 = 52.00%; `r3`: 70/141 = 49.65%)
- **Target 2 (`never_reached_lt1000_loss_share`):** ~**61.6%** of losses never reach enemy princess `<1000` HP (`arm1`: 45/73 = 61.64%; `r3`: 38/75 = 50.67%)
- **Target 3 (`ot_share`):** ~**83.3%** of games reach OT (`ticks >= 3600`) (`arm1`: 125/150 = 83.33%; `r3`: 131/141 = 92.91%)

| Rank | Fidelity Gap | Affected Target(s) | Summary & Code Anchor |
|---:|---|---|---|
| **1 (Critical / Measurement Bug)** | **`tie_at_3600` measures the wrong thing in sim** | Target 1 (52%) | Live `tie_at_3600` = `crowns == [0, 0]` on last frame with `tick < 3600` (`track_live_batch.py:25-26`). Sim `tie_at_3600` = `ticks == 3600` (`hog26/live_pool_eval.py:217, 293-296`), and `rows.jsonl` does **not** record crowns at tick 3600 (`live_pool_eval.py:101-118`). Sim **cannot directly measure** Target 1 without logging crowns at tick 3600. |
| **2 (High)** | **Opponent policy & deck-form realism** | Targets 1, 2, 3 | `pool.json` (`live_pool.py:595-597`) has zero opponent Evo/Hero forms (`evolved=(), heroes=()`) and passive `v80@0.50` (`SIM_FIDELITY_BLOCKER.md:12-16`: 0/300 reg wins, 99.7% OT share vs 92.9% live). `pool_live_losses.json` improves this (`red_uc_bc@0.80` + observed Evo/Hero), **but** has **28 specs** (7 unique losses × 2 weight × 2 mirrored seats) with **2 heroes** (violating CR's 1-hero cap) from substring matching in `build_live_loss_pool.py:60-66, 82-84`. |
| **3 (High)** | **2× slower decision cadence in `live_pool_eval.py`** | Targets 1, 2, 3 | Live polls `op: "act"` every `DECISION_TICKS = 5` ticks (**250 ms** at 50 ms/tick; `firstlight_bridge.py:97, 1591, 3652`). `live_pool_eval.py:135, 183-209` runs `decision_ms = 500` (**10 ticks/step**). Since `10 > 5`, every env step acts, `op: "observe"` never runs between acts (`firstlight_bridge.py:3638-3646`), and `anti_leak_guard` samples every 10th tick instead of every tick. |
| **4 (High)** | **Half deploy delay in default `--gym stock` (20 vs 40 ticks)** | Targets 2, 3 | Live median hand-change lag is **40 ticks** (p99=41; `firstlight_bridge.py:111-112`). `live_pool_eval.py:844` defaults to `--gym stock` → `command_delay_ticks = 20` (`live_pool_eval.py:147-150`). Only `--gym accurate` matches the 40-tick delay (`38` shadow + `2` engine; `accurate_gym_v2.py:156-168`, `calibration.json:3-5`). |
| **5 (Medium)** | **Zero refusals / commit cascades in sim** | Targets 2, 3 | Sim always calls `me.sent(True, p_me)` / `opp.sent(True, p_opp)` (`live_pool_eval.py:199-202`). Refusal cooldown (`REFUSAL_SLOT_COOLDOWN_TICKS = 30`, `firstlight_bridge.py:121, 1966-1971`) and `commit_refused` / `refusal_commit_missed` (`synced_firstlight_bridge.py:239-256`) are structurally `0` in sim. |
| **6 (Medium)** | **`--hero-coding off` hides own Hero bit/hand code & leaves `snowstorm=off`** | Targets 1, 2, 3 | Live runs `--fl-hero-coding off` (`LEAGUE5_AB_SPEC.md:62`). Toggling `--hero-coding on` switches to `SyncedFirstLightBridgeV2` (`live_pool_eval.py:153-163`), setting `bit 2` + `form_code=2` for equipped `IceGolemite`. With `--snowstorm off`, Hero Ice Golem's Snowstorm ability is **still disabled** (`firstlight_bridge_v2.py:242-243`). |
| **7 (Low)** | **Opponent bridge unsynced & `hero_coding="off"`** | Targets 1, 2 | `opp` uses plain `FirstLightBridge` (unsynced, `hero_coding="off"`, `enable_hero_abilities=False`; `live_pool_eval.py:174-179`), while `me` uses `SyncedFirstLightBridge` (or `V2`). |
| **8 (Low / Ruled Out)** | **OT tick boundary & elixir multiplier breakpoints** | — | Both sim and live use 3600 (180 s reg) / 4800 (3× start) / 6000 (tiebreak), and `28000/9300 ≈ 3.0108×` (`firstlight_bridge.py:3383`, `royalegym/protocol.py:2224-2228`). Not a root cause of OT-share mismatch. |

---

## 1. `--hero-coding on` vs `--hero-coding off`

### CLI parsing & default
- `hog26/live_pool_eval.py:846`: `ap.add_argument("--hero-coding", choices=("off", "on"), default="off")`
- `hog26/live_pool_eval.py:847`: `ap.add_argument("--snowstorm", choices=("off", "on"), default="off")`
- `hog26/live_pool_eval.py:84`: `_build_task` hardcodes `"hero_coding": "off"` and `"enable_hero_abilities": False`, later overridden in `run()` at `live_pool_eval.py:756-760` from `args.hero_coding` and `args.snowstorm`.
- Live climb default: `--fl-hero-coding off`, `--fl-bridge-v2` off, `--hero-abilities` off (`artifacts/path_a/r5_calibration/LEAGUE5_AB_SPEC.md:62, 70`, `hog26/play_live.py:490-496`).

### Bridge class & constructor routing
- When `hero_coding == "off"` and `snowstorm == "off"` (`hog26/live_pool_eval.py:165-173`):
  - Uses `SyncedFirstLightBridge` (`hog26/synced_firstlight_bridge.py:84`) with `hero_coding="off"`, `enable_hero_abilities=False`, `synced=True`.
- When `hero_coding == "on"` or `snowstorm == "on"` (`hog26/live_pool_eval.py:153-163`):
  - Switches entirely to `SyncedFirstLightBridgeV2` (`hog26/firstlight_bridge_v2.py:500`) with `stage3_hero_coding=hero_coding`, `snowstorm=snowstorm`, `synced=True`.
  - **Parent suppression:** `SyncedFirstLightBridgeV2.__init__` forces `kwargs["hero_coding"] = "off"` and `kwargs["enable_hero_abilities"] = False` before calling `super().__init__` (`firstlight_bridge_v2.py:514-516`) so the buggy legacy `hero_coding="on"` path in `firstlight_bridge.py` **never executes**. (Those legacy bugs were: (1) tagging both `Musketeer` and `IceGolemite` as heroes → V4 role-count overflow >3 roles; (2) hardcoding Musketeer's 3.0 elixir / 22 s cooldown; (3) passing raw tick instead of elapsed ticks; `firstlight_bridge_v2.py:6-27`, `hero_coding_v2.py:13-25`.)
- **Opponent bridge unchanged:** `opp` always uses plain `FirstLightBridge` (unsynced, `hero_coding="off"`, `enable_hero_abilities=False`; `live_pool_eval.py:174-179`).

### Observation / state encoding differences (`--snowstorm off`)
| Field | `--hero-coding off` (`SyncedFirstLightBridge`) | `--hero-coding on` (`SyncedFirstLightBridgeV2`) |
|---|---|---|
| **Own deck role tags** (`tags.deck{0,1}_form_availability`) | `bit 2` (hero) **never set** (`heroes: set[str] = set()`, `firstlight_bridge.py:2255-2263`). `bit 1` (evo) set for equipped Evos (max 2; default `{"Cannon", "Skeletons"}`, `firstlight_bridge.py:2221, 2236`). | `bit 2` set **only** for `self.stage3_equipped_hero` (default `("IceGolemite",)`, `firstlight_bridge_v2.py:92, 163-166`) and only when `is_own` is True. `validate_role_contract` enforces `evo<=2, hero<=1, total<=3` (`hero_coding_v2.py:150-160`). |
| **Opp deck role tags** | No hero bits; Evo bits only if `player.evo` is populated or inferred after `_reconcile_opp_deck` (`firstlight_bridge.py:3449-3458`). | Same for opponent (`is_own` is False, so `hero_names = ()`; `firstlight_bridge_v2.py:163-166`). |
| **Own hand form codes** (`hand_runtime_by_slot[s].form_code`) | `0` = base, `1` = evo-ready (`player.evo` if non-empty, else `played >= 2 and played % 3 == 2`; `firstlight_bridge.py:2282-2311`). **Never emits `2`.** | `2` = `IceGolemite` (equipped hero); `1` = evo-ready (uses `_frame_evo_next_map` checking `row[2] == 1` when engine populates `player.evo`, else cycle math `count % (req + 1) == req`); `0` = base (`firstlight_bridge_v2.py:182-235`, `hero_coding_v2.py:204-258`). |
| **Ability runtime state / `activate_ability`** | Disabled (`enable_hero_abilities=False`). | **Still disabled when `--snowstorm off`!** `HeroCodingV2Mixin._build_observation` returns `obs` early at `firstlight_bridge_v2.py:242-243`. |
| **Proof counters** | None. | Tracks `Stage3ProofCounters` (`firstlight_bridge_v2.py:471-487`), though `live_pool_eval.py` does **not** serialize them to `rows.jsonl` (`live_pool_eval.py:101-118`). |
| **Legacy `hero_coding="on"` path** | Not reachable in `live_pool_eval.py` because `V2` suppresses parent flag. | Same — only V2's clean contract runs. |

> **Resume hazard (`hog26/live_pool_eval.py:750-753`):** `done_keys = {(str(r.get("arm")), int(r["seed"])) for r in existing if not r.get("error")}`. `hero_coding` is **not** part of the key. Never pass the same `--out` directory to both `--hero-coding off` and `--hero-coding on` with `--resume`.

---

## 2. Evo / Hero Form Reconstruction (Sim vs Live)

1. **Deck normalization & engine construction (`league4_sim.py:194-255`):**
   - `build_seat_forms(cards, evolved, heroes)` encodes `0=normal, 1=Evo, 2=Hero` (`heroes` override `evolved`). It checks that special cards exist in `cards`, **but does NOT enforce CR's max-2-Evo / max-1-Hero / max-3-role caps**.
   - **Data bug found in `pool_live_losses.json`:** **28 of 300 specs** (7 unique source losses × 2 weight × 2 mirrored seats) list **2 heroes** in `heroes`:
     - `M20261228T203643_94595_0007`: `heroes=['DarkPrince', 'IceWizard']`, `evolved=['RoyalHogs']`
     - `M20261228T210942_95903_0005`: `heroes=['IceWizard', 'Tombstone']`, `evolved=['BabyDragon']`
     - `M20261228T212718_95903_0009`: `heroes=['IceWizard', 'Tombstone']`, `evolved=['Knight']`
     - `M20261229T002809_5807_0002`: `heroes=['MegaMinion', 'Tombstone']`, `evolved=[]`
     - `M20261229T011739_6960_0006`: `heroes=['IceWizard', 'Tombstone']`, `evolved=['BabyDragon']`
     - `M20261229T031555_11266_0006`: `heroes=['Bowler', 'MiniPekka']`, `evolved=['ElectroGiant']`
     - `M20261229T032718_11266_0009`: `heroes=['Bowler', 'ElectroWizard']`, `evolved=[]`
   - Cause: `artifacts/path_a/r5_calibration/build_live_loss_pool.py:60-66, 82-84` maps `index.jsonl["forms_seen"][opp]["heroes"]` using fuzzy substring matching (`clean == c or clean.startswith(c) or c.startswith(clean)`) with no cap to 1 hero. (`eval_live_losses/rows.jsonl` has `0` errors across 559 rows, indicating `royalesim` accepts 2 heroes on red while `FirstLightBridge` ignores hero bits for `opp`.)
   - `pool.json` (`live_pool.py:595-597`) has **no** opponent Evo/Hero forms at all (`evolved=(), heroes=()`). `pool_v2.json` has `278/300` Evo and `252/300` Hero entries; `pool_live_losses.json` has `270/300` Evo and `236/300` Hero entries.
2. **Frame population (sim vs live):**
   - **Sim (`hog26/fl_tournament.py:48-76`):** `state_to_frame` emits `evo_rows` from `p.evo` and `hero_ids` (card names) from `p.forms == 2`. Unit `extra` sets `{"card_id": gid, "shield": ...}` and **never sets `status_flags`**, so `firstlight_bridge_v2.py:62-75` (`_is_hero_form_unit`) depends on `detect_form_kind(unit.name).is_hero` (regex `Hero(_|$)`; `hero_evo_shadow.py:30`).
   - **Live (Null's Royale 16.635):** Reports `evo=[[], []]`, `heroes=[]`, and omits `status_flags` (`status_bits == None`; `firstlight_bridge.py:60-63, 276-277`, `hero_evo_shadow.py:12-18`).
3. **Cycle-counter & fallback logic:**
   - **Own Evos live:** Because `player.evo` is empty, both `SyncedFirstLightBridge` and `V2` fall back to `_own_play_counts`: after `cycle_required=2` basic plays, play `3, 6, 9, ...` (`played >= 2 and played % 3 == 2`) encodes as `form_code=1` (`firstlight_bridge.py:2308-2309`, `hero_coding_v2.py:216-229`).
   - **Own Evos sim:** When `p.evo` is populated, `V2._frame_evo_next_map` (`firstlight_bridge_v2.py:182-206`) trusts engine truth `row[2] == 1`; `SyncedFirstLightBridge` (`off`) calls `royaleviser.model.hand_evolved(player)[idx]` (`firstlight_bridge.py:2290-2294`).
   - **Opponent Evos:** `firstlight_bridge.py:3449-3458` infers equipped opponent Evos only during `_reconcile_opp_deck` (after `_opp_play_counts >= 2`, capped at 2). Entity-level Evo is latched per-uid on plays `3, 6, 9, ...` if the card is in `_equipped_evo_by_team[opp]` (`firstlight_bridge.py:3108-3123`).
   - **Unit form aliasing:** Unknown/16.635 subforms fall back through `FORM_ALIASES`, `CARD_ALIASES`, and `_variant_stems` (`firstlight_bridge.py:173-348`). Visual dummy props (`*_visual_dummy`) are dropped (`firstlight_bridge.py:268-274`).
4. **Tower & unit level scaling:**
   - Live is Level-16-era (`firstlight_bridge.py:60-61`). Both bridges rescale tower HP to L11 (`4824 / 3052 / 3052`; `firstlight_bridge.py:459, 2349-2354`) and unit HP via `l11_hp_table()` or `HP_L11_OVER_L16 = 256/409` (`firstlight_bridge.py:461, 2110-2122`).
   - In `live_pool_eval.py`, `--gym stock` (default, line 844) uses `make_league4_env` with default tower levels (L11), whereas `--gym accurate` uses `accurate_gym_v2` → `accurate_gym.py:22-24` (`tower_levels=[16, 16]`, max HP `7728 / 4858 / 4858`).

---

## 3. Overtime & Tiebreaker Mechanics (Sim vs Live)

| Mechanism | Sim (`live_pool_eval.py` + `royalesim`) | Live (`play_live.py` + `track_live_batch.py`) | Match? |
|---|---|---|---|
| **Tick rate** | `50 ms/tick` (20 Hz) (`match_clock.py:25`, `fl_tournament.py:98`) | `50 ms/tick` (20 Hz) | Yes |
| **Regulation end** | `tick 3600` (180 s) (`royalegym/obs.py:1563-1567`) | `tick 3600` (`match_clock.py:26`, `track_live_batch.py:49`) | Yes |
| **Overtime length / tiebreak** | `2400` ticks (120 s) → tiebreak at `tick 6000` (`match_clock.py:27`); loop cap `max_steps = ceil(315_000 / decision_ms)` = 630 steps = 6300 ticks (`live_pool_eval.py:136`) | Tiebreak at `tick 6000` (`firstlight_bridge.py:2871, 3381`) | Yes |
| **Elixir multiplier** | `1×` `<2400`, `2×` `2400..4799`, `3×` (`MANA_REGEN_MS_OVERTIME=9300`, truncated integer `gain_3x`) `>=4800` (`royalegym/protocol.py:2224-2228, 2313-2319`) | Bridge sends `1.0 if tick < 2400 else (2.0 if tick < 4800 else 28000.0/9300.0)` (`firstlight_bridge.py:3383`) | Match (note `match_clock.py:17-20`: bridge CSV not separately diffed) |
| **Phase flag** | `state.overtime` populated by engine | Live `frame.overtime` is **never set**; bridge derives phase via `MatchPhaseTracker` (`firstlight_bridge.py:2860-2872`, `match_clock.py:55-94`) | Yes (workaround active) |
| **Regulation-end play suppression** | `_regulation_decided` suppresses plays when `tick >= 3600` and `crowns[0] != crowns[1]` (`firstlight_bridge.py:3499-3513`) | Same — live flips `game_over` ~11 ticks late | Yes |
| **`elixir_regen_scale`** | `stock`: `1.0`. `accurate_gym_v2`: defaults to `1.0` (avoiding `calibration.json`'s `0.99` net-delta cap `6000 + 4000*0.99 = 9960 < 10000`; `accurate_gym_v2.py:19-25, 110-127, 360-362`). | Actual live server regen | Close |
| **`overtime` definition** | `ticks >= 3600`; also `overtime_strict = ticks > 3600` (`live_pool_eval.py:215-216`) | `ticks >= 3600` (`track_live_batch.py:22, 49`) | Yes |
| **`tie_at_3600` definition** | **`ticks == 3600`** (`live_pool_eval.py:217, 293-296`) — game terminated on boundary! | **Last frame with `tick < 3600` has `crowns == [0, 0]`** (`track_live_batch.py:25-26`) | **NO (BUG / GAP)** |

**Why OT share is inflated in sim:** As established in `artifacts/live_pool_eval_r3/SIM_FIDELITY_BLOCKER.md:14-16`, the 3600-tick boundary itself matches live. Excess OT share (`99.7%` vs `92.9%` on `pool.json` + `v80@0.50`) comes from opponent passivity in regulation (`0/300` regulation wins vs `9/141` live) and missing refusal/Evo-Hero dynamics.

---

## 4. Decision Cadence, Latency & Observation Timing (Sim vs Live)

| Parameter | Sim (`live_pool_eval.py`) | Live (`play_live.py` + `firstlight_bridge.py`) | Gap |
|---|---|---|---|
| **First decision tick** | `FIRST_DECISION_TICK = 90` (4.5 s; `firstlight_bridge.py:96, 1889`) | `90` (4.5 s) | None |
| **Decision interval (`op: "act"`)** | `decision_ms = 500` (**10 ticks** per `env.step`; `live_pool_eval.py:135, 183-209`, both `pool_live_losses.json` and `pool_v2.json` set `decision_ms: 500`) | `DECISION_TICKS = 5` (**250 ms**; `firstlight_bridge.py:97, 1591, 3652`). *Note: `play_live.py:237` contains a stale print label `"(500 ms interval)"`.* | **Sim acts 2× slower than live** |
| **Intermediate `op: "observe"` calls** | **0** between acts (since `10 > DECISION_TICKS=5`, `tick >= self._next_act_tick` every step; `firstlight_bridge.py:3638-3652`) | Called every 5 ticks when polling slower, and frames arrive every 1 tick (50 ms) | **State/guard polling 10× coarser** |
| **`anti_leak_ticks` guard sampling** | `40` ticks (2.0 s), **sampled only every 10 ticks** (`live_pool_eval.py:82, 183-209`) | `40` ticks (2.0 s), observed every 50 ms frame (`firstlight_bridge.py:3571-3578`) | Coarser edge detection in sim |
| **`bridge_defense_ticks`** | `0` (off; `live_pool_eval.py:83`) | `0` (off; `LEAGUE5_AB_SPEC.md:59`) | Match |
| **Deploy / command delay** | `--gym stock` (default): `command_delay_ticks = 20` (`live_pool_eval.py:147-150`). `--gym accurate`: `deploy_delay_ticks = 40` (`38` shadow queue + `2` engine; `accurate_gym_v2.py:156-168`, `calibration.json:3-5`). | Median hand-change lag **40 ticks**, p99 **41 ticks** (`firstlight_bridge.py:111-112`). Pending timeout: `70` ticks unconfirmed / `100` confirmed (`firstlight_bridge.py:116-117`). | **`stock` is 2× too fast** (use `--gym accurate`) |
| **Play refusals / rollbacks** | **0** (`sent(True, p)` hardcoded; `live_pool_eval.py:199-202`) | Real refusals trigger rollback + `REFUSAL_SLOT_COOLDOWN_TICKS = 30` (`firstlight_bridge.py:121, 1966-1971`) + `commit_refused` (`synced_firstlight_bridge.py:239-256`) | **Not modeled in sim** |
| **Action masking** | `stock`: engine mask. `accurate`: `accurate_gym_v2.py:249-254` provides `check_relaxed_action`, but `live_pool_eval.py` calls `_enc_local` directly (not relaxed mask). | Placement mask via `royalesim` `TileActionParser` without live judge (`firstlight_bridge.py:1717-1729`) | Minor difference |
| **`min_opp_tower_hp` sampling** | Min of `princess[1], princess[2]` every 10 ticks (`live_pool_eval.py:183-190`) | Min of `players[opp].tower_hp[1:]` every frame (`track_live_batch.py:23-24`) | Negligible (tower HP monotonic) |

---

## 5. Pre-Registered 40-Game Paired Smoke Spec (`--hero-coding off` vs `on`)

> **DO NOT RUN YET** during the CPU-only lane (another process is using MPS). Verify MPS/GPU and CPU load are free before launching.

### Design & Verified Inputs
- **Checkpoint:** `artifacts/Everlight_blue_league_r3/best_blue.pt` (exists, 97 MB; sha256 `55a2c60f60ca3b426331beadf015d674eb1f2cd48012d11c92ab402aaccd3e30` per `LEAGUE5_AB_SPEC.md:14`).
- **Pool file:** `artifacts/path_a/r5_calibration/pool_live_losses.json` (300 specs, seeds `60000..60299`, opponent `red_uc_bc@0.80`, observed live-loss decks + Evo/Hero forms).
   - *Note:* `agent_opening/pool_v2_live_losses.json` is built by sibling Task 3 (extending `build_live_loss_pool.py` to include both arm1 and r3 losses; note it inherits the same uncapped 2-hero issue on 22/300 specs / 9 unique losses). Commands below target the already-existing audited `pool_live_losses.json`; swapping `--pool` to `artifacts/path_a/r5_calibration/agent_opening/pool_v2_live_losses.json` uses the same `--n 300 --seed-base 60000 --limit 40` contract.
  - *First-40 slice (`--limit 40`, seeds `60000..60039`):* exact seat balance (`20` seat 0, `20` seat 1), **11 unique `source_loss_id`s**, `36/40` specs from `source_reached_lt1000=False` losses (because `build_live_loss_pool.py:100-115` weights never-reached losses 2× and mirrors seats). Effective independent deck count is therefore ~11, not 40.
- **Exact `--n` / `--limit` gotcha (`hog26/live_pool_eval.py:730-744`):** When `--pool` is given, `run()` asserts `[s["seed"] for s in specs] == [seed_base + i for i in range(n)]` **before** applying `--limit`. Passing `--n 40` with a 300-spec pool raises `ValueError`. You **must** pass `--n 300 --seed-base 60000 --limit 40`.
- **Pairing:** Identical seeds (`60000..60039`), identical seats, identical decks/Evo/Hero, identical opponent (`red_uc_bc@0.80`), differing **only** in `--hero-coding off` vs `--hero-coding on`.
- **Separate output dirs (mandatory due to `done_keys` excluding `hero_coding`, `live_pool_eval.py:750-753`):**
  - `artifacts/path_a/r5_calibration/smoke_hero_coding/off`
  - `artifacts/path_a/r5_calibration/smoke_hero_coding/on`
  - *(Do **not** write into existing `artifacts/path_a/r5_calibration/eval_live_losses/`.)*

### Exact Runnable Shell Commands (VERIFIED AGAINST `hog26/live_pool_eval.py:833-854`)

```bash
# DO NOT RUN YET during the CPU-only lane (another process uses MPS).
cd /Users/dhruveshgujar/Desktop/Slash_royale

# Arm A: --hero-coding off (SyncedFirstLightBridge, live parity)
.venv/bin/python -m hog26.live_pool_eval \
  --ckpt artifacts/Everlight_blue_league_r3/best_blue.pt \
  --pool artifacts/path_a/r5_calibration/pool_live_losses.json \
  --n 300 --seed-base 60000 --limit 40 \
  --gym stock \
  --hero-coding off --snowstorm off \
  --workers 4 \
  --out artifacts/path_a/r5_calibration/smoke_hero_coding/off

# Arm B: --hero-coding on (SyncedFirstLightBridgeV2, hero tags/hand code=2, Snowstorm still off)
.venv/bin/python -m hog26.live_pool_eval \
  --ckpt artifacts/Everlight_blue_league_r3/best_blue.pt \
  --pool artifacts/path_a/r5_calibration/pool_live_losses.json \
  --n 300 --seed-base 60000 --limit 40 \
  --gym stock \
  --hero-coding on --snowstorm off \
  --workers 4 \
  --out artifacts/path_a/r5_calibration/smoke_hero_coding/on
```

*(Note: `--gym stock` is kept explicit above to match current `live_pool_eval.py` defaults and existing `eval_live_losses`. If isolating deploy-delay fidelity instead, swap `--gym stock` → `--gym accurate` on **both** arms and write to `smoke_hero_coding_accurate/{off,on}`.)*

### Primary & Secondary Metrics (Exact Formulas)

Let `D = {r in rows.jsonl : r["error"] is None and r["win"] is not None}`, `N = len(D)`, `L = {r in D : r["win"] == 0}`.

1. **Primary #1 — Target `tie_0_0_at_3600` (live target: 52.0% `arm1`, 49.7% `r3`):**
   - **Exact live formula:** `#{last frame with tick < 3600 has crowns == [0, 0]} / N`.
   - **Instrumentation limitation:** `live_pool_eval.py` does **not** record crowns at tick 3600 in `rows.jsonl`. Existing `r["tie_at_3600"]` computes **`#{ticks == 3600} / N`** (boundary termination, **not** 0–0 entering OT). Report `tie_at_3600_boundary = sum(r["tie_at_3600"] for r in D) / N` as a diagnostic only and mark Target #1 **`UNMEASURED (needs crown logging at tick 3600)`** until `live_pool_eval.py` is updated (outside this audit).
2. **Primary #2 — Target `never_reached_lt1000_loss_share` (live target: 61.6% `arm1`, 50.7% `r3`):**
   - `sum(1 for r in L if r["min_opp_tower_hp"] is not None and r["min_opp_tower_hp"] >= 1000) / len(L)`
3. **Primary #3 — Target `ot_share` (live target: 83.3% `arm1`, 92.9% `r3`):**
   - `sum(1 for r in D if r["ticks"] >= 3600) / N`
   - Also report `ot_strict_share = sum(1 for r in D if r["ticks"] > 3600) / N`.
4. **Secondary diagnostics (descriptive only):**
   - `wr = sum(r["win"] for r in D) / N` (with Wilson90 `z=1.64485`)
   - `mean_ticks = mean(r["ticks"] for r in D)`, `median_ticks`
   - `ot_wr = sum(r["win"] for r in D if r["ticks"] >= 3600) / sum(1 for r in D if r["ticks"] >= 3600)`
   - `reached_lt1000_all = sum(1 for r in D if r["min_opp_tower_hp"] is not None and r["min_opp_tower_hp"] < 1000) / N`
   - `errors = count(r["error"] is not None)` (abort if `> 2`, matching `live_pool_eval.py:775`)
   - Seat split (`seat == 0` vs `seat == 1`)
   - *(Note: `Hog` play counts and `Stage3ProofCounters` are **not** currently persisted to `rows.jsonl` by `live_pool_eval.py:101-118`, so they cannot be read from this smoke without a future code edit.)*

### Sample-Size & Noise Caveat (`N = 40` Paired)
- **Binomial SE at `p = 0.52` (Target 1):** $\sqrt{0.52 \times 0.48 / 40} = \mathbf{7.90\text{ pp}}$ (90% Wilson CI ≈ `±13 pp`).
- **Binomial SE at `p = 0.62` (Target 2, conditioned on losses):** If ~20 games are losses, SE jumps to $\sqrt{0.62 \times 0.38 / 20} = \mathbf{10.85\text{ pp}}$!
- **Binomial SE at `p = 0.83` (Target 3):** $\sqrt{0.83 \times 0.17 / 40} = \mathbf{5.94\text{ pp}}$.
- **Effective N < 40:** Because `pool_live_losses.json[:40]` repeats only **11 unique `source_loss_id`s** (with 2× seat mirroring and 2× weighting), standard i.i.d. binomial SEs *understate* variance across decks.
- **Paired McNemar power:** On binary paired outcomes across 40 games, if `n_d = 12` discordant pairs, reaching even one-sided `p < 0.10` requires `>= 9/12` in one direction. This N=40 run is strictly a **directionality, error-rate, and crash/parity smoke** — not a calibrated significance test.

### Pre-Registered Decision Rule (`off` vs `on`)
Compute calibration error on the **two measurable live targets** against live `r3` (the evaluated checkpoint's live baseline: `never_reached = 50.7%`, `ot_share = 92.9%`) and check parity against `arm1` (`61.6%`, `83.3%`):

$$E_{\text{arm}} = \left|\text{never\_reached}_{\text{arm}} - 50.7\right| + \left|\text{ot\_share}_{\text{arm}} - 92.9\right|$$

1. **Abort / invalid:** Either arm has `errors > 2`, missing rows (`N < 40`), or `start_failures > 0` → do **not** select; fix the crash/bug first.
2. **Select `--hero-coding on`** for follow-up full-pool calibration **only if** all hold:
   - `E_on <= E_off - 10.0 pp` (meaningful error reduction beyond single-metric noise), **and**
   - `never_reached_on` moves closer to live (`[40%, 72%]`) without collapsing `wr` below `10%` or hitting `100%` OT degenerate stalls, **and**
   - Paired discordant count on `win` / `reached_lt1000` is non-zero (confirming V2 actually changed policy behavior on `IceGolemite` hero tags).
3. **Keep `--hero-coding off`** (status quo, matching live `LEAGUE5_AB_SPEC.md:62`) if `|E_on - E_off| < 10.0 pp` (indistinguishable at N=40) or `E_off < E_on`.
4. **If NEITHER arm matches live rates** (both have `never_reached < 35%` or `> 80%`, **or** both have `ot_share == 100%` / `< 65%`, **or** `E_min > 25 pp`):
   - **Do NOT pick the "less bad" arm as calibrated.** Keep `--hero-coding off` (live parity), maintain standing rule `LIVE_ONLY_GATES`, and prioritize the **higher-ranked fidelity fixes** in order:
     1. Add `crowns_at_3600` (last tick `< 3600`) + `proof_counters` logging to `live_pool_eval.py` so Target 1 (`tie_0_0_at_3600`) is actually measured.
     2. Re-run with `--gym accurate` (fixes the 20-vs-40 tick deploy delay and L16 tower HP).
     3. Fix `build_live_loss_pool.py` (and `build_pool_v2.py`) fuzzy matching to enforce CR's max-1-hero / max-2-evo cap (eliminates the 28 two-hero specs in `pool_live_losses.json` and 22 in `pool_v2_live_losses.json`).
     4. Test `decision_ms = 250` (5-tick live cadence) vs `500` (10-tick sim cadence).
     5. Only after (1)–(4), revisit `--snowstorm on` or live refusal/commit-cascade modeling (or keep sim strictly diagnostic under `LIVE_ONLY_GATES`).
