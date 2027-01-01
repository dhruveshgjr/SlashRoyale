# r3 locked baseline — measurement lock for the 55% goal

Date: 2027-01-01 (UTC) · CPU-only, read-only analysis of existing recordings/checkpoints. No live play, no training.

**Decision:** the user chose **r3** as the locked measurement baseline ("we are choosing r3 thats it"). Everything below is frozen for future live evaluation blocks until a new written lock replaces it.

Machine-readable lock: [`r3_lock.json`](r3_lock.json). Verifier: [`scripts/verify_r3_lock.py`](../../../scripts/verify_r3_lock.py).

---

## 1. Locked identity

| Item | Locked value | Source |
|---|---|---|
| Checkpoint | `artifacts/Everlight_blue_league_r3/best_blue.pt` | `artifacts/Everlight_blue_league_r3/` |
| Expected SHA256 | `55a2c60f60ca3b426331beadf015d674eb1f2cd48012d11c92ab402aaccd3e30` | verified with `shasum -a 256` this session; also in `artifacts/path_a/r5_calibration/LIVE_TRACKER.md` |
| Deck | 2.6 Hog Cycle: Cannon, IceGolemite, Skeletons, Fireball, HogRider, Musketeer, IceSpirits, Log (avg 2.625) | `player_decks` in all 3 current sessions |
| Phone | serial `d35df4cb4692`, `adb -P 5039` | `artifacts/matches/r3_ig10_*/run_config.json`, `artifacts/ability_profile.json` |
| Bridge tree | `refs/FirstLight_CR_yes_delay` @ `d29716d57ee32a9d39ff92bf513aea1b0f3f1d23` | `git -C refs/FirstLight_CR_yes_delay rev-parse HEAD` |
| `artifacts/requeue_profile.json` | sha256 `65c6997b690a62a591f06d0fe6134a960565d153404734d2e62b284c61e91b29` | `shasum -a 256` |
| `artifacts/ability_profile.json` | sha256 `517d8aeb698fc3622cde33db6ae8b391dd8f477bb8c7e1b8f8302dae94a7e020` | `shasum -a 256` |

Same phone, account, deck, and flags for the whole block; any change aborts the block.

## 2. Current locked live config — r3 + Hero Ice Golem tactical ability

Taken from `artifacts/matches/r3_ig10_v2_live/run_config.json`; the same key values are in `r3_ig10_live/run_config.json`, `r3_ig10_b2_live/run_config.json`, and the log headers in `artifacts/path_a/r9_ice_golem_10/r3_ig10_{live,b2_live,v2_live}.log`.

```
--mode sampled
--bot firstlight:artifacts/Everlight_blue_league_r3/best_blue.pt
--fl-gate-bias 0.5  --anti-leak-ticks 40  --bridge-defense-ticks 0
--fl-commit-sync  --fl-hero-coding off
--hero-abilities --ability-mode tactical --ability-hero ice_golem \
  --ability-min-elixir 5.0 --ability-ig-min-enemies 4 \
  --ability-profile artifacts/ability_profile.json
--auto-reconnect --auto-requeue \
  --requeue-profile artifacts/requeue_profile.json --requeue-delay 3.0
--record-matches <dir> --max-games <n>
```

Defaults / off: `fl_ot_gate_bias=null`, `fl_sample=false`, `counter_efficiency=false`, `fl_bridge_v2=false`.

**Ability layer is separate from the policy.** The HM Hero Ice Golem Snowstorm tap is a rule-based tactical layer in `hog26/hero_ability.py` — it does not alter r3's weights. It spends 2 elixir in-battle only when the IceGolemite hero is present, at least 4 enemies are inside 4.0 tiles, and elixir >= 5.0, single-use per hero deployment. Live results therefore measure **r3 policy + tactical layer together**; the historical r3 stats were recorded with abilities off.

**Legacy launcher note.** `artifacts/path_a/r7_musketeer_ability/play_r3_ability.sh` (sha256 `4cc71be...`) still encodes the older Musketeer layer (`--ability-hero musketeer --ability-min-elixir 8.0`). Its core r3 climb flags match, but it is *not* the locked IceGolem ability config. Do not mix ability heroes mid-block.

## 3. Baseline stats

| Sample | n | W-L-D | WR (all games) | Wilson90 | Source |
|---|---:|---:|---:|---|---|
| Historical r3 (abilities off, Dec 23–25, not League 5) | 141 | 66-75-0 | **46.81%** | [40.0, 53.7] | `artifacts/path_a/r5_calibration/LIVE_TRACKER.md` (2dp [40.02, 53.72]); sessions = `hog26/live_pool.py::LIVE_SESSIONS` |
| Current r3+IceGolem tactical — raw | 30 | 14-16-0 | **46.67%** | [32.59, 61.29] | `artifacts/matches/r3_ig10_live`, `r3_ig10_b2_live`, `r3_ig10_v2_live` (`index.jsonl`) |
| Current r3+IceGolem tactical — clean (excl. partial game 1) | 29 | 14-15-0 | **48.28%** | [33.82, 63.02] | same, excluding `M20261231T181650_12759_0001` |

Per-session current runs:

| Session | n | W-L-D | WR | Wilson90 |
|---|---:|---:|---:|---|
| `r3_ig10_live` | 10 | 6-4-0 | 60.0% | [35.16, 80.58] |
| `r3_ig10_b2_live` | 10 | 5-5-0 | 50.0% | [26.93, 73.07] |
| `r3_ig10_v2_live` | 10 | 3-7-0 | 30.0% | [12.69, 55.83] |

**Partial/contaminated game:** `r3_ig10_live/M20261231T181650_12759_0001` starts at frame tick `2491` (log: `battle at tick 2491`; normal games start at tick 0–18). The session attached mid-battle, so its opening is missing; it is logged as a loss and excluded from the clean 29-game sample. The earlier `arm1_ig10_live` run is not part of the r3 baseline.

Baseline is ~47–48% with Wilson90 roughly ±14pp at n=30. It is far below the 55% target, and neither 10 nor 30 games are evidence for or against the gate.

## 4. Locked evaluation rules

1. **Immutable during a block:** checkpoint path/SHA, phone serial/account, deck, all live flags, ability config/profile, bridge tree, requeue/ability profiles. Any change or `run_config` mismatch aborts the block; partial games (first frame tick > 120) are excluded and listed.
2. **Promotion threshold:** live WR **>= 55.0%**, where WR = wins / all games (draws stay in the denominator), on a pre-registered sufficient sample. **10-game (or 30-game) runs are context only, never evidence.**
3. **Sufficient sample + pairing:** use **interleaved blocks** (e.g. 10-game blocks alternating challenger vs locked r3 back-to-back in the same window, strict config audit after each block). Minimum **200 live games**, recommended **300**; do not pool prior sessions into the promotion sample. No promotion before the pre-registered endpoint; no early-peak declarations.
4. **Always report:**
   - **Wilson90** with `z = 1.6448536269514722`, plus per-block WR and paired block differences/consistency.
   - **Per-archetype** W-L-D, WR, Wilson90 using `classify_archetype` on the opponent's 8-card deck (descriptive; opponent mix is not matched).
   - **Early damage:** princess-tower damage taken/dealt by tick < 1000 (~50 s), median/mean taken and share taking >= 500 HP (definitions from `artifacts/path_a/r5_calibration/agent_opening/OPENING_FORENSICS.md`, `OPENING_TICK = 1000`).
   - **Finish rate:** win rate among games reaching opponent princess < 1000 HP (`min(tower_hp[1:]) < 1000` over frames), plus reached-<1000 share and regulation finish share (`ticks < 3600`) vs overtime share (`ticks >= 3600`).
   - Secondary: seat split, 0-0-at-3600 tie rate, never-reached-<1000 share of losses, OT vs regulation WR.
5. **No moving goalposts:** no threshold/definition changes after seeing data, no dropping/re-pairing games or blocks, no extending only if winning. Any deviation invalidates the block and requires a new written lock.

## 5. Verify

```bash
python3 scripts/verify_r3_lock.py
```

Checks the checkpoint SHA256 (nonzero on mismatch), prints locked config/deck/flags, compares the three IceGolem `run_config.json` files to the lock, checks frozen inputs, and recomputes the 141-game historical and 30/29-game current baseline stats from `index.jsonl` (read-only, CPU-only).
