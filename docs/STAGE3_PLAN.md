# Stage 3 (`ppo_v3`) Plan — push toward 80% live win rate

Status: **PROPOSED — not launched.** Combine with the 10-game live Null's Royale results,
then approve. Goal: recover the dead Cannon/Fireball (the policy's biggest live weakness) and
add anti-bridge-spam / defensive-pull exposure, while preserving the 96.5% sim / 92% H2H baseline.

---

## 1. Why Stage 3 is needed (from the Task 1 diagnosis)

`ckpt-5158528` wins 96.5% (suite) / 92% (H2H vs bc_v2) in sim, but the live gap is driven by a
specific weakness: **the policy never plays Cannon or Fireball.**

| card | mean total p(card) | max p | flat picks | factorized picks |
|---|---|---|---|---|
| Cannon | 0.0015 | 0.030 | 0 | 0 |
| Fireball | 0.0001 | 0.006 | 0 | 0 |
| IceSpirits | 0.1284 | 0.798 | 131 | 130 |
| Skeletons | 0.1210 | 0.745 | 126 | 125 |
| IceGolemite | 0.0535 | 0.771 | 128 | 126 |
| Musketeer | 0.0412 | 0.809 | 108 | 140 |
| HogRider | 0.0296 | 0.663 | 122 | 94 |

- This is **genuine policy suppression**, not a decoder artifact: the factorized decoder
  (slot-marginal → tile) gives identical win rates (96.0% vs 96.5%) and still 0 Cannon/Fireball.
- Root cause: **PPO probability collapse.** `ent_coef=0.003` is too low; once Cannon/Fireball
  logits fell to p≈0.001 (seeded by the bc_v2 warm-start, which rarely played them), the policy
  gradient (∝ p × advantage) vanished and PPO could not recover them. The Hog-cycle strategy
  (Hog/Musketeer/IceGolemite/IceSpirits/Skeletons) wins against the scripted/frozen opponents
  without defensive cards, so there was no advantage signal to resurrect them.
- Live consequence: real players run bridge spam / beatdown / log bait / graveyard, which punish
  the missing Cannon (building kite/pull) and Fireball (spell chip). Scripted opponents don't.

---

## 2. Opponent deck verification (royalesim catalog = 143 cards)

All archetypes the user listed are simulatable **except LumberLoon**:

| archetype | status | notes |
|---|---|---|
| Mega Knight | ✅ | `MegaKnight` present |
| PEKKA Bridge Spam | ✅ | `Pekka`,`BattleRam`,`Ghost`(=Royal Ghost),`Assassin`,`ElectroWizard`,`Minions`,`Poison`,`Zap` all present |
| LavaLoon | ✅ | `LavaHound`,`Balloon` present |
| LumberLoon | ❌ | `Lumberjack` MISSING — use LavaLoon instead |
| Electro Giant beatdown | ✅ | `ElectroGiant` present |
| Golem beatdown | ✅ | `Golem` present (already in FIELD_DECKS #4) |
| Log Bait | ✅ | `GoblinBarrel`,`Princess`,`Rocket`,`Log` present (FIELD_DECKS #3) |
| Hog Mirror | ✅ | `HogRider`,`Mirror` present (FIELD_DECKS #1/#2) |
| Graveyard | ✅ | `Graveyard` present (FIELD_DECKS #7) |
| Royal Recruits | ✅ | `RoyalRecruits`,`RoyalDelivery` present |

Catalog naming gotchas: it uses **`Ghost`** (not `RoyalGhost`) and **`IceWizard`** (not `IceWiz`).
Missing cards: `Lumberjack`, `Bandit`, `SkeletonBarrel`, `Zappies`, `Momma`, `NightWitch`.

---

## 3. Proposed Stage 3 changes

### 3a. Opponent curriculum — anti-bridge-spam / defensive-pull exposure (edit `hog26/arena.py`)

Emphasize decks that make Cannon (kite/pull) and Fireball (chip) valuable, and add the missing
archetypes. Proposed `FIELD_DECKS` (duplicates = higher sampling weight):

```python
FIELD_DECKS = (
    DECK,                                                                                    # 1. Hog Mirror
    DECK,                                                                                    # 2. Hog Mirror
    ("Giant","Prince","DarkPrince","MegaMinion","ElectroWizard","Miner","Zap","Fireball"),   # 3. Giant Double Prince
    ("GoblinBarrel","Princess","Knight","GoblinGang","InfernoTower","Rocket","Log","IceSpirits"),  # 4. Log Bait
    ("Golem","DarkWitch","BabyDragon","MegaMinion","RageBarbarian","Lightning","BarbLog","Tornado"),  # 5. Golem Beatdown
    ("Pekka","BattleRam","Assassin","ElectroWizard","Ghost","Minions","Poison","Zap"),       # 6. PEKKA Bridge Spam
    ("Pekka","BattleRam","Assassin","ElectroWizard","Ghost","Minions","Poison","Zap"),       # 7. PEKKA Bridge Spam (x2 — emphasis)
    ("LavaHound","Balloon","MegaMinion","Minions","Barbarians","Tombstone","Fireball","Zap"),# 8. LavaLoon Beatdown
    ("Graveyard","IceWizard","BabyDragon","Knight","Tombstone","Poison","BarbLog","Tornado"),# 9. Splashyard (Graveyard)
    ("Xbow","Tesla","Archer","Knight","Skeletons","IceSpirits","Fireball","Log"),            # 10. X-Bow 3.0 Siege
    ("MegaKnight","BattleRam","ElectroWizard","Bats","Lightning","Fireball","Zap","Miner"),  # 11. Mega Knight (NEW)
    ("ElectroGiant","Lightning","Zap","MegaMinion","ElectroDragon","BabyDragon","Barbarians","Tornado"),  # 12. Electro Giant (NEW)
    ("RoyalRecruits","Knight","RoyalDelivery","Archer","MegaMinion","Bats","Fireball","Zap"),# 13. Royal Recruits (NEW)
)
```

Rationale: PEKKA Bridge Spam ×2 + Golem + LavaLoon + Mega Knight + Electro Giant + Royal Recruits
all create ground-tank / constant-pressure states that the current toolkit (IceGolemite/Musketeer/
Skeletons/IceSpirits) cannot fully answer without Cannon (pull/kite) and Fireball (chip). This is
the "defensive-pull exposure" — Cannon becomes the answer to PEKKA/Golem/MegaKnight/ElectroGiant pushes.

### 3b. Entropy bump (edit `hog26/train_ppo.py`) — prevent probability collapse

`build_run_config` hardcodes `ent_coef=ConstantSpec(0.003)`, `ent_coef_noop=ConstantSpec(0.003)`.
Raise the play-action entropy to keep exploration alive so dead cards can recover:

```python
ent_coef=ConstantSpec(0.008),        # was 0.003 — maintain exploration, recover Cannon/Fireball
ent_coef_noop=ConstantSpec(0.003),   # keep NOOP entropy as-is
```

Optionally expose `--ent-coef` as a CLI arg for future tuning. Caveat: higher entropy slightly
increases random plays; 0.008 is a moderate bump (not so high it wrecks the 96.5% baseline).

### 3c. Init from ckpt-5158528 (no code change — CLI flag)

Warm-start Stage 3 from the league champion so the KL anchor preserves the winning baseline while
allowing adaptation to the new opponent mix:

```
--init-checkpoint artifacts/ppo_v2_league/run/checkpoints/000005158528
```

This exports ckpt-5158528's actor as a royaleimitate init; the ReferenceKL anchor then keeps Stage 3
close to ckpt-5158528 (budget 0.15→0.40 over 6M steps lets it deviate enough to learn defensive cards).

---

## 4. Exact Stage 3 launch command (MPS-safe, ~7h overnight)

```bash
cd <repo-root> && \
.venv/bin/python -m hog26.train_ppo \
  --stage league \
  --root-dir artifacts/ppo_v3 \
  --init-checkpoint artifacts/ppo_v2_league/run/checkpoints/000005158528 \
  --minutes 420 \
  --max-steps 9_000_000 \
  --steps-per-iter 16_384 \
  --warmup-iters 6 \
  --lr-actor 8e-5 \
  --lr-critic 2e-4 \
  --kl-budget-start 0.15 \
  --kl-budget-end 0.40 \
  --kl-budget-steps 6_000_000 \
  --kl-coef-start 0.3 \
  --kl-coef-min 0.01 \
  --cosine-decay-steps 8_000_000 \
  --cosine-min-scale 0.25 \
  --opponent-mode plugin:hog26.sharp_decode:sharp_tau025 \
  --workers 8 \
  --games-per-worker 4 \
  --shards-per-worker 2 \
  --device mps \
  --checkpoint-every 1_000_000 \
  --candidate-every 500_000 \
  --floor-admit-every 1_000_000 \
  --seed 20261211
```

### Parameter rationale
- **`--root-dir artifacts/ppo_v3`**: fresh run dir (does not touch `ppo_v2_league` checkpoints).
- **`--init-checkpoint .../000005158528`**: warm-start from the champion (KL anchor preserves baseline).
- **`--minutes 420` / `--max-steps 9_000_000`**: ~7h overnight (whichever hits first). ppo_v2 did
  5.16M steps; 9M gives headroom for the new opponent mix to converge.
- **`--lr-actor 8e-5` / `--lr-critic 2e-4`**: slightly lower than ppo_v2 (1.2e-4/3e-4) — fine-tuning
  a converged policy; avoid destabilizing the 96.5% baseline.
- **`--kl-budget 0.15→0.40 / 6M steps`**: anchor to ckpt-5158528; relax over the run so the policy
  can deviate enough to learn Cannon/Fireball without drifting off the winning baseline.
- **`--kl-coef-start 0.3`**: slightly lower than ppo_v2 (0.4) — weaker anchor early, faster adaptation.
- **`--workers 8 --games-per-worker 4 --shards-per-worker 2`**: 32 battles/iter (M6, 32 GB RAM).
- **`--device mps`**: applies `mps_float32_patch` (float32 + `_StagingRing` event patch); main() calls
  `torch.mps.empty_cache()` every 20 iters (MPS-safe memory).
- **`--checkpoint-every 1_000_000 --keep 12`**: checkpoints every 1M env steps, keep 12 (disk-safe).
- **`--seed 20261211`**: new seed (ppo_v2 used 20261210).
- **Evo Cannon + Evo Skeletons**: already the default (`EVO_CARDS_26` via `build_ppo_env` /
  `EvoDeckCurriculumStateMutator`) — no flag needed.

### MPS memory notes (M6, 32 GB)
- `mps_float32_patch.apply()` forces float32 (avoids MPS float64/bf16 pitfalls) + patches
  `_StagingRing` to use `torch.mps.Event`.
- `torch.mps.empty_cache()` every 20 iters (already in `main()`).
- `workers=8` × `games_per_worker=4` = 32 concurrent env processes; each is CPU-side (royalesim),
  the actor/critic runs on MPS. 32 GB is comfortable; if memory pressure appears, drop to
  `--workers 6 --games-per-worker 4`.

---

## 5. Verification plan (after Stage 3)

1. **Card recovery check**: run `hog26/diag_sharp.py` on the new best checkpoint. Success = Cannon
   and Fireball mean total p(card) rise above ~0.01 and flat/factorized picks > 0.
2. **Suite + H2H**: `hog26/eval_ppo_v2.py --policy artifacts/ppo_v3/run` (sampled + sharp, 4-bot
   suite + H2H vs bc_v2). Success = win rate ≥ 92% H2H (no regression) with Cannon/Fireball > 0.
3. **Live**: deploy the new checkpoint via `hog26/play_live.py --mode sharp` and run 10+ live
   Null's Royale games. Success = live win rate trending toward 80%.

---

## 6. Fallback if Cannon/Fireball do not recover (Stage 4)

If after Stage 3 the cards are still ~0 (entropy + opponent pressure insufficient), the next lever
is **reward shaping**: add a small bonus for playing Cannon/Fireball (or for defensive placements —
Cannon within N tiles of an enemy tank). This requires a custom reward function in `hog26/arena.py`
(replace `default_potential_reward()` with a shaped reward). It is the most direct fix but more
invasive; hold it in reserve.

---

## Files changed / created this session
- `hog26/sharp_decode.py` — added `sharp_factorized_decode_batch` + `sharp_factorized_tau025`
  (factorized decoder; fixed gather-axis bug). Existing flat decoders untouched.
- `hog26/eval_ppo_v2.py` — `SharpBot`/`make_eval_bot` now support `factorized:` mode (additive).
- `hog26/diag_sharp.py` — NEW: per-decision card/tile diagnostic (20 battles).
- `hog26/eval_factorized.py` — NEW: factorized vs flat suite + H2H comparison.
- `artifacts/ppo_v2_league/diag_sharp_report.json` — NEW: diagnostic output.
- `artifacts/ppo_v2_league/eval_factorized.json` — NEW: factorized vs flat numbers.
- `PROGRESS.md` — updated with Task 1/2 findings.
- `STAGE3_PLAN.md` — NEW: this plan.

**No training launched. No site-packages edited. No checkpoints touched.**