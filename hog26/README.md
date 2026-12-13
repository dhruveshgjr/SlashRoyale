# hog26 — a Classic 2.6 Hog imitation-learning pilot

A native `royalegym` / `royaleimitate` / `royalelearn` pipeline. `refs/ClashAI` is
read-only reference and is not used here.

Deck (base forms): `HogRider, Musketeer, IceGolemite, Cannon, Fireball, Log,
Skeletons, IceSpirits`.

## Pipeline

Run everything from the repository root.

```bash
# 1. Count the two decks in VanguardX101/IL_Replay (replay parquet only).
.venv/bin/python -m hog26.scan_replays

# 2. Replay up to 150 Classic 2.6 games into BC shards.
.venv/bin/python -m hog26.build_bc_shards

# 3. Train the pilot BC actor on CPU and write policy.pt.
.venv/bin/python -m hog26.train_bc

# 4. Show why top-1 accuracy is dominated by no-ops.
.venv/bin/python -m hog26.analyze_policy

# 5. Play 20 games against each scripted bot and save sample replays.
.venv/bin/python -m hog26.eval_bot
```

The native loadable policy is the folder `artifacts/bc_pilot/policy/` (what
`Learner.load_policy` and `warm_start` read). `artifacts/bc_pilot/policy.pt` is a
convenience torch checkpoint with the same actor weights and metadata.

## Replay counts (252,238 matches scanned)

| deck | matches | player-sides | evolved sides |
|---|---:|---:|---:|
| Classic 2.6 | 14,040 | 14,305 (265 mirrors) | 99.4% |
| Hog EQ 2.6 | 117 | 117 | 100% |

Classic 2.6 top evolution combinations (sides): Cannon + Skeletons 10,301;
Cannon + Musketeer 2,323; Cannon only 831. Evolved cards: Cannon 13,480,
Skeletons 10,979, Musketeer 2,789, Ice Spirit 74.

Hog EQ 2.6 top combinations: Firecracker + Tesla 113; Firecracker + Skeletons 2;
Ice Spirit + Tesla 1.

## Pilot training

150 matches, 135,174 rows (127,262 train / 7,912 validation), one CPU epoch:
172.6 s. Validation NLL 6.7190 → 0.9760; train NLL 0.8841. Top-1 accuracy:
91.1% train, 90.2% validation.

**Caveat:** 90.2% of the validation actions are no-ops, and the argmax policy
predicts no-op on 100% of rows (top-1 on play rows is 0%). That is why evaluation
samples from the masked policy instead of taking its argmax. Sampling plays
about 26–36 cards a game, close to the human rate of about 43 per side per game.

## Evaluation (blue seat, Classic 2.6, sampled actions, 20 games each)

| opponent | W–L | win rate |
|---|---:|---:|
| random | 14–6 | 70% |
| defend | 7–13 | 35% |
| push | 13–7 | 65% |
| patient | 5–15 | 25% |
| **total** | **39–41** | **48.75%** |

## Sample replays

```bash
.venv/bin/royaleviser artifacts/eval_replays/win_vs_random_seed20261209.msgpack
.venv/bin/royaleviser artifacts/eval_replays/loss_vs_random_seed20261210.msgpack
.venv/bin/royaleviser artifacts/eval_replays/win_vs_defend_seed20262213.msgpack
```

All three verify against the current engine with `royalegym.verify_trace`.
