# Slash_royale — environment + compatibility audit

Date: 2026-12-09. Workspace: `/Users/dhruveshgujar/Desktop/Slash_royale`.
No training run was started. Reference clones are read-only under `refs/` (gitignored).

## 1. Environment

| Item | Value |
|---|---|
| Python | 3.12.16 (`uv`, `.venv`) |
| Platform | macOS 27.2.1, arm64, Apple M6, 12 CPU cores, 32 GB |
| royalegym | 0.1.36 |
| royalesim | 0.1.68 (`cp310-abi3-macosx_11_0_arm64` wheel — no Rust build) |
| royalelearn | 0.5.27 |
| royaleviser | 0.1.2 |
| royaleimitate | 0.2.18 |
| torch | 2.15.0 (`cp312-cp312-macosx_14_0_arm64` wheel) |
| MPS | available = True, built = True, devices = 1 |

`artifacts/env_report.json` is written by `scripts/check_env.py`.

## 2. Smoke test

`scripts/smoke_test.py` produced `artifacts/first_battle.msgpack`:

- size: **2,772,459 bytes** (2.6 MiB), non-empty
- winner: **1** (red), crowns **[0, 1]**
- wall: ~0.5 s
- `royaleviser --help` exits **0**
- `royalegym.load_trace(...)` loads the file as a `Trace`

## 3. Performance

Random-vs-random battles, 10 s window per configuration, spawned workers
(`scripts/bench_throughput.py`):

| Workers | Battles | Battles/s | Ticks/s | Wall |
|---:|---:|---:|---:|---:|
| 1 | 115 | 11.50 | 44,739 | 10.3 s |
| 8 | 647 | 64.70 | 245,001 | 10.5 s |

8-worker scaling: **5.6x** over 1 worker (per-worker 78–82 battles); rate excludes
process startup. Artifacts: `artifacts/bench_throughput.{json,txt}`.

PyTorch forward+backward+AdamW step, 4.82M-parameter MLP, batch 256
(`scripts/bench_torch.py`):

| Device | ms/step | Steps/s |
|---|---:|---:|
| CPU (default 2 torch threads) | 7.06 | 141.7 |
| CPU (8 threads) | 6.82 | 146.6 |
| MPS | 4.08 | 245.1 |

MPS is ~1.7x faster than the default CPU learner for this shape. Artifacts:
`artifacts/bench_torch.{json,txt}`.

## 4. ClashAI compatibility audit

### P0 — must fix before importing `pipeline.royale_env`

1. **Hard runtime pin.** `pipeline/royale_runtime.py:20-60,80-145` points at
   `research/ext/Royale-20261005/runtime` and `scratchpad/gauntlet/L71/.../build_manifest.json`
   (neither exists). Import fails with:
   `RuntimeError: Pinned Royale runtime file missing or outside runtime: royalegym/__init__.py`.
   Workaround verified: `ROYALE_RUNTIME=unpinned-linux` makes `activate()` and
   `pipeline.royale_env` work, but it stamps the L73 manifest's old pins
   (royalesim 0.1.17 / royalegym 0.1.18) into `runtime.json` and checkpoints.
   Add a real `macos-pypi` mode (read `importlib.metadata` versions, no manifest
   hash check), or accept `unpinned-linux` only for scaffolding and patch its stamp.
2. **Device config.** `pipeline/rl_royale.yaml:93` `actor_device: cuda` and
   `:107` `learner_device: cuda`. Use `actor_device: cpu`, `learner_device: mps`
   (or `cpu` until the float64 patch below lands).
3. **MPS has no float64.** ClashAI's learner explicitly casts policy/KL math to
   float64: `pipeline/rl_royale.py:2455,2457,2458,2465,2467,2475,2476,2501,2695,2698,2733-2735`
   and `ref_terms` at `2520,2538`, KL at `2791-2794`, posture/ability at
   `2843,2908,2923`, ridge at `3000,3005`. Verified failure:
   `TypeError: Cannot convert a MPS Tensor to float64 dtype ... use float32 instead.`
   Introduce a `policy_dtype = torch.float32 if dev.type == "mps" else torch.float64`
   and replace those casts; relax `ASSERT_RATIO/ASSERT_KL` (`rl_royale.py:171`,
   currently 1e-4 / 1e-6) for float32, or keep `learner_device: cpu`.
   Otherwise **do not put the learner on MPS**.

### P1 — BC / training path on macOS

4. **BC trainers ignore MPS.** `pipeline/train_s1.py:222` and
   `pipeline/train_gen.py:245,471` choose `cuda` if available else `cpu`.
   On this Mac both BC trainers silently run on CPU. Add an MPS branch or a
   `--device` flag. (`train_gen`'s bf16/TF32 blocks are CUDA-only and harmless.)
5. **`royale_heroiw.py:60` references removed royalesim constants**
   `EMBEDDED_CARDS_160402017_20261019_JSON` / `..._20261006_JSON`. Installed
   0.1.68 exposes `EMBEDDED_CARDS_172612006_JSON`,
   `EMBEDDED_CARDS_172612006_20261207_JSON`,
   `EMBEDDED_CARDS_160635007_20261103_JSON`, `EMBEDDED_CARDS_JSON`.
   Only called when `ENABLED` (FIN16/other pinned runtimes), so it is latent
   under `unpinned-linux`; patch it before enabling hero forms.
6. **Card-name drift.** `pipeline/decks/hogeq.yaml` uses class names
   `the_log` / `ice_spirit`, but `RoyaleSelfPlayEnv.reset()` takes engine
   spellings. On 0.1.68, `TheLog` raises `UnsupportedDeck`; the engine names are
   **`Log`** and **`IceSpirits`**. Verified working deck:
   `["HogRider","Firecracker@evolution","MightyMiner","Tesla@evolution","Log","Earthquake","Skeletons","IceSpirits"]`
   (evolutions load as `loaded_forms [0,1,0,1,0,0,0,0]`). Add a name/substitution
   map or use engine spellings in the new `hog26/` config. Classic 2.6 also needs
   `IceGolemite` (not `IceGolem`), and `Cannon`/`Musketeer`/`Fireball` instead of
   the Hog-EQ variant's `Firecracker`/`Mighty Miner`/`Tesla`/`Earthquake`.
7. **Missing deck calibration.** `pipeline/decks/hogeq.yaml:26` points to
   `hogeq/config/config.yaml`, which is absent from the clone, as are
   `hogeq/data/...` and `icebow/config/config.yaml`. `load_deck()` does not check
   existence, but BoardWarp/`obs_contract` dataset paths will need the anchors.
   Generate/copy this before BC dataset construction.
8. **`rl_royale.py` is icebow-specific.** `RUN_ROOT`/`CKPT_ROOT` are under
   `scratchpad/.../L68` and `icebow/data/bench/rl_royale` (`:166-167`), the
   league constants use `ICEBOW_DECK` (`:1564`), and `rl_royale.yaml:6` points at
   a missing `icebow/data/pipeline/s1_icebow_v6aug_s1.pt` init. There is no
   `--deck hogeq`; using it for hog26 PPO needs a clone/generalization plus a
   real init checkpoint. BC via `train_s1 hogeq` is the plausible warm start,
   but its checkpoint layout must be checked against `rl_royale`'s loader.

### P2 — tooling / data

9. **`tools/hf_to_crawl.py` cannot run: `import polars` fails** (`:40`;
   `ModuleNotFoundError`). Not in `royalegym[all]` or `requirements.txt`. Fix:
   `uv pip install polars` (small, pure-Python-ish wheel) before using it.
   `tools/hf_download.py --dry-run` works: 52 replay parts, 825,394,311 bytes,
   252,238 matches; the manifest also holds 52 action parts (1.06 GB), total
   1.888 GB.
10. **HF crawl output is not a BC corpus.** `hf_to_crawl.py` writes
    `battles.csv`, `plays_ext.csv`, `tags.json` — no observation frames.
    `pipeline/dataset.py:1-5,43,268` and `dataset_gen.py` need
    `scratchpad/gauntlet/ext/corpus_v3/*/replay_*.json` with `play_frames` and
    `frames`. No CSV→corpus converter is checked in. The installed
    **`royaleimitate.from_replays`** is the direct alternative: it reads
    `VanguardX101/IL_Replay`, filters with `keep=lambda m: any(set(d)==mine for d in m.decks)`,
    replays in RoyaleGym, and writes shards readable by `royaleimitate.clone`.
    This is the recommended Hog 2.6 BC route; it replays base forms only
    (`-ev1`/`-hero` suffixes stripped).

### CUDA / NCCL inventory (requested files)

- `pipeline/rl_royale.py`: 12 CUDA mentions. Memory stats and sync calls are
  guarded by `dev.type == "cuda"` (`:3419-3420,3491,5053-5054,5108-5109,5417`).
  `fork_rng(devices=range(torch.cuda.device_count()))` is safe on this Mac
  (device_count 0, verified). `torch.backends.cuda.matmul.allow_tf32` sets
  successfully. CUDA graphs are opt-in via `trunk_graph` (`:2434,4403-4407`)
  and `learner_graph.py:88` refuses non-CUDA devices — keep `trunk_graph: null`.
- `pipeline/rl_royale.yaml`: only the two device keys above.
- `pipeline/opp_elixir_count.py`: no CUDA/device code; pure Python/NumPy.
  Regen schedule `0.0178 / 0.0357 / 0.0537` per tick (`:44`) is RoyaleSim's.
- `hogeq/`: its `src/clashrl/sim/engine.py` is a separate pure-Python simulator;
  `rollout_search.py` is explicitly CPU-only (`:604`). No CUDA fix needed there.
- `pipeline/learner_dp.py`: NCCL only when the first device is CUDA; otherwise
  gloo (`:19,342`). Single-process training does not use it.

### Additional finding: RoyaleLearn is not MPS-clean either

`royalelearn.learner.resolve_device("auto")` only checks CUDA, so this Mac gets
CPU. Passing `device="mps"` explicitly runs into device-side float64 casts:
`royalelearn/learn/inference.py:652-653` (`hold_gap().to(torch.float64)`,
`widths.to(torch.float64)`) and `royalelearn/learn/ppo.py:1842-1845`
(diagnostics pack, distributed path). The inference cast is on the normal
rollout path. For the intended CPU-actors + MPS-learner split, add `mps` to
`resolve_device` and move those two inference casts to CPU float64 (or float32)
before claiming MPS support. Until then, use the CPU learner for PPO/BC.

### What was verified working

- `ROYALE_RUNTIME=unpinned-linux` + `pipeline.royale_env.RoyaleSelfPlayEnv`:
  init 0.04 s, reset at tick 90, 810 ticks of hog-deck play, evolutions loaded.
- `pipeline.rl_royale --help`, `pipeline.train_s1 --help`,
  `pipeline.dataset_gen --help` all run.
- `royaleviser --help` exits 0.
- `royalesim` provenance on this machine: `('1c11c47ea82be0c0b9d65eb56f424c2f559693d4', 'clean')`;
  card table stamp: `160635007 client, content 16.635.8 (the 2026-11-03 update)`.

## 5. Recommended order before `hog26/`

1. Add `macos-pypi` to `royale_runtime.py` (or decide to live with
   `ROYALE_RUNTIME=unpinned-linux` for scaffolding).
2. Decide the deck variant: Hog-EQ 2.6 (Firecracker/Mighty Miner/Tesla/Earthquake)
   vs classic 2.6 (Musketeer/Ice Golem/Cannon/Fireball), then write `hog26/`
   with engine spellings + `@evolution` and a `Log`/`IceSpirits` alias map.
3. Patch `learner_device`/`actor_device` and the float64 learner casts, or
   deliberately choose `learner_device: cpu` for the first BC/PPO smoke.
4. Add MPS selection to `train_s1`/`train_gen` (BC) and to RoyaleLearn's
   `resolve_device` + inference casts if PPO on MPS is required.
5. Install `polars` only if using ClashAI's HF-crawl tools; otherwise use
   `royaleimitate.from_replays` for the IL_Replay BC shards.
6. Obtain/generate the missing deck calibration `config.yaml` and a real init
   checkpoint before any `rl_royale --smoke`.
