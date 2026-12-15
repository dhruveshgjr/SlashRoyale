# STAGE 1 THROUGHPUT REPORT — frozen-trunk Everlight V4 PPO

**Branch:** `stage1-throughput` (from `phase0.6-hardening` @ `5c434d7862a8fcdd4cd1a48d235716ae4efdb757`)
**Repository:** `/Users/dhruveshgujar/Desktop/ClashRoyaleSeries/Slash_royale_phase0`
**Hardware:** Apple M6, 12 cores, 32 GB unified memory, macOS 27.2.1 arm64, torch 2.15.0 / MPS
**Verdict:** **GO for Stage 2 with Optimization B only** (pre-collated PPO chunks). Optimizations A, C and D are explicitly rolled back — see §C.

System optimization phase only. No competitive win-rate claim is made. No LSTM unfreezing, no reward/card/bridge/ability changes, no opponent learning, no new checkpoints deployed, no long overnight run, and no production checkpoint was written.

---

## A. Baseline configuration

Source: `hog26/phase2_run3.py` (all supported flags), `hog26/finetune_everlight.py`, `artifacts/phase0_smoke/smoke_results.json`, and the runtime preflight (`scripts/stage1_preflight.py`, `artifacts/stage1_throughput/preflight.json`).

| Item | Value |
|---|---|
| Reference commit | `5c434d7862a8fcdd4cd1a48d235716ae4efdb757` (Phase 0.6 hardening) |
| Anchor / KL reference | `refs/FirstLight_CR_yes_delay/checkpoints/Everlight/v15-general-il100-kl5e-2-v80.pt` |
| Anchor SHA-256 | `39e3a6e9929227aea0ad9841c5aa050ac10fa0061b8aa969708331a0f73adf12` |
| Warm start (read-only) | `/Users/dhruveshgujar/Desktop/Slash_royale/artifacts/Everlight_phase2_run2/upd_075.pt` |
| Warm-start SHA-256 | `b409baababc28a1b9f9a9765c07a1ea79586c8a74cb627f38975ca45b6cb3763` |
| Strict checkpoint load | `load_state_dict(..., strict=True)` for learner, anchor and snapshot — **OK**, no missing/unexpected keys |
| Frozen trunk | 12,785,315 params frozen; 4,007,306 trainable heads (3,314,057 actor / 693,249 value); census assertion matches spec |
| Trunk drift vs v80 | `0.0` (max abs diff over every frozen parameter, every update, every trial) |
| Actor LR | upd1–2 = 0; upd3–5 = 1.5e-5→3e-5 linear; upd6–75 = cosine 3e-5→1e-5 |
| Critic LR | `5e-5` detached (default `--lr-critic 5e-5`) |
| Opponent distribution | 16 v80 Anti-Deck, 12 v80 meta, 8 self-play snapshot, 4 counter-snapshot (6 counter decks) |
| Cadence distribution | 20 lanes @500 ms + 20 lanes @250 ms; seat/cadence balanced per opponent group; `command_delay_ticks=20` |
| Environment count | 40 lockstep lanes/update, `royalegym 0.1.36` / `royalesim 0.1.68` |
| PPO epochs | 2 (`max_epochs=2`), chunk 128, 40 environments, up to 1260/630 steps by cadence; smoke uses explicit `max_steps` |
| KL parameters | start `0.012`, adaptive ×1.35 / ÷1.20 into [0.015, 0.045], cap 0.50 / floor 0.002; abort gKL>0.14 / cKL>0.12 / tKL>0.14 |
| KL penalties | `kl_coef` on gate+candidate+target, continue uses `kl_coef_continue=None` (same coef); `ent_coef=0` |
| GAE | gamma `0.9997` with per-episode `gamma**(decision_ms/250)`, lambda `0.98`, raw mean-centred advantages, `normalize_adv=False` |
| Rollout length | 40 lanes × up to 1260 (250 ms) / 630 (500 ms) decisions; bounded by `DEFAULT_MAX_SIM_SECONDS = 315` |
| Memory configuration | `anchor_shared=True`, `cache_encoded=True`, `use_cached_trunk=True`, `anchor_sd` held on CPU, per-chunk MPS `empty_cache()` |
| Inference precision | **FP32** (`trunk_dtype=None`, `bf16=False`), FP32 trainable heads, FP32 optimizer states, FP32 PPO math |
| Runtime card-table fingerprint | `99cab25afa999875` (`CardCatalogV1`) |
| Ability-map fingerprint | `1f804809d7abe797`; tensorizer config `9ddaafdebba6b64b` |
| Covered decks | `anti_spam_push, beatdown, evo_mk_fc, hog_mirror, lava_loon, log_bait_rocket, mortar_bats, pekka_bridge` |
| Phase 0.6 smoke (frozen baseline) | 4 updates / 16 lanes, 0 NaNs, 0 non-finite grads, 0 rollbacks, 0 trunk drift, 2 truncated episodes, peak RSS 6.9 GB / MPS 381.8 MB |

**Live-process preflight:** no live bot/training process was running (only idle MCP servers at 0 % CPU). No process was killed or restarted. Memory pressure at start was normal (≈48 % free pages, no sustained swap pressure), so concurrent experimentation was permitted. All outputs went to `artifacts/stage1_throughput/<tag>/` (git-ignored).

**All performance comparisons used the same config, seeds (`build_specs` seeds + `torch.manual_seed(20261215)`), checkpoints, opponent assignments and 40-lane/180-step bound.** Some MPS kernels are not bitwise deterministic at B=40: two *identical original* rollouts differ by up to ~1e-5 in logp and ~0.004 in logits (measured in `debug_capture_floor.log`). Captures are therefore compared exactly at B=2 and statistically/with integrity checks at B=40.

---

## B. Per-component performance measurements

Representative 40-lane, 180-step, full-PPO update (update 3, FP32, original code) from `full_baseline_fp32/result.json` under `artifacts/stage1_throughput/`. Timings are wall clock with MPS synchronisation where noted; component timers are additive views of the same work.

| Component | Time (s) | Calls | Note |
|---|---:|---:|---|
| Complete rollout | 76.72 | 1 | 40 lanes × 180 steps = 7,188 captures |
| ├ simulator step | 1.73 | — | `royalesim` stepping |
| ├ bridge observation build | 3.76 | — | `bridge_obs_s` |
| ├ tensorize / concatenate | 1.96 | 1,020 | `tensorize_concat_s` |
| ├ learner forward (encoder+LSTM) | 2.66 | 260 | `forward_learner_s` |
| ├ learner head logits | 0.85 | 340 | `head_logits_learner_s` |
| ├ anchor forward (shared trunk path) | 2.21 | 180 | `forward_anchor_s` |
| ├ opponent snapshot forward | 2.21 | 180 | `forward_snapshot_s` |
| ├ decision decode | 0.81 | 14,386 | `decode_s` |
| └ batched MPS forward (all policies, wall) | 63.69 | — | `mps_fwd_s`, includes GPU sync on copies |
| Anchor cache build | 0.006 | 1 | folded from shared captures; no replay fallback observed |
| GAE preparation | 1.07 | 40 | `prepare_episode_gae` incl. truncation bootstrap |
| Anchor KL audit | 0.015 | 1 | `epoch_kl_audit_full` |
| PPO heads + backward | 25.55 | — | 2 epochs × 80 chunks (`ppo_heads_s`) |
| **Complete PPO update** | **35.52** | 1 | includes prep + audit + 2 epochs |
| **Total iteration** | **112.24** | 1 | rollout + cache + PPO |

Capture/copy cost was instrumented in the small smoke path: `capture_copy_s = 0.114 s` over 40 `decide` calls (≈2.8 ms/call at B=2). At B=40 this is a small fraction of the 76 s rollout; the dominant costs are MPS forward and per-chunk PPO evaluation.

---

## C. Individual optimization results

### A — Redundant capture/copy removal — **ROLLED BACK**

Implemented as `BatchedPolicy.decide` replacement `fast_decide` (`hog26/stage1_pipeline.py`): bulk one-shot CPU copies of logp/value/component logits, pre/post recurrent states, encoded summaries/memories, head logits and anchor logits; removal of dead per-lane `index_select`/`arange`; CPU-side per-lane cloning instead of repeated GPU→CPU syncs. Consumed fields were verified: PPO reads `batch, actions, logp, value, gate/cand/target/continue logp, state_pre, episode_start, act, encoded (scene/spatial/scalar/event/candidate summaries, token/candidate/spatial memory, mask, shape), hidden/cell_next, rollout and anchor head logits/masks, anchor target/continue logp` — all retained.

* Deterministic equivalence (B=2, 20 steps): every compared capture field and full action record matched (max diff 0 for logits/actions; ≤1.4e-6 for recurrent floats, within the measured baseline repeat noise floor). Final model-state diff 6.4e-7 vs a baseline-repeat floor of 7.5e-7. `verify_capture_v3` → `equal: true`.
* Small 2-lane smoke: rollout 2.046 s → 1.914 s (−6.5 %), total 2.539 s → 2.337 s (−8.0 %).
* **40-lane integrity failure:** the optimized capture path reproducibly produced an ACT capture whose stored candidate UID was an empty-slot sentinel, so `_resolve_candidate_indices` crashed during PPO (`index 123 out of bounds for dimension with size 121`) in every attempted 40-lane run (seeds 0, 1000, 2000; `full_capture_v2/v3/probe2000.log`). The original path completed the same 3-update runs cleanly. Debug scripts `scripts/stage1_debug_*.py` record the diagnosis. This is a real correctness regression at production batch size, so **A is disabled** in the recommended configuration; the original `BatchedPolicy.decide` remains the persisted path. Further work would need to pin down the pointer/snapshot lifetime issue before re-enabling.

### B — Pre-collated PPO chunks — **RETAINED**

`ppo_update4_precollated` plus `_build_precollated` materialise, once outside the epoch loop: concatenated observation/action records and their device narrow views, encoded representations, recurrent hidden/cell, advantages/returns, act masks, old logits/logp/values, and anchor gate/candidate/target/continue tensors. Warmup keeps the original path (pre-collated device tensors stay resident and slowed the tiny critic-only steps by ~2×); the optimization is applied to the full 2-epoch update.

* Deterministic equivalence (same stored episodes, two fresh models, B=2, 20 steps, 2 epochs): `loss_mean`, both grad norms, all anchor/step KLs and pooled EV match; model-state max diff 1.1e-6 vs baseline-repeat floor 8.4e-7 → `equal: true` (`verify_precollate.log`).
* 40-lane update 3: PPO **35.52 s → 23.15 s (−34.8 %)**; `ppo_heads_s` 25.55 s → 13.44 s (pre-collation itself 3.44 s); total iteration **112.24 s → 100.78 s (−10.2 %)**; rollout unchanged within noise (76.72 → 77.62 s, +1.2 %).
* 80 pre-collated chunks/update; device transfers are consolidated into one per chunk rather than repeated inside both epochs.

### C — Batched actor/opponent forward — **BENCHMARKED, NOT INTEGRATED**

`hog26/stage1_pipeline.py --mode batch-bench` (10 repeats, MPS-synchronised, 2,027 MB RSS):

| Path | Time |
|---|---:|
| Separate B=40 learner + B=40 opponent forwards | 0.1040 s |
| Combined B=80 frozen-trunk forward | 0.0942 s |
| Improvement | **10.3 %** |

The learner and opponent (v80 anchor and snapshot) have byte-identical frozen-trunk weights; combined per-row encoded/hidden outputs match the separate path within 2.7e-6, so recurrent states remain independent and anchor features are reusable. However, heads/decode still require separate passes, and the gain is small relative to the 76 s rollout. No full-pipeline batching path was integrated; rollback is simply `opts` without `batch` (the harness never patches `_lockstep_games`). Retained as a documented option only.

### D — FP16 rollout inference — **REJECTED**

Using the existing `trunk_dtype="fp16"` autocast; FP32 master weights, FP32 optimizer, FP32 heads and PPO math; bootstrap evaluation inherits the same `trunk_dtype` from each episode (`ep["trunk_dtype"]`), verified by `prepare_episode_gae`.

| Full 40-lane trial | Rollout (s) | PPO (s) | Total (s) | Δ total |
|---|---:|---:|---:|---:|
| FP32 baseline | 76.72 | 35.52 | 112.24 | — |
| FP16 only | 77.67 | 40.28 | 117.96 | **+5.1 % slower** |
| FP16 + pre-collate | 77.26 | 22.95 | 100.22 | −10.7 % (same as B alone) |

FP16 adds no end-to-end benefit (the B=128 kernel-level benchmark showed +27 % forward speed only after warmup/sync, but the bootstrap-inclusive PPO path is slower). Fidelity across 10,000 deterministic observations is acceptable (§D) but there is no measured throughput win, so FP16 is not retained; rollback is `trunk_dtype=None`.

### E — Memory stability — **NO LIMIT BREACH**

See §E. Pre-collation raises end-of-run peak RSS from 5.47 GB to 6.74 GB (+1.27 GB) because chunk data is retained for both epochs, still far below the 20 GB soft / 22 GB hard stops; MPS allocated memory stays at 298 MB. No soft/hard guard fired.

---

## D. FP32 versus FP16 fidelity

`artifacts/stage1_throughput/fp16_fidelity_v3/fp16_fidelity.json` — 10,000 deterministic rollout observations, B=128, MPS, FP32 vs FP16 trunk with FP32 heads and identical RNG seeds per batch; dtype order alternated and one warmup forward per dtype.

| Metric | Value |
|---|---:|
| Observations compared | 10,000 |
| Max gate logit difference | 1.96e-3 |
| Mean gate logit difference | 6.78e-4 |
| Max candidate logit difference | 6.04e-3 |
| Mean candidate logit difference | 2.49e-3 |
| Max value difference | 8.29e-4 |
| Mean value difference | 1.06e-4 |
| Max action-distribution KL (gate) | 8.64e-6 (mean 9.42e-8) |
| Max action-distribution KL (candidate) | 3.55e-6 (mean 1.03e-7) |
| Greedy gate disagreement | 1 / 10,000 |
| Greedy full-action disagreement | 1 / 10,000 |
| Sampled full-action disagreement | 0 / 10,000 |
| Close top-2 probability rows (gap < 0.02) | 209 |
| Disagreements on close-probability rows | 0 |
| FP32 forward (timed, synchronised) | 13.84 s |
| FP16 forward (timed, synchronised) | 10.90 s (+27.0 % kernel speed) |

Policy drift is very small but non-zero; combined with the negative end-to-end result, FP16 is held. Earlier unsynchronised timings ranged −16 % to +11 %, illustrating why synchronised/alternating measurement was adopted.

---

## E. Memory and stability measurements

All numbers from `memory_pressure` + `resource.getrusage` (`fe.rss_mb`) + `torch.mps.current_allocated_memory()`; system-wide free percentage reported alongside RSS.

| Trial | Update | RSS start → end (MB) | MPS end (MB) | Free mem % end | Guard |
|---|---:|---:|---:|---:|---|
| FP32 baseline | 1 | 931 → 3,422 | 271.5 | 82 | none |
| FP32 baseline | 2 | 3,445 → 5,463 | 271.5 | 83 | none |
| FP32 baseline | 3 | 5,463 → 5,473 | 298.4 | 82 | none |
| Pre-collate (best) | 1 | 933 → 3,414 | 271.5 | 83 | none |
| Pre-collate (best) | 2 | 3,437 → 5,456 | 271.5 | 83 | none |
| Pre-collate (best) | 3 | 5,456 → 6,743 | 298.0 | 75 | none |
| FP16 + pre-collate | 3 | 5,473 → 6,726 | 298.0 | 75 | none |

* No RSS ≥ 20 GB (soft stop) or ≥ 22 GB (hard stop); no sustained memory-pressure event; swap counters from `memory_pressure` showed no run-away growth during the trials.
* Peak RSS for the recommended config: 6.74 GB; peak MPS allocated: 298 MB; system free memory remained ≥ 74 %.
* Recurrent states stay on the policy device (CPU copies in the hot path wedge Metal); rollout capture buffers are the main CPU growth source, and pre-collation adds a bounded device-resident cache that is released when `ppo_update4_precollated` returns.
* Truncation bootstrapping: all 40 episodes/update truncated at the 180-step cap; `bootstrap_value_mean = -0.476136` (min/max recorded in `result.json`), no interrupted skips, 0 invalid actions, no silent opponent deck fallback (deck/cadence/opponent distributions in §F).

---

## F. Best combined configuration

**Recommended: original FP32 rollout/capture + pre-collated full-PPO chunks only.** No capture rewrite, no batched-actor integration, no FP16.

Training integrity — 3 consecutive 40-lane updates, `full_precollate_v4/result.json`:

| Metric | upd1 (warmup) | upd2 (warmup) | upd3 (full PPO) |
|---|---:|---:|---:|
| Rollout / PPO / total seconds | 78.3 / 11.1 / 89.4 | 82.1 / 11.6 / 93.7 | 77.6 / 23.1 / 100.8 |
| Episodes / steps | 40 / 7,188 | 40 / 7,188 | 40 / 7,188 |
| NaN count / non-finite loss / non-finite grad | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Failed optimizer steps / rollbacks | 0 / 0 | 0 / 0 | 0 / 0 |
| Actor / critic grad norm | 0.0 / 0.058 | 0.0 / 0.061 | 0.0192 / 0.0805 |
| Anchor gate / candidate / target / continue KL | 0.00259 / 0.00280 / 0 / 0 | 0.00267 / 0.00305 / 0 / 0 | 0.00344 / 0.00280 / 0.00544 / 0.000097 |
| Step gate / candidate KL | 0 / 0 | 0 / 0 | 0.000102 / 0.000782 |
| Pooled explained variance | 0.587 | 0.676 | 0.729 |
| Terminated / truncated / interrupted | 0 / 40 / 0 | 0 / 40 / 0 | 0 / 40 / 0 |
| Invalid actions | 0 | 0 | 0 |
| Deck distribution | 8 decks, hog_mirror 10 + anti/meta/counter mix | same balanced mix | pekka 5, lava 5, mortar 5, beatdown 6, log_bait 4, evo_mk 3, anti_spam 2, hog_mirror 10 |
| Cadence / opponent mix | 20×500 + 20×250; 16/12/8/4 | same | same |
| Trunk drift vs v80 | 0.0 | 0.0 | 0.0 |
| RSS / MPS end | 3,414 / 271 MB | 5,456 / 271 MB | 6,743 / 298 MB |

Throughput improvement vs matched FP32 baseline (update 3, full PPO):

| Phase | Baseline | Best | Improvement |
|---|---:|---:|---:|
| Rollout | 76.72 s | 77.62 s | **−1.2 %** (noise / slightly slower) |
| PPO update | 35.52 s | 23.15 s | **+34.8 % faster** |
| Complete iteration | 112.24 s | 100.78 s | **+10.2 % faster** |

With FP16 additionally enabled the corresponding numbers are −0.7 % / +35.4 % / +10.7 %, i.e. no meaningful gain over B alone; not worth the drift or the precision-divergence risk.

---

## G. Reproducible commands

```bash
cd /Users/dhruveshgujar/Desktop/ClashRoyaleSeries/Slash_royale_phase0
# branch is stage1-throughput; .venv symlink and refs symlink are read-only inputs

# 0. Preflight (checkpoint hashes, strict load, fingerprints, cadence)
PYTHONPATH=. .venv/bin/python scripts/stage1_preflight.py

# 1. Controlled 3-update 40-lane trials (tag = disposable output directory)
PYTHONPATH=. .venv/bin/python -m hog26.stage1_pipeline --mode full \
  --tag full_baseline_fp32 --opts none --lanes 40 --max-steps 180 --updates 3
PYTHONPATH=. .venv/bin/python -m hog26.stage1_pipeline --mode full \
  --tag full_precollate_v4 --opts precollate --lanes 40 --max-steps 180 --updates 3
PYTHONPATH=. .venv/bin/python -m hog26.stage1_pipeline --mode full \
  --tag full_fp16 --opts fp16 --lanes 40 --max-steps 180 --updates 3
PYTHONPATH=. .venv/bin/python -m hog26.stage1_pipeline --mode full \
  --tag full_fp16_precollate --opts fp16,precollate --lanes 40 --max-steps 180 --updates 3

# 2. Deterministic equivalence checks (small smoke, before the 40-lane runs)
PYTHONPATH=. .venv/bin/python -m hog26.stage1_pipeline --mode verify-capture \
  --tag verify_capture_v3 --lanes 2 --max-steps 20
PYTHONPATH=. .venv/bin/python -m hog26.stage1_pipeline --mode verify-precollate \
  --tag verify_precollate --lanes 2 --max-steps 20

# 3. Component benches
PYTHONPATH=. .venv/bin/python -m hog26.stage1_pipeline --mode batch-bench \
  --tag batch_bench_v2 --lanes 40 --max-steps 60 --repeats 10
PYTHONPATH=. .venv/bin/python -m hog26.stage1_pipeline --mode fp16-fidelity \
  --tag fp16_fidelity_v3 --lanes 40 --max-steps 320 --n-obs 10000 --batch 128

# 4. Regression tests (Phase 0 / 0.6)
PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_phase0_6_hardening.py tests/test_phase0_correctness.py
```

All artifacts are under `artifacts/stage1_throughput/<tag>/` (git-ignored). The original entrypoint remains available and unchanged: `PYTHONPATH=. .venv/bin/python -m hog26.phase2_run3 ...`.

---

## H. Exact Git commits and diff

* Base (immutable): `5c434d7862a8fcdd4cd1a48d235716ae4efdb757` — Phase 0.6 hardening.
* New branch: `stage1-throughput`.
* Implementation commit: `ed48b10d591cf166bf97c4cafe05132e12aa99b8` — `feat(stage1): controlled throughput harness with flagged optimizations` (adds `hog26/stage1_pipeline.py`, `scripts/stage1_preflight.py`, `scripts/stage1_debug_*.py`; 7 files, 1,738 insertions).
* Report commit: `97a6713e9e3329dba4365fcbc99f2e77a97b31c3` — `docs(stage1): throughput report and GO recommendation`.
* Final documentation commit: current `HEAD` — replaces the placeholder commit IDs above with these exact IDs.

Diff summary (implementation commit vs base):

```
 hog26/stage1_pipeline.py        | 1400 +++++++++++++++++++++++++++++++ (new)
 scripts/stage1_preflight.py     |  105 +++++++++++++++++++++ (new)
 scripts/stage1_debug_actions.py |   25 +++++ (new)
 scripts/stage1_debug_capture.py |   27 +++++ (new)
 scripts/stage1_debug_ppo_chunk.py|  40 ++++++ (new)
 scripts/stage1_debug_resolve.py |   26 +++++ (new)
 scripts/stage1_debug_shapes.py  |   23 +++++ (new)
```

No existing tracked source file was modified: `hog26/finetune_everlight.py`, `hog26/phase2_run3.py`, all tests and `pyproject.toml` are byte-identical to the approved commit. All optimizations live behind flags in the new harness, so rollback is a flag change (or simply using the original entrypoint). Use `git diff 5c434d7..HEAD --stat` for the authoritative diff.

---

## I. Checkpoint integrity confirmation

Re-hashed after all experiments:

| File | SHA-256 | Status |
|---|---|---|
| `refs/.../v15-general-il100-kl5e-2-v80.pt` | `39e3a6e9929227aea0ad9841c5aa050ac10fa0061b8aa969708331a0f73adf12` | unchanged |
| `.../Everlight_phase2_run2/upd_075.pt` | `b409baababc28a1b9f9a9765c07a1ea79586c8a74cb627f38975ca45b6cb3763` | unchanged |

Both loaded strictly in every trial; no checkpoint was saved to a production path and no live process was touched. Frozen-trunk drift was exactly `0.0` in every recorded update of every trial, confirming the trunk stayed byte-identical to v80. No new checkpoint was deployed.

---

## J. GO / HOLD recommendation for Stage 2

**GO — conditional on shipping only Optimization B.**

Stage 1 success criteria:

1. Three consecutive controlled 40-lane updates — **met** (baseline, pre-collate, FP16, FP16+pre-collate each completed 3/3).
2. No unexplained NaNs / non-finite gradients — **met** (0 in every update).
3. Correct truncation bootstrapping — **met** (40/40 truncated, finite bootstrap values, no interrupted skips).
4. No silent opponent deck fallback — **met** (exact 16/12/8/4 opponent mix and 8-deck distribution).
5. No frozen-trunk drift — **met** (0.0 everywhere).
6. No unacceptable FP16 divergence — **met** by rejecting FP16 despite small drift.
7. Memory stable — **met** (≤6.74 GB RSS, 298 MB MPS, ≥74 % free memory, no guard).
8. Reproducible improvement in complete update throughput — **met**: PPO −34.8 %, total iteration −10.2 % with identical rollout.

**HOLD items (do not carry into Stage 2):** capture/copy rewrite A (40-lane correctness regression), batched actor/opponent forward C (small standalone gain, no integrated benefit), FP16 inference D (no end-to-end gain, non-zero drift). These remain implemented behind flags for follow-up, not enabled. The frozen trunk, reward shaping, card tables, command delay, LSTM freeze and opponent-learning scope are untouched.
