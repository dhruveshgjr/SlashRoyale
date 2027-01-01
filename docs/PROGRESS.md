# Goal — Path B: fix BC (bc_v3) on the exact 2-Evo env, pass 8-card gate, export live, stage ppo_v3

Throw away `ppo_v2_league` (corner-spam). Do NOT resume from it. STOP at Step 5.

## Completed Sections
- [x] Step 1: bc_v2 root-cause check (see below).
- [x] Step 2: build bc_v3 dataset (EVO_CARDS_26 everywhere) + train + calibrate NOOP bias.
- [x] Step 3: strict 8-card health gate (20-game eval, 4-bot suite) — **PASSED**.
- [x] Step 4: export artifacts/live_bot/bc_v3 + verify play_live --bot (offline `--check` OK).
- [x] Step 5: stage hog26/train_ppo_v3.py (NOT launched; ppo_v2_league guard verified).

## Step 1 findings (bc_v2 root cause)
- `diag_bc_v2.py` tested UNCALIBRATED bc_v2: ~71 cards/game, Fireball 0, Musketeer 1–4,
  Cannon 268–271 across diverse tiles ((3,13),(9,9),(14,13)).
- Root cause chain:
  1. `train_bc_v2 --play-weight 400` inverted the play/NOOP gate (argmax_noop_rate 0.42).
  2. Sharp `threshold_0.25` joint argmax degenerated to 1–3 elixir cheap-card spam.
  3. Fireball/Musketeer dilution: joint argmax cannot pick cards whose mass is spread
     over all arena tiles; tile-max Fireball 0.0 vs slot-mass 0.19 at ≥4 elixir.
- **CONFIRMED this session** (`artifacts/bc_v2/diag_bc_v2_cal.json`): bc_v2_cal (+4.0 bias)
  at ≥4 elixir, joint argmax, 10 games vs defend: Fireball **0**, Musketeer **1**,
  hi-elixir tile-max Fireball 0.0 / Musketeer 0.0053 (slot mass 0.17) → DILUTION CONFIRMED.
  Factorized (slot-marginal) decode on the same artifact: Fireball **17**, Musketeer **74**
  → dilution is a decoder artifact, not missing knowledge.
- Fix for bc_v3: correct play weight (5.0) + **sampled decoding** (immune to tile dilution),
  with a baked NOOP-bias calibration for human cadence.

## Step 2 — bc_v3 dataset / train / calibrate
- Dataset: full clean cannon+skeletons winner pool, 2,576 candidates → 2,143 winning sides,
  917,246 rows (clean 2-Evo env, `EVO_CARDS_26`), built in 306 s (`build_v3.json`).
- Train: 6 epochs on MPS, play_weight 5.0, best epoch 6, val NLL 0.8404 (`train_v3.json`
  and `train_log.txt` correspond to `artifacts/bc_v3/policy`). The alternative
  `policy_musk` (Musketeer-boosted) under-fired Fireball and was rejected.
  Train time 625.8 s (~10.4 min, well inside 20–30 min budget).
- Calibration: `hog26/calibrate_bc_v3.py` bakes `head.noop.bias += 0.6` into
  `artifacts/bc_v3/policy_cal` (= `bc_v3_cal`); decoder = royalelearn masked sampling.
  Verified equivalence: `policy_cal` bias 0 ≡ `policy` runtime bias 0.6.
- All BC/eval/PPO/live code paths use `EVO_CARDS_26 = (Cannon, Skeletons)`.

## Step 3 — strict 8-card gate (PASSED, `artifacts/bc_v3/eval_bc_v3.json`)
Command: `.venv/bin/python -m hog26.eval_bc_v3 --policy artifacts/bc_v3/policy_cal`
20 games (5/bot, both seats), sampled decoder, exact 2-Evo env.

| bot | W–L–D | win | cards/game |
|---|---|---|---|
| random | 5–0–0 | 100% | 35.8 |
| defend | 5–0–0 | 100% | 42.2 |
| push | 5–0–0 | 100% | 31.6 |
| patient | 4–1–0 | 80% | 46.0 |
| **overall** | **19–1–0** | **95%** | **38.9** |

Per-game play counts (ALL 8 cards): Hog 4.10, Musketeer 3.10, IceGolem 6.55,
Cannon 3.65, Fireball 2.55, Log 5.45, Skeletons 6.55, IceSpirits 6.95.
Top tiles: Cannon (8,9)/(9,9)/(8,13)/(9,13) — mid-arena pulls; Musketeer
(9,13)/(8,9)/(9,9) — no bridge-corner collapse; Fireball spread across late tiles;
HogRider (16,14)/(1,14) — correct bridge placements. No single-corner collapse.

Gate checks: Cannon ≥2.5 ✓, Musketeer ≥2.5 ✓, Fireball ≥1.0 ✓,
cards/game 35–48 (38.9) ✓, no tile collapse ✓ → **ALL PASS**.

## Step 4 — live export
- `artifacts/live_bot/bc_v3/` = copy of `policy_cal` (calibrated artifact).
- `hog26/play_live.py` already supports `--bot`; verified offline:
  `.venv/bin/python -m hog26.play_live --bot artifacts/live_bot/bc_v3 --mode sampled --check`
  → bridge loads, 2 synthetic plays, p50 0.49 ms. Legacy hardcoded win-rate messages
  were replaced with accurate, generic ones.
- **Live command (3 games on Redmi):**
  `.venv/bin/python -m hog26.play_live --bot artifacts/live_bot/bc_v3`

## Step 5 — ppo_v3 (COMPLETED 2026-12-10; do NOT re-run as-is)
- `hog26/train_ppo_v3.py`: clean init + KL reference = `bc_v3_cal`; no `ppo_v2_league`
  read path (guard verified: both `--root-dir` and `--init-bc` reject that string).
- KL anchor config as staged: coef 0.8→min 0.05, budget 0.05→0.15 over 4M steps, backoff 0.02.
- `ANTI_SPAM_FIELD_DECKS`: Hog Mirror ×2, PEKKA bridge spam ×2, Mega Knight,
  Valkyrie/Bowler splash, LavaLoon, Log Bait (all names verified in 143-card catalogue).
- Per-card usage monitor every 25 iters → `artifacts/ppo_v3/card_usage.jsonl`; collapse
  thresholds aligned to spec: Cannon < 1.5, Musketeer < 2.0, Fireball < 0.5.
- MPS `synchronize()/empty_cache()` every 10 iters; 420 min / 9M steps default.
- **A full run was already executed**: 9,001,448 env steps / 548 iters / 8504.8 s wall,
  `stop_reason=completed`, final checkpoint `artifacts/ppo_v3/run/checkpoints/000006698752`.
  `artifacts/live_bot/ppo_v3_best` is the ladder snapshot at iter 82 (~1M steps).
- Strict 8-card gate replayed on both (same 20-game suite as bc_v3):
  | policy | win | cards/g | Cannon | Musketeer | Fireball | gate |
  |---|---|---|---|---|---|---|
  | bc_v3_cal (start) | 95% | 38.90 | 3.65 | 3.10 | 2.55 | PASS |
  | ppo_v3_best (iter 82) | 95% | 34.55 | 3.95 | 3.30 | 0.95 | FAIL |
  | ppo_v3_final (iter 548) | 95% | 31.10 | 2.80 | 4.55 | 0.20 | FAIL |
  Reports: `artifacts/ppo_v3/eval_best.json`, `artifacts/ppo_v3/eval_final.json`.
- Root cause of the Fireball regression: the KL anchor was relaxed too far
  (`imitation/bc_kl/lambda` 0.8→0.05, `budget` 0.05→0.15), so PPO drifted off the healthy
  clone. Fireball `card_play_rate` fell 0.0187→0.0015 (`card_play_frac` 0.067→0.002):
  probability collapse — reward (`env/crown_diff`) is positive (+0.14→+0.23) but does not
  single out Fireball, and `env/elixir_leak_frac` fell to ~0, so fewer/cheaper plays win in
  sim. `policy/tile_top1_share` rose 0.052→0.071 and HogRider concentrated 65–70% of plays
  onto one bridge tile. The monitor correctly flagged `CARD COLLAPSE` in 13/21 windows
  (Fireball) but was **alert-only**, so the run continued for the full 9M steps. The ladder
  gate also starved (303 `gate_starved` alarms, 12 consecutive failures), so late checkpoints
  were never admitted — "best" is the early iter-82 snapshot.
- Health: RSS peak 1.25→1.54 GB, VRAM 0 on MPS, 0 NaN trips, 0 worker restarts — normal.
- Per user decision: **do NOT launch a second 9M-step run**; diagnose first. A future
  unattended run needs an abort gate (e.g. two consecutive collapsed windows), not just alerts.

## Files created / changed this session
- `hog26/bc_v3_tools.py`, `hog26/diag_bc_v3.py`, `hog26/eval_bc_v3.py`,
  `hog26/calibrate_bc_v3.py`, `hog26/train_ppo_v3.py` (new).
- `hog26/play_live.py` (accurate decoder messages only).
- `PROGRESS.md` (this file).
- Artifacts: `artifacts/bc_v3/policy_cal/`, `artifacts/bc_v3/calibration.json`,
  `artifacts/bc_v3/eval_bc_v3.json`, `artifacts/bc_v3/*sweep*.json`,
  `artifacts/bc_v2/diag_bc_v2_cal.json`, `artifacts/live_bot/bc_v3/`.

## Verification
- `play_live --check` passed; `--auto-reconnect` confirmed present and default-on
  (implemented in `hog26/play_live.py`, not newly added this session).
- `train_ppo_v3 --help`, import, threshold constants and forbidden-path guards verified.
- No second training run launched; `ppo_v2_league` untouched.

## Live crash diagnosis (Redmi <device-serial>)
- `adb logcat -d -b crash` (no device attached at diagnosis time; buffered entries from
  12-10 15:57 / 16:19 / 16:38, process uptime 117–164 s) shows the patched APK
  `nullsroyale.rel.free` aborting on its own `Mainloop` native thread:
  `JNI DETECTED ERROR IN APPLICATION: java_class == null in call to GetStaticMethodID`.
  Every frame is in Android ART (`libart.so`) or the game's own `/data/app/.../lib/arm64/libg.so`.
- This is a **game-side native JNI bug at battle teardown**, not a Python/RoyaleBot fault.
  RoyaleBot only ever sends `play` messages (`GameLink.send_play`); `--viser` publishes frames
  to a local in-process `Publisher`; on `game_over` `bridge.step()` returns None and the
  launcher just prints `battle over`. There is no post-battle command from our side.
- `connection ended: the game link closed the connection` is the *consequence*: after the
  app force-closes, `GameLink._recv_exact` sees EOF and raises `ConnectionError`, which
  `hog26/play_live.py` catches.
- Caveat: the phone was not attached when this was checked, so the log entries are historical
  and `libg.so` is un-symbolicated; a fresh instrumented run would be needed to prove there
  is no correlation with a specific in-battle play.
- `hog26/play_live.py` already has `--auto-reconnect` / `--no-auto-reconnect`
  (`BooleanOptionalAction`, default True): it catches `ConnectionError`/`OSError`, waits
  1.5 s, re-forwards the link port, re-handshakes and re-attaches across app restarts.
  Verified with `--help` and `--bot artifacts/live_bot/bc_v3 --mode sampled --check`.

## ReviewManagerFactory crash fix (2026-12-11, decoder/PPO paused)
- Root cause: `ReviewManagerFactory` (and all Play Core review classes) are **absent from
  both** `nulls-royale.apk` and `nulls-royalebot.apk` (single `classes.dex`, no review
  strings) — not dropped by rb-build. Native `libg.so` still `FindClass`es them at battle
  end, gets null, clears the exception, then calls `GetStaticMethodID(null, ...)` → ART abort.
- Exact JNI signatures recovered from `libg.so` (signatures are built dynamically from
  `"("`, `")"`, `"L"+class+";"` fragments; verified by disassembly at `0x15a3adc` /
  `0x159ad98`): `ReviewManagerFactory.create(Context)ReviewManager` (static),
  `ReviewManager.requestReviewFlow()Task`, `launchReviewFlow(Activity,ReviewInfo)Task`,
  `Task.addOnCompleteListener(OnCompleteListener)Task`, `Task.getResult()Object`,
  `Task.isSuccessful()Z`, `OnCompleteListener.onComplete(Task)V`.
- Fix: no-op smali stubs for those 5 classes (+`ReviewManagerImpl`) in
  `artifacts/review_stub_smali/`; `create()` returns a stub manager whose flow methods
  return a stub `Task` that never fires its listener. Dex rebuilt via apktool 2.12.1 from
  the RoyaleBot APK's smali and transplanted into a copy of `nulls-royalebot.apk` (only
  `classes.dex` + signature changed; `libg.so`/`libroyalebot.so`/manifest identical hashes).
- Output: `artifacts/nulls-royalebot-noreviewcrash.apk` (sha256
  `d7a3f22b…51f2`), zipaligned + signed v1+v2+v3 with debug key
  `artifacts/debug.keystore` (alias `androiddebugkey`, passwords `android`) —
  `apksigner verify`/`zipalign -c` pass. Key differs from rb-build's ROYALEBO key, so
  install needs uninstall first. Installed on Redmi `<device-serial>` via RoyaleBot's adb
  server port 5039 (2026-12-11): uninstall + streamed install Success, cold launch OK
  (pid alive, `GameApp` resumed, crash buffer empty). Battle-end path still needs one
  user-played match to confirm end-to-end.

## Factorized decoder benchmark + ppo_v4 plan (2026-12-11, STOPPED pre-training)
- `factorized_tile_sharp` (`hog26/sharp_decode.py:189`): Bernoulli exact-P(play) gate ->
  card sampled from tile-marginal -> tile at temperature `tau_tile`. Fixed a staged-code
  bug before trusting results: illegal slots were given probability 1.0 in the marginal
  sampler (bogus tile-(0,0) plays, c/g 51). After the fix (`hog26/sharp_decode.py:263`):
- On `bc_v3_cal`, 40-game 4-bot suite (`artifacts/bc_v3/eval_factorized_tile.json`):
  sampled 95% / c/g 40.27; tau0.0 100% / 35.02; tau0.2 100% / 38.40; tau0.35 97.5% / 38.40.
  All taus pass the enumerated gate (Cannon/Musketeer/Fireball/c/g), but Hog right-lane
  top-tile share is 62-65% (sampled 47%), failing the staged >60% sub-check.
- Anti-deck suite (40g): sampled 87.5% vs tau0.0 80.0%, tau0.2/0.35 82.5% — factorized
  does NOT cleanly sweep. 50g H2H vs sampled: tau0.0 68% (34-16), tau0.2 62% (31-19),
  tau0.35 58% (29-21) (`eval_factorized_tile_tau02_tau035.json` for the latter two).
- Decision: wired `--mode factorized` (tau0.2 plugin) into `hog26/play_live.py` as opt-in;
  default stays `sampled`. `--check` passes for both.
- `ppo_v4` recipe designed, NOT launched: `artifacts/ppo_v4_plan.md`. Headlines: bc_v4
  mirror-augmented corpus (~4,286 sides, replay-level mirror), KL coef floor 0.5 +
  constant budget 0.06 + DemoBC regulariser (stock royaleimitate cannot weight `kl_card`
  alone — reporting-only split), 2-consecutive-window auto-abort, optimizer-throughput
  fixes (batch 2048 / 32 steps-per-iter / adam_eps 1e-6 vs v3's 6 steps and 43%
  eps-floor), opponent mix (0.50/0.35/0.15) with factorized opponent decode.

## HOLD: FirstLight_CR evaluation replaces bc_v4/ppo_v4 as next step (2026-12-11)
- User reported crash-free APK ran 7 live matches, 0 crashes; `bc_v3_cal` went 2W-5L live
  with blunders (Hog behind King, naked early Fireballs). `train_bc_v4` was **killed during
  shard packing** (no checkpoint; corpus intact: 6,475 mirror side-replays, 2,779,301 rows
  in `artifacts/bc_v4/`; restart is `hog26.train_bc_v4` from scratch ~30 min). `bc_v3` and
  the APK untouched (only bc_v3's packed shard *cache* was deleted to free disk; it
  regenerates on demand — policy artifacts untouched).
- Vanguard scan (`hog26/scan_replays_vanguard.py`): 5,683 additional clean winning
  Cannon+Skeletons sides (5,187 Ranked/pathOfLegend, zero tag overlap with 1115 set);
  capped at 1,350 all-level-16 ranked additions for bc_v4 train-time budget.
- **FirstLight_CR** cloned to `refs/FirstLight_CR`. Verified natively on this Mac via
  `native_runner.training.v4.serve_policy` (torch 2.15, after installing orjson/zstandard/
  sc-compression/pytest into .venv): specialist1 (step192), specialist2 (step616) and
  General (step460) load strict and act at ~21 ms/decision CPU (~42 ms MPS after warmup);
  Everlight only loads under `yes-delay` branch code (~105 ms first act, sha verified).
  Compatibility with RoyaleBot live frames: **YELLOW** — coordinates/tick scale match
  (50 ms ticks, milli-tile wire units), but adapter must synthesize events, placement
  masks, pending (deploy-delay) actions, native_data_global_id per entity, and handle the
  unknown-opponent-deck tracker; Hero Musketeer ability presses have no GameLink op.
  RoyaleGym stack is already at PyPI latest (0.1.36 / royalesim 0.1.68), so the
  0.1.35/0.1.65 upgrade is a no-op. Recommendation: wire a FirstLight adapter behind
  `--bot firstlight:<checkpoint>` (specialist2 first), validate in Training Camp with
  frame recording; keep bc_v4/ppo_v4 staged as fallback. STOPPED — nothing modified.

## FirstLight adapter wired (2026-12-11, STOPPED pre-ladder)
- `hog26/firstlight_bridge.py`: RoyaleBot-`Bridge`-compatible driver launching
  `native_runner.training.v4.serve_policy` (CPU) per alias — `specialist2`/`specialist1`/
  `general` from `refs/FirstLight_CR` on `main`, `everlight` from new clean worktree
  `refs/FirstLight_CR_yes_delay` (`origin/yes-delay` @ d29716d). `play_live.py` gained
  `--bot firstlight:<alias|path>` + `--record-session <path>` (JSONL frames+plays,
  `python -m hog26.firstlight_bridge --inspect-session <path>` summarizes hero/evo
  population + deploy ticks). bc_v3/bc_v4 corpus/APK untouched (mtimes verified).
- Adapter details: catalog (forms/specs/footprints/versions) extracted per tree in a
  throwaway subprocess; entities resolve `native_data_global_id` by summoned/evo/hero
  form candidates and are dropped+logged when unresolvable; placement masks via
  royalesim `TileActionParser.action_mask` on a Bridge-style `BattleState` (engine
  judges nulled as in `Bridge`), native-frame 32x18 with building subcell offsets;
  deploy `action_executed` events synthesized from new uids (own plays confirmed by
  hand change), pending plays block their slot + reserve elixir until hand change/60t;
  opponent deck = frame-reported or own-deck mirror (tracker needs both decks) —
  out-of-deck plays suppressed from tracker events, still shown as revealed;
  `deployment_runtime`/evolution runtime omitted (provenance contracts); ability
  outputs dropped+logged (no GameLink op). Serve errors restart the episode in-process
  and degrade that decision to WAIT — `step` never raises into the live loop.
- Offline `--check` (synthetic frames incl. unknown 16.635-era entity, team-1 and
  hero/evo unit spot-checks): specialist2 36 plays/6 cards p50 29.3 ms; general
  34/5 p50 29.3 ms; everlight 81/3 (spell-heavy on the static board) p50 31.5 ms;
  specialist1 32/6 p50 29.3 ms; all legal coords, 0 exceptions. Sampled `--check`
  regression still passes (37 plays, p50 0.49 ms). Next: 1-match Training Camp
  diagnostic with `--record-session`, then 3-5 live matches per alias.

## Live match capture and training-data workflow (2026-12-19)
- Added optional per-match JSONL recording, match/session splitting, and a builder
  that exports detailed decisions and BC shards from recorded matches. The README
  documents the CLI and output layout.
- Added opt-in Hero Musketeer ability support with calibration, plus live-play,
  FirstLight bridge, replay, and video-editor updates and focused regression tests.
- Validation: `.venv/bin/python -m pytest -q` — **81 passed**. The project smoke
  test could not run because this environment's virtualenv lacks `royalegym`;
  no live-device validation was performed.
