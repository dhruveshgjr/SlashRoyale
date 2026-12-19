# SlashRoyale

[![CI](https://github.com/dhruveshgjr/SlashRoyale/actions/workflows/ci.yml/badge.svg)](https://github.com/dhruveshgjr/SlashRoyale/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Classic 2.6 Hog Cycle bots for Clash Royale, built on the
[RoyaleGym](https://github.com/RoyaleGym/RoyaleGym) stack: behavior cloning
from pro replays, PPO fine-tuning with anti-collapse gates, a FirstLight_CR
policy bridge, and live play through [RoyaleBot](https://github.com/RoyaleGym/RoyaleBot).

> **Unofficial research project.** Not affiliated with, endorsed by, or
> sponsored by Supercell. Provided for education and simulation research.
> Live automation may violate the game's Terms of Service — use at your own
> risk, and prefer simulation (`--dry-run` / `--check`) for development.

## Results snapshot

From a full research cycle (details in [`docs/PROGRESS.md`](docs/PROGRESS.md)):

| Policy | Suite win rate | Cards/game | 8-card gate |
|---|---:|---:|---|
| bc_v3 (calibrated clone, sampled decode) | 95% (19–1–0, 20 games) | 38.9 | ✅ PASS |
| ppo_v3 early snapshot | 95% | 34.6 | ❌ Fireball collapse |
| ppo_v3 final | 95% | 31.1 | ❌ Fireball collapse |

The headline lesson, documented in [`docs/PROGRESS.md`](docs/PROGRESS.md):
PPO raised crowns while silently collapsing Fireball usage — reward alone
does not protect deck health, so every fine-tune here is gated on per-card
usage, not just wins.

## Quickstart

Requires Python 3.11+ (3.12 tested) and [`uv`](https://docs.astral.sh/uv/)
(or pip). Apple Silicon (MPS) is supported; CPU works everywhere, CUDA is
untested.

```bash
git clone https://github.com/dhruveshgjr/SlashRoyale.git
cd SlashRoyale

uv venv --python 3.12
uv pip install -e ".[dev]"        # core: royalegym stack + torch
# optional extras:
#   .[live]        RoyaleBot live play        .[firstlight]  FirstLight bridge deps
#   .[replay-crawl] polars / HF replay downloads

uv run python scripts/check_env.py   # writes artifacts/env_report.json
uv run python scripts/smoke_test.py  # one random-vs-random battle → artifacts/first_battle.msgpack
uv run pytest                        # deck-contract unit tests
```

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs exactly
these steps on every push and pull request.

## The deck

Classic 2.6 Hog, in engine spelling (`hog26/deck.py` is the single source
of truth; replay-dataset slugs live next to it):

```
HogRider, Musketeer, IceGolemite, Cannon, Fireball, Log, Skeletons, IceSpirits
```

The exact 2-Evo environment used for training/eval/live
(`Evo Cannon + Evo Skeletons`) is `hog26/env26.py:build_env_26`.

## Workflows

### 1. Behavior cloning (bc_v3 recipe)

```bash
# scan the IL_Replay corpus for winning Classic-2.6 sides, build shards,
# train (MPS or CPU), calibrate the NOOP gate to human cadence
.venv/bin/python -m hog26.build_bc_v3
.venv/bin/python -m hog26.train_bc_v3 --device mps   # --device cpu works too; see docs/AUDIT.md
.venv/bin/python -m hog26.calibrate_bc_v3

# strict 8-card health gate: 20 games vs random/defend/push/patient bots
.venv/bin/python -m hog26.eval_bc_v3 --policy artifacts/bc_v3/policy_cal
```

### 2. PPO fine-tuning (ppo_v3/v4)

```bash
.venv/bin/python -m hog26.train_ppo_v3 --help   # KL-anchored to bc_v3, per-card collapse monitor
.venv/bin/python -m hog26.train_ppo_v4 --help   # v4: abort gates + throughput fixes (docs/PROGRESS.md)
```

> ⚠️ Train long runs only after reading the ppo_v3 post-mortem in
> `docs/PROGRESS.md` — an alert-only collapse monitor lets a bad run burn
> 9M steps. Prefer the v4 recipe's auto-abort gates.

### 3. Live play (RoyaleBot + phone)

```bash
# offline validation first — no phone needed
.venv/bin/python -m hog26.play_live --bot artifacts/live_bot/bc_v3 --mode sampled --check

# real match (patched RoyaleBot APK installed, phone attached, game open)
.venv/bin/python -m hog26.play_live --bot artifacts/live_bot/bc_v3
# FirstLight policies: --bot firstlight:specialist2 | general | everlight (see Optional references)
```

#### Keeping every match for training

Add `--record-matches` to store **every battle as its own JSONL** inside the
project (default `artifacts/matches/`). No value needed — pass a path to
override it:

```bash
.venv/bin/python -m hog26.play_live --bot artifacts/live_bot/bc_v3 \
  --mode sampled --auto-requeue --record-matches
```

With `--auto-requeue`, the match-end screen's yellow **Play Again** button is
calibrated in `artifacts/requeue_profile.json` and preferred over **OK**, so a
ladder match restarts directly instead of routing back through the lobby. The
blue OK / lobby Battle buttons remain as fallbacks. To re-calibrate the button
positions/colors for a different phone or layout, run
`.venv/bin/python -m hog26.auto_requeue --calibrate` and follow the prompts
(it includes the Play Again step).

#### Hero ability (Trusty Turret)

`--hero-abilities` opts in to an async ADB tapper for Hero Musketeer's ability.
It is OFF by default; every tap uses the strict `adb -P 5039` argv and is
blocked outside a battle. With a FirstLight brain (`--ability-mode auto|brain`)
the model's native `activate_ability` emission fires it; otherwise local
tactical rules (tank/crowd/defender, or a 10 s ready timeout so a lone Hero
never wastes the one-shot ability) do. The ability costs 3 elixir.

Calibrate once while the Hero ability button is visible on a battle screen:

```bash
.venv/bin/python -m hog26.hero_ability --calibrate
# or reuse a saved battle screenshot (no live capture needed):
.venv/bin/python -m hog26.hero_ability --calibrate \
  --screenshot artifacts/requeue_calib/musketeer_ability_annotated.png
```

The button is auto-detected (magenta cost badge + cyan ring, bottom-right above
the card row), so pressing Enter at the coordinate prompt accepts the real
button position. Coordinates/RGB go to `artifacts/ability_profile.json` and the
verified crosshair overlays to `artifacts/requeue_calib/*_annotated.png` —
check that the crosshair sits on the turret button, not on the Hero unit. A
manual coordinate far from the detected button logs a warning.

Layout:

```
artifacts/matches/
  index.jsonl              summary per battle: outcome, our seat, winner, crowns, ticks
  matches/<id>.jsonl       raw frames + detailed decision records for each battle
  losses/<id>.jsonl        links to the battles we lost (study-the-defeats folder)
  matches/<id>.partial.jsonl   left only if the game was interrupted mid-battle
  training/decisions.jsonl one rich row per play — ready for a custom trainer
```

Each recorded play carries its decision context: both players' hands, decks,
elixir, cycle, next card, crowns, tower HP, and the unit/spell/overtime state,
plus a `play_result` line telling you whether the engine actually made the
play. The index tags every battle with the seat you played on, so wins and
losses are labelled correctly even when seats swap under auto-requeue.

`--record-session <path>` still works for the legacy single-file log. Games
already recorded that way can be converted into the same per-match layout:

```bash
.venv/bin/python scripts/split_sessions.py artifacts/*_live.jsonl
# seat is inferred per match from which player's hand held your plays; override with --team 0|1
```

#### Training on the recorded matches

```bash
# detailed per-decision dataset (always written) + BC shards from those games
.venv/bin/python -m hog26.build_shards_from_matches --out artifacts/bc_live
# only learn from wins/losses, cap the games, or point train_bc_v3 at the result
.venv/bin/python -m hog26.build_shards_from_matches --only wins --matches 150 --activate
.venv/bin/python -m hog26.train_bc_v3 --device cpu
```

The decisions dataset is `artifacts/matches/training/decisions.jsonl` (see its
`summary.json`): per play it records the exact hand, deck, elixir, cycle, next
card, crowns, tower HP and board counts at that tick, whether the play was
actually made, and the match result label. The shards let the existing BC
trainer learn from your own games; note the live logs contain only your plays,
so the replayed board has no opponent actions (the decisions export keeps the
real enemy state from the frames).

## Repository layout

```
hog26/        The codebase: deck/env contracts, BC dataset+trainers,
              PPO trainers, decoders (sampled/sharp/factorized),
              evaluators, FirstLight bridge, live player, standalone video editor
scripts/      check_env.py · smoke_test.py · bench_throughput.py · bench_torch.py
tests/        fast unit tests (no simulator/torch needed)
docs/         AUDIT.md (env/compat audit) · PROGRESS.md (cycle log) · STAGE3_PLAN.md
artifacts/    generated — gitignored (replays, checkpoints, logs; ~59 GB locally)
refs/         optional read-only upstream clones — gitignored (see below)
```

## Optional references (`refs/`)

Only the FirstLight bridge / fine-tuner needs these; everything else runs
simulation-only from PyPI. Clone them if you want live FirstLight play:

```bash
mkdir -p refs
git clone https://github.com/Jaasssoooonnnnn/FirstLight_CR refs/FirstLight_CR
git clone -b yes-delay https://github.com/Jaasssoooonnnnn/FirstLight_CR refs/FirstLight_CR_yes_delay
git clone https://github.com/RoyaleGym/RoyaleBot refs/RoyaleBot   # live play
```

## Artifacts & checkpoints policy

`artifacts/` is **never committed**: it holds tens of GB of replays, shard
caches, checkpoints, logs, and signed APKs. Trained weights belong in
GitHub Releases. Accordingly, `.gitignore` hard-denies `*.pt/*.ckpt`,
keystores, and signing material — please keep it that way. If you fork and
train, your `artifacts/` stays local by default.

## Development

```bash
uv run pytest -q                 # unit tests
uv run python -m compileall hog26 scripts
make setup && make check         # uv venv + install, then tests + smoke battle
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for branch/PR conventions and the
never-commit list. Background and compatibility notes (macOS/MPS gotchas,
version pins, float64-on-MPS traps) are in [`docs/AUDIT.md`](docs/AUDIT.md).

## License

MIT — see [LICENSE](LICENSE). Upstream projects (RoyaleGym, RoyaleBot,
FirstLight_CR, ClashAI) keep their own licenses; `refs/` clones are not
redistributed here.
