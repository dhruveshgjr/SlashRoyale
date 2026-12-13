# Contributing

Thanks for stopping by. SlashRoyale is a research codebase that happens to
be public — contributions that keep it reproducible are very welcome.

## Setup

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
uv run pytest -q
uv run python scripts/smoke_test.py
```

## Rules of the road

- **Never commit `artifacts/` or `refs/`** — both are gitignored on purpose
  (tens of GB, checkpoints, APKs, signing keys). Trained weights go to
  GitHub Releases, not the tree. The `.gitignore` deny-list (`*.pt`,
  `*.keystore`, `*.pem`, …) is load-bearing; don't weaken it.
- **No personal machine state in code**: no absolute home paths, no device
  serials, no usernames. Use env vars (`ANDROID_SERIAL`, `ADB_BIN`, …) or
  repo-relative paths — see `hog26/recording/start_mirror.sh` for the pattern.
- **Deck changes go through `hog26/deck.py`** — it is the single contract
  between the scanner, simulator, trainers, and live bot. Update
  `tests/test_deck.py` in the same PR.
- **New training runs need a gate, not just a win rate.** Follow the
  bc_v3/ppo_v3 lesson in `docs/PROGRESS.md`: per-card usage + an abort rule,
  evaluated before any long run.
- Keep PRs scoped: one concern per PR, conventional-commit style subjects
  (`feat(hog26): …`, `fix(recording): …`, `docs: …`), and say what you ran
  to verify (pytest/smoke output) in the PR description.

## Reporting issues

Open an issue with: OS/arch, Python version, `scripts/check_env.py` output,
the exact command, and the tail of the failure. For live-play issues, note
whether `--check` passes offline — that splits sim bugs from device bugs.
