# AGENTS.md — Slash Royale (project-local)

This file adds project-local rules on top of the global agent policy in
`~/.config/opencode/AGENTS.md` (which remains in force, including its model
routing and Splash auto-start rules). It does not replace any global rule.

## Conductor / Ultra Mode workflow

Run `/ultra <goal>` (or select the `conductor` agent) to execute the full
pipeline end-to-end:

1. **Plan** — Conductor inspects the repo read-only (loading the `worktree-ops`
   skill) and writes `.opencode/state/PLAN.md`: small, independent, verifiable
   tasks with explicit **File Ownership**, **Dependencies**, acceptance
   criteria, and verification commands. If the main working tree is dirty, stop
   and report the dirty files before starting.
2. **Build** — Conductor runs `.opencode/scripts/worktree.sh init-goal <goal-slug>`
   to create/check out `ultra/<goal-slug>` from current HEAD (never mutate `main`
   directly), then for each ready task runs
   `.opencode/scripts/worktree.sh create <task-slug> ultra/<goal-slug>` and
   delegates to a `builder` with the exact `WORKTREE_PATH`, `TASK_BRANCH`,
   ownership, dependencies, acceptance criteria, and test commands. Builders may
   run in parallel **only when owned files do not conflict** and never more than
   **3 concurrent `@builder` subagents**. Conductor **never edits application
   source**; its only writable path is `.opencode/state/**`.
3. **Merge** — Completed task branches are merged sequentially into
   `ultra/<goal-slug>` with `.opencode/scripts/worktree.sh merge <task-slug>
   ultra/<goal-slug>` (`--no-ff`). On conflict the script aborts, prints the
   conflicting files, and exits non-zero; spawn a single `builder` inside a fresh
   worktree (or rebase the task branch onto the integration branch) to resolve
   cleanly and re-run tests — never discard work or force-resolve silently.
4. **Verify** — On the combined `ultra/<goal-slug>` branch, Conductor loads the
   `verify` skill and runs the repository's real checks (ruff lint, compileall
   syntax gate, pytest, `scripts/check_env.py`, `scripts/smoke_test.py`,
   `uv build`). Exact commands, exit codes, and failing output are recorded.
5. **Review** — The full integration `git diff` (against the base branch) goes
   to BOTH `reviewer-code` and `reviewer-design` in parallel. If either returns
   `FAIL`, the `prepare-pr` skill triages blocking vs non-blocking feedback, fixes
   ONLY blocking issues (via `builder`), re-verifies, and re-reviews. **Hard cap:
   2 review rounds**; if still failing, stop and report blockers.
6. **Subtract** — After both reviewers return `PASS`, the `subtractor` removes
   dead code, unnecessary flags/optional args, shallow pass-through wrappers,
   and over-engineering, then `verify` is re-run.
7. **Cleanup & Record** — After merge + verify + review + subtractor pass,
   Conductor cleans every merged task worktree with
   `.opencode/scripts/worktree.sh cleanup <task-slug>` (confirm with
   `worktree.sh status`), logs task branches, merge SHAs, verify runs, reviewer
   verdicts, and subtraction changes in `.opencode/state/REVIEW_RECORD.md`, and
   leaves the verified result committed on `ultra/<goal-slug>` ready for the
   owner. **Never merge into `main`/`master` or `git push` without explicit owner
   approval.** `.opencode/worktrees/` is ephemeral and gitignored.

## Available subagents (project-local, `.opencode/agents/`)

| Agent | Mode | Model | Role |
|-------|------|-------|------|
| `conductor` | primary | `opencode-go/deepseek-v4.1-flash` | Orchestrator; delegates only, edits only `.opencode/state/**` |
| `builder` | subagent | `opencode-go/deepseek-v4.1-flash` | Scoped implementation + focused tests; follows existing abstractions |
| `reviewer-code` | subagent | `opencode-go/glm-5.3-flash` | Read-only blocking-only correctness & test-quality reviewer (PASS/FAIL) |
| `reviewer-design` | subagent | `google/gemini-3.8-flash` | Read-only first-principles architecture/security reviewer, different model family (PASS/FAIL) |
| `subtractor` | subagent | `opencode-go/deepseek-v4.1-flash` | Anti-overengineering / simplification pass; re-runs tests |

Models are defined in each agent's frontmatter
(`.opencode/agents/<agent>.md` → `model:`). Swap a model there (or override
`agents.<id>.model` in `opencode.jsonc`).

## Source of truth

- **Tests and `.opencode/state/REVIEW_RECORD.md` are the source of truth**, not
  agent summaries. A change is not "done" unless the verify skill actually ran
  the checks and exited 0, both reviewers returned `PASS` on the final diff, and
  the subtraction pass re-verified green.
- Never claim a check passed unless it was executed in this session; report exact
  commands, exit codes, and failing output.
- Never skip a failing check, weaken tests to pass, or accept a builder's word
  as verification.
- Preserve pre-existing uncommitted user changes; never use destructive git
  commands (`git push`, `git reset --hard`, `git clean`, force operations).
- Project guardrails live in `opencode.jsonc` (`permissions`): safe read/test/
  git-diff and worktree/merge commands are auto-allowed, `git push`/deploys and
  merges into `main`/`master` and `git branch -D` ask, destructive commands are
  denied.
- Parallel Conductor work uses git worktrees via `.opencode/scripts/worktree.sh`
  (`init-goal`, `create`, `status`, `merge`, `cleanup`) and the `worktree-ops`
  skill. Task worktrees live under `.opencode/worktrees/<task-slug>` (gitignored,
  ephemeral; symlinks the root `.venv` and copies local `.env*` files for test
  isolation). Builders must work only inside their assigned `WORKTREE_PATH`,
  commit to `TASK_BRANCH` (`ultra-task/<task-slug>`), and return branch/SHA/files/
  test evidence. Final verified work stays on `ultra/<goal-slug>`.

## Repository verification facts (verified in this workspace)

- Runtime: Python 3.12 via `.venv/bin/python`; package `hog26`; pytest config in
  `pyproject.toml` (`testpaths = ["tests"]`); ruff config (`line-length = 120`,
  `target-version = "py312"`).
- `.venv` currently has pytest 9.2.0; `ruff` is declared in the `dev` extra but
  is not installed in `.venv` — `verify` marks lint as `BLOCKED` (not PASS) until
  installed (`uv pip install -e ".[dev]"`). No static type checker is configured;
  CI's syntax gate is `compileall`.
- CI (`.github/workflows`) and Makefile commands: `.venv/bin/python -m compileall -q hog26 scripts tests`,
  `.venv/bin/python -m pytest -q` (`make test`), `.venv/bin/python scripts/check_env.py`,
  `.venv/bin/python scripts/smoke_test.py` (`make smoke`), `make check` = test + smoke.

## Existing repository rules (from CONTRIBUTING.md / global AGENTS.md)

- Never commit `artifacts/` or `refs/` (gitignored); trained weights go to
  GitHub Releases.
- No personal machine state in code; use env vars or repo-relative paths.
- Deck changes go through `hog26/deck.py` and update `tests/test_deck.py` in the
  same change.
- New training runs need a gate, not just a win rate.
- Global routing policy (`~/.config/opencode/AGENTS.md`) still applies: local
  Splash agents are sequential and require the preflight/model check before
  delegation; this project's conductor pipeline uses the explicit models above.
- `.opencode/state/` is runtime workflow state and is gitignored by default.
