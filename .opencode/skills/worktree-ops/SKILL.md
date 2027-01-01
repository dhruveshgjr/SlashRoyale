# Worktree Ops — parallel `@builder` isolation for Conductor

Use this skill whenever the Conductor runs more than one independent task (or wants
isolation for a single task) in the Ultra Mode pipeline.

## Script

`.opencode/scripts/worktree.sh` is the single entrypoint. It always resolves paths
relative to the repository root, uses strict `set -euo pipefail`, and never discards
uncommitted work.

### Naming convention

- Goal / integration branch: `ultra/<goal-slug>` (created from current `HEAD` by `init-goal`).
- Task branch: `ultra-task/<task-slug>`.
- Worktree path: `.opencode/worktrees/<task-slug>` (gitignored, ephemeral).
- Slugs: `[A-Za-z0-9][A-Za-z0-9._-]*` — no slashes, no `..`.

### Commands

```bash
# 1) Before spawning any builder: clean main tree + create integration branch.
#    Requires the current working tree to be clean (no staged/unstaged/untracked changes).
.opencode/scripts/worktree.sh init-goal <goal-slug>
# stdout:
# INTEGRATION_BRANCH=ultra/<goal-slug>
# BASE_BRANCH=<branch>
# BASE_SHA=<sha>

# 2) Per ready task: create isolated worktree + bootstrap local env.
.opencode/scripts/worktree.sh create <task-slug> ultra/<goal-slug>
# stdout:
# WORKTREE_PATH=/abs/repo/.opencode/worktrees/<task-slug>
# TASK_BRANCH=ultra-task/<task-slug>
# INTEGRATION_BRANCH=ultra/<goal-slug>
# Bootstrap: symlinks root .venv (so worktree tests can use .venv/bin/python) and
# copies local-only .env / .env.* files (never tracked; .env.example excluded).

# 3) Inspect active worktrees + dirty/clean status.
.opencode/scripts/worktree.sh status

# 4) After builder commits on its TASK_BRANCH, merge sequentially into integration branch.
.opencode/scripts/worktree.sh merge <task-slug> ultra/<goal-slug>
# stdout:
# MERGED_BRANCH=ultra-task/<task-slug>
# INTO=ultra/<goal-slug>
# MERGE_SHA=<full sha>

# 5) After all tasks are merged, verified, reviewed, and subtracted.
.opencode/scripts/worktree.sh cleanup <task-slug>
# Removes the worktree (refuses if dirty), deletes the task branch with safe `-d`
# (refuses if unmerged; never uses `-D`), and runs `git worktree prune`.
```

## Conductor rules

1. **Write ownership before spawning.** In `.opencode/state/PLAN.md`, every task has
   explicit **File Ownership** (files/directories it may touch) and **Dependencies**
   (`none` or upstream task IDs). Never run two builders in parallel when expected
   ownership overlaps — serialize those tasks instead.
2. **Cap parallel execution at 3 concurrent `@builder` subagents.**
3. **One task = one worktree.** Call `create` with the task slug, then pass the exact
   `WORKTREE_PATH`, `TASK_BRANCH`, acceptance criteria, file ownership, and test
   command to the builder. The builder must `cd "$WORKTREE_PATH"` for every edit,
   read of modified files, test run, and git command; it must commit on `TASK_BRANCH`
   and return `TASK_BRANCH`, `COMMIT_SHA`, `FILES_CHANGED`, and exact test output.
4. **Merge sequentially.** After each builder reports, merge its branch into
   `ultra/<goal-slug>` with `worktree.sh merge` (main root checkout must be clean).
5. **Conflict handling (never silent, never discard work):**
   - `merge` aborts with `git merge --abort`, prints the conflicting files, and exits
     non-zero.
   - Spawn a single `@builder` inside a fresh worktree (or rebase the task branch
     onto `ultra/<goal-slug>`) to resolve conflicts cleanly against both sides,
     re-run scoped tests, and commit.
   - Then re-run `worktree.sh merge`. Do not use `--force`, `-X theirs/ours`, or edit
     files in the root checkout to "fix" conflicts.
6. **Verify on the integration branch.** After all merges, the main checkout is on
   `ultra/<goal-slug>`; run the `verify` skill from there. Reviewers see the full
   integration diff against the base branch. Fixes use `prepare-pr` and follow the
   same worktree + merge flow.
7. **Cleanup only after merge + verify + review + subtractor.** Run
   `worktree.sh cleanup <task-slug>` for every merged task worktree, then
   `worktree.sh status` to confirm none remain.
8. **Record** every task branch, merge SHA, verification command/exit code, and
   reviewer verdict in `.opencode/state/REVIEW_RECORD.md`.
9. **Final state:** leave the verified result committed on `ultra/<goal-slug>` ready
   for owner review. **Never merge into `main`/`master` or push without explicit
   owner approval.** `.opencode/worktrees/` is ephemeral and gitignored; worktrees
   themselves are never committed.
