---
description: Launch the full Conductor / Ultra Mode pipeline end-to-end for a goal
agent: conductor
---

Run the full Conductor / Ultra Mode pipeline end-to-end for this goal:

$ARGUMENTS

If the goal above is empty, ask me for the goal and stop.

Execute the complete Conductor workflow — do not skip steps:
1. Inspect the repo read-only (load the `worktree-ops` skill) and write `.opencode/state/PLAN.md` with small, independent, verifiable tasks, explicit **File Ownership**, **Dependencies** (`none` or task IDs), and acceptance criteria (preserve existing uncommitted changes). If the main working tree is dirty, stop and report the dirty files before `init-goal`.
2. Run `.opencode/scripts/worktree.sh init-goal <goal-slug>` to create/check out `ultra/<goal-slug>` from current HEAD (never mutate `main` directly).
3. For each ready task, run `.opencode/scripts/worktree.sh create <task-slug> ultra/<goal-slug>` and delegate to a `builder` subagent with the exact `WORKTREE_PATH`, `TASK_BRANCH`, owned files, dependencies, acceptance criteria, and test commands. Run independent tasks in parallel **only when their file ownership does not conflict**, and cap concurrent builders at 3.
4. Collect builder reports, then merge completed task branches sequentially with `.opencode/scripts/worktree.sh merge <task-slug> ultra/<goal-slug>`. On conflict (script aborts and prints files), spawn a single `builder` in a fresh worktree (or rebase the task branch) to resolve cleanly and re-run tests — never discard work.
5. On the combined `ultra/<goal-slug>` branch, load the `verify` skill and run every check; never accept "done" without actual command output.
6. Send the full integration `git diff` (against the base branch) to BOTH `reviewer-code` and `reviewer-design` in parallel. If either returns `FAIL`, use the `prepare-pr` skill to fix ONLY blocking issues, re-verify, and re-review — hard cap of 2 review rounds; if still failing, stop and report blockers.
7. Once both reviewers return `PASS`, invoke `subtractor`, then re-run `verify`.
8. Clean up all merged task worktrees with `.opencode/scripts/worktree.sh cleanup <task-slug>` and confirm with `.opencode/scripts/worktree.sh status`. Log every task branch, merge SHA, verify command/exit code, reviewer verdict, and subtraction result in `.opencode/state/REVIEW_RECORD.md`, update `PLAN.md`, and give me the final report. Leave the verified result on `ultra/<goal-slug>`; do NOT merge into `main`/`master` or push without my explicit approval.
