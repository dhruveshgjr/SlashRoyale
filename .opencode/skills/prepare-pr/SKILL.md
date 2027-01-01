---
name: prepare-pr
description: Triage blocking vs non-blocking review feedback, fix only blocking issues via the builder, re-run the verify skill, and append an evidence entry to .opencode/state/REVIEW_RECORD.md. Use after a reviewer returns FAIL, capped at 2 review rounds total.
---

# Prepare PR — blocking-only remediation

Use this skill after `reviewer-code` and/or `reviewer-design` return `FAIL` (or between review rounds). The Conductor must not edit source code itself; all fixes are delegated to `builder` subagents.

## Inputs

- Latest `git diff` / changed files.
- Both reviewers' latest verdicts and findings.
- Latest `verify` skill report.
- Current review round number (1 or 2). **Hard cap: 2 review rounds total.**

## Steps

### 1. Triage every finding

Classify each reviewer finding as one of:

- **BLOCKING** — fix now:
  - correctness bug, logic error, regression, broken contract/API/invariant;
  - race condition, state corruption, missing error handling on a realistic path;
  - weak/fake tests (cannot fail, assert nothing meaningful, mock away the behavior, miss required failure cases);
  - wrong root-cause solution or harmful duplication of an existing abstraction/cache/helper (from `reviewer-design`);
  - concrete security or data-leak regression;
  - acceptance criterion not actually met.
- **NON-BLOCKING** — do **NOT** fix:
  - formatting, naming, import order, comments, style preferences;
  - optional refactors, speculative hardening without a realistic trigger, "nice to have" improvements;
  - anything outside the goal's scope.

When uncertain whether an item is blocking, ask: *Does leaving it unfixed risk incorrect behavior, a broken contract, a security/data leak, or invalid test evidence?* If no, it is non-blocking.

### 2. Fix ONLY blocking issues

- Create/update a bounded fix task in `.opencode/state/PLAN.md`.
- Delegate to a `builder` subagent with: the exact finding, file/line, minimal fix required, and instruction not to touch non-blocking items or expand scope.
- Do not fix non-blocking items "while we're here". Do not weaken/delete/skip tests to make them pass.
- Do not suppress, dismiss, or silently reclassify a reviewer's blocking finding without concrete evidence; if a finding is factually invalid, record the rebuttal with evidence in `REVIEW_RECORD.md`.

### 3. Re-verify

- Run the full `verify` skill again (`lint`, typecheck/syntax, `pytest`, env check, smoke, build). Capture exact commands, exit codes, and output.
- If verification fails, resolve before requesting re-review.

### 4. Append to `.opencode/state/REVIEW_RECORD.md`

Append (do not overwrite prior rounds) an entry containing:

- Round number and timestamp.
- Goal / task reference.
- Reviewers' verdicts for that round.
- Every finding with classification (`BLOCKING` / `NON-BLOCKING`), source reviewer, and resolution (fixed via builder / deferred / rebutted with evidence).
- Files changed by the fixes.
- Exact verify commands and exit codes from the re-run.
- Next action (re-review round 2 / stop and report blockers).

### 5. Re-review or stop

- If round < 2: send the updated diff and verify output to **both** `reviewer-code` and `reviewer-design` in parallel again (round 2).
- If round 2 still returns `FAIL` from either reviewer: **stop**. Record the unresolved blocking issues in `REVIEW_RECORD.md`, do not start a third round, and report the blockers to the user with evidence.

## Hard rules

- Never claim a reviewer passed without their explicit `PASS` verdict on the latest diff.
- Never claim verification passed without exact command output from this session.
- Never exceed 2 review rounds.
