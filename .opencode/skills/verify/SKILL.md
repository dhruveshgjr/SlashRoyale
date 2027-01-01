---
name: verify
description: Run this repository's real lint, typecheck/syntax, test, smoke, and build checks. Use whenever the Conductor or a worker must verify a change. Reports exact commands, exit codes, and failing output; never claims a pass on a partial run.
---

# Verify — Slash Royale

Run these commands from the repository root. This project is a Python 3.12 package (`pyproject.toml`, hatchling build backend) with pytest and ruff configured.

## Commands (run ALL applicable checks, in order)

Record the exact command, its exit code, and the tail of any failing output for every check below.

### 1. Lint (ruff)
```bash
.venv/bin/python -m ruff check hog26 scripts tests
```
- Config lives in `pyproject.toml` (`[tool.ruff] line-length = 120`, `target-version = "py312"`).
- `ruff` is declared in the `dev` extra (`uv pip install -e ".[dev]"`). If it is not installed in `.venv`, record lint as **BLOCKED (ruff not installed)** — do not silently skip it or count it as pass. Fallback command that may be used only if it runs successfully: `uvx ruff check hog26 scripts tests`.

### 2. Typecheck / syntax gate
The repository has **no static type checker configured** (no mypy/pyright config or dependency). The CI syntax gate is byte-compilation:
```bash
.venv/bin/python -m compileall -q hog26 scripts tests
```
Report typecheck as `N/A (no type checker configured); syntax gate PASS/FAIL via compileall`. If a type checker config is added later, run it here too.

### 3. Tests (pytest)
```bash
.venv/bin/python -m pytest -q
```
- Equivalent Makefile target: `make test`.
- `pytest` config: `testpaths = ["tests"]`.

### 4. Smoke + environment report
```bash
.venv/bin/python scripts/check_env.py
.venv/bin/python scripts/smoke_test.py
```
- `make check` runs pytest then smoke (`test` + `smoke`); `make smoke` runs only `scripts/smoke_test.py`.

### 5. Build
```bash
uv build
```
- Uses the hatchling backend from `pyproject.toml`; outputs to `dist/` (gitignored). If `uv` is unavailable, record build as **BLOCKED** — do not claim pass.

## Strict rules

1. **Run every check above.** Do not stop after the first failure; capture results for all of them so the report is complete.
2. **Never claim a check passed unless it was actually executed and exited 0 in this session.**
3. **Never claim a pass on a partial run.** If a tool is missing, a command cannot run, or output is truncated/unclear, mark that check `BLOCKED` / `INCOMPLETE` — not PASS.
4. **Report exact commands, exact exit codes, and the failing output** (test names, assertion/error lines, exit code). Do not paraphrase away failures.
5. Never substitute a narrower test selection for the full suite and call it "tests pass"; if a scoped test run was used, label it partial and still run the full suite.
6. Do not edit or "fix" tests, config, or dependencies as part of verification. Verification is read/run only; delegates fixes to `builder`.
7. A check that exits non-zero makes the overall verify result **FAIL**. Any blocked/incomplete check makes the overall result **INCOMPLETE** (not PASS).

## Report template

```text
VERIFY REPORT — <date/time> — commit/branch: <git rev-parse --short HEAD / branch>
1. LINT:      cmd=`...` exit=<n> result=PASS|FAIL|BLOCKED|N/A
2. TYPECHECK: cmd=`...` exit=<n> result=PASS|FAIL|N/A (no typechecker); syntax gate PASS/FAIL
3. TESTS:     cmd=`...` exit=<n> result=PASS|FAIL — summary: <pass/fail counts>
4. CHECK_ENV: cmd=`...` exit=<n> result=PASS|FAIL|BLOCKED
5. SMOKE:     cmd=`...` exit=<n> result=PASS|FAIL|BLOCKED
6. BUILD:     cmd=`...` exit=<n> result=PASS|FAIL|BLOCKED
FAILING_OUTPUT:
  - <check>: exact failing lines / test names
OVERALL: PASS | FAIL | INCOMPLETE
```
