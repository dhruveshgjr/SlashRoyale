#!/usr/bin/env python3
"""Safe, elite-grade auto-commit + auto-push sync for Slash_royale.

Designed to be run periodically (e.g. via macOS launchd every 10 minutes).
Safety guarantees:
  - Never touches artifacts/, refs/, .venv/, secrets, weights, or files > 5 MB.
  - Never commits while another git operation holds .git/index.lock.
  - Waits for a quiet window (default 180 s) so active edits are never split.
  - Runs py_compile on every changed .py file before committing.
  - Scans added/modified text files for obvious credential/key patterns.
  - Commits cleanly and pushes ONLY the current non-detached branch (no force).
  - Logs to .git/auto_push.log so the working tree stays clean.
"""

from __future__ import annotations

import argparse
import os
import py_compile
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
GIT_DIR = REPO_ROOT / ".git"
LOG_PATH = GIT_DIR / "auto_push.log"
MAX_LOG_BYTES = 1_000_000

MAX_FILE_BYTES = 5 * 1024 * 1024
DEFAULT_QUIET_SECONDS = 180

# Explicit allowlist: generated artifacts, replays, weights, and scratch files stay out.
ALLOWED_PREFIXES = ("hog26/", "tests/", "scripts/", "docs/", ".github/")
ALLOWED_ROOT_FILES = {
    "README.md",
    "CONTRIBUTING.md",
    "Makefile",
    "pyproject.toml",
    ".gitignore",
    ".gitattributes",
    "LICENSE",
}

DENIED_SUFFIXES = (
    ".pt", ".pth", ".ckpt", ".safetensors",
    ".pem", ".key", ".keystore", ".jks", ".p12",
    ".pyc", ".pyo", ".so", ".dylib",
)

SECRET_PATTERNS = (
    re.compile(rb"ghp_[A-Za-z0-9]{20,}"),
    re.compile(rb"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(rb"AKIA[0-9A-Z]{16}"),
    re.compile(rb"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(rb"sk-[A-Za-z0-9]{24,}"),
)


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n"
    try:
        if LOG_PATH.exists() and LOG_PATH.stat().st_size > MAX_LOG_BYTES:
            tail = LOG_PATH.read_bytes()[-200_000:]
            LOG_PATH.write_bytes(tail)
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(line)
    except OSError:
        pass
    print(line, end="", flush=True)


def run_git(*args: str, env_extra: dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        ["git", *args],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        env=env,
        check=check,
    )


def is_allowed_path(rel_path: str) -> bool:
    rel = rel_path.replace("\\", "/").lstrip("./")
    if rel in ALLOWED_ROOT_FILES:
        return True
    if not any(rel.startswith(p) for p in ALLOWED_PREFIXES):
        return False
    name = os.path.basename(rel)
    if name.startswith(".env") and name != ".env.example":
        return False
    if rel.lower().endswith(DENIED_SUFFIXES):
        return False
    return True


def list_candidate_paths() -> tuple[list[str], list[str]]:
    """Return (allowed_paths, skipped_paths) from git status --porcelain -z."""
    res = run_git("status", "--porcelain", "-z", "-uall")
    entries = res.stdout.split("\0")
    allowed: list[str] = []
    skipped: list[str] = []
    i = 0
    while i < len(entries):
        ent = entries[i]
        i += 1
        if not ent:
            continue
        status = ent[:2]
        path = ent[3:]
        # Rename/copy entries carry an extra NUL-terminated source path.
        if "R" in status or "C" in status:
            if i < len(entries) and entries[i]:
                src = entries[i]
                i += 1
                (allowed if is_allowed_path(src) else skipped).append(src)
        if is_allowed_path(path):
            allowed.append(path)
        else:
            skipped.append(path)
    # Deduplicate preserving order
    return list(dict.fromkeys(allowed)), list(dict.fromkeys(skipped))


def check_file_safety(paths: list[str], quiet_seconds: int) -> tuple[bool, str]:
    now = time.time()
    for rel in paths:
        full = REPO_ROOT / rel
        if not full.exists():
            continue  # deleted file — safe to stage
        if full.is_symlink():
            return False, f"refusing symlink: {rel}"
        st = full.stat()
        if st.st_size > MAX_FILE_BYTES:
            return False, f"file exceeds 5 MB limit ({st.st_size} B): {rel}"
        age = now - st.st_mtime
        if quiet_seconds > 0 and age < quiet_seconds:
            return False, f"quiet window active ({age:.0f}s < {quiet_seconds}s): {rel}"
        data = full.read_bytes()
        for pat in SECRET_PATTERNS:
            if pat.search(data):
                return False, f"possible secret pattern detected in: {rel}"
        if rel.endswith(".py"):
            try:
                py_compile.compile(str(full), doraise=True)
            except py_compile.PyCompileError as exc:
                return False, f"syntax error in {rel}: {exc.msg}"
    return True, "ok"


def build_commit_message(paths: list[str]) -> str:
    buckets = Counter(p.split("/", 1)[0] if "/" in p else "root" for p in paths)
    summary_parts = ", ".join(f"{k}:{v}" for k, v in sorted(buckets.items()))
    title = f"chore(auto): sync {len(paths)} file(s) [{summary_parts}]"
    body_lines = [f"- {p}" for p in paths[:30]]
    if len(paths) > 30:
        body_lines.append(f"- ... and {len(paths) - 30} more")
    return title + "\n\n" + "\n".join(body_lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Safe auto-commit + auto-push for Slash_royale")
    ap.add_argument("--dry-run", action="store_true", help="Inspect and validate without committing or pushing")
    ap.add_argument("--quiet-seconds", type=int, default=DEFAULT_QUIET_SECONDS)
    ap.add_argument("--allow-main", action="store_true", help="Allow auto-commit directly on main (disabled by default)")
    args = ap.parse_args(argv)

    if (GIT_DIR / "index.lock").exists():
        log("skip: .git/index.lock exists (another git command is active)")
        return 0

    branch_res = run_git("symbolic-ref", "--quiet", "--short", "HEAD", check=False)
    branch = branch_res.stdout.strip()
    if branch_res.returncode != 0 or not branch:
        log("skip: detached HEAD")
        return 0

    if branch == "main" and not args.allow_main:
        log("skip: refusing to auto-commit directly on protected branch 'main' (use a feature branch)")
        return 0

    allowed, skipped = list_candidate_paths()
    if not allowed:
        # Still push any unpushed local commits if ahead of origin.
        ahead_res = run_git("rev-list", "--count", f"origin/{branch}..HEAD", check=False)
        ahead = int(ahead_res.stdout.strip() or "0") if ahead_res.returncode == 0 else 0
        if ahead > 0:
            if args.dry_run:
                log(f"dry-run: no new allowed files, would push {ahead} unpushed commit(s) to origin/{branch}")
                return 0
            push = run_git("push", "origin", branch, check=False)
            if push.returncode == 0:
                log(f"pushed {ahead} previously unpushed commit(s) to origin/{branch}")
            else:
                log(f"warn: push failed for origin/{branch}: {push.stderr.strip()}")
        return 0

    ok, reason = check_file_safety(allowed, quiet_seconds=int(args.quiet_seconds))
    if not ok:
        log(f"skip: {reason}")
        return 0

    msg = build_commit_message(allowed)
    if args.dry_run:
        log(f"dry-run: READY on '{branch}' — would commit {len(allowed)} file(s), skip {len(skipped)} file(s)")
        print("TITLE:", msg.splitlines()[0])
        if skipped:
            print(f"SKIPPED ({len(skipped)}):", ", ".join(skipped[:10]) + (" ..." if len(skipped) > 10 else ""))
        return 0

    run_git("add", "-A", "--", *allowed)
    # Double-check something actually got staged.
    staged = run_git("diff", "--cached", "--name-only").stdout.strip()
    if not staged:
        return 0

    # Set SKIP_AUTO_PUSH=1 so the post-commit hook doesn't double-push.
    commit = run_git("commit", "-m", msg, env_extra={"SKIP_AUTO_PUSH": "1"}, check=False)
    if commit.returncode != 0:
        log(f"error: git commit failed: {commit.stderr.strip() or commit.stdout.strip()}")
        return 1

    push = run_git("push", "origin", branch, check=False)
    if push.returncode != 0:
        log(f"warn: committed locally on '{branch}', push failed: {push.stderr.strip()}")
        return 0

    log(f"synced: committed & pushed {len(allowed)} file(s) to origin/{branch} (skipped {len(skipped)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
