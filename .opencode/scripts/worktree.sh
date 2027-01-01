#!/usr/bin/env bash
# Git worktree isolation helper for the Conductor / Ultra Mode workflow.
#
# Subcommands:
#   init-goal <goal-slug>                     clean tree -> switch to ultra/<goal-slug>
#   create <task-slug> <integration-branch>   worktree at .opencode/worktrees/<task-slug>
#                                             on ultra-task/<task-slug> from <integration-branch>
#   status                                    list active worktrees, branches, dirty/clean
#   merge <task-slug> <integration-branch>    --no-ff merge; abort + print conflicts on failure
#   cleanup <task-slug>                       remove worktree, safe-delete branch (-d), prune
#
# Paths are relative to the repository root, never the caller's cwd.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
WORKTREES_DIR="$REPO_ROOT/.opencode/worktrees"
INTEGRATION_PREFIX="ultra/"
TASK_PREFIX="ultra-task/"

die() {
  printf 'worktree.sh: %s\n' "$*" >&2
  exit 1
}

usage() {
  cat <<'EOF'
Usage:
  worktree.sh init-goal <goal-slug>
  worktree.sh create <task-slug> <integration-branch>
  worktree.sh status
  worktree.sh merge <task-slug> <integration-branch>
  worktree.sh cleanup <task-slug>
EOF
}

validate_slug() {
  local label="$1" slug="${2:-}"
  [[ -n "$slug" ]] || die "$label slug is required"
  [[ "$slug" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || \
    die "invalid $label slug '$slug' (use letters, digits, '.', '_' or '-'; no slashes)"
  [[ "$slug" != *..* ]] || die "invalid $label slug '$slug' (must not contain '..')"
}

require_clean_root() {
  local dirty
  dirty="$(git -C "$REPO_ROOT" status --porcelain --untracked-files=normal)"
  if [[ -n "$dirty" ]]; then
    printf 'worktree.sh: repository has uncommitted changes; refusing to continue:\n%s\n' "$dirty" >&2
    exit 1
  fi
}

require_integration_branch() {
  local branch="$1"
  git -C "$REPO_ROOT" check-ref-format --branch "$branch" >/dev/null 2>&1 || \
    die "invalid branch name: $branch"
  git -C "$REPO_ROOT" show-ref --verify --quiet "refs/heads/$branch" || \
    die "branch not found: $branch"
}

worktree_path_for() {
  printf '%s/%s' "$WORKTREES_DIR" "$1"
}

bootstrap_worktree() {
  local wt_path="$1"
  # This repo's tests use .venv/bin/python. Worktrees are gitignored and
  # ephemeral; create an ignored .venv/ directory containing symlinks to the
  # root virtualenv (lightweight, no reinstall; avoids creating an untracked
  # .venv symlink that would dirty the worktree).
  if [[ -d "$REPO_ROOT/.venv" ]]; then
    mkdir -p "$wt_path/.venv"
    [[ -e "$wt_path/.venv/bin" ]] || ln -s "$REPO_ROOT/.venv/bin" "$wt_path/.venv/bin"
    [[ -e "$REPO_ROOT/.venv/pyvenv.cfg" && ! -e "$wt_path/.venv/pyvenv.cfg" ]] && \
      ln -s "$REPO_ROOT/.venv/pyvenv.cfg" "$wt_path/.venv/pyvenv.cfg"
    [[ -e "$REPO_ROOT/.venv/lib" && ! -e "$wt_path/.venv/lib" ]] && \
      ln -s "$REPO_ROOT/.venv/lib" "$wt_path/.venv/lib"
  fi
  # Copy local-only env files when present (never tracked: .gitignore ignores
  # .env and .env.* except .env.example).
  local f base
  for f in "$REPO_ROOT"/.env "$REPO_ROOT"/.env.*; do
    [[ -e "$f" ]] || continue
    base="$(basename "$f")"
    [[ "$base" == ".env.example" ]] && continue
    [[ -e "$wt_path/$base" ]] || cp -p "$f" "$wt_path/$base"
  done
}

cmd_init_goal() {
  local goal_slug="${1:-}"
  validate_slug "goal" "$goal_slug"
  require_clean_root

  local current_branch
  current_branch="$(git -C "$REPO_ROOT" branch --show-current)"
  [[ -n "$current_branch" ]] || die "detached HEAD is not supported for init-goal; checkout a branch first"

  local branch="${INTEGRATION_PREFIX}${goal_slug}"
  if git -C "$REPO_ROOT" show-ref --verify --quiet "refs/heads/$branch"; then
    die "integration branch already exists: $branch"
  fi

  local base_sha
  base_sha="$(git -C "$REPO_ROOT" rev-parse --short HEAD)"
  git -C "$REPO_ROOT" switch -c "$branch"
  printf 'INTEGRATION_BRANCH=%s\n' "$branch"
  printf 'BASE_BRANCH=%s\n' "$current_branch"
  printf 'BASE_SHA=%s\n' "$base_sha"
}

cmd_create() {
  local task_slug="${1:-}" integration_branch="${2:-}"
  validate_slug "task" "$task_slug"
  [[ -n "$integration_branch" ]] || die "integration branch is required"
  require_integration_branch "$integration_branch"

  local task_branch="${TASK_PREFIX}${task_slug}"
  if git -C "$REPO_ROOT" show-ref --verify --quiet "refs/heads/$task_branch"; then
    die "task branch already exists: $task_branch"
  fi

  local wt_path
  wt_path="$(worktree_path_for "$task_slug")"
  if [[ -e "$wt_path" ]]; then
    die "worktree path already exists: $wt_path"
  fi

  mkdir -p "$WORKTREES_DIR"
  git -C "$REPO_ROOT" worktree add -b "$task_branch" "$wt_path" "$integration_branch" >/dev/null
  bootstrap_worktree "$wt_path"

  printf 'WORKTREE_PATH=%s\n' "$wt_path"
  printf 'TASK_BRANCH=%s\n' "$task_branch"
  printf 'INTEGRATION_BRANCH=%s\n' "$integration_branch"
}

cmd_status() {
  local wt_path="" branch="" line state
  while IFS= read -r line; do
    if [[ -z "$line" ]]; then
      if [[ -n "$wt_path" ]]; then
        if [[ -n "$(git -C "$wt_path" status --porcelain --untracked-files=normal 2>/dev/null || true)" ]]; then
          state="dirty"
        else
          state="clean"
        fi
        printf '%s\t%s\t%s\n' "${branch:-DETACHED}" "$state" "$wt_path"
      fi
      wt_path=""
      branch=""
      continue
    fi
    case "$line" in
      "worktree "*)
        wt_path="${line#worktree }"
        ;;
      "branch "*)
        branch="${line#branch }"
        branch="${branch#refs/heads/}"
        ;;
      *)
        ;;
    esac
  done < <(git -C "$REPO_ROOT" worktree list --porcelain; printf '\n')
}

cmd_merge() {
  local task_slug="${1:-}" integration_branch="${2:-}"
  validate_slug "task" "$task_slug"
  [[ -n "$integration_branch" ]] || die "integration branch is required"
  require_integration_branch "$integration_branch"

  local task_branch="${TASK_PREFIX}${task_slug}"
  git -C "$REPO_ROOT" show-ref --verify --quiet "refs/heads/$task_branch" || \
    die "task branch not found: $task_branch"

  require_clean_root

  local current_branch
  current_branch="$(git -C "$REPO_ROOT" branch --show-current)"
  if [[ "$current_branch" != "$integration_branch" ]]; then
    git -C "$REPO_ROOT" switch "$integration_branch"
  fi

  if ! git -C "$REPO_ROOT" merge --no-ff "$task_branch" \
      -m "merge: $task_branch into $integration_branch"; then
    local conflicts
    conflicts="$(git -C "$REPO_ROOT" diff --name-only --diff-filter=U || true)"
    git -C "$REPO_ROOT" merge --abort || true
    printf 'worktree.sh: merge conflict merging %s into %s\n' "$task_branch" "$integration_branch" >&2
    if [[ -n "$conflicts" ]]; then
      printf 'conflicting files:\n%s\n' "$conflicts" >&2
    else
      printf 'conflicting files: (none reported by git diff --diff-filter=U)\n' >&2
    fi
    exit 1
  fi

  printf 'MERGED_BRANCH=%s\n' "$task_branch"
  printf 'INTO=%s\n' "$integration_branch"
  printf 'MERGE_SHA=%s\n' "$(git -C "$REPO_ROOT" rev-parse HEAD)"
}

cmd_cleanup() {
  local task_slug="${1:-}"
  validate_slug "task" "$task_slug"

  local wt_path task_branch
  wt_path="$(worktree_path_for "$task_slug")"
  task_branch="${TASK_PREFIX}${task_slug}"

  if git -C "$REPO_ROOT" worktree list --porcelain | grep -Fxq "worktree $wt_path"; then
    # Refuses to remove a dirty worktree; never discard uncommitted work.
    git -C "$REPO_ROOT" worktree remove "$wt_path"
  fi
  git -C "$REPO_ROOT" branch -d "$task_branch"
  git -C "$REPO_ROOT" worktree prune
  printf 'CLEANED_TASK=%s\n' "$task_slug"
  printf 'DELETED_BRANCH=%s\n' "$task_branch"
}

main() {
  local cmd="${1:-}"
  if [[ -z "$cmd" || "$cmd" == "-h" || "$cmd" == "--help" || "$cmd" == "help" ]]; then
    usage
    [[ -n "$cmd" ]] || exit 2
    exit 0
  fi
  shift || true
  case "$cmd" in
    init-goal) cmd_init_goal "$@" ;;
    create) cmd_create "$@" ;;
    status) cmd_status "$@" ;;
    merge) cmd_merge "$@" ;;
    cleanup) cmd_cleanup "$@" ;;
    *) usage >&2; die "unknown subcommand: $cmd" ;;
  esac
}

main "$@"
