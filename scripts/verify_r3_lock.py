#!/usr/bin/env python3
"""Read-only verifier for the locked r3 measurement baseline (55% goal).

Checks the r3 checkpoint SHA256, prints the locked baseline config (checkpoint,
deck, phone, live flags), verifies the r3+IceGolem run_config.json files and
frozen inputs against ``artifacts/path_a/measurement_lock_r3/r3_lock.json``,
and recomputes the historical / current baseline stats from recorded
``index.jsonl`` files.

CPU-only, stdlib only, never writes, never plays, never trains.

Usage::

    python3 scripts/verify_r3_lock.py [--source-root DIR] [--lock PATH]

When run from an isolated git worktree whose ignored ``artifacts/`` are absent
(including the checkpoint), the verifier falls back to the main worktree
derived from ``git rev-parse --git-common-dir`` for read-only access.

Exit codes: 0 verified; 1 checkpoint SHA256 mismatch; 2 config/lock/frozen
input mismatch; 3 missing required input; 4 recomputed baseline stats mismatch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

WILSON_Z = 1.6448536269514722
OT_TICK = 3600
REACH_HP = 1000
# Normal live games start at frame tick 0..18; >120 means the session attached
# to an already-running battle (partial/contaminated opening).
PARTIAL_FIRST_FRAME_TICK = 120

EXPECTED_SHA256 = "55a2c60f60ca3b426331beadf015d674eb1f2cd48012d11c92ab402aaccd3e30"
R3_CKPT_REL = Path("artifacts/Everlight_blue_league_r3/best_blue.pt")
LOCK_REL = Path("artifacts/path_a/measurement_lock_r3/r3_lock.json")
LAUNCHER_REL = Path("artifacts/path_a/r7_musketeer_ability/play_r3_ability.sh")

CURRENT_SESSIONS: Tuple[str, ...] = (
    "r3_ig10_live",
    "r3_ig10_b2_live",
    "r3_ig10_v2_live",
)
HISTORY_SESSIONS: Tuple[str, ...] = (
    "blue_league_r3_canary10",
    "blue_league_r3_canary10_part2",
    "blue_league_r3_live30",
    *(f"task20E_climb_b{i}" for i in range(1, 12)),
)
ABILITY_KEYS = frozenset({
    "hero_abilities",
    "ability_mode",
    "ability_hero",
    "ability_min_elixir",
    "ability_ig_min_enemies",
    "ability_profile",
})


# --------------------------------------------------------------------------
# Pure helpers (importable by tests)
# --------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    """Return lowercase hex SHA256 of a file (read-only)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson90(wins: int, n: int, z: float = WILSON_Z) -> List[float]:
    """90% Wilson interval in percent, same formula as track_live_batch.py."""
    if n <= 0:
        return [0.0, 0.0]
    p = wins / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    hlf = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return [round(100.0 * max(0.0, cen - hlf), 2), round(100.0 * min(1.0, cen + hlf), 2)]


def wld_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """W-L-D + WR (all games, draws in denominator) + Wilson90."""
    n = len(rows)
    w = sum(1 for r in rows if r.get("outcome") == "win")
    l = sum(1 for r in rows if r.get("outcome") == "loss")
    d = sum(1 for r in rows if r.get("outcome") == "draw")
    return {
        "games": n,
        "wins": w,
        "losses": l,
        "draws": d,
        "win_rate_pct": round(100.0 * w / n, 2) if n else 0.0,
        "wilson90_pct": wilson90(w, n),
    }


def first_frame_tick(match_path: Path) -> Optional[int]:
    """Read the first frame row's tick from a recorded match JSONL."""
    try:
        with Path(match_path).open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if obj.get("kind") == "frame" or "msgpack_b64" in obj:
                    tick = obj.get("tick")
                    return int(tick) if tick is not None else None
    except OSError:
        return None
    return None


def parse_launcher_flags(text: str) -> Dict[str, Any]:
    """Parse shell launcher args after ``hog26.play_live`` into flag map."""
    collapsed = text.replace("\\\r\n", " ").replace("\\\n", " ")
    try:
        tokens = shlex.split(collapsed)
    except ValueError:
        tokens = collapsed.split()
    flags: Dict[str, Any] = {}
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith("--") and len(tok) > 2:
            name = tok[2:]
            val: Any = True
            if i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                val = tokens[i + 1]
                i += 1
            flags[name] = val
        i += 1
    return flags


def _coerce_like(raw: Any, expected: Any) -> Any:
    if isinstance(expected, bool):
        if isinstance(raw, bool):
            return raw
        if raw is None:
            return False
        return str(raw).strip().lower() in ("true", "1", "yes", "on")
    if expected is None:
        if isinstance(raw, str) and raw.strip().lower() in ("none", "null", ""):
            return None
        return raw
    if isinstance(expected, float):
        try:
            return float(raw)
        except (TypeError, ValueError):
            return raw
    if isinstance(expected, int):
        try:
            return int(raw)
        except (TypeError, ValueError):
            return raw
    return str(raw)


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    return str(value)


def _git_head(path: Path) -> Optional[str]:
    try:
        proc = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def git_common_parent(root: Path) -> Optional[Path]:
    """Main repository root derived from a linked worktree's common git dir."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--git-common-dir"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    p = Path(proc.stdout.strip())
    if not p.is_absolute():
        p = (root / p).resolve()
    return p.parent


def resolve_source_root(worktree_root: Path, explicit: Optional[str] = None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    if (worktree_root / R3_CKPT_REL).exists():
        return worktree_root
    main = git_common_parent(worktree_root)
    if main is not None and (main / R3_CKPT_REL).exists():
        return main
    return worktree_root


# --------------------------------------------------------------------------
# Recording / config readers
# --------------------------------------------------------------------------
def load_index_rows(matches_root: Path, sessions: Sequence[str]) -> Tuple[List[Dict[str, Any]], List[str]]:
    rows: List[Dict[str, Any]] = []
    missing: List[str] = []
    for session in sessions:
        idx = matches_root / session / "index.jsonl"
        if not idx.exists():
            missing.append(session)
            continue
        with idx.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                row["_session"] = session
                row["_index"] = str(idx)
                rel = row.get("file") or f"matches/{row.get('id')}.jsonl"
                mpath = matches_root / session / rel
                if not mpath.exists():
                    mpath = matches_root / session / "matches" / f"{row.get('id')}.jsonl"
                row["_match_path"] = str(mpath)
                row["_first_frame_tick"] = first_frame_tick(mpath) if mpath.exists() else None
                rows.append(row)
    return rows, missing


def read_run_config(session_dir: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    p = session_dir / "run_config.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8")), str(p)
        except Exception:
            return None, str(p)
    idx = session_dir / "index.jsonl"
    if idx.exists():
        with idx.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                cfg = row.get("run_config")
                if isinstance(cfg, dict):
                    return cfg, f"{idx}:run_config"
    return None, None


# --------------------------------------------------------------------------
# Verification sections
# --------------------------------------------------------------------------
def verify_frozen_inputs(
    lock: Dict[str, Any], source_root: Path
) -> Tuple[List[str], List[Tuple[str, str, str]]]:
    """Return (errors, lines) for locked bridge tree / profile hashes."""
    errors: List[str] = []
    lines: List[str] = []
    for entry in lock.get("frozen_inputs", []):
        kind = entry.get("kind")
        rel = entry.get("path", "")
        expected = str(entry.get("expected", ""))
        path = source_root / rel
        if not path.exists():
            lines.append(f"  WARN missing frozen input: {rel}")
            continue
        if kind == "git_commit":
            actual = _git_head(path)
            if actual is None:
                lines.append(f"  WARN not a git checkout: {rel}")
                continue
            ok = actual == expected
            lines.append(f"  {'PASS' if ok else 'FAIL'} {rel} HEAD={actual}")
            if not ok:
                errors.append(f"{rel} HEAD {actual} != locked {expected}")
        elif kind == "sha256":
            actual = sha256_file(path)
            ok = actual.lower() == expected.lower()
            lines.append(f"  {'PASS' if ok else 'FAIL'} {rel} sha256={actual}")
            if not ok:
                errors.append(f"{rel} sha256 {actual} != locked {expected}")
    return errors, lines


def verify_run_configs(
    lock: Dict[str, Any], matches_root: Path
) -> Tuple[List[str], List[str], Optional[Dict[str, Any]]]:
    """Compare active IceGolem session run_configs to lock flags + deck."""
    errors: List[str] = []
    lines: List[str] = []
    locked_flags: Dict[str, Any] = lock.get("live_config", {}).get("flags", {})
    configs: List[Tuple[str, Dict[str, Any]]] = []
    for session in CURRENT_SESSIONS:
        cfg, source = read_run_config(matches_root / session)
        if cfg is None:
            lines.append(f"  WARN no run_config for {session}")
            continue
        normalized: Dict[str, Any] = {}
        for key, expected in locked_flags.items():
            actual = cfg.get(key, "<missing>")
            normalized[key] = actual
            if actual != expected:
                errors.append(f"{session}: {key}={actual!r} != locked {expected!r}")
        lines.append(f"  read {session}: {source}")
        configs.append((session, normalized))
    if len(configs) >= 2:
        first_session, first = configs[0]
        for session, other in configs[1:]:
            for key, val in first.items():
                if other.get(key) != val:
                    errors.append(
                        f"{session}: {key}={other.get(key)!r} differs from {first_session} {val!r}"
                    )
    if configs:
        lines.append(f"  locked flag check: {len(configs)}/{len(CURRENT_SESSIONS)} session run_configs compared")
    return errors, lines, (configs[0][1] if configs else None)


def verify_launcher(
    lock: Dict[str, Any], source_root: Path
) -> Tuple[List[str], List[str]]:
    """Print/check the legacy play_r3_ability.sh flags (Musketeer layer)."""
    errors: List[str] = []
    lines: List[str] = []
    path = source_root / LAUNCHER_REL
    locked_flags: Dict[str, Any] = lock.get("live_config", {}).get("flags", {})
    locked_launcher = lock.get("live_config", {}).get("legacy_launcher", {})
    if not path.exists():
        lines.append(f"  WARN launcher not found: {path}")
        return errors, lines
    actual_sha = sha256_file(path)
    expected_sha = locked_launcher.get("sha256")
    if expected_sha and actual_sha.lower() != str(expected_sha).lower():
        lines.append(f"  WARN launcher sha256 {actual_sha} != locked {expected_sha}")
    else:
        lines.append(f"  PASS launcher sha256={actual_sha}")
    flags_raw = parse_launcher_flags(path.read_text(encoding="utf-8"))
    flags = {k.replace("-", "_"): v for k, v in flags_raw.items()}
    lines.append("  launcher flags: " + " ".join(f"--{k.replace('_', '-')}={_fmt(v)}" for k, v in flags_raw.items()))
    # Core r3 climb flags must match; ability flags are expected to differ
    # (legacy launcher = musketeer layer, locked baseline = ice_golem layer).
    core_diffs: List[str] = []
    ability_diffs: List[str] = []
    for key, expected in locked_flags.items():
        if key not in flags:
            if expected is False or expected is None:
                continue  # absent boolean flag / unset default matches
            if key in ABILITY_KEYS:
                ability_diffs.append(f"{key}: <absent> vs locked {_fmt(expected)}")
            else:
                core_diffs.append(f"{key}: <absent> vs locked {_fmt(expected)}")
            continue
        raw = flags[key]
        actual = _coerce_like(raw, expected)
        if actual != expected:
            msg = f"{key}: {_fmt(actual)} vs locked {_fmt(expected)}"
            if key in ABILITY_KEYS:
                ability_diffs.append(msg)
            else:
                core_diffs.append(msg)
    if core_diffs:
        errors.append("launcher core flags differ: " + "; ".join(core_diffs))
        lines.append("  FAIL launcher core flags differ: " + "; ".join(core_diffs))
    else:
        lines.append("  PASS launcher core climb flags match locked config")
    if ability_diffs:
        lines.append("  NOTE launcher ability flags differ from locked IceGolem config (legacy Musketeer launcher): "
                     + "; ".join(ability_diffs))
    else:
        lines.append("  PASS launcher ability flags match locked IceGolem config")
    return errors, lines


def verify_deck(
    lock: Dict[str, Any], rows: Sequence[Dict[str, Any]]
) -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    lines: List[str] = []
    locked_cards = list(lock.get("deck", {}).get("cards", []))
    locked_set = {str(c) for c in locked_cards}
    bad: List[str] = []
    checked = 0
    for row in rows:
        decks = row.get("player_decks") or {}
        if not isinstance(decks, dict) or not decks:
            continue
        our_team = row.get("our_team")
        deck = decks.get(str(our_team))
        if deck is None and our_team is not None:
            deck = decks.get(our_team)  # type: ignore[arg-type]
        if deck is None:
            continue
        checked += 1
        if {str(c) for c in deck} != locked_set:
            bad.append(f"{row.get('_session')}/{row.get('id')}: {deck}")
    if bad:
        errors.append(f"deck mismatch in {len(bad)}/{checked} current games")
        lines.append(f"  FAIL deck mismatch: {len(bad)} {bad[:3]}")
    elif checked:
        lines.append(f"  PASS deck matches locked 8 cards in {checked}/{checked} current games")
    else:
        lines.append("  WARN no current player_decks found to check")
    return errors, lines


def _stats_match(computed: Dict[str, Any], locked: Dict[str, Any]) -> List[str]:
    diffs: List[str] = []
    for key in ("games", "wins", "losses", "draws"):
        if key in locked and int(locked[key]) != int(computed[key]):
            diffs.append(f"{key}: computed {computed[key]} != locked {locked[key]}")
    if "win_rate_pct" in locked and abs(float(locked["win_rate_pct"]) - float(computed["win_rate_pct"])) > 0.011:
        diffs.append(f"win_rate_pct: computed {computed['win_rate_pct']} != locked {locked['win_rate_pct']}")
    if "wilson90_pct" in locked:
        a = computed["wilson90_pct"]
        b = list(locked["wilson90_pct"])
        if len(a) != len(b) or any(abs(float(x) - float(y)) > 0.011 for x, y in zip(a, b)):
            diffs.append(f"wilson90_pct: computed {a} != locked {b}")
    return diffs


def verify_baseline_stats(
    lock: Dict[str, Any], matches_root: Path, current_rows: Sequence[Dict[str, Any]]
) -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    lines: List[str] = []
    base = lock.get("baseline_stats", {})

    hist_locked = base.get("historical_r3_no_ability", {})
    hist_sessions = hist_locked.get("sessions") or list(HISTORY_SESSIONS)
    hist_rows, hist_missing = load_index_rows(matches_root, hist_sessions)
    if hist_missing:
        lines.append(f"  WARN historical sessions missing ({len(hist_missing)}): {hist_missing[:3]} ... skip recompute")
    else:
        got = wld_summary(hist_rows)
        diffs = _stats_match(got, hist_locked)
        if diffs:
            errors.append("historical r3 baseline mismatch: " + "; ".join(diffs))
            lines.append("  FAIL historical r3 no-ability: " + "; ".join(diffs))
        else:
            lines.append(
                "  PASS historical r3 no-ability: "
                f"{got['wins']}-{got['losses']}-{got['draws']} ({got['games']}) = "
                f"{got['win_rate_pct']:.2f}% Wilson90 {got['wilson90_pct']}"
            )

    cur_locked = base.get("current_r3_ice_golem_tactical", {})
    cur_sessions = cur_locked.get("sessions") or []
    if len(cur_sessions) == len(CURRENT_SESSIONS) and all(isinstance(x, dict) for x in cur_sessions):
        per_session_locked = {x["name"]: x for x in cur_sessions}
    else:
        per_session_locked = {x["name"]: x for x in cur_sessions if isinstance(x, dict)}
    if not current_rows:
        lines.append("  WARN no current r3+IceGolem index rows available; skip recompute")
        return errors, lines

    partial = [
        r for r in current_rows
        if r.get("_first_frame_tick") is not None
        and int(r["_first_frame_tick"]) > PARTIAL_FIRST_FRAME_TICK
    ]
    clean_rows = [r for r in current_rows if r not in partial]
    raw = wld_summary(current_rows)
    clean = wld_summary(clean_rows)

    raw_locked = cur_locked.get("raw", {})
    clean_locked = cur_locked.get("clean_excluding_partial", {})
    diffs = _stats_match(raw, raw_locked)
    if diffs:
        errors.append("current raw baseline mismatch: " + "; ".join(diffs))
        lines.append("  FAIL current r3+IceGolem raw: " + "; ".join(diffs))
    else:
        lines.append(
            "  PASS current r3+IceGolem raw: "
            f"{raw['wins']}-{raw['losses']}-{raw['draws']} ({raw['games']}) = "
            f"{raw['win_rate_pct']:.2f}% Wilson90 {raw['wilson90_pct']}"
        )
    diffs = _stats_match(clean, clean_locked)
    if diffs:
        errors.append("current clean baseline mismatch: " + "; ".join(diffs))
        lines.append("  FAIL current r3+IceGolem clean: " + "; ".join(diffs))
    else:
        lines.append(
            "  PASS current r3+IceGolem clean (excl. partial): "
            f"{clean['wins']}-{clean['losses']}-{clean['draws']} ({clean['games']}) = "
            f"{clean['win_rate_pct']:.2f}% Wilson90 {clean['wilson90_pct']}"
        )
    for r in partial:
        lines.append(
            f"  excluded partial: {r.get('_session')}/{r.get('id')} "
            f"outcome={r.get('outcome')} first_frame_tick={r.get('_first_frame_tick')}"
        )
    locked_excl = cur_locked.get("excluded_partial_games") or []
    locked_ids = {(x.get("session"), x.get("id")) for x in locked_excl}
    got_ids = {(r.get("_session"), r.get("id")) for r in partial}
    if locked_excl and locked_ids != got_ids:
        errors.append(f"excluded partial games mismatch: computed {sorted(got_ids)} != locked {sorted(locked_ids)}")

    # per-session recompute
    for session in CURRENT_SESSIONS:
        srows = [r for r in current_rows if r.get("_session") == session]
        if not srows:
            lines.append(f"  WARN current session missing: {session}")
            continue
        got = wld_summary(srows)
        slocked = per_session_locked.get(session)
        if slocked:
            diffs = _stats_match(got, slocked)
            if diffs:
                errors.append(f"{session} stats mismatch: " + "; ".join(diffs))
                lines.append(f"  FAIL {session}: " + "; ".join(diffs))
            else:
                lines.append(
                    f"  PASS {session}: {got['wins']}-{got['losses']}-{got['draws']} ({got['games']}) = "
                    f"{got['win_rate_pct']:.2f}% Wilson90 {got['wilson90_pct']}"
                )
    return errors, lines


def run_verifier(
    worktree_root: Path,
    source_root: Optional[Path] = None,
    lock_path: Optional[Path] = None,
    checkpoint_override: Optional[Path] = None,
) -> int:
    source = source_root or resolve_source_root(worktree_root)
    lock_file = lock_path
    if lock_file is None:
        cand = worktree_root / LOCK_REL
        if not cand.exists():
            cand = source / LOCK_REL
        lock_file = cand

    print("== r3 locked baseline verifier ==")
    print(f"worktree root: {worktree_root}")
    print(f"source root:   {source}")
    print(f"lock file:     {lock_file}")

    if not lock_file.exists():
        print(f"FAIL missing lock file: {lock_file}", file=sys.stderr)
        return 3
    try:
        lock = json.loads(lock_file.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"FAIL cannot parse lock file: {exc}", file=sys.stderr)
        return 3

    ckpt_rel = lock.get("checkpoint", {}).get("path", str(R3_CKPT_REL))
    checkpoint = checkpoint_override if checkpoint_override is not None else (source / ckpt_rel)
    expected_sha = str(lock.get("checkpoint", {}).get("sha256", EXPECTED_SHA256)).lower()
    print("\n[1] Checkpoint")
    print(f"  path: {checkpoint}")
    print(f"  expected sha256 (lock):     {expected_sha}")
    print(f"  expected sha256 (verifier): {EXPECTED_SHA256}")
    if expected_sha != EXPECTED_SHA256:
        print("FAIL lock SHA256 differs from verifier constant", file=sys.stderr)
        return 2
    if not checkpoint.exists():
        print(f"FAIL checkpoint not found: {checkpoint}", file=sys.stderr)
        return 3
    actual_sha = sha256_file(checkpoint)
    print(f"  actual sha256:              {actual_sha}")
    if actual_sha.lower() != EXPECTED_SHA256:
        print("FAIL checkpoint SHA256 mismatch (baseline is NOT locked r3)", file=sys.stderr)
        return 1
    print("  PASS checkpoint SHA256 matches")

    flags = lock.get("live_config", {}).get("flags", {})
    print("\n[2] Locked baseline config")
    print(f"  checkpoint: {ckpt_rel}")
    print(f"  sha256:     {lock.get('checkpoint', {}).get('sha256', '')}")
    deck = lock.get("deck", {})
    print(f"  deck ({deck.get('name', '')}, avg elixir {deck.get('avg_elixir')}): {', '.join(deck.get('cards', []))}")
    phone = lock.get("phone", {})
    print(f"  phone: serial={phone.get('serial')} adb -P {phone.get('adb_port')}")
    print("  live flags (r3 + IceGolem tactical):")
    for key, value in flags.items():
        print(f"    {key} = {_fmt(value)}")
    print(f"  ability layer: {lock.get('live_config', {}).get('ability_layer_note', '')}")

    config_errors: List[str] = []
    matches_root = source / "artifacts" / "matches"
    print("\n[3] Frozen inputs")
    frozen_errors, frozen_lines = verify_frozen_inputs(lock, source)
    for line in frozen_lines:
        print(line)
    config_errors.extend(frozen_errors)

    print("\n[4] Active r3+IceGolem run_config vs lock")
    rc_errors, rc_lines, _ = verify_run_configs(lock, matches_root)
    for line in rc_lines:
        print(line)
    if rc_errors:
        for err in rc_errors:
            print(f"  FAIL {err}")
    else:
        print("  PASS all active run_configs match locked flags")
    config_errors.extend(rc_errors)

    print("\n[5] Legacy ability launcher (reference)")
    launch_errors, launch_lines = verify_launcher(lock, source)
    for line in launch_lines:
        print(line)
    config_errors.extend(launch_errors)

    print("\n[6] Current r3+IceGolem deck check")
    cur_rows, cur_missing = load_index_rows(matches_root, CURRENT_SESSIONS)
    if cur_missing:
        print(f"  WARN current sessions missing: {cur_missing}")
    deck_errors, deck_lines = verify_deck(lock, cur_rows)
    for line in deck_lines:
        print(line)
    config_errors.extend(deck_errors)

    print("\n[7] Baseline stats (recomputed from index.jsonl)")
    stat_errors, stat_lines = verify_baseline_stats(lock, matches_root, cur_rows)
    for line in stat_lines:
        print(line)

    print("\n[8] Locked evaluation rules")
    rules = lock.get("evaluation_rules", {})
    print(f"  promotion threshold: live WR >= {rules.get('promotion_threshold_win_rate_pct')}% "
          "(wins / all games; draws in denominator)")
    design = rules.get("sample_design", {})
    print(f"  sample: interleaved blocks recommended={design.get('interleaved_blocks_recommended')}, "
          f"block size={design.get('block_size_games')} games, "
          f"minimum={design.get('min_live_games')} live games, recommended={design.get('recommended_live_games')}")
    print(f"  immutability: no changes to checkpoint/phone/deck/flags mid-block; 10-game samples are never evidence.")
    req = rules.get("required_metrics", {})
    print(f"  required metrics: primary={len(req.get('primary', []))} items; per-archetype; early damage; finish rate; secondary")

    if stat_errors:
        for err in stat_errors:
            print(f"STAT FAIL {err}", file=sys.stderr)
    if config_errors:
        for err in config_errors:
            print(f"CONFIG FAIL {err}", file=sys.stderr)
        print("\nRESULT: FAIL (config/lock mismatch)", file=sys.stderr)
        return 2
    if stat_errors:
        print("\nRESULT: FAIL (baseline stats mismatch)", file=sys.stderr)
        return 4

    print("\nRESULT: PASS — r3 lock verified (SHA, locked config, frozen inputs, baseline stats)")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only verifier for the locked r3 measurement baseline.")
    parser.add_argument("--source-root", default=None,
                        help="Repo root containing artifacts/checkpoint (default: current repo or main worktree).")
    parser.add_argument("--lock", default=None, help="Path to r3_lock.json (default: measurement_lock_r3).")
    parser.add_argument("--checkpoint", default=None, help="Override checkpoint path (default: from lock).")
    args = parser.parse_args(argv)
    worktree_root = Path(__file__).resolve().parents[1]
    return run_verifier(
        worktree_root=worktree_root,
        source_root=Path(args.source_root).expanduser().resolve() if args.source_root else None,
        lock_path=Path(args.lock).expanduser().resolve() if args.lock else None,
        checkpoint_override=Path(args.checkpoint).expanduser().resolve() if args.checkpoint else None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
