"""Standalone live-run manifest + log capture (Phase 2A, P0-C).

Wraps an *existing* live command (typically ``hog26.play_live``) without
modifying or interfering with it: writes a JSON manifest describing the
exact run configuration (git state, checkpoint identity, decode knobs,
paths) and tees the child's stdout/stderr to a timestamped log file so the
bridge's end-of-battle ``stats`` prints are preserved.  Ctrl+C is
propagated to the child (SIGINT via terminal process group when run in a
terminal; on KeyboardInterrupt here the child is terminated, then killed
after a grace period, and exit code 130 is returned).

Limitation, stated plainly: per-match bridge statistics are only available
as printed by the bridge to stdout (the protected bridge does not persist
them).  This module captures that text; it does not invent structured
per-match stats the live process never emitted.

Usage::

    .venv/bin/python -m hog26.live_run_manifest \
        --checkpoint artifacts/Everlight_blue_league_r3/best_blue.pt \
        --out-dir artifacts/live_runs \
        --gate-bias 0.5 --anti-leak-ticks 40 \
        -- python -m hog26.play_live --bot firstlight:... --record-matches ...

Tests must never invoke this with a real live command.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent


def sha256_file(path: str | Path) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_text(*args: str) -> str:
    try:
        out = subprocess.run(
            ["git", *args], cwd=str(ROOT), capture_output=True, text=True, timeout=30,
        )
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


@dataclass
class RunConfig:
    checkpoint: str
    client: str = "16.635"
    device_serial: str | None = None
    gate_bias: float | None = None
    ot_gate_bias: float | None = None
    sample: bool = False
    anti_leak_ticks: int = 40
    bridge_defense_ticks: int = 0
    hero_abilities: bool = False
    hero_mode: str = "auto"
    hero_card: str = "auto"
    counter_efficiency: bool = False
    commit_sync: bool = True
    hero_coding: str = "off"
    record_session: str | None = None
    record_matches: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def build_manifest(config: RunConfig, argv: list[str]) -> dict[str, Any]:
    ckpt = Path(config.checkpoint)
    ckpt_abs = ckpt if ckpt.is_absolute() else (ROOT / ckpt).resolve()
    status = _git_text("status", "--porcelain")
    return {
        "manifest_version": "live-run-manifest.v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git": {
            "commit": _git_text("rev-parse", "HEAD"),
            "branch": _git_text("branch", "--show-current"),
            "dirty": bool(status),
            "status_porcelain": status.splitlines() if status else [],
        },
        "checkpoint": {
            "path": str(ckpt),
            "absolute_path": str(ckpt_abs),
            "exists": ckpt_abs.is_file(),
            "size_bytes": ckpt_abs.stat().st_size if ckpt_abs.is_file() else None,
            "sha256": sha256_file(ckpt_abs),
        },
        "config": asdict(config),
        "counter_efficiency_status": (
            "requested_but_unsupported_by_current_bridge_api"
            if config.counter_efficiency
            else "disabled"
        ),
        "argv": list(argv),
        "limitations": [
            "Per-match bridge stats are captured only as stdout text in the log; "
            "the live bridge does not persist structured per-match stats.",
            "Manifest describes the launcher configuration; in-process env "
            "overrides (FIRSTLIGHT_GATE_BIAS/FIRSTLIGHT_SAMPLE) are not probed.",
        ],
    }


def default_run_paths(out_dir: str | Path, *, stamp: str | None = None) -> tuple[Path, Path]:
    stamp = stamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = Path(out_dir)
    return base / f"manifest_{stamp}.json", base / f"live_{stamp}.log"


def write_manifest(path: str | Path, manifest: dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return p


def run_command(
    argv: list[str],
    *,
    log_path: str | Path,
    popen_factory: Callable[..., Any] = subprocess.Popen,
) -> int:
    """Run ``argv``, teeing combined output to ``log_path`` and stdout.

    Returns the child's exit code, or 130 after a handled Ctrl+C.
    """
    log = Path(log_path)
    log.parent.mkdir(parents=True, exist_ok=True)
    proc = popen_factory(
        list(argv), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    try:
        assert proc.stdout is not None
        with log.open("w", encoding="utf-8") as fh:
            for line in proc.stdout:
                fh.write(line)
                fh.flush()
                print(line, end="", flush=True)
        return int(proc.wait())
    except KeyboardInterrupt:
        print("\nlive_run_manifest: Ctrl+C — terminating child process…", file=sys.stderr, flush=True)
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except BaseException:  # second Ctrl+C during teardown: escalate to kill
            try:
                proc.kill()
            except BaseException:
                pass
        return 130


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" not in raw:
        print("live_run_manifest: expected `-- <live command…>`", file=sys.stderr)
        return 2
    head, live_argv = raw[: raw.index("--")], raw[raw.index("--") + 1:]
    ap = argparse.ArgumentParser(prog="live_run_manifest")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out-dir", default="artifacts/live_runs")
    ap.add_argument("--client", default="16.635")
    ap.add_argument("--serial", default=None)
    ap.add_argument("--gate-bias", type=float, default=None)
    ap.add_argument("--ot-gate-bias", type=float, default=None)
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--anti-leak-ticks", type=int, default=40)
    ap.add_argument("--bridge-defense-ticks", type=int, default=0)
    ap.add_argument("--hero-abilities", action="store_true")
    ap.add_argument("--ability-mode", default="auto")
    ap.add_argument("--ability-hero", default="auto")
    ap.add_argument("--counter-efficiency", action="store_true")
    ap.add_argument("--fl-commit-sync", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--fl-hero-coding", default="off", choices=("off", "shadow", "on"))
    ap.add_argument("--record-session", default=None)
    ap.add_argument("--record-matches", default=None)
    args = ap.parse_args(head)
    if not live_argv:
        print("live_run_manifest: empty live command after `--`", file=sys.stderr)
        return 2
    config = RunConfig(
        checkpoint=args.checkpoint, client=args.client, device_serial=args.serial,
        gate_bias=args.gate_bias, ot_gate_bias=args.ot_gate_bias, sample=args.sample,
        anti_leak_ticks=args.anti_leak_ticks, bridge_defense_ticks=args.bridge_defense_ticks,
        hero_abilities=args.hero_abilities, hero_mode=args.ability_mode, hero_card=args.ability_hero,
        counter_efficiency=args.counter_efficiency,
        commit_sync=args.fl_commit_sync, hero_coding=args.fl_hero_coding,
        record_session=args.record_session, record_matches=args.record_matches,
    )
    manifest_path, log_path = default_run_paths(args.out_dir)
    _manifest = build_manifest(config, live_argv)
    write_manifest(manifest_path, _manifest)
    # Task 19 preamble: every session also gets a plain run_config.json sidecar.
    _sidecar = Path(args.out_dir) / "run_config.json"
    _sidecar.parent.mkdir(parents=True, exist_ok=True)
    _sidecar.write_text(json.dumps({
        "config": _manifest["config"],
        "counter_efficiency_status": _manifest["counter_efficiency_status"],
        "checkpoint": _manifest["checkpoint"],
        "git": _manifest["git"],
        "timestamp_utc": _manifest["timestamp_utc"],
    }, indent=2) + "\n", encoding="utf-8")
    print(f"live_run_manifest: manifest={manifest_path} log={log_path}", flush=True)
    t0 = time.monotonic()
    code = run_command(live_argv, log_path=log_path)
    print(f"live_run_manifest: child exit={code} after {time.monotonic() - t0:.1f}s", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
