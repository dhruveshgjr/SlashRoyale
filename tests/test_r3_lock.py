"""Small unit tests for scripts/verify_r3_lock.py (read-only, CPU-only)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import verify_r3_lock as vr  # noqa: E402

LOCK_PATH = ROOT / "artifacts" / "path_a" / "measurement_lock_r3" / "r3_lock.json"


def test_sha256_file_matches_hashlib(tmp_path: Path) -> None:
    p = tmp_path / "blob.bin"
    data = b"r3-lock-test-bytes"
    p.write_bytes(data)
    assert vr.sha256_file(p) == hashlib.sha256(data).hexdigest()


def test_wilson90_matches_locked_baselines() -> None:
    assert vr.wilson90(66, 141) == [40.02, 53.72]
    assert vr.wilson90(14, 30) == [32.59, 61.29]
    assert vr.wilson90(14, 29) == [33.82, 63.02]
    assert vr.wilson90(0, 0) == [0.0, 0.0]


def test_wld_summary_keeps_draws_in_denominator() -> None:
    rows = [{"outcome": "win"}, {"outcome": "loss"}, {"outcome": "loss"}, {"outcome": "draw"}]
    s = vr.wld_summary(rows)
    assert (s["games"], s["wins"], s["losses"], s["draws"]) == (4, 1, 2, 1)
    assert s["win_rate_pct"] == 25.0


def test_parse_launcher_flags_handles_continuations() -> None:
    text = """#!/bin/bash
caffeinate -dims .venv/bin/python -u -m hog26.play_live \\
  --mode sampled \\
  --fl-gate-bias 0.5 --anti-leak-ticks 40 \\
  --fl-commit-sync --hero-abilities \\
  --ability-mode tactical --ability-hero ice_golem --ability-min-elixir 5.0 \\
  --record-matches "$REC" --max-games "$MAXG"
"""
    flags = vr.parse_launcher_flags(text)
    assert flags["mode"] == "sampled"
    assert flags["fl-gate-bias"] == "0.5"
    assert flags["fl-commit-sync"] is True
    assert flags["hero-abilities"] is True
    assert flags["ability-hero"] == "ice_golem"
    assert flags["ability-min-elixir"] == "5.0"
    assert flags["record-matches"] == "$REC"


def test_lock_json_matches_expected_sha_and_baseline_numbers() -> None:
    if not LOCK_PATH.exists():
        pytest.skip("measurement_lock_r3 artifact not present in this checkout")
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    ckpt = lock["checkpoint"]
    assert ckpt["path"] == "artifacts/Everlight_blue_league_r3/best_blue.pt"
    assert ckpt["sha256"] == vr.EXPECTED_SHA256
    flags = lock["live_config"]["flags"]
    assert flags["bot"] == "firstlight:artifacts/Everlight_blue_league_r3/best_blue.pt"
    assert flags["hero_abilities"] is True
    assert flags["ability_hero"] == "ice_golem"
    assert flags["ability_min_elixir"] == 5.0
    assert flags["ability_ig_min_enemies"] == 4
    stats = lock["baseline_stats"]
    assert stats["historical_r3_no_ability"]["games"] == 141
    assert stats["historical_r3_no_ability"]["wins"] == 66
    assert stats["current_r3_ice_golem_tactical"]["raw"]["games"] == 30
    assert stats["current_r3_ice_golem_tactical"]["raw"]["wins"] == 14
    assert stats["current_r3_ice_golem_tactical"]["clean_excluding_partial"]["games"] == 29
    assert lock["evaluation_rules"]["promotion_threshold_win_rate_pct"] == 55.0


def test_verifier_returns_1_on_checkpoint_sha_mismatch(tmp_path: Path) -> None:
    if not LOCK_PATH.exists():
        pytest.skip("measurement_lock_r3 artifact not present in this checkout")
    fake = tmp_path / "not_r3.pt"
    fake.write_bytes(b"definitely not the r3 checkpoint")
    rc = vr.run_verifier(ROOT, checkpoint_override=fake)
    assert rc == 1
