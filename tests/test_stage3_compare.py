"""Unit tests for hog26.stage3_compare (paired stats, McNemar, regressions)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from hog26 import stage3_compare as sc


def _row(seed: int, seat: int, win: int, arch: str, *, evo: int = 0, ab: int = 0) -> dict:
    return {
        "seed": seed,
        "seat": seat,
        "win": win,
        "opp_archetype": arch,
        "ticks": 4200,
        "overtime": True,
        "error": None,
        "evo_plays": evo,
        "ability_presses": ab,
        "ability_elixir_debited": 2.0 * ab,
    }


def test_wilson90_and_mcnemar_exact() -> None:
    lo, hi = sc.wilson90(165, 300)
    assert 49.0 <= lo <= 51.0
    assert 59.0 <= hi <= 61.0
    assert sc.exact_mcnemar_p(0, 0) == 1.0
    assert sc.exact_mcnemar_p(5, 5) == 1.0
    # 10 discordant pairs all one way => 2 * 0.5^10 = 1/512
    assert math.isclose(sc.exact_mcnemar_p(10, 0), 2.0 / 1024.0, abs_tol=1e-6)


def test_compare_rows_pairing_delta_regression_and_proof() -> None:
    base = [
        *(_row(60000 + i, i % 2, 0, "Royal Hogs", evo=0, ab=0) for i in range(6)),
        *(_row(60010 + i, i % 2, 1, "Log Bait", evo=0, ab=0) for i in range(6)),
        _row(60099, 0, 1, "ExtraUnpaired"),
    ]
    cand = [
        *(_row(60000 + i, i % 2, 1, "Royal Hogs", evo=2, ab=1) for i in range(6)),
        # Regress Log Bait by 2/6 = -33.3 pp
        _row(60010, 0, 0, "Log Bait", evo=1, ab=0),
        _row(60011, 1, 0, "Log Bait", evo=1, ab=0),
        *(_row(60012 + i, i % 2, 1, "Log Bait", evo=1, ab=0) for i in range(4)),
    ]
    rep = sc.compare_rows(base, cand, base_label="r3", cand_label="s3")
    assert rep["paired_n"] == 12
    assert rep["unpaired_base_keys"] == 1
    assert rep["unpaired_cand_keys"] == 0
    assert rep["overall"]["base_wins"] == 6
    assert rep["overall"]["cand_wins"] == 10
    assert rep["overall"]["delta_pp"] == round(100.0 * 10 / 12 - 50.0, 2)
    assert rep["overall"]["contingency"] == {
        "both_win": 4,
        "cand_only": 6,
        "base_only": 2,
        "both_loss": 0,
    }
    assert rep["flagged_regressions"] == ["Log Bait"]
    assert rep["proof_summary"]["cand"]["telemetry_present"] is True
    assert rep["proof_summary"]["cand"]["evo_plays_total"] == 18
    assert rep["proof_summary"]["cand"]["ability_presses_total"] == 6
    assert rep["proof_summary"]["cand"]["ability_elixir_debited"] == 12.0

    md = sc.render_markdown(rep)
    assert "Stage-3 Paired Comparison: s3 vs r3" in md
    assert "REGR" in md
    assert "McNemar p" in md
    assert "## Seat-stratified summary" in md
    assert "seat=0" in md and "seat=1" in md
    assert "mcnemar_p_two_sided" in rep["per_archetype"][0]
    assert set(rep["by_seat"].keys()) == {"0", "1"}


def test_duplicate_keys_and_metadata_mismatches_and_pool_sha_warn(tmp_path: Path) -> None:
    # Duplicate (seed, seat) raises ValueError in load_rows_jsonl and compare_rows.
    dup = [_row(60000, 0, 1, "Log Bait"), _row(60000, 0, 0, "Log Bait")]
    p = tmp_path / "dup.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in dup) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        sc.load_rows_jsonl(p)
    with pytest.raises(ValueError, match="duplicate"):
        sc.compare_rows(dup, [_row(60000, 0, 1, "Log Bait")])

    # Mismatched opp_archetype / deck / evolved / heroes raise ValueError.
    r_base = {**_row(60000, 0, 1, "Log Bait"), "deck": ["A", "B"], "evolved": ["A"], "heroes": ["B"]}
    for field, bad_val in [
        ("opp_archetype", "Royal Hogs"),
        ("deck", ["A", "C"]),
        ("evolved", ["C"]),
        ("heroes", []),
    ]:
        r_cand = {**r_base, field: bad_val}
        with pytest.raises(ValueError, match=field):
            sc.compare_rows([r_base], [r_cand])

    # Different pool_sha256 warns and flags in report & markdown.
    b_sha = {**r_base, "pool_sha256": "aaa"}
    c_sha = {**r_base, "pool_sha256": "bbb"}
    with pytest.warns(RuntimeWarning, match="pool_sha256"):
        rep = sc.compare_rows([b_sha], [c_sha])
    assert rep["pool_sha256_mismatch"] is True
    assert "pool_sha256" in sc.render_markdown(rep)
