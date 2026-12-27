"""Unit tests for Task B4 hard opponent pool builder (hog26.bully_pool)."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pytest

from hog26 import bully_pool as bp


def _fake_base_specs(n: int = 300) -> list[dict]:
    return [
        {
            "seed": 60000 + i,
            "seat": i % 2,
            "opp_style": "v80_080",
            "opp_ckpt": "/abs/v80.pt",
            "opp_gate": 0.80,
            "deck": ["A", "B", "C", "D", "E", "F", "G", "H"],
            "evolved": ["A"],
            "heroes": ["B"],
            "opp_archetype": f"Arch{i % 5}",
            "decision_ms": 500,
        }
        for i in range(n)
    ]


def _make_bully_ckpt(root: Path, slug: str, content: bytes = b"ckpt") -> tuple[Path, str]:
    d = root / slug
    d.mkdir(parents=True, exist_ok=True)
    p = d / "best_red.pt"
    p.write_bytes(content)
    return p, hashlib.sha256(content).hexdigest()


def _fake_stats(bullies_root: Path, specs: dict[str, dict]) -> dict:
    return {"decks": specs}


def test_admission_rules_and_k0(tmp_path: Path) -> None:
    _make_bully_ckpt(tmp_path, "royal_hogs", b"rh")
    _make_bully_ckpt(tmp_path, "sparky", b"sp")
    _make_bully_ckpt(tmp_path, "graveyard", b"gy")
    stats = _fake_stats(tmp_path, {
        "Royal Hogs": {
            "slug": "royal_hogs", "qualified": True,
            "qual_baseline": {"errors": 0, "red_wr_pct": 60.0},
            "qual_bully": {"errors": 0, "red_wr_pct": 80.0},
            "determinism": {"passed": True},
            "deck": ["A"] * 8, "evolved": [], "heroes": [],
        },
        "Sparky": {  # worse than baseline => rejected
            "slug": "sparky", "qualified": True,
            "qual_baseline": {"errors": 0, "red_wr_pct": 70.0},
            "qual_bully": {"errors": 0, "red_wr_pct": 65.0},
            "determinism": {"passed": True},
            "deck": ["B"] * 8, "evolved": [], "heroes": [],
        },
        "Graveyard": {  # det fail => rejected
            "slug": "graveyard", "qualified": True,
            "qual_baseline": {"errors": 0, "red_wr_pct": 50.0},
            "qual_bully": {"errors": 0, "red_wr_pct": 60.0},
            "determinism": {"passed": False},
            "deck": ["C"] * 8, "evolved": [], "heroes": [],
        },
    })
    admitted, table = bp.admit_bullies(stats, bullies_root=tmp_path)
    assert [a["archetype"] for a in admitted] == ["Royal Hogs"]
    assert len(table) == 3
    alias = tmp_path / "royal_hogs" / "Everlight_best_red.pt"
    assert alias.is_symlink() and alias.resolve() == (tmp_path / "royal_hogs" / "best_red.pt").resolve()

    # k=0 case
    empty_stats = _fake_stats(tmp_path, {
        "Sparky": {
            "slug": "sparky", "qualified": False,
            "qual_baseline": {"errors": 0, "red_wr_pct": 70.0},
            "qual_bully": {"errors": 0, "red_wr_pct": 65.0},
            "determinism": {"passed": True},
            "deck": ["B"] * 8, "evolved": [], "heroes": [],
        }
    })
    adm0, _ = bp.admit_bullies(empty_stats, bullies_root=tmp_path)
    assert adm0 == []
    with pytest.raises(ValueError, match="k=0"):
        bp.build_pool_hard(_fake_base_specs(), adm0)


def test_build_check_weights_seats_sha_and_sampler(tmp_path: Path) -> None:
    _make_bully_ckpt(tmp_path, "graveyard", b"gy")
    _make_bully_ckpt(tmp_path, "royal_hogs", b"rh")
    stats = _fake_stats(tmp_path, {
        "Royal Hogs": {
            "slug": "royal_hogs", "qualified": True,
            "train": {"best_update": 5},
            "qual_baseline": {"errors": 0, "red_wr_pct": 60.0},
            "qual_bully": {"errors": 0, "red_wr_pct": 80.0},
            "determinism": {"passed": True},
            "deck": ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"],
            "evolved": ["R1"], "heroes": [],
        },
        "Graveyard": {
            "slug": "graveyard", "qualified": True,
            "train": {"best_update": 3},
            "qual_baseline": {"errors": 0, "red_wr_pct": 50.0},
            "qual_bully": {"errors": 0, "red_wr_pct": 55.0},
            "determinism": {"passed": True},
            "deck": ["G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8"],
            "evolved": [], "heroes": ["G2"],
        },
    })
    base_orig = _fake_base_specs()
    admitted, _ = bp.admit_bullies(stats, bullies_root=tmp_path)
    # Sorted order: Graveyard then Royal Hogs
    assert [a["archetype"] for a in admitted] == ["Graveyard", "Royal Hogs"]

    c1, b1, x1 = bp.build_pool_hard(base_orig, admitted)
    c2, _, _ = bp.build_pool_hard(base_orig, admitted)
    assert hashlib.sha256(json.dumps(c1).encode()).hexdigest() == hashlib.sha256(json.dumps(c2).encode()).hexdigest()

    res = bp.check_pool_hard(c1, base_orig, bully_weight=0.25)
    assert res["n_total"] == 380 and res["n_base"] == 300 and res["n_bullies"] == 80 and res["k_bullies"] == 2
    assert res["base_weight_sum"] == 0.75 and res["bully_weight_sum"] == 0.25
    assert [r["seed"] for r in b1] == list(range(62000, 62300))
    assert [r["seed"] for r in x1] == list(range(63000, 63080))
    assert all(r["source"] == "base_v3_rebased" for r in b1)
    assert all(r["source"] == "bully" and r["opp_gate"] == 0.50 and r["decision_ms"] == 500 for r in x1)
    assert all("Everlight" in Path(r["opp_ckpt"]).name for r in x1)

    # Sampler frequencies ~ 75/25
    rng = random.Random(42)
    picks = [bp.sample_pool_hard(b1, x1, rng=rng)["source"] for _ in range(4000)]
    base_frac = picks.count("base_v3_rebased") / len(picks)
    assert 0.72 < base_frac < 0.78


def test_rejects_ties_and_untrained_best_update_zero(tmp_path: Path) -> None:
    _make_bully_ckpt(tmp_path, "graveyard", b"gy")
    _make_bully_ckpt(tmp_path, "sparky", b"sp")
    _make_bully_ckpt(tmp_path, "royal_hogs", b"rh")
    stats = _fake_stats(tmp_path, {
        "Graveyard": {  # tie + best_update=0 in train
            "slug": "graveyard", "qualified": True,
            "train": {"best_update": 0},
            "qual_baseline": {"errors": 0, "red_wr_pct": 80.0},
            "qual_bully": {"errors": 0, "red_wr_pct": 80.0},
            "determinism": {"passed": True},
            "deck": ["G"] * 8, "evolved": [], "heroes": [],
        },
        "Sparky": {  # strictly higher WR but untrained best_update=0 at top-level
            "slug": "sparky", "qualified": True,
            "best_update": 0,
            "qual_baseline": {"errors": 0, "red_wr_pct": 60.0},
            "qual_bully": {"errors": 0, "red_wr_pct": 70.0},
            "determinism": {"passed": True},
            "deck": ["S"] * 8, "evolved": [], "heroes": [],
        },
        "Royal Hogs": {  # admitted
            "slug": "royal_hogs", "qualified": True,
            "train": {"best_update": 5},
            "qual_baseline": {"errors": 0, "red_wr_pct": 60.0},
            "qual_bully": {"errors": 0, "red_wr_pct": 80.0},
            "determinism": {"passed": True},
            "deck": ["R"] * 8, "evolved": [], "heroes": [],
        },
    })
    admitted, table = bp.admit_bullies(stats, bullies_root=tmp_path)
    assert [a["archetype"] for a in admitted] == ["Royal Hogs"]
    by_arch = {r["archetype"]: r for r in table}
    assert "red_wr_not_above_baseline" in " ".join(by_arch["Graveyard"]["reasons"])
    assert "untrained_best_update_0" in by_arch["Graveyard"]["reasons"]
    assert "untrained_best_update_0" in by_arch["Sparky"]["reasons"]

    # k=1 with default 0.25 emits high per-bully weight warning
    with pytest.warns(RuntimeWarning, match="per_bully_archetype_weight"):
        c, _, _ = bp.build_pool_hard(_fake_base_specs(), admitted)
    chk = bp.check_pool_hard(c, _fake_base_specs(), bully_weight=0.25)
    assert chk["base_weight_sum"] == 0.75
    assert chk["bully_weight_sum"] == 0.25

    # Custom bully_weight=0.10 suppresses warning
    c10, _, _ = bp.build_pool_hard(_fake_base_specs(), admitted, bully_weight=0.10)
    chk10 = bp.check_pool_hard(c10, _fake_base_specs(), bully_weight=0.10)
    assert chk10["base_weight_sum"] == 0.9
    assert chk10["bully_weight_sum"] == 0.1


def test_seed_disjointness() -> None:
    blocks = bp.assert_b4_seed_disjointness()
    assert blocks["base_reserved"] == [62000, 62299]
    assert blocks["bully_reserved"] == [63000, 63499]
    blocks_bc = bp.assert_b4_seed_disjointness(bc_start=bp.BC_SEED_BASE)
    assert blocks_bc["bc_reserved"] == [64000, 64299]
    with pytest.raises(AssertionError):
        bp.assert_b4_seed_disjointness(base_start=60000)
    with pytest.raises(AssertionError):
        bp.assert_b4_seed_disjointness(bully_start=62100)
    with pytest.raises(AssertionError):
        bp.assert_b4_seed_disjointness(bc_start=63100)
    with pytest.raises(AssertionError):
        bp.assert_b4_seed_disjointness(bully_start=92000, bully_reserved_end=92040)
    with pytest.raises(AssertionError):
        bp.assert_b4_seed_disjointness(bully_start=92000)  # inverted range rejected


def test_bc_mix_supported_and_validated(tmp_path: Path) -> None:
    _make_bully_ckpt(tmp_path, "royal_hogs", b"rh")
    bc_ckpt = tmp_path / "red_bc_partial.pt"
    bc_ckpt.write_bytes(b"bc")
    stats = _fake_stats(tmp_path, {
        "Royal Hogs": {
            "slug": "royal_hogs", "qualified": True,
            "train": {"best_update": 5},
            "qual_baseline": {"errors": 0, "red_wr_pct": 60.0},
            "qual_bully": {"errors": 0, "red_wr_pct": 80.0},
            "determinism": {"passed": True},
            "deck": ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"],
            "evolved": ["R1"], "heroes": [],
        },
    })
    admitted, _ = bp.admit_bullies(stats, bullies_root=tmp_path)
    base_orig = _fake_base_specs()
    bc_specs = [
        {
            "seed": 62000 + i,
            "seat": i % 2,
            "opp_ckpt": str(bc_ckpt.resolve()),
            "opp_gate": 0.50,
            "deck": ["A", "B", "C", "D", "E", "F", "G", "H"],
            "evolved": [],
            "heroes": [],
            "opp_archetype": "Log Bait",
            "decision_ms": 500,
        }
        for i in range(10)
    ]
    combined, base_out, bully_out = bp.build_pool_hard(
        base_orig, admitted, bully_weight=0.15, bc_specs=bc_specs, bc_weight=0.20,
    )
    assert len(base_out) == 300 and len(bully_out) == 40 and len(combined) == 350
    chk = bp.check_pool_hard(combined, base_orig, bully_weight=0.15, bc_weight=0.20)
    assert chk["n_bc"] == 10
    assert chk["base_weight_sum"] == 0.65
    assert chk["bully_weight_sum"] == 0.15
    assert chk["bc_weight_sum"] == 0.20


def test_v2_pool_hard_artifact_schema_and_disjointness() -> None:
    v2_dir = bp.ROOT / "artifacts" / "bullies_pool" / "v2"
    pool_path = v2_dir / "pool_hard.json"
    manifest_path = v2_dir / "manifest.json"
    assert pool_path.is_file() and manifest_path.is_file()
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_orig = json.loads(bp.POOL_V3.read_text(encoding="utf-8"))
    chk = bp.check_pool_hard(pool, base_orig, bully_weight=0.15)
    assert manifest["pool_version"] == "v2"
    assert manifest["k_admitted"] == 1
    assert chk["bully_archetypes"] == ["Royal Hogs"]
    assert chk["base_weight_sum"] == 0.85
    assert chk["bully_weight_sum"] == 0.15
    assert chk["n_total"] == 340
    by_arch = {r["archetype"]: r for r in manifest["admission_table"]}
    assert by_arch["Royal Hogs"]["admitted"] is True
    assert by_arch["Graveyard"]["admitted"] is False
    assert "untrained_best_update_0" in by_arch["Graveyard"]["reasons"]
    assert by_arch["Sparky"]["admitted"] is False
    assert "red_wr_not_above_baseline" in " ".join(by_arch["Sparky"]["reasons"])
    assert by_arch["Elixir Golem"]["admitted"] is False
    seeds = {int(r["seed"]) for r in pool}
    assert seeds.isdisjoint(range(91000, 91040))
    assert seeds.isdisjoint(range(92000, 92040))
    assert seeds.isdisjoint(range(60000, 60300))
