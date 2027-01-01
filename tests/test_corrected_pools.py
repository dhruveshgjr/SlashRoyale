"""Tests for coverage-complete corrected evaluation pools.

CPU-only, no training, no live play. Builds into tmp_path only. Covers the
corrected rep/holdout full-300 evaluation sets (seeds 60000..60299 /
61000..61299), the coverage report, and the prefix-150 defect they fix.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter

import pytest

from hog26 import allrounder_pool as ap

REP_CORRECTED = ap.REP_EVAL_RED_CORRECTED_NAME
HOLDOUT_CORRECTED = ap.HOLDOUT_EVAL_RED_CORRECTED_NAME
CORRECTED_POOLS = {
    REP_CORRECTED: (300, 60_000),
    HOLDOUT_CORRECTED: (300, 61_000),
}
EXISTING_POOLS = {
    "rep_eval": (300, 60_000),
    "holdout_eval": (300, 61_000),
    "train_pool": (480, 1_800_000),
    "rep_eval_red_uc_bc": (300, 60_000),
    "holdout_eval_red_uc_bc": (300, 61_000),
}
REQUIRED_KEYS = {
    "seed", "seat", "deck", "evolved", "heroes", "opp_archetype",
    "decision_ms", "opp_ckpt", "opp_gate", "opp_style",
}
KEY_FIELDS = ("seed", "seat", "deck", "evolved", "heroes", "opp_archetype", "decision_ms")
RARE_ARCHETYPE_NAMES = {
    "Elixir Golem",
    "Goblin Drill",
    "Lava Hound",
    "LumberLoon / Balloon",
    "Miner Control",
    "Royal Giant",
}
# Exact defect evidence: the first 150 seeds of the full pools only touch these
# 7 archetypes (see artifacts/path_a/allrounder/MORNING_REPORT.md s.5.1).
EXPECTED_PREFIX_COUNTS = {
    "Bridge Spam / Pekka": 62,
    "Elixir Golem": 9,
    "Giant Beatdown": 17,
    "Goblin Drill": 6,
    "Golem": 32,
    "Graveyard": 13,
    "Hog Cycle": 11,
}


def _reserved_ranges() -> tuple[tuple[str, int, int], ...]:
    try:
        from hog26 import live_pool as lp

        return tuple(lp.RESERVED_SEED_RANGES)
    except Exception:
        return tuple(ap._FALLBACK_RESERVED)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("corrected_pools_built")
    manifest = ap.write_artifacts(out)
    return {
        "out": out,
        "manifest": manifest,
        "rep": json.loads((out / f"{REP_CORRECTED}.json").read_text(encoding="utf-8")),
        "holdout": json.loads((out / f"{HOLDOUT_CORRECTED}.json").read_text(encoding="utf-8")),
        "coverage": json.loads((out / "corrected_eval_coverage.json").read_text(encoding="utf-8")),
        "report": (out / "CORRECTED_EVAL_COVERAGE.md").read_text(encoding="utf-8"),
        "main_coverage": json.loads((out / "coverage.json").read_text(encoding="utf-8")),
        "existing": {
            name: json.loads((out / f"{name}.json").read_text(encoding="utf-8"))
            for name in EXISTING_POOLS
        },
    }


def test_build_corrected_eval_pools_is_pure():
    rep = [{
        "seed": 60_000, "deck": ["A"], "evolved": [], "heroes": [],
        "opp_ckpt": "old", "opp_gate": 0.5, "opp_style": "old_style",
    }]
    holdout = [{
        "seed": 61_000, "deck": ["B"], "evolved": [], "heroes": [], "shared_deck": True,
        "opp_ckpt": "old", "opp_gate": 0.5, "opp_style": "old_style",
    }]
    rep_before = json.loads(json.dumps(rep))
    holdout_before = json.loads(json.dumps(holdout))
    out = ap.build_corrected_eval_pools(rep, holdout, "/tmp/red_uc_bc.pt")
    assert rep == rep_before and holdout == holdout_before  # inputs untouched
    assert set(out) == {REP_CORRECTED, HOLDOUT_CORRECTED}
    assert out[REP_CORRECTED][0]["seed"] == 60_000
    assert out[REP_CORRECTED][0]["opp_style"] == ap.RED_UC_BC_STYLE
    assert out[HOLDOUT_CORRECTED][0]["shared_deck"] is True
    assert out[HOLDOUT_CORRECTED][0]["opp_style"] == ap.RED_UC_BC_STYLE


def test_corrected_pool_files_and_seeds(built):
    for name, specs in ((REP_CORRECTED, built["rep"]), (HOLDOUT_CORRECTED, built["holdout"])):
        expect_n, seed_base = CORRECTED_POOLS[name]
        assert len(specs) == expect_n == 300
        assert [s["seed"] for s in specs] == list(range(seed_base, seed_base + expect_n))
        assert [s["seat"] for s in specs] == [i % 2 for i in range(expect_n)]
        for s in specs:
            assert REQUIRED_KEYS <= set(s), (name, s.keys())
            assert s["decision_ms"] == 500
            assert len(s["deck"]) == 8
            assert s["opp_style"] == ap.RED_UC_BC_STYLE
            assert abs(float(s["opp_gate"]) - ap.RED_UC_BC_GATE) < 1e-12
            assert str(s["opp_ckpt"]).endswith(ap.RED_UC_BC_REL)
    # Manifest carries hashes for both corrected pool files + coverage artifacts.
    manifest = built["manifest"]
    out = built["out"]
    for fname in (
        f"{REP_CORRECTED}.json",
        f"{HOLDOUT_CORRECTED}.json",
        "corrected_eval_coverage.json",
        "CORRECTED_EVAL_COVERAGE.md",
    ):
        assert fname in manifest["files"], fname
        digest = hashlib.sha256((out / fname).read_bytes()).hexdigest()
        assert manifest["files"][fname]["sha256"] == digest, fname
    assert manifest["files"][f"{REP_CORRECTED}.json"]["n"] == 300
    assert manifest["files"][f"{HOLDOUT_CORRECTED}.json"]["n"] == 300
    assert manifest["overall_status"] == "PASS"


def test_corrected_build_is_deterministic(built, tmp_path):
    out2 = tmp_path / "again"
    manifest2 = ap.write_artifacts(out2)
    for fname in (
        f"{REP_CORRECTED}.json",
        f"{HOLDOUT_CORRECTED}.json",
        "corrected_eval_coverage.json",
        "CORRECTED_EVAL_COVERAGE.md",
    ):
        assert manifest2["files"][fname]["sha256"] == built["manifest"]["files"][fname]["sha256"]
    assert json.loads((out2 / f"{REP_CORRECTED}.json").read_text(encoding="utf-8")) == built["rep"]
    assert json.loads((out2 / f"{HOLDOUT_CORRECTED}.json").read_text(encoding="utf-8")) == built["holdout"]
    again = ap.build_all_pools()
    assert again["pools"][REP_CORRECTED] == built["rep"]
    assert again["pools"][HOLDOUT_CORRECTED] == built["holdout"]
    assert again["corrected_coverage"] == built["coverage"]


def test_corrected_archetype_counts_match_largest_remainder(built):
    expected = ap.largest_remainder(ap.EXPECTED_ARCHETYPE_COUNTS, 300)
    assert sum(expected.values()) == 300
    assert set(expected) == set(ap.EXPECTED_ARCHETYPE_COUNTS) and len(expected) == 16
    for name, specs in ((REP_CORRECTED, built["rep"]), (HOLDOUT_CORRECTED, built["holdout"])):
        counts = Counter(s["opp_archetype"] for s in specs)
        assert dict(counts) == expected, name
        assert len(counts) == 16
        assert sum(counts.values()) == 300
        assert all(v >= 1 for v in counts.values()), name
        entry = built["coverage"]["pools"][name]
        assert entry["archetype_counts"] == expected
        assert entry["archetypes_present"] == 16
        assert entry["archetypes_expected"] == 16
        assert entry["all_16_archetypes_present"] is True
    # Rare archetypes (<=4 of 141 live games) retained, none dropped.
    assert set(ap.RARE_ARCHETYPES) == RARE_ARCHETYPE_NAMES
    for arch in RARE_ARCHETYPE_NAMES:
        assert expected[arch] >= 1
        assert built["coverage"]["pools"][REP_CORRECTED]["archetype_counts"][arch] >= 1
        assert built["coverage"]["pools"][HOLDOUT_CORRECTED]["archetype_counts"][arch] >= 1
    assert built["coverage"]["rare_archetypes_retained"] is True
    assert built["coverage"]["rare_archetypes_dropped"] == []
    for name in (REP_CORRECTED, HOLDOUT_CORRECTED):
        assert built["coverage"]["pools"][name]["rare_archetypes_dropped"] == []
        for arch in RARE_ARCHETYPE_NAMES:
            assert built["coverage"]["pools"][name]["rare_archetypes_present"][arch] >= 1


def test_corrected_deck_and_form_policy(built):
    data = ap.load_corpus_data()
    split = ap.split_decks(data)
    assert len(data.decks) == 120
    # Rep: every spec deck is a corpus deck; all 120 observed decks covered.
    rep_decks = {tuple(s["deck"]) for s in built["rep"]}
    assert rep_decks <= set(data.decks)
    assert rep_decks == set(data.decks)
    assert len(rep_decks) == 120
    # Holdout: decks only from holdout split or flagged shared decks.
    allowed = split.holdout_set | split.shared_set
    holdout_decks = {tuple(s["deck"]) for s in built["holdout"]}
    assert holdout_decks <= allowed
    unseen = [s for s in built["holdout"] if tuple(s["deck"]) in split.holdout_set]
    shared = [s for s in built["holdout"] if tuple(s["deck"]) in split.shared_set]
    assert len(unseen) + len(shared) == len(built["holdout"]) == 300
    share = len(unseen) / len(built["holdout"])
    assert share >= 0.75
    # Unseen share preserved vs the existing full holdout pool.
    existing_holdout = built["existing"]["holdout_eval"]
    existing_share = (
        sum(1 for s in existing_holdout if tuple(s["deck"]) in split.holdout_set)
        / len(existing_holdout)
    )
    assert share == existing_share
    for s in built["holdout"]:
        assert bool(s["shared_deck"]) == (tuple(s["deck"]) in split.shared_set), s["seed"]
    # Every spec's evolved/heroes are a subset of its deck.
    for name, specs in ((REP_CORRECTED, built["rep"]), (HOLDOUT_CORRECTED, built["holdout"])):
        for s in specs:
            assert set(s["evolved"]) <= set(s["deck"]), (name, s["seed"])
            assert set(s["heroes"]) <= set(s["deck"]), (name, s["seed"])
    assert ap._forms_subset_violations(built["rep"]) == []
    assert ap._forms_subset_violations(built["holdout"]) == []
    policy = built["coverage"]["deck_form_policy"]
    assert policy["rep_corrected_unique_decks"] == policy["corpus_unique_decks"] == 120
    assert policy["rep_corrected_all_120_corpus_decks_covered"] is True
    assert policy["rep_corrected_decks_subset_of_corpus"] is True
    assert policy["holdout_corrected_decks_only_holdout_or_shared"] is True
    assert policy["holdout_unseen_deck_share"] == pytest.approx(share)
    assert policy["holdout_unseen_share_preserved"] is True
    assert policy["holdout_shared_deck_flag_mismatches"] == 0
    assert policy["forms_subset_violations_rep"] == 0
    assert policy["forms_subset_violations_holdout"] == 0
    assert policy["deck_policy_violations"] == 0
    assert policy["holdout_shared_deck_specs"] == len(shared)


def test_corrected_seed_disjointness(built):
    reserved = _reserved_ranges()
    assert reserved
    assert ap.HISTORICAL_FORBIDDEN_TRAIN_RANGES
    for name, (expect_n, seed_base) in CORRECTED_POOLS.items():
        ap._seed_block_disjoint(seed_base, expect_n, reserved)
        ap._seed_block_disjoint(seed_base, expect_n, ap.HISTORICAL_FORBIDDEN_TRAIN_RANGES)
    rep_seeds = [s["seed"] for s in built["rep"]]
    hold_seeds = [s["seed"] for s in built["holdout"]]
    train_seeds = [s["seed"] for s in built["existing"]["train_pool"]]
    assert len(set(rep_seeds)) == 300 and len(set(hold_seeds)) == 300
    assert set(rep_seeds).isdisjoint(hold_seeds)
    assert set(rep_seeds).isdisjoint(train_seeds)
    assert set(hold_seeds).isdisjoint(train_seeds)
    assert min(train_seeds) == 1_800_000 and max(train_seeds) == 1_800_479
    assert not any(1_200_000 <= s < 1_400_000 for s in rep_seeds + hold_seeds + train_seeds)
    for label, lo, hi in reserved:
        for s in rep_seeds + hold_seeds:
            assert not (lo <= s < hi), (label, s)
    seeds = built["coverage"]["seed_policy"]
    assert seeds["rep_corrected_seed_range"] == [60_000, 60_299]
    assert seeds["holdout_corrected_seed_range"] == [61_000, 61_299]
    assert seeds["rep_corrected_duplicate_seeds"] == 0
    assert seeds["holdout_corrected_duplicate_seeds"] == 0
    assert seeds["rep_holdout_disjoint"] is True
    assert seeds["rep_vs_train_overlap"] == []
    assert seeds["holdout_vs_train_overlap"] == []
    assert seeds["rep_corrected_reserved_overlaps"] == []
    assert seeds["holdout_corrected_reserved_overlaps"] == []
    assert seeds["rep_corrected_historical_forbidden_overlaps"] == []
    assert seeds["holdout_corrected_historical_forbidden_overlaps"] == []


def test_existing_pool_definitions_unchanged(built):
    existing = built["existing"]
    expected_quota = ap.largest_remainder(ap.EXPECTED_ARCHETYPE_COUNTS, 300)
    # Existing pools still build with the same count / seeds / archetype counts.
    for name, (expect_n, seed_base) in EXISTING_POOLS.items():
        specs = existing[name]
        assert len(specs) == expect_n, name
        assert [s["seed"] for s in specs] == list(range(seed_base, seed_base + expect_n)), name
        if name != "train_pool":
            assert Counter(s["opp_archetype"] for s in specs) == expected_quota, name
    # Corrected sets are the unchanged full 300-spec pools with the red stamp:
    # key fields equal the full base pools and the full red_uc_bc pools exactly.
    for base_name, corrected, red_name in (
        ("rep_eval", built["rep"], "rep_eval_red_uc_bc"),
        ("holdout_eval", built["holdout"], "holdout_eval_red_uc_bc"),
    ):
        base_specs = existing[base_name]
        red_specs = existing[red_name]
        assert len(corrected) == len(base_specs) == len(red_specs) == 300
        for a, b, c in zip(base_specs, red_specs, corrected):
            for k in KEY_FIELDS:
                assert a[k] == c[k] == b[k], (base_name, k, a["seed"])
            assert b == c  # existing full red pool definition is unchanged
            if base_name == "holdout_eval":
                assert a["shared_deck"] == c["shared_deck"]
    # Fresh direct builders reproduce the existing pool definitions verbatim.
    data = ap.load_corpus_data()
    split = ap.split_decks(data)
    ckpt_v80 = existing["rep_eval"][0]["opp_ckpt"]
    assert ap.build_rep_eval_specs(data, ckpt_v80) == existing["rep_eval"]
    assert ap.build_holdout_eval_specs(data, split, ckpt_v80) == existing["holdout_eval"]
    assert ap.build_train_pool_specs(data, split, ckpt_v80) == existing["train_pool"]


def test_prefix_150_defect_evidence(built):
    rep_full = built["existing"]["rep_eval"]
    holdout_full = built["existing"]["holdout_eval"]
    rep_prefix = rep_full[:150]
    holdout_prefix = holdout_full[:150]
    assert rep_prefix[0]["seed"] == 60_000 and rep_prefix[-1]["seed"] == 60_149
    assert holdout_prefix[0]["seed"] == 61_000 and holdout_prefix[-1]["seed"] == 61_149
    for label, prefix in (("rep", rep_prefix), ("holdout", holdout_prefix)):
        counts = Counter(s["opp_archetype"] for s in prefix)
        assert sum(counts.values()) == 150
        assert dict(counts) == EXPECTED_PREFIX_COUNTS, label
        assert len(counts) == 7 < 16
        assert set(counts) < set(ap.EXPECTED_ARCHETYPE_COUNTS)
    # Corrected full-300 sets cover all 16 archetypes in both pools.
    assert len(Counter(s["opp_archetype"] for s in built["rep"])) == 16
    assert len(Counter(s["opp_archetype"] for s in built["holdout"])) == 16
    # Documented in the corrected coverage JSON + markdown.
    defect = built["coverage"]["prefix_150_defect"]
    assert defect["old_slice_n"] == 150
    assert defect["old_rep_slice_seeds"] == [60_000, 60_149]
    assert defect["old_holdout_slice_seeds"] == [61_000, 61_149]
    assert defect["prefix_archetype_count"] == 7
    assert defect["prefix_archetypes_present"] == sorted(EXPECTED_PREFIX_COUNTS)
    assert defect["prefix_missing_count"] == 9
    assert defect["holdout_prefix_archetype_count"] == 7
    assert defect["corrected_archetype_count"] == 16
    assert defect["corrected_holdout_archetype_count"] == 16
    assert defect["corrected_archetypes_missing"] == []
    assert defect["corrected_holdout_archetypes_missing"] == []
    present = {row["archetypes_present"] for row in defect["before_after"]}
    assert {7, 16} <= present
    assert "7/16" in built["report"]
    assert "16/16" in built["report"]


def test_corrected_coverage_report_and_checks(built):
    cov = built["coverage"]
    assert cov["generated_by"] == "hog26.allrounder_pool"
    assert cov["overall_status"] == "PASS"
    assert cov["rare_archetypes"] == sorted(RARE_ARCHETYPE_NAMES)
    assert cov["rare_archetypes_retained"] is True
    expected_quota = ap.largest_remainder(ap.EXPECTED_ARCHETYPE_COUNTS, 300)
    assert cov["expected_archetype_quotas_300"] == expected_quota
    table = {row["archetype"]: row for row in cov["archetype_table"]}
    assert len(table) == 16
    assert set(table) == set(ap.EXPECTED_ARCHETYPE_COUNTS)
    for arch, row in table.items():
        assert row["live_games"] == ap.EXPECTED_ARCHETYPE_COUNTS[arch]
        assert row["rare"] == (arch in RARE_ARCHETYPE_NAMES)
        assert row["expected_quota_300"] == expected_quota[arch] >= 1
        assert row["corrected_rep"] == row["expected_quota_300"]
        assert row["corrected_holdout"] == row["expected_quota_300"]
    assert sum(r["corrected_rep"] for r in table.values()) == 300
    assert sum(r["corrected_holdout"] for r in table.values()) == 300
    assert sum(r["old_prefix_150_rep"] for r in table.values()) == 150
    for name in (REP_CORRECTED, HOLDOUT_CORRECTED):
        entry = cov["pools"][name]
        assert entry["n"] == 300
        assert entry["all_16_archetypes_present"] is True
        assert entry["forms_subset_violations"] == 0
        assert entry["missing_required_fields"] == []
    # Per-pool observed fields are present on the holdout coverage entry.
    hold_entry = cov["pools"][HOLDOUT_CORRECTED]
    assert hold_entry["unseen_deck_specs"] + hold_entry["shared_deck_specs"] == 300
    assert hold_entry["unseen_deck_share"] >= 0.75
    # All corrected checks pass; required check names are present.
    checks = cov["checks"]
    assert checks
    assert [c for c in checks if c["status"] == "FAIL"] == []
    names = {c["name"] for c in checks}
    for required in (
        f"{REP_CORRECTED}:count_and_seeds",
        f"{HOLDOUT_CORRECTED}:count_and_seeds",
        f"{REP_CORRECTED}:all_16_archetypes_present",
        f"{HOLDOUT_CORRECTED}:all_16_archetypes_present",
        f"{REP_CORRECTED}:evolved_heroes_subset_of_deck",
        f"{HOLDOUT_CORRECTED}:evolved_heroes_subset_of_deck",
        f"{REP_CORRECTED}:all_required_fields_present",
        f"{HOLDOUT_CORRECTED}:all_required_fields_present",
        f"{REP_CORRECTED}:archetype_counts_match_largest_remainder_300",
        f"{HOLDOUT_CORRECTED}:archetype_counts_match_largest_remainder_300",
        f"{REP_CORRECTED}:rare_archetypes_retained",
        f"{HOLDOUT_CORRECTED}:rare_archetypes_retained",
        f"{REP_CORRECTED}:decks_are_corpus_allowed_120",
        f"{HOLDOUT_CORRECTED}:unseen_deck_share_ge_0.75",
        f"{HOLDOUT_CORRECTED}:decks_only_heldout_or_flagged_shared",
        f"{HOLDOUT_CORRECTED}:shared_deck_flags_consistent",
        "corrected_eval:derived_from_full_pools_existing_unchanged",
        "corrected_eval:prefix_150_defect_now_complete",
        "corrected_eval:rep_holdout_train_seed_disjoint_and_unique",
    ):
        assert required in names, required
    # Main coverage.json overall checks also PASS and include corrected checks.
    main = built["main_coverage"]
    assert main["overall_status"] == "PASS"
    main_names = {c["name"] for c in main["checks"]}
    assert names <= main_names
    assert all(c["status"] != "FAIL" for c in main["checks"])
    # Markdown report documents the table, quotas, defect and PASS status.
    report = built["report"]
    assert "**OVERALL: PASS**" in report
    assert "largest_remainder" in report
    assert "60000..60299" in report and "61000..61299" in report
    assert "60000..60149" in report and "61000..61149" in report
    assert "16/16" in report and "7/16" in report
    for arch in ap.EXPECTED_ARCHETYPE_COUNTS:
        assert arch in report, arch
