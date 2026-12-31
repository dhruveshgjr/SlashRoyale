"""Tests for deterministic all-rounder representative pools.

CPU-only, no training, no live play. Builds into tmp_path only (CLI smoke also
writes into tmp_path). Reads the accepted live corpus through hog26.live_pool /
hog26.live_pool_v2 (or the main-repo artifacts fallback).
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from hog26 import allrounder_pool as ap
from hog26.hero_coding_v2 import HERO_ABILITY_SPECS, UNSUPPORTED_HERO_ABILITIES

REQUIRED_KEYS = {
    "seed", "seat", "deck", "evolved", "heroes", "opp_archetype",
    "decision_ms", "opp_ckpt", "opp_gate", "opp_style",
}
POOL_COUNTS = {
    "rep_eval": (300, 60000),
    "holdout_eval": (300, 61000),
    "train_pool": (480, 1_800_000),
    "rep_eval_red_uc_bc": (300, 60000),
    "holdout_eval_red_uc_bc": (300, 61000),
}


def _asset_root() -> Path:
    try:
        return ap.resolve_asset_root()
    except Exception:
        return ap.REPO


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("allrounder_built")
    manifest = ap.write_artifacts(out)
    pools = {
        name: json.loads((out / f"{name}.json").read_text(encoding="utf-8"))
        for name in POOL_COUNTS
    }
    coverage = json.loads((out / "coverage.json").read_text(encoding="utf-8"))
    report = (out / "coverage_report.md").read_text(encoding="utf-8")
    return {
        "out": out,
        "manifest": manifest,
        "pools": pools,
        "coverage": coverage,
        "report": report,
    }


def test_stamp_opponent_is_pure():
    specs = [{"seed": 1, "deck": ["A"], "opp_ckpt": "old", "opp_gate": 0.5,
              "opp_style": "old_style"}]
    before = json.loads(json.dumps(specs))
    stamped = ap.stamp_opponent(specs, "/tmp/ckpt.pt", 0.8, "v80_080")
    assert specs == before  # no mutation of inputs
    assert stamped[0]["opp_ckpt"] == "/tmp/ckpt.pt"
    assert stamped[0]["opp_gate"] == 0.8
    assert stamped[0]["opp_style"] == "v80_080"
    assert stamped[0]["seed"] == 1 and stamped[0]["deck"] == ["A"]
    stamped[0]["deck"].append("B")
    assert specs == before  # nested list wasn't mutated for this shallow key


def test_split_invariants():
    data = ap.load_corpus_data()
    split = ap.split_decks(data)
    assert len(data.decks) == 120
    assert len(data.all_cards) == 116
    assert len(data.archetype_counts) == 16
    assert len(split.train_decks) + len(split.holdout_decks) == len(data.decks)
    assert not (set(split.train_decks) & set(split.holdout_decks))
    # every archetype has >=1 train deck; rare (<3 deck) archetypes never held out
    for arch in data.archetype_counts:
        n_train = sum(1 for d in split.train_decks if data.deck_archetype[d] == arch)
        assert n_train >= 1, arch
        n_decks = sum(1 for d in data.decks if data.deck_archetype[d] == arch)
        n_ho = sum(1 for d in split.holdout_decks if data.deck_archetype[d] == arch)
        if n_decks < 3:
            assert n_ho == 0, arch
            assert split.target_holdout_by_arch[arch] == 0
        else:
            assert n_ho >= 1, arch
            assert n_ho <= split.target_holdout_by_arch[arch], arch
    # every corpus card and every hero/rare card appears in train decks
    train_cards = {c for d in split.train_decks for c in d}
    assert train_cards == set(data.all_cards)
    assert set(data.observed_hero_cards) <= train_cards
    assert set(data.rare_cards) <= train_cards
    # no card only in holdout
    holdout_cards = {c for d in split.holdout_decks for c in d}
    assert not (holdout_cards - train_cards)
    # shared decks are subset of train and only from <3-deck archetypes
    assert set(split.shared_decks) <= set(split.train_decks)
    for d in split.shared_decks:
        arch = data.deck_archetype[d]
        assert sum(1 for x in data.decks if data.deck_archetype[x] == arch) < 3
    # observed forms are covered by train decks' observed profiles
    train_set = set(split.train_decks)
    prof_by_deck = data.profiles_by_deck
    evo_seen, hero_seen = set(), set()
    for deck in train_set:
        for (ev, he) in prof_by_deck.get(deck, {}):
            evo_seen.update(ev)
            hero_seen.update(he)
    corpus_evo = {c for _d, ev, _he in data.profile_rows for c in ev}
    corpus_hero = {c for _d, _ev, he in data.profile_rows for c in he}
    assert corpus_evo <= evo_seen
    assert corpus_hero <= hero_seen


def test_pool_files_and_seeds(built):
    pools = built["pools"]
    for name, (expect_n, seed_base) in POOL_COUNTS.items():
        specs = pools[name]
        assert len(specs) == expect_n, name
        assert [s["seed"] for s in specs] == list(range(seed_base, seed_base + expect_n))
        assert [s["seat"] for s in specs] == [i % 2 for i in range(expect_n)]
        for s in specs:
            assert REQUIRED_KEYS <= set(s), (name, s.keys())
            assert s["decision_ms"] == 500
            assert len(s["deck"]) == 8
            assert s["opp_archetype"] in ap.EXPECTED_ARCHETYPE_COUNTS
            assert Path(s["opp_ckpt"]).is_absolute()
    # no seed in reserved or historical forbidden train ranges
    reserved = ap._FALLBACK_RESERVED
    for base, n in ((60000, 300), (61000, 300), (1_800_000, 480)):
        ap._seed_block_disjoint(base, n, reserved)
        ap._seed_block_disjoint(base, n, ((("hist"), 1_200_000, 1_400_000),))
    # eval/train disjoint
    rep_seeds = {s["seed"] for s in pools["rep_eval"]}
    ho_seeds = {s["seed"] for s in pools["holdout_eval"]}
    tr_seeds = {s["seed"] for s in pools["train_pool"]}
    assert rep_seeds.isdisjoint(ho_seeds)
    assert rep_seeds.isdisjoint(tr_seeds)
    assert ho_seeds.isdisjoint(tr_seeds)
    assert not any(1_200_000 <= x < 1_400_000 for x in tr_seeds)


def test_opponent_stamps(built):
    pools = built["pools"]
    root = _asset_root()
    v80 = str((root / ap.V80_REL).resolve())
    red = str((root / ap.RED_UC_BC_REL).resolve())
    for name in ("rep_eval", "holdout_eval", "train_pool"):
        for s in pools[name]:
            assert s["opp_ckpt"] == v80
            assert abs(float(s["opp_gate"]) - 0.8) < 1e-12
            assert s["opp_style"] == "v80_080"
    for base_name, red_name in (
        ("rep_eval", "rep_eval_red_uc_bc"),
        ("holdout_eval", "holdout_eval_red_uc_bc"),
    ):
        base = pools[base_name]
        red_specs = pools[red_name]
        assert len(base) == len(red_specs)
        for a, b in zip(base, red_specs):
            assert b["opp_ckpt"] == red
            assert abs(float(b["opp_gate"]) - 0.8) < 1e-12
            assert b["opp_style"] == "red_uc_bc_080"
            for k in set(a) | set(b):
                if k in ("opp_ckpt", "opp_gate", "opp_style"):
                    continue
                assert a.get(k) == b.get(k), (base_name, red_name, k)


def test_forms_subset_and_archetype_coverage(built):
    pools = built["pools"]
    for name, specs in pools.items():
        arch_counts = Counter(s["opp_archetype"] for s in specs)
        assert set(arch_counts) == set(ap.EXPECTED_ARCHETYPE_COUNTS), name
        assert all(v >= 1 for v in arch_counts.values())
        for s in specs:
            deck = set(s["deck"])
            assert set(s["evolved"]) <= deck, (name, s["seed"])
            assert set(s["heroes"]) <= deck, (name, s["seed"])
    # rep_eval deck/forms equal live frequency quotas
    rep_counts = Counter(s["opp_archetype"] for s in pools["rep_eval"])
    total_live = sum(ap.EXPECTED_ARCHETYPE_COUNTS.values())
    for arch, live_n in ap.EXPECTED_ARCHETYPE_COUNTS.items():
        assert abs(rep_counts[arch] - 300 * live_n / total_live) < 1.0, arch
    # all 120 observed decks covered in rep_eval
    data = ap.load_corpus_data()
    assert {tuple(s["deck"]) for s in pools["rep_eval"]} == set(data.decks)


def test_rep_eval_matches_pool_v2_if_present(built):
    root = _asset_root()
    p2 = root / "artifacts" / "live_pool_v2" / "pool_v2.json"
    if not p2.exists():
        pytest.skip(f"pool_v2.json not present at {p2}")
    pool_v2 = json.loads(p2.read_text(encoding="utf-8"))
    rep = built["pools"]["rep_eval"]
    assert len(rep) == len(pool_v2) == 300
    for a, b in zip(rep, pool_v2):
        for k in ("seed", "seat", "deck", "evolved", "heroes", "opp_archetype", "decision_ms"):
            assert a[k] == b[k], k
    p3 = root / "artifacts" / "live_pool_v3" / "pool_v3.json"
    if p3.exists():
        pool_v3 = json.loads(p3.read_text(encoding="utf-8"))
        assert rep == pool_v3


def test_holdout_unseen_share_and_shared_flags(built):
    root = _asset_root()
    pools = built["pools"]
    data = ap.load_corpus_data()
    split = ap.split_decks(data)
    holdout = pools["holdout_eval"]
    shared_set = split.shared_set
    holdout_set = split.holdout_set
    unseen = [s for s in holdout if tuple(s["deck"]) in holdout_set]
    shared = [s for s in holdout if tuple(s["deck"]) in shared_set]
    share = len(unseen) / len(holdout)
    assert share >= 0.75
    assert len(unseen) + len(shared) == len(holdout)
    for s in holdout:
        assert bool(s["shared_deck"]) == (tuple(s["deck"]) in shared_set)
        assert tuple(s["deck"]) in (holdout_set | shared_set)
    stats = built["coverage"]["pools"]["holdout_eval"]
    assert stats["unseen_deck_specs"] == len(unseen)
    assert abs(stats["unseen_deck_share"] - share) < 1e-6
    assert stats["shared_deck_specs"] == len(shared)
    assert len(shared) > 0
    # red variant carries same deck split and shared flags
    for a, b in zip(holdout, pools["holdout_eval_red_uc_bc"]):
        assert a["deck"] == b["deck"]
        assert a["shared_deck"] == b["shared_deck"]
        assert a["evolved"] == b["evolved"] and a["heroes"] == b["heroes"]


def test_train_exposure_and_card_coverage(built):
    pools = built["pools"]
    data = ap.load_corpus_data()
    split = ap.split_decks(data)
    train = pools["train_pool"]
    train_decks = {tuple(s["deck"]) for s in train}
    assert train_decks <= set(split.train_decks)
    assert train_decks == set(split.train_decks)
    cards = {c for s in train for c in s["deck"]}
    assert cards == set(data.all_cards)
    deck_counts = Counter(tuple(s["deck"]) for s in train)
    assert min(deck_counts[d] for d in split.train_decks) >= 1
    card_counts = Counter()
    for s in train:
        for c in set(s["deck"]):
            card_counts[c] += 1
    assert min(card_counts[c] for c in data.all_cards) >= 1
    # observed hero/evo forms covered in train specs too
    evo = {c for s in train for c in s["evolved"]}
    hero = {c for s in train for c in s["heroes"]}
    assert evo == {c for _d, ev, _he in data.profile_rows for c in ev}
    assert hero == {c for _d, _ev, he in data.profile_rows for c in he}
    stats = built["coverage"]["pools"]["train_pool"]
    assert stats["min_specs_per_train_deck"] >= 1
    assert stats["min_specs_per_card"] >= 1
    assert stats["unique_cards"] == 116
    assert stats["unique_decks"] == len(split.train_decks)


def test_hero_ability_specs_no_silent_missing(built):
    coverage = built["coverage"]
    rows = coverage["hero_ability_coverage"]
    cards = {r["card"] for r in rows}
    assert cards  # non-empty
    missing = [r["card"] for r in rows if r["status"] == "missing"]
    assert missing == []
    for r in rows:
        assert r["status"] in ("spec", "explicit_unsupported")
        if r["status"] == "spec":
            assert r["card"] in HERO_ABILITY_SPECS
        else:
            assert r["card"] in UNSUPPORTED_HERO_ABILITIES
    # observed hero form cards are all covered by spec or explicit unsupported
    data = ap.load_corpus_data()
    assert set(data.observed_hero_cards) <= (
        set(HERO_ABILITY_SPECS) | set(UNSUPPORTED_HERO_ABILITIES)
    )
    assert "GoldenKnight" in cards  # hero-capable card with explicit unsupported status
    gk = next(r for r in rows if r["card"] == "GoldenKnight")
    assert gk["status"] == "explicit_unsupported"


def test_multi_hero_decks_reported_not_dropped(built):
    coverage = built["coverage"]
    pools = built["pools"]
    data = ap.load_corpus_data()
    multi_decks = {tuple(d["deck"]) for d in coverage["corpus"]["multi_hero_decks"]}
    assert len(multi_decks) == 4
    # every multi-hero deck still exists in rep_eval (kept as observed)
    rep_decks = {tuple(s["deck"]) for s in pools["rep_eval"]}
    assert multi_decks <= rep_decks
    # counts in coverage match recomputation
    for name in ("rep_eval", "holdout_eval", "train_pool"):
        recomputed = sum(1 for s in pools[name] if len(s["heroes"]) > 1)
        assert coverage["pools"][name]["specs_multi_hero"] == recomputed
        for s in pools[name]:
            if len(s["heroes"]) > 1:
                assert tuple(s["deck"]) in multi_decks
    assert coverage["pools"]["rep_eval"]["specs_multi_hero"] == 8
    assert coverage["pools"]["train_pool"]["specs_multi_hero"] == 16


def test_checks_all_pass_and_report(built):
    coverage = built["coverage"]
    checks = coverage["checks"]
    assert checks
    failed = [c for c in checks if c["status"] == "FAIL"]
    assert failed == []
    assert coverage["overall_status"] == "PASS"
    skills = {c["name"] for c in checks}
    for required in (
        "rep_eval:equals_pool_v2_decks_and_forms",
        "train_pool:covers_every_corpus_card",
        "hero_cards_have_spec_or_explicit_unsupported",
        "seeds:no_reserved_or_historical_forbidden_overlap",
        "split:no_corpus_card_only_in_holdout",
    ):
        assert required in skills
    report = built["report"]
    assert "**OVERALL: PASS**" in report
    assert "**FAIL**" not in report
    assert "Multi-hero" in report or "multi-hero" in report
    assert "1800000..1800479" in report
    assert "96.00%" in report


def test_deterministic_build(built):
    again = ap.build_all_pools()
    for name in POOL_COUNTS:
        assert again["pools"][name] == built["pools"][name], name
    assert again["coverage"]["checks"] == built["coverage"]["checks"]
    assert again["coverage"]["overall_status"] == "PASS"


def test_cli_smoke(tmp_path):
    out = tmp_path / "cli_out"
    proc = subprocess.run(
        [sys.executable, "-m", "hog26.allrounder_pool", "--out-dir", str(out)],
        cwd=str(ap.REPO),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["overall_status"] == "PASS"
    for name, (expect_n, _seed) in POOL_COUNTS.items():
        path = out / f"{name}.json"
        assert path.exists()
        assert len(json.loads(path.read_text(encoding="utf-8"))) == expect_n
    assert (out / "coverage.json").exists()
    assert (out / "coverage_report.md").exists()
    assert "**OVERALL: PASS**" in (out / "coverage_report.md").read_text(encoding="utf-8")
