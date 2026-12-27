"""Tests for the live-matched evaluation pool (hog26/live_pool.py).

Pure / read-only: no training, no live games, no simulator runs, no gate changes.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter

import pytest

from hog26 import live_pool as lp

REQUIRED_SPEC_KEYS = {
    "seed", "seat", "opp_style", "opp_ckpt", "opp_gate", "deck",
    "opp_archetype", "decision_ms",
}


def _sha(specs: list[dict]) -> str:
    return hashlib.sha256(json.dumps(specs, sort_keys=True).encode("utf-8")).hexdigest()


def test_corpus_reconcile_to_141():
    games = lp.decode_live_corpus()
    assert len(games) == 141
    assert sum(g.win for g in games) == 66
    assert sum(lp.LIVE_ARCHETYPE_COUNTS.values()) == 141
    assert sum(lp.LIVE_ARCHETYPE_WINS.values()) == 66
    assert sum(lp.LIVE_DECK_COUNTS.values()) == 141
    assert lp.LIVE_ARCHETYPE_COUNTS == lp.EXPECTED_ARCHETYPE_COUNTS
    assert {a: lp.LIVE_ARCHETYPE_WINS.get(a, 0) for a in lp.EXPECTED_ARCHETYPE_WINS} == (
        lp.EXPECTED_ARCHETYPE_WINS
    )
    # Exact provenance split: 30 r3_eval + 111 climb, no partials.
    eval_n = sum(
        lp.LIVE_SESSION_COUNTS[s]
        for s in lp.LIVE_SESSION_COUNTS if "r3_eval" in s or s.startswith("blue_league_r3")
    )
    climb_n = sum(
        lp.LIVE_SESSION_COUNTS[s]
        for s in lp.LIVE_SESSION_COUNTS if s.startswith("task20E_climb")
    )
    assert (eval_n, climb_n) == (30, 111)
    assert sum(1 for g in games if g.session.startswith("blue_league_r3")) == 30
    assert sum(1 for g in games if g.session.startswith("task20E_climb")) == 111
    assert all(len(g.opponent_deck) == 8 for g in games)
    assert all(g.outcome in ("win", "loss") for g in games)
    assert lp.PROVENANCE["game_count"] == 141


def test_determinism_two_runs():
    a = lp.build_live_specs(300, seed_base=60000)
    b = lp.build_live_specs(300, seed_base=60000)
    assert a == b
    assert _sha(a) == _sha(b)


@pytest.mark.parametrize("n", [141, 300, 600])
def test_quota_accuracy_vs_live_counts(n: int):
    specs = lp.build_live_specs(n, seed_base=60000)
    assert len(specs) == n
    got = Counter(s["opp_archetype"] for s in specs)
    assert set(got) == set(lp.LIVE_ARCHETYPE_COUNTS)
    total_live = sum(lp.LIVE_ARCHETYPE_COUNTS.values())
    for arch, live_n in lp.LIVE_ARCHETYPE_COUNTS.items():
        exact = n * live_n / total_live
        assert abs(got[arch] - exact) < 1.0, (arch, got[arch], exact)
    assert sum(got.values()) == n


def test_largest_remainder_exact():
    q = lp.largest_remainder({"a": 29, "b": 15, "c": 1}, 300)
    assert sum(q.values()) == 300
    assert abs(q["a"] - 300 * 29 / 45) < 1.0
    assert q == lp.largest_remainder({"a": 29, "b": 15, "c": 1}, 300)


def test_pairedness_of_two_arms():
    arm_cand = lp.build_live_specs(300, seed_base=60000)
    arm_base = lp.build_live_specs(300, seed_base=60000)
    assert arm_cand == arm_base
    for s in arm_cand:
        assert REQUIRED_SPEC_KEYS.issubset(s)
        assert len(s["deck"]) == 8
        assert len(set(s["deck"])) == 8
        assert tuple(s["deck"]) in lp.LIVE_DECK_COUNTS
        assert lp.LIVE_DECK_ARCHETYPE[tuple(s["deck"])] == s["opp_archetype"]
        assert s["opp_ckpt"] == lp.V80_CKPT
        assert s["opp_gate"] == 0.50
        assert s["opp_style"] == "v80_050"
    assert [s["seed"] for s in arm_cand] == list(range(60000, 60300))
    assert [s["seat"] for s in arm_cand] == [i % 2 for i in range(300)]
    # No duplicate paired cell (seed, seat, deck, opponent) within an arm.
    cells = [
        (s["seed"], s["seat"], tuple(s["deck"]), s["opp_ckpt"], s["opp_gate"])
        for s in arm_cand
    ]
    assert len(cells) == len(set(cells))


def test_seed_disjointness_assertion():
    lp.assert_seed_range_disjoint(60000, 300)
    for reserved_base in (50000, 70000, 880000, 950000):
        with pytest.raises(AssertionError):
            lp.assert_seed_range_disjoint(reserved_base, 1)
    with pytest.raises(AssertionError):
        lp.assert_seed_range_disjoint(69299, 1000)  # spills into GY audit 70000+


def test_pool_uses_observed_decks_and_calibration():
    specs = lp.build_live_specs()
    assert len({tuple(s["deck"]) for s in specs}) == len(lp.LIVE_DECK_COUNTS) == 120
    cal = lp.build_calibration(specs)
    assert sum(r["live_n"] for r in cal["by_archetype"].values()) == 141
    assert sum(r["pool_specs"] for r in cal["by_archetype"].values()) == 300
    assert cal["by_archetype"]["Siege (X-Bow/Mortar)"]["sim_wr_pct"] == 78.4
    assert cal["by_archetype"]["Siege (X-Bow/Mortar)"]["ci90_overlap"] is True  # Wilson90 narrowly overlap
    assert cal["by_archetype"]["Siege (X-Bow/Mortar)"]["sig_two_prop_90"] is True
