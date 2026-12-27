"""Network-free tests for ghost-ready replay extraction (hog26/replay_extract.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hog26 import replay_corpus as rc
from hog26 import replay_extract as re_

HOG26_SLUGS = sorted(rc.HOG26_SLUGS)
WEAK_SLUGS = [
    "royal-hogs", "fireball", "zap", "skeletons", "ice-golem",
    "musketeer", "cannon", "the-log",
]


def _synthetic_html(blue_cards: list[str], red_cards: list[str]) -> str:
    parts = ['<div class="battle_replay" data-tag="SYNTH00001">']
    for side, cards, marker_side, y0 in (("blue", blue_cards, "t", 14500), ("red", red_cards, "o", 17500)):
        for i, card in enumerate(cards):
            tick = 100 + 50 * i + (0 if side == "blue" else 25)
            x = 5000 + 1000 * i
            parts.append(
                f'<img class="replay_card" data-card="{card}" data-ability="0" '
                f'data-t="{tick}" data-s="{side}" style="left:{tick / 2:.1f}px;"/>'
            )
            parts.append(
                f'<div class="{side} marker" data-x="{x}" data-y="{y0}" '
                f'data-c="{card}" data-t="{tick}" data-i="1" data-s="{marker_side}"></div>'
            )
    parts.append(
        '<img class="replay_card" data-card="_invalid" data-ability="1" '
        'data-t="999" data-s="blue" style="left:499.5px;"/>'
    )
    # Deck stat strip icons (no data-t).
    for card in blue_cards + red_cards:
        parts.append(f'<img class="replay_card" data-card="{card}" data-s="blue"/>')
    parts.append(
        '<a class="item" href="/replay?tag=SYNTH00001&team_tags=T1&opponent_tags=O1'
        '&team_crowns=2&opponent_crowns=1">Permalink</a></div>'
    )
    return "".join(parts)


def test_synthetic_extraction_pairing_decks_and_ghosts() -> None:
    html = _synthetic_html(HOG26_SLUGS, WEAK_SLUGS)
    row, hog_rows, weak_rows, local = re_.extract_from_html("SYNTH00001", "2026-08-06T00:00:00.000Z", html)
    assert row["battle_id"] == "SYNTH00001"
    assert row["permalink_present"] is True
    assert (row["team_tags"], row["opponent_tags"], row["team_crowns"], row["opponent_crowns"]) == ("T1", "O1", 2, 1)
    assert local["n_card_play"] == 16
    assert local["n_paired"] == 16 and local["n_unpaired"] == 0
    assert local["side_agree"] == 16 and local["side_disagree"] == 0
    assert local["n_ability"] == 1
    assert row["sides"]["blue"]["archetype"] == "Hog Cycle"
    assert row["sides"]["blue"]["full8"] is True and row["sides"]["blue"]["n_distinct"] == 8
    assert row["sides"]["blue"]["outcome"] == "won"
    assert row["sides"]["red"]["archetype"] == "Royal Hogs"
    assert row["sides"]["red"]["outcome"] == "lost"
    assert set(row["sides"]["blue"]["played_engine"]) == set(re_.HOG26_ENGINE)
    assert len(hog_rows) == 1 and len(weak_rows) == 1
    g = hog_rows[0]
    assert g["side"] == "blue" and g["outcome"] == "won" and g["n_plays"] == 8
    assert g["n_ability_skipped"] == 1 and g["n_skipped"] == 1
    assert g["opponent_archetype"] == "Royal Hogs"
    assert len(g["ghost_script"]) == 8
    step = g["ghost_script"][0]
    assert set(step) == {"tick", "card", "x", "y"}
    assert step["tick"] == 100 and step["card"] == "Cannon"
    assert step["x"] == 5000 and step["y"] == 14500
    assert g["ghost_script"] == sorted(g["ghost_script"], key=lambda s: (s["tick"], s["card"], s["x"], s["y"]))
    assert weak_rows[0]["side"] == "red" and weak_rows[0]["opponent_archetype"] == "Hog Cycle"


def test_determinism_synthetic() -> None:
    html = _synthetic_html(HOG26_SLUGS, WEAK_SLUGS)
    a = re_.extract_from_html("SYNTH00001", "t", html)
    b = re_.extract_from_html("SYNTH00001", "t", html)
    assert a[:3] == b[:3]


def test_real_raw_file_from_artifacts() -> None:
    files = sorted((rc.corpus_root() / "data" / "raw").glob("*.json"))
    if not files:
        pytest.skip("raw corpus not present under artifacts/")
    p = files[0]
    rec = rc.load_raw_json(p)
    row, hog_rows, weak_rows, local = re_.extract_from_html(p.stem, rec.get("captured_at"), rec["payload"]["html"])
    assert row["battle_id"] == p.stem
    assert row["permalink_present"] is True
    assert local["n_card_play"] > 0 and local["n_paired"] == local["n_card_play"]
    assert local["side_disagree"] <= 2
    assert set(row["sides"]) == {"blue", "red"}
    for side in ("blue", "red"):
        s = row["sides"][side]
        assert len(s["played_engine"]) == s["n_distinct"]
        assert s["full8"] == (s["n_distinct"] == 8)
    for g in hog_rows + weak_rows:
        assert set(g["ghost_script"][0]) == {"tick", "card", "x", "y"}
        assert all(499 <= st["x"] <= 17500 and 500 <= st["y"] <= 31500 for st in g["ghost_script"])


def test_derived_stats_and_report_reconcile() -> None:
    stats_path = re_.derived_root() / "ghost_pool_stats.json"
    report_path = re_.derived_root() / "GHOST_POOL_REPORT.md"
    if not stats_path.is_file() or not report_path.is_file():
        pytest.skip("derived ghost outputs not present under artifacts/")
    s = json.loads(stats_path.read_text(encoding="utf-8"))
    text = report_path.read_text(encoding="utf-8")
    assert (re_.derived_root() / "index_stats.json").is_file()
    assert json.loads((re_.derived_root() / "index_stats.json").read_text()) == s
    assert s["counts"]["files_scanned"] == 64275
    assert s["counts"]["valid_battles"] == 64265  # B0's 64,270 includes 5 empty-timeline shells
    assert s["counts"]["pairing_coverage_pct"] == 100.0
    assert s["counts"]["permalink_coverage_pct"] == 100.0
    assert s["any_stop_fired"] is True
    assert s["stop_conditions"] == {
        "pairing_below_80pct": False,
        "permalink_missing_above_10pct": False,
        "parse_failures_above_1pct": False,
        "valid_battles_contradict_b0": True,
        "output_over_5_gb": False,
        "existing_file_would_need_changing": False,
    }
    assert s["join_checks"]["metadata_raw_tag_pair_overlap"] == 19
    assert s["join_checks"]["cleaned_legacy_raw_battle_id_overlap"] == 0
    assert f"{s['ghost_hog26']['rows']:,}" in text
    for arch, v in s["ghost_weak"]["by_archetype"].items():
        assert arch in text and f"{v['sides']:,}" in text
