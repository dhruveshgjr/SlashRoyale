"""Unit tests for the read-only RoyaleAPI replay corpus API (hog26/replay_corpus.py).

Network-free: synthetic fixtures for API behaviour, plus the locally downloaded
manifest / stats / validation report for the integrity reconciliation test.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hog26 import replay_corpus as rc
from hog26.deck import REPLAY_KEYS
from hog26.live_pool import classify_archetype

STATS_PATH = rc.corpus_root() / "corpus_stats.json"
REPORT_PATH = rc.corpus_root() / "CORPUS_VALIDATION.md"


def _html() -> str:
    return """
    <div class="battle_replay" data-tag="TESTTAG12">
      <img class="replay_card" data-card="hog-rider" data-ability="0" data-t="200" data-s="blue" style="left:100.0px;"/>
      <img class="replay_card" data-card="musketeer" data-ability="0" data-t="400" data-s="blue" style="left:200.0px;"/>
      <img class="replay_card" data-card="_invalid" data-ability="1" data-t="433" data-s="blue" style="left:216.5px;"/>
      <img class="replay_card" data-card="royal-hogs" data-ability="0" data-t="500" data-s="red" style="left:250.0px;"/>
      <div class="red marker" data-x="16500" data-y="17500" data-c="royal-hogs" data-t="500" data-i="1" data-s="t"></div>
      <div class="blue marker" data-x="17500" data-y="6500" data-c="hog-rider" data-t="200" data-i="1" data-s="t"></div>
    </div>
    """


def test_roots_default_and_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert rc.corpus_root().as_posix().endswith("artifacts/corpus/royaleapi")
    assert rc.download_root().as_posix().endswith("artifacts/corpus/royaleapi_dl")
    monkeypatch.setenv("HOG26_CORPUS_ROOT", str(tmp_path / "extract"))
    monkeypatch.setenv("HOG26_CORPUS_DL", str(tmp_path / "dl"))
    assert rc.corpus_root() == tmp_path / "extract"
    assert rc.download_root() == tmp_path / "dl"


def test_manifest_parses_and_archive_checksum() -> None:
    m = rc.read_manifest()
    assert len(m["files"]) == 65907
    assert len({e["path"] for e in m["files"]}) == 65907
    assert all(set(e) == {"path", "bytes", "sha256"} for e in m["files"][:200])
    assert m["archive"]["sha256"] == rc.ARCHIVE_SHA256
    assert m["archive"]["bytes"] == 534361487
    assert m["created_utc"] == "2026-11-01T20:09:17.503043+00:00"
    assert m["git_revision"] == "c9fec6d57e890fbad476b3204066dcf66eb9d273"


def test_iter_raw_files_flat_and_sharded(tmp_path: Path) -> None:
    raw = tmp_path / "data" / "raw"
    for rel in ("AAA.json", "00/BBB.json", "02/CCC.json"):
        p = raw / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}", encoding="utf-8")
    got = list(rc.iter_raw_files(tmp_path))
    assert [bid for _, bid in got] == ["BBB", "CCC", "AAA"]  # sorted path order
    assert got == list(rc.iter_raw_files(tmp_path))  # deterministic


def test_load_raw_json_and_errors(tmp_path: Path) -> None:
    p = tmp_path / "TESTTAG12.json"
    p.write_text(json.dumps({"schema_version": 1, "captured_at": "2026-08-06T00:00:00.000Z",
                             "payload": {"success": True, "html": _html()}}), encoding="utf-8")
    rec = rc.load_raw_json(p)
    assert rec["payload"]["success"] is True
    for bad in ({"schema_version": 2, "payload": {"html": ""}},
                {"schema_version": 1, "payload": {}},
                {"schema_version": 1, "payload": {"html": 5}}):
        q = tmp_path / "bad.json"
        q.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError):
            rc.load_raw_json(q)
    q = tmp_path / "notjson.json"
    q.write_text("{broken", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        rc.load_raw_json(q)


def test_parse_deck_from_html_events_markers_and_ticks() -> None:
    parsed = rc.parse_deck_from_html(_html())
    assert parsed["battle_tag"] == "TESTTAG12"
    assert parsed["decks"] == {
        "blue": ["hog-rider", "musketeer"],
        "red": ["royal-hogs"],
    }
    assert len(parsed["timeline_events"]) == 4
    assert len(parsed["map_markers"]) == 2
    assert parsed["has_timeline"] and parsed["has_markers"]
    assert parsed["ability_activations"] == 1
    assert parsed["invalid_ability_events"] == 1
    assert parsed["invalid_ability_ticks"] == [433]
    ev = parsed["timeline_events"][0]
    assert (ev["card"], ev["tick"], ev["seconds"], ev["side"]) == ("hog-rider", 200, 10.0, "blue")
    assert rc.ticks_to_seconds(400) == 20.0
    assert parsed["map_markers"][1]["x"] == 17500


def test_slug_mapping_and_hog26_constant() -> None:
    assert rc.HOG26_SLUGS == REPLAY_KEYS
    assert rc.slug_to_engine_card("the-log") == "Log"
    assert rc.slug_to_engine_card("ice-golem") == "IceGolemite"
    assert rc.slug_to_engine_card("ice-spirit") == "IceSpirits"
    assert classify_archetype(rc.deck_to_engine(["royal-hogs", "fireball"])) == "Royal Hogs"
    assert classify_archetype(rc.deck_to_engine(["sparky", "fireball"])) == "Sparky"
    assert classify_archetype(rc.deck_to_engine(["lava-hound", "fireball"])) == "Lava Hound"
    # Priority order: HogRider precedes RoyalHogs in live_pool.py:146-182.
    assert classify_archetype(rc.deck_to_engine(["royal-hogs", "hog-rider"])) == "Hog Cycle"


def test_cleaned_legacy_readers(tmp_path: Path) -> None:
    d = tmp_path / "data" / "cleaned-legacy"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"accepted_unique": 1}), encoding="utf-8")
    (d / "matches.jsonl").write_text('{"battle_id":"B1"}\n\n', encoding="utf-8")
    (d / "events.jsonl").write_text('{"battle_id":"B1","event_type":"card_play"}\n', encoding="utf-8")
    (d / "quarantine.jsonl").write_text('{"reasons":["cloudflare_challenge"]}\n', encoding="utf-8")
    assert rc.read_cleaned_manifest(tmp_path)["accepted_unique"] == 1
    assert list(rc.iter_cleaned_matches(tmp_path)) == [{"battle_id": "B1"}]
    assert list(rc.iter_cleaned_events(tmp_path))[0]["event_type"] == "card_play"
    assert list(rc.iter_cleaned_quarantine(tmp_path))[0]["reasons"] == ["cloudflare_challenge"]


def test_stats_json_matches_validation_report() -> None:
    assert STATS_PATH.is_file() and REPORT_PATH.is_file()
    s = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    text = REPORT_PATH.read_text(encoding="utf-8")
    manifest = rc.read_manifest()
    n = len(manifest["files"])
    assert s["manifest"]["file_entries"] == n == 65907
    assert s["counts"]["tar_listing_files"] == s["counts"]["extracted_files"] == n
    assert s["counts"]["missing_from_extract"] == s["counts"]["extra_in_extract"] == 0
    assert s["counts"]["hash_verification"]["ok"] == n
    assert s["raw_sample"]["n"] == 200 and s["raw_sample"]["parse_pct"] >= 50.0
    assert s["provenance"]["archive_sha_matches_manifest"] is True
    assert s["provenance"]["archive_sha_matches_hf_lfs"] is True
    assert s["any_stop_fired"] is False
    # Every reported headline number appears in the validation report.
    for needle in (
        f"{n:,}",
        f"{s['raw_sample']['parse_pct']}%",
        f"{s['relevance']['hog26']['metadata_battles_with_hog26_side']:,}",
        f"{s['relevance']['hog26']['cleaned_legacy_battles_with_hog26_side']:,}",
        f"{s['disk']['free_gib_before']} GiB",
        "**no** |",
        rc.ARCHIVE_SHA256,
    ):
        assert needle in text, needle
    for arch in ("Royal Hogs", "Sparky", "Elixir Golem", "Goblin Drill", "Graveyard", "Lava Hound"):
        assert arch in s["relevance"]["weak_archetypes_metadata_side_counts"]
        assert arch in text
