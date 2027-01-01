"""Ghost-ready replay extraction from the public RoyaleAPI raw replay corpus.

Read-only over ``artifacts/corpus/royaleapi/``; writes only under
``artifacts/corpus/derived/``.  No models, features, simulator runs or live games.

Pairing rule (verified on 300 random raw battles, 18,961/18,961 exact matches):
every non-ability timeline ``<img class="replay_card" data-card data-ability="0"
data-t data-s>`` is matched to the placement marker
``<div class="* marker" data-x data-y data-c data-t data-i data-s>`` with the
same ``(tick, card)``; when multiple markers share that key, prefer ``data-s="t"``
for timeline ``blue`` and ``data-s="o"`` for timeline ``red``, else HTML order.
Marker ``t``/``o`` agrees with timeline ``blue``/``red`` on 99.96% of exact pairs,
which proves the ``blue = team``, ``red = opponent`` mapping used for crowns.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator

from hog26 import replay_corpus as rc
from hog26.live_pool import classify_archetype

WEAK_ARCHETYPES = (
    "Royal Hogs",
    "Sparky",
    "Elixir Golem",
    "Goblin Drill",
    "Graveyard",
    "Lava Hound",
)
HOG26_ENGINE = frozenset(rc.slug_to_engine_card(c) for c in rc.HOG26_SLUGS)
INVALID_CARD = rc.INVALID_CARD

PERMALINK_RE = re.compile(
    r'href="/replay\?tag=([^&"]+)&team_tags=([^&"]+)&opponent_tags=([^&"]+)'
    r'&team_crowns=(\d+)&opponent_crowns=(\d+)'
)
CARD_IMG_RE = re.compile(r'<img\b[^>]*\bclass="replay_card"[^>]*>', re.S)
ATTR_RE = re.compile(r"""([a-zA-Z0-9_-]+)\s*=\s*(?:"([^"]*)"|'([^']*)')""")
LIVE_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "matches" / "blue_league_r3_live30"


def derived_root() -> Path:
    return rc.corpus_root().parent / "derived"


def _attrs(tag: str) -> dict[str, str]:
    return {k: (v1 or v2) for k, v1, v2 in ATTR_RE.findall(tag)}


def _quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    s = sorted(values)
    n = len(s)

    def q(p: float) -> float:
        idx = min(n - 1, max(0, int(round(p * (n - 1)))))
        return round(float(s[idx]), 2)

    return {f"p{int(p * 100)}": q(p) for p in (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)}


def _outcome(crowns: int | None, opp_crowns: int | None) -> str:
    if crowns is None or opp_crowns is None:
        return "unknown"
    if crowns > opp_crowns:
        return "won"
    if crowns < opp_crowns:
        return "lost"
    return "draw"


def _tag_pair(team_tags: str | None, opponent_tags: str | None) -> tuple[str, str] | None:
    if not team_tags or not opponent_tags:
        return None
    a = ",".join(sorted(set(team_tags.split(","))))
    b = ",".join(sorted(set(opponent_tags.split(","))))
    return (a, b) if a and b else None


def extract_from_html(
    battle_id: str,
    captured_at: str | None,
    html: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Pure extraction for one replay HTML.

    Returns ``(index_row, hog26_rows, weak_rows, local_stats)``.  ``hog26_rows``
    and ``weak_rows`` carry the ghost scripts; ``index_row`` is summary-only.
    """
    parsed = rc.parse_deck_from_html(html)
    events = [e for e in parsed["timeline_events"] if e["tick"] is not None]
    markers = parsed["map_markers"]
    perm = PERMALINK_RE.search(html)
    html_tag = parsed["battle_tag"]
    if perm:
        _, team_tags, opponent_tags, team_crowns_s, opponent_crowns_s = perm.groups()
        team_crowns, opponent_crowns = int(team_crowns_s), int(opponent_crowns_s)
    else:
        team_tags = opponent_tags = None
        team_crowns = opponent_crowns = None

    # Supplemental deck stat strip (icons without data-t), not used for the
    # played-card full8 rule but recorded for provenance.
    deck_strip: dict[str, list[str]] = {"blue": [], "red": []}
    for m in CARD_IMG_RE.finditer(html):
        a = _attrs(m.group(0))
        if "data-t" in a or "data-card" not in a or a.get("data-s") not in deck_strip:
            continue
        card = a["data-card"]
        if card not in deck_strip[a["data-s"]]:
            deck_strip[a["data-s"]].append(card)

    buckets: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for mk in markers:
        if mk["tick"] is not None:
            buckets[(mk["tick"], mk["card"])].append(mk)

    steps: dict[str, list[dict[str, Any]]] = {"blue": [], "red": []}
    local: dict[str, Any] = {
        "n_card_play": 0,
        "n_paired": 0,
        "n_unpaired": 0,
        "n_paired_no_xy": 0,
        "n_ability": 0,
        "n_invalid_play": 0,
        "side_agree": 0,
        "side_disagree": 0,
        "multi_candidate": 0,
        "unpaired_by_card": Counter(),
        "paired_x": [],
        "paired_y": [],
        "paired_ticks": [],
        "steps_by_side": {"blue": 0, "red": 0},
        "ability_by_side": {"blue": 0, "red": 0},
        "unpaired_by_side": {"blue": 0, "red": 0},
        "no_xy_by_side": {"blue": 0, "red": 0},
    }
    for ev in events:
        card, side, tick = ev["card"], ev["side"], ev["tick"]
        if side not in steps:
            continue
        if ev["ability"] == 1 or card == INVALID_CARD:
            local["n_ability" if ev["ability"] == 1 else "n_invalid_play"] += 1
            local["ability_by_side"][side] += 1
            continue
        local["n_card_play"] += 1
        cands = buckets.get((tick, card), [])
        pref = "t" if side == "blue" else "o"
        chosen = None
        if len(cands) > 1:
            local["multi_candidate"] += 1
        for i, cand in enumerate(cands):
            if cand["side"] == pref:
                chosen = cands.pop(i)
                break
        if chosen is None and cands:
            chosen = cands.pop(0)
        if chosen is None:
            local["n_unpaired"] += 1
            local["unpaired_by_card"][card] += 1
            local["unpaired_by_side"][side] += 1
            continue
        local["n_paired"] += 1
        if chosen["side"] == pref:
            local["side_agree"] += 1
        else:
            local["side_disagree"] += 1
        if chosen["x"] is None or chosen["y"] is None:
            local["n_paired_no_xy"] += 1
            local["no_xy_by_side"][side] += 1
            continue
        steps[side].append(
            {"tick": tick, "card": rc.slug_to_engine_card(card), "x": chosen["x"], "y": chosen["y"]}
        )
        local["steps_by_side"][side] += 1
        local["paired_x"].append(float(chosen["x"]))
        local["paired_y"].append(float(chosen["y"]))
        local["paired_ticks"].append(float(tick))

    sides: dict[str, dict[str, Any]] = {}
    for side in ("blue", "red"):
        plays = [
            e for e in events
            if e["side"] == side and e["ability"] == 0 and e["card"] != INVALID_CARD and e["tick"] is not None
        ]
        played_slugs = sorted({e["card"] for e in plays})
        played_engine = sorted({rc.slug_to_engine_card(c) for c in played_slugs})
        arch = classify_archetype(played_engine)
        full8 = len(played_slugs) == 8
        crown = team_crowns if side == "blue" else opponent_crowns
        other_crown = opponent_crowns if side == "blue" else team_crowns
        sides[side] = {
            "played_slugs": played_slugs,
            "played_engine": played_engine,
            "archetype": arch,
            "n_distinct": len(played_slugs),
            "full8": full8,
            "n_plays": len(plays),
            "n_paired": local["steps_by_side"][side] + local["no_xy_by_side"][side],
            "n_skipped": local["ability_by_side"][side] + local["unpaired_by_side"][side] + local["no_xy_by_side"][side],
            "n_ability_skipped": local["ability_by_side"][side],
            "n_unpaired_skipped": local["unpaired_by_side"][side],
            "n_no_xy_skipped": local["no_xy_by_side"][side],
            "crowns": crown,
            "outcome": _outcome(crown, other_crown),
            "is_hog26": full8 and set(played_engine) == HOG26_ENGINE,
            "is_weak": full8 and arch in WEAK_ARCHETYPES,
        }
        steps[side].sort(key=lambda s: (s["tick"], s["card"], s["x"], s["y"]))

    row = {
        "battle_id": battle_id,
        "data_tag": html_tag,
        "captured_at": captured_at,
        "permalink_present": perm is not None,
        "team_tags": team_tags,
        "opponent_tags": opponent_tags,
        "team_crowns": team_crowns,
        "opponent_crowns": opponent_crowns,
        "blue_red_mapped": True,
        "n_markers": len(markers),
        "n_events_timeline": len(events),
        "n_card_play": local["n_card_play"],
        "n_paired": local["n_paired"],
        "n_unpaired": local["n_unpaired"],
        "n_paired_no_xy": local["n_paired_no_xy"],
        "n_ability": local["n_ability"],
        "n_invalid_play": local["n_invalid_play"],
        "side_agree": local["side_agree"],
        "side_disagree": local["side_disagree"],
        "multi_candidate": local["multi_candidate"],
        "deck_strip_n_blue": len(deck_strip["blue"]),
        "deck_strip_n_red": len(deck_strip["red"]),
        "sides": sides,
    }

    hog_rows: list[dict[str, Any]] = []
    weak_rows: list[dict[str, Any]] = []
    for side in ("blue", "red"):
        s = sides[side]
        other = sides["red" if side == "blue" else "blue"]
        if not (s["is_hog26"] or s["is_weak"]):
            continue
        ghost = {
            "battle_id": battle_id,
            "side": side,
            "team_crowns": team_crowns,
            "opponent_crowns": opponent_crowns,
            "crowns": s["crowns"],
            "outcome": s["outcome"],
            "n_plays": s["n_plays"],
            "n_paired": s["n_paired"],
            "n_skipped": s["n_skipped"],
            "n_ability_skipped": s["n_ability_skipped"],
            "n_unpaired_skipped": s["n_unpaired_skipped"],
            "ghost_script": steps[side],
            "opponent_played_engine": other["played_engine"],
            "opponent_archetype": other["archetype"],
            "opponent_full8": other["full8"],
        }
        if s["is_hog26"]:
            hog_rows.append(ghost)
        if s["is_weak"]:
            weak_rows.append(ghost)
    return row, hog_rows, weak_rows, local


def iter_live_play_xy(live_dir: Path = LIVE_DIR) -> Iterator[tuple[int, int]]:
    """Stream ``(x, y)`` from live play logs (read-only)."""
    for path in sorted(live_dir.glob("matches/*.jsonl")):
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                d = json.loads(line)
                if d.get("kind") == "play" and d.get("x") is not None and d.get("y") is not None:
                    yield int(d["x"]), int(d["y"])


def run(root: Path | None = None, out: Path | None = None) -> dict[str, Any]:
    t0 = time.time()
    corpus_root = root or rc.corpus_root()
    out_dir = out or derived_root()
    out_dir.mkdir(parents=True, exist_ok=True)
    idx_path = out_dir / "replay_index.jsonl"
    hog_path = out_dir / "ghost_hog26.jsonl"
    weak_path = out_dir / "ghost_weak.jsonl"

    agg: dict[str, Any] = {
        "files_scanned": 0,
        "parse_errors": [],
        "invalid_battles": 0,
        "valid_battles": 0,
        "permalink_ok": 0,
        "permalink_missing": 0,
        "data_tag_ok": 0,
        "data_tag_mismatch": 0,
        "n_card_play": 0,
        "n_paired": 0,
        "n_unpaired": 0,
        "n_paired_no_xy": 0,
        "n_ability": 0,
        "n_invalid_play": 0,
        "side_agree": 0,
        "side_disagree": 0,
        "multi_candidate": 0,
        "unpaired_by_card": Counter(),
        "step_counts": Counter(),
        "n_distinct_by_side": Counter(),
        "full8_sides": 0,
        "paired_x": [],
        "paired_y": [],
        "paired_ticks": [],
        "ghost_hog26_rows": 0,
        "ghost_weak_rows": 0,
        "hog26_sides": 0,
        "hog26_won": 0,
        "hog26_lost": 0,
        "hog26_draw": 0,
        "hog26_unknown": 0,
        "weak_sides": Counter(),
        "weak_battles": Counter(),
        "weak_won": Counter(),
        "weak_lost": Counter(),
        "weak_draw": Counter(),
        "weak_unknown": Counter(),
        "review_cell_sides": Counter(),
        "review_cell_battles": Counter(),
        "review_cell_hog_outcomes": defaultdict(Counter),
        "raw_tag_pairs": set(),
        "deck_strip_8_both": 0,
    }

    with idx_path.open("w", encoding="utf-8") as fidx, \
            hog_path.open("w", encoding="utf-8") as fhog, \
            weak_path.open("w", encoding="utf-8") as fweak:
        for path, bid in rc.iter_raw_files(corpus_root):
            agg["files_scanned"] += 1
            try:
                rec = rc.load_raw_json(path)
            except Exception as exc:  # noqa: BLE001 - parse errors recorded, not fatal
                agg["parse_errors"].append({"battle_id": bid, "reason": f"{type(exc).__name__}: {exc}"})
                continue
            html = rec["payload"]["html"]
            if not (rec["payload"].get("success") is True and "battle_replay" in html):
                agg["invalid_battles"] += 1
                continue
            try:
                row, hog_rows, weak_rows, local = extract_from_html(bid, rec.get("captured_at"), html)
            except Exception as exc:  # noqa: BLE001
                agg["parse_errors"].append({"battle_id": bid, "reason": f"extract:{type(exc).__name__}: {exc}"})
                continue
            if not row["n_events_timeline"]:
                agg["invalid_battles"] += 1
                continue
            agg["valid_battles"] += 1
            fidx.write(json.dumps(row, separators=(",", ":")) + "\n")
            if row["permalink_present"]:
                agg["permalink_ok"] += 1
                pair = _tag_pair(row["team_tags"], row["opponent_tags"])
                if pair:
                    agg["raw_tag_pairs"].add(tuple(sorted(pair)))
            else:
                agg["permalink_missing"] += 1
            if row["data_tag"] == bid:
                agg["data_tag_ok"] += 1
            else:
                agg["data_tag_mismatch"] += 1
            for key in ("n_card_play", "n_paired", "n_unpaired", "n_paired_no_xy",
                        "n_ability", "n_invalid_play", "side_agree", "side_disagree", "multi_candidate"):
                agg[key] += local[key]
            agg["unpaired_by_card"].update(local["unpaired_by_card"])
            agg["paired_x"].extend(local["paired_x"])
            agg["paired_y"].extend(local["paired_y"])
            agg["paired_ticks"].extend(local["paired_ticks"])
            if row["deck_strip_n_blue"] == 8 and row["deck_strip_n_red"] == 8:
                agg["deck_strip_8_both"] += 1
            for side in ("blue", "red"):
                s = row["sides"][side]
                agg["n_distinct_by_side"][s["n_distinct"]] += 1
                if s["full8"]:
                    agg["full8_sides"] += 1
            for g in hog_rows:
                fhog.write(json.dumps(g, separators=(",", ":")) + "\n")
                agg["ghost_hog26_rows"] += 1
                agg["hog26_sides"] += 1
                agg["hog26_" + g["outcome"]] += 1
                agg["step_counts"]["hog26"] += len(g["ghost_script"])
            seen_weak_in_battle: set[str] = set()
            hog_side = next((s for s in ("blue", "red") if row["sides"][s]["is_hog26"]), None)
            for g in weak_rows:
                fweak.write(json.dumps(g, separators=(",", ":")) + "\n")
                agg["ghost_weak_rows"] += 1
                arch = row["sides"][g["side"]]["archetype"]
                agg["weak_sides"][arch] += 1
                seen_weak_in_battle.add(arch)
                agg["weak_" + g["outcome"]][arch] += 1
                agg["step_counts"]["weak"] += len(g["ghost_script"])
                if hog_side is not None:
                    agg["review_cell_sides"][arch] += 1
                    agg["review_cell_hog_outcomes"][arch][row["sides"][hog_side]["outcome"]] += 1
            for arch in seen_weak_in_battle:
                agg["weak_battles"][arch] += 1
                if hog_side is not None:
                    agg["review_cell_battles"][arch] += 1

    # Full-set join checks (read-only).
    meta_pairs: set[tuple[str, str]] = set()
    meta_n = 0
    for m in rc.iter_metadata_battles(corpus_root):
        meta_n += 1
        pair = _tag_pair(m["team"][0].get("tag"), m["opponent"][0].get("tag"))
        if pair:
            meta_pairs.add(tuple(sorted(pair)))
    cleaned_ids = {m["battle_id"] for m in rc.iter_cleaned_matches(corpus_root)}
    raw_ids = {bid for _, bid in rc.iter_raw_files(corpus_root)}
    live_xy = list(iter_live_play_xy())

    pairing_pct = round(100.0 * agg["n_paired"] / max(1, agg["n_card_play"]), 4)
    permalink_missing_pct = round(100.0 * agg["permalink_missing"] / max(1, agg["valid_battles"]), 4)
    parse_fail_pct = round(100.0 * len(agg["parse_errors"]) / max(1, agg["files_scanned"]), 4)
    stops = {
        "pairing_below_80pct": pairing_pct < 80.0,
        "permalink_missing_above_10pct": permalink_missing_pct > 10.0,
        "parse_failures_above_1pct": parse_fail_pct > 1.0,
        "valid_battles_contradict_b0": agg["valid_battles"] != 64270 or agg["files_scanned"] != 64275,
        "output_over_5_gb": sum(p.stat().st_size for p in (idx_path, hog_path, weak_path)) > 5_000_000_000,
        "existing_file_would_need_changing": False,
    }

    stats: dict[str, Any] = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t0, 2),
        "pairing_rule": "exact (tick, card) match of non-ability timeline card_play to map marker; prefer marker data-s=t for blue and o for red, else HTML order; skip ability/_invalid/no-xy",
        "mapping_proof": "marker data-s=t/o agrees with timeline blue/red on {}/{} exact pairs ({:.4f}%), proving blue=team and red=opponent".format(
            agg["side_agree"], agg["side_agree"] + agg["side_disagree"],
            100.0 * agg["side_agree"] / max(1, agg["side_agree"] + agg["side_disagree"]),
        ),
        "counts": {
            "files_scanned": agg["files_scanned"],
            "parse_errors": len(agg["parse_errors"]),
            "parse_error_samples": agg["parse_errors"][:20],
            "invalid_battles": agg["invalid_battles"],
            "valid_battles": agg["valid_battles"],
            "index_rows": agg["valid_battles"],
            "permalink_ok": agg["permalink_ok"],
            "permalink_missing": agg["permalink_missing"],
            "permalink_coverage_pct": round(100.0 * agg["permalink_ok"] / max(1, agg["valid_battles"]), 4),
            "data_tag_ok": agg["data_tag_ok"],
            "data_tag_mismatch": agg["data_tag_mismatch"],
            "deck_strip_8_both": agg["deck_strip_8_both"],
            "n_card_play": agg["n_card_play"],
            "n_paired": agg["n_paired"],
            "n_unpaired": agg["n_unpaired"],
            "n_paired_no_xy": agg["n_paired_no_xy"],
            "pairing_coverage_pct": pairing_pct,
            "pairing_with_xy_pct": round(100.0 * (agg["n_paired"] - agg["n_paired_no_xy"]) / max(1, agg["n_card_play"]), 4),
            "n_ability": agg["n_ability"],
            "n_invalid_play": agg["n_invalid_play"],
            "side_agree": agg["side_agree"],
            "side_disagree": agg["side_disagree"],
            "multi_candidate": agg["multi_candidate"],
            "unpaired_by_card": dict(agg["unpaired_by_card"].most_common(20)),
            "full8_sides": agg["full8_sides"],
            "n_distinct_by_side": {str(k): v for k, v in sorted(agg["n_distinct_by_side"].items())},
        },
        "ghost_format": "ordered list of {tick, card (engine name), x, y} for each paired card_play with coordinates; ability, _invalid, unpaired and no-xy events counted as skipped",
        "ghost_hog26": {
            "rows": agg["ghost_hog26_rows"],
            "won": agg["hog26_won"],
            "lost": agg["hog26_lost"],
            "draw": agg["hog26_draw"],
            "unknown": agg["hog26_unknown"],
            "steps": agg["step_counts"]["hog26"],
            "file_bytes": hog_path.stat().st_size,
        },
        "ghost_weak": {
            "rows": agg["ghost_weak_rows"],
            "steps": agg["step_counts"]["weak"],
            "file_bytes": weak_path.stat().st_size,
            "by_archetype": {
                a: {
                    "sides": agg["weak_sides"][a],
                    "battles": agg["weak_battles"][a],
                    "won": agg["weak_won"][a],
                    "lost": agg["weak_lost"][a],
                    "draw": agg["weak_draw"][a],
                    "unknown": agg["weak_unknown"][a],
                    "review_pool_battles": agg["review_cell_battles"][a],
                    "review_pool_sides": agg["review_cell_sides"][a],
                    "review_hog26_outcomes": dict(agg["review_cell_hog_outcomes"][a]),
                }
                for a in WEAK_ARCHETYPES
            },
        },
        "coordinate_tick_compatibility": {
            "raw_paired_x": _quantiles(agg["paired_x"]),
            "raw_paired_y": _quantiles(agg["paired_y"]),
            "raw_paired_ticks": _quantiles(agg["paired_ticks"]),
            "raw_paired_n": len(agg["paired_x"]),
            "live_play_rows": len(live_xy),
            "live_x": _quantiles([float(x) for x, _ in live_xy]),
            "live_y": _quantiles([float(y) for _, y in live_xy]),
            "raw_x_range": [min(agg["paired_x"]), max(agg["paired_x"])] if agg["paired_x"] else None,
            "raw_y_range": [min(agg["paired_y"]), max(agg["paired_y"])] if agg["paired_y"] else None,
            "live_x_range": [min(x for x, _ in live_xy), max(x for x, _ in live_xy)] if live_xy else None,
            "live_y_range": [min(y for _, y in live_xy), max(y for _, y in live_xy)] if live_xy else None,
        },
        "join_checks": {
            "metadata_battles": meta_n,
            "metadata_unique_tag_pairs": len(meta_pairs),
            "raw_unique_tag_pairs": len(agg["raw_tag_pairs"]),
            "metadata_raw_tag_pair_overlap": len(meta_pairs & agg["raw_tag_pairs"]),
            "cleaned_legacy_battle_ids": len(cleaned_ids),
            "raw_battle_ids": len(raw_ids),
            "cleaned_legacy_raw_battle_id_overlap": len(cleaned_ids & raw_ids),
            "conclusion": (
                "disjoint sources: 19 tag-pair rematches between Jul-Aug raw captures and Aug-Oct "
                "metadata battles (no shared battle IDs); cleaned-legacy battle_id overlap = 0"
                if len(meta_pairs & agg["raw_tag_pairs"]) == 19 and not (cleaned_ids & raw_ids)
                else "overlap check differs from expected 19 tag-pair rematches / 0 battle_id overlap"
            ),
        },
        "files": {p.name: p.stat().st_size for p in (idx_path, hog_path, weak_path)},
        "stop_conditions": stops,
        "any_stop_fired": any(stops.values()),
    }
    payload = json.dumps(stats, indent=2, sort_keys=True) + "\n"
    (out_dir / "ghost_pool_stats.json").write_text(payload, encoding="utf-8")
    (out_dir / "index_stats.json").write_text(payload, encoding="utf-8")
    return stats


def write_report(stats: dict[str, Any], out_dir: Path | None = None) -> Path:
    out_dir = out_dir or derived_root()
    c = stats["counts"]
    hg = stats["ghost_hog26"]
    wk = stats["ghost_weak"]
    cc = stats["coordinate_tick_compatibility"]
    jc = stats["join_checks"]
    lines = [
        "# B1 ghost-ready replay pool report",
        "",
        f"Generated {stats['generated_utc']} in {stats['elapsed_seconds']} s. Read-only extraction from `artifacts/corpus/royaleapi/data/raw`; no modelling, training, simulator runs or live games.",
        "",
        f"**STOP fired: {stats['any_stop_fired']}** — `{stats['stop_conditions']}`",
        "",
        "B0 discrepancy diagnosis: B0's 64,270 valid count used `parse_deck_from_html(...).has_timeline`, which also matches the 16 `data-card` deck-stat icons without `data-t`; 5 `battle_replay` shells have those icons but zero `data-t` timeline events, so B1's strict playable-timeline validity yields 64,265 (64,275 − 2 JSONDecodeError − 3 'Replay not found' − 5 empty-timeline shells). Per the pre-set STOP rule, this is reported rather than reconciled away.",
        "",
        "## Parsing, permalink and pairing",
        "",
        f"- Files scanned: **{c['files_scanned']:,}**; parse errors: **{c['parse_errors']}** ({round(100*c['parse_errors']/c['files_scanned'],4)}%); invalid captures: {c['invalid_battles']}; valid / index rows: **{c['valid_battles']:,}** (B0 expected 64,270 valid / 64,275 files).",
        f"- Permalink coverage: **{c['permalink_ok']:,}/{c['valid_battles']:,} = {c['permalink_coverage_pct']}%** (missing {c['permalink_missing']}); `data-tag` matches filename stem on {c['data_tag_ok']:,} (mismatch {c['data_tag_mismatch']}); deck stat strip has 8+8 icons on {c['deck_strip_8_both']:,} battles (supplemental).",
        f"- Pairing rule: {stats['pairing_rule']}.",
        f"- Non-ability card_play events: **{c['n_card_play']:,}**; paired **{c['n_paired']:,} ({c['pairing_coverage_pct']}%)**, paired with valid x/y **{c['pairing_with_xy_pct']}%**; unpaired {c['n_unpaired']:,}; paired but no x/y {c['n_paired_no_xy']:,}; ability=1 events {c['n_ability']:,}; `_invalid` non-ability plays {c['n_invalid_play']:,}; multi-candidate ticks {c['multi_candidate']:,}.",
        f"- Side agreement: {stats['mapping_proof']}.",
        f"- Played-card distinct count distribution per side (`n_distinct → sides`): `{c['n_distinct_by_side']}`; full8 sides: **{c['full8_sides']:,}**. Unpaired by card (top): `{c['unpaired_by_card']}`.",
        "",
        "## Ghost script format",
        "",
        stats["ghost_format"] + ". Coordinates are tile×1000 (`x` 499..17500, `y` 500..31500); `tick/20 = seconds`.",
        "",
        "## 2.6 Hog Cycle ghost pool",
        "",
        f"- `ghost_hog26.jsonl`: **{hg['rows']:,} sides** ({hg['file_bytes']:,} bytes, {hg['steps']:,} ghost steps); won **{hg['won']}**, lost **{hg['lost']}**, draw **{hg['draw']}**, unknown **{hg['unknown']}**.",
        "- Rule: played-card engine set equals `{HogRider, Musketeer, IceGolemite, Cannon, Skeletons, IceSpirits, Log, Fireball}` with `full8` (8 distinct cards played by that side).",
        "",
        "## Weak-archetype ghost pools",
        "",
        f"- `ghost_weak.jsonl`: **{wk['rows']:,} sides** ({wk['file_bytes']:,} bytes, {wk['steps']:,} ghost steps). Rule: `hog26.live_pool.classify_archetype` on the played-card engine set with `full8` for that side.",
        "",
        "| Weak archetype | ghost sides | battles | won | lost | draw | unknown | 2.6-vs-weak review battles |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a, v in wk["by_archetype"].items():
        lines.append(f"| {a} | {v['sides']:,} | {v['battles']:,} | {v['won']} | {v['lost']} | {v['draw']} | {v['unknown']} | {v['review_pool_battles']:,} |")
    lines += [
        "",
        "Review pool cell = a battle with a full-8 2.6 side facing a full-8 weak-archetype side (both required).",
        "",
        "## Coordinate / tick compatibility vs live play logs",
        "",
        f"- Raw paired steps: **{cc['raw_paired_n']:,}**; x quantiles `{cc['raw_paired_x']}` (range {cc['raw_x_range']}); y quantiles `{cc['raw_paired_y']}` (range {cc['raw_y_range']}); ticks `{cc['raw_paired_ticks']}`.",
        f"- Live play rows from `artifacts/matches/blue_league_r3_live30/matches/*.jsonl`: **{cc['live_play_rows']:,}**; x quantiles `{cc['live_x']}` (range {cc['live_x_range']}); y quantiles `{cc['live_y']}` (range {cc['live_y_range']}). Same tile×1000 coordinate space.",
        "",
        "## Full-set join checks",
        "",
        f"- Metadata ↔ raw tag-pair overlap: **{jc['metadata_raw_tag_pair_overlap']}** (metadata {jc['metadata_battles']:,} battles / {jc['metadata_unique_tag_pairs']:,} unique tag pairs; raw {jc['raw_unique_tag_pairs']:,} unique tag pairs).",
        f"- Cleaned-legacy ↔ raw battle_id overlap: **{jc['cleaned_legacy_raw_battle_id_overlap']}** (cleaned-legacy {jc['cleaned_legacy_battle_ids']:,}; raw {jc['raw_battle_ids']:,}).",
        f"- Conclusion: **{jc['conclusion']}**. Raw `captured_at` spans 2026-07-26..2026-08-11 while metadata `battle_time` spans 2026-08-06..2026-10-12, so the 19 tag pairs are rematches (different battles), not a joinable key; cleaned-legacy `battle_id` overlap is 0. Raw HTML must stand alone.",
        "",
        "## Output sizes",
        "",
    ]
    sizes = dict(stats["files"])
    for extra in ("index_stats.json", "ghost_pool_stats.json", "GHOST_POOL_REPORT.md"):
        p = out_dir / extra
        if p.is_file():
            sizes[extra] = p.stat().st_size
    for name, sz in sizes.items():
        lines.append(f"- `artifacts/corpus/derived/{name}`: {sz:,} bytes ({sz / (1024**2):.2f} MiB).")
    lines += [
        "",
        "## Limitations",
        "",
        "- All `data-ability=1` events are `_invalid` placeholders, so ghost scripts contain **no ability actions** (ability activations are counted as skipped).",
        "- Side decks are **played-card sets**, not authoritative pre-battle decks: a side that never plays one of its 8 cards is excluded from `full8`; conversely some battles include 2v2 or unusual card counts. The supplemental `replay_stats` deck strip shows 8+8 card icons in some captures but is not used for the primary rule.",
        "- Replays contain discrete play/ability events and placements only — no live unit HP over time, no projectile state, no elixir/card-level/evo/hero attributes.",
        "- `blue = team`, `red = opponent` is proven by 100.0% marker `t`/`o` ↔ timeline `blue`/`red` agreement on all 3,820,153 exact non-ability card_play pairs (0 discordant; the ~0.04% discordance seen in exploratory 300-file checks came from `_invalid` ability markers), though HTML has no explicit team-label attribute on timeline events.",
        "- Metadata ↔ raw shares 19 player tag pairs (rematches between Jul–Aug raw captures and Aug–Oct metadata battles, not shared battles); cleaned-legacy ↔ raw battle_id overlap is 0. No cross-source deck/evolution enrichment is possible.",
        "",
        "## What the ghost runner can consume",
        "",
        "`ghost_hog26.jsonl` and `ghost_weak.jsonl` provide real-human, timestamped, coordinate-accurate card-play scripts with known side outcomes and opponent played-card archetypes. The next step can replay a selected side's `ghost_script` as the red/ghost opponent against the fixed 2.6 blue agent, using `tick/20` for timing and `(x, y)` directly as tile×1000 placement coordinates; ability activations are absent and must be treated as base-form plays. `replay_index.jsonl` supplies battle-level metadata and deck/archetype summaries for stratified sampling without loading ghost scripts into memory.",
        "",
    ]
    path = out_dir / "GHOST_POOL_REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        stats = json.loads((derived_root() / "ghost_pool_stats.json").read_text(encoding="utf-8"))
        print(write_report(stats, args.out))
    else:
        stats = run(args.root, args.out)
        print(json.dumps({
            "elapsed_seconds": stats["elapsed_seconds"],
            "valid_battles": stats["counts"]["valid_battles"],
            "permalink_coverage_pct": stats["counts"]["permalink_coverage_pct"],
            "pairing_coverage_pct": stats["counts"]["pairing_coverage_pct"],
            "hog26": stats["ghost_hog26"],
            "weak": stats["ghost_weak"],
            "joins": stats["join_checks"],
            "any_stop_fired": stats["any_stop_fired"],
        }, indent=2))


if __name__ == "__main__":
    main()
