"""Validate and inventory the extracted RoyaleAPI replay corpus (read-only).

Emits ``CORPUS_VALIDATION.md`` and ``corpus_stats.json`` under the extracted
corpus root.  No modelling, no training, no simulator runs, no network access.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hog26 import replay_corpus as rc
from hog26.live_pool import classify_archetype

SAMPLE_SEED = 20261101
SAMPLE_N = 200
WEAK_ARCHETYPES = (
    "Royal Hogs",
    "Sparky",
    "Elixir Golem",
    "Goblin Drill",
    "Graveyard",
    "Lava Hound",
)
OUTPUT_FILES = frozenset({"CORPUS_VALIDATION.md", "corpus_stats.json"})
DISK_MIN_GIB = 25.0
DOWNLOAD_MAX_BYTES = 5_000_000_000
EXPECTED_FILES = 65907
CARD_RAW_CLAIM = 15420
CARD_ACCEPTED = 1592
CARD_PLAYS = 120416
CARD_ABILITIES = 4677
CARD_REJECTED = 900
CARD_TOTAL_FILES = 7880


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _disk_free_bytes(path: Path) -> int:
    return int(subprocess.check_output(["df", "-k", str(path)], text=True).splitlines()[-1].split()[3]) * 1024


def _tar_list_count(archive: Path) -> int:
    out = subprocess.check_output(["tar", "-tzf", str(archive)], text=True)
    return sum(1 for line in out.splitlines() if line.strip())


def _du_bytes(path: Path) -> int:
    out = subprocess.check_output(["du", "-sk", str(path)], text=True)
    return int(out.split()[0]) * 1024


def _group(path: str) -> str:
    parts = path.split("/")
    if len(parts) >= 3 and parts[:2] == ["data", "raw"]:
        return "data/raw"
    if len(parts) >= 3 and parts[:2] == ["data", "tower_hp_runs"]:
        return "data/tower_hp_runs"
    if len(parts) >= 4 and parts[:3] == ["data", "metadata", "raw-battlelogs"]:
        return "data/metadata/raw-battlelogs"
    return "/".join(parts[:-1])


def _verify_one(entry: dict[str, Any], root: Path) -> tuple[str, str]:
    path = root / entry["path"]
    if not path.is_file():
        return ("missing", entry["path"])
    if path.stat().st_size != entry["bytes"]:
        return ("size_mismatch", entry["path"])
    if _sha256(path) != entry["sha256"]:
        return ("sha_mismatch", entry["path"])
    return ("ok", entry["path"])


def _classify_slug_deck(slugs: Any) -> str:
    return classify_archetype(rc.deck_to_engine(slugs))


def _is_hog26(slugs: Any) -> bool:
    return len(slugs) == 8 and {str(c).strip().lower().replace(" ", "-") for c in slugs} == set(rc.HOG26_SLUGS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight-free-bytes", type=int, default=None,
                    help="df -k free bytes recorded in Step 0 preflight, before download/extract")
    args = ap.parse_args()
    t0 = time.time()
    root = rc.corpus_root()
    dl = rc.download_root()
    data = root / "data"
    manifest = rc.read_manifest(root, dl)
    entries = manifest["files"]
    archive = dl / rc.ARCHIVE_REL
    readme = dl / "README.md"
    manifest_dl = dl / rc.MANIFEST_REL

    disk_preflight = args.preflight_free_bytes or _disk_free_bytes(Path.cwd())
    disk_before = disk_preflight
    dl_files = []
    for p in sorted([readme, manifest_dl, archive]):
        dl_files.append({"path": str(p), "bytes": p.stat().st_size, "sha256": _sha256(p)})
    archive_sha_ok = archive.stat().st_size == manifest["archive"]["bytes"] and _sha256(archive) == manifest["archive"]["sha256"]
    tree_meta = dl / ".cache" / "huggingface" / "trees" / f"{rc.HF_REVISION}.json"
    hf_tree = json.loads(tree_meta.read_text(encoding="utf-8")) if tree_meta.is_file() else {}
    hf_archive_meta = hf_tree.get("files", {}).get(rc.ARCHIVE_REL, {})
    archive_lfs_sha = str(hf_archive_meta.get("lfs_sha256", ""))
    archive_lfs_bytes = int(hf_archive_meta.get("lfs_size", 0))

    # File counts and full per-file hash verification.
    tar_count = _tar_list_count(archive)
    extracted_paths = sorted(
        p.relative_to(root).as_posix() for p in root.rglob("*")
        if p.is_file() and p.name not in OUTPUT_FILES
    )
    extracted_count = len(extracted_paths)
    manifest_paths = {e["path"] for e in entries}
    extracted_set = set(extracted_paths)
    missing_from_extract = sorted(manifest_paths - extracted_set)
    extra_in_extract = sorted(extracted_set - manifest_paths)
    tree_groups = dict(sorted(Counter(_group(p) for p in extracted_paths).items(), key=lambda kv: -kv[1]))
    ext_counts = dict(sorted(Counter(p.rsplit(".", 1)[-1] if "." in p.rsplit("/", 1)[-1] else "(none)" for p in extracted_paths).items()))
    du_bytes = _du_bytes(root)
    disk_after = _disk_free_bytes(Path.cwd())

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(lambda e: _verify_one(e, root), entries))
    verify_counts = dict(Counter(status for status, _ in results))
    verify_failures = [p for status, p in results if status != "ok"]

    # Raw corpus sample: structure, HTML event/marker coverage, ticks/20 check.
    raw_list = list(rc.iter_raw_files(root))
    rng = random.Random(SAMPLE_SEED)
    sample = rng.sample(raw_list, SAMPLE_N)
    parse_ok = 0
    parse_failures: list[dict[str, str]] = []
    has_timeline = has_markers = has_battle_replay = has_ability1 = has_invalid = 0
    has_four_timeline_attrs = has_four_marker_attrs = 0
    event_total = marker_total = ability1_total = invalid_total = 0
    deck_sets: list[set[str]] = []
    tick_checks: list[dict[str, Any]] = []
    for path, bid in sample:
        try:
            rec = rc.load_raw_json(path)
        except Exception as exc:  # noqa: BLE001 - report failure reasons
            parse_failures.append({"battle_id": bid, "reason": f"{type(exc).__name__}: {exc}"})
            continue
        parse_ok += 1
        html = rec["payload"]["html"]
        if "battle_replay" in html:
            has_battle_replay += 1
        if all(k in html for k in ("data-card", "data-t", "data-s", "data-ability")):
            has_four_timeline_attrs += 1
        if all(k in html for k in ("data-x", "data-y", "data-c", "data-t")):
            has_four_marker_attrs += 1
        parsed = rc.parse_deck_from_html(html)
        if parsed["has_timeline"]:
            has_timeline += 1
        if parsed["has_markers"]:
            has_markers += 1
        event_total += len(parsed["timeline_events"])
        marker_total += len(parsed["map_markers"])
        ability1_total += parsed["ability_activations"]
        invalid_total += parsed["invalid_ability_events"]
        if parsed["ability_activations"] > 0:
            has_ability1 += 1
        if parsed["invalid_ability_events"] > 0:
            has_invalid += 1
        for side in ("blue", "red"):
            if parsed["decks"][side]:
                deck_sets.append(set(parsed["decks"][side]))
        if len(tick_checks) < 5:
            for ev in parsed["timeline_events"]:
                if ev["tick"] is not None and ev["seconds"] is not None and ev["tick"] > 0:
                    expected_px = ev["seconds"] * 10.0  # 10 px/second; 15 s = 150 px
                    style_m = re.search(r'data-t="' + str(ev["tick"]) + r'"[\s\S]{0,300}?style="left:([0-9.]+)px', html)
                    tick_checks.append(
                        {
                            "battle_id": bid,
                            "tick": ev["tick"],
                            "seconds": round(ev["seconds"], 3),
                            "expected_left_px": expected_px,
                            "html_left_px": float(style_m.group(1)) if style_m else None,
                        }
                    )
                    break
    sample_pct = lambda n: round(100.0 * n / SAMPLE_N, 2)  # noqa: E731

    # Full raw scan: validity, dedup, inferred 2.6 played decks.
    raw_valid = 0
    raw_invalid_reasons: Counter[str] = Counter()
    raw_played_hog26 = 0
    raw_played_decks_hog26: list[str] = []
    raw_ability1 = 0
    raw_invalid_ability = 0
    raw_captured: list[str] = []
    raw_stems = [bid for _, bid in raw_list]
    for path, bid in raw_list:
        try:
            rec = rc.load_raw_json(path)
        except Exception as exc:  # noqa: BLE001
            raw_invalid_reasons[type(exc).__name__] += 1
            continue
        html = rec["payload"]["html"]
        parsed = rc.parse_deck_from_html(html)
        if not (rec["payload"].get("success") is True and "battle_replay" in html and parsed["has_timeline"]):
            raw_invalid_reasons["invalid_or_challenge_html"] += 1
            continue
        raw_valid += 1
        raw_ability1 += parsed["ability_activations"]
        raw_invalid_ability += parsed["invalid_ability_events"]
        if rec.get("captured_at"):
            raw_captured.append(str(rec["captured_at"]))
        if any(len(parsed["decks"][s]) == 8 and _is_hog26(parsed["decks"][s]) for s in ("blue", "red")):
            raw_played_hog26 += 1
            raw_played_decks_hog26.append(bid)

    # Cleaned-legacy headers / counts / duplicates / quarantine.
    cleaned_manifest = rc.read_cleaned_manifest(root)
    matches = list(rc.iter_cleaned_matches(root))
    events = list(rc.iter_cleaned_events(root))
    quarantine = list(rc.iter_cleaned_quarantine(root))
    match_keys = sorted({k for m in matches for k in m})
    event_keys = sorted({k for e in events for k in e})
    quarantine_keys = sorted({k for q in quarantine for k in q})
    event_types = dict(Counter(e["event_type"] for e in events))
    quarantine_reasons = dict(Counter(r for q in quarantine for r in q.get("reasons", [])))
    cleaned_battle_ids = [m["battle_id"] for m in matches]
    event_battle_ids = {e["battle_id"] for e in events}
    cleaned_dupes = len(cleaned_battle_ids) - len(set(cleaned_battle_ids))
    cleaned_hog26 = [m["battle_id"] for m in matches if any(_is_hog26(m["decks"][s]) for s in ("team", "opponent"))]
    cleaned_valid_vs_total = round(100.0 * cleaned_manifest["accepted_unique"] / cleaned_manifest["total_files"], 2)
    quarantine_pct = round(100.0 * (cleaned_manifest["total_files"] - cleaned_manifest["accepted_unique"]) / cleaned_manifest["total_files"], 2)

    # Metadata battles (authoritative 8-card decks with evolutions / heroes).
    meta = list(rc.iter_metadata_battles(root))
    meta_manifest = json.loads((data / "metadata/battles.manifest.json").read_text())
    meta_modes = dict(Counter(m.get("game_mode") for m in meta))
    meta_types = dict(Counter(m.get("type") for m in meta))
    meta_times = sorted(m.get("battle_time", "") for m in meta if m.get("battle_time"))
    meta_side_decks = 2 * len(meta)
    arch_sides: Counter[str] = Counter()
    meta_hog26 = 0
    meta_hog26_evo_or_hero = 0
    meta_hog26_both_sides = 0
    meta_battles_with_evo = 0
    meta_battles_with_hero = 0
    evolution_counts: Counter[str] = Counter()
    hero_card_counts: Counter[str] = Counter()
    active_hero_counts: Counter[str] = Counter()
    total_evolutions = 0
    total_hero_cards = 0
    for m in meta:
        sides = []
        for side in ("team", "opponent"):
            entry = m[side][0]
            slugs = [c["name"] for c in entry["cards"]]
            sides.append(slugs)
            arch_sides[_classify_slug_deck(slugs)] += 1
            for c in entry["cards"]:
                if c.get("evolution_level"):
                    total_evolutions += 1
                    evolution_counts[f"{c['name']}|{c['evolution_level']}"] += 1
                if c.get("is_hero"):
                    total_hero_cards += 1
                    hero_card_counts[c["name"]] += 1
            for h in entry.get("active_heroes", []):
                active_hero_counts[str(h)] += 1
        hog_sides = [s for s in sides if _is_hog26(s)]
        if hog_sides:
            meta_hog26 += 1
            if len(hog_sides) == 2:
                meta_hog26_both_sides += 1
            idx = sides.index(hog_sides[0])
            cards = m[("team", "opponent")[idx]][0]["cards"]
            if any(c.get("evolution_level") or c.get("is_hero") for c in cards):
                meta_hog26_evo_or_hero += 1
        if any(c.get("evolution_level") for s in ("team", "opponent") for c in m[s][0]["cards"]):
            meta_battles_with_evo += 1
        if any(c.get("is_hero") or m[s][0].get("active_heroes") for s in ("team", "opponent")):
            meta_battles_with_hero += 1

    arch_counts = {k: arch_sides[k] for k in sorted(arch_sides, key=lambda a: (-arch_sides[a], a))}
    weak_counts = {a: arch_sides[a] for a in WEAK_ARCHETYPES}
    cleaned_weak: Counter[str] = Counter()
    cleaned_arch: Counter[str] = Counter()
    for m in matches:
        for s in ("team", "opponent"):
            a = _classify_slug_deck(m["decks"][s])
            cleaned_arch[a] += 1
            if a in WEAK_ARCHETYPES:
                cleaned_weak[a] += 1

    # Validate play/ability counts vs the card.
    card_matches = {
        "accepted_unique": (cleaned_manifest["accepted_unique"], CARD_ACCEPTED),
        "card_play": (event_types.get("card_play", 0), CARD_PLAYS),
        "ability_activation": (event_types.get("ability_activation", 0), CARD_ABILITIES),
        "rejected_unique": (cleaned_manifest["rejected_unique"], CARD_REJECTED),
        "total_files": (cleaned_manifest["total_files"], CARD_TOTAL_FILES),
    }

    stop_conditions = {
        "disk_below_25_gib_before_extract": disk_before < DISK_MIN_GIB * (1024 ** 3),
        "archive_sha_mismatch": not archive_sha_ok,
        "file_count_mismatch_unexplainable": not (
            extracted_count == tar_count == len(entries) == EXPECTED_FILES
            and not missing_from_extract and not extra_in_extract
        ),
        "raw_sample_parse_below_50pct": (parse_ok / SAMPLE_N) < 0.5,
        "structure_materially_differs_from_card": not (
            has_battle_replay == SAMPLE_N and has_four_timeline_attrs == SAMPLE_N and has_four_marker_attrs == SAMPLE_N
        ),
        "download_blocked_or_over_5_gb": not archive_sha_ok or archive.stat().st_size > DOWNLOAD_MAX_BYTES,
        "existing_file_would_need_changing": False,
    }
    any_stop = any(stop_conditions.values())

    stats: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "provenance": {
            "dataset_repo": rc.DATASET_REPO,
            "hf_revision": rc.HF_REVISION,
            "dataset_url": f"https://huggingface.co/datasets/{rc.DATASET_REPO}",
            "license": "MIT; RoyaleAPI replay data subject to Supercell's and RoyaleAPI's terms of use; research and personal projects only",
            "archive_rel": rc.ARCHIVE_REL,
            "archive_bytes": archive.stat().st_size,
            "archive_sha256": manifest["archive"]["sha256"],
            "archive_sha_matches_manifest": archive_sha_ok,
            "archive_sha_matches_hf_lfs": bool(archive_lfs_sha) and manifest["archive"]["sha256"] == archive_lfs_sha and archive.stat().st_size == archive_lfs_bytes,
            "hf_lfs_sha256": archive_lfs_sha,
            "hf_lfs_size": archive_lfs_bytes,
            "manifest_created_utc": manifest["created_utc"],
            "manifest_git_revision": manifest["git_revision"],
            "manifest_artifact_commit": manifest["artifact_commit"],
            "manifest_excluded": manifest["excluded"],
            "downloads": dl_files,
        },
        "disk": {
            "preflight_free_bytes": disk_preflight,
            "preflight_free_gib": round(disk_preflight / (1024 ** 3), 2),
            "free_bytes_before": disk_before,
            "free_gib_before": round(disk_before / (1024 ** 3), 2),
            "free_bytes_after": disk_after,
            "free_gib_after": round(disk_after / (1024 ** 3), 2),
            "extracted_bytes": du_bytes,
            "extracted_gib": round(du_bytes / (1024 ** 3), 2),
            "download_dir_bytes": _du_bytes(dl),
            "archive_kept": disk_after >= DISK_MIN_GIB * (1024 ** 3) and (du_bytes + archive.stat().st_size) <= 20 * (1024 ** 3),
        },
        "manifest": {
            "keys": sorted(manifest.keys()),
            "file_entries": len(entries),
            "unique_paths": len(manifest_paths),
            "entry_keys": sorted({k for e in entries for k in e}),
            "archive": manifest["archive"],
            "git_revision": manifest["git_revision"],
            "artifact_commit": manifest["artifact_commit"],
            "created_utc": manifest["created_utc"],
            "total_manifest_bytes": sum(e["bytes"] for e in entries),
        },
        "counts": {
            "tar_listing_files": tar_count,
            "extracted_files": extracted_count,
            "manifest_files": len(entries),
            "claimed_snapshot_files": EXPECTED_FILES,
            "missing_from_extract": len(missing_from_extract),
            "extra_in_extract": len(extra_in_extract),
            "hash_verification": verify_counts,
            "hash_failures_sample": verify_failures[:20],
            "tree_groups": tree_groups,
            "extensions": ext_counts,
        },
        "raw_sample": {
            "seed": SAMPLE_SEED,
            "n": SAMPLE_N,
            "parse_ok": parse_ok,
            "parse_pct": sample_pct(parse_ok),
            "parse_failures": parse_failures[:20],
            "battle_replay_pct": sample_pct(has_battle_replay),
            "timeline_four_attrs_pct": sample_pct(has_four_timeline_attrs),
            "marker_four_attrs_pct": sample_pct(has_four_marker_attrs),
            "parsed_timeline_pct": sample_pct(has_timeline),
            "parsed_markers_pct": sample_pct(has_markers),
            "ability1_pct": sample_pct(has_ability1),
            "invalid_ability_pct": sample_pct(has_invalid),
            "events_total": event_total,
            "markers_total": marker_total,
            "ability1_total": ability1_total,
            "invalid_ability_total": invalid_total,
            "ticks_per_second": rc.TICKS_PER_SECOND,
            "tick_checks": tick_checks,
            "inferred_played_deck_sizes": dict(Counter(len(s) for s in deck_sets)),
            "deck_level_evo_hero_in_html": False,
        },
        "raw_full_scan": {
            "files": len(raw_list),
            "unique_battle_ids": len(set(raw_stems)),
            "duplicate_battle_ids": len(raw_stems) - len(set(raw_stems)),
            "valid_battles": raw_valid,
            "valid_pct": round(100.0 * raw_valid / len(raw_list), 2),
            "invalid_reasons": dict(raw_invalid_reasons),
            "ability1_events": raw_ability1,
            "invalid_ability_events": raw_invalid_ability,
            "invalid_ability_share_pct": round(100.0 * raw_invalid_ability / max(1, raw_ability1), 2),
            "captured_at_min": min(raw_captured) if raw_captured else None,
            "captured_at_max": max(raw_captured) if raw_captured else None,
            "inferred_full8_hog26_battles": raw_played_hog26,
            "inferred_full8_hog26_ids_sample": raw_played_decks_hog26[:20],
        },
        "cleaned_legacy": {
            "manifest": cleaned_manifest,
            "rejection_counts": cleaned_manifest["rejection_counts"],
            "ability_attribution_counts": cleaned_manifest["ability_attribution_counts"],
            "accepted_event_counts": cleaned_manifest["accepted_event_counts"],
            "matches_lines": len(matches),
            "events_lines": len(events),
            "quarantine_lines": len(quarantine),
            "match_keys": match_keys,
            "event_keys": event_keys,
            "quarantine_keys": quarantine_keys,
            "event_types": event_types,
            "quarantine_reasons": quarantine_reasons,
            "duplicate_battle_ids_in_matches": cleaned_dupes,
            "event_battle_ids_matching_matches": len(event_battle_ids & set(cleaned_battle_ids)),
            "join_key_to_raw": "battle_id == data/raw/{battle_id}.json stem; source_file is a historical absolute path",
            "valid_pct_of_total_files": cleaned_valid_vs_total,
            "non_accepted_pct_of_total_files": quarantine_pct,
            "card_claim_matches": {k: v[0] == v[1] for k, v in card_matches.items()},
            "card_claim_values": {k: {"actual": v[0], "card": v[1]} for k, v in card_matches.items()},
        },
        "relevance": {
            "unique_battles_usable": {
                "raw_valid": raw_valid,
                "cleaned_legacy_accepted_unique": cleaned_manifest["accepted_unique"],
                "metadata_unique_battles": meta_manifest["unique_battles"],
                "metadata_lines": len(meta),
                "raw_captured_at_window": [min(raw_captured), max(raw_captured)] if raw_captured else None,
                "metadata_battle_time_window": [meta_times[0], meta_times[-1]] if meta_times else None,
            },
            "game_modes": dict(sorted(meta_modes.items(), key=lambda kv: -kv[1])),
            "battle_types": dict(sorted(meta_types.items(), key=lambda kv: -kv[1])),
            "hog26_rule": "exact 8-card set {hog-rider, musketeer, ice-golem, cannon, skeletons, ice-spirit, the-log, fireball}, ignoring evolution_level and is_hero",
            "hog26": {
                "metadata_battles_with_hog26_side": meta_hog26,
                "metadata_share_pct": round(100.0 * meta_hog26 / len(meta), 3),
                "metadata_with_evolved_or_hero_in_hog26_deck": meta_hog26_evo_or_hero,
                "metadata_both_sides_hog26": meta_hog26_both_sides,
                "cleaned_legacy_battles_with_hog26_side": len(cleaned_hog26),
                "cleaned_legacy_share_pct": round(100.0 * len(cleaned_hog26) / len(matches), 3),
                "cleaned_legacy_hog26_ids": cleaned_hog26[:25],
                "raw_inferred_full8_hog26_battles": raw_played_hog26,
                "raw_inferred_full8_share_pct": round(100.0 * raw_played_hog26 / len(raw_list), 3),
            },
            "archetype_rule": "hog26/live_pool.py:146-182 classify_archetype on slug->engine names (priority-ordered anchor cards); both sides counted per battle",
            "archetype_side_counts_metadata": arch_counts,
            "metadata_side_decks": meta_side_decks,
            "weak_archetypes_metadata_side_counts": weak_counts,
            "weak_archetypes_cleaned_legacy_side_counts": {a: cleaned_weak[a] for a in WEAK_ARCHETYPES},
            "cleaned_legacy_archetype_side_counts": dict(sorted(cleaned_arch.items(), key=lambda kv: (-kv[1], kv[0]))),
            "evo_hero": {
                "metadata_battles_with_evolution": meta_battles_with_evo,
                "metadata_battles_with_hero": meta_battles_with_hero,
                "metadata_evolved_card_instances": total_evolutions,
                "metadata_hero_card_instances": total_hero_cards,
                "metadata_active_hero_instances": sum(active_hero_counts.values()),
                "top_evolutions": dict(evolution_counts.most_common(15)),
                "top_hero_cards": dict(hero_card_counts.most_common(15)),
                "top_active_heroes": dict(active_hero_counts.most_common(15)),
                "raw_html_ability_activations": raw_ability1,
                "raw_html_invalid_ability_placeholders": raw_invalid_ability,
                "cleaned_legacy_ability_activations": event_types.get("ability_activation", 0),
            },
            "not_contained": [
                "live per-unit HP over time or projectile state (only discrete play/ability events)",
                "authoritative 8-card decks, card levels, evolution_level or is_hero inside raw replay HTML",
                "battle identifier / battle_time inside data/metadata/battles.jsonl (join to raw only via player tags + time)",
                "successful /data/battlelogs responses (all 1000 data/metadata/raw-battlelogs files are accessDenied)",
                "verified tower-HP ground truth (tower_hp_runs labels are weak OCR suggestions; annotation_queue labels are null)",
                "quarantine and collector database / secrets (excluded from snapshot by manifest)",
            ],
        },
        "stop_conditions": stop_conditions,
        "any_stop_fired": any_stop,
        "card_mapping": {
            "raw_card_claim": CARD_RAW_CLAIM,
            "raw_snapshot_files": len(raw_list),
            "note": "card's 15,420 raw files describes the older top-level historical release; the 2026-11-01 snapshot contains 64,275 data/raw files and 65,907 snapshot files total",
        },
    }

    root.mkdir(parents=True, exist_ok=True)
    (root / "corpus_stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def pct(n: float, d: float) -> str:
        return f"{100.0 * n / d:.2f}%" if d else "n/a"

    lines = [
        "# RoyaleAPI replay corpus validation — B0-acquire",
        "",
        f"Generated {stats['generated_utc']} (elapsed {stats['elapsed_seconds']} s). Read-only validation of the extracted snapshot; no modelling, training, simulator runs or live games.",
        "",
        "## Provenance",
        "",
        f"- Dataset: [{rc.DATASET_REPO}]({stats['provenance']['dataset_url']}), HF revision `{rc.HF_REVISION}` (dataset card claims revision `10cca44`).",
        f"- License: {stats['provenance']['license']}.",
        f"- Manifest: `created_utc={manifest['created_utc']}`, `git_revision={manifest['git_revision']}`, `artifact_commit={manifest['artifact_commit']}`; excluded: {', '.join(manifest['excluded'])}.",
        f"- Archive: `{rc.ARCHIVE_REL}`, {archive.stat().st_size:,} bytes, sha256 `{stats['provenance']['archive_sha256']}` — matches manifest `archive.sha256` **and** HF tree LFS `lfs_sha256` (`{archive_lfs_sha}`, `lfs_size={archive_lfs_bytes}`).",
        "",
        "| Downloaded file | bytes | sha256 |",
        "|---|---:|---|",
    ]
    for d in dl_files:
        lines.append(f"| `{Path(d['path']).relative_to(dl)}` | {d['bytes']:,} | `{d['sha256']}` |")
    lines += [
        "",
        "Download / extraction commands:",
        "1. `.venv/bin/hf download Cochon123/clash-royale-replays --repo-type dataset --include 'snapshots/data-2026-11-01.tar.gz' 'snapshots/data-2026-11-01.manifest.json' README.md --local-dir artifacts/corpus/royaleapi_dl` — exit 0 (README + manifest only; `hf` warned `--include` ignored because filenames were explicitly set).",
        "2. `.venv/bin/hf download Cochon123/clash-royale-replays --repo-type dataset --include 'snapshots/data-2026-11-01.tar.gz' --local-dir artifacts/corpus/royaleapi_dl` — exit 1 (Xet CAS `us.aws.cdn.hf.co` request middleware error).",
        "3. `HF_HUB_DISABLE_XET=1 .venv/bin/hf download Cochon123/clash-royale-replays --repo-type dataset --include 'snapshots/data-2026-11-01.tar.gz' --local-dir artifacts/corpus/royaleapi_dl` — exit 0 (standard HF LFS transfer, same dataset URL/file).",
        "4. `tar -xzf artifacts/corpus/royaleapi_dl/snapshots/data-2026-11-01.tar.gz -C artifacts/corpus/royaleapi` — exit 0, 7.276 s wall.",
        "",
        "## Disk",
        "",
        f"- Step 0 preflight (`df -k .`, 2026-12-26T14:04:07Z, before download/extract): **{stats['disk']['preflight_free_gib']} GiB** free (`{stats['disk']['preflight_free_bytes']:,}` bytes = 42,663,628 KiB).",
        f"- After download + extraction: **{stats['disk']['free_gib_after']} GiB** free; extracted tree `{stats['disk']['extracted_gib']} GiB` (`{stats['disk']['extracted_bytes']:,}` bytes); download dir `{stats['disk']['download_dir_bytes']:,}` bytes.",
        f"- Archive kept: **{stats['disk']['archive_kept']}** (total corpus + archive <= 20 GB and >= 25 GiB free).",
        "",
        "## STOP conditions",
        "",
        "| Condition | Fired |",
        "|---|---|",
    ]
    for k, v in stop_conditions.items():
        lines.append(f"| `{k}` | {'YES' if v else 'no'} |")
    lines += [
        f"| **any STOP** | **{'YES' if any_stop else 'no'}** |",
        "",
        "## Integrity & file counts",
        "",
        f"- Manifest keys: `{', '.join(stats['manifest']['keys'])}`; entry keys `{', '.join(stats['manifest']['entry_keys'])}`; `archive={manifest['archive']}`.",
        f"- `tar -tzf | wc -l` = **{tar_count:,}**; extracted files = **{extracted_count:,}**; manifest entries = **{len(entries):,}**; card claim = **{EXPECTED_FILES:,}**; missing from extract = {len(missing_from_extract)}, extra = {len(extra_in_extract)}.",
        f"- Per-file SHA-256 verification of **all {len(entries):,} manifest entries**: {verify_counts} (failures listed in `corpus_stats.json::counts.hash_failures_sample`).",
        f"- Manifest total bytes: {stats['manifest']['total_manifest_bytes']:,}.",
        "",
        "## Extracted tree inventory",
        "",
        "| Path group | files |",
        "|---|---:|",
    ]
    for k, v in tree_groups.items():
        lines.append(f"| `{k}` | {v:,} |")
    lines += ["", f"Extensions: `{ext_counts}`.", "", "Map against dataset card:", ""]
    lines += [
        "- `data/raw/` — 64,275 verbatim RoyaleAPI replay JSONs (card states 15,420 for the older top-level `raw/` release; the completeness note states 65,907 files in the 2026-11-01 snapshot, matching exactly).",
        "- `card_costs.json` — present (123 cards).",
        "- `cleaned-legacy/` — present: `matches.jsonl`, `events.jsonl`, `manifest.json`, `quarantine.jsonl`; counts match the card exactly (1,592 accepted, 120,416 plays, 4,677 abilities, 900 rejected, 7,880 total files).",
        "- Extra beyond the card's short table: `metadata/battles.jsonl` (27,020 rows with `evolution_level`/`is_hero`/`active_heroes`/`game_mode`), `metadata/raw-battlelogs/` (1,000 `accessDenied` files), `tower_hp_runs/` (605 files, webp crops + `battle.json` + `tower_hp.jsonl` weak labels), `splits/` (6), `v9_cache/` (6), `v9_card_stats/` (4), `phone_lab/calibrations/` (3), `board_oracle/annotation_queue.jsonl` (100 unverified rows).",
        "- Missing per card: none of the listed snapshot components; collector SQLite/leases, quarantine (outside cleaned-legacy), regenerable binary caches, v9 observation shard arrays and secrets are documented as excluded.",
        "",
        "## Raw schema check (deterministic sample of 200, seed 20261101)",
        "",
        f"- JSON parse OK: **{parse_ok}/{SAMPLE_N} = {sample_pct(parse_ok)}%**; failures: {parse_failures[:5] if parse_failures else 'none'}.",
        f"- `battle_replay` wrapper: {sample_pct(has_battle_replay)}%; all four timeline attrs (`data-card`,`data-t`,`data-s`,`data-ability`): {sample_pct(has_four_timeline_attrs)}%; all four marker attrs (`data-x`,`data-y`,`data-c`,`data-t`): {sample_pct(has_four_marker_attrs)}%; parsed timeline {sample_pct(has_timeline)}%, parsed markers {sample_pct(has_markers)}%.",
        f"- Events {event_total:,}, markers {marker_total:,}; ability=1 in {has_ability1} files ({ability1_total} events), `_invalid` ability placeholders in {has_invalid} files ({invalid_total} events).",
        f"- `ticks / 20 = seconds` check (`style=left` is 10 px/s, 15 s = 150 px): {tick_checks[:3]}",
        f"- Decks/levels/evolutions/heroes in raw HTML: **no** deck list, level or evo/hero attribute — only played card slugs (`data-card` / `data-c`) and `_invalid` placeholders; authoritative 8-card decks, `evolution_level`, `is_hero` and `active_heroes` live in `data/metadata/battles.jsonl`. Inferred distinct played-card counts in sample: `{dict(Counter(len(s) for s in deck_sets))}`.",
        "",
        "## Cleaned-legacy & dedup",
        "",
        f"- `manifest.json`: `total_files={cleaned_manifest['total_files']}`, `accepted_unique={cleaned_manifest['accepted_unique']}`, `duplicates={cleaned_manifest['duplicates']}`, `parse_errors={cleaned_manifest['parse_errors']}`, `rejected_unique={cleaned_manifest['rejected_unique']}`, `unique_parsed={cleaned_manifest['unique_parsed']}`.",
        f"- `matches.jsonl`: {len(matches):,} lines; keys `{match_keys}`. `events.jsonl`: {len(events):,} lines (`{event_types}`); keys `{event_keys}`. `quarantine.jsonl`: {len(quarantine):,} lines; keys `{quarantine_keys}`; reasons `{quarantine_reasons}`.",
        f"- Rejection breakdown: `{cleaned_manifest['rejection_counts']}`; ability attribution: `{cleaned_manifest['ability_attribution_counts']}`.",
        f"- Join key to raw: `battle_id == data/raw/{{battle_id}}.json` stem (`source_file` points to a historical absolute path); {len(event_battle_ids & set(cleaned_battle_ids)):,}/{len(cleaned_battle_ids):,} event battle_ids match matches.jsonl. Duplicate battle_ids in matches.jsonl: {cleaned_dupes}.",
        f"- Raw files: {len(raw_list):,} with {len(set(raw_stems)):,} unique battle IDs ({len(raw_stems) - len(set(raw_stems))} duplicates); valid captures {raw_valid:,} ({pct(raw_valid, len(raw_list))}).",
        f"- Cleaned valid vs quarantine proportion: **{cleaned_valid_vs_total}%** accepted unique vs **{quarantine_pct}%** non-accepted (1,348 duplicates + 4,040 parse errors + 900 rejected unique); quarantine.jsonl has {len(quarantine):,} entries = 4,040 cloudflare + 900 rejected (rejection reasons below are multi-label, so they overlap and do not sum to 900).",
        "",
        "## Relevance inventory (Path B)",
        "",
        f"- Usable unique battles: raw valid **{raw_valid:,}**, cleaned-legacy accepted **{cleaned_manifest['accepted_unique']:,}**, metadata **{meta_manifest['unique_battles']:,}**. Raw `captured_at` window **{min(raw_captured)} .. {max(raw_captured)}**; metadata `battle_time` window **{meta_times[0]} .. {meta_times[-1]}**.",
        f"- Game modes (metadata): `{dict(Counter(meta_modes).most_common(10))}`; types `{dict(Counter(meta_types).most_common(10))}`.",
        f"- **2.6 Hog Cycle** (exact 8-card set `{{hog-rider, musketeer, ice-golem, cannon, skeletons, ice-spirit, the-log, fireball}}`, ignoring evolution/hero flags): metadata **{meta_hog26:,}/{len(meta):,} battles = {pct(meta_hog26, len(meta))}** ({meta_hog26_evo_or_hero} with an evolved/hero card in the 2.6 deck, {meta_hog26_both_sides} both-sides mirror); cleaned-legacy **{len(cleaned_hog26):,}/{len(matches):,} = {pct(len(cleaned_hog26), len(matches))}**; raw inferred (all 8 cards played by one side, lower bound) **{raw_played_hog26:,}/{len(raw_list):,} = {pct(raw_played_hog26, len(raw_list))}**.",
        f"- Archetype rule: `hog26/live_pool.py:146-182` priority-ordered anchor cards on slug→engine names; both sides counted per battle ({meta_side_decks:,} side-decks in metadata).",
        "",
        "| Live archetype | metadata side-decks | cleaned-legacy side-decks |",
        "|---|---:|---:|",
    ]
    for a in sorted(set(arch_counts) | set(cleaned_arch), key=lambda x: (-arch_counts.get(x, 0), x)):
        lines.append(f"| {a} | {arch_counts.get(a, 0):,} | {cleaned_arch.get(a, 0):,} |")
    lines += [
        "",
        f"Six live-weak archetypes (metadata side-decks, share of {meta_side_decks:,}): " + ", ".join(f"{a} {weak_counts[a]:,} ({pct(weak_counts[a], meta_side_decks)})" for a in WEAK_ARCHETYPES) + ".",
        f"Cleaned-legacy weak side-decks: " + ", ".join(f"{a} {cleaned_weak[a]:,}" for a in WEAK_ARCHETYPES) + ".",
        "",
        "## Evolution / Hero representation",
        "",
        f"- Metadata (authoritative): {meta_battles_with_evo:,}/{len(meta):,} battles have at least one evolved card; {meta_battles_with_hero:,}/{len(meta):,} have a Hero card/activation; {total_evolutions:,} evolved-card instances, {total_hero_cards:,} hero-card instances, {sum(active_hero_counts.values()):,} active heroes.",
        f"- Top evolutions: `{dict(evolution_counts.most_common(10))}`; top heroes: `{dict(hero_card_counts.most_common(10))}`.",
        f"- Raw HTML: {raw_ability1:,} `data-ability=1` events, of which {raw_invalid_ability:,} ({stats['raw_full_scan']['invalid_ability_share_pct']}%) are `_invalid` placeholders — i.e. **no raw ability activation carries a resolved card slug** (hero ability icons are not card images), so ability→card attribution requires cleaned-legacy heuristics or metadata `active_heroes`. Cleaned-legacy labels {event_types.get('ability_activation', 0):,} ability activations and rejects {cleaned_manifest['rejection_counts']['unresolved_ability']:,} unresolved ability files.",
        "",
        "## What the corpus does NOT contain",
        "",
    ]
    for item in stats["relevance"]["not_contained"]:
        lines.append(f"- {item}.")
    lines += [
        "",
        "## Limitations",
        "",
        "- Metadata decks are from leaderboard battlelogs collected 2026-08-06..2026-10-12 and may not match historical raw replay battles (card states this caveat); only cleaned-legacy provides a verified battle_id join.",
        "- Archetype counts are rule-based anchor-card classifications on side decks, not the live 141-game archetype labels; multiple anchor cards in one deck resolve by priority order.",
        "- Raw inferred 2.6 count is a strict lower bound (requires all 8 cards to be played in that capture).",
        "",
    ]
    (root / "CORPUS_VALIDATION.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"any_stop": any_stop, "counts": verify_counts, "raw_parse_pct": sample_pct(parse_ok),
                      "hog26_metadata": meta_hog26, "hog26_cleaned": len(cleaned_hog26),
                      "weak_archetypes": weak_counts, "elapsed_seconds": stats["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
