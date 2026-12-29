#!/usr/bin/env python3
"""Build Pool v2: combined arm1 + r3 live-loss calibration pool (CPU/data only).

Extends ``artifacts/path_a/r5_calibration/build_live_loss_pool.py`` without
modifying it or any existing pool file.

Sources:
  * arm1: ``artifacts/matches/r5_live_arm1_b1..b15`` (150 games: 76W-73L-1D -> 73 losses)
  * r3:   ``hog26.live_pool.LIVE_SESSIONS`` (141 games: 66W-75L -> 75 losses;
          reconciled against ``artifacts/Everlight_OT_task22_r1/diagnosis/loss_review_by_archetype.md``)

Design:
  * Deduplicate combined losses by game id (reports pre/post counts and duplicates).
  * Decode opponent 8-card deck, Evo/Hero forms, and min opponent princess tower
    HP (``tower_hp[1:]``) via ``msgspec.msgpack`` + base64 frame rows.
    - When ``index.jsonl`` contains ``player_decks`` / ``forms_seen`` (arm1),
      use them exactly as in ``build_live_loss_pool.py``.
    - When absent (r3), decode deck from ``players[opp].deck`` and Evo/Hero
      forms from opponent unit names (``_EV1`` / ``Evo`` / ``Hero``) in frame rows.
  * Weight never-reached-``<1000`` losses 2x relative to reached-``<1000`` losses
    (``ranked`` = 1 copy for reached, 2 copies for never-reached).
  * Downsample ``ranked`` (231 entries) to 150 pairs deterministically via
    ``hog26.live_pool.largest_remainder`` stratified on ``(source, reached_lt1000)``,
    guaranteeing exact 2x weighting, balanced arm1/r3 representation, zero
    timestamp bias, and full coverage of all never-reached losses.
  * Emit 300 exact paired-seat specs (150 pairs x seats 0 and 1) on consecutive
    seeds ``60000..60299`` (asserted disjoint from reserved seed ranges).

Writes ONLY under ``artifacts/path_a/r5_calibration/agent_opening/``:
  * ``pool_v2_live_losses.json``
  * ``pool_v2_summary.json``
"""
from __future__ import annotations

import base64
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import msgspec

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from hog26.live_pool import (  # noqa: E402
    EXPECTED_ARCHETYPE_COUNTS,
    EXPECTED_ARCHETYPE_WINS,
    LIVE_SESSIONS,
    MATCHES_ROOT,
    assert_seed_range_disjoint,
    classify_archetype,
    largest_remainder,
)

OUT = ROOT / "artifacts" / "path_a" / "r5_calibration" / "agent_opening"
OPP_CKPT = ROOT / "artifacts" / "path_a" / "red_uc_bc" / "Everlight_red_uc_bc.pt"
SEED_BASE = 60000
N_SEEDS = 300
N_PAIRS = N_SEEDS // 2
REACH_HP = 1000.0
UNDECODED_SENTINEL = 1e9


def norm_form(name: str, cards: list[str]) -> str | None:
    """Strip _EV1 / Evo markers and map to base card name if present in deck.

    Verbatim copy of ``build_live_loss_pool.py::norm_form``.
    """
    clean = name.replace("_EV1", "").replace("Evo", "")
    for c in cards:
        if clean == c or clean.startswith(c) or c.startswith(clean):
            return c
    return None


def _opp_player(frame: dict[str, Any], opp_seat: int) -> dict[str, Any] | None:
    players = frame.get("players") or []
    if opp_seat < len(players) and players[opp_seat].get("team") in (None, opp_seat):
        return players[opp_seat]
    for pl in players:
        if isinstance(pl, dict) and pl.get("team") == opp_seat:
            return pl
    return players[opp_seat] if 0 <= opp_seat < len(players) else None


def scan_match_frames(
    match_path: Path,
    opp_seat: int,
    extract_forms: bool = False,
) -> dict[str, Any]:
    """Single-pass decode of msgpack/base64 frame rows for HP, deck, and forms."""
    min_hp = UNDECODED_SENTINEL
    deck: list[str] | None = None
    raw_evolved: set[str] = set()
    raw_heroes: set[str] = set()
    n_frames = 0
    errors = 0

    if not match_path.is_file():
        return {
            "min_hp": min_hp,
            "deck": None,
            "raw_evolved": [],
            "raw_heroes": [],
            "frames": 0,
            "errors": 1,
            "missing": True,
        }

    with match_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                errors += 1
                continue
            if row.get("kind") != "frame":
                continue
            raw = row.get("msgpack_b64")
            if not isinstance(raw, str):
                continue
            try:
                fr = msgspec.msgpack.decode(base64.b64decode(raw))
            except Exception:
                errors += 1
                continue
            if not isinstance(fr, dict):
                continue
            n_frames += 1

            opp = _opp_player(fr, opp_seat)
            if opp is not None:
                if deck is None and opp.get("deck"):
                    deck = [str(c).strip() for c in opp["deck"] if str(c).strip()]
                for hp in (opp.get("tower_hp") or [])[1:]:
                    val = float(hp)
                    if val < min_hp:
                        min_hp = val

            if extract_forms:
                for u in fr.get("units") or []:
                    if not isinstance(u, dict) or u.get("team") != opp_seat:
                        continue
                    nm = str(u.get("name") or "")
                    if not nm:
                        continue
                    if "_EV1" in nm or "Evo" in nm:
                        raw_evolved.add(nm)
                    if "Hero" in nm:
                        raw_heroes.add(nm)

    return {
        "min_hp": min_hp,
        "deck": deck,
        "raw_evolved": sorted(raw_evolved),
        "raw_heroes": sorted(raw_heroes),
        "frames": n_frames,
        "errors": errors,
        "missing": False,
    }


def load_corpus_losses(
    source_name: str,
    sessions: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load all index rows for ``sessions``, returning loss records and stats."""
    losses: list[dict[str, Any]] = []
    outcomes: Counter[str] = Counter()
    all_arch_counts: Counter[str] = Counter()
    all_arch_wins: Counter[str] = Counter()
    total_games = 0
    decode_errors = 0
    missing_files = 0
    bad_decks = 0
    unmapped_ev: set[str] = set()
    unmapped_hr: set[str] = set()
    forms_from_index = 0
    forms_from_frames = 0

    for sess in sessions:
        sdir = MATCHES_ROOT / sess
        idx_path = sdir / "index.jsonl"
        if not idx_path.is_file():
            missing_files += 1
            print(f"[pool_v2] ERROR: missing index.jsonl in {sdir}", file=sys.stderr)
            continue

        with idx_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    decode_errors += 1
                    continue

                total_games += 1
                outcome = str(r.get("outcome") or "unknown")
                outcomes[outcome] += 1

                opp_seat = 1 - int(r["our_team"])
                opp_key = str(opp_seat)
                rel = r.get("file")
                mp = (sdir / rel) if rel else None

                idx_decks = r.get("player_decks") or {}
                idx_deck = idx_decks.get(opp_key) or idx_decks.get(opp_seat)
                idx_forms = (r.get("forms_seen") or {}).get(opp_key)

                is_loss = outcome == "loss"
                need_frame_forms = is_loss and not isinstance(idx_forms, dict)

                # For non-loss r3 games, decode only deck (for full archetype reconciliation).
                if is_loss or idx_deck is None:
                    if mp is None:
                        missing_files += 1
                        decode_errors += 1
                        continue
                    fr = scan_match_frames(mp, opp_seat, extract_forms=need_frame_forms)
                    decode_errors += fr["errors"]
                    if fr["missing"]:
                        missing_files += 1
                else:
                    fr = None

                deck = list(idx_deck) if idx_deck else (fr["deck"] if fr else None)
                if not deck or len(deck) != 8:
                    bad_decks += 1
                    raise ValueError(f"{source_name}/{sess}/{r.get('id')}: invalid opp deck {deck}")

                arch = classify_archetype(deck)
                all_arch_counts[arch] += 1
                if outcome == "win":
                    all_arch_wins[arch] += 1

                if not is_loss:
                    continue

                assert fr is not None
                if isinstance(idx_forms, dict):
                    raw_ev = list(idx_forms.get("evolved") or [])
                    raw_hr = list(idx_forms.get("heroes") or [])
                    forms_from_index += 1
                else:
                    raw_ev = fr["raw_evolved"]
                    raw_hr = fr["raw_heroes"]
                    forms_from_frames += 1

                evolved: set[str] = set()
                for nm in raw_ev:
                    mapped = norm_form(nm, deck)
                    if mapped:
                        evolved.add(mapped)
                    else:
                        unmapped_ev.add(nm)

                heroes: set[str] = set()
                for nm in raw_hr:
                    mapped = norm_form(nm, deck)
                    if mapped:
                        heroes.add(mapped)
                    else:
                        unmapped_hr.add(nm)

                min_hp = fr["min_hp"]
                losses.append({
                    "source": source_name,
                    "session": sess,
                    "id": str(r["id"]),
                    "file": str(rel),
                    "deck": deck,
                    "evolved": sorted(evolved),
                    "heroes": sorted(heroes),
                    "archetype": arch,
                    "reached_lt1000": min_hp < REACH_HP,
                    "min_hp": round(min_hp, 2) if min_hp < 1e8 else min_hp,
                    "ticks": int(r.get("ticks") or 0),
                    "forms_source": "index" if isinstance(idx_forms, dict) else "frames",
                })

    undecoded_hp = sum(1 for x in losses if x["min_hp"] >= 1e8)
    reached = sum(1 for x in losses if x["reached_lt1000"])
    stats = {
        "sessions": len(sessions),
        "total_games": total_games,
        "outcomes": dict(sorted(outcomes.items())),
        "losses": len(losses),
        "reached_lt1000": reached,
        "never_reached_lt1000": len(losses) - reached,
        "reached_pct": round(100.0 * reached / max(len(losses), 1), 2),
        "undecoded_hp": undecoded_hp,
        "decode_errors": decode_errors,
        "missing_files": missing_files,
        "bad_decks": bad_decks,
        "forms_from_index": forms_from_index,
        "forms_from_frames": forms_from_frames,
        "unmapped_evolved_names": sorted(unmapped_ev),
        "unmapped_hero_names": sorted(unmapped_hr),
        "all_games_archetypes": dict(sorted(all_arch_counts.items())),
        "all_games_archetype_wins": dict(sorted(all_arch_wins.items())),
        "loss_archetypes": dict(sorted(Counter(x["archetype"] for x in losses).items())),
    }
    return losses, stats


def _hash_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_weighted_pairs(
    losses: list[dict[str, Any]],
    n_pairs: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build ``n_pairs`` deterministic loss selections with 2x weight on never-<1000.

    Each loss has weight 1 if ``reached_lt1000`` else 2 (producing ``ranked``).
    Because ``len(ranked) > n_pairs`` when combining arm1 + r3, we apportion
    ``n_pairs`` using ``hog26.live_pool.largest_remainder`` stratified on
    ``(source, reached_lt1000)``, ordered deterministically by ``sha256(id)`` so
    there is zero timestamp/batch ordering bias. Within each stratum, items are
    cycled round-robin so all never-reached losses appear at least once.
    """
    ranked: list[dict[str, Any]] = []
    for x in losses:
        ranked.append(x)
        if not x["reached_lt1000"]:
            ranked.append(x)

    strata: dict[tuple[str, bool], list[dict[str, Any]]] = {}
    for x in losses:
        key = (x["source"], bool(x["reached_lt1000"]))
        strata.setdefault(key, []).append(x)

    strata_weights = {
        k: len(v) * (1 if k[1] else 2)
        for k, v in sorted(strata.items())
    }
    strata_quota = largest_remainder(strata_weights, n_pairs)

    selected: list[dict[str, Any]] = []
    for k in sorted(strata_quota):
        items = sorted(strata[k], key=lambda x: _hash_key(x["id"]))
        q = int(strata_quota[k])
        for j in range(q):
            selected.append({
                **items[j % len(items)],
                "copy_idx": j // len(items),
            })

    if len(selected) != n_pairs:
        raise AssertionError(f"selected {len(selected)} pairs != {n_pairs}")

    # Deterministic interleave across sources/archetypes/time windows.
    selected.sort(key=lambda x: _hash_key(f"{x['id']}:{x['copy_idx']}"))

    reached_total = sum(1 for x in losses if x["reached_lt1000"])
    never_total = len(losses) - reached_total
    reached_sel = sum(1 for x in selected if x["reached_lt1000"])
    never_sel = len(selected) - reached_sel
    per_reached = reached_sel / reached_total if reached_total else 0.0
    per_never = never_sel / never_total if never_total else 0.0

    repeat_counts = Counter(x["id"] for x in selected)
    never_ids_covered = len({x["id"] for x in selected if not x["reached_lt1000"]})
    reached_ids_covered = len({x["id"] for x in selected if x["reached_lt1000"]})

    # Also compare archetype distribution against unstratified Hamilton(ranked -> n_pairs).
    raw_arch_weights = Counter(x["archetype"] for x in ranked)
    ideal_arch_quota = largest_remainder(raw_arch_weights, n_pairs)
    sel_arch_counts = Counter(x["archetype"] for x in selected)
    max_arch_diff = max(
        abs(sel_arch_counts.get(a, 0) - ideal_arch_quota.get(a, 0))
        for a in raw_arch_weights
    )

    sampling = {
        "method": "stratified_largest_remainder_by_source_and_reached_lt1000_sha256_order",
        "weight_rule": "reached_lt1000=1, never_reached_lt1000=2",
        "ranked_entries": len(ranked),
        "n_pairs": n_pairs,
        "strata_weights": {
            f"{src}|{'reached_lt1000' if r else 'never_lt1000'}": w
            for (src, r), w in strata_weights.items()
        },
        "strata_quotas": {
            f"{src}|{'reached_lt1000' if r else 'never_lt1000'}": q
            for (src, r), q in strata_quota.items()
        },
        "selected_by_source": dict(sorted(Counter(x["source"] for x in selected).items())),
        "selected_reached_lt1000_pairs": reached_sel,
        "selected_never_lt1000_pairs": never_sel,
        "pairs_per_reached_loss": round(per_reached, 4),
        "pairs_per_never_loss": round(per_never, 4),
        "effective_never_over_reached_weight_ratio": round(per_never / per_reached, 4)
        if per_reached else None,
        "unique_losses_covered": len(repeat_counts),
        "never_losses_covered": f"{never_ids_covered}/{never_total}",
        "reached_losses_covered": f"{reached_ids_covered}/{reached_total}",
        "repeat_histogram": dict(sorted(Counter(repeat_counts.values()).items())),
        "max_archetype_diff_vs_global_hamilton": max_arch_diff,
        "ideal_global_hamilton_archetypes": dict(sorted(ideal_arch_quota.items())),
    }
    return selected, sampling


def main() -> int:
    assert_seed_range_disjoint(SEED_BASE, N_SEEDS)
    OUT.mkdir(parents=True, exist_ok=True)

    arm1_sessions = [f"r5_live_arm1_b{i}" for i in range(1, 16)]
    r3_sessions = list(LIVE_SESSIONS)

    arm1_losses, arm1_stats = load_corpus_losses("arm1", arm1_sessions)
    r3_losses, r3_stats = load_corpus_losses("r3", r3_sessions)

    # Hard reconciliation checks against recorded corpora & loss_review_by_archetype.md.
    if arm1_stats["total_games"] != 150 or arm1_stats["losses"] != 73:
        raise ValueError(f"arm1 count mismatch: {arm1_stats}")
    if r3_stats["total_games"] != 141 or r3_stats["losses"] != 75:
        raise ValueError(f"r3 count mismatch: {r3_stats}")
    if r3_stats["all_games_archetypes"] != dict(sorted(EXPECTED_ARCHETYPE_COUNTS.items())):
        raise ValueError("r3 archetype counts != loss_review_by_archetype.md")
    r3_wins_filled = {
        a: r3_stats["all_games_archetype_wins"].get(a, 0)
        for a in EXPECTED_ARCHETYPE_WINS
    }
    if r3_wins_filled != EXPECTED_ARCHETYPE_WINS:
        raise ValueError("r3 archetype wins != loss_review_by_archetype.md")

    total_errors = arm1_stats["decode_errors"] + r3_stats["decode_errors"]
    total_missing = arm1_stats["missing_files"] + r3_stats["missing_files"]
    total_undecoded = arm1_stats["undecoded_hp"] + r3_stats["undecoded_hp"]
    if total_errors or total_missing or total_undecoded:
        raise ValueError(
            f"data quality errors: decode={total_errors}, "
            f"missing={total_missing}, undecoded_hp={total_undecoded}"
        )

    # De-duplicate by game id (deterministic order: arm1 first, then r3).
    combined_raw = arm1_losses + r3_losses
    seen_ids: dict[str, dict[str, Any]] = {}
    duplicates: list[dict[str, str]] = []
    unique_losses: list[dict[str, Any]] = []
    for rec in combined_raw:
        gid = rec["id"]
        if gid in seen_ids:
            duplicates.append({
                "id": gid,
                "kept_source": seen_ids[gid]["source"],
                "kept_session": seen_ids[gid]["session"],
                "dropped_source": rec["source"],
                "dropped_session": rec["session"],
            })
            continue
        seen_ids[gid] = rec
        unique_losses.append(rec)

    selected_pairs, sampling = build_weighted_pairs(unique_losses, N_PAIRS)

    specs: list[dict[str, Any]] = []
    for k, x in enumerate(selected_pairs):
        for seat in (0, 1):
            specs.append({
                "seed": SEED_BASE + 2 * k + seat,
                "seat": seat,
                "opp_style": "red_uc_bc_080",
                "opp_ckpt": str(OPP_CKPT),
                "opp_label": "red_uc_bc@0.80",
                "opp_gate": 0.8,
                "opp_archetype": x["archetype"],
                "deck": x["deck"],
                "evolved": x["evolved"],
                "heroes": x["heroes"],
                "decision_ms": 500,
                "source_loss_id": x["id"],
                "source_reached_lt1000": x["reached_lt1000"],
                "source_corpus": x["source"],
                "source_session": x["session"],
            })

    # Post-build invariant checks.
    assert len(specs) == N_SEEDS
    assert [s["seed"] for s in specs] == list(range(SEED_BASE, SEED_BASE + N_SEEDS))
    seat_counts = Counter(s["seat"] for s in specs)
    assert seat_counts == {0: N_PAIRS, 1: N_PAIRS}, f"imbalanced seats: {seat_counts}"
    for k in range(N_PAIRS):
        a, b = specs[2 * k], specs[2 * k + 1]
        assert (a["seat"], b["seat"]) == (0, 1)
        assert b["seed"] == a["seed"] + 1
        for field in ("deck", "evolved", "heroes", "opp_archetype", "source_loss_id", "source_reached_lt1000"):
            assert a[field] == b[field], f"pair {k} mismatch on {field}"
        assert len(a["deck"]) == 8
        assert set(a["evolved"]).issubset(set(a["deck"]))
        assert set(a["heroes"]).issubset(set(a["deck"]))

    pool_path = OUT / "pool_v2_live_losses.json"
    summary_path = OUT / "pool_v2_summary.json"
    pool_bytes = (json.dumps(specs, indent=2) + "\n").encode("utf-8")
    pool_path.write_bytes(pool_bytes)
    pool_sha = hashlib.sha256(pool_bytes).hexdigest()

    combined_reached = sum(1 for x in unique_losses if x["reached_lt1000"])
    combined_never = len(unique_losses) - combined_reached
    expected_r3_losses = {
        a: EXPECTED_ARCHETYPE_COUNTS[a] - EXPECTED_ARCHETYPE_WINS[a]
        for a in sorted(EXPECTED_ARCHETYPE_COUNTS)
    }

    summary: dict[str, Any] = {
        "pool_file": str(pool_path),
        "pool_sha256": pool_sha,
        "schema_compatible_with": [
            "hog26/live_pool.py (seed_range disjoint check, classify_archetype, largest_remainder)",
            "hog26/live_pool_eval.py (--pool spec loader keys & consecutive seeds)",
        ],
        "sources": {
            "arm1": {k: v for k, v in arm1_stats.items() if k not in ("all_games_archetypes", "all_games_archetype_wins")},
            "r3": {k: v for k, v in r3_stats.items() if k not in ("all_games_archetypes", "all_games_archetype_wins")},
        },
        "r3_reconciliation": {
            "matches_loss_review_all_games_archetype_counts": True,
            "matches_loss_review_all_games_archetype_wins": True,
            "matches_loss_review_loss_archetype_counts": r3_stats["loss_archetypes"] == expected_r3_losses,
            "matches_loss_review_reached_lt1000_losses": r3_stats["reached_lt1000"] == 37,
            "matches_loss_review_never_lt1000_losses": r3_stats["never_reached_lt1000"] == 38,
            "expected_r3_loss_archetypes": expected_r3_losses,
        },
        "dedup": {
            "pre_dedup_losses": len(combined_raw),
            "post_dedup_losses": len(unique_losses),
            "duplicates_removed": len(duplicates),
            "duplicates": duplicates,
        },
        "combined_unique": {
            "losses": len(unique_losses),
            "reached_lt1000": combined_reached,
            "never_reached_lt1000": combined_never,
            "reached_pct": round(100.0 * combined_reached / max(len(unique_losses), 1), 2),
            "unique_decks": len({tuple(sorted(x["deck"])) for x in unique_losses}),
            "archetypes": dict(sorted(Counter(x["archetype"] for x in unique_losses).items())),
        },
        "sampling": sampling,
        "pool_output": {
            "specs": len(specs),
            "pairs": N_PAIRS,
            "seats": {str(k): int(v) for k, v in sorted(seat_counts.items())},
            "seed_range": [SEED_BASE, SEED_BASE + N_SEEDS - 1],
            "opp_ckpt": str(OPP_CKPT),
            "opp_gate": 0.8,
            "opp_style": "red_uc_bc_080",
            "decode_errors": total_errors,
            "missing_files": total_missing,
            "undecoded_hp": total_undecoded,
            "archetypes_pairs": dict(sorted(Counter(s["opp_archetype"] for s in specs[::2]).items())),
            "archetypes_specs": dict(sorted(Counter(s["opp_archetype"] for s in specs).items())),
            "evolved_len_dist_pairs": dict(sorted(Counter(len(s["evolved"]) for s in specs[::2]).items())),
            "heroes_len_dist_pairs": dict(sorted(Counter(len(s["heroes"]) for s in specs[::2]).items())),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Clean stdout verification summary.
    print(f"[pool_v2] arm1: games={arm1_stats['total_games']} outcomes={arm1_stats['outcomes']} "
          f"losses={arm1_stats['losses']} reached<1000={arm1_stats['reached_lt1000']} "
          f"never<1000={arm1_stats['never_reached_lt1000']} errors={arm1_stats['decode_errors']}")
    print(f"[pool_v2] r3:   games={r3_stats['total_games']} outcomes={r3_stats['outcomes']} "
          f"losses={r3_stats['losses']} reached<1000={r3_stats['reached_lt1000']} "
          f"never<1000={r3_stats['never_reached_lt1000']} errors={r3_stats['decode_errors']} "
          f"reconciled_loss_review={all(v is True for k, v in summary['r3_reconciliation'].items() if isinstance(v, bool))}")
    print(f"[pool_v2] dedup: pre={len(combined_raw)} post={len(unique_losses)} "
          f"removed={len(duplicates)} duplicates={duplicates}")
    print(f"[pool_v2] combined unique: losses={len(unique_losses)} "
          f"reached<1000={combined_reached} ({summary['combined_unique']['reached_pct']}%) "
          f"never<1000={combined_never} unique_decks={summary['combined_unique']['unique_decks']}")
    print(f"[pool_v2] 2x weighting: ranked={sampling['ranked_entries']} -> n_pairs={N_PAIRS} "
          f"reached_pairs={sampling['selected_reached_lt1000_pairs']} "
          f"never_pairs={sampling['selected_never_lt1000_pairs']} "
          f"eff_ratio={sampling['effective_never_over_reached_weight_ratio']}x "
          f"unique_covered={sampling['unique_losses_covered']}/{len(unique_losses)} "
          f"never_covered={sampling['never_losses_covered']} "
          f"reached_covered={sampling['reached_losses_covered']}")
    print(f"[pool_v2] strata_quotas={sampling['strata_quotas']} "
          f"selected_by_source={sampling['selected_by_source']}")
    print(f"[pool_v2] seats={dict(sorted(seat_counts.items()))} "
          f"seeds={SEED_BASE}..{SEED_BASE + N_SEEDS - 1} specs={len(specs)} "
          f"errors={total_errors} missing={total_missing} undecoded_hp={total_undecoded}")
    print("[pool_v2] Archetype distribution (unique losses -> pairs -> specs | global_hamilton_ideal):")
    arch_order = sorted(
        summary["combined_unique"]["archetypes"],
        key=lambda a: (-summary["pool_output"]["archetypes_pairs"].get(a, 0), a),
    )
    for a in arch_order:
        ul = summary["combined_unique"]["archetypes"].get(a, 0)
        ap = summary["pool_output"]["archetypes_pairs"].get(a, 0)
        asp = summary["pool_output"]["archetypes_specs"].get(a, 0)
        ideal = sampling["ideal_global_hamilton_archetypes"].get(a, 0)
        print(f"  {a:22s}: losses={ul:2d}  pairs={ap:2d}  specs={asp:2d}  (ideal={ideal:2d})")
    print(f"[pool_v2] wrote {pool_path} (sha256={pool_sha})")
    print(f"[pool_v2] wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
