"""Task 15 Step 3: Read-only Hog Cycle replay diff (upd_008 losses vs stageC3 wins).

ZERO simulator games. Read-only on all checkpoints and match recordings.

Usage:
    .venv/bin/python -m hog26.diag_hog_cycle_diff
"""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from hog26.diag_matchup_profile import classify_archetype
from hog26.diag_transfer_l4 import (
    DEFAULT_BEST_L2_SESSIONS,
    DEFAULT_STAGE_C3_SESSIONS,
    _decode_frame_msgpack,
    _infer_our_team,
    _load_index_map,
    _player_by_team,
)
from hog26.firstlight_bridge import HOG_DECK_NAMES

ROOT = Path(__file__).resolve().parent.parent
MATCHES_ROOT = ROOT / "artifacts" / "matches"
OUT_PATH = ROOT / "artifacts" / "hog_cycle_diff" / "report.json"

UPD008_DIR = "stageF2_upd008_live40"
STAGEC3_DIRS = ("stageC3_upd12_live15", "stageC3_upd12_confirm20", "stageC3_live20")
ALL_OLD_DIRS = tuple(DEFAULT_STAGE_C3_SESSIONS + ("stageC3_live20",) + DEFAULT_BEST_L2_SESSIONS)


def _tower_hp_sum(pl: dict[str, Any]) -> int:
    return sum(max(0, int(v or 0)) for v in (pl.get("tower_hp") or []))


def _our_side(y: int, team: int) -> bool:
    return (y < 16000) if team == 0 else (y > 16000)


def _dist_to_own_king(x: int, y: int, team: int) -> float:
    kx, ky = (9000, 3000) if team == 0 else (9000, 29000)
    return math.hypot(x - kx, y - ky)


def _analyze_match(session: str, mf: Path, meta: dict[str, Any]) -> dict[str, Any] | None:
    mid = mf.stem
    outcome = str(meta.get("outcome") or "unknown")
    if outcome not in ("win", "loss"):
        return None
    our_team: int | None = int(meta["our_team"]) if meta.get("our_team") is not None else None
    crowns = list(meta.get("crowns") or [0, 0])
    final_ticks = int(meta.get("ticks", 0) or 0)

    frames: list[dict[str, Any]] = []
    plays: list[dict[str, Any]] = []
    results: dict[int, dict[str, Any]] = {}
    with mf.open("r", encoding="utf-8") as fh:
        for line in fh:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            k = obj.get("kind")
            if k == "frame":
                fr = _decode_frame_msgpack(obj.get("msgpack_b64", ""))
                if fr:
                    frames.append(fr)
                    if our_team is None and fr.get("players"):
                        our_team = _infer_our_team(fr["players"])
            elif k == "play":
                plays.append(obj)
            elif k == "play_result":
                results[int(obj.get("id", -1))] = obj

    if not frames:
        return None
    team = our_team or 0
    opp_team = 1 - team
    opp_deck = list(_player_by_team(frames[0].get("players") or [], opp_team).get("deck") or [])
    if not opp_deck or classify_archetype(opp_deck) != "Hog Cycle":
        return None

    ok_plays = [p for p in plays if results.get(int(p.get("id", -1)), {}).get("ok")]

    def _nearest_frame(t: int) -> dict[str, Any]:
        return min(frames, key=lambda f: abs(int(f.get("tick", 0)) - t))

    # 1. Elixir & HP swing timeline
    el_vals: list[float] = []
    prev_diff: int | None = None
    swings: list[dict[str, Any]] = []
    for fr in frames:
        t = int(fr.get("tick", 0))
        if t < 120:
            continue
        pls = fr.get("players") or []
        me_p = _player_by_team(pls, team)
        opp_p = _player_by_team(pls, opp_team)
        el_vals.append(float(me_p.get("elixir_milli", 0)) / 1000.0)
        hp_diff = _tower_hp_sum(me_p) - _tower_hp_sum(opp_p)
        if prev_diff is not None:
            delta = hp_diff - prev_diff
            if abs(delta) >= 400:
                swings.append({"tick": t, "sec": round(t * 0.05, 1), "hp_diff_delta": delta, "hp_diff_after": hp_diff})
        prev_diff = hp_diff

    final_me = _tower_hp_sum(_player_by_team(frames[-1].get("players") or [], team))
    final_opp = _tower_hp_sum(_player_by_team(frames[-1].get("players") or [], opp_team))

    # 2. Card counts
    card_counts = Counter(str(p.get("card") or "") for p in ok_plays)

    # 3. Placement & tempo patterns
    cannon_no_hog = 0
    cannon_total = 0
    hog_down_el = 0
    hog_unsupported = 0
    hog_total = 0
    musk_back = 0
    musk_river_center = 0
    musk_total = 0
    fb_chip = 0
    fb_def = 0
    log_chip = 0
    log_def = 0

    for p in ok_plays:
        t = int(p.get("tick", 0))
        card = str(p.get("card") or "")
        px, py = int(p.get("x", 0)), int(p.get("y", 0))
        fr = _nearest_frame(t)
        pls = fr.get("players") or []
        me_p = _player_by_team(pls, team)
        opp_p = _player_by_team(pls, opp_team)
        me_el = float(me_p.get("elixir_milli", 0)) / 1000.0
        opp_el = float(opp_p.get("elixir_milli", 0)) / 1000.0
        units = fr.get("units") or []

        if card == "Cannon":
            cannon_total += 1
            enemy_hog_alive = any(
                int(u.get("team", -1)) == opp_team and "HogRider" in str(u.get("name", ""))
                for u in units
            )
            if not enemy_hog_alive:
                cannon_no_hog += 1
        elif card == "HogRider":
            hog_total += 1
            if me_el + 1.0 < opp_el:
                hog_down_el += 1
            supported = any(
                abs(int(q.get("tick", 0)) - t) <= 60 and str(q.get("card")) in ("IceGolemite", "IceSpirits", "Skeletons", "Log", "Fireball")
                for q in ok_plays if q is not p
            )
            if not supported:
                hog_unsupported += 1
        elif card == "Musketeer":
            musk_total += 1
            if _dist_to_own_king(px, py, team) <= 5500:
                musk_back += 1
            elif abs(py - 16000) <= 6000:
                musk_river_center += 1
        elif card == "Fireball":
            if _our_side(py, team):
                fb_def += 1
            else:
                fb_chip += 1
        elif card == "Log":
            if _our_side(py, team):
                log_def += 1
            else:
                log_chip += 1

    # Top 3 turning points (largest negative swings first, else largest |delta|).
    swings_sorted = sorted(swings, key=lambda x: (x["hp_diff_delta"], -abs(x["hp_diff_delta"])))[:3]

    return {
        "session": session,
        "match_id": mid,
        "outcome": outcome,
        "opp_deck": sorted(opp_deck),
        "duration_s": round(final_ticks * 0.05, 1),
        "crowns_for": int(crowns[team]) if len(crowns) > team else 0,
        "crowns_against": int(crowns[1 - team]) if len(crowns) > 1 - team else 0,
        "final_hp_diff": final_me - final_opp,
        "avg_el": round(statistics.mean(el_vals), 3) if el_vals else 0.0,
        "lt3_el_frac": round(sum(1 for v in el_vals if v < 3.0) / max(1, len(el_vals)), 4),
        "card_counts": {c: int(card_counts.get(c, 0)) for c in HOG_DECK_NAMES},
        "patterns": {
            "cannon_total": cannon_total,
            "cannon_no_hog": cannon_no_hog,
            "hog_total": hog_total,
            "hog_down_el": hog_down_el,
            "hog_unsupported": hog_unsupported,
            "musk_total": musk_total,
            "musk_back": musk_back,
            "musk_river_center": musk_river_center,
            "fb_def": fb_def,
            "fb_chip": fb_chip,
            "log_def": log_def,
            "log_chip": log_chip,
        },
        "top_3_turning_points": swings_sorted,
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "mean_duration_s": round(statistics.mean(r["duration_s"] for r in rows), 1),
        "mean_crowns_for": round(statistics.mean(r["crowns_for"] for r in rows), 2),
        "mean_crowns_against": round(statistics.mean(r["crowns_against"] for r in rows), 2),
        "mean_final_hp_diff": round(statistics.mean(r["final_hp_diff"] for r in rows), 1),
        "mean_avg_el": round(statistics.mean(r["avg_el"] for r in rows), 3),
        "mean_lt3_el_frac": round(statistics.mean(r["lt3_el_frac"] for r in rows), 4),
        "mean_card_counts": {c: round(statistics.mean(r["card_counts"][c] for r in rows), 2) for c in HOG_DECK_NAMES},
        "mean_patterns": {k: round(statistics.mean(r["patterns"][k] for r in rows), 2) for k in rows[0]["patterns"]},
    }


def main() -> int:
    def _scan_dirs(dirs: tuple[str, ...]) -> list[dict[str, Any]]:
        out = []
        for s in dirs:
            sdir = MATCHES_ROOT / s
            if not sdir.exists():
                continue
            idx = _load_index_map(sdir)
            for mf in sorted((sdir / "matches").glob("*.jsonl")):
                if mf.name.endswith(".partial.jsonl"):
                    continue
                row = _analyze_match(s, mf, idx.get(mf.stem, {}))
                if row is not None:
                    out.append(row)
        return out

    u08_all = _scan_dirs((UPD008_DIR,))
    u08_losses = [r for r in u08_all if r["outcome"] == "loss"]

    c3_strict_all = _scan_dirs(STAGEC3_DIRS)
    c3_strict_wins = [r for r in c3_strict_all if r["outcome"] == "win"]

    pool_all = _scan_dirs(ALL_OLD_DIRS)
    pool_wins = [r for r in pool_all if r["outcome"] == "win"]

    report = {
        "upd008_hog_cycle_losses": u08_losses,
        "upd008_losses_summary": _aggregate(u08_losses),
        "stageC3_strict_wins_summary": _aggregate(c3_strict_wins),
        "stageC3_pool_8wins_summary": _aggregate(pool_wins),
        "stageC3_strict_win_ids": [r["match_id"] for r in c3_strict_wins],
        "stageC3_pool_win_ids": [r["match_id"] for r in pool_wins],
        "verdict": {
            "hog_cycle_regression_real": "inconclusive_n3",
            "note": "Only n=3 upd_008 Hog Cycle games (90% CI for 0/3 is [0%, 47.4%]); overlaps stageC3's 61.5% (8/13) broadly, so compare replay patterns qualitatively before retraining.",
            "recommended_training_base": "stageC3_upd012",
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {OUT_PATH} (u08_losses={len(u08_losses)}, c3_strict_wins={len(c3_strict_wins)}, pool_wins={len(pool_wins)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
