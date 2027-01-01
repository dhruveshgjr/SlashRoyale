"""Stage C1: Build unified in-distribution Live-Win Blue BC dataset.

Scans all recorded live match directories from our strong Hog 2.6 bots:
  - stageC3_live20, stageC3_live40, stageC3_upd12_confirm20, stageC3_upd12_live15
  - stageF2_upd008_live40, stageF_upd012_live40
  - blue_league_r2_canary10, blue_league_r2_live40

Keeps ONLY winning Blue matches with healthy elixir discipline:
  - avg_el >= 5.0 AND under_3_el_rate <= 0.20

Each row uses the exact compact observation dict expected by
`hog26.train_red_seat_bc._obs_dict_to_frame` / `_tensorize_dataset`
(where `opp_team` is set to the acting Blue team so the observation is built
strictly from Blue's perspective).

Outputs:
  - artifacts/live_blue_bc/dataset.jsonl
  - artifacts/live_blue_bc/stats.json
"""

from __future__ import annotations

import base64
import json
from collections import Counter
from pathlib import Path
from typing import Any

import msgspec

from hog26.diag_matchup_profile import classify_archetype

ROOT = Path(__file__).resolve().parent.parent
MATCHES_ROOT = ROOT / "artifacts" / "matches"
OUT_DIR = ROOT / "artifacts" / "live_blue_bc"

SESSION_DIRS = (
    "stageC3_live20",
    "stageC3_live40",
    "stageC3_upd12_confirm20",
    "stageC3_upd12_live15",
    "stageF2_upd008_live40",
    "stageF_upd012_live40",
    "blue_league_r2_canary10",
    "blue_league_r2_live40",
)


def _compact_obs(frame: dict[str, Any], act_team: int) -> dict[str, Any]:
    players = frame.get("players") or []
    me = players[act_team]
    them = players[1 - act_team]
    units_out = []
    for u in frame.get("units") or []:
        if not isinstance(u, dict):
            continue
        units_out.append({
            "uid": int(u.get("uid", -1)),
            "team": int(u.get("team", -1)),
            "name": str(u.get("name") or ""),
            "x": int(u.get("x", 0)),
            "y": int(u.get("y", 0)),
            "hp": int(u.get("hp", 0)),
            "max_hp": int(u.get("max_hp", 0)),
            "flying": bool(u.get("flying", False)),
        })
    return {
        "tick": int(frame.get("tick", 0)),
        "overtime": bool(frame.get("overtime", False)),
        "crowns": list(frame.get("crowns") or [0, 0]),
        "opp_team": int(act_team),
        "opp_elixir_milli": int(me.get("elixir_milli", 0)),
        "opp_hand": [str(c) for c in (me.get("hand") or [])],
        "opp_next_card": me.get("next_card"),
        "opp_cycle": [str(c) for c in (me.get("cycle") or [])],
        "opp_deck": [str(c) for c in (me.get("deck") or [])],
        "opp_tower_hp": list(me.get("tower_hp") or [4824, 3052, 3052]),
        "opp_tower_max_hp": list(me.get("tower_max_hp") or [4824, 3052, 3052]),
        "blue_elixir_milli": int(them.get("elixir_milli", 0)),
        "blue_hand": [str(c) for c in (them.get("hand") or [])],
        "blue_next_card": them.get("next_card"),
        "blue_cycle": [str(c) for c in (them.get("cycle") or [])],
        "blue_deck": [str(c) for c in (them.get("deck") or [])],
        "blue_tower_hp": list(them.get("tower_hp") or [4824, 3052, 3052]),
        "blue_tower_max_hp": list(them.get("tower_max_hp") or [4824, 3052, 3052]),
        "units": units_out,
    }


def _nearest_frame(frames_by_tick: dict[int, dict[str, Any]], sorted_ticks: list[int], tick: int, max_delta: int = 25) -> dict[str, Any] | None:
    if tick in frames_by_tick:
        return frames_by_tick[tick]
    import bisect
    pos = bisect.bisect_left(sorted_ticks, tick)
    best_t = None
    best_d = max_delta + 1
    for j in (pos - 1, pos):
        if 0 <= j < len(sorted_ticks):
            d = abs(sorted_ticks[j] - tick)
            if d < best_d:
                best_d = d
                best_t = sorted_ticks[j]
    return frames_by_tick[best_t] if best_t is not None else None


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_jsonl = OUT_DIR / "dataset.jsonl"
    out_stats = OUT_DIR / "stats.json"

    stats_sessions: dict[str, dict[str, int]] = {}
    arch_counts: Counter = Counter()
    card_counts: Counter = Counter()
    seen_match_keys: set[tuple[str, str]] = set()
    total_matches = 0
    kept_matches = 0
    filtered_elixir = 0
    filtered_loss = 0
    total_rows = 0

    with out_jsonl.open("w", encoding="utf-8") as out_fh:
        for sess in SESSION_DIRS:
            sdir = MATCHES_ROOT / sess
            mdir = sdir / "matches"
            if not mdir.exists():
                continue
            sc = Counter()
            idx_rows: dict[str, dict[str, Any]] = {}
            idx_p = sdir / "index.jsonl"
            if idx_p.exists():
                for line in idx_p.read_text().splitlines():
                    if line.strip():
                        rr = json.loads(line)
                        mid = rr.get("match_id") or rr.get("id")
                        if mid:
                            idx_rows[str(mid)] = rr

            for mp in sorted(mdir.glob("*.jsonl")):
                key = (sess, mp.stem)
                if key in seen_match_keys:
                    continue
                seen_match_keys.add(key)
                total_matches += 1
                sc["scanned"] += 1

                frames_by_tick: dict[int, dict[str, Any]] = {}
                plays: dict[int, dict[str, Any]] = {}
                ok_ids: set[int] = set()
                our_team: int | None = None
                last_d: dict[str, Any] | None = None

                for line in mp.read_text().splitlines():
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    k = r.get("kind")
                    if k == "frame" and r.get("msgpack_b64"):
                        d = msgspec.msgpack.decode(base64.b64decode(r["msgpack_b64"]))
                        t = int(d.get("tick", r.get("tick", 0)))
                        frames_by_tick[t] = d
                        last_d = d
                    elif k == "play":
                        pid = r.get("id")
                        if pid is not None:
                            plays[int(pid)] = r
                        if our_team is None:
                            ctx_p = (r.get("context") or {}).get("players") or []
                            for pp in ctx_p:
                                dk = set(pp.get("deck") or [])
                                if {"HogRider", "Musketeer", "Cannon", "Fireball"}.issubset(dk):
                                    our_team = int(pp["team"])
                                    break
                    elif k == "play_result":
                        if r.get("ok") and r.get("id") is not None:
                            ok_ids.add(int(r["id"]))

                if not frames_by_tick or not plays:
                    sc["empty"] += 1
                    continue
                meta = idx_rows.get(mp.stem, {})
                if our_team is None and meta.get("our_team") is not None:
                    our_team = int(meta["our_team"])
                if our_team is None:
                    our_team = 0

                w = meta.get("winner") if meta.get("winner") is not None else (last_d.get("winner") if last_d else None)
                won = (w == "us") or (w == our_team)
                if not won:
                    filtered_loss += 1
                    sc["not_win"] += 1
                    continue

                # Elixir discipline filter.
                el_sum = 0.0
                el_ticks = 0
                lt3 = 0
                for t, d in frames_by_tick.items():
                    if t < 120:
                        continue
                    pl = d.get("players") or []
                    if len(pl) > our_team:
                        el = float(pl[our_team].get("elixir_milli", 0)) / 1000.0
                        el_sum += el
                        el_ticks += 1
                        if el < 3.0:
                            lt3 += 1
                avg_el = el_sum / max(1, el_ticks)
                lt3_rate = lt3 / max(1, el_ticks)
                if avg_el < 5.0 or lt3_rate > 0.20:
                    filtered_elixir += 1
                    sc["filtered_elixir"] += 1
                    continue

                kept_matches += 1
                sc["kept_matches"] += 1
                sorted_ticks = sorted(frames_by_tick.keys())

                opp_deck = []
                for t in sorted_ticks:
                    pl = frames_by_tick[t].get("players") or []
                    if len(pl) > (1 - our_team) and pl[1 - our_team].get("deck"):
                        opp_deck = [str(c) for c in pl[1 - our_team]["deck"]]
                        break
                arch = classify_archetype(opp_deck)

                for pid, pr in sorted(plays.items()):
                    if pid not in ok_ids:
                        continue
                    slot = int(pr.get("hand_slot", -1))
                    rx, ry = int(pr.get("x", -1)), int(pr.get("y", -1))
                    tick = int(pr.get("tick", -1))
                    if slot < 0 or slot > 3 or rx < 0 or ry < 0 or tick < 0:
                        continue
                    fr = _nearest_frame(frames_by_tick, sorted_ticks, tick, max_delta=25)
                    if fr is None or len(fr.get("players") or []) != 2:
                        continue
                    row = {
                        "session": sess,
                        "match_id": mp.stem,
                        "archetype": arch,
                        "card": str(pr.get("card") or ""),
                        "hand_slot": slot,
                        "x": rx,
                        "y": ry,
                        "tick": tick,
                        "avg_el": round(avg_el, 3),
                        "observation": _compact_obs(fr, our_team),
                    }
                    out_fh.write(json.dumps(row) + "\n")
                    total_rows += 1
                    sc["plays"] += 1
                    arch_counts[arch] += 1
                    card_counts[row["card"]] += 1

            stats_sessions[sess] = dict(sc)
            print(f"  {sess:26s}: {dict(sc)}", flush=True)

    summary = {
        "total_matches_scanned": total_matches,
        "kept_winning_healthy_matches": kept_matches,
        "filtered_not_win": filtered_loss,
        "filtered_elixir_panic": filtered_elixir,
        "total_plays": total_rows,
        "by_session": stats_sessions,
        "by_archetype_plays": dict(arch_counts.most_common()),
        "by_card_plays": dict(card_counts.most_common()),
        "dataset_path": str(out_jsonl),
    }
    out_stats.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {total_rows} plays from {kept_matches}/{total_matches} matches -> {out_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
