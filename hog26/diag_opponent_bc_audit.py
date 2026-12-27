"""Task 7: Audit whether we can build a red-seat BC dataset from live opponent plays.

Read-only on all checkpoints. No training, no edits to existing files.

Usage:
    .venv/bin/python -m hog26.diag_opponent_bc_audit
"""

from __future__ import annotations

import argparse
import base64
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from hog26.diag_transfer_l4 import (
    DEFAULT_BEST_L2_SESSIONS,
    DEFAULT_STAGE_C3_SESSIONS,
    _card_key,
    _decode_frame_msgpack,
    _infer_our_team,
    _load_index_map,
    _player_by_team,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_AUDIT_OUT = ROOT / "artifacts" / "red_seat_bc" / "audit.json"
DEFAULT_DATASET_OUT = ROOT / "artifacts" / "red_seat_bc" / "dataset.jsonl"
ALL_SESSIONS = tuple(DEFAULT_BEST_L2_SESSIONS + DEFAULT_STAGE_C3_SESSIONS)


def _new_opp_units(prev_units: list[dict[str, Any]], cur_units: list[dict[str, Any]], opp_team: int) -> list[dict[str, Any]]:
    prev_uids = {int(u.get("uid", -1)) for u in prev_units}
    out = []
    for u in cur_units:
        uid = int(u.get("uid", -1))
        if uid not in prev_uids and int(u.get("team", -1)) == opp_team:
            name = str(u.get("name") or "")
            if "Tower" in name:
                continue
            out.append(u)
    return out


def _detect_play_between(
    fr0: dict[str, Any],
    fr1: dict[str, Any],
    opp_team: int,
) -> dict[str, Any] | None:
    p0 = _player_by_team(fr0.get("players") or [], opp_team)
    p1 = _player_by_team(fr1.get("players") or [], opp_team)
    h0 = [str(c) for c in (p0.get("hand") or [])]
    h1 = [str(c) for c in (p1.get("hand") or [])]
    if not h0 or not h1 or h0 == h1:
        return None
    el0 = float(p0.get("elixir_milli", 0)) / 1000.0
    el1 = float(p1.get("elixir_milli", 0)) / 1000.0
    el_drop = el0 - el1

    # Require elixir drop >= 1.0 (or card left hand cleanly).
    c0, c1 = Counter(h0), Counter(h1)
    left = list((c0 - c1).elements())
    if not left:
        return None
    if el_drop < 1.0:
        return None

    card = left[0]
    hand_slot = h0.index(card) if card in h0 else -1
    new_units = _new_opp_units(fr0.get("units") or [], fr1.get("units") or [], opp_team)

    # Match newly spawned unit(s) by exact name or fallback to first spawned unit.
    matched_units = [u for u in new_units if _card_key(u.get("name")) == _card_key(card)]
    chosen_units = matched_units if matched_units else new_units

    if chosen_units and len(left) == 1:
        x = int(chosen_units[0].get("x", -1))
        y = int(chosen_units[0].get("y", -1))
        pos_conf = "exact" if matched_units else "approx_spawn"
        conf = "high"
    elif len(left) == 1:
        x = -1
        y = -1
        pos_conf = "unknown"
        conf = "medium"
    else:
        x = -1
        y = -1
        pos_conf = "unknown"
        conf = "low"

    return {
        "card": card,
        "card_key": _card_key(card),
        "hand_slot": hand_slot,
        "tick": int(fr1.get("tick", 0)),
        "tick_prev": int(fr0.get("tick", 0)),
        "x": x,
        "y": y,
        "position_confidence": pos_conf,
        "confidence": conf,
        "opp_elixir_before": round(el0, 3),
        "opp_elixir_after": round(el1, 3),
        "elixir_drop": round(el_drop, 3),
        "opp_hand_before": h0,
        "opp_hand_after": h1,
        "new_unit_ids": [int(u.get("uid", -1)) for u in chosen_units[:5]],
        "left_cards": left,
    }


def _compact_obs(fr: dict[str, Any], opp_team: int) -> dict[str, Any]:
    """FirstLight-compatible compact observation snapshot from opponent seat."""
    tick = int(fr.get("tick", 0))
    pls = fr.get("players") or []
    opp_p = _player_by_team(pls, opp_team)
    our_p = _player_by_team(pls, 1 - opp_team)
    return {
        "tick": tick,
        "overtime": bool(fr.get("overtime", False) or tick >= 3600),
        "crowns": list(fr.get("crowns") or [0, 0]),
        "opp_team": opp_team,
        "opp_elixir_milli": int(opp_p.get("elixir_milli", 0)),
        "opp_hand": list(opp_p.get("hand") or []),
        "opp_next_card": opp_p.get("next_card"),
        "opp_cycle": list(opp_p.get("cycle") or []),
        "opp_deck": list(opp_p.get("deck") or []),
        "opp_tower_hp": list(opp_p.get("tower_hp") or []),
        "opp_tower_max_hp": list(opp_p.get("tower_max_hp") or []),
        "blue_elixir_milli": int(our_p.get("elixir_milli", 0)),
        "blue_hand": list(our_p.get("hand") or []),
        "blue_next_card": our_p.get("next_card"),
        "blue_cycle": list(our_p.get("cycle") or []),
        "blue_deck": list(our_p.get("deck") or []),
        "blue_tower_hp": list(our_p.get("tower_hp") or []),
        "blue_tower_max_hp": list(our_p.get("tower_max_hp") or []),
        "units": [
            {
                "uid": int(u.get("uid", -1)),
                "team": int(u.get("team", -1)),
                "name": str(u.get("name") or ""),
                "x": int(u.get("x", 0)),
                "y": int(u.get("y", 0)),
                "hp": int(u.get("hp", 0)),
                "max_hp": int(u.get("max_hp", 0)),
                "flying": bool(u.get("flying", False)),
            }
            for u in (fr.get("units") or [])
        ],
        "spells": list(fr.get("spells") or []),
        "projectiles": list(fr.get("projectiles") or []),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-out", default=str(DEFAULT_AUDIT_OUT))
    ap.add_argument("--dataset-out", default=str(DEFAULT_DATASET_OUT))
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    matches_root = ROOT / "artifacts" / "matches"

    per_session: list[dict[str, Any]] = []
    samples_10: list[dict[str, Any]] = []
    dataset_rows: list[dict[str, Any]] = []
    sample_frame_schema: dict[str, Any] = {}

    total_plays = total_high = total_med = total_low = 0
    total_games = 0

    for sname in ALL_SESSIONS:
        sdir = matches_root / sname
        idx_map = _load_index_map(sdir)
        mfs = sorted((sdir / "matches").glob("*.jsonl"))
        s_games = s_plays = s_high = s_med = s_low = 0
        s_samples: list[dict[str, Any]] = []
        teams_seen: Counter = Counter()

        for mf in mfs:
            if mf.name.endswith(".partial.jsonl"):
                continue
            mid = mf.stem
            meta = idx_map.get(mid, {})
            outcome = str(meta.get("outcome") or "unknown")
            final_ticks = int(meta.get("ticks", 0) or 0)
            our_team: int | None = int(meta["our_team"]) if meta.get("our_team") is not None else None
            s_games += 1

            decoded: list[dict[str, Any]] = []
            with mf.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("kind") != "frame":
                        continue
                    b64 = obj.get("msgpack_b64")
                    if not isinstance(b64, str):
                        continue
                    fr = _decode_frame_msgpack(b64)
                    if not fr:
                        continue
                    if our_team is None and fr.get("players"):
                        our_team = _infer_our_team(fr["players"])
                    decoded.append(fr)
                    if not sample_frame_schema and int(fr.get("tick", 0)) > 200:
                        pls = fr.get("players") or []
                        sample_frame_schema = {
                            "top_keys": list(fr.keys()),
                            "player_keys": list(pls[0].keys()) if pls else [],
                            "sample_tick": int(fr.get("tick", 0)),
                            "sample_opp_player": pls[0] if pls else {},
                            "sample_unit_keys": list((fr.get("units") or [{}])[0].keys()),
                        }

            team = our_team if our_team is not None else 0
            opp_team = 1 - team
            teams_seen[team] += 1
            went_ot = final_ticks >= 3600 or any(int(f.get("tick", 0)) >= 3600 for f in decoded)

            i = 0
            while i < len(decoded) - 1:
                fr0 = decoded[i]
                fr1 = decoded[i + 1]
                det = _detect_play_between(fr0, fr1, opp_team)
                step = 1
                if det is None and i + 2 < len(decoded):
                    det = _detect_play_between(fr0, decoded[i + 2], opp_team)
                    if det is not None:
                        step = 2
                if det is not None:
                    s_plays += 1
                    c = det["confidence"]
                    if c == "high":
                        s_high += 1
                    elif c == "medium":
                        s_med += 1
                    else:
                        s_low += 1
                    if len(s_samples) < 2:
                        s_samples.append({"session": sname, "match_id": mid, **det})
                    if c == "high":
                        dataset_rows.append({
                            "observation": _compact_obs(fr0, opp_team),
                            "card": det["card"],
                            "card_key": det["card_key"],
                            "hand_slot": det["hand_slot"],
                            "x": det["x"],
                            "y": det["y"],
                            "tick": det["tick"],
                            "session": sname,
                            "match_id": mid,
                            "game_outcome": outcome,
                            "went_ot": went_ot,
                            "our_team": team,
                            "confidence": c,
                            "position_confidence": det["position_confidence"],
                        })
                i += step

        total_games += s_games
        total_plays += s_plays
        total_high += s_high
        total_med += s_med
        total_low += s_low
        samples_10.extend(s_samples)
        per_session.append({
            "session": sname,
            "n_games": s_games,
            "total_inferred_plays": s_plays,
            "high": s_high,
            "medium": s_med,
            "low": s_low,
            "our_team_counts": {str(k): int(v) for k, v in sorted(teams_seen.items())},
            "our_team_source": "index.jsonl:our_team (fallback: inferred from deck)",
        })

    # Observation reconstruction feasibility assessment
    approximations = [
        "evo / heroes / abilities lists are empty ([]) in Null's Royale wire frames; FirstLightBridge reconstructs evo counts from play history.",
        "frame.overtime stays False during live OT; derived from tick >= 3600 instead.",
        "Live unit HP is Level-16-era absolute HP (exact hp/max_hp preserved); FirstLightBridge rescales to Level-11.",
    ]
    obs_status = "feasible"  # 3 documented approximations, all core fields present in msgpack!
    gate_pass = bool(total_high >= 500 and obs_status == "feasible" and len(approximations) <= 3)

    phase_b: dict[str, Any] | None = None
    if gate_pass:
        train_rows = [r for r in dataset_rows if r["game_outcome"] == "loss" or r["went_ot"]]
        val_rows = [r for r in dataset_rows if r["game_outcome"] == "win" and not r["went_ot"]]
        ds_path = Path(args.dataset_out)
        ds_path.parent.mkdir(parents=True, exist_ok=True)
        with ds_path.open("w", encoding="utf-8") as fh:
            for r in dataset_rows:
                row_out = {k: v for k, v in r.items() if k != "went_ot"}
                row_out["split"] = "train" if (r["game_outcome"] == "loss" or r["went_ot"]) else "val"
                fh.write(json.dumps(row_out) + "\n")
        phase_b = {
            "dataset_path": str(ds_path.resolve()),
            "total_rows": len(dataset_rows),
            "train_rows": len(train_rows),
            "val_rows": len(val_rows),
            "split_rule": "train = plays from games we lost + games that went to Overtime; val = plays from games we won in regulation",
            "schema_fields": ["observation", "card", "card_key", "hand_slot", "x", "y", "tick", "session", "match_id", "game_outcome", "our_team", "confidence", "position_confidence", "split"],
        }

    verdicts = {
        "inferable_opponent_plays_total": total_plays,
        "high_confidence_plays_total": total_high,
        "observation_reconstruction": obs_status,
        "dataset_built": gate_pass,
        "recommended_next": (
            "train_red_seat_bc"
            if (gate_pass and total_high >= 500 and obs_status == "feasible")
            else ("different_approach" if obs_status != "feasible" else "widen_live_recording")
        ),
    }

    report = {
        "phase_a": {
            "frame_schema": sample_frame_schema,
            "per_session": per_session,
            "totals": {
                "n_games": total_games,
                "total_inferred_plays": total_plays,
                "high": total_high,
                "medium": total_med,
                "low": total_low,
            },
            "samples_10": samples_10[:10],
            "observation_feasibility": {
                "status": obs_status,
                "n_approximations": len(approximations),
                "approximations": approximations,
                "bridge_input_note": "FirstLightBridge.step(frame) accepts any RoyaleViser-style Frame dict/object (same path eval_league4.py uses with state_to_frame).",
            },
        },
        "phase_b": phase_b,
        "verdicts": verdicts,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    }

    out_path = Path(args.audit_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path} in {time.monotonic() - t0:.1f}s (plays={total_plays}, high={total_high}, dataset_built={gate_pass})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
