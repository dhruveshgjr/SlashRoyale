"""Task 1: Per-decision Sim<->Live transfer diagnostic for FirstLight checkpoints.

Measurement only. No training, no checkpoint modification, no edits to
play_live.py / eval_league4.py / league4_sim.py.

Usage:
    # 1-game dry run (verify schemas, elixir bounds, card keys)
    .venv/bin/python -m hog26.diag_transfer_l4 --max-games 1 --dry-run

    # Full 32-game diagnostic (16 boss decks x 2 seats, seeds 12000+)
    .venv/bin/python -m hog26.diag_transfer_l4 --max-games 32 --workers 4
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import contextlib
import io
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import msgspec

from hog26.eval_league4 import V80_CKPT, _enc_action, build_suite
from hog26.firstlight_bridge import FirstLightBridge
from hog26.fl_tournament import state_to_frame
from hog26.league4_sim import (
    DEFAULT_CLIENT,
    DEFAULT_COMMAND_DELAY_TICKS,
    HOG26_HERO_IG,
    LEAGUE4_BOSS_DECKS,
    DeckSpec,
    make_league4_env,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT = ROOT / "artifacts" / "Everlight_stageC3_tight" / "upd_012.pt"
DEFAULT_OUT = ROOT / "artifacts" / "diag_transfer_l4" / "report.json"

# Discovered live sessions (artifacts/matches/bestL2_b050_clean20/ does not exist).
DEFAULT_BEST_L2_SESSIONS = ("raw_clean_10", "raw_clean_30", "bias_ab_050_10")
DEFAULT_STAGE_C3_SESSIONS = ("stageC3_upd12_live15", "stageC3_upd12_confirm20")

ELIXIR_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("[0,3)", 0.0, 3.0),
    ("[3,5)", 3.0, 5.0),
    ("[5,7)", 5.0, 7.0),
    ("[7,10]", 7.0, 10.001),
)

_POOL: dict[tuple[str, float, float, int], tuple[FirstLightBridge, FirstLightBridge]] = {}


def _get_pair(ckpt: str, gate_bias: float, opp_bias: float, seat: int) -> tuple[FirstLightBridge, FirstLightBridge]:
    key = (ckpt, float(gate_bias), float(opp_bias), int(seat))
    if key not in _POOL:
        me = FirstLightBridge(
            ckpt, team=seat, gate_bias=float(gate_bias),
            anti_leak_ticks=40, bridge_defense_ticks=0, counter_efficiency=False,
        )
        opp = FirstLightBridge(
            V80_CKPT, team=1 - seat, gate_bias=float(opp_bias),
            anti_leak_ticks=40, bridge_defense_ticks=0, counter_efficiency=False,
        )
        _POOL[key] = (me, opp)
    return _POOL[key]


def _card_key(name: str | None) -> str:
    return str(name or "").strip().lower()


def _bucket_name(elixir: float) -> str:
    el = float(elixir)
    for label, lo, hi in ELIXIR_BUCKETS:
        if lo <= el < hi:
            return label
    if el >= 10.0:
        return "[7,10]"
    return "[0,3)"


def _infer_our_team(players: list[dict[str, Any]]) -> int:
    for p in players:
        deck = set(p.get("deck") or [])
        if {"HogRider", "Musketeer", "IceGolemite"}.issubset(deck):
            return int(p.get("team", 0))
    return 0


def _load_index_map(session_dir: Path) -> dict[str, dict[str, Any]]:
    idx_path = session_dir / "index.jsonl"
    out: dict[str, dict[str, Any]] = {}
    if not idx_path.exists():
        return out
    with idx_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            mid = str(obj.get("id") or "")
            if mid:
                out[mid] = obj
    return out


def _decode_frame_msgpack(b64: str) -> dict[str, Any] | None:
    try:
        raw = base64.b64decode(b64)
        obj = msgspec.msgpack.decode(raw)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _player_by_team(players: list[dict[str, Any]], team: int) -> dict[str, Any]:
    for p in players:
        if int(p.get("team", -1)) == team:
            return p
    return players[team] if 0 <= team < len(players) else {}


def load_live_session(
    session_name: str,
    matches_root: Path,
    warnings: list[str],
    *,
    include_wait_frames: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    session_dir = matches_root / session_name
    if not session_dir.exists():
        warnings.append(f"Missing session directory: {session_dir}")
        return {"session": session_name, "source": "missing", "n_decisions": 0, "n_acts": 0, "n_matches": 0}, []

    dec_path = session_dir / "training" / "decisions.jsonl"
    records: list[dict[str, Any]] = []
    idx_map = _load_index_map(session_dir)

    if dec_path.exists():
        source = "decisions_jsonl"
        n_acts = 0
        with dec_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if obj.get("made") is False:
                    continue
                card = str(obj.get("card") or "")
                card_key = str(obj.get("card_key") or _card_key(card))
                if not card_key:
                    continue
                n_acts += 1
                records.append({
                    "session": session_name,
                    "tick": int(obj.get("tick", 0)),
                    "seconds": round(float(obj.get("seconds", int(obj.get("tick", 0)) * 0.05)), 2),
                    "elixir_before": round(float(obj.get("elixir_before", 0.0)), 3),
                    "opp_elixir_before": round(float(obj.get("opp_elixir_before", 0.0)), 3),
                    "hand_before": list(obj.get("hand_before") or []),
                    "opp_hand_before": list(obj.get("opp_hand_before") or []),
                    "card": card,
                    "card_key": card_key,
                    "hand_slot": int(obj.get("hand_slot", -1)),
                    "x": int(obj.get("x", -1)),
                    "y": int(obj.get("y", -1)),
                    "overtime": bool(obj.get("overtime", False)),
                    "label": str(obj.get("label") or obj.get("outcome") or "unknown"),
                    "acted": True,
                })
        return {
            "session": session_name,
            "source": source,
            "n_decisions": len(records),
            "n_acts": n_acts,
            "n_matches": len(idx_map),
        }, records

    # Fallback: reconstruct from matches/<id>.jsonl joining play + play_result on id.
    source = "reconstructed"
    match_files = sorted((session_dir / "matches").glob("*.jsonl"))
    n_acts = 0
    n_unmatched_plays = 0
    n_refused = 0
    n_wait_frames = 0

    for mf in match_files:
        if mf.name.endswith(".partial.jsonl"):
            continue
        mid = mf.stem
        meta = idx_map.get(mid, {})
        outcome = str(meta.get("outcome") or "unknown")
        our_team: int | None = int(meta["our_team"]) if meta.get("our_team") is not None else None

        plays_by_id: dict[int, dict[str, Any]] = {}
        results_by_id: dict[int, dict[str, Any]] = {}
        frames: list[tuple[int, dict[str, Any]]] = []

        with mf.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                kind = obj.get("kind")
                if kind == "play":
                    pid = int(obj.get("id", -1))
                    if pid >= 0:
                        plays_by_id[pid] = obj
                elif kind == "play_result":
                    pid = int(obj.get("id", -1))
                    if pid >= 0:
                        results_by_id[pid] = obj
                elif kind == "frame" and include_wait_frames:
                    tick = int(obj.get("tick", 0))
                    if tick >= 120:
                        b64 = obj.get("msgpack_b64")
                        if isinstance(b64, str):
                            frames.append((tick, b64))

        act_ticks: set[int] = set()
        for pid in sorted(plays_by_id):
            play = plays_by_id[pid]
            res = results_by_id.get(pid)
            if res is None:
                n_unmatched_plays += 1
                continue
            if not bool(res.get("ok", False)):
                n_refused += 1
                continue
            ctx = play.get("context") or {}
            players = ctx.get("players") or []
            if our_team is None and players:
                our_team = _infer_our_team(players)
            team = our_team if our_team is not None else 0
            me_p = _player_by_team(players, team)
            opp_p = _player_by_team(players, 1 - team)
            tick = int(play.get("tick", 0))
            card = str(play.get("card") or "")
            card_key = _card_key(card)
            if not card_key:
                continue
            act_ticks.add(tick)
            n_acts += 1
            records.append({
                "session": session_name,
                "tick": tick,
                "seconds": round(tick * 0.05, 2),
                "elixir_before": round(float(me_p.get("elixir", 0.0)), 3),
                "opp_elixir_before": round(float(opp_p.get("elixir", 0.0)), 3),
                "hand_before": list(me_p.get("hand") or []),
                "opp_hand_before": list(opp_p.get("hand") or []),
                "card": card,
                "card_key": card_key,
                "hand_slot": int(play.get("hand_slot", -1)),
                "x": int(play.get("x", -1)),
                "y": int(play.get("y", -1)),
                "overtime": bool(ctx.get("overtime", tick >= 3600)),
                "label": outcome,
                "acted": True,
            })

        # Add WAIT decision frames (frames where no accepted play occurred nearby).
        if include_wait_frames and frames:
            for tick, b64 in frames:
                if any(abs(tick - at) <= 5 for at in act_ticks):
                    continue
                fr = _decode_frame_msgpack(b64)
                if not fr:
                    continue
                players = fr.get("players") or []
                if our_team is None and players:
                    our_team = _infer_our_team(players)
                team = our_team if our_team is not None else 0
                me_p = _player_by_team(players, team)
                opp_p = _player_by_team(players, 1 - team)
                me_el = float(me_p.get("elixir_milli", 0)) / 1000.0
                opp_el = float(opp_p.get("elixir_milli", 0)) / 1000.0
                n_wait_frames += 1
                records.append({
                    "session": session_name,
                    "tick": tick,
                    "seconds": round(tick * 0.05, 2),
                    "elixir_before": round(me_el, 3),
                    "opp_elixir_before": round(opp_el, 3),
                    "hand_before": list(me_p.get("hand") or []),
                    "opp_hand_before": list(opp_p.get("hand") or []),
                    "card": "",
                    "card_key": "",
                    "hand_slot": -1,
                    "x": -1,
                    "y": -1,
                    "overtime": bool(fr.get("overtime", tick >= 3600)),
                    "label": outcome,
                    "acted": False,
                })

    if n_unmatched_plays:
        warnings.append(f"{session_name}: {n_unmatched_plays} play(s) had no matching play_result")
    if n_refused:
        warnings.append(f"{session_name}: excluded {n_refused} refused play(s) (play_result.ok == false)")
    return {
        "session": session_name,
        "source": source,
        "n_decisions": len(records),
        "n_acts": n_acts,
        "n_wait_frames": n_wait_frames,
        "n_matches": len([m for m in match_files if not m.name.endswith(".partial.jsonl")]),
    }, records


def _run_sim_game(task: tuple[str, float, float, dict[str, Any], str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ckpt, gate_bias, opp_bias, spec, client = task
    from royalegym.protocol import ShuffleMode

    seat = int(spec["seat"])
    opp_seat = 1 - seat
    boss_name = str(spec["deck"])
    boss_spec: DeckSpec = LEAGUE4_BOSS_DECKS[boss_name]
    blue = HOG26_HERO_IG if seat == 0 else boss_spec
    red = boss_spec if seat == 0 else HOG26_HERO_IG
    decision_ms = int(spec.get("decision_ms", 500))
    max_steps = int(math.ceil(315_000 / decision_ms))

    env = make_league4_env(
        blue,
        red,
        client=client,
        command_delay_ticks=DEFAULT_COMMAND_DELAY_TICKS,
        decision_ms=decision_ms,
    )
    # Match dealt hand order (ShuffleMode.NONE) via env's mutator without editing league4_sim.py.
    if hasattr(env, "state_mutator") and env.state_mutator is not None and hasattr(env.state_mutator, "shuffle"):
        env.state_mutator.shuffle = ShuffleMode.NONE
    env.reset(seed=int(spec["seed"]))
    me, opp = _get_pair(ckpt, gate_bias, opp_bias, seat)

    decisions: list[dict[str, Any]] = []
    id_to_name = {int(c.card_id): c.name for c in env.engine.cards()}

    def _hand_names(pl: Any) -> list[str]:
        raw_hand = getattr(pl, "hand", None) or []
        out = []
        for item in raw_hand:
            if isinstance(item, int):
                out.append(id_to_name.get(item, str(item)))
            else:
                out.append(str(item))
        return out

    with contextlib.redirect_stdout(io.StringIO()):
        me.reset()
        opp.reset()
        for _ in range(max_steps):
            st = env.battle_state
            if st.game_over:
                break
            fr_me = state_to_frame(env, st, seat)
            fr_opp = state_to_frame(env, st, opp_seat)

            tick = int(st.tick)
            me_el = float(st.players[seat].elixir_milli) / 1000.0
            opp_el = float(st.players[opp_seat].elixir_milli) / 1000.0
            me_hand = _hand_names(st.players[seat])
            opp_hand = _hand_names(st.players[opp_seat])
            ot = bool(getattr(st, "overtime", False) or tick >= 3600)

            p_me = me.step(fr_me)
            p_opp = opp.step(fr_opp)
            a_me = _enc_action(env, p_me, seat)
            a_opp = _enc_action(env, p_opp, opp_seat)

            if tick >= 120:
                if p_me is not None:
                    slot = int(getattr(p_me, "hand_slot", -1))
                    card_name = str(getattr(p_me, "card", "") or (me_hand[slot] if 0 <= slot < len(me_hand) else ""))
                    decisions.append({
                        "session": f"sim:{boss_name}:s{seat}",
                        "tick": tick,
                        "seconds": round(tick * 0.05, 2),
                        "elixir_before": round(me_el, 3),
                        "opp_elixir_before": round(opp_el, 3),
                        "hand_before": me_hand,
                        "opp_hand_before": opp_hand,
                        "card": card_name,
                        "card_key": _card_key(card_name),
                        "hand_slot": slot,
                        "x": int(getattr(p_me, "x", -1)),
                        "y": int(getattr(p_me, "y", -1)),
                        "overtime": ot,
                        "label": "pending",
                        "acted": True,
                    })
                else:
                    decisions.append({
                        "session": f"sim:{boss_name}:s{seat}",
                        "tick": tick,
                        "seconds": round(tick * 0.05, 2),
                        "elixir_before": round(me_el, 3),
                        "opp_elixir_before": round(opp_el, 3),
                        "hand_before": me_hand,
                        "opp_hand_before": opp_hand,
                        "card": "",
                        "card_key": "",
                        "hand_slot": -1,
                        "x": -1,
                        "y": -1,
                        "overtime": ot,
                        "label": "pending",
                        "acted": False,
                    })

            if p_me is not None:
                me.sent(True)
            if p_opp is not None:
                opp.sent(True)
            env.step({"blue": a_me, "red": a_opp} if seat == 0 else {"blue": a_opp, "red": a_me})

        st = env.battle_state
        outcome = "win" if (st.game_over and int(st.winner) == seat) else "loss"
        for d in decisions:
            d["label"] = outcome

    summary = {
        "deck": boss_name,
        "seat": seat,
        "seed": int(spec["seed"]),
        "outcome": outcome,
        "ticks": int(st.tick),
        "n_decisions": len(decisions),
        "n_acts": sum(1 for d in decisions if d["acted"]),
    }
    return summary, decisions


def _tv_distance(c_live: Counter, c_sim: Counter) -> float:
    tot_l = sum(c_live.values())
    tot_s = sum(c_sim.values())
    if tot_l == 0 or tot_s == 0:
        return 0.0
    keys = set(c_live) | set(c_sim)
    return 0.5 * sum(abs(c_live[k] / tot_l - c_sim[k] / tot_s) for k in keys)


def _compare(live_rows: list[dict[str, Any]], sim_rows: list[dict[str, Any]]) -> dict[str, Any]:
    n_l = len(live_rows)
    n_s = len(sim_rows)
    act_l = sum(1 for r in live_rows if r.get("acted", True))
    act_s = sum(1 for r in sim_rows if r.get("acted", True))
    r_l = (act_l / n_l) if n_l else 0.0
    r_s = (act_s / n_s) if n_s else 0.0
    c_l = Counter(r["card_key"] for r in live_rows if r.get("acted", True) and r.get("card_key"))
    c_s = Counter(r["card_key"] for r in sim_rows if r.get("acted", True) and r.get("card_key"))
    return {
        "n_live": n_l,
        "n_sim": n_s,
        "n_acts_live": act_l,
        "n_acts_sim": act_s,
        "act_rate_live": round(r_l, 4),
        "act_rate_sim": round(r_s, 4),
        "act_rate_gap_pp": round((r_s - r_l) * 100.0, 2),
        "card_tv_distance": round(_tv_distance(c_l, c_s), 4),
        "top_card_live": c_l.most_common(1)[0][0] if c_l else "",
        "top_card_sim": c_s.most_common(1)[0][0] if c_s else "",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--gate-bias", type=float, default=0.50)
    ap.add_argument("--client", default=DEFAULT_CLIENT)
    ap.add_argument("--seed-base", type=int, default=12000)
    ap.add_argument("--decision-ms", type=int, default=500)
    ap.add_argument("--max-games", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--live-sessions", nargs="*", default=None)
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    warnings: list[str] = [
        "FirstLightBridge.step(frame) returns Play | None and does not expose p_act or top-3 candidate distributions; only the chosen action is logged.",
        "Requested session dir artifacts/matches/bestL2_b050_clean20/ does not exist; discovered best_league2 @ 0.50 sessions: raw_clean_10, raw_clean_30, bias_ab_050_10.",
        "None of the discovered live session dirs contain training/decisions.jsonl; reconstructed decisions from matches/<id>.jsonl joining play + play_result and decoded frame msgpack_b64 for WAIT frames.",
    ]

    matches_root = ROOT / "artifacts" / "matches"
    session_names = list(args.live_sessions) if args.live_sessions else list(DEFAULT_BEST_L2_SESSIONS + DEFAULT_STAGE_C3_SESSIONS)

    live_meta: list[dict[str, Any]] = []
    live_all: list[dict[str, Any]] = []
    for sname in session_names:
        meta, rows = load_live_session(sname, matches_root, warnings, include_wait_frames=True)
        live_meta.append(meta)
        live_all.extend(rows)

    suite = build_suite(seed_base=int(args.seed_base), decision_ms=int(args.decision_ms))[: int(args.max_games)]
    tasks = [(str(Path(args.ckpt).resolve()), float(args.gate_bias), float(s["opp_bias"]), s, args.client) for s in suite]

    sim_summaries: list[dict[str, Any]] = []
    sim_all: list[dict[str, Any]] = []
    if int(args.workers) <= 1 or len(tasks) <= 1:
        for t in tasks:
            sm, decs = _run_sim_game(t)
            sim_summaries.append(sm)
            sim_all.extend(decs)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
            for i, (sm, decs) in enumerate(ex.map(_run_sim_game, tasks), 1):
                sim_summaries.append(sm)
                sim_all.extend(decs)
                if i % 8 == 0 or i == len(tasks):
                    print(
                        f"  sim progress {i}/{len(tasks)} ({time.monotonic() - t0:.1f}s) "
                        f"last={sm['deck']} s{sm['seat']} {sm['outcome']} acts={sm['n_acts']}/{sm['n_decisions']}",
                        flush=True,
                    )

    if args.dry_run:
        live_acts = [r for r in live_all if r["acted"]]
        sim_acts = [r for r in sim_all if r["acted"]]
        print("\n=== DRY RUN: 3 SAMPLE LIVE RECORDS (ACTED) ===")
        for r in live_acts[:3]:
            print(json.dumps(r))
        print("\n=== DRY RUN: 3 SAMPLE SIM RECORDS (ACTED) ===")
        for r in sim_acts[:3]:
            print(json.dumps(r))
        # Validate elixir bounds & non-empty card keys on acts.
        bad_live_el = sum(1 for r in live_all if not (0.0 <= r["elixir_before"] <= 10.05))
        bad_sim_el = sum(1 for r in sim_all if not (0.0 <= r["elixir_before"] <= 10.05))
        bad_live_ck = sum(1 for r in live_acts if not r["card_key"])
        bad_sim_ck = sum(1 for r in sim_acts if not r["card_key"])
        print(
            f"\nCHECK: live_rows={len(live_all)} (acts={len(live_acts)}, bad_el={bad_live_el}, empty_ck={bad_live_ck}) | "
            f"sim_rows={len(sim_all)} (acts={len(sim_acts)}, bad_el={bad_sim_el}, empty_ck={bad_sim_ck})"
        )
        return 0

    by_elixir = {}
    for label, _lo, _hi in ELIXIR_BUCKETS:
        l_sub = [r for r in live_all if _bucket_name(r["elixir_before"]) == label]
        s_sub = [r for r in sim_all if _bucket_name(r["elixir_before"]) == label]
        by_elixir[label] = _compare(l_sub, s_sub)

    by_ot = {
        "false": _compare([r for r in live_all if not r["overtime"]], [r for r in sim_all if not r["overtime"]]),
        "true": _compare([r for r in live_all if r["overtime"]], [r for r in sim_all if r["overtime"]]),
    }

    by_session = []
    for sname in session_names:
        l_sub = [r for r in live_all if r["session"] == sname]
        row = _compare(l_sub, sim_all)
        row["session"] = sname
        by_session.append(row)

    report = {
        "checkpoint": str(Path(args.ckpt).resolve()),
        "play_mode": "argmax_gate_bias_0.50",
        "gate_bias": float(args.gate_bias),
        "live_sessions": live_meta,
        "sim": {
            "n_games": len(sim_summaries),
            "n_decisions": len(sim_all),
            "n_acts": sum(1 for r in sim_all if r["acted"]),
            "seed_base": int(args.seed_base),
            "decision_ms": int(args.decision_ms),
            "shuffle": "ShuffleMode.NONE",
            "wins": sum(1 for s in sim_summaries if s["outcome"] == "win"),
        },
        "overall": _compare(live_all, sim_all),
        "by_elixir_bucket": by_elixir,
        "by_overtime": by_ot,
        "by_session": by_session,
        "warnings": warnings,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path} in {time.monotonic() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
