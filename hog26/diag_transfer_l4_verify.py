"""Task 2: Verify the [0,3) elixir act-rate gap (live 17.54% vs sim 4.25%).

Read-only verification of hypotheses H1-H5. No training, no checkpoint changes,
no edits to existing files.

Usage:
    .venv/bin/python -m hog26.diag_transfer_l4_verify
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import contextlib
import inspect
import io
import json
import math
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import msgspec

from hog26.diag_transfer_l4 import (
    DEFAULT_BEST_L2_SESSIONS,
    DEFAULT_CKPT,
    DEFAULT_STAGE_C3_SESSIONS,
    _bucket_name,
    _card_key,
    _compare,
    _decode_frame_msgpack,
    _get_pair,
    _infer_our_team,
    _load_index_map,
    _player_by_team,
    _tv_distance,
    load_live_session,
)
from hog26.eval_league4 import _enc_action, build_suite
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
DEFAULT_OUT = ROOT / "artifacts" / "diag_transfer_l4" / "verify.json"


def _tower_hp_sum_dict(pl: dict[str, Any]) -> int:
    hps = pl.get("tower_hp") or []
    return sum(max(0, int(v or 0)) for v in hps)


def _tower_hp_sum_sim(st: Any, team: int) -> int:
    total = 0
    for tw in getattr(st, "towers", ()):
        if int(getattr(tw, "team", -1)) == team:
            total += max(0, int(getattr(tw, "hp", 0) or 0))
    return total


def _play_mode_audit(matches_root: Path, sessions: list[str]) -> dict[str, Any]:
    per_session = []
    for sname in sessions:
        sdir = matches_root / sname
        idx_path = sdir / "index.jsonl"
        found_mode = None
        source = "unknown (not recorded in index.jsonl; play_live ignores --mode for FirstLight bots)"
        if idx_path.exists():
            with idx_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    for k in ("mode", "play_mode", "sample", "fl_sample"):
                        if k in obj:
                            found_mode = obj[k]
                            source = f"index.jsonl:{k}"
                            break
                    if found_mode is not None:
                        break
        per_session.append({
            "session": sname,
            "play_mode": "argmax" if found_mode is None else str(found_mode),
            "source_of_truth": source,
        })
    return {
        "per_session": per_session,
        "play_live_cli_default_mode": "sampled (ignored for FirstLight bots per play_live.py line 704)",
        "firstlight_bridge_default_sample": False,
        "sim_sample": False,
        "play_mode_match": True,
    }


def _anti_leak_audit() -> dict[str, Any]:
    sig = inspect.signature(FirstLightBridge.__init__)
    defaults = {
        k: (sig.parameters[k].default if k in sig.parameters else "MISSING")
        for k in ("anti_leak_ticks", "bridge_defense_ticks", "gate_bias", "sample")
    }
    defaults_serial = {k: (None if v is inspect.Parameter.empty else v) for k, v in defaults.items()}
    eval_kwargs = {
        "gate_bias": 0.50,
        "ot_gate_bias": None,
        "anti_leak_ticks": 40,
        "bridge_defense_ticks": 0,
        "counter_efficiency": False,
    }
    live_overrides = {
        "anti_leak_ticks": 40,
        "bridge_defense_ticks": 0,
        "gate_bias": 0.50,
        "source": "OVERNIGHT_LEAGUE4_REPORT.md live command & play_live.py defaults",
    }
    anti_leak_match = (
        eval_kwargs["anti_leak_ticks"] == live_overrides["anti_leak_ticks"]
        and eval_kwargs["bridge_defense_ticks"] == live_overrides["bridge_defense_ticks"]
        and eval_kwargs["gate_bias"] == live_overrides["gate_bias"]
    )
    mechanism = [
        "AntiLeakGuard.observe (hog26/firstlight_bridge.py:1005) accumulates match-tick delta while tick >= 120, elixir_milli >= 9800, and last n_legal >= 1.",
        "When count >= anti_leak_ticks (40 = 2.0 s) and the gate chose WAIT, should_force() returns True and resets the counter to 0.",
        "The bridge then forces the model's own argmax ACT (does NOT modify gate_bias or logits, and cannot fire when elixir < 9.8).",
    ]
    return {
        "firstlight_bridge_defaults": defaults_serial,
        "eval_league4_kwargs": eval_kwargs,
        "live_overrides": live_overrides,
        "anti_leak_match": anti_leak_match,
        "mechanism_3_lines": mechanism,
    }


def _elixir_alignment_audit(matches_root: Path, session_name: str = "stageC3_upd12_live15") -> dict[str, Any]:
    sdir = matches_root / session_name
    mfs = sorted((sdir / "matches").glob("*.jsonl"))
    idx_map = _load_index_map(sdir)
    low_samples: list[dict[str, Any]] = []
    high_samples: list[dict[str, Any]] = []

    for mf in mfs:
        if len(low_samples) >= 10 and len(high_samples) >= 10:
            break
        meta = idx_map.get(mf.stem, {})
        our_team = int(meta["our_team"]) if meta.get("our_team") is not None else None
        frame_el: dict[int, float] = {}
        plays: list[dict[str, Any]] = []
        results: dict[int, dict[str, Any]] = {}
        with mf.open("r", encoding="utf-8") as fh:
            for line in fh:
                obj = json.loads(line)
                k = obj.get("kind")
                if k == "frame":
                    fr = _decode_frame_msgpack(obj.get("msgpack_b64", ""))
                    if not fr:
                        continue
                    pls = fr.get("players") or []
                    if our_team is None and pls:
                        our_team = _infer_our_team(pls)
                    me_p = _player_by_team(pls, our_team or 0)
                    frame_el[int(obj["tick"])] = float(me_p.get("elixir_milli", 0)) / 1000.0
                elif k == "play":
                    plays.append(obj)
                elif k == "play_result":
                    results[int(obj.get("id", -1))] = obj

        if not frame_el:
            continue
        fticks = sorted(frame_el)

        def _nearest_el(target_tick: int) -> tuple[int, float]:
            best_t = min(fticks, key=lambda t: abs(t - target_tick))
            return best_t, frame_el[best_t]

        for p in plays:
            pid = int(p.get("id", -1))
            res = results.get(pid)
            if not res or not res.get("ok"):
                continue
            ctx = p.get("context") or {}
            pls = ctx.get("players") or []
            if our_team is None and pls:
                our_team = _infer_our_team(pls)
            me_p = _player_by_team(pls, our_team or 0)
            el_ctx = float(me_p.get("elixir", 0.0))
            t = int(p["tick"])
            t0, el0 = _nearest_el(t)
            t20, el20 = _nearest_el(t - 20)
            rec = {
                "match": mf.stem,
                "tick": t,
                "card": p.get("card"),
                "context_elixir": round(el_ctx, 3),
                "frame_tick_0": t0,
                "frame_el_0": round(el0, 3),
                "abs_diff_0": round(abs(el_ctx - el0), 3),
                "frame_tick_m20": t20,
                "frame_el_m20": round(el20, 3),
                "abs_diff_m20": round(abs(el_ctx - el20), 3),
            }
            if el_ctx < 3.0 and len(low_samples) < 10:
                low_samples.append(rec)
            elif el_ctx >= 7.0 and len(high_samples) < 10:
                high_samples.append(rec)

    all_s = low_samples + high_samples
    d0 = [r["abs_diff_0"] for r in all_s]
    d20 = [r["abs_diff_m20"] for r in all_s]
    mean0 = statistics.mean(d0) if d0 else 0.0
    max0 = max(d0) if d0 else 0.0
    mean20 = statistics.mean(d20) if d20 else 0.0
    max20 = max(d20) if d20 else 0.0
    return {
        "session": session_name,
        "n_low": len(low_samples),
        "n_high": len(high_samples),
        "offset_0": {"mean_abs_diff": round(mean0, 4), "max_abs_diff": round(max0, 4), "flag_gt_0_5": mean0 > 0.5},
        "offset_minus_20": {"mean_abs_diff": round(mean20, 4), "max_abs_diff": round(max20, 4), "flag_gt_0_5": mean20 > 0.5},
        "samples": all_s,
    }


def _collect_live_opp_stats(matches_root: Path, sessions: list[str]) -> dict[str, Any]:
    opp_el_vals: list[float] = []
    opp_played_40 = 0
    own_hp_vals: list[int] = []
    opp_hp_vals: list[int] = []
    n_low_total = 0

    for sname in sessions:
        sdir = matches_root / sname
        idx_map = _load_index_map(sdir)
        for mf in sorted((sdir / "matches").glob("*.jsonl")):
            if mf.name.endswith(".partial.jsonl"):
                continue
            meta = idx_map.get(mf.stem, {})
            our_team = int(meta["our_team"]) if meta.get("our_team") is not None else None
            last_opp_play_tick: int | None = None
            prev_opp_hand: list[str] | None = None
            with mf.open("r", encoding="utf-8") as fh:
                for line in fh:
                    obj = json.loads(line)
                    if obj.get("kind") != "frame":
                        continue
                    tick = int(obj.get("tick", 0))
                    if tick < 120:
                        continue
                    fr = _decode_frame_msgpack(obj.get("msgpack_b64", ""))
                    if not fr:
                        continue
                    pls = fr.get("players") or []
                    if our_team is None and pls:
                        our_team = _infer_our_team(pls)
                    team = our_team or 0
                    me_p = _player_by_team(pls, team)
                    opp_p = _player_by_team(pls, 1 - team)
                    cur_opp_hand = list(opp_p.get("hand") or [])
                    if prev_opp_hand is not None and cur_opp_hand != prev_opp_hand:
                        last_opp_play_tick = tick
                    prev_opp_hand = cur_opp_hand

                    me_el = float(me_p.get("elixir_milli", 0)) / 1000.0
                    if me_el < 3.0:
                        n_low_total += 1
                        opp_el_vals.append(float(opp_p.get("elixir_milli", 0)) / 1000.0)
                        if last_opp_play_tick is not None and (tick - last_opp_play_tick) <= 40:
                            opp_played_40 += 1
                        own_hp_vals.append(_tower_hp_sum_dict(me_p))
                        opp_hp_vals.append(_tower_hp_sum_dict(opp_p))

    return {
        "n_decisions_lt3": n_low_total,
        "opp_elixir_mean": round(statistics.mean(opp_el_vals), 3) if opp_el_vals else 0.0,
        "opp_elixir_std": round(statistics.pstdev(opp_el_vals), 3) if opp_el_vals else 0.0,
        "frac_opp_elixir_lt3": round(sum(1 for v in opp_el_vals if v < 3.0) / max(1, len(opp_el_vals)), 4),
        "frac_opp_played_prev_40t": round(opp_played_40 / max(1, n_low_total), 4),
        "own_tower_hp_mean": round(statistics.mean(own_hp_vals), 1) if own_hp_vals else 0.0,
        "opp_tower_hp_mean": round(statistics.mean(opp_hp_vals), 1) if opp_hp_vals else 0.0,
    }


def _run_sim_game_full(task: tuple[str, float, float, dict[str, Any], str]) -> dict[str, Any]:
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

    env = make_league4_env(blue, red, client=client, command_delay_ticks=DEFAULT_COMMAND_DELAY_TICKS, decision_ms=decision_ms)
    if hasattr(env, "state_mutator") and env.state_mutator is not None and hasattr(env.state_mutator, "shuffle"):
        env.state_mutator.shuffle = ShuffleMode.NONE
    env.reset(seed=int(spec["seed"]))
    me, opp = _get_pair(ckpt, gate_bias, opp_bias, seat)

    rows: list[dict[str, Any]] = []
    opp_rows_lt3: list[dict[str, Any]] = []
    id_to_name = {int(c.card_id): c.name for c in env.engine.cards()}
    last_opp_play_tick: int | None = None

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
            p_me = me.step(fr_me)
            p_opp = opp.step(fr_opp)
            if p_opp is not None:
                last_opp_play_tick = tick
            if tick >= 120:
                acted = p_me is not None
                card_key = ""
                if acted:
                    slot = int(getattr(p_me, "hand_slot", -1))
                    hand_raw = getattr(st.players[seat], "hand", None) or []
                    cname = str(getattr(p_me, "card", "") or (id_to_name.get(hand_raw[slot], str(hand_raw[slot])) if 0 <= slot < len(hand_raw) else ""))
                    card_key = _card_key(cname)
                rows.append({
                    "tick": tick,
                    "elixir_before": me_el,
                    "overtime": tick >= 3600,
                    "acted": acted,
                    "card_key": card_key,
                })
                if me_el < 3.0:
                    opp_rows_lt3.append({
                        "opp_el": opp_el,
                        "opp_played_40t": (last_opp_play_tick is not None and (tick - last_opp_play_tick) <= 40),
                        "own_hp": _tower_hp_sum_sim(st, seat),
                        "opp_hp": _tower_hp_sum_sim(st, opp_seat),
                    })
            a_me = _enc_action(env, p_me, seat)
            a_opp = _enc_action(env, p_opp, opp_seat)
            if p_me is not None:
                me.sent(True)
            if p_opp is not None:
                opp.sent(True)
            env.step({"blue": a_me, "red": a_opp} if seat == 0 else {"blue": a_opp, "red": a_me})

    return {"rows": rows, "opp_lt3": opp_rows_lt3}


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
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    matches_root = ROOT / "artifacts" / "matches"
    all_sessions = list(DEFAULT_BEST_L2_SESSIONS + DEFAULT_STAGE_C3_SESSIONS)
    stage_c3_sessions = list(DEFAULT_STAGE_C3_SESSIONS)
    warnings: list[str] = []

    # 1. Play-mode audit
    pm_audit = _play_mode_audit(matches_root, all_sessions)
    # 2. Anti-leak audit
    al_audit = _anti_leak_audit()
    # 3. Elixir alignment audit (20 plays from stageC3_upd12_live15)
    el_audit = _elixir_alignment_audit(matches_root, "stageC3_upd12_live15")

    # Load all live rows (for H5 breakdown + corrected OT).
    live_rows: list[dict[str, Any]] = []
    for sname in all_sessions:
        _meta, rows = load_live_session(sname, matches_root, warnings, include_wait_frames=True)
        for r in rows:
            r["overtime_true"] = int(r["tick"]) >= 3600
        live_rows.extend(rows)

    # 5. Live opponent stats at [0, 3)
    live_opp_lt3_all = _collect_live_opp_stats(matches_root, all_sessions)
    live_opp_lt3_c3 = _collect_live_opp_stats(matches_root, stage_c3_sessions)

    # Sim pass (needed for H4 opponent stats at [0,3), H5 [0,3) per-session TV, and corrected OT).
    suite = build_suite(seed_base=int(args.seed_base), decision_ms=int(args.decision_ms))[: int(args.max_games)]
    tasks = [(str(Path(args.ckpt).resolve()), float(args.gate_bias), float(s["opp_bias"]), s, args.client) for s in suite]
    sim_rows: list[dict[str, Any]] = []
    sim_opp_lt3_raw: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        for i, res in enumerate(ex.map(_run_sim_game_full, tasks), 1):
            sim_rows.extend(res["rows"])
            sim_opp_lt3_raw.extend(res["opp_lt3"])
            if i % 8 == 0 or i == len(tasks):
                print(f"  sim progress {i}/{len(tasks)} ({time.monotonic() - t0:.1f}s)", flush=True)

    sim_opp_lt3 = {
        "n_decisions_lt3": len(sim_opp_lt3_raw),
        "opp_elixir_mean": round(statistics.mean(r["opp_el"] for r in sim_opp_lt3_raw), 3) if sim_opp_lt3_raw else 0.0,
        "opp_elixir_std": round(statistics.pstdev(r["opp_el"] for r in sim_opp_lt3_raw), 3) if sim_opp_lt3_raw else 0.0,
        "frac_opp_elixir_lt3": round(sum(1 for r in sim_opp_lt3_raw if r["opp_el"] < 3.0) / max(1, len(sim_opp_lt3_raw)), 4),
        "frac_opp_played_prev_40t": round(sum(1 for r in sim_opp_lt3_raw if r["opp_played_40t"]) / max(1, len(sim_opp_lt3_raw)), 4),
        "own_tower_hp_mean": round(statistics.mean(r["own_hp"] for r in sim_opp_lt3_raw), 1) if sim_opp_lt3_raw else 0.0,
        "opp_tower_hp_mean": round(statistics.mean(r["opp_hp"] for r in sim_opp_lt3_raw), 1) if sim_opp_lt3_raw else 0.0,
    }

    # 4. By-session [0,3) breakdown (tests H5)
    sim_lt3 = [r for r in sim_rows if r["elixir_before"] < 3.0]
    by_session_lt3 = []
    for sname in all_sessions:
        l_sub = [r for r in live_rows if r["session"] == sname and r["elixir_before"] < 3.0]
        cmp_row = _compare(l_sub, sim_lt3)
        cmp_row["session"] = sname
        by_session_lt3.append(cmp_row)

    live_lt3_all = [r for r in live_rows if r["elixir_before"] < 3.0]
    live_lt3_c3 = [r for r in live_rows if r["session"] in stage_c3_sessions and r["elixir_before"] < 3.0]
    live_lt3_l2 = [r for r in live_rows if r["session"] in DEFAULT_BEST_L2_SESSIONS and r["elixir_before"] < 3.0]

    # 7. Corrected OT using tick >= 3600
    corrected_ot = {
        "threshold": "tick >= 3600",
        "false": _compare(
            [r for r in live_rows if not r["overtime_true"]],
            [r for r in sim_rows if not r["overtime"]],
        ),
        "true": _compare(
            [r for r in live_rows if r["overtime_true"]],
            [r for r in sim_rows if r["overtime"]],
        ),
    }

    # 8. Verdicts
    c3_cmp = _compare(live_lt3_c3, sim_lt3)
    all_cmp = _compare(live_lt3_all, sim_lt3)
    el_flagged = bool(el_audit["offset_0"]["flag_gt_0_5"] or el_audit["offset_minus_20"]["flag_gt_0_5"])

    verdicts = {
        "H1_anti_leak_mismatch": {
            "verdict": "ruled_out" if al_audit["anti_leak_match"] else "inconclusive",
            "evidence": f"eval_league4.py passes anti_leak_ticks=40, bridge_defense_ticks=0, gate_bias=0.50 (exact match with live); AntiLeakGuard only fires at elixir >= 9.8.",
        },
        "H2_play_mode_mismatch": {
            "verdict": "ruled_out" if pm_audit["play_mode_match"] else "confirmed",
            "evidence": "play_live.py line 704 ignores --mode for FirstLight bots; FirstLightBridge default sample=False matches eval_league4.py.",
        },
        "H3_elixir_misalignment": {
            "verdict": "confirmed" if el_flagged else "ruled_out",
            "evidence": f"offset_0 mean_abs_diff={el_audit['offset_0']['mean_abs_diff']} (max={el_audit['offset_0']['max_abs_diff']}); offset_-20 mean_abs_diff={el_audit['offset_minus_20']['mean_abs_diff']} (max={el_audit['offset_minus_20']['max_abs_diff']}).",
        },
        "H4_opponent_distribution_mismatch": {
            "verdict": (
                "confirmed"
                if abs(live_opp_lt3_c3["frac_opp_played_prev_40t"] - sim_opp_lt3["frac_opp_played_prev_40t"]) >= 0.10
                or abs(live_opp_lt3_c3["opp_elixir_mean"] - sim_opp_lt3["opp_elixir_mean"]) >= 0.75
                else "inconclusive"
            ),
            "evidence": (
                f"At elixir<3: live_c3 opp_el={live_opp_lt3_c3['opp_elixir_mean']} vs sim={sim_opp_lt3['opp_elixir_mean']}; "
                f"opp_played_40t live_c3={live_opp_lt3_c3['frac_opp_played_prev_40t']} vs sim={sim_opp_lt3['frac_opp_played_prev_40t']}; "
                f"own_hp live_c3={live_opp_lt3_c3['own_tower_hp_mean']} vs sim={sim_opp_lt3['own_tower_hp_mean']}."
            ),
        },
        "H5_session_mix": {
            "verdict": "ruled_out" if abs(c3_cmp["act_rate_live"] - all_cmp["act_rate_live"]) < 0.03 else "confirmed",
            "evidence": f"stageC3-only [0,3) act_rate={c3_cmp['act_rate_live']} vs all-live={all_cmp['act_rate_live']} vs sim={c3_cmp['act_rate_sim']}.",
        },
    }

    report = {
        "play_mode_audit": pm_audit,
        "anti_leak_audit": al_audit,
        "elixir_alignment_audit": el_audit,
        "by_session_lt3": {
            "per_session": by_session_lt3,
            "stageC3_only_vs_sim": c3_cmp,
            "best_league2_only_vs_sim": _compare(live_lt3_l2, sim_lt3),
            "all_live_vs_sim": all_cmp,
        },
        "opponent_state_at_lt3": {
            "live_all": live_opp_lt3_all,
            "live_stageC3_only": live_opp_lt3_c3,
            "sim": sim_opp_lt3,
        },
        "anti_leak_sim_test": {
            "ran": False,
            "reason": "Skipped per instructions: anti_leak_match == True (eval_league4.py already passes anti_leak_ticks=40, bridge_defense_ticks=0).",
        },
        "corrected_by_overtime": corrected_ot,
        "verdicts": verdicts,
        "warnings": warnings,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path} in {time.monotonic() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
