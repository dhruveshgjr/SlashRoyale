"""Task 21 BCTS-style test-time search — SHADOW ONLY (log, never act).

Design (arXiv 2107.01715, NVlabs/bcts), adapted to this stack:
- The value head is exposed by fl_debug_server in every act debug dict
  (``debug.value``, log-only; the bridge ignores it).
- In OT states (tick >= 3600) at ACT decisions, take the top-3 candidate
  actions from the bridge debug payload and branch the royalesim env from
  a snapshot (``env.snapshot()`` → fresh env ``reset(options={"snapshot"})``).
- Each branch executes one candidate for our seat with the opponent's
  already-decided action held fixed (off-policy opponent handling, logged),
  then one neutral depth-2 step.  Branch score = tower-HP swing over the
  rollout.  Importance ratio vs the executed candidate's policy prob is
  logged as the off-policy correction term (BCTS-style weighting is
  reported, not applied — shadow mode changes no action).
- Proposed-vs-executed divergence is logged per OT decision.  Nothing in
  this module can influence the live game: branches run on a separate env
  and the main loop's actions are untouched.

Gates before any live enable (owner decision, not taken here):
solo p99 < 200 ms, divergence understood, paired-sim OT-WR gain >= +5pp.
This harness measures the first two; the third requires a later sim-veto
arm (deliberately not implemented in shadow v1).

Usage:
    caffeinate -i .venv/bin/python -m hog26.bcts_shadow --games 3
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from hog26.firstlight_bridge import FirstLightBridge, write_run_config_json
from hog26.fl_tournament import state_to_frame
from hog26.league4_sim import DEFAULT_CLIENT, HOG26_HERO_IG, LEAGUE4_BOSS_DECKS, make_league4_env
from hog26.synced_firstlight_bridge import SyncedFirstLightBridge
from hog26.task20_screen import V80_CKPT, _enc, _tower_hp_sum

ROOT = Path(__file__).resolve().parent.parent
R3_CKPT = str(ROOT / "artifacts/Everlight_blue_league_r3/best_blue.pt")


def branch_score(env_branch: Any, snap: Any, seat: int, cand_enc: int, opp_enc: int,
                 hp_before_me: int, hp_before_opp: int, seed: int) -> float | None:
    """Depth-2 snapshot-branch rollout; returns tower-HP swing (ours - theirs)."""
    try:
        env_branch.reset(seed=seed, options={"snapshot": snap})
    except Exception:
        return None
    actions = {"blue": cand_enc if seat == 0 else opp_enc,
               "red": opp_enc if seat == 0 else cand_enc}
    try:
        env_branch.step(actions)
        if not env_branch.battle_state.game_over:
            env_branch.step({"blue": 0, "red": 0})  # neutral depth-2 step
    except Exception:
        pass  # branch episode finished mid-rollout: score current state
    st = env_branch.battle_state
    swing_me = hp_before_me - _tower_hp_sum(st, seat)
    swing_opp = hp_before_opp - _tower_hp_sum(st, 1 - seat)
    return float(swing_opp - swing_me)


def run_shadow_game(spec: dict[str, Any], *, ckpt: str = R3_CKPT, branch_env_cache: dict) -> dict[str, Any]:
    seat = int(spec["seat"])
    opp_seat = 1 - seat
    boss_spec = LEAGUE4_BOSS_DECKS[str(spec["deck"])]
    blue = HOG26_HERO_IG if seat == 0 else boss_spec
    red = boss_spec if seat == 0 else HOG26_HERO_IG
    decision_ms = int(spec.get("decision_ms", 500))
    max_steps = int(math.ceil(315_000 / decision_ms))
    env = make_league4_env(blue, red, client=DEFAULT_CLIENT, command_delay_ticks=20,
                           decision_ms=decision_ms)
    env.reset(seed=int(spec["seed"]))
    if "branch" not in branch_env_cache:
        branch_env_cache["branch"] = make_league4_env(
            blue, red, client=DEFAULT_CLIENT, command_delay_ticks=20,
            decision_ms=decision_ms)
    branch_env = branch_env_cache["branch"]
    events: list[dict[str, Any]] = []
    shadow_lat: list[float] = []
    decisions = plays = 0
    me = opp = None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            me = SyncedFirstLightBridge(ckpt, team=seat, gate_bias=0.5,
                                        anti_leak_ticks=40, bridge_defense_ticks=0)
            opp = FirstLightBridge(V80_CKPT, team=opp_seat, gate_bias=0.5,
                                   anti_leak_ticks=40, bridge_defense_ticks=0)
            me.reset()
            opp.reset()
            for _ in range(max_steps):
                st = env.battle_state
                if st.game_over:
                    break
                tick = int(st.tick)
                fr_me = state_to_frame(env, st, seat)
                fr_opp = state_to_frame(env, st, opp_seat)
                p_me = me.step(fr_me)
                p_opp = opp.step(fr_opp)
                decisions += 1
                a_me = _enc(env, p_me, seat)
                a_opp = _enc(env, p_opp, opp_seat)
                # --- shadow-only BCTS scoring in OT states ---
                if tick >= 3600 and p_me is not None:
                    resp = getattr(me, "_last_act_resp", None) or {}
                    debug = resp.get("debug") or {}
                    cands = list(debug.get("candidate_actions") or [])[:3]
                    if len(cands) >= 2:
                        t_sh = time.perf_counter()
                        try:
                            snap = env.snapshot()
                        except Exception:
                            snap = None
                        hp_me0 = _tower_hp_sum(st, seat)
                        hp_opp0 = _tower_hp_sum(st, opp_seat)
                        scores: list[float | None] = []
                        cand_meta = []
                        for c in cands:
                            act = c.get("action") or {}
                            grid = act.get("target_grid") or [0, 0]
                            play_like = SimpleNamespace(
                                hand_slot=int(act.get("hand_slot", c.get("hand_slot", 0))),
                                x=int(grid[0]) * 1000 + 500, y=int(grid[1]) * 1000 + 500,
                                button=getattr(p_me, "button", None))
                            enc = _enc(branch_env, play_like, seat)
                            sc = (branch_score(branch_env, snap, seat, enc, a_opp,
                                               hp_me0, hp_opp0, int(spec["seed"]))
                                  if snap is not None else None)
                            scores.append(sc)
                            cand_meta.append({
                                "hand_slot": int(act.get("hand_slot", c.get("hand_slot", 0))),
                                "card_id": c.get("card_id"), "p": c.get("p"),
                                "target_grid": list(grid), "score_hp_swing": sc,
                            })
                        exec_idx = -1
                        for i, cm in enumerate(cand_meta):
                            if (cm["hand_slot"] == int(p_me.hand_slot)
                                    and cm["target_grid"] == [int(p_me.x) // 1000, int(p_me.y) // 1000]):
                                exec_idx = i
                                break
                        valid = [(s, i) for i, s in enumerate(scores) if s is not None]
                        # Tie-aware proposal: depth-2 HP swing is usually 0
                        # for every candidate (no tower damage in 1 s), so a
                        # plain argmax manufactures fake divergences.  Only a
                        # UNIQUE maximum beating the executed candidate by a
                        # margin counts as a proposal.
                        proposed_idx = -1
                        if valid:
                            best_s = max(s for s, _ in valid)
                            winners = [i for s, i in valid if s == best_s]
                            exec_s = scores[exec_idx] if 0 <= exec_idx < len(scores) else None
                            if len(winners) == 1 and (exec_s is None or best_s - exec_s >= 200.0):
                                proposed_idx = winners[0]
                        p_exec = float(cand_meta[exec_idx]["p"]) if 0 <= exec_idx < len(cand_meta) else 0.0
                        p_prop = (float(cand_meta[proposed_idx]["p"])
                                  if 0 <= proposed_idx < len(cand_meta) else 0.0)
                        ir = (p_prop / p_exec) if p_exec > 0 else None
                        shadow_lat.append((time.perf_counter() - t_sh) * 1000.0)
                        events.append({
                            "tick": tick, "value_head": debug.get("value"),
                            "p_act": debug.get("p_act"),
                            "candidates": cand_meta,
                            "executed_idx": exec_idx,
                            "executed_card": str(p_me.card),
                            "proposed_idx": proposed_idx,
                            "diverges": bool(proposed_idx >= 0 and proposed_idx != exec_idx),
                            "importance_ratio_prop_over_exec": (round(ir, 3) if ir is not None else None),
                            "off_policy_note": "opp action held fixed across branches; score unweighted in shadow v1",
                        })
                if p_me is not None:
                    me.sent(True, p_me)
                    plays += 1
                if p_opp is not None:
                    opp.sent(True, p_opp)
                env.step({"blue": a_me if seat == 0 else a_opp,
                          "red": a_opp if seat == 0 else a_me})
            st = env.battle_state
            win = 1 if (st.game_over and int(st.winner) == seat) else 0
            vstats = {k: int(v) for k, v in (getattr(me, "stats", {}) or {}).items()
                      if k.startswith("commit")}
    finally:
        for b in (me, opp):
            if b is not None:
                try:
                    b.close()
                except Exception:
                    pass
    shadow_lat.sort()
    return {
        "seed": int(spec["seed"]), "seat": seat, "deck": str(spec["deck"]),
        "win": win, "decisions": decisions, "plays": plays,
        "ot_shadow_events": len(events),
        "divergences": sum(1 for e in events if e["diverges"]),
        "shadow_latency_ms": {
            "p50": round(shadow_lat[len(shadow_lat) // 2], 2) if shadow_lat else None,
            "p99": round(shadow_lat[min(len(shadow_lat) - 1, int(0.99 * len(shadow_lat)))], 2) if shadow_lat else None,
            "max": round(shadow_lat[-1], 2) if shadow_lat else None,
            "n": len(shadow_lat),
        },
        "events": events, "commit_stats": vstats,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bcts_shadow")
    ap.add_argument("--games", type=int, default=3)
    ap.add_argument("--seed-base", type=int, default=43000)
    ap.add_argument("--ckpt", default=R3_CKPT)
    ap.add_argument("--out-dir", default="artifacts/task21_bcts_shadow")
    args = ap.parse_args(argv)
    decks = ["l4_goblin_drill", "l4_gy_huts_poison", "l4_bowler_gs_ram", "l4_pekka_bridge"]
    specs = [{"seed": args.seed_base + i, "seat": i % 2, "deck": decks[i % len(decks)],
              "decision_ms": 500} for i in range(args.games)]
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {"task": "21-bcts-shadow", "ckpt": args.ckpt, "games": args.games,
           "seed_base": args.seed_base, "mode": "shadow-only (no action influence)",
           "ot_only": True, "top_k": 3, "depth": 2}
    write_run_config_json(out_dir / "run_config.json", cfg)
    results = []
    cache: dict[str, Any] = {}
    for spec in specs:
        cache.clear()  # branch env is deck/seat-specific; rebuild per game
        r = run_shadow_game(spec, ckpt=args.ckpt, branch_env_cache=cache)
        results.append(r)
        print(f"seed={r['seed']} win={r['win']} plays={r['plays']} OT-shadow events={r['ot_shadow_events']} "
              f"divergences={r['divergences']} shadow_p99={r['shadow_latency_ms']['p99']}ms", flush=True)
    agg_lat: list[float] = []
    for r in results:
        agg_lat.extend([e["tick"] * 0 for e in r["events"]])  # placeholder keep structure simple
    payload = {"run_config": cfg, "results": results,
               "totals": {
                   "games": len(results),
                   "ot_events": sum(r["ot_shadow_events"] for r in results),
                   "divergences": sum(r["divergences"] for r in results),
                   "shadow_p99_max_ms": max((r["shadow_latency_ms"]["p99"] or 0) for r in results) if results else None,
               }}
    out_path = out_dir / "report.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["totals"], indent=2))
    print(f"saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
