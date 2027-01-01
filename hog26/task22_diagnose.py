"""Task-22 diagnosis sprint (inference-only; no training, no live games).

Screens:
  D0 lockstep fresh-seed disaster/general for base+candidate (bridge reference
     cells are taken from the existing Step-6 gate_eval rows -- seed reuse is
     documented in diagnosis_config.json; a fresh 360-game bridge D0 would
     breach the 180-min sprint cap on its own).
  D1 anti-leak/commit-sync ablation on the gate-seed disaster subset
     (arm1 = existing gate rows candidate; arms 2-4 run here).
  D2 opponent-mode: bridge opponent sampling arm (lockstep opponent sampling
     is hardcoded argmax in protected finetune_everlight -> BLOCKER, noted).
  D3 Lava replay audit: instrumented re-runs of candidate-loss Lava seeds
     (candidate + base on identical seeds).

No protected files are edited; bridges/sim are imported read-only.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import hashlib
import io
import json
import math
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT_DEFAULT = ROOT / "artifacts" / "Everlight_OT_task22_r1" / "diagnosis"
BASE_CKPT = ROOT / "artifacts" / "Everlight_blue_league_r3" / "best_blue.pt"
CAND_CKPT = ROOT / "artifacts" / "Everlight_OT_task22_r1" / "upd_060.pt"
GATE_ROWS = ROOT / "artifacts" / "Everlight_OT_task22_r1" / "gate_eval" / "rows.jsonl"

LOCKSTEP_SEED_BASE = 910000
DISASTER_STYLES = ("drill", "lava", "siege", "graveyard")
DISASTER_ARCHS = {"Goblin Drill", "Lava Hound", "Siege (X-Bow/Mortar)",
                  "Sparky", "Graveyard", "Bridge Spam / Pekka"}
SPRINT_START = time.monotonic()


def _paired(bmap_rows, cmap_rows, keyfn):
    bmap = {keyfn(r): r for r in bmap_rows}
    cmap = {keyfn(r): r for r in cmap_rows}
    keys = sorted(set(bmap) & set(cmap), key=lambda k: str(k))
    diffs = [int(cmap[k]["win"]) - int(bmap[k]["win"]) for k in keys]
    n = len(diffs)
    if n == 0:
        return {"n_paired": 0, "delta_pp": 0.0, "ci90": [0.0, 0.0],
                "wins_base": 0, "wins_cand": 0}
    mean = sum(diffs) / n
    if n > 1:
        var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
        se = math.sqrt(var / n)
    else:
        se = 0.0
    z = 1.6448536269514722
    return {"n_paired": n, "delta_pp": round(100.0 * mean, 2),
            "ci90": [round(100.0 * (mean - z * se), 2), round(100.0 * (mean + z * se), 2)],
            "wins_base": sum(int(bmap[k]["win"]) for k in keys),
            "wins_cand": sum(int(cmap[k]["win"]) for k in keys)}


def _wr(rows):
    w = sum(int(r["win"]) for r in rows)
    n = len(rows)
    return {"n": n, "wins": w, "wr_pct": round(100.0 * w / max(1, n), 1)}


def _gate_rows():
    return [json.loads(l) for l in GATE_ROWS.read_text(encoding="utf-8").splitlines() if l.strip()]


def _gate_specs(n_per_style: int):
    """Gate-seed disaster specs (first n_per_style seeds per style, seed order).

    Spec fields come from gate rows themselves (seed/seat/deck/style) plus the
    original opponent assignment via task20_screen.build_specs (read-only).
    """
    from hog26.task20_screen import build_specs as t20_specs

    specs = t20_specs(300, seed_base=50000)
    by_style: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in specs:
        if s["opp_style"] in DISASTER_STYLES:
            by_style[s["opp_style"]].append(s)
    out = []
    for style in DISASTER_STYLES:
        out.extend(sorted(by_style[style], key=lambda x: x["seed"])[:n_per_style])
    return out


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True,
                              text=True, timeout=60).stdout.strip()
    except Exception:
        return ""


def _write_config(out_dir: Path, mode: str, extra: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "task": "Task-22 diagnosis sprint (inference-only)",
        "mode": mode,
        "base_checkpoint": str(BASE_CKPT),
        "candidate_checkpoint": str(CAND_CKPT),
        "also_inspected": ["upd_020.pt", "upd_040.pt (trajectory only if time permits)"],
        "seed_families": {"lockstep_D0_fresh": LOCKSTEP_SEED_BASE,
                          "bridge_D1_D2_D3": "gate seeds 50000+ subset (same-seed ablation "
                          "design; arm1 reuses gate_eval rows -- documented deviation from "
                          "fresh-seed D0 bridge due to 180-min cap)"},
        "disjoint_from": ["training 950000+", "training-eval 880000+", "GY audit 70000+"],
        "gate_json_unchanged": True,
        "git_head": _git("rev-parse", "HEAD"),
        "git_diff_sha16": hashlib.sha256(_git("diff").encode()).hexdigest()[:16],
        **extra,
    }
    (out_dir / "diagnosis_config.json").write_text(json.dumps(cfg, indent=2) + "\n",
                                                    encoding="utf-8")


# --------------------------------------------------------------------------
# Bridge runner (configurable wrapper; stats captured)
# --------------------------------------------------------------------------

STAT_KEYS = ["anti_leak_forced", "bridge_defense_forced", "refused_rollback",
             "hand_substituted", "pending_timeouts", "spell_event_pos_fallback",
             "building_blocked_dropped", "building_tile_nudged",
             "elixir_sanity_dropped", "refusal_commit_missed", "commit_failed",
             "commit_refused", "commit_slot_fallback", "commit_tile_approx",
             "start_failures", "act_failures"]


def _enc(env, play, team_idx):
    if play is None:
        return 0
    button = getattr(play, "button", None)
    if button is not None and bool(getattr(env.action_parser, "ability_buttons", False)):
        return int(env.action_parser.n_tile_actions) + int(button)
    gx, gy = int(play.x) // 1000, int(play.y) // 1000
    if team_idx == 1:
        gx, gy = 17 - gx, 31 - gy
    return int(env.action_parser.encode(int(play.hand_slot), gx, gy))


def _bridge_run_one(task: dict[str, Any]) -> dict[str, Any]:
    import hog26.train_ot_targeted as t22
    from hog26.firstlight_bridge import FirstLightBridge
    from hog26.fl_tournament import state_to_frame
    from hog26.league4_sim import (DEFAULT_CLIENT, HOG26_HERO_IG,
                                   make_league4_env)
    from hog26.synced_firstlight_bridge import SyncedFirstLightBridge

    seat = int(task["seat"])
    opp_seat = 1 - seat
    boss_spec = t22.DECK_POOL[str(task["deck"])]
    blue = HOG26_HERO_IG if seat == 0 else boss_spec
    red = boss_spec if seat == 0 else HOG26_HERO_IG
    decision_ms = int(task.get("decision_ms", 500))
    max_steps = int(math.ceil(315_000 / decision_ms))
    record = bool(task.get("record", False))
    env = make_league4_env(blue, red, client=DEFAULT_CLIENT,
                           command_delay_ticks=20, decision_ms=decision_ms)
    env.reset(seed=int(task["seed"]))
    t0 = time.monotonic()
    hp0_me = hp0_opp = None
    decisions = plays = 0
    win = 0
    st = env.battle_state
    events: list[dict[str, Any]] = []
    first_dmg_tick_me = first_dmg_tick_opp = None
    min_enemy_princess = 10 ** 9
    min_enemy_princess_tick = None
    enemy_princess_fell_tick = None
    first_lava_tick = None
    first_lava_elixir_opp = None
    my_building_plays: list[dict[str, Any]] = []
    my_spell_plays: list[dict[str, Any]] = []
    my_plays_log: list[dict[str, Any]] = []
    opp_plays_log: list[dict[str, Any]] = []
    stats_at_low_window = None
    me = opp = None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            arm = str(task.get("commit", "synced"))
            common = dict(team=seat, gate_bias=float(task.get("gate_bias", 0.5)),
                          anti_leak_ticks=int(task.get("anti_leak", 40)),
                          bridge_defense_ticks=0, hero_coding="off",
                          enable_hero_abilities=False)
            if arm == "synced":
                me = SyncedFirstLightBridge(str(task["me_ckpt"]), **common)
            else:
                me = FirstLightBridge(str(task["me_ckpt"]), commit_sync=False, **common)
            opp = FirstLightBridge(
                str(task["opp_ckpt"]), team=opp_seat,
                gate_bias=float(task.get("opp_gate", 0.5)),
                anti_leak_ticks=int(task.get("opp_anti_leak", 40)),
                bridge_defense_ticks=0,
                sample=(True if task.get("opp_sample") else None),
            )
            me.reset()
            opp.reset()
            for _ in range(max_steps):
                st = env.battle_state
                if hp0_me is None:
                    hp0_me = t22._tower_hp_sum_local(st, seat)
                    hp0_opp = t22._tower_hp_sum_local(st, opp_seat)
                if st.game_over:
                    break
                if record:
                    thp_opp = list(st.players[opp_seat].tower_hp)
                    thp_me = list(st.players[seat].tower_hp)
                    if first_dmg_tick_opp is None and sum(thp_opp) < (hp0_opp or 0):
                        first_dmg_tick_opp = int(st.tick)
                    if first_dmg_tick_me is None and sum(thp_me) < (hp0_me or 0):
                        first_dmg_tick_me = int(st.tick)
                    princ = min(int(thp_opp[1]), int(thp_opp[2]))
                    if princ < min_enemy_princess:
                        min_enemy_princess = princ
                        min_enemy_princess_tick = int(st.tick)
                        if princ <= 0 and enemy_princess_fell_tick is None:
                            enemy_princess_fell_tick = int(st.tick)
                    if princ < 1000 and stats_at_low_window is None:
                        stats_at_low_window = {k: int((getattr(me, "stats", {}) or {}).get(k, 0))
                                               for k in STAT_KEYS}
                fr_me = state_to_frame(env, st, seat)
                fr_opp = state_to_frame(env, st, opp_seat)
                p_me = me.step(fr_me)
                p_opp = opp.step(fr_opp)
                decisions += 1
                if record:
                    if p_opp is not None:
                        opp_plays_log.append({"tick": int(st.tick), "card": str(p_opp.card),
                                              "x": int(p_opp.x), "y": int(p_opp.y)})
                        if first_lava_tick is None and str(p_opp.card) in ("LavaHound", "Balloon"):
                            first_lava_tick = int(st.tick)
                            first_lava_elixir_opp = round(float(st.players[opp_seat].elixir_milli) / 1000.0, 2)
                    if p_me is not None:
                        rec = {"tick": int(st.tick), "card": str(p_me.card),
                               "x": int(p_me.x), "y": int(p_me.y),
                               "elixir_me": round(float(st.players[seat].elixir_milli) / 1000.0, 2)}
                        my_plays_log.append(rec)
                        if str(p_me.card) in ("Cannon", "Tesla"):
                            my_building_plays.append(rec)
                        if str(p_me.card) in ("Fireball", "Arrows", "Log", "Zap", "Poison", "Lightning", "Rocket"):
                            my_spell_plays.append(rec)
                if p_me is not None:
                    me.sent(True, p_me)
                    plays += 1
                if p_opp is not None:
                    opp.sent(True, p_opp)
                a_me = _enc(env, p_me, seat)
                a_opp = _enc(env, p_opp, opp_seat)
                env.step({"blue": a_me if seat == 0 else a_opp,
                          "red": a_opp if seat == 0 else a_me})
            st = env.battle_state
            hp1_me = t22._tower_hp_sum_local(st, seat)
            hp1_opp = t22._tower_hp_sum_local(st, opp_seat)
            win = 1 if (st.game_over and int(st.winner) == seat) else 0
            stats_me = {k: int(v) for k, v in (getattr(me, "stats", {}) or {}).items()}
    finally:
        for b in (me, opp):
            if b is not None:
                try:
                    b.close()
                except Exception:
                    pass
    out = {
        "arm": str(task.get("arm", "")), "seed": int(task["seed"]), "seat": seat,
        "opp_style": str(task.get("opp_style", "")), "deck": str(task["deck"]),
        "win": int(win), "ticks": int(st.tick),
        "crowns_ours": int(st.players[seat].crowns),
        "crowns_opp": int(st.players[opp_seat].crowns),
        "net_dmg": int(((hp0_opp or 0) - hp1_opp) - ((hp0_me or 0) - hp1_me)),
        "decisions": decisions, "plays": plays,
        "bridge_stats": stats_me,
        "seconds": round(time.monotonic() - t0, 1),
    }
    if record:
        out["audit"] = {
            "first_damage_tick_on_enemy": first_dmg_tick_opp,
            "first_damage_tick_on_me": first_dmg_tick_me,
            "min_enemy_princess_hp": (None if min_enemy_princess >= 10 ** 9 else min_enemy_princess),
            "min_enemy_princess_tick": min_enemy_princess_tick,
            "enemy_princess_fell_tick": enemy_princess_fell_tick,
            "enemy_lt1000_reached": bool(min_enemy_princess < 1000),
            "enemy_lt1000_converted": bool(enemy_princess_fell_tick is not None),
            "first_lava_balloon_tick": first_lava_tick,
            "opp_elixir_at_first_lava": first_lava_elixir_opp,
            "my_building_plays": my_building_plays,
            "my_spell_plays": my_spell_plays,
            "my_first_10_plays": my_plays_log[:10],
            "opp_first_10_plays": opp_plays_log[:10],
            "n_my_plays": len(my_plays_log), "n_opp_plays": len(opp_plays_log),
            "lava_plays_by_opp": sum(1 for p in opp_plays_log if p["card"] == "LavaHound"),
            "balloon_plays_by_opp": sum(1 for p in opp_plays_log if p["card"] == "Balloon"),
            "stats_at_enemy_lt1000": stats_at_low_window,
        }
    return out


def _run_tasks(tasks, workers, on_row, label):
    rows = []
    t0 = time.monotonic()
    if workers and workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=int(workers)) as ex:
            for i, r in enumerate(ex.map(_bridge_run_one, tasks, chunksize=1), 1):
                rows.append(r)
                on_row(r)
                if i % 25 == 0 or i == len(tasks):
                    print(f"  [{label}] {i}/{len(tasks)} ({time.monotonic()-t0:.0f}s) "
                          f"seed={r['seed']} win={r['win']}", flush=True)
    else:
        for i, t in enumerate(tasks, 1):
            r = _bridge_run_one(t)
            rows.append(r)
            on_row(r)
            print(f"  [{label}] {i}/{len(tasks)} seed={r['seed']} win={r['win']}", flush=True)
    return rows


def _spec_key(r):
    return (int(r["seed"]), int(r["seat"]), str(r["opp_style"]), str(r["deck"]))


# --------------------------------------------------------------------------
# D0 lockstep (fresh seeds) + bridge reference from gate rows
# --------------------------------------------------------------------------

def run_d0(args, out_dir):
    import hog26.train_ot_targeted as t22
    import torch

    _write_config(out_dir, "d0-lockstep", {"lockstep_seed_base": LOCKSTEP_SEED_BASE})
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    opp_models = t22._load_opp_models(device)
    from hog26.diag_matchup_profile import classify_archetype
    from hog26.league4_sim import HOG26_HERO_IG

    def build_specs(kind):
        specs = []
        if kind == "disaster":
            decks = [n for n, d in t22.DECK_POOL.items()
                     if classify_archetype(d.cards) in DISASTER_ARCHS]
            per = max(1, round(args.d0_disaster_n / len(decks)))
            idx = 0
            for dn in decks:
                for j in range(per):
                    seat = j % 2
                    specs.append({"deck": dn, "seed": LOCKSTEP_SEED_BASE + idx,
                                  "seat": seat, "delta": 0.0, "cell": dn})
                    idx += 1
            return specs[:args.d0_disaster_n]
        decks = list(t22.DECK_POOL.keys())
        per = max(1, round(args.d0_general_n / len(decks)))
        idx = 0
        specs = []
        for dn in decks:
            for j in range(per):
                specs.append({"deck": dn, "seed": LOCKSTEP_SEED_BASE + 5000 + idx,
                              "seat": j % 2, "delta": 1.0, "cell": dn})
                idx += 1
        return specs[:args.d0_general_n]

    def run_lockstep(ckpt_path, cell_specs, kind):
        tpl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = tpl["model_state_dict"] if "model_state_dict" in tpl else tpl
        model = t22.fe.load_model(device, sd)
        model.eval()
        results = []
        B = 12
        for start in range(0, len(cell_specs), B):
            chunk = cell_specs[start:start + B]
            tel: dict[int, dict[str, Any]] = {}
            specs = []
            for li, cs in enumerate(chunk):
                boss = t22.DECK_POOL[cs["deck"]]
                seat = int(cs["seat"])
                opp_seat = 1 - seat
                b_d = HOG26_HERO_IG if seat == 0 else boss
                r_d = boss if seat == 0 else HOG26_HERO_IG

                def _f(dms, _b=b_d, _r=r_d, _os=opp_seat, _k=li, _tel=tel, _dl=float(cs["delta"])):
                    return t22._make_env(_b, _r, _os, DEFAULT_CLIENT_, dms, _dl,
                                         telemetry=_tel, tkey=_k)

                specs.append({"policy_key": "v80", "opp_kind": f"v80:{cs['deck']}",
                              "dname": cs["deck"],
                              "deck_pair": [list(b_d.cards), list(r_d.cards)],
                              "seat": seat, "decision_ms": 500,
                              "seed": int(cs["seed"]), "env_factory": _f})
            lanes = t22.fe._lockstep_games(
                model, agent_mode="greedy", agent_gate_bias=0.5, opp_gate_bias=0.5,
                capture=False, opp_models=opp_models, specs=specs, device=device,
                decision_ms=500, max_sim_seconds=float(args.max_sim_seconds),
                anchor_model=None, anchor_shared=False, cache_encoded=False,
                trunk_dtype=None)
            for li, (cs, lane) in enumerate(zip(chunk, lanes)):
                results.append({
                    "seed": int(cs["seed"]), "seat": int(cs["seat"]),
                    "deck": cs["deck"], "cell_kind": kind,
                    "archetype": classify_archetype(t22.DECK_POOL[cs["deck"]].cards),
                    "win": 1 if lane.get("won") else 0,
                    "plays": dict(lane.get("plays", {})),
                })
            print(f"  [d0-lockstep {kind}] {min(start+B, len(cell_specs))}/{len(cell_specs)} "
                  f"({time.monotonic()-SPRINT_START:.0f}s sprint)", flush=True)
        return results

    from hog26.league4_sim import DEFAULT_CLIENT as DEFAULT_CLIENT_
    out: dict[str, Any] = {"task": "D0 harness gap", "device": device,
                           "lockstep_seed_base": LOCKSTEP_SEED_BASE}
    cells: dict[str, Any] = {}
    for kind, n in (("disaster", args.d0_disaster_n), ("general", args.d0_general_n)):
        cs = build_specs(kind)
        base_rows = run_lockstep(BASE_CKPT, cs, kind)
        cand_rows = run_lockstep(CAND_CKPT, cs, kind)
        key = lambda r: (int(r["seed"]), int(r["seat"]), str(r["deck"]))
        cells[f"lockstep_{kind}"] = {
            "base": _wr(base_rows), "candidate": _wr(cand_rows),
            "paired": _paired(base_rows, cand_rows, key),
            "by_archetype": {a: {"base": _wr([r for r in base_rows if r["archetype"] == a]),
                                 "candidate": _wr([r for r in cand_rows if r["archetype"] == a]),
                                 "paired": _paired([r for r in base_rows if r["archetype"] == a],
                                                   [r for r in cand_rows if r["archetype"] == a], key)}
                             for a in sorted({r["archetype"] for r in cand_rows})},
        }
    out["cells"] = cells
    # Bridge reference: existing gate rows (documented seed reuse)
    grows = _gate_rows()
    for kind, styles in (("disaster", set(DISASTER_STYLES)), ("general", {"v80_050", "v80_080"})):
        br = [r for r in grows if r["arm"] == "base_r3" and r["opp_style"] in styles]
        cr = [r for r in grows if r["arm"] == "candidate" and r["opp_style"] in styles]
        cells[f"bridge_gate_{kind}"] = {
            "base": _wr(br), "candidate": _wr(cr),
            "paired": _paired(br, cr, _spec_key),
            "by_style": {s: {"base": _wr([r for r in br if r["opp_style"] == s]),
                             "candidate": _wr([r for r in cr if r["opp_style"] == s]),
                             "paired": _paired([r for r in br if r["opp_style"] == s],
                                               [r for r in cr if r["opp_style"] == s], _spec_key)}
                         for s in sorted(styles)},
            "note": "gate seeds 50000+ reused as bridge reference (see diagnosis_config)",
        }
    # Gap summary
    gap = {}
    for kind in ("disaster", "general"):
        lk = cells[f"lockstep_{kind}"]["paired"]["delta_pp"]
        bk = cells[f"bridge_gate_{kind}"]["paired"]["delta_pp"]
        gap[kind] = {"lockstep_delta_pp": lk, "bridge_delta_pp": bk,
                     "harness_gap_pp": round(lk - bk, 2)}
    out["gap_summary"] = gap
    (out_dir / "harness_gap.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[d0] gap={gap} -> harness_gap.json", flush=True)
    return 0


# --------------------------------------------------------------------------
# D1 ablation + D2 sampled opponent
# --------------------------------------------------------------------------

def _ablation_tasks(args, arm_name, anti_leak, commit, opp_sample=False, per_style=None):
    specs = _gate_specs(int(per_style) if per_style is not None else int(args.d1_per_style))
    cand = str(CAND_CKPT.resolve())
    tasks = []
    for s in specs:
        tasks.append({
            "arm": arm_name, "me_ckpt": cand, "opp_ckpt": str(s["opp_ckpt"]),
            "opp_gate": float(s["opp_gate"]), "gate_bias": 0.5,
            "anti_leak": int(anti_leak), "commit": commit,
            "opp_sample": bool(opp_sample),
            "seat": int(s["seat"]), "deck": str(s["deck"]),
            "opp_style": str(s["opp_style"]), "seed": int(s["seed"]),
            "decision_ms": 500,
        })
    return tasks


def run_d1(args, out_dir):
    _write_config(out_dir, "d1-ablation", {"d1_per_style": args.d1_per_style})
    specs = _gate_specs(int(args.d1_per_style))
    keys = {_spec_key(s) for s in specs}
    grows = _gate_rows()
    arm1 = [r for r in grows if r["arm"] == "candidate" and _spec_key(r) in keys]
    arms = {"arm1_live_matched_synced_al40": arm1}
    for name, al, commit in (("arm2_synced_al0", 0, "synced"),
                             ("arm3_stock_al40", 40, "stock"),
                             ("arm4_stock_al0", 0, "stock")):
        rows_path = out_dir / f"d1_{name}_rows.jsonl"
        if rows_path.is_file():
            rows_path.unlink()
        rows: list[dict[str, Any]] = []

        def _rec(r, _rows=rows, _p=rows_path):
            _rows.append(r)
            with _p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(r) + "\n")
                fh.flush()

        print(f"[d1] {name}: {len(specs)} games", flush=True)
        arms[name] = _run_tasks(_ablation_tasks(args, name, al, commit), int(args.workers),
                                _rec, f"d1-{name}")

    def stats_sum(rows, keys_wanted):
        tot = Counter()
        for r in rows:
            st = r.get("bridge_stats") or {}
            for k in keys_wanted:
                tot[k] += int(st.get(k, 0))
        return {k: int(tot.get(k, 0)) for k in keys_wanted}

    out = {"task": "D1 anti-leak/commit-sync ablation (candidate only)",
           "arms": {}, "specs": len(specs),
           "note": "arm1 = existing gate rows on identical specs (no re-run)"}
    for name, rows in arms.items():
        dis = rows
        lava = [r for r in rows if r["opp_style"] == "lava"]
        cell = {"overall_disaster": _wr(dis), "lava": _wr(lava),
                "by_style": {s: _wr([r for r in rows if r["opp_style"] == s])
                             for s in DISASTER_STYLES}}
        if name != "arm1_live_matched_synced_al40":
            cell["vs_arm1_paired"] = _paired(arm1, rows, _spec_key)
            cell["vs_arm1_lava_paired"] = _paired([r for r in arm1 if r["opp_style"] == "lava"],
                                                 lava, _spec_key)
        out["arms"][name] = cell
    out["stats_totals"] = {name: stats_sum(rows, STAT_KEYS) for name, rows in arms.items()}
    (out_dir / "antileak_ablation.json").write_text(json.dumps(out, indent=2) + "\n",
                                                    encoding="utf-8")
    print(f"[d1] done -> antileak_ablation.json", flush=True)
    return 0


def run_d2(args, out_dir):
    _write_config(out_dir, "d2-opponent-mode",
                  {"blocker": "lockstep opponent sampling unsupported: _lockstep_games "
                              "hardcodes BatchedPolicy(mode='argmax') opp groups in "
                              "protected hog26/finetune_everlight.py"})
    # Bridge sampled-opponent arm, agent in arm4 config (stock, anti-leak 0),
    # same gate disaster specs; compare vs D1 arm4 (opp greedy) if present,
    # else vs arm1 gate rows.
    specs = _gate_specs(int(args.d2_per_style))
    rows_path = out_dir / "d2_bridge_sampled_opp_rows.jsonl"
    if rows_path.is_file():
        rows_path.unlink()
    rows: list[dict[str, Any]] = []

    def _rec(r):
        rows.append(r)
        with rows_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(r) + "\n")
            fh.flush()

    tasks = _ablation_tasks(args, "bridge_sampled_opp", 0, "stock", opp_sample=True,
                            per_style=int(args.d2_per_style))
    print(f"[d2] bridge sampled-opp games={len(tasks)}", flush=True)
    _run_tasks(tasks, int(args.workers), _rec, "d2")

    def _load(p):
        pp = out_dir / p
        if not pp.is_file():
            return []
        return [json.loads(l) for l in pp.read_text(encoding="utf-8").splitlines() if l.strip()]

    arm4 = _load("d1_arm4_stock_al0_rows.jsonl")
    grows = _gate_rows()
    gkeys = {_spec_key(r) for r in rows}
    arm1 = [r for r in grows if r["arm"] == "candidate" and _spec_key(r) in gkeys]
    ref_name, ref = ("d1_arm4_opp_greedy", arm4) if arm4 else ("gate_arm1_opp_greedy_bridge", arm1)
    out = {
        "task": "D2 opponent-mode (bridge sampled opp vs greedy opp)",
        "lockstep_sampling_blocker": "finetune_everlight._lockstep_games hardcodes "
                                     "opp BatchedPolicy(mode='argmax'); sampling would "
                                     "require protected edit -> BLOCKER for that arm",
        "sampled_opp": _wr(rows),
        "sampled_opp_lava": _wr([r for r in rows if r["opp_style"] == "lava"]),
        "reference": ref_name, "reference_wr": _wr(ref),
        "paired_sampled_vs_ref": _paired(ref, rows, _spec_key),
        "note": "agent config stock/anti-leak0 in sampled arm; reference arm4 identical "
                "agent config with greedy opp (cleanest A/B) when available",
    }
    (out_dir / "opponent_mode.json").write_text(json.dumps(out, indent=2) + "\n",
                                                encoding="utf-8")
    print(f"[d2] sampled WR={out['sampled_opp']} paired={out['paired_sampled_vs_ref']} "
          f"-> opponent_mode.json", flush=True)
    return 0


# --------------------------------------------------------------------------
# D3 Lava replay audit
# --------------------------------------------------------------------------

def run_d3(args, out_dir):
    _write_config(out_dir, "d3-lava-audit", {"n_seeds": int(args.d3_n)})
    grows = _gate_rows()
    lava_cand = [r for r in grows if r["opp_style"] == "lava" and r["arm"] == "candidate"]
    base_by = {(int(r["seed"]), int(r["seat"])): r for r in grows
               if r["opp_style"] == "lava" and r["arm"] == "base_r3"}
    losses = sorted([r for r in lava_cand if int(r["win"]) == 0], key=lambda r: int(r["seed"]))
    chosen = losses[: int(args.d3_n)]
    tasks = []
    for r in chosen:
        for arm_name, ckpt in (("candidate", CAND_CKPT), ("base_r3", BASE_CKPT)):
            tasks.append({
                "arm": arm_name, "me_ckpt": str(Path(ckpt).resolve()),
                "opp_ckpt": str(r.get("opp_ckpt", "")) or _v80(), "opp_gate": 0.5,
                "gate_bias": 0.5, "anti_leak": 40, "commit": "synced",
                "seat": int(r["seat"]), "deck": "lava_live",
                "opp_style": "lava", "seed": int(r["seed"]),
                "decision_ms": 500, "record": True,
            })
    rows_path = out_dir / "d3_lava_rows.jsonl"
    if rows_path.is_file():
        rows_path.unlink()
    rows: list[dict[str, Any]] = []

    def _rec(r):
        rows.append(r)
        with rows_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(r) + "\n")
            fh.flush()

    print(f"[d3] {len(tasks)} instrumented Lava games", flush=True)
    _run_tasks(tasks, int(args.workers), _rec, "d3-lava")

    def summ(rs):
        lt = [r for r in rs if r.get("audit", {}).get("enemy_lt1000_reached")]
        cv = [r for r in rs if r.get("audit", {}).get("enemy_lt1000_converted")]
        return {
            "games": len(rs), "wins": sum(int(r["win"]) for r in rs),
            "enemy_lt1000_reached": len(lt), "converted": len(cv),
            "mean_min_enemy_princess_hp": round(
                sum(r["audit"]["min_enemy_princess_hp"] or 3052 for r in rs) / max(1, len(rs)), 1),
            "mean_first_damage_tick_on_me": _mean([r["audit"]["first_damage_tick_on_me"] for r in rs]),
            "mean_first_damage_tick_on_enemy": _mean([r["audit"]["first_damage_tick_on_enemy"] for r in rs]),
            "mean_first_lava_tick": _mean([r["audit"]["first_lava_balloon_tick"] for r in rs]),
            "mean_opp_elixir_at_first_lava": _mean([r["audit"]["opp_elixir_at_first_lava"] for r in rs]),
            "mean_my_building_plays": round(sum(len(r["audit"]["my_building_plays"]) for r in rs) / max(1, len(rs)), 2),
            "mean_my_spell_plays": round(sum(len(r["audit"]["my_spell_plays"]) for r in rs) / max(1, len(rs)), 2),
            "mean_lava_plays_by_opp": round(sum(r["audit"]["lava_plays_by_opp"] for r in rs) / max(1, len(rs)), 2),
            "stats_totals": {k: sum(int((r.get("bridge_stats") or {}).get(k, 0)) for r in rs)
                             for k in STAT_KEYS},
        }

    cand = [r for r in rows if r["arm"] == "candidate"]
    base = [r for r in rows if r["arm"] == "base_r3"]
    out = {
        "task": "D3 Lava replay audit (instrumented re-runs of gate candidate-loss seeds)",
        "seeds": [int(r["seed"]) for r in chosen],
        "candidate_losses_summary": summ(cand),
        "base_same_seeds_summary": summ(base),
        "paired": _paired(base, cand, _spec_key),
        "per_game": [{"seed": r["seed"], "seat": r["seat"], "arm": r["arm"],
                      "win": r["win"], "net_dmg": r["net_dmg"],
                      "min_enemy_princess_hp": r["audit"]["min_enemy_princess_hp"],
                      "min_enemy_princess_tick": r["audit"]["min_enemy_princess_tick"],
                      "converted": r["audit"]["enemy_lt1000_converted"],
                      "first_dmg_me": r["audit"]["first_damage_tick_on_me"],
                      "first_dmg_enemy": r["audit"]["first_damage_tick_on_enemy"],
                      "first_lava_tick": r["audit"]["first_lava_balloon_tick"],
                      "opp_el_at_lava": r["audit"]["opp_elixir_at_first_lava"],
                      "building_plays": r["audit"]["my_building_plays"],
                      "spell_plays": r["audit"]["my_spell_plays"],
                      "stats": {k: int((r.get("bridge_stats") or {}).get(k, 0)) for k in STAT_KEYS},
                      } for r in rows],
    }
    (out_dir / "lava_audit.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[d3] cand {out['candidate_losses_summary']} base {out['base_same_seeds_summary']}",
          flush=True)
    return 0


def _mean(vals):
    v = [x for x in vals if x is not None]
    return round(sum(v) / len(v), 1) if v else None


def _v80():
    from hog26.eval_league4 import V80_CKPT
    return V80_CKPT


# --------------------------------------------------------------------------
# Report assembly
# --------------------------------------------------------------------------

def run_report(args, out_dir):
    def load(name):
        p = out_dir / name
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

    gap = load("harness_gap.json")
    abl = load("antileak_ablation.json")
    opp = load("opponent_mode.json")
    lava = load("lava_audit.json")

    h1 = h2 = False
    h1_detail = h2_detail = "not run"
    if abl:
        a1 = abl["arms"]["arm1_live_matched_synced_al40"]
        best_rec = None
        for name in ("arm2_synced_al0", "arm3_stock_al40", "arm4_stock_al0"):
            cell = abl["arms"].get(name)
            if not cell:
                continue
            p = cell.get("vs_arm1_paired", {})
            pl = cell.get("vs_arm1_lava_paired", {})
            rec = (p.get("delta_pp", 0) >= 10.0 and pl.get("delta_pp", 0) >= 15.0)
            h1_detail = (f"{name}: disaster {p.get('delta_pp')}pp lava {pl.get('delta_pp')}pp")
            if rec:
                h1 = True
                best_rec = h1_detail
        if h1:
            h1_detail = f"CONFIRMED via {best_rec}"
    if opp:
        p = opp.get("paired_sampled_vs_ref", {})
        h2_detail = f"sampled-opp vs ref paired delta {p.get('delta_pp')}pp"
        # H2 direction: opponent-mode change recovers candidate performance.
        # Sampled-opp arm is the change; recovery = sampled WR >> greedy ref.
        if p.get("delta_pp", 0) >= 10.0:
            h2 = True
            h2_detail += " CONFIRMED (>=+10pp)"
    h3 = bool(not h1 and not h2 and lava)
    if h3:
        cs = lava["candidate_losses_summary"]
        bs = lava["base_same_seeds_summary"]
        h3_detail = (f"candidate losses: lt1000 reached {cs['enemy_lt1000_reached']}/"
                     f"{cs['games']} converted {cs['converted']}; mean first-damage-on-me "
                     f"tick {cs['mean_first_damage_tick_on_me']} vs base "
                     f"{bs['mean_first_damage_tick_on_me']}")
    else:
        h3_detail = "n/a (H1/H2 evaluated first)"
    recommendable = bool((h1 or h2))
    lines = []
    lines.append("# Task-22 Diagnosis Report (inference-only)\n")
    lines.append(f"Base `{BASE_CKPT}` vs candidate `{CAND_CKPT}`. "
                 f"Gate result was FAIL (pooled −4.0pp). No training, no live games.\n")
    if gap:
        lines.append("## D0 harness gap\n")
        for kind in ("disaster", "general"):
            g = gap["gap_summary"].get(kind, {})
            lines.append(f"- {kind}: lockstep Δ {g.get('lockstep_delta_pp')}pp vs "
                         f"bridge Δ {g.get('bridge_delta_pp')}pp → harness gap "
                         f"{g.get('harness_gap_pp')}pp")
        lines.append("- Bridge reference cells reuse gate_eval rows (documented in "
                     "diagnosis_config.json).\n")
    if abl:
        lines.append("## D1 anti-leak/commit-sync ablation (candidate, disaster)\n")
        for name, cell in abl["arms"].items():
            v = cell.get("vs_arm1_paired")
            lines.append(f"- {name}: WR {cell['overall_disaster']['wr_pct']}% "
                         f"(lava {cell['lava']['wr_pct']}%)" +
                         (f", vs arm1 Δ {v['delta_pp']}pp" if v else ""))
        st = abl.get("stats_totals", {})
        for name, s in st.items():
            lines.append(f"  - {name} stats: anti_leak_forced={s.get('anti_leak_forced')} "
                         f"refused_rollback={s.get('refused_rollback')} "
                         f"hand_substituted={s.get('hand_substituted')} "
                         f"pending_timeouts={s.get('pending_timeouts')} "
                         f"spell_fallback={s.get('spell_event_pos_fallback')}")
        lines.append("")
    if opp:
        lines.append("## D2 opponent mode\n")
        if opp.get("sampled_opp"):
            lines.append(f"- sampled-opp WR {opp['sampled_opp']['wr_pct']}% vs "
                         f"{opp['reference']} {opp['reference_wr']['wr_pct']}%; "
                         f"paired Δ {opp['paired_sampled_vs_ref'].get('delta_pp')}pp")
        else:
            lines.append(f"- status: {opp.get('status','n/a')} — {opp.get('bridge_sampled_arm','')}")
        lines.append(f"- Lockstep opp-sampling BLOCKER: {opp.get('lockstep_sampling_blocker','')}\n")
    if lava:
        cs = lava["candidate_losses_summary"]
        bs = lava["base_same_seeds_summary"]
        lines.append("## D3 Lava mechanism\n")
        lines.append(f"- Candidate losses (n={cs['games']}): enemy <1000 reached "
                     f"{cs['enemy_lt1000_reached']}, converted {cs['converted']}; "
                     f"building plays/g {cs['mean_my_building_plays']}, spell plays/g "
                     f"{cs['mean_my_spell_plays']}; first damage on-me tick "
                     f"{cs['mean_first_damage_tick_on_me']} (base same seeds "
                     f"{bs['mean_first_damage_tick_on_me']}), on-enemy "
                     f"{cs['mean_first_damage_tick_on_enemy']} (base "
                     f"{bs['mean_first_damage_tick_on_enemy']}).")
        lines.append(f"- Opp first Lava/Balloon at tick {cs['mean_first_lava_tick']} "
                     f"with {cs['mean_opp_elixir_at_first_lava']} elixir (base games: "
                     f"{bs['mean_first_lava_tick']}). Stats candidate: "
                     f"{cs['stats_totals']}\n")
    lines.append("## Verdicts\n")
    lines.append(f"- H1 (wrapper suppression): {'CONFIRMED' if h1 else 'not confirmed'} — {h1_detail}")
    lines.append(f"- H2 (opponent mode): {'CONFIRMED' if h2 else 'not confirmed'} — {h2_detail}")
    lines.append(f"- H3 (policy-level errors): {'supported' if h3 else 'not invoked'} — {h3_detail}")
    lines.append("")
    if recommendable:
        lines.append("## Recommendation: TASK22B_BRIDGE_IN_LOOP (conditional)\n")
        lines.append("H1/H2 confirmed. Before any training: verify bridge-in-the-loop "
                     "rollouts need no protected edits and cost ≤2× lockstep, and write a "
                     "new pre-registered gate. (Cost/blocker verification is a separate "
                     "owner-approved step; this sprint was inference-only.)")
    else:
        lines.append("## Recommendation: STOP_TRAINING\n")
        lines.append("Neither H1 nor H2 recovered performance at threshold; keep r3 as "
                     "live default. (Lockstep opp-sampling remains BLOCKER-documented.)")
    lines.append("")
    report_md = "\n".join(lines)
    (out_dir / "DIAGNOSIS_REPORT.md").write_text(report_md, encoding="utf-8")
    print(report_md)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hog26.task22_diagnose")
    ap.add_argument("--d0", action="store_true")
    ap.add_argument("--d1", action="store_true")
    ap.add_argument("--d2", action="store_true")
    ap.add_argument("--d3", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--out-dir", default=str(OUT_DEFAULT))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--d0-disaster-n", type=int, default=120)
    ap.add_argument("--d0-general-n", type=int, default=60)
    ap.add_argument("--d1-per-style", type=int, default=30)
    ap.add_argument("--d2-per-style", type=int, default=15)
    ap.add_argument("--d3-n", type=int, default=10)
    ap.add_argument("--max-sim-seconds", type=float, default=315.0)
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    rc = 0
    if args.d0:
        rc = run_d0(args, out_dir)
    elif args.d1:
        rc = run_d1(args, out_dir)
    elif args.d2:
        rc = run_d2(args, out_dir)
    elif args.d3:
        rc = run_d3(args, out_dir)
    elif args.report:
        rc = run_report(args, out_dir)
    else:
        ap.print_help()
        return 2
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
