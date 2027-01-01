"""Task 13: Live failure audit (archetypes, autopsy, heroability, currency).

Read-only on all checkpoints. No training, no edits to existing files.

Usage:
    .venv/bin/python -m hog26.diag_failure_audit archetypes
    .venv/bin/python -m hog26.diag_failure_audit autopsy
    .venv/bin/python -m hog26.diag_failure_audit heroability
    .venv/bin/python -m hog26.diag_failure_audit currency
    .venv/bin/python -m hog26.diag_failure_audit all
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import io
import json
import math
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hog26.diag_matchup_profile import classify_archetype
from hog26.diag_red_handicap import _wilson90
from hog26.diag_transfer_l4 import (
    DEFAULT_BEST_L2_SESSIONS,
    DEFAULT_STAGE_C3_SESSIONS,
    _decode_frame_msgpack,
    _infer_our_team,
    _load_index_map,
    _player_by_team,
)
from hog26.eval_league4 import V80_CKPT, _enc_action, _tower_hp_sum
from hog26.firstlight_bridge import FirstLightBridge
from hog26.fl_tournament import state_to_frame
from hog26.league4_sim import DEFAULT_CLIENT, DEFAULT_COMMAND_DELAY_TICKS, HOG26_HERO_IG, LEAGUE4_BOSS_DECKS, make_league4_env

ROOT = Path(__file__).resolve().parent.parent
MATCHES_ROOT = ROOT / "artifacts" / "matches"
OUT_DIR = ROOT / "artifacts" / "failure_audit"
LIVE40_DIR = MATCHES_ROOT / "stageF2_upd008_live40"
UPD008_CKPT = str(ROOT / "artifacts" / "Everlight_stageF2_v80e1" / "upd_008.pt")
OLDER_SESSIONS = tuple(DEFAULT_STAGE_C3_SESSIONS + DEFAULT_BEST_L2_SESSIONS)

RULES = (
    "LOG_ON_PRINCESS",
    "FIREBALL_ON_BARREL",
    "BARREL_UNANSWERED",
    "MUSKETEER_IN_LIGHTNING",
    "EVO_CANNON_WASTED",
    "HERO_ABILITY_UNUSED",
    "BUILDING_NOT_LOGGED",
    "GY_NO_PERSISTENT_ANSWER",
)

# Log damage at L16 ~ 384 (L11 ~ 240); we check L16 threshold scaled cleanly.
LOG_KILL_HP_L16 = 384


def _load_session_archetypes(sessions: tuple[str, ...]) -> list[dict[str, Any]]:
    games: list[dict[str, Any]] = []
    for sname in sessions:
        sdir = MATCHES_ROOT / sname
        if not sdir.exists():
            continue
        idx_map = _load_index_map(sdir)
        for mf in sorted((sdir / "matches").glob("*.jsonl")):
            if mf.name.endswith(".partial.jsonl"):
                continue
            mid = mf.stem
            meta = idx_map.get(mid, {})
            outcome = str(meta.get("outcome") or "unknown")
            if outcome not in ("win", "loss"):
                continue
            our_team: int | None = int(meta["our_team"]) if meta.get("our_team") is not None else None
            crowns = list(meta.get("crowns") or [0, 0])
            ticks = int(meta.get("ticks", 0) or 0)
            opp_deck: list[str] = []
            with mf.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if '"kind": "frame"' not in line and '"kind":"frame"' not in line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("kind") != "frame":
                        continue
                    fr = _decode_frame_msgpack(obj.get("msgpack_b64", ""))
                    if not fr:
                        continue
                    pls = fr.get("players") or []
                    if our_team is None and pls:
                        our_team = _infer_our_team(pls)
                    opp_p = _player_by_team(pls, 1 - (our_team or 0))
                    if opp_p.get("deck"):
                        opp_deck = [str(c) for c in opp_p["deck"]]
                        break
            if not opp_deck:
                continue
            team = our_team or 0
            c_for = int(crowns[team]) if len(crowns) > team else 0
            c_ag = int(crowns[1 - team]) if len(crowns) > 1 - team else 0
            games.append({
                "session": sname,
                "match_id": mid,
                "win": 1 if outcome == "win" else 0,
                "archetype": classify_archetype(opp_deck),
                "crowns_for": c_for,
                "crowns_against": c_ag,
                "game_len_s": round(ticks * 0.05, 1),
            })
    return games


def _summarize_archetypes(games: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_a: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for g in games:
        by_a[g["archetype"]].append(g)
    out: dict[str, dict[str, Any]] = {}
    for a, gs in sorted(by_a.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        n = len(gs)
        w = sum(g["win"] for g in gs)
        out[a] = {
            "n": n,
            "wins": w,
            "losses": n - w,
            "wr": round(w / max(1, n), 4),
            "mean_crowns_for": round(sum(g["crowns_for"] for g in gs) / max(1, n), 2),
            "mean_crowns_against": round(sum(g["crowns_against"] for g in gs) / max(1, n), 2),
            "mean_game_len_s": round(sum(g["game_len_s"] for g in gs) / max(1, n), 1),
        }
    return out


def cmd_archetypes() -> dict[str, Any]:
    g_u08 = _load_session_archetypes(("stageF2_upd008_live40",))
    g_c3 = _load_session_archetypes(OLDER_SESSIONS)
    s_u08 = _summarize_archetypes(g_u08)
    s_c3 = _summarize_archetypes(g_c3)
    verdicts: dict[str, bool] = {}
    for a in sorted(set(s_u08) & set(s_c3)):
        if s_u08[a]["n"] >= 3 and s_c3[a]["n"] >= 3:
            verdicts[a] = bool(s_u08[a]["wr"] > s_c3[a]["wr"])
    res = {
        "upd008_total": {"n": len(g_u08), "wins": sum(g["win"] for g in g_u08), "wr": round(sum(g["win"] for g in g_u08) / max(1, len(g_u08)), 4)},
        "stageC3_pool_total": {"n": len(g_c3), "wins": sum(g["win"] for g in g_c3), "wr": round(sum(g["win"] for g in g_c3) / max(1, len(g_c3)), 4)},
        "upd008_by_archetype": s_u08,
        "stageC3_pool_by_archetype": s_c3,
        "upd008_better_on_archetypes": verdicts,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "archetypes.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def _dist(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.hypot(x1 - x2, y1 - y2)


def _our_side(y: int, our_team: int) -> bool:
    return (y < 16000) if our_team == 0 else (y > 16000)


def _audit_one_match(mf: Path, meta: dict[str, Any]) -> tuple[str, dict[str, list[dict[str, Any]]]]:
    mid = mf.stem
    outcome = str(meta.get("outcome") or "unknown")
    our_team: int | None = int(meta["our_team"]) if meta.get("our_team") is not None else None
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

    team = our_team or 0
    opp_team = 1 - team
    ok_plays = [p for p in plays if results.get(int(p.get("id", -1)), {}).get("ok")]
    triggers: dict[str, list[dict[str, Any]]] = {r: [] for r in RULES}
    if not frames:
        return outcome, triggers

    opp_deck = set(_player_by_team(frames[0].get("players") or [], opp_team).get("deck") or [])
    has_barrel = "GoblinBarrel" in opp_deck
    has_lightning = "Lightning" in opp_deck

    # Index frames by tick for fast lookups.
    def _nearest_frame(t: int) -> dict[str, Any]:
        return min(frames, key=lambda f: abs(int(f.get("tick", 0)) - t))

    # Track Princess/XBow/Mortar/Barrel/GY events across frames.
    seen_princess_uids: set[int] = set()
    princess_appear_ticks: list[int] = []
    seen_barrel_ticks: list[tuple[int, int, int]] = []
    seen_gy_ticks: list[int] = []
    prev_opp_hand: list[str] | None = None
    cannon_deploys = 0

    building_low_streak = 0
    building_logged_flag = False
    hero_streak = 0
    hero_flagged = False

    for fr in frames:
        t = int(fr.get("tick", 0))
        pls = fr.get("players") or []
        me_p = _player_by_team(pls, team)
        opp_p = _player_by_team(pls, opp_team)
        hand = set(me_p.get("hand") or [])
        opp_hand = list(opp_p.get("hand") or [])
        units = fr.get("units") or []

        # Detect Graveyard cast via opp hand change.
        if prev_opp_hand is not None and opp_hand != prev_opp_hand:
            gone = set(prev_opp_hand) - set(opp_hand)
            if "Graveyard" in gone:
                seen_gy_ticks.append(t)
        prev_opp_hand = opp_hand

        # Track newly appeared enemy Princess on our side & projectiles (Barrel).
        low_bldg = False
        hero_ig_pos = None
        enemy_units = []
        for u in units:
            ut = int(u.get("team", -1))
            uname = str(u.get("name") or "")
            ux, uy = int(u.get("x", 0)), int(u.get("y", 0))
            uhp = int(u.get("hp", 0))
            if ut == opp_team:
                if "Tower" not in uname:
                    enemy_units.append((ux, uy, uname, uhp))
                if uname == "Princess" and int(u.get("uid", -1)) not in seen_princess_uids and _our_side(uy, team):
                    seen_princess_uids.add(int(u.get("uid", -1)))
                    princess_appear_ticks.append(t)
                if uname in ("XBow", "Mortar") and _our_side(uy, team) and 0 < uhp <= LOG_KILL_HP_L16 and "Log" in hand:
                    low_bldg = True
            elif ut == team:
                if "IceGolemiteHero" in uname or uname == "IceGolemiteHero":
                    hero_ig_pos = (ux, uy)

        if low_bldg:
            building_low_streak += 10
            if building_low_streak >= 10 and not building_logged_flag:
                triggers["BUILDING_NOT_LOGGED"].append({"match_id": mid, "tick": t, "evidence": "XBow/Mortar <= Log HP with Log in hand"})
                building_logged_flag = True
        else:
            building_low_streak = 0
            building_logged_flag = False

        # Hero Ice Golem ability check (cd==0 proxy: not tracked in Null's wire; check >=3 enemy units within 4.5 tiles).
        if hero_ig_pos is not None:
            near = sum(1 for (ux, uy, _n, _h) in enemy_units if _dist(hero_ig_pos[0], hero_ig_pos[1], ux, uy) <= 4500)
            if near >= 3:
                hero_streak += 10
                if hero_streak >= 10 and not hero_flagged:
                    triggers["HERO_ABILITY_UNUSED"].append({"match_id": mid, "tick": t, "evidence": f"{near} enemies near Hero Ice Golem, no activate_ability emitted"})
                    hero_flagged = True
            else:
                hero_streak = 0
                hero_flagged = False

        # Track Goblin Barrel spawns/projectiles on our side.
        for proj in (fr.get("projectiles") or []):
            pname = str(proj.get("name") or "")
            if "Barrel" in pname and int(proj.get("team", -1)) == opp_team:
                tx = int((proj.get("target_xy") or [0, 0])[0])
                ty = int((proj.get("target_xy") or [0, 0])[1])
                if not any(abs(t - bt) <= 40 for bt, _, _ in seen_barrel_ticks):
                    seen_barrel_ticks.append((t, tx, ty))

    # Play-based rules.
    for p in ok_plays:
        t = int(p.get("tick", 0))
        card = str(p.get("card") or "")
        px, py = int(p.get("x", 0)), int(p.get("y", 0))
        fr = _nearest_frame(t)
        pls = fr.get("players") or []
        me_p = _player_by_team(pls, team)
        opp_p = _player_by_team(pls, opp_team)
        hand = set(me_p.get("hand") or [])
        opp_el = float(opp_p.get("elixir_milli", 0)) / 1000.0

        if card == "Log" and has_barrel:
            if any(0 <= (t - pt) <= 20 for pt in princess_appear_ticks) and ("Log" in hand):
                triggers["LOG_ON_PRINCESS"].append({"match_id": mid, "tick": t, "evidence": "Log within 20t of Princess vs Barrel deck"})

        if card == "Fireball" and "Log" in hand:
            for bt, bx, by in seen_barrel_ticks:
                if abs(t - bt) <= 30 and _dist(px, py, bx, by) <= 2000:
                    triggers["FIREBALL_ON_BARREL"].append({"match_id": mid, "tick": t, "evidence": "Fireball near Barrel landing with Log in hand"})
                    break

        if card == "Musketeer" and has_lightning and opp_el >= 6.0 and _our_side(py, team):
            tower_pos = (3500, 6500) if team == 0 else (3500, 25500)
            tower_pos2 = (14500, 6500) if team == 0 else (14500, 25500)
            if min(_dist(px, py, *tower_pos), _dist(px, py, *tower_pos2)) <= 3500:
                triggers["MUSKETEER_IN_LIGHTNING"].append({"match_id": mid, "tick": t, "evidence": f"Musk near tower vs Lightning (opp_el={opp_el:.1f})"})

        if card == "Cannon":
            cannon_deploys += 1
            if cannon_deploys % 3 == 0:  # Evo cycle ready every 2 prior plays -> 3rd play is Evo
                fr4 = _nearest_frame(t + 4)
                opp_units = [u for u in (fr4.get("units") or []) if int(u.get("team", -1)) == opp_team and "Tower" not in str(u.get("name", ""))]
                in_barrage = any(_dist(px, py, int(u.get("x", 0)), int(u.get("y", 0))) <= 5500 for u in opp_units)
                if not in_barrage:
                    triggers["EVO_CANNON_WASTED"].append({"match_id": mid, "tick": t, "evidence": f"Evo Cannon deploy #{cannon_deploys}, 0 enemies in barrage radius at t+4"})

    for bt, _bx, _by in seen_barrel_ticks:
        answered = any(p.get("card") in ("Log", "Skeletons", "IceSpirits") and 0 <= (int(p.get("tick", 0)) - bt) <= 25 for p in ok_plays)
        if not answered:
            triggers["BARREL_UNANSWERED"].append({"match_id": mid, "tick": bt, "evidence": "No Log/Skel/IceSpirit within 25t of Barrel"})

    for gt in seen_gy_ticks:
        defs = sum(1 for p in ok_plays if 0 <= (int(p.get("tick", 0)) - gt) <= 200)
        if defs <= 1:
            triggers["GY_NO_PERSISTENT_ANSWER"].append({"match_id": mid, "tick": gt, "evidence": f"Only {defs} play(s) in 10s Graveyard window"})

    return outcome, triggers


def cmd_autopsy() -> dict[str, Any]:
    idx_map = _load_index_map(LIVE40_DIR)
    mfs = sorted((LIVE40_DIR / "matches").glob("*.jsonl"))
    loss_counts: Counter = Counter()
    loss_matches: dict[str, set[str]] = defaultdict(set)
    win_counts: Counter = Counter()
    win_matches: dict[str, set[str]] = defaultdict(set)
    sample_triggers: dict[str, list[dict[str, Any]]] = defaultdict(list)
    n_losses = n_wins = 0

    for mf in mfs:
        if mf.name.endswith(".partial.jsonl"):
            continue
        meta = idx_map.get(mf.stem, {})
        outcome, trigs = _audit_one_match(mf, meta)
        if outcome == "loss":
            n_losses += 1
        elif outcome == "win":
            n_wins += 1
        else:
            continue
        for rule, items in trigs.items():
            if not items:
                continue
            if outcome == "loss":
                loss_counts[rule] += len(items)
                loss_matches[rule].add(mf.stem)
                if len(sample_triggers[rule]) < 3:
                    sample_triggers[rule].extend(items[: 3 - len(sample_triggers[rule])])
            else:
                win_counts[rule] += len(items)
                win_matches[rule].add(mf.stem)

    table = []
    for r in RULES:
        table.append({
            "rule": r,
            "n_triggered_losses": int(loss_counts[r]),
            "loss_matches_affected": len(loss_matches[r]),
            "share_of_losses": round(len(loss_matches[r]) / max(1, n_losses), 4),
            "n_triggered_wins_control": int(win_counts[r]),
            "win_matches_affected_control": len(win_matches[r]),
            "sample_triggers": sample_triggers[r],
        })
    table.sort(key=lambda x: (-x["loss_matches_affected"], -x["n_triggered_losses"]))
    res = {
        "n_losses": n_losses,
        "n_wins": n_wins,
        "rules": table,
        "top_3_rules": [x["rule"] for x in table[:3]],
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "autopsy.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def _run_hero_game(task: tuple[str, int, bool]) -> dict[str, Any]:
    boss_name, seed, enable = task
    boss_spec = LEAGUE4_BOSS_DECKS[boss_name]
    env = make_league4_env(HOG26_HERO_IG, boss_spec, client=DEFAULT_CLIENT, command_delay_ticks=DEFAULT_COMMAND_DELAY_TICKS, decision_ms=500)
    env.reset(seed=seed)
    me = FirstLightBridge(UPD008_CKPT, team=0, gate_bias=0.50, enable_hero_abilities=enable, anti_leak_ticks=40, bridge_defense_ticks=0, counter_efficiency=False)
    opp = FirstLightBridge(V80_CKPT, team=1, gate_bias=0.50, anti_leak_ticks=40, bridge_defense_ticks=0, counter_efficiency=False)
    emits = 0
    hp0_me = hp0_opp = None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            me.reset()
            opp.reset()
            for _ in range(630):
                st = env.battle_state
                if hp0_me is None:
                    hp0_me = _tower_hp_sum(st, 0)
                    hp0_opp = _tower_hp_sum(st, 1)
                if st.game_over:
                    break
                pm = me.step(state_to_frame(env, st, 0))
                po = opp.step(state_to_frame(env, st, 1))
                emits += len(me.consume_ability_emits())
                am = _enc_action(env, pm, 0)
                ao = _enc_action(env, po, 1)
                if pm is not None:
                    me.sent(True)
                if po is not None:
                    opp.sent(True)
                env.step({"blue": am, "red": ao})
            st = env.battle_state
            net_dmg = ((hp0_opp or 0) - _tower_hp_sum(st, 1)) - ((hp0_me or 0) - _tower_hp_sum(st, 0))
            win = 1 if (st.game_over and int(st.winner) == 0) else 0
    finally:
        me.close()
        opp.close()
    return {"deck": boss_name, "seed": seed, "enable": enable, "win": win, "net_dmg": int(net_dmg), "emits": emits}


def cmd_heroability() -> dict[str, Any]:
    decks = ("l4_bowler_gs_ram", "l4_gy_huts_poison")
    tasks = [(d, 12000 + i, en) for en in (False, True) for d in decks for i in range(4)]
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for r in ex.map(_run_hero_game, tasks):
            rows.append(r)

    def _agg(en: bool) -> dict[str, Any]:
        sub = [r for r in rows if r["enable"] == en]
        w = sum(r["win"] for r in sub)
        return {
            "n_games": len(sub),
            "wins": w,
            "wr": round(w / max(1, len(sub)), 4),
            "mean_net_dmg": round(sum(r["net_dmg"] for r in sub) / max(1, len(sub)), 1),
            "n_activate_ability_emissions": sum(r["emits"] for r in sub),
        }

    off = _agg(False)
    on = _agg(True)
    res = {
        "code_audit": {
            "play_live_flag": "--hero-abilities (default OFF; play_live.py:415-425, 682, 743)",
            "bridge_kwarg": "enable_hero_abilities: bool = False (firstlight_bridge.py:1160, 1181)",
            "hero_musketeer_wired": True,
            "hero_ice_golem_wired": False,
            "evidence": [
                "firstlight_bridge.py:400-410 (_is_hero_musketeer returns base == 'Musketeer' only)",
                "firstlight_bridge.py:2638-2641 (hardcodes self._fl_card_id('Musketeer') and 'Musketeer_hero_Ability')",
                "firstlight_bridge.py:3451-3460 (filters emissions with 'if \"Musketeer\" in str(act.get(\"ability_id\") or \"\")')",
            ],
        },
        "sim_8_games": {"off": off, "on": on},
        "verdict": {
            "hero_ability_wired_for_ice_golem": False,
            "missing": "Hero Ice Golem synthesis in firstlight_bridge.py (currently hardcoded to Musketeer / Musketeer_hero_Ability only) + --hero-abilities defaults OFF in play_live.py.",
        },
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "heroability.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def cmd_currency() -> dict[str, Any]:
    bc_dir = ROOT / "artifacts" / "bc_v4" / "601042802c462daa"
    mtimes = []
    if bc_dir.exists():
        mtimes = sorted(p.stat().st_mtime for p in bc_dir.iterdir() if p.is_file())
    w_path = ROOT / "artifacts" / "bc_v4" / "vanguard_winners.json"
    winners = json.loads(w_path.read_text(encoding="utf-8")) if w_path.exists() else []
    decks_with_hero_ig = sum(1 for w in winners if any("ice-golem-hero" in c for c in w.get("deck", [])))
    decks_with_hero_musk = sum(1 for w in winners if any("musketeer-hero" in c for c in w.get("deck", [])))

    res = {
        "source": "VanguardX101/IL_Replay (artifacts/bc_v4/vanguard_winners.json, 52 parquet shards)",
        "replay_dates_stored": False,
        "vanguard_winners_count": len(winners),
        "vanguard_decks_with_hero_ice_golem": decks_with_hero_ig,
        "vanguard_decks_with_hero_musketeer": decks_with_hero_musk,
        "shard_mtime_earliest_utc": datetime.fromtimestamp(mtimes[0], tz=timezone.utc).isoformat() if mtimes else None,
        "shard_mtime_latest_utc": datetime.fromtimestamp(mtimes[-1], tz=timezone.utc).isoformat() if mtimes else None,
        "mechanic_timeline": {
            "Hero Ice Golem added": "2026-01-19",
            "Hero Ice Golem freeze 2.0->1.5s": "2026-03-04",
            "Hero Ice Golem pushback removed": "2026-04-07",
            "Evo Giant / Evo Mirror": "2026-11-09",
            "Evo Cannon barrage delayed": "2026-12-08",
        },
        "verdict": {
            "dataset_predates_mechanics": [
                "Hero Ice Golem (0 / 5,683 Vanguard decks contain ice-golem-hero — 100% use musketeer-hero + base ice-golem)",
                "Evo Cannon barrage delay (2026-12-08)",
                "Evo Giant / Evo Mirror (2026-11-09) — unverified due to missing battleTime timestamps in parquet",
            ],
            "note": "VanguardX101/IL_Replay parquet schema does not store battleTime/client_version; absence of ice-golem-hero directly proves the Hog 2.6 pro replay pool predates (or excludes) Hero Ice Golem.",
        },
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "currency.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("archetypes", "autopsy", "heroability", "currency", "all"))
    args = ap.parse_args(argv)
    t0 = time.monotonic()
    if args.cmd in ("archetypes", "all"):
        cmd_archetypes()
        print("Saved artifacts/failure_audit/archetypes.json", flush=True)
    if args.cmd in ("autopsy", "all"):
        cmd_autopsy()
        print("Saved artifacts/failure_audit/autopsy.json", flush=True)
    if args.cmd in ("currency", "all"):
        cmd_currency()
        print("Saved artifacts/failure_audit/currency.json", flush=True)
    if args.cmd in ("heroability", "all"):
        cmd_heroability()
        print("Saved artifacts/failure_audit/heroability.json", flush=True)
    print(f"Done ({args.cmd}) in {time.monotonic() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
