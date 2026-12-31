"""Evaluate checkpoints on the corrected live-matched pool (S1, eval-side only).

No training, no live games, no gate.json changes, no promotion. Reads the
accepted ``hog26.live_pool`` specs and writes only inside ``--out``.

Usage::

    .venv/bin/python -m hog26.live_pool_eval --out artifacts/live_pool_eval_r3
    .venv/bin/python -m hog26.live_pool_eval --cand PATH --workers 8 --out DIR
    .venv/bin/python -m hog26.live_pool_eval --limit 2 --workers 2 --out DIR
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import hashlib
import io

import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from hog26 import live_pool as lp
from hog26.firstlight_bridge import FirstLightBridge
from hog26.fl_tournament import state_to_frame
from hog26.league4_sim import DEFAULT_CLIENT, HOG26_HERO_IG, DeckSpec, make_league4_env
from hog26.synced_firstlight_bridge import SyncedFirstLightBridge
from hog26.train_ot_targeted import (
    _enc_local,
    _tower_hp_sum_local,
    _wilson90_pct,
)

MAX_WORKERS = 12
DEFAULT_GYM = "accurate"
SNAPSHOT_TICKS: tuple[tuple[int, str], ...] = (
    (0, "tick_0"),
    (1000, "tick_1000"),
    (2000, "tick_2000"),
    (3600, "tick_3600"),
)
SNAPSHOT_KEYS: tuple[str, ...] = ("tick_0", "tick_1000", "tick_2000", "tick_3600", "final")
DISASTER_ARCHETYPES = frozenset({
    "Royal Hogs", "Sparky", "Elixir Golem", "Goblin Drill",
    "Graveyard", "Lava Hound",
})
# Live OT game counts by archetype from loss_review_by_archetype.md §2 (sum=131).
LIVE_OT_COUNTS: dict[str, int] = {
    "Bridge Spam / Pekka": 28,
    "Golem": 13,
    "Other / Off-Meta": 14,
    "Log Bait": 12,
    "Royal Hogs": 11,
    "Hog Cycle": 8,
    "Siege (X-Bow/Mortar)": 8,
    "Giant Beatdown": 8,
    "Sparky": 7,
    "Graveyard": 6,
    "Elixir Golem": 4,
    "Goblin Drill": 3,
    "LumberLoon / Balloon": 3,
    "Miner Control": 3,
    "Lava Hound": 2,
    "Royal Giant": 1,
}
LIVE_OT_TOTAL = (131, 141)
LIVE_OT_WINS = 57  # 66 total wins - 9 regulation wins = 57 OT wins (loss_review_by_archetype.md §2)


def deck_name(deck: Sequence[str]) -> str:
    """Stable name derived solely from the observed 8-card deck multiset."""
    key = ",".join(sorted(deck))
    return f"live_{hashlib.sha256(key.encode('utf-8')).hexdigest()[:12]}"


def _build_task(
    spec: Mapping[str, Any], arm: str, ckpt: str
) -> dict[str, Any]:
    return {
        "arm": arm,
        "me_ckpt": str(Path(ckpt).resolve()),
        "opp_ckpt": str(spec["opp_ckpt"]),
        "opp_gate": float(spec["opp_gate"]),
        "gate_bias": 0.50,
        "ot_gate_bias": None,
        "anti_leak_ticks": 40,
        "bridge_defense_ticks": 0,
        "sample": False,
        "hero_coding": "off",
        "snowstorm": "off",
        "enable_hero_abilities": False,
        "abilities": "off",
        "bridge": "subprocess",
        "device": "cpu",
        "seed": int(spec["seed"]),
        "seat": int(spec["seat"]),
        "deck": list(spec["deck"]),
        "evolved": list(spec.get("evolved", ())),
        "heroes": list(spec.get("heroes", ())),
        "me_evolved": list(HOG26_HERO_IG.evolved),
        "me_heroes": list(HOG26_HERO_IG.heroes),
        "opp_evolved": list(spec.get("evolved", ())),
        "opp_heroes": list(spec.get("heroes", ())),
        "deck_name": deck_name(spec["deck"]),
        "opp_archetype": str(spec["opp_archetype"]),
        "decision_ms": int(spec["decision_ms"]),
    }


def _empty_snapshots() -> dict[str, Any]:
    return {k: None for k in SNAPSHOT_KEYS}


def _snapshot_tower_hp(st: Any) -> dict[str, Any]:
    """Tower HP snapshot for both engine teams (king, princess_left/right)."""
    out: dict[str, Any] = {}
    players = getattr(st, "players", None) or []
    for t in (0, 1):
        p = players[t] if t < len(players) else None
        hp = getattr(p, "tower_hp", None) if p is not None else None
        team: dict[str, Any] | None = None

        def _val(v: Any) -> int | None:
            if v is None:
                return None
            try:
                return int(v)
            except (TypeError, ValueError):
                return None

        if isinstance(hp, (list, tuple)) and len(hp) >= 3:
            team = {
                "king": _val(hp[0]),
                "princess_left": _val(hp[1]),
                "princess_right": _val(hp[2]),
            }
        elif isinstance(hp, dict):
            def _get(i: int, key: str) -> int | None:
                if i in hp:
                    return _val(hp.get(i))
                if str(i) in hp:
                    return _val(hp.get(str(i)))
                return _val(hp.get(key))

            team = {
                "king": _get(0, "king"),
                "princess_left": _get(1, "princess_left"),
                "princess_right": _get(2, "princess_right"),
            }
        out[f"team{t}"] = team
    return out


def _snapshot_elixir(st: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    players = getattr(st, "players", None) or []
    for t in (0, 1):
        p = players[t] if t < len(players) else None
        val = getattr(p, "elixir_milli", None) if p is not None else None
        try:
            out[f"team{t}_elixir_milli"] = int(val) if val is not None else None
        except (TypeError, ValueError):
            out[f"team{t}_elixir_milli"] = None
    return out


def _new_row(task: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "seed": int(task["seed"]),
        "seat": int(task["seat"]),
        "arm": str(task["arm"]),
        "opp_archetype": str(task["opp_archetype"]),
        "opp_gate": float(task["opp_gate"]),
        "deck": list(task["deck"]),
        "evolved": list(task.get("evolved", ())),
        "heroes": list(task.get("heroes", ())),
        "win": None,
        "ticks": 0,
        "overtime": False,
        "overtime_strict": False,
        "tie_at_3600": False,
        "game_over": False,
        "min_opp_tower_hp": None,
        # Timing/timeline instrumentation (crown snapshots at last state tick<3600).
        "crowns_at_3600": None,
        "crowns_at_3600_any_tied": None,
        "early_king_win": None,
        "tower_hp_snapshots": _empty_snapshots(),
        "elixir_snapshots": _empty_snapshots(),
        # Sim-side bridge/play counters (refusals are structurally 0 because
        # the eval loop calls sent(True) for every emitted play).
        "plays_submitted": {"me": 0, "opp": 0},
        "bridge_stats": {"me": {}, "opp": {}},
        "proof_counters": None,
        # Per-seat hero ability activity (emissions, proof presses, elixir).
        "me_ability_emits": 0,
        "opp_ability_emits": 0,
        "me_ability_presses": 0,
        "opp_ability_presses": 0,
        "me_ability_elixir_debited": 0.0,
        "opp_ability_elixir_debited": 0.0,
        "seconds": 0.0,
        "error": None,
    }


def _stats_delta(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    keys = set(before) | set(after)
    for k in keys:
        try:
            d = int(after.get(k, 0) or 0) - int(before.get(k, 0) or 0)
        except (TypeError, ValueError):
            continue
        if d:
            out[str(k)] = d
    return dict(sorted(out.items()))


def _proof_counters_dict(bridge: Any) -> dict[str, Any] | None:
    pc = getattr(bridge, "proof_counters", None)
    if pc is None:
        return None
    fn = getattr(pc, "to_dict", None)
    if callable(fn):
        try:
            return dict(fn())
        except Exception:
            return None
    return None


# Per-process model cache for --bridge inprocess (ProcessPoolExecutor workers
# re-import the module, so each worker lazily loads each checkpoint once).
_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def _load_inprocess_model(device: str, ckpt_path: str) -> Any:
    import torch

    import hog26.finetune_everlight as fe

    key = (str(device), str(Path(ckpt_path).resolve()))
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached
    payload = torch.load(key[1], map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        state_dict = payload["model_state_dict"]
    else:
        state_dict = payload
    model = fe.load_model(str(device), state_dict)
    model.eval()
    _MODEL_CACHE[key] = model
    return model


def _bridge_ability_emits(bridge: Any, play: Any) -> int:
    """Count ability emissions for one bridge step without double counting."""
    emits = getattr(bridge, "ability_emits", None)
    if isinstance(emits, (list, tuple)) and emits:
        return len(emits)
    if play is not None and getattr(play, "button", None) is not None:
        return 1
    return 0


def _ability_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate both-seat hero ability activity across rows."""
    me_emits = opp_emits = 0
    me_presses = opp_presses = 0
    me_elixir = opp_elixir = 0.0
    by_card: Counter[str] = Counter()
    games_me = games_opp = games_any = 0
    for r in rows:
        r_me_emit = int(r.get("me_ability_emits", 0) or 0)
        r_opp_emit = int(r.get("opp_ability_emits", 0) or 0)
        pc = r.get("proof_counters") or {}
        me_pc = pc.get("me") or {}
        opp_pc = pc.get("opp") or {}
        r_me_press = int(
            r.get("me_ability_presses", me_pc.get("total_ability_presses", 0)) or 0
        )
        r_opp_press = int(
            r.get("opp_ability_presses", opp_pc.get("total_ability_presses", 0)) or 0
        )
        r_me_elixir = float(
            r.get("me_ability_elixir_debited", me_pc.get("ability_elixir_debited", 0.0)) or 0.0
        )
        r_opp_elixir = float(
            r.get("opp_ability_elixir_debited", opp_pc.get("ability_elixir_debited", 0.0)) or 0.0
        )
        me_emits += r_me_emit
        opp_emits += r_opp_emit
        me_presses += r_me_press
        opp_presses += r_opp_press
        me_elixir += r_me_elixir
        opp_elixir += r_opp_elixir
        for card, count in (me_pc.get("ability_presses_by_card") or {}).items():
            by_card[str(card)] += int(count or 0)
        for card, count in (opp_pc.get("ability_presses_by_card") or {}).items():
            by_card[str(card)] += int(count or 0)
        if r_me_emit or r_me_press:
            games_me += 1
        if r_opp_emit or r_opp_press:
            games_opp += 1
        if r_me_emit or r_me_press or r_opp_emit or r_opp_press:
            games_any += 1
    return {
        "me_ability_emits": int(me_emits),
        "opp_ability_emits": int(opp_emits),
        "total_ability_emits": int(me_emits + opp_emits),
        "me_ability_presses": int(me_presses),
        "opp_ability_presses": int(opp_presses),
        "total_ability_presses": int(me_presses + opp_presses),
        "me_ability_elixir_debited": round(me_elixir, 3),
        "opp_ability_elixir_debited": round(opp_elixir, 3),
        "total_ability_elixir_debited": round(me_elixir + opp_elixir, 3),
        "ability_presses_by_card": dict(sorted(by_card.items())),
        "games_with_me_ability": int(games_me),
        "games_with_opp_ability": int(games_opp),
        "games_with_any_ability": int(games_any),
    }


def _run_one(task: dict[str, Any]) -> dict[str, Any]:
    """Run one game; always return a row (errors recorded, never raised)."""
    # Each worker process is one CPU core; stop torch/OpenMP intra-op thread
    # pools from oversubscribing 12 workers x N threads (measured 4x CPU
    # inflation / 6x latency inflation without this).
    try:
        import torch

        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except Exception:
            pass
    except Exception:
        pass
    row = _new_row(task)
    t0 = time.monotonic()
    me = opp = None
    env = None
    me_stats_before: dict[str, Any] = {}
    opp_stats_before: dict[str, Any] = {}
    me_submitted = 0
    opp_submitted = 0
    me_ability_emits = 0
    opp_ability_emits = 0
    tower_hp_snapshots = row["tower_hp_snapshots"]
    elixir_snapshots = row["elixir_snapshots"]
    crowns_at_3600: list[int] | None = None
    crowns_at_3600_any_tied: bool | None = None
    try:
        seat = int(task["seat"])
        opp_seat = 1 - seat
        opp_spec = DeckSpec(
            name=str(task["deck_name"]), cards=tuple(task["deck"]),
            evolved=tuple(task.get("evolved", ())),
            heroes=tuple(task.get("heroes", ())),
        )
        blue = HOG26_HERO_IG if seat == 0 else opp_spec
        red = opp_spec if seat == 0 else HOG26_HERO_IG
        decision_ms = int(task["decision_ms"])
        max_steps = int(task.get("max_steps") or math.ceil(315_000 / decision_ms))
        gym = str(task.get("gym", "stock"))
        abilities = str(task.get("abilities", "off"))
        bridge_mode = str(task.get("bridge", "subprocess"))
        abilities_on = abilities == "both"
        hero_coding = str(task.get("hero_coding", "off"))
        snowstorm = str(task.get("snowstorm", "off"))
        # --abilities both drives both V2 bridges with coding+snowstorm on.
        # --hero-coding/--snowstorm alone preserve the historical one-sided V2
        # path (V2 for me, plain FirstLightBridge for opp).
        if abilities_on:
            hero_coding = "on"
            snowstorm = "on"
        stage3_hero_coding = hero_coding
        stage3_snowstorm = snowstorm
        me_evolved = tuple(task.get("me_evolved", HOG26_HERO_IG.evolved))
        me_heroes = tuple(task.get("me_heroes", HOG26_HERO_IG.heroes))
        opp_evolved = tuple(
            task.get("opp_evolved", task.get("evolved", ()))
        )
        opp_heroes = tuple(task.get("opp_heroes", task.get("heroes", ())))
        if gym == "accurate":
            from hog26.accurate_gym_v2 import build_accurate_env_v2
            env = build_accurate_env_v2(
                blue, red, client=DEFAULT_CLIENT,
                decision_ms=decision_ms,
                randomize_shuffle=True,
                ability_buttons=(True if abilities_on else None),
            )
        else:
            env_kwargs: dict[str, Any] = {}
            if abilities_on:
                env_kwargs["ability_buttons"] = True
            env = make_league4_env(
                blue, red, client=DEFAULT_CLIENT,
                command_delay_ticks=20, decision_ms=decision_ms,
                **env_kwargs,
            )
        env.reset(seed=int(task["seed"]))
        if bridge_mode == "inprocess":
            from hog26.firstlight_bridge_v2 import make_inprocess_bridge_v2
            device = str(task.get("device", "cpu"))
            me_model = _load_inprocess_model(device, str(task["me_ckpt"]))
            opp_model = _load_inprocess_model(device, str(task["opp_ckpt"]))
            me = make_inprocess_bridge_v2(
                me_model,
                stage3_hero_coding=stage3_hero_coding,
                snowstorm=stage3_snowstorm,
                equipped_evo=me_evolved,
                equipped_hero=me_heroes,
                team=seat, mode="argmax",
                gate_bias=float(task["gate_bias"]),
                device=device,
            )
            opp = make_inprocess_bridge_v2(
                opp_model,
                stage3_hero_coding=stage3_hero_coding,
                snowstorm=stage3_snowstorm,
                equipped_evo=opp_evolved,
                equipped_hero=opp_heroes,
                team=opp_seat, mode="argmax",
                gate_bias=float(task["opp_gate"]),
                device=device,
            )
        elif abilities_on:
            from hog26.firstlight_bridge_v2 import (
                FirstLightBridgeV2,
                SyncedFirstLightBridgeV2,
            )
            me = SyncedFirstLightBridgeV2(
                str(task["me_ckpt"]), team=seat,
                gate_bias=float(task["gate_bias"]),
                ot_gate_bias=task.get("ot_gate_bias"),
                sample=False, anti_leak_ticks=int(task["anti_leak_ticks"]),
                bridge_defense_ticks=int(task["bridge_defense_ticks"]),
                stage3_hero_coding=stage3_hero_coding,
                snowstorm=stage3_snowstorm,
                equipped_evo=me_evolved, equipped_hero=me_heroes,
                synced=True,
            )
            opp = FirstLightBridgeV2(
                str(task["opp_ckpt"]), team=opp_seat,
                gate_bias=float(task["opp_gate"]),
                anti_leak_ticks=int(task["anti_leak_ticks"]),
                bridge_defense_ticks=int(task["bridge_defense_ticks"]),
                stage3_hero_coding=stage3_hero_coding,
                snowstorm=stage3_snowstorm,
                equipped_evo=opp_evolved, equipped_hero=opp_heroes,
            )
        elif hero_coding == "on" or snowstorm == "on":
            from hog26.firstlight_bridge_v2 import SyncedFirstLightBridgeV2
            me = SyncedFirstLightBridgeV2(
                str(task["me_ckpt"]), team=seat,
                gate_bias=float(task["gate_bias"]),
                ot_gate_bias=task.get("ot_gate_bias"),
                sample=False, anti_leak_ticks=int(task["anti_leak_ticks"]),
                bridge_defense_ticks=int(task["bridge_defense_ticks"]),
                stage3_hero_coding=stage3_hero_coding,
                snowstorm=stage3_snowstorm,
                equipped_evo=me_evolved, equipped_hero=me_heroes,
                synced=True,
            )
            opp = FirstLightBridge(
                str(task["opp_ckpt"]), team=opp_seat,
                gate_bias=float(task["opp_gate"]),
                anti_leak_ticks=int(task["anti_leak_ticks"]),
                bridge_defense_ticks=int(task["bridge_defense_ticks"]),
            )
        else:
            me = SyncedFirstLightBridge(
                str(task["me_ckpt"]), team=seat,
                gate_bias=float(task["gate_bias"]),
                ot_gate_bias=task.get("ot_gate_bias"),
                sample=False, anti_leak_ticks=int(task["anti_leak_ticks"]),
                bridge_defense_ticks=int(task["bridge_defense_ticks"]),
                hero_coding="off", enable_hero_abilities=False,
                synced=True,
            )
            opp = FirstLightBridge(
                str(task["opp_ckpt"]), team=opp_seat,
                gate_bias=float(task["opp_gate"]),
                anti_leak_ticks=int(task["anti_leak_ticks"]),
                bridge_defense_ticks=int(task["bridge_defense_ticks"]),
            )
        with contextlib.redirect_stdout(io.StringIO()):
            me.reset()
            opp.reset()
            me_stats_before = dict(getattr(me, "stats", {}) or {})
            opp_stats_before = dict(getattr(opp, "stats", {}) or {})
            min_opp_hp: int | None = None
            tie_0_0_at_3600 = False
            for _ in range(max_steps):
                st = env.battle_state
                tick = int(st.tick)
                for target_tick, snap_key in SNAPSHOT_TICKS:
                    if tower_hp_snapshots[snap_key] is None and tick >= target_tick:
                        tower_hp_snapshots[snap_key] = {
                            "tick": tick,
                            **_snapshot_tower_hp(st),
                        }
                        elixir_snapshots[snap_key] = {
                            "tick": tick,
                            **_snapshot_elixir(st),
                        }
                opp_hp = _tower_hp_sum_local(st, opp_seat)
                # Princess towers are indices 1 and 2 (index 0 = King tower).
                princess = getattr(st.players[opp_seat], "tower_hp", None)
                if isinstance(princess, (list, tuple)) and len(princess) >= 3:
                    opp_princess = min(max(0, int(princess[1])), max(0, int(princess[2])))
                    min_opp_hp = opp_princess if min_opp_hp is None else min(min_opp_hp, opp_princess)
                else:
                    min_opp_hp = opp_hp if min_opp_hp is None else min(min_opp_hp, opp_hp)
                # Last sampled state with tick < 3600: crowns of both teams in
                # engine team order [team0, team1]; tie_at_3600 remains 0-0,
                # any-tie covers 1-1/2-2 entering OT too.
                if tick < 3600:
                    crowns = [int(p.crowns) for p in (getattr(st, "players", None) or [])[:2]]
                    if len(crowns) == 2:
                        crowns_at_3600 = crowns
                        crowns_at_3600_any_tied = bool(crowns[0] == crowns[1])
                        tie_0_0_at_3600 = (crowns == [0, 0])
                if st.game_over:
                    break
                fr_me = state_to_frame(env, st, seat)
                fr_opp = state_to_frame(env, st, opp_seat)
                p_me = me.step(fr_me)
                me_ability_emits += _bridge_ability_emits(me, p_me)
                p_opp = opp.step(fr_opp)
                opp_ability_emits += _bridge_ability_emits(opp, p_opp)
                # Eval keeps sent(True): calibrated stochastic refusal/commit
                # cascade is deferred (see hogfix/HOGFIX_REPORT.md).  Logging
                # below still records bridge/play counters for audit.
                if p_me is not None:
                    me_submitted += 1
                    me.sent(True, p_me)
                if p_opp is not None:
                    opp_submitted += 1
                    opp.sent(True, p_opp)
                a_me = _enc_local(env, p_me, seat)
                a_opp = _enc_local(env, p_opp, opp_seat)
                env.step({
                    "blue": a_me if seat == 0 else a_opp,
                    "red": a_opp if seat == 0 else a_me,
                })
            st = env.battle_state
            ticks = int(st.tick)
            if tower_hp_snapshots["final"] is None:
                tower_hp_snapshots["final"] = {
                    "tick": ticks,
                    **_snapshot_tower_hp(st),
                }
                elixir_snapshots["final"] = {
                    "tick": ticks,
                    **_snapshot_elixir(st),
                }
            row["win"] = 1 if (st.game_over and int(st.winner) == seat) else 0
            row["ticks"] = ticks
            row["overtime"] = ticks >= 3600
            row["overtime_strict"] = ticks > 3600
            row["tie_at_3600"] = tie_0_0_at_3600
            row["crowns_at_3600"] = crowns_at_3600
            row["crowns_at_3600_any_tied"] = crowns_at_3600_any_tied
            row["early_king_win"] = bool(row["win"] == 1 and ticks < 3600)
            row["game_over"] = bool(st.game_over)
            row["min_opp_tower_hp"] = min_opp_hp
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        me_pc = _proof_counters_dict(me) if me is not None else None
        opp_pc = _proof_counters_dict(opp) if opp is not None else None
        if me is not None:
            row["bridge_stats"]["me"] = _stats_delta(
                me_stats_before, dict(getattr(me, "stats", {}) or {})
            )
        if opp is not None:
            row["bridge_stats"]["opp"] = _stats_delta(
                opp_stats_before, dict(getattr(opp, "stats", {}) or {})
            )
        row["proof_counters"] = {"me": me_pc, "opp": opp_pc}
        me_presses = int((me_pc or {}).get("total_ability_presses", 0) or 0)
        opp_presses = int((opp_pc or {}).get("total_ability_presses", 0) or 0)
        me_elixir = float((me_pc or {}).get("ability_elixir_debited", 0.0) or 0.0)
        opp_elixir = float((opp_pc or {}).get("ability_elixir_debited", 0.0) or 0.0)
        row["me_ability_emits"] = int(max(me_ability_emits, me_presses))
        row["opp_ability_emits"] = int(max(opp_ability_emits, opp_presses))
        row["me_ability_presses"] = me_presses
        row["opp_ability_presses"] = opp_presses
        row["me_ability_elixir_debited"] = round(me_elixir, 3)
        row["opp_ability_elixir_debited"] = round(opp_elixir, 3)
        row["plays_submitted"] = {"me": int(me_submitted), "opp": int(opp_submitted)}
        for b in (me, opp):
            if b is not None:
                try:
                    b.close()
                except Exception:
                    pass
        row["seconds"] = round(time.monotonic() - t0, 1)
    return row


def _load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _rank(values: Sequence[float]) -> list[float]:
    """Average ranks for ties (1 = smallest)."""
    idx = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and values[idx[j + 1]] == values[idx[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[idx[k]] = avg
        i = j + 1
    return ranks


def _pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    if len(x) < 2:
        return None
    mx, my = sum(x) / len(x), sum(y) / len(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = sum((a - mx) ** 2 for a in x)
    dy = sum((b - my) ** 2 for b in y)
    if dx <= 0 or dy <= 0:
        return None
    return round(num / math.sqrt(dx * dy), 4)


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Spearman rank correlation (stdlib only; scipy is not installed)."""
    return _pearson(_rank(x), _rank(y))


def _wilson(w: int, n: int) -> list[float]:
    return _wilson90_pct(w, n)  # imported from train_ot_targeted (z=1.64485)


def _overlap(a: Sequence[float], b: Sequence[float]) -> bool:
    return not (a[1] < b[0] or b[1] < a[0])


def _is_overtime_strict(r: Mapping[str, Any]) -> bool:
    if r.get("overtime_strict") is not None:
        return bool(r["overtime_strict"])
    return int(r.get("ticks", 0) or 0) > 3600


def _is_tie_at_3600(r: Mapping[str, Any]) -> bool:
    if r.get("tie_at_3600") is not None:
        return bool(r["tie_at_3600"])
    return int(r.get("ticks", 0) or 0) == 3600


def _is_tie_any_at_3600(r: Mapping[str, Any]) -> bool:
    v = r.get("crowns_at_3600_any_tied")
    if v is not None:
        return bool(v)
    return _is_tie_at_3600(r)


def _is_true_overtime(r: Mapping[str, Any]) -> bool:
    v = r.get("crowns_at_3600_any_tied")
    if v is not None:
        return bool(
            v
            and int(r.get("ticks", 0) or 0) > 3600
            and not bool(r.get("early_king_win"))
        )
    return bool(_is_tie_at_3600(r) and int(r.get("ticks", 0) or 0) > 3600)


def _is_early_king_win(r: Mapping[str, Any]) -> bool:
    v = r.get("early_king_win")
    if v is not None:
        return bool(v)
    return bool(int(r.get("win", 0) or 0) == 1 and int(r.get("ticks", 0) or 0) < 3600)


def _opp_gate_distribution(
    rows: Sequence[Mapping[str, Any]],
    specs: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    """Return sorted opp_gate -> count distribution from specs (preferred) or rows."""
    vals: list[float] = []
    for s in specs:
        if s.get("opp_gate") is not None:
            vals.append(round(float(s["opp_gate"]), 4))
    if not vals:
        for r in rows:
            if r.get("opp_gate") is not None:
                vals.append(round(float(r["opp_gate"]), 4))
    counts = Counter(vals)
    return {f"{k:.2f}": int(v) for k, v in sorted(counts.items())}


def _format_opp_gate_dist(dist: Mapping[str, int] | None) -> str:
    if not dist:
        return "unknown"
    if len(dist) == 1:
        gate, cnt = next(iter(dist.items()))
        return f"{gate} (n={cnt})"
    return ", ".join(f"{k}:{v}" for k, v in dist.items())


def _agg(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    done = [r for r in rows if r.get("error") is None and r.get("win") is not None]
    n = len(done)
    w = sum(int(r["win"]) for r in done)
    ot = sum(1 for r in done if r["overtime"])
    ot_strict = sum(1 for r in done if _is_overtime_strict(r))
    tie_3600 = sum(1 for r in done if _is_tie_at_3600(r))
    tie_any = sum(1 for r in done if _is_tie_any_at_3600(r))
    true_ot = sum(1 for r in done if _is_true_overtime(r))
    early_king = sum(1 for r in done if _is_early_king_win(r))
    ci = _wilson(w, n)
    ot_ci = _wilson(ot, n)
    ot_strict_ci = _wilson(ot_strict, n)
    return {
        "n": n, "wins": w, "wr_pct": round(100.0 * w / n, 1) if n else 0.0,
        "wilson90": ci, "overtime_n": ot,
        "overtime_pct": round(100.0 * ot / n, 1) if n else 0.0,
        "overtime_wilson90": ot_ci,
        "overtime_strict_n": ot_strict,
        "overtime_strict_pct": round(100.0 * ot_strict / n, 1) if n else 0.0,
        "overtime_strict_wilson90": ot_strict_ci,
        "tie_at_3600_count": tie_3600,
        "tie_at_3600_pct": round(100.0 * tie_3600 / n, 1) if n else 0.0,
        "tie_any_at_3600_count": tie_any,
        "tie_any_at_3600_pct": round(100.0 * tie_any / n, 1) if n else 0.0,
        "true_overtime_n": true_ot,
        "true_overtime_pct": round(100.0 * true_ot / n, 1) if n else 0.0,
        "early_king_win_count": early_king,
        "early_king_win_pct": round(100.0 * early_king / n, 1) if n else 0.0,
    }


def summarize(
    rows: Sequence[Mapping[str, Any]],
    specs: Sequence[Mapping[str, Any]],
    meta: Mapping[str, Any],
) -> dict[str, Any]:
    done = [r for r in rows if r.get("error") is None and r.get("win") is not None]
    errors = [r for r in rows if r.get("error")]
    by_arch = defaultdict(list)
    for r in done:
        by_arch[str(r["opp_archetype"])].append(r)
    live_n = lp.LIVE_ARCHETYPE_COUNTS
    live_w = lp.LIVE_ARCHETYPE_WINS

    arch_rows: dict[str, dict[str, Any]] = {}
    for arch in sorted(live_n, key=lambda a: (-live_n[a], a)):
        sim = _agg(by_arch.get(arch, []))
        ln, lw = live_n[arch], live_w.get(arch, 0)
        lwr = round(100.0 * lw / ln, 1)
        lci = _wilson(lw, ln)
        lot = LIVE_OT_COUNTS[arch]
        lot_ci = _wilson(lot, ln)
        arch_rows[arch] = {
            "live_n": ln, "live_wins": lw, "live_wr_pct": lwr, "live_wilson90": lci,
            "sim": sim,
            "delta_pp": round(sim["wr_pct"] - lwr, 1),
            "ci90_overlap": _overlap(lci, sim["wilson90"]),
            "live_ot_n": lot, "live_ot_pct": round(100.0 * lot / ln, 1),
            "live_ot_wilson90": lot_ci,
            "ot_delta_pp": round(sim["overtime_pct"] - 100.0 * lot / ln, 1),
            "ot_ci90_overlap": _overlap(lot_ci, sim["overtime_wilson90"]),
        }

    total_live_n, total_live_w = sum(live_n.values()), sum(live_w.values())
    pooled_sim = _agg(done)
    lw_pct = 100.0 * total_live_w / total_live_n
    lci_pool = _wilson(total_live_w, total_live_n)
    lot_n, lot_den = LIVE_OT_TOTAL
    lot_pct = 100.0 * lot_n / lot_den
    lot_ci_pool = _wilson(lot_n, lot_den)
    sim_ot_rows = [r for r in done if r["overtime"]]
    sim_ot_wins = sum(int(r["win"]) for r in sim_ot_rows)
    sim_ot_win_pct = 100.0 * sim_ot_wins / len(sim_ot_rows) if sim_ot_rows else 0.0
    sim_ot_win_ci = _wilson(sim_ot_wins, len(sim_ot_rows))
    sim_ot_strict_rows = [r for r in done if _is_overtime_strict(r)]
    sim_ot_strict_wins = sum(int(r["win"]) for r in sim_ot_strict_rows)
    sim_ot_strict_win_pct = (
        100.0 * sim_ot_strict_wins / len(sim_ot_strict_rows) if sim_ot_strict_rows else 0.0
    )
    sim_ot_strict_win_ci = _wilson(sim_ot_strict_wins, len(sim_ot_strict_rows))
    live_ot_win_pct = 100.0 * LIVE_OT_WINS / lot_n
    live_ot_win_ci = _wilson(LIVE_OT_WINS, lot_n)
    opp_gate_dist = _opp_gate_distribution(rows, specs)

    dis_live_w = sum(live_w.get(a, 0) for a in DISASTER_ARCHETYPES)
    dis_live_n = sum(live_n.get(a, 0) for a in DISASTER_ARCHETYPES)
    dis_sim = _agg([r for r in done if r["opp_archetype"] in DISASTER_ARCHETYPES])
    dis_l_ci = _wilson(dis_live_w, dis_live_n)

    def _corr(arches: Sequence[str], ot: bool = False) -> dict[str, Any]:
        names = list(arches)
        lv = [
            (100.0 * LIVE_OT_COUNTS[a] / live_n[a]) if ot
            else (100.0 * live_w.get(a, 0) / live_n[a])
            for a in names
        ]
        sv = [
            arch_rows[a]["sim"]["overtime_pct"] if ot
            else arch_rows[a]["sim"]["wr_pct"]
            for a in names
        ]
        return {"n_archetypes": len(names), "archetypes": names,
                "spearman": spearman(lv, sv)}

    all_a = sorted(live_n)
    n6_a = [a for a in all_a if live_n[a] >= 6]
    gate_a = sorted(lp.GATE_STYLE_BY_ARCHETYPE)
    correlations = {
        "all_16": _corr(all_a),
        "live_n_ge_6": _corr(n6_a),
        "matched_gate_by_style_5": _corr(gate_a),
        "overtime_all_16": _corr(all_a, ot=True),
        "overtime_live_n_ge_6": _corr(n6_a, ot=True),
        "overtime_matched_gate_by_style_5": _corr(gate_a, ot=True),
    }

    pooled_overlap = _overlap(lci_pool, pooled_sim["wilson90"])
    dis_overlap = _overlap(dis_l_ci, dis_sim["wilson90"])
    reading = (
        f"{'yes' if pooled_overlap and dis_overlap else 'no'} "
        f"— pooled WR {'overlaps' if pooled_overlap else 'does not overlap'} 90% CI "
        f"({pooled_sim['wr_pct']:.1f}% {_fmt(pooled_sim['wilson90'])} vs "
        f"{lw_pct:.1f}% {_fmt(lci_pool)}), disaster stratum "
        f"{'overlaps' if dis_overlap else 'does not overlap'} 90% CI "
        f"({dis_sim['wr_pct']:.1f}% {_fmt(dis_sim['wilson90'])} vs "
        f"{100.0 * dis_live_w / dis_live_n:.1f}% {_fmt(dis_l_ci)})."
    )
    delta_ranked = [
        {
            "rank": i,
            "archetype": a,
            "abs_delta_pp": abs(r["delta_pp"]),
            "delta_pp": r["delta_pp"],
            "sim_wr_pct": r["sim"]["wr_pct"],
            "live_wr_pct": r["live_wr_pct"],
            "ci90_overlap": r["ci90_overlap"],
        }
        for i, (a, r) in enumerate(
            sorted(arch_rows.items(), key=lambda kv: (-abs(kv[1]["delta_pp"]), kv[0])), 1
        )
    ]

    return {
        "config": dict(meta),
        "counts": {
            "expected": len(specs) * (2 if meta.get("cand") else 1),
            "completed": len(done),
            "errors": len(errors),
            "resumed": int(meta.get("resumed_count", 0)),
            "start_failures": len(errors),
        },
        "wall_seconds": meta.get("wall_seconds"),
        "seconds_per_game": meta.get("seconds_per_game"),
        "workers": meta.get("workers"),
        "pooled": {
            "sim": pooled_sim,
            "live": {"n": total_live_n, "wins": total_live_w,
                     "wr_pct": round(lw_pct, 1), "wilson90": lci_pool},
            "delta_pp": round(pooled_sim["wr_pct"] - lw_pct, 1),
            "ci90_overlap": _overlap(lci_pool, pooled_sim["wilson90"]),
        },
        "overtime_pooled": {
            "sim": {"n": pooled_sim["n"], "overtime_n": pooled_sim["overtime_n"],
                    "overtime_pct": pooled_sim["overtime_pct"],
                    "wilson90": pooled_sim["overtime_wilson90"],
                    "overtime_wins": sim_ot_wins,
                    "overtime_win_pct": round(sim_ot_win_pct, 1),
                    "overtime_win_wilson90": sim_ot_win_ci,
                    "overtime_strict_n": pooled_sim["overtime_strict_n"],
                    "overtime_strict_pct": pooled_sim["overtime_strict_pct"],
                    "overtime_strict_wilson90": pooled_sim["overtime_strict_wilson90"],
                    "overtime_strict_wins": sim_ot_strict_wins,
                    "overtime_strict_win_pct": round(sim_ot_strict_win_pct, 1),
                    "overtime_strict_win_wilson90": sim_ot_strict_win_ci,
                    "tie_at_3600_count": pooled_sim["tie_at_3600_count"],
                    "tie_at_3600_pct": pooled_sim["tie_at_3600_pct"],
                    "tie_any_at_3600_count": pooled_sim["tie_any_at_3600_count"],
                    "tie_any_at_3600_pct": pooled_sim["tie_any_at_3600_pct"],
                    "true_overtime_n": pooled_sim["true_overtime_n"],
                    "true_overtime_pct": pooled_sim["true_overtime_pct"],
                    "early_king_win_count": pooled_sim["early_king_win_count"],
                    "early_king_win_pct": pooled_sim["early_king_win_pct"]},
            "live": {"n": lot_den, "overtime_n": lot_n,
                     "overtime_pct": round(lot_pct, 1), "wilson90": lot_ci_pool,
                     "overtime_wins": LIVE_OT_WINS,
                     "overtime_win_pct": round(live_ot_win_pct, 1),
                     "overtime_win_wilson90": live_ot_win_ci},
            "delta_pp": round(pooled_sim["overtime_pct"] - lot_pct, 1),
            "ci90_overlap": _overlap(lot_ci_pool, pooled_sim["overtime_wilson90"]),
            "win_delta_pp": round(sim_ot_win_pct - live_ot_win_pct, 1),
            "win_ci90_overlap": _overlap(live_ot_win_ci, sim_ot_win_ci),
        },
        "overtime_strict": {
            "n": pooled_sim["overtime_strict_n"],
            "pct": pooled_sim["overtime_strict_pct"],
            "wilson90": pooled_sim["overtime_strict_wilson90"],
            "wins": sim_ot_strict_wins,
            "win_pct": round(sim_ot_strict_win_pct, 1),
            "win_wilson90": sim_ot_strict_win_ci,
        },
        "tie_at_3600_count": pooled_sim["tie_at_3600_count"],
        "tie_at_3600_pct": pooled_sim["tie_at_3600_pct"],
        "tie_any_at_3600_count": pooled_sim["tie_any_at_3600_count"],
        "tie_any_at_3600_pct": pooled_sim["tie_any_at_3600_pct"],
        "true_overtime_count": pooled_sim["true_overtime_n"],
        "true_overtime_pct": pooled_sim["true_overtime_pct"],
        "early_king_win_count": pooled_sim["early_king_win_count"],
        "early_king_win_pct": pooled_sim["early_king_win_pct"],
        "opp_gate_distribution": opp_gate_dist,
        "abilities": _ability_summary(rows),
        "disaster_stratum": {
            "archetypes": sorted(DISASTER_ARCHETYPES),
            "live": {"n": dis_live_n, "wins": dis_live_w,
                     "wr_pct": round(100.0 * dis_live_w / dis_live_n, 1),
                     "wilson90": dis_l_ci},
            "sim": dis_sim,
            "delta_pp": round(dis_sim["wr_pct"] - 100.0 * dis_live_w / dis_live_n, 1),
            "ci90_overlap": _overlap(dis_l_ci, dis_sim["wilson90"]),
        },
        "by_archetype": arch_rows,
        "by_abs_delta_rank": delta_ranked,
        "mmrv": "deferred (single policy)",
        "one_line_reading": reading,
        "spearman": correlations,
        "errors": errors,
    }


def render_report(summary: Mapping[str, Any]) -> str:
    c = summary["counts"]
    cfg = summary["config"]
    pooled = summary["pooled"]
    ot = summary["overtime_pooled"]
    dis = summary["disaster_stratum"]
    rows = summary["by_archetype"]
    arms = ["base"] + (["cand"] if cfg.get("cand") else [])
    pool_label = (
        f"`{cfg['pool']}`"
        if cfg.get("pool")
        else f"`hog26.live_pool.build_live_specs(n={cfg['n']}, seed_base={cfg['seed_base']})`"
    )
    pool_sha = cfg.get("pool_sha256") or "unknown"
    gym_mode = str(cfg.get("gym", DEFAULT_GYM))
    hero_coding = str(cfg.get("hero_coding", "off"))
    snowstorm = str(cfg.get("snowstorm", "off"))
    abilities_mode = str(cfg.get("abilities", "off"))
    bridge_mode = str(cfg.get("bridge", "subprocess"))
    delay_mode = str(
        cfg.get("delay_mode")
        or (
            "symmetric_deploy40_cycle38_engine2"
            if gym_mode == "accurate"
            else "stock_command_delay_20"
        )
    )
    opp_gate_str = _format_opp_gate_dist(
        summary.get("opp_gate_distribution") or cfg.get("opp_gate_distribution")
    )
    if bridge_mode == "inprocess":
        me_bridge_cls = "InProcessBridgeV2"
        opp_bridge_cls = "InProcessBridgeV2"
    else:
        me_bridge_cls = (
            "SyncedFirstLightBridgeV2"
            if (abilities_mode == "both" or hero_coding == "on" or snowstorm == "on")
            else "SyncedFirstLightBridge"
        )
        opp_bridge_cls = (
            "FirstLightBridgeV2" if abilities_mode == "both" else "FirstLightBridge"
        )
    env_desc = (
        f"`build_accurate_env_v2` (gym={gym_mode}, live L15 profile "
        f"[king 7032, princess 4424, cards L15], randomize_shuffle=True, "
        f"delay_mode={delay_mode}, decision_ms=500)"
        if gym_mode == "accurate"
        else f"`make_league4_env` (gym={gym_mode}, client=16.635, delay_mode={delay_mode}, decision_ms=500)"
    )
    L: list[str] = []
    L.append(f"# Live-pool evaluation — {','.join(arms)} ({c['completed']}/{c['expected']} games)")
    L.append("")
    L.append("Eval-side only: no training, no live games, no gate.json change, no promotion.")
    L.append("")
    L.append(f"**One-line reading: {summary['one_line_reading']}**")
    L.append("")
    L.append("## 1. Run metadata")
    L.append("")
    L.append(f"- Checkpoint: `{cfg['ckpt']}`" +
             (f"; candidate: `{cfg['cand']}`" if cfg.get("cand") else " (base arm only)"))
    L.append(f"- Pool: {pool_label}; pool_sha256: `{pool_sha}`; "
             f"seeds {cfg['seed_base']}..{cfg['seed_base'] + cfg['n'] - 1}; "
             f"arms: {', '.join(arms)}; workers={summary['workers']}.")
    L.append(f"- Wall time: **{summary['wall_seconds']} s**; **{summary['seconds_per_game']} s/game** "
             "(wall / completed new games); start_failures / errors: "
             f"**{c['start_failures']}**; resumed rows skipped: **{c['resumed']}**; "
             f"completed: **{c['completed']}/{c['expected']}**.")
    commit_desc = "commit_sync=False" if bridge_mode == "inprocess" else "commit_sync=True"
    L.append(f"- Bridge: `{me_bridge_cls}` (ours, gate_bias=0.50, ot_gate_bias=None, "
             f"sample=False, anti_leak_ticks=40, bridge_defense_ticks=0, "
             f"hero_coding={hero_coding}, snowstorm={snowstorm}, "
             f"abilities={abilities_mode}, bridge={bridge_mode}, "
             f"{commit_desc}) vs `{opp_bridge_cls}` (opp_gate={opp_gate_str}). "
             f"{env_desc}.")
    ab = summary.get("abilities") or {}
    L.append(f"- Ability activity: emits me={ab.get('me_ability_emits', 0)} "
             f"opp={ab.get('opp_ability_emits', 0)}; proof presses "
             f"me={ab.get('me_ability_presses', 0)} "
             f"opp={ab.get('opp_ability_presses', 0)}; elixir debited "
             f"me={ab.get('me_ability_elixir_debited', 0.0)} "
             f"opp={ab.get('opp_ability_elixir_debited', 0.0)} "
             f"(total={ab.get('total_ability_elixir_debited', 0.0)}); "
             f"games with any ability={ab.get('games_with_any_ability', 0)}.")
    if cfg.get("workers_benchmark"):
        b = cfg["workers_benchmark"]
        L.append(f"- Workers benchmark (`--limit 2`, same 2 specs): " +
                 "; ".join(
                     f"workers={x['workers']} wall={x['wall_seconds']}s s/game={x['seconds_per_game']}"
                     for x in b
                 ) + f"; selected **workers={summary['workers']}**.")
    L.append("")
    L.append("## 2. Per-archetype coverage (sim vs live)")
    L.append("")
    L.append("Wilson90 z=1.64485 for both arms; delta = sim WR − live WR (pp).")
    L.append("")
    L.append("| Archetype | live n | live WR (+Wilson90) | sim n | sim WR (+Wilson90) | delta pp | CI90 overlap |")
    L.append("|---|---:|---|---:|---|---:|---|")
    for arch, r in rows.items():
        s = r["sim"]
        L.append(
            f"| {arch} | {r['live_n']} | {r['live_wr_pct']:.1f} {_fmt(r['live_wilson90'])} | "
            f"{s['n']} | {s['wr_pct']:.1f} {_fmt(s['wilson90'])} | "
            f"{r['delta_pp']:+.1f} | {'yes' if r['ci90_overlap'] else '**no**'} |"
        )
    L.append("")
    L.append("## 3. Pooled, disaster stratum, overtime")
    L.append("")
    s = pooled["sim"]
    lv = pooled["live"]
    L.append(f"- **Pooled WR**: sim {s['wins']}/{s['n']} = **{s['wr_pct']:.1f}%** "
             f"{_fmt(s['wilson90'])} vs live {lv['wins']}/{lv['n']} = **{lv['wr_pct']:.1f}%** "
             f"{_fmt(lv['wilson90'])}; delta {pooled['delta_pp']:+.1f} pp; "
             f"CI90 overlap: {'yes' if pooled['ci90_overlap'] else 'no'}.")
    dl, ds = dis["live"], dis["sim"]
    L.append(f"- **Live-defined disaster stratum** (Royal Hogs + Sparky + Elixir Golem + "
             f"Goblin Drill + Graveyard + Lava Hound): live **{dl['wins']}/{dl['n']}** = "
             f"{dl['wr_pct']:.1f}% {_fmt(dl['wilson90'])} (summed from loss_review_by_archetype.md §2: "
             "4/12 + 2/7 + 1/4 + 1/3 + 1/6 + 1/2); sim **{}/{}** = {:.1f}% {}; "
             "delta {:+.1f} pp; CI90 overlap: {}.".format(
                 ds["wins"], ds["n"], ds["wr_pct"], _fmt(ds["wilson90"]),
                 dis["delta_pp"], "yes" if dis["ci90_overlap"] else "no"))
    os_, ol = ot["sim"], ot["live"]
    ot_strict_n = os_.get("overtime_strict_n", 0)
    ot_strict_pct = os_.get("overtime_strict_pct", 0.0)
    ot_strict_ci = os_.get("overtime_strict_wilson90", [0.0, 0.0])
    ot_strict_wins = os_.get("overtime_strict_wins", 0)
    ot_strict_win_pct = os_.get("overtime_strict_win_pct", 0.0)
    tie_3600_count = summary.get("tie_at_3600_count", os_.get("tie_at_3600_count", 0))
    tie_3600_pct = round(100.0 * tie_3600_count / os_["n"], 1) if os_["n"] else 0.0
    tie_any_count = summary.get("tie_any_at_3600_count", os_.get("tie_any_at_3600_count", tie_3600_count))
    tie_any_pct = round(100.0 * tie_any_count / os_["n"], 1) if os_["n"] else 0.0
    true_ot_count = summary.get("true_overtime_count", os_.get("true_overtime_n", 0))
    true_ot_pct = round(100.0 * true_ot_count / os_["n"], 1) if os_["n"] else 0.0
    early_count = summary.get("early_king_win_count", os_.get("early_king_win_count", 0))
    early_pct = round(100.0 * early_count / os_["n"], 1) if os_["n"] else 0.0
    L.append(f"- **Legacy overtime proxy** (`ticks >= 3600`; includes regulation-boundary games "
             f"whose `game_over` frame lags past 3600): sim **{os_['overtime_n']}/{os_['n']}** = "
             f"{os_['overtime_pct']:.1f}% {_fmt(os_['wilson90'])} vs live "
             f"**{ol['overtime_n']}/{ol['n']}** = {ol['overtime_pct']:.1f}% {_fmt(ol['wilson90'])}; "
             f"delta {ot['delta_pp']:+.1f} pp; CI90 overlap: "
             f"{'yes' if ot['ci90_overlap'] else 'no'}.")
    L.append(f"- **Overtime strict proxy** (`overtime_strict`, ticks > 3600): sim **{ot_strict_n}/{os_['n']}** = "
             f"{ot_strict_pct:.1f}% {_fmt(ot_strict_ci)}; "
             f"strict OT WR: **{ot_strict_wins}/{ot_strict_n}** = {ot_strict_win_pct:.1f}%.")
    L.append(f"- **0-0 tie at 3600** (`tie_at_3600_count`, crowns `[0,0]` at last sampled state "
             f"tick < 3600): **{tie_3600_count}/{os_['n']}** = {tie_3600_pct:.1f}%.")
    L.append(f"- **Any-crowns tie at 3600 / entered OT tied** (`tie_any_at_3600_count`, crowns "
             f"equal incl. 1-1/2-2 at last sampled state tick < 3600): "
             f"**{tie_any_count}/{os_['n']}** = {tie_any_pct:.1f}%.")
    L.append(f"- **True overtime** (`true_overtime_count`, any-crowns tie at 3600 and ticks > 3600, "
             f"excluding early king wins): **{true_ot_count}/{os_['n']}** = {true_ot_pct:.1f}%.")
    L.append(f"- **Early king win** (`early_king_win_count`, win with ticks < 3600): "
             f"**{early_count}/{os_['n']}** = {early_pct:.1f}%.")
    L.append(f"- **Overtime win rate** (ticks >= 3600): sim **{os_['overtime_wins']}/{os_['overtime_n']}** = "
              f"{os_['overtime_win_pct']:.1f}% {_fmt(os_['overtime_win_wilson90'])} vs live "
              f"**{ol['overtime_wins']}/{ol['overtime_n']}** = {ol['overtime_win_pct']:.1f}% "
              f"{_fmt(ol['overtime_win_wilson90'])}; delta {ot['win_delta_pp']:+.1f} pp; "
              f"CI90 overlap: {'yes' if ot['win_ci90_overlap'] else 'no'}.")
    L.append("")
    L.append("| Archetype | live OT n/n | live OT% + Wilson90 | sim OT n/n | sim OT% + Wilson90 | delta pp | CI90 overlap |")
    L.append("|---|---:|---|---:|---|---:|---|")
    for arch, r in rows.items():
        s = r["sim"]
        L.append(
            f"| {arch} | {r['live_ot_n']}/{r['live_n']} | "
            f"{r['live_ot_pct']:.1f} {_fmt(r['live_ot_wilson90'])} | "
            f"{s['overtime_n']}/{s['n']} | {s['overtime_pct']:.1f} {_fmt(s['overtime_wilson90'])} | "
            f"{r['ot_delta_pp']:+.1f} | {'yes' if r['ot_ci90_overlap'] else '**no**'} |"
        )
    L.append("")
    L.append("## 4. MMRV: deferred (single policy)")
    L.append("")
    L.append("MMRV requires >=3 policies measured on both sim and live under the same pool; "
             "only one policy (r3 base) was measured here. Archetypes ranked by |delta pp| "
             "(sim WR − live WR):")
    L.append("")
    L.append("| Rank | Archetype | delta pp | sim WR | live WR | CI90 overlap |")
    L.append("|---:|---|---:|---:|---:|---|")
    for r in summary["by_abs_delta_rank"]:
        L.append(f"| {r['rank']} | {r['archetype']} | {r['delta_pp']:+.1f} "
                 f"(|{r['abs_delta_pp']:.1f}|) | {r['sim_wr_pct']:.1f}% | "
                 f"{r['live_wr_pct']:.1f}% | {'yes' if r['ci90_overlap'] else '**no**'} |")
    L.append("")
    L.append("## 5. Errors")
    L.append("")
    if summary["errors"]:
        for e in summary["errors"]:
            L.append(f"- arm={e['arm']} seed={e['seed']} seat={e['seat']} "
                     f"archetype={e['opp_archetype']}: `{e['error']}`")
    else:
        L.append("None (0 errors / 0 start failures).")
    L.append("")
    return "\n".join(L)


def _fmt(ci: Sequence[float]) -> str:
    return f"[{ci[0]:.1f}, {ci[1]:.1f}]"


def _fmt_rho(rho: float | None) -> str:
    return "n/a" if rho is None else f"{rho:+.4f}"


def run(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "rows.jsonl"
    if args.pool:
        pool_path = Path(args.pool).resolve()
        specs = json.loads(pool_path.read_text(encoding="utf-8"))
        expected_seeds = [int(args.seed_base) + i for i in range(int(args.n))]
        if [int(s["seed"]) for s in specs] != expected_seeds:
            raise ValueError(
                f"pool {pool_path} seeds differ from {expected_seeds[0]}..{expected_seeds[-1]}"
            )
        pool_sha = hashlib.sha256(pool_path.read_bytes()).hexdigest()
    else:
        pool_path = None
        specs = lp.build_live_specs(int(args.n), seed_base=int(args.seed_base))
        pool_sha = hashlib.sha256(
            json.dumps(lp.build_live_specs(int(args.n), seed_base=int(args.seed_base))).encode()
        ).hexdigest()
    if args.limit:
        specs = specs[:int(args.limit)]
    arms = [("base", str(Path(args.ckpt).resolve()))]
    if args.cand:
        arms.append(("cand", str(Path(args.cand).resolve())))
    workers = min(max(1, int(args.workers)), MAX_WORKERS)

    existing = _load_rows(rows_path) if args.resume else []
    done_keys = {
        (str(r.get("arm")), int(r["seed"]))
        for r in existing if not r.get("error")
    }
    abilities_mode = str(getattr(args, "abilities", "off"))
    bridge_mode = str(getattr(args, "bridge", "subprocess"))
    device = str(getattr(args, "device", "cpu"))
    effective_hero_coding = (
        "on" if abilities_mode == "both" else str(getattr(args, "hero_coding", "off"))
    )
    effective_snowstorm = (
        "on" if abilities_mode == "both" else str(getattr(args, "snowstorm", "off"))
    )

    def _make_run_task(spec: Mapping[str, Any], arm: str, ckpt: str) -> dict[str, Any]:
        task = _build_task(spec, arm, ckpt)
        task.update({
            "gym": str(getattr(args, "gym", DEFAULT_GYM)),
            "hero_coding": effective_hero_coding,
            "snowstorm": effective_snowstorm,
            "abilities": abilities_mode,
            "bridge": bridge_mode,
            "device": device,
            "enable_hero_abilities": abilities_mode == "both",
        })
        return task

    tasks = [
        _make_run_task(spec, arm, ckpt)
        for arm, ckpt in arms for spec in specs
        if (arm, int(spec["seed"])) not in done_keys
    ]
    expected = len(specs) * len(arms)
    print(f"[live-pool-eval] out={out_dir} specs={len(specs)} arms={len(arms)} "
          f"expected={expected} resumed={len(existing)} pending={len(tasks)} "
          f"workers={workers}", flush=True)

    t0 = time.monotonic()
    rows = list(existing)
    errors = sum(1 for r in existing if r.get("error"))
    stopped = False

    def _record(r: dict[str, Any]) -> None:
        nonlocal errors
        rows.append(r)
        with rows_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(r) + "\n")
            fh.flush()
        if r.get("error"):
            errors += 1
            print(f"  ERROR arm={r['arm']} seed={r['seed']}: {r['error']}", flush=True)

    if tasks:
        if workers > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
                for i, r in enumerate(ex.map(_run_one, tasks, chunksize=1), 1):
                    _record(r)
                    if i % 25 == 0 or i == len(tasks):
                        print(f"  [{i}/{len(tasks)}] ({time.monotonic() - t0:.0f}s) "
                              f"last seed={r['seed']} win={r['win']}", flush=True)
                    if errors > 2:
                        stopped = True
                        print("STOP: >2 game errors; halting remaining tasks.", flush=True)
                        break
        else:
            for i, task in enumerate(tasks, 1):
                r = _run_one(task)
                _record(r)
                if i % 25 == 0 or i == len(tasks):
                    print(f"  [{i}/{len(tasks)}] ({time.monotonic() - t0:.0f}s) "
                          f"last seed={r['seed']} win={r['win']}", flush=True)
                if errors > 2:
                    stopped = True
                    print("STOP: >2 game errors; halting remaining tasks.", flush=True)
                    break

    wall = round(time.monotonic() - t0, 1)
    new_done = sum(1 for r in rows[len(existing):] if r.get("error") is None)
    spg = round(wall / new_done, 2) if new_done else None
    if not tasks and (out_dir / "eval.json").is_file():
        # Pure report regeneration from a completed run: keep its measured timing.
        prior = json.loads((out_dir / "eval.json").read_text(encoding="utf-8"))
        prior_cfg = prior.get("config", {})
        wall = prior.get("wall_seconds", wall)
        spg = prior_cfg.get("seconds_per_game", spg)
        resumed_count = prior_cfg.get("resumed_count", len(existing))
        resume = prior_cfg.get("resume", bool(args.resume))
        if args.workers_benchmark is None:
            prior_bench = prior_cfg.get("workers_benchmark")
        else:
            prior_bench = None
    else:
        resumed_count = len(existing)
        resume = bool(args.resume)
        prior_bench = None
    gym_mode = str(getattr(args, "gym", DEFAULT_GYM))
    delay_mode = (
        "symmetric_deploy40_cycle38_engine2"
        if gym_mode == "accurate"
        else "stock_command_delay_20"
    )
    meta = {
        "ckpt": str(Path(args.ckpt).resolve()),
        "cand": str(Path(args.cand).resolve()) if args.cand else None,
        "n": int(args.n), "seed_base": int(args.seed_base),
        "workers": workers, "limit": args.limit, "resume": resume,
        "resumed_count": resumed_count,
        "wall_seconds": wall, "seconds_per_game": spg,
        "workers_benchmark": (
            json.loads(Path(args.workers_benchmark).read_text(encoding="utf-8"))
            if args.workers_benchmark else prior_bench
        ),
        "pool": str(pool_path) if pool_path else None,
        "pool_sha256": pool_sha,
        "gym": gym_mode,
        "delay_mode": delay_mode,
        "level_profile": "live_l15" if gym_mode == "accurate" else "stock_l11",
        "hero_coding": effective_hero_coding,
        "snowstorm": effective_snowstorm,
        "abilities": abilities_mode,
        "bridge": bridge_mode,
        "device": device,
    }
    summary = summarize(rows, specs, meta)
    (out_dir / "eval.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "report.md").write_text(render_report(summary), encoding="utf-8")
    return (3 if stopped else 0), summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="hog26.live_pool_eval")
    ap.add_argument("--ckpt", default=lp.R3_BASE_CKPT)
    ap.add_argument("--cand", default=None)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed-base", type=int, default=60000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool", default=None,
                    help="optional JSON spec list (e.g. artifacts/live_pool_v2/pool_v2.json)")
    ap.add_argument("--gym", choices=("stock", "accurate"), default=DEFAULT_GYM,
                    help="env mode: accurate (default; 40-tick deploy=38 shadow+2 engine, "
                         "live L15 profile) or stock (legacy delay=20 L11)")
    ap.add_argument("--hero-coding", choices=("off", "on"), default="off")
    ap.add_argument("--snowstorm", choices=("off", "on"), default="off")
    ap.add_argument("--abilities", choices=("off", "both"), default="off",
                    help="enable V2 hero/evo/ability coding + ability actions for "
                         "BOTH seats (default off preserves legacy eval)")
    ap.add_argument("--bridge", choices=("subprocess", "inprocess"), default="subprocess",
                    help="bridge backend: subprocess (default; FirstLight debug server) "
                         "or inprocess (make_inprocess_bridge_v2, no subprocess)")
    ap.add_argument("--device", default="cpu",
                    help="device for --bridge inprocess model loading (default cpu)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers-benchmark", default=None,
                    help="optional JSON list of --limit 2 worker timing records")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    code, _summary = run(args)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
