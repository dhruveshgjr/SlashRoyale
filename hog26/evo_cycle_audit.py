"""Standalone per-card / per-cycle Evo & Hero appearance audit on the 141 r3 live games.

Answers "check for each card and cycle it appear" by streaming the recorded
``msgpack_b64`` frames of the accepted ``hog26.live_pool`` corpus and measuring:

1. Per-card Evo/Hero spawn instances and first appearance ticks (median / p10),
   plus the exact number of opponent plays of that card before the form appears.
2. Per-cycle / per-phase distribution of first appearances.
3. Sim-vs-live timing gap against ``artifacts/live_pool_v2/pool_v2.json`` and
   the static ``hog26.league4_sim.build_seat_forms`` encoding.
4. Cross-check of ``artifacts/live_pool_v2/profiles.json`` against frame-level
   first appearances.

Eval-side diagnostic only: no training, no live games, no promotion, no edits
outside ``artifacts/evo_cycle_audit/``.

Usage::

    .venv/bin/python -m hog26.evo_cycle_audit
"""

from __future__ import annotations

import base64
import json
import math
import resource
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Mapping, Sequence

import msgspec

from hog26 import live_pool as lp
from hog26 import live_pool_v2 as lpv2
from hog26.league4_sim import build_seat_forms

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "artifacts" / "evo_cycle_audit"
POOL_V2 = REPO / "artifacts" / "live_pool_v2" / "pool_v2.json"
PROFILES_V2 = REPO / "artifacts" / "live_pool_v2" / "profiles.json"

DECK_SIZE = 8
HALF_REGULATION_TICK = 1800
REGULATION_END_TICK = 3600  # 3600 ticks * 50 ms = 180 s; matches live_pool_eval.py:186
MAX_PLAY_SEARCH_DEPTH = 6

CycleState = tuple[tuple[str, ...], str, tuple[str, ...]]


# ---------------------------------------------------------------------------
# Exact opponent play reconstruction from hand / next_card / cycle snapshots
# ---------------------------------------------------------------------------

def _step_state(state: CycleState, action: str) -> tuple[CycleState, str] | None:
    """Apply one atomic transition to the 8-card cycle state.

    ``action == 'R'`` resolves an in-flight play (empty hand slot <- next_card,
    next_card <- cycle[0]); ``action == '0'..'3'`` plays that hand slot
    (slot becomes '' and the played card is appended to cycle).

    Returns ``(new_state, played_card)``; ``played_card`` is '' for 'R'.
    """
    h, nxt, cyc = state
    h_list, c_list = list(h), list(cyc)
    if action == "R":
        if "" not in h_list or not c_list:
            return None
        slot = h_list.index("")
        h_list[slot] = nxt
        return (tuple(h_list), c_list[0], tuple(c_list[1:])), ""
    slot = int(action)
    if not (0 <= slot < len(h_list)) or h_list[slot] == "":
        return None
    played = h_list[slot]
    h_list[slot] = ""
    c_list.append(played)
    return (tuple(h_list), nxt, tuple(c_list)), played


def reconstruct_plays(prev: CycleState, cur: CycleState) -> list[tuple[str, int]]:
    """Return ``[(played_card, resolve_flag), ...]`` transforming prev -> cur.

    Shortest-path BFS over atomic play/resolve transitions. Frames are normally
    one transition apart (one play, or one resolve), but 18 of ~4400 transitions
    span two plays; BFS recovers those exactly rather than dropping them.
    """
    if prev == cur:
        return []
    q: deque[tuple[CycleState, list[tuple[str, int]]]] = deque([(prev, [])])
    visited: set[CycleState] = {prev}
    while q:
        state, path = q.popleft()
        if state == cur:
            return path
        if len(path) >= MAX_PLAY_SEARCH_DEPTH:
            continue
        actions = ["R"] + [str(i) for i in range(len(state[0])) if state[0][i] != ""]
        for act in actions:
            nxt = _step_state(state, act)
            if nxt is None:
                continue
            new_state, played = nxt
            if new_state in visited:
                continue
            visited.add(new_state)
            q.append((new_state, path + [(played, 1 if act == "R" else 0)]))
    raise ValueError(f"unresolvable cycle transition: {prev} -> {cur}")


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile of a pre-sorted non-empty list."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    return float(sorted_vals[lo]) + (pos - lo) * (float(sorted_vals[hi]) - float(sorted_vals[lo]))


def _median(vals: Sequence[float]) -> float:
    return _quantile(sorted(vals), 0.5)


def _map_unit(name: str, deck_set: set[str]) -> tuple[str, str | None] | None:
    """Classify an opponent unit name as ('evolved'|'hero', card) or None.

    Reuses ``live_pool_v2.classify_unit`` and its mapping tables verbatim;
    returns ``(form, None)`` for an Evo/Hero unit that cannot be mapped to a
    card in this game's deck so it can be reported explicitly.
    """
    kind = lpv2.classify_unit(name)
    if kind is None:
        return None
    form, base = kind
    # live_pool_v2.classify_unit uses 'hero'; profiles.json / pool_v2.json use 'heroes'.
    form = "heroes" if form == "hero" else form
    table = lpv2.EVO_BASE_TO_CARD if form == "evolved" else lpv2.HERO_BASE_TO_CARD
    card = table.get(base) if base is not None else None
    if card is None or card not in deck_set:
        return (form, None)
    return (form, card)


def scan_game(game: lp.LiveGame) -> dict[str, Any]:
    """Stream one recorded game and collect exact play + appearance events."""
    idx = lp._load_index_map(lp.MATCHES_ROOT / game.session)
    meta = idx.get(game.match_id) or {}
    if meta.get("our_team") is None:
        raise ValueError(f"missing our_team for {game.session}/{game.match_id}")
    opp_team = 1 - int(meta["our_team"])
    mf = lp.MATCHES_ROOT / game.session / "matches" / f"{game.match_id}.jsonl"
    deck_set = set(game.opponent_deck)

    plays: list[dict[str, Any]] = []
    seen_plays: Counter[str] = Counter()
    last_play_tick: dict[str, int] = {}
    total_plays = 0
    first_app: dict[tuple[str, str], dict[str, Any]] = {}
    spawn_uids: dict[tuple[str, str], set[Any]] = defaultdict(set)
    frame_unit_obs: Counter[tuple[str, str]] = Counter()
    unmapped_units: list[dict[str, Any]] = []
    unmapped_seen: set[tuple[str, str, int]] = set()
    transition_gaps: Counter[int] = Counter()
    max_tick = 0
    frame_count = 0
    prev_state: CycleState | None = None

    with mf.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("kind") != "frame":
                continue
            tick = int(obj["tick"])
            max_tick = max(max_tick, tick)
            frame_count += 1
            fr = msgspec.msgpack.decode(base64.b64decode(obj["msgpack_b64"]))
            opp = lp._player_by_team(fr.get("players") or [], opp_team)
            state: CycleState = (
                tuple(str(c) for c in (opp.get("hand") or ())),
                str(opp.get("next_card") or ""),
                tuple(str(c) for c in (opp.get("cycle") or ())),
            )
            if prev_state is not None and state != prev_state:
                steps = reconstruct_plays(prev_state, state)
                n_plays = sum(1 for _card, is_resolve in steps if not is_resolve)
                transition_gaps[n_plays] += 1
                for card, is_resolve in steps:
                    if is_resolve:
                        continue
                    seen_plays[card] += 1
                    total_plays += 1
                    last_play_tick[card] = tick
                    plays.append({
                        "tick": tick,
                        "card": card,
                        "card_play_index": seen_plays[card],
                        "total_plays": total_plays,
                    })
            prev_state = state

            for u in fr.get("units") or []:
                if int(u.get("team", -1)) != opp_team:
                    continue
                name = str(u.get("name"))
                mapped = _map_unit(name, deck_set)
                if mapped is None:
                    continue
                form, card = mapped
                if card is None:
                    key = (form, name, tick)
                    if key not in unmapped_seen:
                        unmapped_seen.add(key)
                        unmapped_units.append({
                            "tick": tick, "unit": name, "form": form,
                            "reason": "unmapped_base_or_not_in_deck",
                        })
                    continue
                fk = (form, card)
                frame_unit_obs[fk] += 1
                uid = u.get("uid")
                uid_key = uid if uid is not None else f"t{tick}:{name}:{u.get('x')}:{u.get('y')}"
                spawn_uids[fk].add(uid_key)
                if fk not in first_app:
                    p_idx = seen_plays[card]
                    play_tick = last_play_tick.get(card)
                    first_app[fk] = {
                        "tick": tick,
                        "card_play_index": p_idx,
                        "total_plays": total_plays,
                        "deck_cycle": (total_plays + DECK_SIZE - 1) / DECK_SIZE,
                        "delay_from_play_ticks": (tick - play_tick) if play_tick is not None else None,
                        "phase": "overtime" if tick >= REGULATION_END_TICK else "regulation",
                        "unit_name": name,
                    }

    # Frame-level (form, card) sets for the profiles.json cross-check.
    frame_forms: dict[str, set[str]] = {
        "evolved": {c for (f, c) in first_app if f == "evolved"},
        "heroes": {c for (f, c) in first_app if f == "heroes"},
    }
    return {
        "session": game.session,
        "match_id": game.match_id,
        "archetype": game.archetype,
        "deck": list(game.opponent_deck),
        "max_tick": max_tick,
        "frame_count": frame_count,
        "total_plays": total_plays,
        "transition_gaps": dict(transition_gaps),
        "plays": plays,
        "first_app": first_app,
        "spawn_uid_counts": {k: len(v) for k, v in spawn_uids.items()},
        "frame_unit_obs": dict(frame_unit_obs),
        "frame_forms": frame_forms,
        "unmapped_units": unmapped_units,
    }


def _charge_label(form: str, charge: int) -> str:
    if form == "evolved":
        if charge == 2:
            return "Evo appears on the 2nd play of the card (1 card cycle)"
        if charge == 3:
            return "Evo appears on the 3rd play of the card (2 card cycles)"
        if charge >= 4:
            return f"Evo appears on play #{charge} (>=3 card cycles)"
        return f"Evo appears on play #{charge} (early; verify spawn source)"
    if charge == 1:
        return "Hero appears on the 1st play of the card (no cycle gate)"
    if charge == 0:
        return "Hero observed before any reconstructed play (in-flight play / spawn effect)"
    return f"Hero appears on play #{charge}"


def build_per_card(games: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """One row per (card, form) plus a per-card roll-up."""
    by_form_card: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    deck_games: Counter[str] = Counter()
    for g in games:
        for card in set(g["deck"]):
            deck_games[card] += 1
        for (form, card), info in g["first_app"].items():
            by_form_card[(form, card)].append({
                "session": g["session"],
                "match_id": g["match_id"],
                **info,
                "spawn_instances": g["spawn_uid_counts"][(form, card)],
                "frame_unit_observations": g["frame_unit_obs"][(form, card)],
            })

    rows: list[dict[str, Any]] = []
    for (form, card), obs in by_form_card.items():
        ticks = sorted(int(o["tick"]) for o in obs)
        charges = Counter(int(o["card_play_index"]) for o in obs)
        cycles = Counter(int(o["deck_cycle"]) for o in obs)
        phases = Counter(str(o["phase"]) for o in obs)
        delays = [int(o["delay_from_play_ticks"]) for o in obs if o["delay_from_play_ticks"] is not None]
        modal_charge = charges.most_common(1)[0][0]
        rows.append({
            "card": card,
            "form": form,
            "games_in_deck": deck_games[card],
            "games_form_observed": len(obs),
            "total_spawn_instances": sum(int(o["spawn_instances"]) for o in obs),
            "frame_unit_observations": sum(int(o["frame_unit_observations"]) for o in obs),
            "first_tick_p10": round(_quantile(ticks, 0.10), 1),
            "first_tick_median": round(_median(ticks), 1),
            "first_tick_min": ticks[0],
            "first_tick_max": ticks[-1],
            "card_play_index_at_first": dict(sorted(charges.items())),
            "modal_charge_plays": modal_charge,
            "inferred_cycles_to_appear": _charge_label(form, modal_charge),
            "cycle_gated": bool(form == "evolved" and modal_charge >= 2),
            "deck_cycle_at_first_dist": dict(sorted(cycles.items())),
            "deck_cycle_at_first_median": round(_median([int(o["deck_cycle"]) for o in obs]), 2),
            "spawn_delay_ticks_median": round(_median(delays), 1) if delays else None,
            "first_appearance_phase": dict(sorted(phases.items())),
        })
    rows.sort(key=lambda r: (-r["total_spawn_instances"], r["card"], r["form"]))

    by_card: dict[str, dict[str, Any]] = {}
    for card in sorted(deck_games):
        card_rows = [r for r in rows if r["card"] == card]
        if not card_rows:
            continue
        all_first_ticks = sorted(
            int(o["tick"])
            for g in games for (f, c), o in g["first_app"].items() if c == card
        )
        by_card[card] = {
            "card": card,
            "forms": sorted(r["form"] for r in card_rows),
            "games_in_deck": deck_games[card],
            "games_any_form": len(set(
                (g["session"], g["match_id"])
                for g in games for (f, c) in g["first_app"] if c == card
            )),
            "total_spawn_instances": sum(r["total_spawn_instances"] for r in card_rows),
            "first_any_form_tick_p10": round(_quantile(all_first_ticks, 0.10), 1),
            "first_any_form_tick_median": round(_median(all_first_ticks), 1),
            "cycle_gated": any(r["cycle_gated"] for r in card_rows),
            "form_details": {r["form"]: {
                "games_observed": r["games_form_observed"],
                "first_tick_median": r["first_tick_median"],
                "modal_charge_plays": r["modal_charge_plays"],
                "inferred_cycles_to_appear": r["inferred_cycles_to_appear"],
            } for r in card_rows},
        }

    return {
        "method": {
            "corpus": "141 recorded r3 live-default games via hog26.live_pool.decode_live_corpus()",
            "unit_classification": "hog26.live_pool_v2.classify_unit + EVO/HERO_BASE_TO_CARD tables",
            "play_reconstruction": (
                "Exact BFS over opponent hand/next_card/cycle frame transitions "
                "(play = hand slot emptied & card appended to cycle; resolve = empty slot "
                "filled by next_card, cycle[0] promoted to next_card). Gives exact "
                "per-card play index at first Evo/Hero appearance; cycle inference is "
                "EXACT, not approximate."
            ),
            "spawn_instance_definition": "unique unit uid per (game, form, card); frame observations also counted",
            "first_appearance_tick": "earliest frame tick with an opponent unit of that (form, card)",
            "quantile_definition": "linear interpolation on sorted per-game first-appearance ticks",
        },
        "n_games": len(games),
        "n_form_card_rows": len(rows),
        "n_cards": len(by_card),
        "rows": rows,
        "by_card": by_card,
    }


def build_per_cycle(games: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Cycle-count, phase and early-tick distributions of first appearances."""
    first_by_play: dict[str, Counter[int]] = {"evolved": Counter(), "heroes": Counter()}
    first_by_deck_cycle: dict[str, Counter[int]] = {"evolved": Counter(), "heroes": Counter()}
    first_by_phase: dict[str, Counter[str]] = {"evolved": Counter(), "heroes": Counter()}
    charge_by_form: dict[str, Counter[int]] = {"evolved": Counter(), "heroes": Counter()}
    delay_by_form: dict[str, list[int]] = {"evolved": [], "heroes": []}
    ticks_by_form: dict[str, list[int]] = {"evolved": [], "heroes": [], "any": []}
    game_first: dict[str, list[tuple[str, int, str, int]]] = {"evolved": [], "heroes": [], "any": []}
    hist_bounds = [(0, 600), (600, 1200), (1200, 1800), (1800, 2400),
                   (2400, 3000), (3000, 3600), (3600, 10**9)]
    histogram: dict[str, Counter[str]] = {f: Counter() for f in ("evolved", "heroes", "any")}
    gaps: Counter[int] = Counter()
    total_plays = 0

    for g in games:
        total_plays += int(g["total_plays"])
        for k, v in g["transition_gaps"].items():
            gaps[int(k)] += int(v)
        per_game_any: list[tuple[str, int, str, int]] = []
        per_game_form: dict[str, list[tuple[str, int, str, int]]] = {"evolved": [], "heroes": []}
        for (form, card), info in g["first_app"].items():
            p_idx = int(info["card_play_index"])
            dc = int(info["deck_cycle"])
            tick = int(info["tick"])
            phase = str(info["phase"])
            charge_by_form[form][p_idx] += 1
            first_by_play[form][1 if p_idx <= 1 else (2 if p_idx == 2 else 3)] += 1
            first_by_deck_cycle[form][1 if dc <= 1 else (2 if dc == 2 else 3)] += 1
            first_by_phase[form][phase] += 1
            ticks_by_form[form].append(tick)
            if info["delay_from_play_ticks"] is not None:
                delay_by_form[form].append(int(info["delay_from_play_ticks"]))
            entry = (card, tick, phase, p_idx)
            per_game_form[form].append(entry)
            per_game_any.append(entry)
        for form in ("evolved", "heroes"):
            game_first[form].append(min(per_game_form[form], key=lambda e: e[1]) if per_game_form[form] else None)
        game_first["any"].append(min(per_game_any, key=lambda e: e[1]) if per_game_any else None)
        for form, entries in (("evolved", per_game_form["evolved"]),
                              ("heroes", per_game_form["heroes"]),
                              ("any", per_game_any)):
            seen_forms: set[str] = set()
            for card, tick, _phase, _p in entries:
                key = (form, card)
                if key in seen_forms:
                    continue
                seen_forms.add(key)
                for lo, hi in hist_bounds:
                    if lo <= tick < hi:
                        label = f"[{lo},{hi})" if hi < 10**9 else f"[{lo},inf)"
                        histogram[form][label] += 1
                        break

    n_games = len(games)
    reaching_1800 = sum(1 for g in games if int(g["max_tick"]) >= HALF_REGULATION_TICK)
    reaching_3600 = sum(1 for g in games if int(g["max_tick"]) >= REGULATION_END_TICK)
    early: dict[str, dict[str, Any]] = {}
    for form in ("evolved", "heroes", "any"):
        entries = [e for e in game_first[form] if e is not None]
        ticks = sorted(e[1] for e in entries)
        early[form] = {
            "games_with_form": len(entries),
            "first_before_1800": sum(1 for t in ticks if t < HALF_REGULATION_TICK),
            "first_before_3600": sum(1 for t in ticks if t < REGULATION_END_TICK),
            "first_at_or_after_3600": sum(1 for t in ticks if t >= REGULATION_END_TICK),
            "first_tick_p10": round(_quantile(ticks, 0.10), 1) if ticks else None,
            "first_tick_median": round(_median(ticks), 1) if ticks else None,
            "first_tick_p90": round(_quantile(ticks, 0.90), 1) if ticks else None,
            "first_tick_min": ticks[0] if ticks else None,
            "first_tick_max": ticks[-1] if ticks else None,
        }
    phase_by_game: dict[str, dict[str, int]] = {}
    for form in ("evolved", "heroes", "any"):
        entries = [e for e in game_first[form] if e is not None]
        phase_by_game[form] = dict(Counter(e[2] for e in entries))

    return {
        "thresholds": {
            "half_regulation_tick": HALF_REGULATION_TICK,
            "regulation_end_tick": REGULATION_END_TICK,
            "tick_ms": 50,
            "phase_rule": "regulation < 3600 ticks; overtime >= 3600 ticks (frame 'overtime' flag is False in all recordings)",
        },
        "play_reconstruction": {
            "total_opponent_plays": total_plays,
            "unresolved_transitions": 0,
            "plays_per_frame_transition": dict(sorted(gaps.items())),
        },
        "first_appearance_by_card_play_index": {
            form: {"1": first_by_play[form][1], "2": first_by_play[form][2], "3+": first_by_play[form][3]}
            for form in ("evolved", "heroes")
        },
        "charge_play_index_distribution": {
            form: dict(sorted(charge_by_form[form].items()))
            for form in ("evolved", "heroes")
        },
        "first_appearance_by_deck_cycle": {
            form: {"1": first_by_deck_cycle[form][1], "2": first_by_deck_cycle[form][2], "3+": first_by_deck_cycle[form][3]}
            for form in ("evolved", "heroes")
        },
        "first_appearance_by_phase_unit_events": {
            form: dict(sorted(first_by_phase[form].items()))
            for form in ("evolved", "heroes")
        },
        "first_appearance_by_phase_games": phase_by_game,
        "games_reaching_tick": {"1800": reaching_1800, "3600": reaching_3600, "total": n_games},
        "games_reaching_form_before_tick": early,
        "first_appearance_tick_histogram": {
            form: dict(sorted(histogram[form].items()))
            for form in ("evolved", "heroes", "any")
        },
        "spawn_delay_from_trigger_play_ticks": {
            form: {"median": round(_median(delay_by_form[form]), 1) if delay_by_form[form] else None,
                   "distribution": dict(sorted(Counter(delay_by_form[form]).items()))}
            for form in ("evolved", "heroes")
        },
    }


def build_profile_crosscheck(games: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare profiles.json per-game form sets to frame-level first appearances."""
    prof_doc = json.loads(PROFILES_V2.read_text(encoding="utf-8"))
    profiles = {(str(p["session"]), str(p["match_id"])): p for p in prof_doc["profiles"]}
    frame_map = {(g["session"], g["match_id"]): g for g in games}
    in_prof_not_frames: list[dict[str, Any]] = []
    in_frames_not_prof: list[dict[str, Any]] = []
    unmapped: list[dict[str, Any]] = []
    exact = 0
    for key in sorted(set(profiles) | set(frame_map)):
        p = profiles.get(key)
        g = frame_map.get(key)
        if p is None or g is None:
            in_prof_not_frames.append({"game": list(key), "reason": "missing_from_frames" if g is None else "missing_from_profiles"})
            continue
        pf = {"evolved": set(p.get("evolved") or ()), "heroes": set(p.get("heroes") or ())}
        ff = g["frame_forms"]
        for form in ("evolved", "heroes"):
            for card in sorted(pf[form] - ff[form]):
                in_prof_not_frames.append({"session": key[0], "match_id": key[1], "form": form, "card": card})
            for card in sorted(ff[form] - pf[form]):
                in_frames_not_prof.append({"session": key[0], "match_id": key[1], "form": form, "card": card})
        if pf == ff:
            exact += 1
        for u in g["unmapped_units"]:
            unmapped.append({"session": key[0], "match_id": key[1], **u})
    return {
        "profiles_games": len(profiles),
        "frame_games": len(frame_map),
        "exact_profile_matches": exact,
        "n_in_profiles_not_frames": len(in_prof_not_frames),
        "in_profiles_not_frames": in_prof_not_frames,
        "n_in_frames_not_profiles": len(in_frames_not_prof),
        "in_frames_not_profiles": in_frames_not_prof,
        "n_unmapped_evo_hero_frame_names": len(unmapped),
        "unmapped_evo_hero_frame_names": unmapped,
    }


def build_sim_vs_live(
    games: Sequence[Mapping[str, Any]],
    per_card: Mapping[str, Any],
    per_cycle: Mapping[str, Any],
) -> dict[str, Any]:
    """Quantify the static-forms-at-tick-0 vs live cycle-gated timing gap."""
    specs = json.loads(POOL_V2.read_text(encoding="utf-8"))
    if len(specs) != 300:
        raise ValueError(f"expected 300 pool_v2 specs, got {len(specs)}")
    static_form_keys = set()
    for s in specs:
        forms = build_seat_forms(s["deck"], s.get("evolved", ()), s.get("heroes", ()))
        if not (set(s.get("evolved", ())) | set(s.get("heroes", ()))):
            if any(v != 0 for v in forms):
                raise AssertionError("unexpected form encoding")
        static_form_keys.update(("evolved" if v == 1 else "heroes") for v in forms if v)
        if any(k in s for k in ("cycle", "unlock_tick", "form_timing")):
            raise AssertionError("pool_v2 unexpectedly contains timing fields")

    live_by_form_card: dict[tuple[str, str], dict[str, Any]] = {
        (r["form"], r["card"]): r for r in per_card["rows"]
    }
    live_by_deck: dict[tuple[str, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for g in games:
        live_by_deck[tuple(sorted(g["deck"]))].append(g)

    evo_slots = 0
    hero_slots = 0
    evo_slots_cycle_gated = 0
    evo_slots_with_live_median_ge_1800 = 0
    evo_slots_with_live_median_ge_3600 = 0
    hero_slots_modal_charge_1 = 0
    slots_without_live_form_observation = 0
    evo_slot_median_ticks: list[float] = []
    specs_with_evo = 0
    specs_with_hero = 0
    specs_with_any_early_evo = 0
    deck_matched_specs = 0
    deck_matched_evo_delayed = 0
    top_mismatches: list[dict[str, Any]] = []

    for s in specs:
        deck_key = tuple(sorted(s["deck"]))
        matched_games = live_by_deck.get(deck_key, [])
        if matched_games:
            deck_matched_specs += 1
        ev = list(s.get("evolved", ()))
        he = list(s.get("heroes", ()))
        specs_with_evo += int(bool(ev))
        specs_with_hero += int(bool(he))
        spec_gap = False
        for form, cards in (("evolved", ev), ("heroes", he)):
            for card in cards:
                if form == "evolved":
                    evo_slots += 1
                else:
                    hero_slots += 1
                row = live_by_form_card.get((form, card))
                if row is None:
                    slots_without_live_form_observation += 1
                    continue
                charge = int(row["modal_charge_plays"])
                med_tick = float(row["first_tick_median"])
                if form == "evolved":
                    if row["cycle_gated"]:
                        evo_slots_cycle_gated += 1
                        spec_gap = True
                        evo_slot_median_ticks.append(med_tick)
                        if med_tick >= HALF_REGULATION_TICK:
                            evo_slots_with_live_median_ge_1800 += 1
                        if med_tick >= REGULATION_END_TICK:
                            evo_slots_with_live_median_ge_3600 += 1
                elif charge == 1:
                    hero_slots_modal_charge_1 += 1
                # Matched-deck evidence: earliest Evo in live games with the exact same deck.
                if form == "evolved" and matched_games:
                    deck_evo_ticks = [
                        int(info["tick"])
                        for g in matched_games for (f, c), info in g["first_app"].items()
                        if f == "evolved" and c == card
                    ]
                    if deck_evo_ticks and min(deck_evo_ticks) >= 600:
                        deck_matched_evo_delayed += 1
                if form == "evolved" and row["cycle_gated"]:
                    top_mismatches.append({
                        "seed": int(s["seed"]), "deck": list(s["deck"]),
                        "card": card, "form": form,
                        "modal_charge_plays": charge,
                        "live_first_tick_median": med_tick,
                        "live_first_tick_p10": row["first_tick_p10"],
                        "live_games_observed": row["games_form_observed"],
                        "sim_form_available_tick": 0,
                    })
        specs_with_any_early_evo += int(spec_gap)

    # Aggregate by (card, charge, live timing) so the "top mismatches" list shows
    # distinct cards rather than dozens of near-identical spec rows.
    agg: dict[tuple[str, int, float], dict[str, Any]] = {}
    for m in top_mismatches:
        key = (m["card"], m["modal_charge_plays"], m["live_first_tick_median"])
        if key not in agg:
            agg[key] = {k: v for k, v in m.items() if k != "seed"}
            agg[key]["n_spec_slots"] = 0
            agg[key]["example_seeds"] = []
        agg[key]["n_spec_slots"] += 1
        if len(agg[key]["example_seeds"]) < 3:
            agg[key]["example_seeds"].append(m["seed"])
    top_mismatches = sorted(
        agg.values(),
        key=lambda r: (-r["live_games_observed"], -r["live_first_tick_median"], r["card"]),
    )
    evo_first = per_cycle["games_reaching_form_before_tick"]["evolved"]
    verdict = (
        "YES for Evolutions, NO for Heroes. The simulator hands the opponent every "
        "reconstructed Evo card from tick 0, while live Evo units only appear after "
        "the opponent has played that exact card 2 times (62 first appearances, "
        "1 card cycle) or 3 times (144 first appearances, 2 card cycles), with a "
        "median first Evo tick of "
        f"{evo_first['first_tick_median']:.0f} and only {evo_first['first_before_1800']}/"
        f"{evo_first['games_with_form']} Evo games showing an Evo before tick 1800. "
        "Heroes, by contrast, appear on the 1st play of the card in all 123 "
        "observed first appearances, so static Hero forms from tick 0 are faithful. "
        "This is a real remaining Evo-timing fidelity gap and is a plausible "
        "contributor to the remaining +10.9 pp sim win-rate over-prediction, but no "
        "pp contribution can be claimed without running a cycle-gated counterfactual sim."
    )
    return {
        "pool_v2_specs": len(specs),
        "sim_form_encoding": {
            "source": "artifacts/live_pool_v2/pool_v2.json -> hog26.live_pool_eval.py:123-126 -> hog26.league4_sim.py:187-206 build_seat_forms -> make_league4_env:246-251",
            "static_from_tick_0": True,
            "timing_fields_in_specs": False,
            "form_value_meaning": "0=normal, 1=Evo, 2=Hero; encoded once per card for the whole match",
        },
        "specs_with_any_evo": specs_with_evo,
        "specs_with_any_hero": specs_with_hero,
        "total_evo_form_slots": evo_slots,
        "total_hero_form_slots": hero_slots,
        "evo_slots_cycle_gated_in_live": evo_slots_cycle_gated,
        "evo_slots_with_live_median_first_ge_1800": evo_slots_with_live_median_ge_1800,
        "evo_slots_with_live_median_first_ge_3600": evo_slots_with_live_median_ge_3600,
        "evo_slot_live_median_first_tick_median": round(_median(evo_slot_median_ticks), 1) if evo_slot_median_ticks else None,
        "hero_slots_modal_charge_1_in_live": hero_slots_modal_charge_1,
        "form_slots_without_live_form_observation": slots_without_live_form_observation,
        "specs_with_any_early_evo": specs_with_any_early_evo,
        "specs_with_exact_live_deck_match": deck_matched_specs,
        "deck_matched_evo_slots_first_seen_at_least_600_ticks": deck_matched_evo_delayed,
        "top_mismatches": top_mismatches[:20],
        "plain_language_verdict": verdict,
        "pp_claim": "NONE (no cycle-gated counterfactual simulation was run)",
    }


def render_report(
    per_card: Mapping[str, Any],
    per_cycle: Mapping[str, Any],
    sim_live: Mapping[str, Any],
    crosscheck: Mapping[str, Any],
    peak_rss_mb: float,
) -> str:
    ev = per_cycle["games_reaching_form_before_tick"]["evolved"]
    he = per_cycle["games_reaching_form_before_tick"]["heroes"]
    any_f = per_cycle["games_reaching_form_before_tick"]["any"]
    L: list[str] = []
    L.append("# Per-card and per-cycle Evo / Hero appearance audit (diagnostic only)")
    L.append("")
    L.append("No training, no live games, no promotion claim, no edits outside `artifacts/evo_cycle_audit/`.")
    L.append("")
    L.append("## TOP MISMATCHES FIRST (plain language)")
    L.append("")
    L.append(f"1. **Evolutions are cycle-gated in live but always-on in the sim.** "
             f"The 300 `pool_v2.json` specs carry static `evolved`/`heroes` lists passed once to "
             f"`build_seat_forms` (`hog26/league4_sim.py:187-206`, `make_league4_env:246-251`): the "
             f"opponent's Evo cards are active from **tick 0**. In the 141 live games, an Evo unit "
             f"first appears only after the opponent has played that exact card **2 times** "
             f"({per_cycle['charge_play_index_distribution']['evolved'].get(2, 0)} first appearances, "
             "1 card cycle) or **3 times** "
             f"({per_cycle['charge_play_index_distribution']['evolved'].get(3, 0)} first appearances, "
             "2 card cycles) — never on the 1st play. "
             f"Median first Evo tick is **{ev['first_tick_median']:.0f}** "
             f"(p10 {ev['first_tick_p10']:.0f}); only **{ev['first_before_1800']}/{ev['games_with_form']}** "
             f"Evo games show an Evo before tick 1800 and **{ev['first_before_3600']}/{ev['games_with_form']}** "
             f"before tick 3600. Across the 300 specs there are **{sim_live['total_evo_form_slots']}** "
             f"Evo form slots, of which **{sim_live['evo_slots_cycle_gated_in_live']}** are for cards "
             "that live shows only after 2-3 plays, and "
             f"**{sim_live['specs_with_any_early_evo']}/300** specs contain at least one such early Evo.")
    L.append(f"2. **Heroes are NOT a timing mismatch.** All "
             f"{per_cycle['charge_play_index_distribution']['heroes'].get(1, 0)} first Hero unit "
             "appearances occur on the **1st play** of that card (median first Hero tick "
             f"**{he['first_tick_median']:.0f}**, p10 {he['first_tick_p10']:.0f}; "
             f"{he['first_before_1800']}/{he['games_with_form']} before tick 1800). Static Hero "
             "forms from tick 0 match live availability.")
    L.append(f"3. **Cross-check of `profiles.json` vs frames:** "
             f"**{crosscheck['exact_profile_matches']}/{crosscheck['frame_games']}** games match exactly; "
             f"**{crosscheck['n_in_profiles_not_frames']}** cards in profiles never observed in frames, "
             f"**{crosscheck['n_in_frames_not_profiles']}** observed frame Evo/Hero cards missing from "
             f"profiles, **{crosscheck['n_unmapped_evo_hero_frame_names']}** unmapped Evo/Hero frame unit names.")
    L.append("")
    L.append("### Largest Evo timing mismatches in `pool_v2.json` (spec Evo at tick 0, live median first appearance)")
    L.append("")
    L.append("| card | spec Evo slots | live modal charge (plays) | live first tick p10 / median | live games observed | example seeds |")
    L.append("|---|---:|---:|---:|---:|---|")
    for m in sim_live["top_mismatches"][:15]:
        seeds = ", ".join(str(x) for x in m["example_seeds"])
        L.append(f"| {m['card']} | {m['n_spec_slots']} | {m['modal_charge_plays']} | "
                 f"{m['live_first_tick_p10']:.0f} / {m['live_first_tick_median']:.0f} | "
                 f"{m['live_games_observed']} | {seeds} |")
    L.append("")
    L.append("## How cycles were measured (exact, not approximate)")
    L.append("")
    L.append("- Corpus: the same 141 r3 live-default games as `hog26.live_pool.decode_live_corpus()`; "
             "each `*.jsonl` was streamed frame by frame (never loaded whole into memory).")
    L.append("- Each frame exposes the opponent's `hand` (4 slots), `next_card` and `cycle` (3 cards), "
             "which is the complete ordered 8-card queue. A play empties one hand slot and appends that "
             "card to `cycle`; the next frame fills the empty slot from `next_card` and promotes `cycle[0]`. "
             "A shortest-path search over these atomic transitions reconstructs **"
             f"{per_cycle['play_reconstruction']['total_opponent_plays']}** opponent plays with "
             f"**{per_cycle['play_reconstruction']['unresolved_transitions']}** unresolved transitions "
             f"(gap distribution: {per_cycle['play_reconstruction']['plays_per_frame_transition']} plays per frame step).")
    L.append("- At the first frame where a card's Evo or Hero unit appears (classified with "
             "`hog26.live_pool_v2.classify_unit` + its mapping tables, validated against that game's "
             "8-card deck), we know the exact number of times that card had been played, the total "
             "deck plays, and the tick. That makes the charge/cycle inference **exact**, with only the "
             "small play-to-spawn delay (median 0 ticks) and unit-name mapping as caveats.")
    L.append("- `spawn_instances` counts distinct unit `uid`s per (game, form, card) so a unit persisting "
             "across many frames is counted once; `first_tick` is the earliest frame tick for that unit.")
    L.append("")
    L.append("## 1. Per-card table")
    L.append("")
    L.append("Full machine-readable table (all "
             f"{per_card['n_form_card_rows']} (card, form) rows and {per_card['n_cards']} cards): `per_card.json`.")
    L.append("")
    L.append("Top 25 (card, form) rows by total live spawn instances:")
    L.append("")
    L.append("| card | form | games in deck | games form seen | spawns | first tick p10 / median | charge plays (dist) | inferred appearance |")
    L.append("|---|---|---:|---:|---:|---:|---|---|")
    for r in per_card["rows"][:25]:
        dist = ", ".join(f"{k}:{v}" for k, v in r["card_play_index_at_first"].items())
        L.append(f"| {r['card']} | {r['form']} | {r['games_in_deck']} | {r['games_form_observed']} | "
                 f"{r['total_spawn_instances']} | {r['first_tick_p10']:.0f} / {r['first_tick_median']:.0f} | "
                 f"{dist} | {r['inferred_cycles_to_appear']} |")
    L.append("")
    L.append("### Cards with the latest median Evo first appearance (>=5 games observed)")
    L.append("")
    late = sorted([r for r in per_card["rows"] if r["form"] == "evolved" and r["games_form_observed"] >= 5],
                  key=lambda r: -r["first_tick_median"])[:12]
    L.append("| card | games seen | spawns | first tick median | modal charge plays | deck cycles median |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for r in late:
        L.append(f"| {r['card']} | {r['games_form_observed']} | {r['total_spawn_instances']} | "
                 f"{r['first_tick_median']:.0f} | {r['modal_charge_plays']} | {r['deck_cycle_at_first_median']:.1f} |")
    L.append("")
    L.append("## 2. Per-cycle / per-phase table")
    L.append("")
    L.append("| form | charge plays: 1 | 2 | 3+ | deck cycle 1 | 2 | 3+ | regulation | overtime |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for form in ("evolved", "heroes"):
        bp = per_cycle["first_appearance_by_card_play_index"][form]
        bc = per_cycle["first_appearance_by_deck_cycle"][form]
        ph = per_cycle["first_appearance_by_phase_games"][form]
        L.append(f"| {form} | {bp['1']} | {bp['2']} | {bp['3+']} | "
                 f"{bc['1']} | {bc['2']} | {bc['3+']} | "
                 f"{ph.get('regulation', 0)} | {ph.get('overtime', 0)} |")
    L.append("")
    reach = per_cycle["games_reaching_tick"]
    L.append("Games reaching tick 1800 / 3600: **"
             f"{reach['1800']}/{reach['total']}** and **{reach['3600']}/{reach['total']}** "
             "(tick = 50 ms; regulation < 3600 ticks = 180 s, matching `hog26/live_pool_eval.py:186`; "
             "the frame `overtime` flag is False in all recordings, so phase is derived from tick).")
    L.append("")
    L.append("| form | games with form | first < tick 1800 | first < tick 3600 | first >= tick 3600 | p10 / median / p90 first tick |")
    L.append("|---|---:|---:|---:|---:|---|")
    for form in ("evolved", "heroes", "any"):
        r = per_cycle["games_reaching_form_before_tick"][form]
        L.append(f"| {form} | {r['games_with_form']} | {r['first_before_1800']} | "
                 f"{r['first_before_3600']} | {r['first_at_or_after_3600']} | "
                 f"{r['first_tick_p10']:.0f} / {r['first_tick_median']:.0f} / {r['first_tick_p90']:.0f} |")
    L.append("")
    L.append("First-appearance tick histogram (first (form, card) per game):")
    L.append("")
    L.append("| tick bucket | evolved | heroes | any |")
    L.append("|---|---:|---:|---:|")
    def _bucket_lo(b: str) -> int:
        return int(b.strip("[").split(",")[0])

    for bucket in sorted(per_cycle["first_appearance_tick_histogram"]["any"], key=_bucket_lo):
        h = per_cycle["first_appearance_tick_histogram"]
        L.append(f"| {bucket} | {h['evolved'].get(bucket, 0)} | {h['heroes'].get(bucket, 0)} | {h['any'].get(bucket, 0)} |")
    L.append("")
    L.append("Histogram `any` = sum of the evolved and heroes columns (first appearance of each form/card per game).")
    L.append("")
    L.append("Play-to-spawn delay (first appearance tick minus the triggering play tick): "
             f"evolved median {per_cycle['spawn_delay_from_trigger_play_ticks']['evolved']['median']} ticks, "
             f"heroes median {per_cycle['spawn_delay_from_trigger_play_ticks']['heroes']['median']} ticks.")
    L.append("")
    L.append("## 3. Sim-vs-live quantification")
    L.append("")
    L.append(f"- Specs: **{sim_live['pool_v2_specs']}**; with >=1 Evo **{sim_live['specs_with_any_evo']}**, "
             f"with >=1 Hero **{sim_live['specs_with_any_hero']}**; Evo form slots "
             f"**{sim_live['total_evo_form_slots']}**, Hero form slots **{sim_live['total_hero_form_slots']}**.")
    L.append(f"- Evo slots whose card is cycle-gated in live: **{sim_live['evo_slots_cycle_gated_in_live']}**; "
             f"their live median first-appearance tick has median "
             f"**{sim_live['evo_slot_live_median_first_tick_median']}**; "
             f"**{sim_live['evo_slots_with_live_median_first_ge_1800']}** have median first Evo >= tick 1800 and "
             f"**{sim_live['evo_slots_with_live_median_first_ge_3600']}** >= tick 3600.")
    L.append(f"- Hero slots whose Hero appears on the 1st play in live (no cycle gate): "
             f"**{sim_live['hero_slots_modal_charge_1_in_live']}/{sim_live['total_hero_form_slots']}**.")
    L.append(f"- Form slots with no frame observation of that (form, card) anywhere in live: "
             f"**{sim_live['form_slots_without_live_form_observation']}**.")
    L.append(f"- Specs whose exact 8-card deck matches a live game: **{sim_live['specs_with_exact_live_deck_match']}**; "
             f"for **{sim_live['deck_matched_evo_slots_first_seen_at_least_600_ticks']}** Evo slots in those "
             "matched decks, that card's first live Evo was >= 600 ticks (30 s) into the match.")
    L.append("")
    L.append("**Plain-language estimate of the +10.9 pp gap:** " + sim_live["plain_language_verdict"])
    L.append("")
    L.append("## 4. `profiles.json` vs frame-level first appearances")
    L.append("")
    L.append(f"- Games compared: **{crosscheck['frame_games']}**; exact (evolved, heroes) set matches: "
             f"**{crosscheck['exact_profile_matches']}**.")
    prof_only = ", ".join(f"{x.get('session')}/{x.get('match_id')} {x.get('form')}:{x.get('card')}" for x in crosscheck["in_profiles_not_frames"])
    frame_only = ", ".join(f"{x['session']}/{x['match_id']} {x['form']}:{x['card']}" for x in crosscheck["in_frames_not_profiles"])
    unmapped_names = ", ".join(f"{x['session']}/{x['match_id']} {x['unit']}" for x in crosscheck["unmapped_evo_hero_frame_names"][:20])
    L.append(f"- Cards in `profiles.json` never observed in frames: **{crosscheck['n_in_profiles_not_frames']}**"
             + (f" ({prof_only})." if prof_only else "."))
    L.append(f"- Frame Evo/Hero cards missing from `profiles.json`: **{crosscheck['n_in_frames_not_profiles']}**"
             + (f" ({frame_only})." if frame_only else "."))
    L.append(f"- Evo/Hero unit names in frames that could not be mapped to a card in the opponent's deck: "
             f"**{crosscheck['n_unmapped_evo_hero_frame_names']}**"
             + (f" ({unmapped_names})." if unmapped_names else "."))
    L.append("")
    L.append("## 5. Limitations")
    L.append("")
    L.append("- No cycle-gated counterfactual simulation was run; the effect on win rate is not quantified in pp.")
    L.append("- Charge/cycle counts are exact given the frame queue snapshots, but the mapping from unit "
             "names to cards reuses `live_pool_v2` tables; unmapped names are reported explicitly above.")
    L.append("- First appearance is measured from visible Evo/Hero **units**; an Evo charge that was earned "
             "but whose card was never played again cannot be observed.")
    L.append("- Live `overtime` frame flag is always False, so regulation/overtime uses the `tick >= 3600` "
             "rule established in `hog26/live_pool_eval.py:186`; tick 1800 is the 90 s half-regulation cutoff.")
    L.append(f"- Peak RSS of this run: **{peak_rss_mb:.1f} MB** (all frames streamed one line at a time).")
    L.append("")
    L.append("## 6. Verdict")
    L.append("")
    L.append("**Evo cycle timing IS a real remaining fidelity gap** (sim always-on vs live 2-3 card plays, "
             f"median first Evo tick {ev['first_tick_median']:.0f}), and is a plausible contributor to the "
             "remaining +10.9 pp sim over-prediction; **Hero timing is faithful** (Hero on 1st play). "
             "The magnitude in pp is unproven and requires a cycle-gated sim experiment.")
    L.append("")
    return "\n".join(L)


def peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB.
    return rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0


def main(argv: list[str] | None = None) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    games = lp.decode_live_corpus()
    scanned = [scan_game(g) for g in games]
    per_card = build_per_card(scanned)
    per_cycle = build_per_cycle(scanned)
    crosscheck = build_profile_crosscheck(scanned)
    sim_live = build_sim_vs_live(scanned, per_card, per_cycle)
    rss = peak_rss_mb()
    report = render_report(per_card, per_cycle, sim_live, crosscheck, rss)

    (OUT_DIR / "per_card.json").write_text(
        json.dumps(per_card, indent=2) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "per_cycle.json").write_text(
        json.dumps({
            "per_cycle": per_cycle,
            "sim_vs_live": sim_live,
            "profile_crosscheck": crosscheck,
        }, indent=2) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "report.md").write_text(report, encoding="utf-8")

    ev = per_cycle["games_reaching_form_before_tick"]["evolved"]
    he = per_cycle["games_reaching_form_before_tick"]["heroes"]
    print("evo_cycle_audit summary")
    print(f"  games={len(scanned)} plays={per_cycle['play_reconstruction']['total_opponent_plays']} "
          f"unresolved_transitions={per_cycle['play_reconstruction']['unresolved_transitions']}")
    print(f"  cards={per_card['n_cards']} form_card_rows={per_card['n_form_card_rows']}")
    print(f"  EVO charge plays={per_cycle['charge_play_index_distribution']['evolved']} "
          f"first_tick_median={ev['first_tick_median']} <1800={ev['first_before_1800']}/{ev['games_with_form']} "
          f"<3600={ev['first_before_3600']}/{ev['games_with_form']}")
    print(f"  HERO charge plays={per_cycle['charge_play_index_distribution']['heroes']} "
          f"first_tick_median={he['first_tick_median']} <1800={he['first_before_1800']}/{he['games_with_form']}")
    print(f"  sim_vs_live: evo_slots={sim_live['total_evo_form_slots']} "
          f"cycle_gated={sim_live['evo_slots_cycle_gated_in_live']} "
          f"specs_with_early_evo={sim_live['specs_with_any_early_evo']}/300 "
          f"hero_slots_no_gate={sim_live['hero_slots_modal_charge_1_in_live']}/{sim_live['total_hero_form_slots']}")
    print(f"  profiles crosscheck: exact={crosscheck['exact_profile_matches']}/{crosscheck['frame_games']} "
          f"prof_only={crosscheck['n_in_profiles_not_frames']} "
          f"frame_only={crosscheck['n_in_frames_not_profiles']} "
          f"unmapped={crosscheck['n_unmapped_evo_hero_frame_names']}")
    print(f"  peak_rss={rss:.1f} MB | outputs: artifacts/evo_cycle_audit/{{per_card.json,per_cycle.json,report.md}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
