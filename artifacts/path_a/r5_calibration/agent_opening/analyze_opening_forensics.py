#!/usr/bin/env python3
"""Read-only opening-defense forensics across arm1 (150g) and r3 (141g).

CPU-only, stdlib + msgspec only. Reuses the frame-decoding and seat/side
conventions from artifacts/path_a/r5_calibration/track_live_batch.py.
Never writes outside artifacts/path_a/r5_calibration/agent_opening/.
Never touches hog26/, refs/, pyproject.toml, or any .pt checkpoint.

Usage::
    .venv/bin/python artifacts/path_a/r5_calibration/agent_opening/analyze_opening_forensics.py
"""
from __future__ import annotations

import base64
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import msgspec

ROOT = Path(__file__).resolve().parents[4]
MATCHES_ROOT = ROOT / "artifacts" / "matches"
OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "opening_forensics_stats.json"

ARM1_SESSIONS: tuple[str, ...] = tuple(f"r5_live_arm1_b{i}" for i in range(1, 16))
# Exact match to hog26/live_pool.py:LIVE_SESSIONS
R3_SESSIONS: tuple[str, ...] = (
    "blue_league_r3_canary10",
    "blue_league_r3_canary10_part2",
    "blue_league_r3_live30",
    *(f"task20E_climb_b{i}" for i in range(1, 12)),
)

OPENING_TICK = 1000
OT_TICK = 3600
FIRST_K_PLAYS = 20
# 1x elixir regen verified empirically from frames: ~17.857 milli-elixir/tick
# (1 elixir per 56 ticks = 2.8 s at 20 ticks/s).
TICKS_PER_ELIXIR_1X = 56.0
ELIXIR_PER_TICK_1X = 1.0 / TICKS_PER_ELIXIR_1X
ELIXIR_CAP_MILLI = 9950  # accounts for frame quantization at 10.0

HOG26_CARDS: tuple[str, ...] = (
    "HogRider",
    "Musketeer",
    "Cannon",
    "Fireball",
    "Log",
    "IceGolemite",
    "IceSpirits",
    "Skeletons",
)
CARD_COSTS: dict[str, int] = {
    "IceSpirits": 1,
    "Skeletons": 1,
    "IceGolemite": 2,
    "Log": 2,
    "Cannon": 3,
    "HogRider": 4,
    "Musketeer": 4,
    "Fireball": 4,
}


def classify_archetype(deck: Any) -> str:
    """Verbatim copy of hog26/live_pool.py::classify_archetype."""
    s = {str(c).strip() for c in (deck or [])}
    if "Graveyard" in s:
        return "Graveyard"
    if "GoblinDrill" in s:
        return "Goblin Drill"
    if "XBow" in s or "Mortar" in s:
        return "Siege (X-Bow/Mortar)"
    if "LavaHound" in s:
        return "Lava Hound"
    if "Golem" in s:
        return "Golem"
    if "ElixirGolem" in s:
        return "Elixir Golem"
    if "RoyalGiant" in s:
        return "Royal Giant"
    if "ZapMachine" in s or "Sparky" in s:
        return "Sparky"
    if "HogRider" in s:
        return "Hog Cycle"
    if "GoblinBarrel" in s:
        return "Log Bait"
    if "Balloon" in s:
        return "LumberLoon / Balloon"
    if "BattleRam" in s or "RamRider" in s or "Pekka" in s:
        return "Bridge Spam / Pekka"
    if "Giant" in s or "GoblinGiant" in s or "ElectroGiant" in s:
        return "Giant Beatdown"
    if "RoyalHogs" in s:
        return "Royal Hogs"
    if "MegaKnight" in s:
        return "Mega Knight"
    if "Miner" in s:
        return "Miner Control"
    return "Other / Off-Meta"


def player_by_team(players: list[dict[str, Any]], team: int) -> dict[str, Any] | None:
    if 0 <= team < len(players) and players[team].get("team") in (None, team):
        return players[team]
    for p in players:
        if int(p.get("team", -1)) == team:
            return p
    return None


def quantile(vals: list[float], q: float) -> float | None:
    """Linear-interpolation quantile (same as numpy default 'linear')."""
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return float(s[0])
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    frac = pos - lo
    return float(s[lo] + frac * (s[hi] - s[lo]))


def summary_stats(vals: list[float]) -> dict[str, Any]:
    n = len(vals)
    if n == 0:
        return {
            "n": 0, "mean": None, "std": None,
            "min": None, "q1": None, "median": None, "q3": None, "iqr": None, "max": None,
        }
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / (n - 1) if n > 1 else 0.0
    q1 = quantile(vals, 0.25)
    med = quantile(vals, 0.50)
    q3 = quantile(vals, 0.75)
    return {
        "n": n,
        "mean": round(mean, 3),
        "std": round(math.sqrt(var), 3),
        "min": round(min(vals), 3),
        "q1": round(q1, 3) if q1 is not None else None,
        "median": round(med, 3) if med is not None else None,
        "q3": round(q3, 3) if q3 is not None else None,
        "iqr": round(q3 - q1, 3) if (q1 is not None and q3 is not None) else None,
        "max": round(max(vals), 3),
    }


def pct(k: int, n: int) -> float:
    return round(100.0 * k / n, 2) if n else 0.0


def wilson90(w: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.6448536269514722
    p = w / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    hlf = z * math.sqrt(max(0.0, (p * (1 - p) + z * z / (4 * n)) / n)) / den
    return [round(100.0 * max(0.0, cen - hlf), 2), round(100.0 * min(1.0, cen + hlf), 2)]


def mann_whitney_p(xs: list[float], ys: list[float]) -> float | None:
    """Two-sided asymptotic Mann-Whitney U p-value with tie correction."""
    nx, ny = len(xs), len(ys)
    if nx < 5 or ny < 5:
        return None
    combined = [(v, 0) for v in xs] + [(v, 1) for v in ys]
    combined.sort(key=lambda t: t[0])
    ranks = [0.0] * len(combined)
    tie_sum = 0.0
    i = 0
    while i < len(combined):
        j = i
        while j < len(combined) and combined[j][0] == combined[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[k] = avg_rank
        t = j - i
        if t > 1:
            tie_sum += t * t * t - t
        i = j
    r_x = sum(ranks[k] for k in range(len(combined)) if combined[k][1] == 0)
    u_x = r_x - nx * (nx + 1) / 2.0
    mu = nx * ny / 2.0
    n = nx + ny
    var = (nx * ny / 12.0) * (n + 1 - tie_sum / (n * (n - 1)))
    if var <= 0:
        return 1.0
    z = (abs(u_x - mu) - 0.5) / math.sqrt(var)
    z = max(0.0, z)
    return round(math.erfc(z / math.sqrt(2.0)), 6)


def two_prop_p(k1: int, n1: int, k2: int, n2: int) -> float | None:
    if n1 <= 0 or n2 <= 0:
        return None
    p_pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    z = abs(k1 / n1 - k2 / n2) / se
    return round(math.erfc(z / math.sqrt(2.0)), 6)


def nearest_frame_elixir(frames_t: list[tuple[int, float]], tick: int) -> float | None:
    """Return elixir_milli/1000 of the latest frame with frame_tick <= tick,
    or the first frame if tick precedes all frames."""
    if not frames_t:
        return None
    lo, hi = 0, len(frames_t) - 1
    ans = -1
    while lo <= hi:
        mid = (lo + hi) // 2
        if frames_t[mid][0] <= tick:
            ans = mid
            lo = mid + 1
        else:
            hi = mid - 1
    if ans >= 0:
        return frames_t[ans][1]
    return frames_t[0][1]


def classify_damage_source_hint(fr: dict[str, Any], opp_team: int) -> str:
    """Heuristic check at the exact frame our princess tower first lost HP.

    Returns one of: 'spell_only', 'unit_only', 'both_unit_and_spell', 'neither_visible'.
    Not definitive attribution (projectiles/death effects can vanish between frames).
    """
    has_opp_spell = any(int(s.get("team", -1)) == opp_team for s in (fr.get("spells") or []))
    # Exclude KingTower/PrincessTower/building? No, list non-tower units for opp_team.
    has_opp_troop = False
    for u in (fr.get("units") or []):
        if int(u.get("team", -1)) != opp_team:
            continue
        nm = str(u.get("name") or "")
        if nm in ("KingTower", "PrincessTower"):
            continue
        has_opp_troop = True
        break
    if has_opp_spell and has_opp_troop:
        return "both_unit_and_spell"
    if has_opp_spell:
        return "spell_only"
    if has_opp_troop:
        return "unit_only"
    return "neither_visible"


def analyze_match(session: str, idx_row: dict[str, Any]) -> dict[str, Any]:
    sdir = MATCHES_ROOT / session
    mp = sdir / idx_row["file"]
    our_team = int(idx_row["our_team"])
    opp_team = 1 - our_team
    outcome = str(idx_row.get("outcome") or "unknown")
    idx_ticks = int(idx_row.get("ticks") or 0)

    frames: list[dict[str, Any]] = []
    plays_raw: list[dict[str, Any]] = []
    results: dict[Any, bool] = {}
    opp_play_rows: list[dict[str, Any]] = []
    decode_errors = 0

    with mp.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                decode_errors += 1
                continue
            k = row.get("kind")
            if k == "frame":
                raw = row.get("msgpack_b64")
                if not isinstance(raw, str):
                    decode_errors += 1
                    continue
                try:
                    fr = msgspec.msgpack.decode(base64.b64decode(raw))
                except Exception:
                    decode_errors += 1
                    continue
                if isinstance(fr, dict):
                    frames.append(fr)
            elif k == "play":
                plays_raw.append(row)
            elif k == "play_result":
                results[row.get("id")] = bool(row.get("ok"))
            elif k == "opp_play":
                opp_play_rows.append(row)

    frames.sort(key=lambda f: int(f.get("tick") or 0))
    plays_raw.sort(key=lambda p: (int(p.get("tick") or 0), int(p.get("id") or 0)))

    # Initial/max tower HPs
    our_max: list[float] | None = None
    opp_max: list[float] | None = None
    our_deck: list[str] | None = None
    opp_deck: list[str] | None = None

    first_our_p_dmg: int | None = None
    first_our_p_dmg_le1000_hint: str | None = None
    first_our_p_dmg_delta: float = 0.0
    first_our_k_dmg: int | None = None
    first_our_any_dmg: int | None = None
    first_opp_p_dmg: int | None = None
    first_opp_k_dmg: int | None = None
    first_opp_any_dmg: int | None = None

    our_p_hp_at_1000: list[float] | None = None
    opp_p_hp_at_1000: list[float] | None = None
    our_elixir_at_1000: float | None = None
    opp_elixir_at_1000: float | None = None
    our_first_frame_tick: int | None = None
    our_first_frame_elixir: float | None = None
    min_opp_p_hp = math.inf
    min_our_p_hp = math.inf
    reg_crowns: list[int] | None = None

    our_frames_te: list[tuple[int, float]] = []
    opp_frames_te: list[tuple[int, float]] = []

    # Time-weighted elixir metrics over [first_frame_tick, min(last_tick, OPENING_TICK))
    tw_elixir_sum = 0.0
    tw_dt_sum = 0
    cap_ticks_9950 = 0
    cap_ticks_9990 = 0
    opp_cap_ticks_9950 = 0
    opp_tw_elixir_sum = 0.0
    opp_tw_dt_sum = 0
    prev_t: int | None = None
    prev_our_em: float | None = None
    prev_opp_em: float | None = None

    # Track opponent cumulative elixir drop (negative deltas > 0.5 elixir) in opening
    # as a proxy for opponent spending even without opp_play rows (works for r3 + arm1!).
    opp_elixir_spent_proxy_lt1000 = 0.0
    our_elixir_spent_proxy_lt1000 = 0.0
    opp_first_spend_tick: int | None = None
    opp_drops_lt1000: list[tuple[int, float]] = []

    for i, fr in enumerate(frames):
        t = int(fr.get("tick") or 0)
        pls = fr.get("players") or []
        our_p = player_by_team(pls, our_team)
        opp_p = player_by_team(pls, opp_team)
        if our_p is None or opp_p is None:
            continue

        our_thp = [float(x) for x in (our_p.get("tower_hp") or [])]
        opp_thp = [float(x) for x in (opp_p.get("tower_hp") or [])]
        if our_max is None:
            raw_m = our_p.get("tower_max_hp") or our_thp
            our_max = [float(x) for x in raw_m]
            our_deck = list(our_p.get("deck") or [])
        if opp_max is None:
            raw_m = opp_p.get("tower_max_hp") or opp_thp
            opp_max = [float(x) for x in raw_m]
            opp_deck = list(opp_p.get("deck") or [])

        our_em = float(our_p["elixir_milli"]) if our_p.get("elixir_milli") is not None else None
        opp_em = float(opp_p["elixir_milli"]) if opp_p.get("elixir_milli") is not None else None

        if our_em is not None:
            our_frames_te.append((t, our_em / 1000.0))
            if our_first_frame_tick is None:
                our_first_frame_tick = t
                our_first_frame_elixir = our_em / 1000.0
        if opp_em is not None:
            opp_frames_te.append((t, opp_em / 1000.0))

        # Opening integration (<= OPENING_TICK)
        if prev_t is not None and prev_t < OPENING_TICK:
            eff_t = min(t, OPENING_TICK)
            dt = eff_t - prev_t
            if dt > 0:
                if prev_our_em is not None:
                    cur_em_eff = our_em if (t <= OPENING_TICK and our_em is not None) else prev_our_em
                    # If frame crossed OPENING_TICK, clamp linearly only if no drop
                    if t > OPENING_TICK and our_em is not None and our_em >= prev_our_em:
                        frac = (OPENING_TICK - prev_t) / (t - prev_t)
                        cur_em_eff = prev_our_em + frac * (our_em - prev_our_em)
                    tw_elixir_sum += 0.5 * (prev_our_em + cur_em_eff) / 1000.0 * dt
                    tw_dt_sum += dt
                    if prev_our_em >= ELIXIR_CAP_MILLI:
                        cap_ticks_9950 += dt
                    if prev_our_em >= 9990:
                        cap_ticks_9990 += dt
                if prev_opp_em is not None:
                    cur_oem = opp_em if (t <= OPENING_TICK and opp_em is not None) else prev_opp_em
                    if t > OPENING_TICK and opp_em is not None and opp_em >= prev_opp_em:
                        frac = (OPENING_TICK - prev_t) / (t - prev_t)
                        cur_oem = prev_opp_em + frac * (opp_em - prev_opp_em)
                    opp_tw_elixir_sum += 0.5 * (prev_opp_em + cur_oem) / 1000.0 * dt
                    opp_tw_dt_sum += dt
                    if prev_opp_em >= ELIXIR_CAP_MILLI:
                        opp_cap_ticks_9950 += dt
            # Elixir drop detection within t < OPENING_TICK
            if t < OPENING_TICK:
                expected_gain = (t - prev_t) * ELIXIR_PER_TICK_1X * 1000.0
                if prev_opp_em is not None and opp_em is not None:
                    expected_opp = min(10000.0, prev_opp_em + expected_gain)
                    drop = (expected_opp - opp_em) / 1000.0
                    if drop >= 0.75:
                        opp_elixir_spent_proxy_lt1000 += drop
                        opp_drops_lt1000.append((t, round(drop, 2)))
                        if opp_first_spend_tick is None:
                            opp_first_spend_tick = t
                if prev_our_em is not None and our_em is not None:
                    expected_our = min(10000.0, prev_our_em + expected_gain)
                    drop = (expected_our - our_em) / 1000.0
                    if drop >= 0.75:
                        our_elixir_spent_proxy_lt1000 += drop

        if t < OPENING_TICK:
            our_p_hp_at_1000 = our_thp[1:]
            opp_p_hp_at_1000 = opp_thp[1:]
            if our_em is not None:
                our_elixir_at_1000 = our_em / 1000.0
            if opp_em is not None:
                opp_elixir_at_1000 = opp_em / 1000.0

        # Track min princess tower HP over full game
        if len(opp_thp) >= 3:
            min_opp_p_hp = min(min_opp_p_hp, opp_thp[1], opp_thp[2])
        if len(our_thp) >= 3:
            min_our_p_hp = min(min_our_p_hp, our_thp[1], our_thp[2])

        # First damage tracking (vs tower_max_hp)
        our_p_hit = len(our_thp) >= 3 and (our_thp[1] < our_max[1] or our_thp[2] < our_max[2])
        our_k_hit = len(our_thp) >= 1 and our_thp[0] < our_max[0]
        opp_p_hit = len(opp_thp) >= 3 and (opp_thp[1] < opp_max[1] or opp_thp[2] < opp_max[2])
        opp_k_hit = len(opp_thp) >= 1 and opp_thp[0] < opp_max[0]

        if first_our_p_dmg is None and our_p_hit:
            first_our_p_dmg = t
            first_our_p_dmg_delta = (our_max[1] - our_thp[1]) + (our_max[2] - our_thp[2])
            if t < OPENING_TICK:
                first_our_p_dmg_le1000_hint = classify_damage_source_hint(fr, opp_team)
        if first_our_k_dmg is None and our_k_hit:
            first_our_k_dmg = t
        if first_our_any_dmg is None and (our_p_hit or our_k_hit):
            first_our_any_dmg = t

        if first_opp_p_dmg is None and opp_p_hit:
            first_opp_p_dmg = t
        if first_opp_k_dmg is None and opp_k_hit:
            first_opp_k_dmg = t
        if first_opp_any_dmg is None and (opp_p_hit or opp_k_hit):
            first_opp_any_dmg = t

        if t < OT_TICK:
            crowns = fr.get("crowns")
            if isinstance(crowns, (list, tuple)) and len(crowns) >= 2:
                reg_crowns = [int(crowns[0]), int(crowns[1])]

        prev_t = t
        prev_our_em = our_em
        prev_opp_em = opp_em

    # Exact deck sanity check
    deck_ok = bool(our_deck and {"HogRider", "Musketeer", "IceGolemite"}.issubset(set(our_deck)))
    if not deck_ok:
        raise ValueError(f"our_team mismatch in {session}/{idx_row.get('id')}: deck={our_deck}")

    # Damage totals by tick 1000 (sum of HP lost across both princess towers)
    our_p_dmg_by_1000 = 0.0
    opp_p_dmg_by_1000 = 0.0
    if our_p_hp_at_1000 is not None and our_max is not None:
        our_p_dmg_by_1000 = max(0.0, (our_max[1] - our_p_hp_at_1000[0]) + (our_max[2] - our_p_hp_at_1000[1]))
    if opp_p_hp_at_1000 is not None and opp_max is not None:
        opp_p_dmg_by_1000 = max(0.0, (opp_max[1] - opp_p_hp_at_1000[0]) + (opp_max[2] - opp_p_hp_at_1000[1]))

    # First tower damaged (princess)
    if first_our_p_dmg is None and first_opp_p_dmg is None:
        first_p_damaged = "none"
    elif first_our_p_dmg is None:
        first_p_damaged = "theirs"
    elif first_opp_p_dmg is None:
        first_p_damaged = "ours"
    elif first_our_p_dmg < first_opp_p_dmg:
        first_p_damaged = "ours"
    elif first_opp_p_dmg < first_our_p_dmg:
        first_p_damaged = "theirs"
    else:
        first_p_damaged = "simultaneous"

    # First tower damaged (any: king or princess)
    if first_our_any_dmg is None and first_opp_any_dmg is None:
        first_any_damaged = "none"
    elif first_our_any_dmg is None:
        first_any_damaged = "theirs"
    elif first_opp_any_dmg is None:
        first_any_damaged = "ours"
    elif first_our_any_dmg < first_opp_any_dmg:
        first_any_damaged = "ours"
    elif first_opp_any_dmg < first_our_any_dmg:
        first_any_damaged = "theirs"
    else:
        first_any_damaged = "simultaneous"

    # Parse plays: accepted vs attempted
    accepted_plays: list[dict[str, Any]] = []
    attempted_lt1000 = 0
    refused_lt1000 = 0
    refused_total = 0
    ctx_fallback_used = 0
    for p in plays_raw:
        pid = p.get("id")
        ok = results.get(pid, True)
        t = int(p.get("tick") or 0)
        if t < OPENING_TICK:
            attempted_lt1000 += 1
            if not ok:
                refused_lt1000 += 1
        if not ok:
            refused_total += 1
            continue
        # Elixir at play moment
        elixir_val: float | None = None
        ctx = p.get("context")
        if isinstance(ctx, dict) and ctx.get("players"):
            cp = player_by_team(ctx["players"], our_team)
            if cp is not None and cp.get("elixir") is not None:
                elixir_val = float(cp["elixir"])
        if elixir_val is None:
            elixir_val = nearest_frame_elixir(our_frames_te, t)
            ctx_fallback_used += 1
        accepted_plays.append({
            "tick": t,
            "card": str(p.get("card") or ""),
            "elixir": elixir_val,
            "x": p.get("x"),
            "y": p.get("y"),
        })

    # First 20 accepted plays
    first20 = accepted_plays[:FIRST_K_PLAYS]
    first20_elixirs = [p["elixir"] for p in first20 if p["elixir"] is not None]
    tick_20th = first20[-1]["tick"] if len(first20) == FIRST_K_PLAYS else None

    # Opening (tick < OPENING_TICK) accepted plays
    open_plays = [p for p in accepted_plays if p["tick"] < OPENING_TICK]
    open_plays_le1000 = [p for p in accepted_plays if p["tick"] <= OPENING_TICK]
    open_elixirs = [p["elixir"] for p in open_plays if p["elixir"] is not None]
    open_spent = sum(CARD_COSTS.get(p["card"], 0) for p in open_plays)
    open_cards = Counter(p["card"] for p in open_plays)
    all_cards = Counter(p["card"] for p in accepted_plays)

    # Mass-balance leak estimate over [0, last_frame_before_1000]
    # Note: starting elixir at tick 0 is 6.0; regen is 1/56 elixir/tick during 1x.
    # Use actual first frame time/elixir to avoid edge rounding.
    leaked_mass_balance = None
    if our_first_frame_tick is not None and our_first_frame_elixir is not None and our_elixir_at_1000 is not None:
        last_t_lt1000 = max(t for t, _ in our_frames_te if t < OPENING_TICK)
        regen_total = (last_t_lt1000 - our_first_frame_tick) * ELIXIR_PER_TICK_1X
        # Only subtract plays strictly between first_frame_tick and last_t_lt1000
        spent_window = sum(CARD_COSTS.get(p["card"], 0) for p in accepted_plays if our_first_frame_tick <= p["tick"] <= last_t_lt1000)
        leaked_mass_balance = max(0.0, our_first_frame_elixir + regen_total - spent_window - our_elixir_at_1000)

    # HogRider metrics
    hog_ticks = [p["tick"] for p in accepted_plays if p["card"] == "HogRider"]
    hog_ticks_lt1000 = [t for t in hog_ticks if t < OPENING_TICK]
    first_hog_tick = hog_ticks[0] if hog_ticks else None
    avg_hog_tick = (sum(hog_ticks) / len(hog_ticks)) if hog_ticks else None
    avg_hog_tick_lt1000 = (sum(hog_ticks_lt1000) / len(hog_ticks_lt1000)) if hog_ticks_lt1000 else None
    hog_gaps = [hog_ticks[i] - hog_ticks[i - 1] for i in range(1, len(hog_ticks))]
    mean_hog_gap = (sum(hog_gaps) / len(hog_gaps)) if hog_gaps else None
    first_play_tick = accepted_plays[0]["tick"] if accepted_plays else None
    first_play_card = accepted_plays[0]["card"] if accepted_plays else None
    hog_in_first2 = any(p["card"] == "HogRider" for p in accepted_plays[:2])

    # Check if opponent has opp_play rows (arm1 only)
    opp_plays_lt1000_n = sum(1 for r in opp_play_rows if int(r.get("tick") or 0) < OPENING_TICK)

    return {
        "session": session,
        "id": idx_row.get("id"),
        "outcome": outcome,
        "our_team": our_team,
        "ticks": idx_ticks,
        "is_ot": idx_ticks >= OT_TICK,
        "tie_at_3600": reg_crowns == [0, 0],
        "archetype": classify_archetype(opp_deck),
        "opp_deck": sorted(opp_deck or []),
        "decode_errors": decode_errors,
        "n_frames": len(frames),
        "min_opp_p_hp": None if math.isinf(min_opp_p_hp) else min_opp_p_hp,
        "reached_lt1000": min_opp_p_hp < 1000.0,
        "min_our_p_hp": None if math.isinf(min_our_p_hp) else min_our_p_hp,
        # First damage taken / dealt
        "first_our_p_dmg": first_our_p_dmg,
        "first_our_p_dmg_lt1000": (first_our_p_dmg is not None and first_our_p_dmg < OPENING_TICK),
        "first_our_p_dmg_le1000": (first_our_p_dmg is not None and first_our_p_dmg <= OPENING_TICK),
        "first_our_p_dmg_hint": first_our_p_dmg_le1000_hint,
        "first_our_p_dmg_delta": round(first_our_p_dmg_delta, 1),
        "first_our_k_dmg": first_our_k_dmg,
        "first_our_any_dmg": first_our_any_dmg,
        "first_opp_p_dmg": first_opp_p_dmg,
        "first_opp_p_dmg_lt1000": (first_opp_p_dmg is not None and first_opp_p_dmg < OPENING_TICK),
        "first_opp_any_dmg": first_opp_any_dmg,
        "our_p_dmg_by_1000": round(our_p_dmg_by_1000, 1),
        "opp_p_dmg_by_1000": round(opp_p_dmg_by_1000, 1),
        "first_p_damaged": first_p_damaged,
        "first_any_damaged": first_any_damaged,
        # Plays & elixir
        "n_accepted_total": len(accepted_plays),
        "n_attempted_total": len(plays_raw),
        "refused_total": refused_total,
        "refused_lt1000": refused_lt1000,
        "attempted_lt1000": attempted_lt1000,
        "ctx_fallback_used": ctx_fallback_used,
        "first_play_tick": first_play_tick,
        "first_play_card": first_play_card,
        "hog_in_first2": hog_in_first2,
        "n_first20": len(first20),
        "first20_mean_elixir": (sum(first20_elixirs) / len(first20_elixirs)) if first20_elixirs else None,
        "first20_elixirs": first20_elixirs,
        "tick_20th_play": tick_20th,
        "cards_lt1000": len(open_plays),
        "cards_le1000": len(open_plays_le1000),
        "elixir_spent_lt1000": open_spent,
        "open_mean_elixir_at_play": (sum(open_elixirs) / len(open_elixirs)) if open_elixirs else None,
        "open_elixirs_at_play": open_elixirs,
        "frame_tw_elixir_lt1000": (tw_elixir_sum / tw_dt_sum) if tw_dt_sum > 0 else None,
        "cap_ticks_9950_lt1000": cap_ticks_9950,
        "cap_ticks_9990_lt1000": cap_ticks_9990,
        "elixir_leaked_cap_lt1000": cap_ticks_9950 * ELIXIR_PER_TICK_1X,
        "elixir_leaked_mb_lt1000": leaked_mass_balance,
        "opp_frame_tw_elixir_lt1000": (opp_tw_elixir_sum / opp_tw_dt_sum) if opp_tw_dt_sum > 0 else None,
        "opp_cap_ticks_9950_lt1000": opp_cap_ticks_9950,
        "opp_elixir_spent_proxy_lt1000": round(opp_elixir_spent_proxy_lt1000, 3),
        "our_elixir_spent_proxy_lt1000": round(our_elixir_spent_proxy_lt1000, 3),
        "opp_first_spend_tick": opp_first_spend_tick,
        "opp_plays_lt1000_n": opp_plays_lt1000_n if opp_play_rows else None,
        # HogRider
        "hog_total": len(hog_ticks),
        "hog_lt1000": len(hog_ticks_lt1000),
        "hog_per_1000_ticks": (1000.0 * len(hog_ticks) / idx_ticks) if idx_ticks > 0 else None,
        "first_hog_tick": first_hog_tick,
        "avg_hog_tick": avg_hog_tick,
        "avg_hog_tick_lt1000": avg_hog_tick_lt1000,
        "hog_ticks_all": hog_ticks,
        "hog_ticks_lt1000": hog_ticks_lt1000,
        "mean_hog_gap": mean_hog_gap,
        # Cards
        "open_cards": {c: int(open_cards.get(c, 0)) for c in HOG26_CARDS},
        "all_cards": {c: int(all_cards.get(c, 0)) for c in HOG26_CARDS},
    }


def load_cohort(sessions: tuple[str, ...]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for s in sessions:
        idx_path = MATCHES_ROOT / s / "index.jsonl"
        if not idx_path.is_file():
            raise FileNotFoundError(f"missing index.jsonl: {idx_path}")
        with idx_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                idx_row = json.loads(line)
                rows.append(analyze_match(s, idx_row))
    return rows


def damage_bucket(t: int | None) -> str:
    if t is None:
        return "never"
    if t < 500:
        return "0-499"
    if t < 1000:
        return "500-999"
    if t < 2000:
        return "1000-1999"
    if t < 3600:
        return "2000-3599"
    return ">=3600"


def summarize_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    dmg_ticks = [float(r["first_our_p_dmg"]) for r in rows if r["first_our_p_dmg"] is not None]
    any_dmg_ticks = [float(r["first_our_any_dmg"]) for r in rows if r["first_our_any_dmg"] is not None]
    opp_dmg_ticks = [float(r["first_opp_p_dmg"]) for r in rows if r["first_opp_p_dmg"] is not None]
    n_lt1000 = sum(1 for r in rows if r["first_our_p_dmg_lt1000"])
    n_le1000 = sum(1 for r in rows if r["first_our_p_dmg_le1000"])
    n_no_dmg = sum(1 for r in rows if r["first_our_p_dmg"] is None)
    n_opp_lt1000 = sum(1 for r in rows if r["first_opp_p_dmg_lt1000"])
    n_opp_no_dmg = sum(1 for r in rows if r["first_opp_p_dmg"] is None)

    buckets = Counter(damage_bucket(r["first_our_p_dmg"]) for r in rows)
    first_p_cnt = Counter(r["first_p_damaged"] for r in rows)
    first_any_cnt = Counter(r["first_any_damaged"] for r in rows)
    dmg_hints = Counter(r["first_our_p_dmg_hint"] for r in rows if r["first_our_p_dmg_lt1000"])

    # Play-weighted vs game-mean elixir
    f20_game_means = [float(r["first20_mean_elixir"]) for r in rows if r["first20_mean_elixir"] is not None]
    f20_all_vals = [float(x) for r in rows for x in r["first20_elixirs"]]
    open_game_means = [float(r["open_mean_elixir_at_play"]) for r in rows if r["open_mean_elixir_at_play"] is not None]
    open_all_vals = [float(x) for r in rows for x in r["open_elixirs_at_play"]]
    t20_vals = [float(r["tick_20th_play"]) for r in rows if r["tick_20th_play"] is not None]

    # Hog metrics
    hog_total = [float(r["hog_total"]) for r in rows]
    hog_lt1000 = [float(r["hog_lt1000"]) for r in rows]
    hog_per_1k = [float(r["hog_per_1000_ticks"]) for r in rows if r["hog_per_1000_ticks"] is not None]
    first_hog = [float(r["first_hog_tick"]) for r in rows if r["first_hog_tick"] is not None]
    avg_hog_game = [float(r["avg_hog_tick"]) for r in rows if r["avg_hog_tick"] is not None]
    avg_hog_all_plays = [float(t) for r in rows for t in r["hog_ticks_all"]]
    avg_hog_open_plays = [float(t) for r in rows for t in r["hog_ticks_lt1000"]]
    avg_hog_open_game = [float(r["avg_hog_tick_lt1000"]) for r in rows if r["avg_hog_tick_lt1000"] is not None]
    hog_gaps = [float(r["mean_hog_gap"]) for r in rows if r["mean_hog_gap"] is not None]

    # First tower damaged ticks by side
    first_p_ticks_by_side = {
        "ours": summary_stats([float(r["first_our_p_dmg"]) for r in rows if r["first_p_damaged"] == "ours"]),
        "theirs": summary_stats([float(r["first_opp_p_dmg"]) for r in rows if r["first_p_damaged"] == "theirs"]),
        "simultaneous": summary_stats([float(r["first_our_p_dmg"]) for r in rows if r["first_p_damaged"] == "simultaneous"]),
    }

    # Card mixes (per-game means and % share)
    open_card_totals = {c: sum(r["open_cards"][c] for r in rows) for c in HOG26_CARDS}
    open_total_plays = sum(open_card_totals.values())
    all_card_totals = {c: sum(r["all_cards"][c] for r in rows) for c in HOG26_CARDS}
    all_total_plays = sum(all_card_totals.values())
    total_ticks_sum = sum(r["ticks"] for r in rows)

    return {
        "n": n,
        "ticks": summary_stats([float(r["ticks"]) for r in rows]),
        "ot_count": sum(1 for r in rows if r["is_ot"]),
        "ot_pct": pct(sum(1 for r in rows if r["is_ot"]), n),
        "tie_at_3600_count": sum(1 for r in rows if r["tie_at_3600"]),
        "tie_at_3600_pct": pct(sum(1 for r in rows if r["tie_at_3600"]), n),
        "reached_lt1000_count": sum(1 for r in rows if r["reached_lt1000"]),
        "reached_lt1000_pct": pct(sum(1 for r in rows if r["reached_lt1000"]), n),
        # First damage taken (our princess)
        "first_our_p_dmg_tick": summary_stats(dmg_ticks),
        "first_our_p_dmg_lt1000_count": n_lt1000,
        "first_our_p_dmg_lt1000_pct_all": pct(n_lt1000, n),
        "first_our_p_dmg_lt1000_pct_damaged": pct(n_lt1000, len(dmg_ticks)),
        "first_our_p_dmg_le1000_count": n_le1000,
        "first_our_p_dmg_le1000_pct_all": pct(n_le1000, n),
        "no_our_p_dmg_count": n_no_dmg,
        "no_our_p_dmg_pct": pct(n_no_dmg, n),
        "our_p_dmg_buckets": {k: int(buckets.get(k, 0)) for k in ("0-499", "500-999", "1000-1999", "2000-3599", ">=3600", "never")},
        "our_p_dmg_lt1000_source_hints": dict(dmg_hints),
        "first_our_any_dmg_tick": summary_stats(any_dmg_ticks),
        "our_p_dmg_by_1000": summary_stats([float(r["our_p_dmg_by_1000"]) for r in rows]),
        # First damage dealt (opp princess)
        "first_opp_p_dmg_tick": summary_stats(opp_dmg_ticks),
        "first_opp_p_dmg_lt1000_count": n_opp_lt1000,
        "first_opp_p_dmg_lt1000_pct_all": pct(n_opp_lt1000, n),
        "no_opp_p_dmg_count": n_opp_no_dmg,
        "no_opp_p_dmg_pct": pct(n_opp_no_dmg, n),
        "opp_p_dmg_by_1000": summary_stats([float(r["opp_p_dmg_by_1000"]) for r in rows]),
        # First tower damaged
        "first_p_damaged_counts": {k: int(first_p_cnt.get(k, 0)) for k in ("ours", "theirs", "simultaneous", "none")},
        "first_p_damaged_pct": {k: pct(int(first_p_cnt.get(k, 0)), n) for k in ("ours", "theirs", "simultaneous", "none")},
        "first_p_damaged_ticks": first_p_ticks_by_side,
        "first_any_damaged_counts": {k: int(first_any_cnt.get(k, 0)) for k in ("ours", "theirs", "simultaneous", "none")},
        # First 20 plays & first 1000 ticks
        "n_lt_20_plays": sum(1 for r in rows if r["n_first20"] < FIRST_K_PLAYS),
        "first20_elixir_game_mean": summary_stats(f20_game_means),
        "first20_elixir_play_weighted": summary_stats(f20_all_vals),
        "tick_20th_play": summary_stats(t20_vals),
        "first_play_tick": summary_stats([float(r["first_play_tick"]) for r in rows if r["first_play_tick"] is not None]),
        "cards_lt1000": summary_stats([float(r["cards_lt1000"]) for r in rows]),
        "cards_le1000": summary_stats([float(r["cards_le1000"]) for r in rows]),
        "attempted_lt1000": summary_stats([float(r["attempted_lt1000"]) for r in rows]),
        "refused_lt1000_sum": sum(r["refused_lt1000"] for r in rows),
        "refused_total_sum": sum(r["refused_total"] for r in rows),
        "elixir_spent_lt1000": summary_stats([float(r["elixir_spent_lt1000"]) for r in rows]),
        "open_elixir_at_play_game_mean": summary_stats(open_game_means),
        "open_elixir_at_play_play_weighted": summary_stats(open_all_vals),
        "frame_tw_elixir_lt1000": summary_stats([float(r["frame_tw_elixir_lt1000"]) for r in rows if r["frame_tw_elixir_lt1000"] is not None]),
        "cap_ticks_9950_lt1000": summary_stats([float(r["cap_ticks_9950_lt1000"]) for r in rows]),
        "elixir_leaked_cap_lt1000": summary_stats([float(r["elixir_leaked_cap_lt1000"]) for r in rows]),
        "elixir_leaked_mb_lt1000": summary_stats([float(r["elixir_leaked_mb_lt1000"]) for r in rows if r["elixir_leaked_mb_lt1000"] is not None]),
        "opp_frame_tw_elixir_lt1000": summary_stats([float(r["opp_frame_tw_elixir_lt1000"]) for r in rows if r["opp_frame_tw_elixir_lt1000"] is not None]),
        "opp_cap_ticks_9950_lt1000": summary_stats([float(r["opp_cap_ticks_9950_lt1000"]) for r in rows]),
        "opp_elixir_spent_proxy_lt1000": summary_stats([float(r["opp_elixir_spent_proxy_lt1000"]) for r in rows]),
        "our_elixir_spent_proxy_lt1000": summary_stats([float(r["our_elixir_spent_proxy_lt1000"]) for r in rows]),
        "opp_first_spend_tick": summary_stats([float(r["opp_first_spend_tick"]) for r in rows if r["opp_first_spend_tick"] is not None]),
        # HogRider
        "hog_total": summary_stats(hog_total),
        "hog_lt1000": summary_stats(hog_lt1000),
        "hog_ge1_lt1000_count": sum(1 for r in rows if r["hog_lt1000"] >= 1),
        "hog_ge1_lt1000_pct": pct(sum(1 for r in rows if r["hog_lt1000"] >= 1), n),
        "hog_0_all_game_count": sum(1 for r in rows if r["hog_total"] == 0),
        "hog_per_1000_ticks": summary_stats(hog_per_1k),
        "first_hog_tick": summary_stats(first_hog),
        "avg_hog_tick_game_mean": summary_stats(avg_hog_game),
        "avg_hog_tick_play_weighted": summary_stats(avg_hog_all_plays),
        "avg_hog_tick_lt1000_game_mean": summary_stats(avg_hog_open_game),
        "avg_hog_tick_lt1000_play_weighted": summary_stats(avg_hog_open_plays),
        "mean_hog_gap": summary_stats(hog_gaps),
        "hog_first_play_count": sum(1 for r in rows if r["first_play_card"] == "HogRider"),
        "hog_first_play_pct": pct(sum(1 for r in rows if r["first_play_card"] == "HogRider"), n),
        "hog_in_first2_count": sum(1 for r in rows if r["hog_in_first2"]),
        "hog_in_first2_pct": pct(sum(1 for r in rows if r["hog_in_first2"]), n),
        # Cards
        "open_cards_total": open_card_totals,
        "open_cards_per_game": {c: round(open_card_totals[c] / n, 4) for c in HOG26_CARDS},
        "open_cards_share_pct": {c: pct(open_card_totals[c], open_total_plays) for c in HOG26_CARDS},
        "open_total_plays_per_game": round(open_total_plays / n, 4),
        "all_cards_total": all_card_totals,
        "all_cards_per_game": {c: round(all_card_totals[c] / n, 4) for c in HOG26_CARDS},
        "all_cards_per_1000_ticks": {c: round(1000.0 * all_card_totals[c] / total_ticks_sum, 4) if total_ticks_sum else 0.0 for c in HOG26_CARDS},
        "all_cards_share_pct": {c: pct(all_card_totals[c], all_total_plays) for c in HOG26_CARDS},
        "all_total_plays_per_game": round(all_total_plays / n, 4),
    }


def analyze_cohort(name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    wins = [r for r in rows if r["outcome"] == "win"]
    losses = [r for r in rows if r["outcome"] == "loss"]
    draws = [r for r in rows if r["outcome"] == "draw"]
    w_sum = summarize_subset(wins)
    l_sum = summarize_subset(losses)
    d_sum = summarize_subset(draws) if draws else None

    # Card mix comparison W vs L
    card_cmp_open: dict[str, Any] = {}
    card_cmp_all: dict[str, Any] = {}
    for c in HOG26_CARDS:
        wp = w_sum["open_cards_per_game"][c]
        lp = l_sum["open_cards_per_game"][c]
        diff = wp - lp
        pct_diff = (100.0 * diff / lp) if lp > 0 else None
        p_mw = mann_whitney_p([float(r["open_cards"][c]) for r in wins], [float(r["open_cards"][c]) for r in losses])
        card_cmp_open[c] = {
            "w_per_game": round(wp, 3),
            "l_per_game": round(lp, 3),
            "diff_w_minus_l": round(diff, 3),
            "pct_diff_vs_l": round(pct_diff, 1) if pct_diff is not None else None,
            "w_share_pct": w_sum["open_cards_share_pct"][c],
            "l_share_pct": l_sum["open_cards_share_pct"][c],
            "share_pp_diff": round(w_sum["open_cards_share_pct"][c] - l_sum["open_cards_share_pct"][c], 2),
            "mw_p": p_mw,
        }

        awp = w_sum["all_cards_per_game"][c]
        alp = l_sum["all_cards_per_game"][c]
        adiff = awp - alp
        apct = (100.0 * adiff / alp) if alp > 0 else None
        wp1k = w_sum["all_cards_per_1000_ticks"][c]
        lp1k = l_sum["all_cards_per_1000_ticks"][c]
        pct1k = (100.0 * (wp1k - lp1k) / lp1k) if lp1k > 0 else None
        card_cmp_all[c] = {
            "w_per_game": round(awp, 3),
            "l_per_game": round(alp, 3),
            "diff_w_minus_l": round(adiff, 3),
            "pct_diff_vs_l": round(apct, 1) if apct is not None else None,
            "w_per_1k": round(wp1k, 3),
            "l_per_1k": round(lp1k, 3),
            "pct_diff_per_1k": round(pct1k, 1) if pct1k is not None else None,
            "w_share_pct": w_sum["all_cards_share_pct"][c],
            "l_share_pct": l_sum["all_cards_share_pct"][c],
        }

    # Conditioned win rates (excluding draws in W/(W+L), also show W/N)
    def cond_wr(pred) -> dict[str, Any]:
        sub = [r for r in rows if pred(r)]
        cw = sum(1 for r in sub if r["outcome"] == "win")
        cl = sum(1 for r in sub if r["outcome"] == "loss")
        cd = sum(1 for r in sub if r["outcome"] == "draw")
        cn = len(sub)
        return {
            "n": cn, "w": cw, "l": cl, "d": cd,
            "wr_all_pct": pct(cw, cn),
            "wilson90": wilson90(cw, cn),
        }

    conditioned = {
        "took_p_dmg_lt1000": cond_wr(lambda r: r["first_our_p_dmg_lt1000"]),
        "no_p_dmg_lt1000": cond_wr(lambda r: not r["first_our_p_dmg_lt1000"]),
        "dealt_p_dmg_lt1000": cond_wr(lambda r: r["first_opp_p_dmg_lt1000"]),
        "no_opp_p_dmg_lt1000": cond_wr(lambda r: not r["first_opp_p_dmg_lt1000"]),
        "first_damaged_ours": cond_wr(lambda r: r["first_p_damaged"] == "ours"),
        "first_damaged_theirs": cond_wr(lambda r: r["first_p_damaged"] == "theirs"),
        "first_damaged_sim_or_none": cond_wr(lambda r: r["first_p_damaged"] in ("simultaneous", "none")),
        "hog_ge1_lt1000": cond_wr(lambda r: r["hog_lt1000"] >= 1),
        "hog_0_lt1000": cond_wr(lambda r: r["hog_lt1000"] == 0),
        "hog_ge2_lt1000": cond_wr(lambda r: r["hog_lt1000"] >= 2),
        "cards_lt1000_le3": cond_wr(lambda r: r["cards_lt1000"] <= 3),
        "cards_lt1000_4_5": cond_wr(lambda r: 4 <= r["cards_lt1000"] <= 5),
        "cards_lt1000_ge6": cond_wr(lambda r: r["cards_lt1000"] >= 6),
    }

    # Key tests W vs L
    tests = {
        "first_our_p_dmg_tick_mw_p": mann_whitney_p(
            [float(r["first_our_p_dmg"]) for r in wins if r["first_our_p_dmg"] is not None],
            [float(r["first_our_p_dmg"]) for r in losses if r["first_our_p_dmg"] is not None],
        ),
        "first_our_p_dmg_lt1000_z_p": two_prop_p(
            w_sum["first_our_p_dmg_lt1000_count"], w_sum["n"],
            l_sum["first_our_p_dmg_lt1000_count"], l_sum["n"],
        ),
        "our_p_dmg_by_1000_mw_p": mann_whitney_p(
            [float(r["our_p_dmg_by_1000"]) for r in wins],
            [float(r["our_p_dmg_by_1000"]) for r in losses],
        ),
        "opp_p_dmg_by_1000_mw_p": mann_whitney_p(
            [float(r["opp_p_dmg_by_1000"]) for r in wins],
            [float(r["opp_p_dmg_by_1000"]) for r in losses],
        ),
        "first_opp_p_dmg_tick_mw_p": mann_whitney_p(
            [float(r["first_opp_p_dmg"]) for r in wins if r["first_opp_p_dmg"] is not None],
            [float(r["first_opp_p_dmg"]) for r in losses if r["first_opp_p_dmg"] is not None],
        ),
        "first_damaged_ours_z_p": two_prop_p(
            w_sum["first_p_damaged_counts"]["ours"], w_sum["n"],
            l_sum["first_p_damaged_counts"]["ours"], l_sum["n"],
        ),
        "cards_lt1000_mw_p": mann_whitney_p(
            [float(r["cards_lt1000"]) for r in wins],
            [float(r["cards_lt1000"]) for r in losses],
        ),
        "elixir_spent_lt1000_mw_p": mann_whitney_p(
            [float(r["elixir_spent_lt1000"]) for r in wins],
            [float(r["elixir_spent_lt1000"]) for r in losses],
        ),
        "frame_tw_elixir_lt1000_mw_p": mann_whitney_p(
            [float(r["frame_tw_elixir_lt1000"]) for r in wins if r["frame_tw_elixir_lt1000"] is not None],
            [float(r["frame_tw_elixir_lt1000"]) for r in losses if r["frame_tw_elixir_lt1000"] is not None],
        ),
        "first20_elixir_game_mean_mw_p": mann_whitney_p(
            [float(r["first20_mean_elixir"]) for r in wins if r["first20_mean_elixir"] is not None],
            [float(r["first20_mean_elixir"]) for r in losses if r["first20_mean_elixir"] is not None],
        ),
        "tick_20th_play_mw_p": mann_whitney_p(
            [float(r["tick_20th_play"]) for r in wins if r["tick_20th_play"] is not None],
            [float(r["tick_20th_play"]) for r in losses if r["tick_20th_play"] is not None],
        ),
        "hog_total_mw_p": mann_whitney_p(
            [float(r["hog_total"]) for r in wins],
            [float(r["hog_total"]) for r in losses],
        ),
        "hog_per_1000_ticks_mw_p": mann_whitney_p(
            [float(r["hog_per_1000_ticks"]) for r in wins if r["hog_per_1000_ticks"] is not None],
            [float(r["hog_per_1000_ticks"]) for r in losses if r["hog_per_1000_ticks"] is not None],
        ),
        "hog_lt1000_mw_p": mann_whitney_p(
            [float(r["hog_lt1000"]) for r in wins],
            [float(r["hog_lt1000"]) for r in losses],
        ),
        "first_hog_tick_mw_p": mann_whitney_p(
            [float(r["first_hog_tick"]) for r in wins if r["first_hog_tick"] is not None],
            [float(r["first_hog_tick"]) for r in losses if r["first_hog_tick"] is not None],
        ),
        "avg_hog_tick_game_mean_mw_p": mann_whitney_p(
            [float(r["avg_hog_tick"]) for r in wins if r["avg_hog_tick"] is not None],
            [float(r["avg_hog_tick"]) for r in losses if r["avg_hog_tick"] is not None],
        ),
        "opp_elixir_spent_proxy_lt1000_mw_p": mann_whitney_p(
            [float(r["opp_elixir_spent_proxy_lt1000"]) for r in wins],
            [float(r["opp_elixir_spent_proxy_lt1000"]) for r in losses],
        ),
        "ticks_mw_p": mann_whitney_p(
            [float(r["ticks"]) for r in wins],
            [float(r["ticks"]) for r in losses],
        ),
    }

    # Archetype breakdown of early damage taken (<1000)
    by_arch: dict[str, dict[str, Any]] = {}
    arch_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        arch_groups[r["archetype"]].append(r)
    for arch, ar in sorted(arch_groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        aw = sum(1 for r in ar if r["outcome"] == "win")
        al = sum(1 for r in ar if r["outcome"] == "loss")
        ad = sum(1 for r in ar if r["outcome"] == "draw")
        early_all = sum(1 for r in ar if r["first_our_p_dmg_lt1000"])
        early_l = sum(1 for r in ar if r["outcome"] == "loss" and r["first_our_p_dmg_lt1000"])
        early_w = sum(1 for r in ar if r["outcome"] == "win" and r["first_our_p_dmg_lt1000"])
        by_arch[arch] = {
            "n": len(ar), "w": aw, "l": al, "d": ad,
            "early_dmg_all": early_all, "early_dmg_pct": pct(early_all, len(ar)),
            "early_dmg_losses": early_l, "early_dmg_losses_pct": pct(early_l, al),
            "early_dmg_wins": early_w, "early_dmg_wins_pct": pct(early_w, aw),
        }

    # Reactive vs passive opening check: stratify by opponent spend proxy >= 6 vs < 6
    # AND by first damage taken < 1000
    draw_details = [
        {
            "session": r["session"], "id": r["id"], "archetype": r["archetype"],
            "ticks": r["ticks"], "first_our_p_dmg": r["first_our_p_dmg"],
            "first_opp_p_dmg": r["first_opp_p_dmg"], "first_p_damaged": r["first_p_damaged"],
            "cards_lt1000": r["cards_lt1000"], "elixir_spent_lt1000": r["elixir_spent_lt1000"],
            "hog_total": r["hog_total"], "hog_lt1000": r["hog_lt1000"],
            "first_hog_tick": r["first_hog_tick"],
        }
        for r in draws
    ]

    # Diagnostic: Log & Cannon counts in early-damaged games vs clean openings
    def cards_given_early(subset: list[dict[str, Any]]) -> dict[str, float]:
        sn = len(subset)
        if sn == 0:
            return {}
        return {c: round(sum(r["open_cards"][c] for r in subset) / sn, 3) for c in HOG26_CARDS}

    strat_open_cards = {
        "took_dmg_lt1000": {
            "n": sum(1 for r in rows if r["first_our_p_dmg_lt1000"]),
            "cards": cards_given_early([r for r in rows if r["first_our_p_dmg_lt1000"]]),
        },
        "no_dmg_lt1000": {
            "n": sum(1 for r in rows if not r["first_our_p_dmg_lt1000"]),
            "cards": cards_given_early([r for r in rows if not r["first_our_p_dmg_lt1000"]]),
        },
    }

    return {
        "name": name,
        "games": len(rows),
        "wins": len(wins),
        "losses": len(losses),
        "draws": len(draws),
        "wr_pct": pct(len(wins), len(rows)),
        "seats": dict(Counter(r["our_team"] for r in rows)),
        "decode_errors": sum(r["decode_errors"] for r in rows),
        "ctx_fallback_total": sum(r["ctx_fallback_used"] for r in rows),
        "wins_summary": w_sum,
        "losses_summary": l_sum,
        "draws_summary": d_sum,
        "draws_detail": draw_details,
        "card_cmp_open_lt1000": card_cmp_open,
        "card_cmp_all_game": card_cmp_all,
        "conditioned_wr": conditioned,
        "tests": tests,
        "by_archetype_early_dmg": by_arch,
        "strat_open_cards_by_early_dmg": strat_open_cards,
    }


def main() -> int:
    print("[forensics] Loading arm1 (r5_live_arm1_b1..b15)...")
    arm1_rows = load_cohort(ARM1_SESSIONS)
    print(f"[forensics] arm1: {len(arm1_rows)} games")

    print("[forensics] Loading r3 (hog26/live_pool.py:LIVE_SESSIONS)...")
    r3_rows = load_cohort(R3_SESSIONS)
    print(f"[forensics] r3: {len(r3_rows)} games")

    # Verify expected counts
    assert len(arm1_rows) == 150, f"arm1 count {len(arm1_rows)} != 150"
    assert sum(1 for r in arm1_rows if r["outcome"] == "win") == 76
    assert sum(1 for r in arm1_rows if r["outcome"] == "loss") == 73
    assert sum(1 for r in arm1_rows if r["outcome"] == "draw") == 1
    assert len(r3_rows) == 141, f"r3 count {len(r3_rows)} != 141"
    assert sum(1 for r in r3_rows if r["outcome"] == "win") == 66
    assert sum(1 for r in r3_rows if r["outcome"] == "loss") == 75
    assert sum(1 for r in r3_rows if r["outcome"] == "draw") == 0

    # Extra check: arm1 early slices (b1-b2 vs b3-b15, and first 20 losses chronologically)
    arm1_losses_chrono = [r for r in arm1_rows if r["outcome"] == "loss"]
    first20_losses = arm1_losses_chrono[:20]
    b12_losses = [r for r in arm1_rows if r["session"] in ("r5_live_arm1_b1", "r5_live_arm1_b2") and r["outcome"] == "loss"]
    b315_losses = [r for r in arm1_rows if r["session"] not in ("r5_live_arm1_b1", "r5_live_arm1_b2") and r["outcome"] == "loss"]
    arm1_never_lt1000_losses = [r for r in arm1_rows if r["outcome"] == "loss" and not r["reached_lt1000"]]
    r3_never_lt1000_losses = [r for r in r3_rows if r["outcome"] == "loss" and not r["reached_lt1000"]]

    # Per-session early-damage table for arm1 (to verify where 17/20 came from!)
    arm1_by_session = {}
    for s in ARM1_SESSIONS:
        sr = [r for r in arm1_rows if r["session"] == s]
        sl = [r for r in sr if r["outcome"] == "loss"]
        sw = [r for r in sr if r["outcome"] == "win"]
        arm1_by_session[s] = {
            "w": len(sw), "l": len(sl), "d": len(sr) - len(sw) - len(sl),
            "l_dmg_lt1000": sum(1 for r in sl if r["first_our_p_dmg_lt1000"]),
            "w_dmg_lt1000": sum(1 for r in sw if r["first_our_p_dmg_lt1000"]),
        }

    # Check if any King-before-Princess games exist across both cohorts
    king_before_p = []
    for cohort_name, rows in (("arm1", arm1_rows), ("r3", r3_rows)):
        for r in rows:
            fk = r["first_our_k_dmg"]
            fp = r["first_our_p_dmg"]
            if fk is not None and (fp is None or fk < fp):
                king_before_p.append({
                    "cohort": cohort_name, "session": r["session"], "id": r["id"],
                    "outcome": r["outcome"], "first_k": fk, "first_p": fp,
                })

    # Verify Log +49% / Cannon +18% note: check ALL-GAME and OPENING ratios W vs L AND arm1 vs r3
    report = {
        "arm1": analyze_cohort("arm1", arm1_rows),
        "r3": analyze_cohort("r3", r3_rows),
        "combined": analyze_cohort("combined", arm1_rows + r3_rows),
        "arm1_slices": {
            "first20_losses_dmg_lt1000": sum(1 for r in first20_losses if r["first_our_p_dmg_lt1000"]),
            "first20_losses_n": len(first20_losses),
            "b1_b2_losses_dmg_lt1000": sum(1 for r in b12_losses if r["first_our_p_dmg_lt1000"]),
            "b1_b2_losses_n": len(b12_losses),
            "b3_b15_losses_dmg_lt1000": sum(1 for r in b315_losses if r["first_our_p_dmg_lt1000"]),
            "b3_b15_losses_n": len(b315_losses),
            "never_reached_losses_n": len(arm1_never_lt1000_losses),
            "never_reached_losses_dmg_lt1000": sum(1 for r in arm1_never_lt1000_losses if r["first_our_p_dmg_lt1000"]),
            "by_session": arm1_by_session,
        },
        "r3_slices": {
            "never_reached_losses_n": len(r3_never_lt1000_losses),
            "never_reached_losses_dmg_lt1000": sum(1 for r in r3_never_lt1000_losses if r["first_our_p_dmg_lt1000"]),
        },
        "king_damaged_before_princess": king_before_p,
        "notes": {
            "elixir_regen_1x": f"1 elixir / {TICKS_PER_ELIXIR_1X:.0f} ticks (2.8 s at 20 ticks/s)",
            "opening_window": f"tick < {OPENING_TICK} (0..49.95 s)",
            "play_filter": "accepted plays only (play_result.ok == True)",
            "tower_damage_def": "tower_hp[i] < tower_max_hp[i] for princess indices i in (1, 2)",
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[forensics] Wrote {OUT_JSON}")

    # Concise stdout verification summary
    for key in ("arm1", "r3", "combined"):
        c = report[key]
        ws, ls = c["wins_summary"], c["losses_summary"]
        print(f"\n=== {key.upper()} ({c['games']}g: {c['wins']}W-{c['losses']}L-{c['draws']}D, WR={c['wr_pct']}%) ===")
        print(f"  First our princess dmg tick: W med={ws['first_our_p_dmg_tick']['median']} [{ws['first_our_p_dmg_tick']['q1']}, {ws['first_our_p_dmg_tick']['q3']}] | L med={ls['first_our_p_dmg_tick']['median']} [{ls['first_our_p_dmg_tick']['q1']}, {ls['first_our_p_dmg_tick']['q3']}] | p={c['tests']['first_our_p_dmg_tick_mw_p']}")
        print(f"  Our princess dmg <1000:      W {ws['first_our_p_dmg_lt1000_count']}/{ws['n']} ({ws['first_our_p_dmg_lt1000_pct_all']}%) | L {ls['first_our_p_dmg_lt1000_count']}/{ls['n']} ({ls['first_our_p_dmg_lt1000_pct_all']}%) | p={c['tests']['first_our_p_dmg_lt1000_z_p']}")
        print(f"  No our princess dmg ever:    W {ws['no_our_p_dmg_count']}/{ws['n']} ({ws['no_our_p_dmg_pct']}%) | L {ls['no_our_p_dmg_count']}/{ls['n']} ({ls['no_our_p_dmg_pct']}%)")
        print(f"  Our dmg taken by t=1000:     W med={ws['our_p_dmg_by_1000']['median']} mean={ws['our_p_dmg_by_1000']['mean']} | L med={ls['our_p_dmg_by_1000']['median']} mean={ls['our_p_dmg_by_1000']['mean']} | p={c['tests']['our_p_dmg_by_1000_mw_p']}")
        print(f"  Opp dmg taken by t=1000:     W med={ws['opp_p_dmg_by_1000']['median']} mean={ws['opp_p_dmg_by_1000']['mean']} | L med={ls['opp_p_dmg_by_1000']['median']} mean={ls['opp_p_dmg_by_1000']['mean']} | p={c['tests']['opp_p_dmg_by_1000_mw_p']}")
        print(f"  First tower damaged (P):     W {ws['first_p_damaged_pct']} | L {ls['first_p_damaged_pct']}")
        print(f"  First20 elixir (game mean):  W mean={ws['first20_elixir_game_mean']['mean']} med={ws['first20_elixir_game_mean']['median']} | L mean={ls['first20_elixir_game_mean']['mean']} med={ls['first20_elixir_game_mean']['median']} | p={c['tests']['first20_elixir_game_mean_mw_p']}")
        print(f"  Tick of 20th play:           W med={ws['tick_20th_play']['median']} | L med={ls['tick_20th_play']['median']} | p={c['tests']['tick_20th_play_mw_p']}")
        print(f"  Cards played <1000:          W mean={ws['cards_lt1000']['mean']} med={ws['cards_lt1000']['median']} | L mean={ls['cards_lt1000']['mean']} med={ls['cards_lt1000']['median']} | p={c['tests']['cards_lt1000_mw_p']}")
        print(f"  Elixir spent <1000:          W mean={ws['elixir_spent_lt1000']['mean']} med={ws['elixir_spent_lt1000']['median']} | L mean={ls['elixir_spent_lt1000']['mean']} med={ls['elixir_spent_lt1000']['median']} | p={c['tests']['elixir_spent_lt1000_mw_p']}")
        print(f"  Frame TW elixir <1000:       W mean={ws['frame_tw_elixir_lt1000']['mean']} med={ws['frame_tw_elixir_lt1000']['median']} | L mean={ls['frame_tw_elixir_lt1000']['mean']} med={ls['frame_tw_elixir_lt1000']['median']} | p={c['tests']['frame_tw_elixir_lt1000_mw_p']}")
        print(f"  Elixir leaked cap <1000:     W mean={ws['elixir_leaked_cap_lt1000']['mean']} med={ws['elixir_leaked_cap_lt1000']['median']} | L mean={ls['elixir_leaked_cap_lt1000']['mean']} med={ls['elixir_leaked_cap_lt1000']['median']}")
        print(f"  Opp spend proxy <1000:       W mean={ws['opp_elixir_spent_proxy_lt1000']['mean']} med={ws['opp_elixir_spent_proxy_lt1000']['median']} | L mean={ls['opp_elixir_spent_proxy_lt1000']['mean']} med={ls['opp_elixir_spent_proxy_lt1000']['median']} | p={c['tests']['opp_elixir_spent_proxy_lt1000_mw_p']}")
        print(f"  Hog total/game:              W mean={ws['hog_total']['mean']} med={ws['hog_total']['median']} | L mean={ls['hog_total']['mean']} med={ls['hog_total']['median']} | p={c['tests']['hog_total_mw_p']}")
        print(f"  Hog per 1000 ticks:          W mean={ws['hog_per_1000_ticks']['mean']} med={ws['hog_per_1000_ticks']['median']} | L mean={ls['hog_per_1000_ticks']['mean']} med={ls['hog_per_1000_ticks']['median']} | p={c['tests']['hog_per_1000_ticks_mw_p']}")
        print(f"  Hog <1000/game:              W mean={ws['hog_lt1000']['mean']} (>=1: {ws['hog_ge1_lt1000_pct']}%) | L mean={ls['hog_lt1000']['mean']} (>=1: {ls['hog_ge1_lt1000_pct']}%) | p={c['tests']['hog_lt1000_mw_p']}")
        print(f"  First Hog tick:              W med={ws['first_hog_tick']['median']} [{ws['first_hog_tick']['q1']}, {ws['first_hog_tick']['q3']}] | L med={ls['first_hog_tick']['median']} [{ls['first_hog_tick']['q1']}, {ls['first_hog_tick']['q3']}] | p={c['tests']['first_hog_tick_mw_p']}")
        print(f"  Avg Hog tick (game mean):    W mean={ws['avg_hog_tick_game_mean']['mean']} med={ws['avg_hog_tick_game_mean']['median']} | L mean={ls['avg_hog_tick_game_mean']['mean']} med={ls['avg_hog_tick_game_mean']['median']} | p={c['tests']['avg_hog_tick_game_mean_mw_p']}")
        print(f"  Game ticks:                  W med={ws['ticks']['median']} mean={ws['ticks']['mean']} | L med={ls['ticks']['median']} mean={ls['ticks']['mean']} | p={c['tests']['ticks_mw_p']}")
        print("  Opening card mix (<1000) W vs L:")
        for card in HOG26_CARDS:
            cm = c["card_cmp_open_lt1000"][card]
            print(f"    {card:12s}: W={cm['w_per_game']:.3f} L={cm['l_per_game']:.3f} diff={cm['diff_w_minus_l']:+.3f} ({cm['pct_diff_vs_l']:+.1f}%) share={cm['w_share_pct']:.1f}% vs {cm['l_share_pct']:.1f}% mw_p={cm['mw_p']}")
    print("\n=== ARM1 SLICES ===")
    print(json.dumps({k: v for k, v in report["arm1_slices"].items() if k != "by_session"}, indent=2))
    print("R3 never-reached losses:", report["r3_slices"])
    print("King damaged before princess:", report["king_damaged_before_princess"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
