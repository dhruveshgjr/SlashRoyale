"""Stage B0 — live-grounded full-corpus red-BC opponent + pre-registered offline calibration gate.

This file is ADD-ONLY. It never edits an existing source, test, config, checkpoint,
pool or report, never launches a live game, never trains a blue policy and never
claims promotion (R1 LIVE_ONLY_GATES remains binding). Every output goes into
``artifacts/live_opponent_bc/``.

What it does (three subcommands, plus ``all``):

1. ``decode`` — extends the exact ``hog26.evo_cycle_audit.reconstruct_plays``
   decoder from the 141 r3 games to all 569 indexed live games across the 48
   per-session ``artifacts/matches/*/index.jsonl`` files, streaming frames one
   match at a time. Reuses the decoder by import (never edits it). Records every
   unresolved cycle transition explicitly in ``decode_stats.json``; never drops
   one silently. Splits train/val by **session** using
   ``royaleimitate.split.is_validation`` (group-hashed, deterministic).
2. ``train`` — behaviour-clones the decoded exact opponent plays onto the
   installed UniversalCardPolicyV4 ``v80`` actor using the installed BC tooling
   by import (``hog26.train_red_seat_bc`` + ``hog26.finetune_everlight`` +
   ``royaleimitate``/``royalelearn``). Head-only and optional partial-unfreeze
   (head + LSTM core) variants; KL-anchored to v80; exact config + wall time in
   ``train_report.json``.
3. ``gate`` — builds a **new versioned** pool file ``pool_b0.json`` (fresh seeds
   62000..62299, disjoint from all reserved ranges; 16 live r3 archetypes with
   Evo/Hero forms reconstructed from the full 569-game corpus), then evaluates
   the 4 held-out blue checkpoints (``best_blue.pt`` / ``stageC3`` /
   ``best_league2`` / ``stageC4``) in the opt-in ``hog26.accurate_gym`` against
   the trained red-BC opponent. Computes the pre-registered gate of
   ``artifacts/roadmap_60/ROADMAP_60_DECISION_MEMO.md:111`` against exact
   arithmetic and writes ``gate_report.json`` + ``report.md``.

Usage::

    .venv/bin/python -m hog26.live_opponent_bc decode
    .venv/bin/python -m hog26.live_opponent_bc train --train-mode both
    .venv/bin/python -m hog26.live_opponent_bc gate --workers 8 --n-games 300
    .venv/bin/python -m hog26.live_opponent_bc all --workers 8
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import contextlib
import hashlib
import io
import json
import math
import resource
import sys
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import msgspec

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Installed BC / corpus tooling (all read-only imports; zero edits to these files).
from royaleimitate.split import is_validation as ri_is_validation  # noqa: E402
from hog26 import accurate_gym as ag  # noqa: E402
from hog26 import evo_cycle_audit as eca  # noqa: E402
from hog26 import finetune_everlight as fe  # noqa: E402
from hog26 import live_pool as lp  # noqa: E402
from hog26 import live_pool_v2 as lpv2  # noqa: E402
from hog26 import train_red_seat_bc as trbc  # noqa: E402
from hog26.diag_opponent_bc_audit import _compact_obs, _new_opp_units  # noqa: E402
from hog26.diag_transfer_l4 import _card_key, _player_by_team  # noqa: E402
from hog26.firstlight_bridge import FirstLightBridge  # noqa: E402
from hog26.fl_tournament import state_to_frame  # noqa: E402
from hog26.league4_sim import (  # noqa: E402
    DEFAULT_CLIENT,
    HOG26_HERO_IG,
    DeckSpec,
    build_seat_forms,
)
from hog26.synced_firstlight_bridge import SyncedFirstLightBridge  # noqa: E402
from hog26.train_ot_targeted import _enc_local  # noqa: E402

OUT = ROOT / "artifacts" / "live_opponent_bc"
MATCHES_ROOT = lp.MATCHES_ROOT  # artifacts/matches
MASTER_INDEX = MATCHES_ROOT / "index.jsonl"

# Fresh seeds for the B0 evaluation pool: disjoint from all reserved ranges
# (50000+, 60000..60299 pool.json/pool_v2.json, 70000+, 880000+).
B0_SEED_BASE = 62000
B0_N_GAMES = 300
VAL_SESSION_PERCENT = 20  # 20% of the 48 sessions, hashed by session id

# Held-out blue checkpoints and their documented live WRs (held out from B0
# training, which only trains the red opponent). See gate_report.json for
# exact provenance strings.
BLUE_CHECKPOINTS: dict[str, dict[str, Any]] = {
    "r3": {
        "path": "artifacts/Everlight_blue_league_r3/best_blue.pt",
        "live_wr": 66 / 141,
        "live_n": 141,
        "live_wr_provenance": (
            "artifacts/roadmap_60/ROADMAP_60_DECISION_MEMO.md:16,38 "
            "(66W/141 = 46.8% on r3 live corpus; same number in "
            "artifacts/live_pool_eval_r3/eval.json)"
        ),
    },
    "stageC3": {
        "path": "artifacts/Everlight_stageC3_tight/upd_012.pt",
        "live_wr": 17 / 35,
        "live_n": 35,
        "live_wr_provenance": (
            "artifacts/OVERNIGHT_LEAGUE4_REPORT.md:5,12 (17W-18L = 48.6%, n=35) "
            "and artifacts/red_seat_bc/validation.json:13"
        ),
    },
    "best_league2": {
        "path": "artifacts/Everlight_stageB_curriculum/best_league2.pt",
        "live_wr": 29 / 61,
        "live_n": 61,
        "live_wr_provenance": (
            "artifacts/OVERNIGHT_LEAGUE4_REPORT.md:13 (29W-32L = 47.5%, n=61) "
            "and artifacts/red_seat_bc/validation.json:35"
        ),
    },
    "stageC4": {
        "path": "artifacts/Everlight_stageC4_tight/upd_012.pt",
        "live_wr": 0.42,
        "live_n": None,
        "live_wr_is_upper_bound": True,
        "live_wr_provenance": (
            "artifacts/roadmap_60/ROADMAP_60_DECISION_MEMO.md:22,104 "
            "(<=42% bound; stageC4 was never played live, no exact live WR "
            "exists on disk — 0.42 is used as the documented upper bound)"
        ),
    },
}

# S1's pre-registered Spearman baselines (artifacts/live_pool_eval_r3/eval.json:858,880).
S1_SPEARMAN_ALL16 = 0.2285
S1_SPEARMAN_NGE6 = 0.7416

STANDING_RULE_R1 = (
    "R1 LIVE_ONLY_GATES: sim win rate is diagnostic only, never promotion "
    "evidence. Stage B0 trains only the red opponent and never trains a blue policy."
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def peak_rss_gb() -> float:
    """Peak RSS in GiB (macOS ru_maxrss is bytes; Linux is KiB)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (1024.0 ** 3), 3) if sys.platform == "darwin" else round(rss / (1024.0 ** 2), 3)


def peak_rss_total_gb(workers: int = 1) -> float:
    parent = peak_rss_gb()
    children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    child_gb = children / (1024.0 ** 3) if sys.platform == "darwin" else children / (1024.0 ** 2)
    return round(max(parent, child_gb) * max(1, workers) + parent, 3)


def sha256_file(path: str | Path) -> str:
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else ""


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _rank_values(vals: Sequence[float]) -> list[float]:
    """Average ranks (1-based), tie-aware; matches scipy.stats.rankdata('average')."""
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    out = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and vals[order[j]] == vals[order[i]]:
            j += 1
        r = (i + 1 + j) / 2.0
        for k in range(i, j):
            out[order[k]] = r
        i = j
    return out


def _pearson(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or len(a) < 2:
        return 0.0
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den if den > 1e-12 else 0.0


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Tie-aware Spearman rho; verified to reproduce S1's 0.2285 / 0.7416 exactly."""
    return _pearson(_rank_values(a), _rank_values(b))


def wilson90(wins: int, n: int, z: float = 1.64485) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


# ---------------------------------------------------------------------------
# STEP 1: exact full-corpus opponent play decode
# ---------------------------------------------------------------------------

CycleState = tuple[tuple[str, ...], str, tuple[str, ...]]


def _reconstruct_actions(prev: CycleState, cur: CycleState) -> list[tuple[str, str]]:
    """BFS over atomic play/resolve actions, returning ``[(action, played_card), ...]``.

    Uses the exact same transition rules and depth bound as
    ``hog26.evo_cycle_audit.reconstruct_plays`` (imported and cross-checked on
    every transition), adding only the hand-slot action string needed to label
    ``hand_slot`` for BC.
    """
    if prev == cur:
        return []
    q: deque[tuple[CycleState, list[tuple[str, str]]]] = deque([(prev, [])])
    visited: set[CycleState] = {prev}
    while q:
        state, path = q.popleft()
        if state == cur:
            return path
        if len(path) >= eca.MAX_PLAY_SEARCH_DEPTH:
            continue
        actions = ["R"] + [str(i) for i in range(len(state[0])) if state[0][i] != ""]
        for act in actions:
            nxt = eca._step_state(state, act)
            if nxt is None:
                continue
            new_state, played = nxt
            if new_state in visited:
                continue
            visited.add(new_state)
            q.append((new_state, path + [(act, played)]))
    raise ValueError(f"unresolvable cycle transition: {prev} -> {cur}")


def _state_of(fr: Mapping[str, Any], team: int) -> CycleState:
    opp = _player_by_team(list(fr.get("players") or []), team)
    return (
        tuple(str(c) for c in (opp.get("hand") or ())),
        str(opp.get("next_card") or ""),
        tuple(str(c) for c in (opp.get("cycle") or ())),
    )


def indexed_games() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return the 569 session-indexed games plus honest reconciliation metadata."""
    games: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for sdir in sorted(p for p in MATCHES_ROOT.iterdir() if p.is_dir() and (p / "index.jsonl").is_file()):
        session = sdir.name
        with (sdir / "index.jsonl").open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    meta = json.loads(line)
                except json.JSONDecodeError:
                    continue
                mid = str(meta.get("id") or "")
                rel = str(meta.get("file") or "")
                if not mid or not rel:
                    continue
                mf = sdir / rel
                if (session, mid) in seen:
                    raise ValueError(f"duplicate indexed game: {session}/{mid}")
                if not mf.is_file():
                    raise FileNotFoundError(f"missing match file: {mf}")
                if meta.get("outcome") not in ("win", "loss"):
                    raise ValueError(f"unexpected outcome for {session}/{mid}: {meta.get('outcome')}")
                seen.add((session, mid))
                games.append({
                    "session": session,
                    "match_id": mid,
                    "meta": meta,
                    "mf": mf,
                })
    master_ids: set[str] = set()
    if MASTER_INDEX.is_file():
        for line in MASTER_INDEX.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    master_ids.add(str(json.loads(line).get("id") or ""))
                except json.JSONDecodeError:
                    continue
    session_ids = {g["match_id"] for g in games}
    recon = {
        "n_session_indexed_games": len(games),
        "n_sessions": len({g["session"] for g in games}),
        "master_index_rows": len(master_ids),
        "master_vs_session_id_overlap": len(master_ids & session_ids),
        "reconciliation_note": (
            "The 569-game / 260,198-frame corpus is the union of the 48 per-session "
            "index.jsonl files (matches the memo's ~260,198 frames). The top-level "
            "artifacts/matches/index.jsonl (573 rows) is a separate legacy index whose "
            "file paths point to artifacts/matches/matches/*.jsonl and whose IDs have "
            "ZERO overlap with the 48 session indices; it is reported here for honesty "
            "and is not silently merged or double-counted."
        ),
    }
    return games, recon


def session_split(sessions: Sequence[str]) -> tuple[set[str], dict[str, Any]]:
    """Deterministic session-disjoint split via ``royaleimitate.split.is_validation``."""
    uniq = sorted(set(sessions))
    sids = np_uint64([int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "little")
                      for s in uniq])
    held = ri_is_validation(sids, percent=VAL_SESSION_PERCENT)
    val = {s for s, h in zip(uniq, held) if bool(h)}
    train = set(uniq) - val
    return val, {
        "method": "royaleimitate.split.is_validation(sha256(session)[:8] as uint64, percent=20)",
        "n_sessions": len(uniq),
        "n_val_sessions": len(val),
        "n_train_sessions": len(train),
        "val_sessions": sorted(val),
        "train_sessions": sorted(train),
    }


def np_uint64(vals: Sequence[int]):
    import numpy as np
    return np.asarray(vals, dtype=np.uint64)


def scan_game(game: dict[str, Any], split: str) -> dict[str, Any]:
    """Stream one match file, returning decoded plays, form observations and stats."""
    meta = game["meta"]
    session, mid, mf = game["session"], game["match_id"], game["mf"]
    our_team: int | None = int(meta["our_team"]) if meta.get("our_team") is not None else None
    opp_team: int | None = (1 - our_team) if our_team is not None else None
    opp_deck: tuple[str, ...] | None = None
    deck_set: set[str] = set()

    plays: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    first_app: dict[str, dict[str, Any]] = {}
    seen_cards: Counter[str] = Counter()
    transition_gaps: Counter[int] = Counter()
    frame_count = 0
    max_tick = 0
    prev_state: CycleState | None = None
    prev_fr: dict[str, Any] | None = None
    prev_units: list[dict[str, Any]] = []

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
            fr = msgspec.msgpack.decode(base64.b64decode(b64))
            if not isinstance(fr, dict):
                continue
            frame_count += 1
            tick = int(fr.get("tick", 0))
            max_tick = max(max_tick, tick)
            pls = fr.get("players") or []
            if our_team is None:
                our_team = lp._infer_our_team(pls)
                opp_team = 1 - our_team
            assert our_team is not None and opp_team is not None
            if opp_deck is None:
                opp_p = _player_by_team(pls, opp_team)
                d = opp_p.get("deck")
                if d and len(d) == 8:
                    opp_deck = tuple(sorted(str(c).strip() for c in d))
                    deck_set = set(opp_deck)

            state = _state_of(fr, opp_team)
            step_cards: list[tuple[str, str, int]] = []  # (card, action, hand_slot)
            if prev_state is not None and state != prev_state:
                try:
                    actions = _reconstruct_actions(prev_state, state)
                    audit_steps = eca.reconstruct_plays(prev_state, state)
                    audit_plays = [c for c, is_res in audit_steps if not is_res]
                    action_plays = [c for act, c in actions if act != "R"]
                    if audit_plays != action_plays or len(actions) != len(audit_steps):
                        raise ValueError("action path disagrees with evo_cycle_audit.reconstruct_plays")
                    step_cards = [(c, act, int(act)) for act, c in actions if act != "R"]
                except ValueError as exc:
                    unresolved.append({
                        "session": session, "match_id": mid, "tick": tick,
                        "prev_state": list(prev_state), "cur_state": list(state),
                        "error": str(exc),
                    })
            if step_cards:
                transition_gaps[len(step_cards)] += 1
                new_units = _new_opp_units(prev_units, list(fr.get("units") or []), opp_team)
                for card, _act, slot in step_cards:
                    seen_cards[card] += 1
                    matched = [u for u in new_units if _card_key(u.get("name")) == _card_key(card)]
                    chosen = matched if matched else new_units
                    if chosen and len(step_cards) == 1:
                        x, y = int(chosen[0].get("x", -1)), int(chosen[0].get("y", -1))
                        pos_conf = "exact" if matched else "approx_spawn"
                        conf = "high"
                    else:
                        x, y, pos_conf, conf = -1, -1, "unknown", "medium"
                    prev_p = _player_by_team(list((prev_fr or fr).get("players") or []), opp_team)
                    cur_p = _player_by_team(pls, opp_team)
                    if prev_fr is not None:
                        plays.append({
                            "observation": _compact_obs(prev_fr, opp_team),
                            "card": card,
                            "card_key": _card_key(card),
                            "hand_slot": slot,
                            "x": x,
                            "y": y,
                            "tick": tick,
                            "prev_tick": int(prev_fr.get("tick", 0)),
                            "session": session,
                            "match_id": mid,
                            "split": split,
                            "archetype": lp.classify_archetype(opp_deck or ()),
                            "opp_deck": list(opp_deck or ()),
                            "game_outcome": str(meta.get("outcome") or "unknown"),
                            "our_team": int(our_team),
                            "confidence": conf,
                            "position_confidence": pos_conf,
                            "opp_elixir_before": int(prev_p.get("elixir_milli", 0)),
                            "opp_elixir_after": int(cur_p.get("elixir_milli", 0)),
                        })

            for u in fr.get("units") or []:
                if int(u.get("team", -1)) != opp_team:
                    continue
                mapped = eca._map_unit(str(u.get("name")), deck_set)
                if mapped is None:
                    continue
                form, card = mapped
                if card is None:
                    continue
                key = f"{form}:{card}"
                if key not in first_app:
                    first_app[key] = {
                        "form": form, "card": card, "tick": tick,
                        "card_play_index": seen_cards[card],
                    }
            prev_state, prev_fr, prev_units = state, fr, list(fr.get("units") or [])

    return {
        "session": session,
        "match_id": mid,
        "archetype": lp.classify_archetype(opp_deck or ()),
        "deck": list(opp_deck or ()),
        "outcome": str(meta.get("outcome") or "unknown"),
        "our_team": our_team,
        "frame_count": frame_count,
        "max_tick": max_tick,
        "total_plays": len(plays),
        "plays": plays,
        "first_app": first_app,
        "unresolved": unresolved,
        "transition_gaps": dict(transition_gaps),
    }


def run_decode(write_datasets: bool = True) -> dict[str, Any]:
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    games, recon = indexed_games()
    val_sessions, split_info = session_split([g["session"] for g in games])

    plays_path = OUT / "opponent_plays.jsonl"
    train_ds = OUT / "bc_dataset_train.jsonl"
    val_ds = OUT / "bc_dataset_val.jsonl"
    per_game: list[dict[str, Any]] = []
    total_plays = 0
    pos_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    play_counts: Counter[str] = Counter()
    n_train_ds = n_val_ds = 0
    profiles: list[dict[str, Any]] = []

    with plays_path.open("w", encoding="utf-8") as fh_plays, \
            train_ds.open("w", encoding="utf-8") as fh_tr, \
            val_ds.open("w", encoding="utf-8") as fh_va:
        for i, g in enumerate(games, 1):
            split = "val" if g["session"] in val_sessions else "train"
            res = scan_game(g, split)
            n_plays = len(res["plays"])
            n_unres = len(res["unresolved"])
            for row in res["plays"]:
                fh_plays.write(json.dumps(row, sort_keys=True) + "\n")
                pos_counts[row["position_confidence"]] += 1
                split_counts[split] += 1
                play_counts[row["card"]] += 1
                if write_datasets and row["x"] >= 0 and row["y"] >= 0:
                    target = fh_va if split == "val" else fh_tr
                    target.write(json.dumps(row, sort_keys=True) + "\n")
                    if split == "val":
                        n_val_ds += 1
                    else:
                        n_train_ds += 1
            total_plays += n_plays
            per_game.append({
                "session": res["session"], "match_id": res["match_id"],
                "archetype": res["archetype"], "outcome": res["outcome"],
                "split": split, "frame_count": res["frame_count"],
                "max_tick": res["max_tick"], "opponent_plays": n_plays,
                "unresolved_transitions": n_unres,
                "transition_gaps": res["transition_gaps"],
                "unresolved_details": res["unresolved"],
            })
            if res["deck"]:
                profiles.append({
                    "session": res["session"], "match_id": res["match_id"],
                    "deck": res["deck"], "archetype": res["archetype"],
                    "split": split,
                    "evolved": sorted({v["card"] for v in res["first_app"].values() if v["form"] == "evolved"}),
                    "heroes": sorted({v["card"] for v in res["first_app"].values() if v["form"] == "heroes"}),
                    "first_app": res["first_app"],
                })
            if i % 100 == 0 or i == len(games):
                print(f"[B0 decode] {i}/{len(games)} games, {total_plays} plays, "
                      f"{sum(x['unresolved_transitions'] for x in per_game)} unresolved "
                      f"({time.monotonic()-t0:.0f}s)", flush=True)

    total_unresolved = sum(x["unresolved_transitions"] for x in per_game)
    stats = {
        "generated_utc": now_utc(),
        "wall_seconds": round(time.monotonic() - t0, 1),
        "decoder": {
            "source": "hog26.evo_cycle_audit.reconstruct_plays + _step_state (imported, unedited)",
            "method": "exact shortest-path BFS over opponent hand/next_card/cycle transitions",
            "action_slot_crosscheck": "hog26.live_opponent_bc._reconstruct_actions validated against reconstruct_plays on every transition",
        },
        "corpus_reconciliation": recon,
        "split": split_info,
        "total_games": len(games),
        "total_frames": sum(x["frame_count"] for x in per_game),
        "total_reconstructed_opponent_plays": total_plays,
        "total_unresolved_transitions": total_unresolved,
        "coverage_pct": round(100.0 * (1.0 - total_unresolved / max(1, total_unresolved + total_plays)), 4),
        "plays_by_split": dict(split_counts),
        "position_confidence": dict(pos_counts),
        "bc_dataset_rows": {"train": n_train_ds, "val": n_val_ds},
        "unique_opponent_cards": len(play_counts),
        "play_counts": dict(sorted(play_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "unresolved_by_session": dict(Counter(
            {x["session"]: x["unresolved_transitions"] for x in per_game if x["unresolved_transitions"]}
        )),
        "per_game": per_game,
        "peak_rss_gb": peak_rss_gb(),
    }
    write_json(OUT / "decode_stats.json", stats)
    write_json(OUT / "evo_hero_profiles.json", {"n_games": len(profiles), "profiles": profiles})
    print(f"[B0 decode] DONE games={len(games)} plays={total_plays} "
          f"unresolved={total_unresolved} train_ds={n_train_ds} val_ds={n_val_ds} "
          f"wall={stats['wall_seconds']}s peak_rss={stats['peak_rss_gb']} GB", flush=True)
    return stats


# ---------------------------------------------------------------------------
# STEP 2: red-BC training (head-only / partial unfreeze)
# ---------------------------------------------------------------------------

def _trainable_names(mode: str) -> list[str]:
    import torch
    template = torch.load(trbc.V80_CKPT, map_location="cpu", weights_only=False)
    model = fe.load_model("cpu", template["model_state_dict"])
    names = []
    for n, _p in model.named_parameters():
        if trbc._is_trainable_head(n) or (mode == "partial" and n.startswith("lstm_core.")):
            names.append(n)
    del model, template
    return names


def _evaluate_val_nll(model, items, device: str, batch_size: int = 32) -> dict[str, float]:
    import torch
    import torch.nn.functional as F
    from native_runner.training.v4.tensors import concatenate_padded_tensor_records
    model.eval()
    sum_c = sum_t = sum_kl = sum_n = 0.0
    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            chunk = items[start:start + batch_size]
            obs = concatenate_padded_tensor_records(tuple(x[0] for x in chunk)).to(device)
            acts = concatenate_padded_tensor_records(tuple(x[1] for x in chunk)).to(device)
            cl, ll, cm, _tm = trbc._forward_cand_and_target(model, obs, acts, device)
            tc = acts.candidate_index[:, 0].long()
            tl = acts.target_cell[:, 0].long()
            sum_c += float(F.cross_entropy(cl, tc, reduction="sum").cpu())
            sum_t += float(F.cross_entropy(ll, tl, reduction="sum").cpu())
            sum_n += len(chunk)
    return {"val_cand_nll": round(sum_c / max(1.0, sum_n), 4),
            "val_target_nll": round(sum_t / max(1.0, sum_n), 4),
            "val_total_nll": round((sum_c + sum_t) / max(1.0, sum_n), 4)}


def train_one_mode(
    mode: str,
    train_items: Sequence[Any],
    val_items: Sequence[Any],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    kl_coef: float,
    seed: int,
    device: str,
    out_dir: Path,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from native_runner.training.v4.tensors import concatenate_padded_tensor_records

    t0 = time.monotonic()
    template = torch.load(trbc.V80_CKPT, map_location="cpu", weights_only=False)
    seed_sd = template["model_state_dict"]
    model = fe.load_model(device, seed_sd)
    anchor = fe.load_model(device, seed_sd)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    trainable: list[torch.nn.Parameter] = []
    trainable_names: list[str] = []
    for n, p in model.named_parameters():
        ok = trbc._is_trainable_head(n) or (mode == "partial" and n.startswith("lstm_core."))
        p.requires_grad_(ok)
        if ok:
            trainable.append(p)
            trainable_names.append(n)
    if not trainable:
        raise RuntimeError(f"no trainable parameters for mode={mode}")

    opt = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=0.0)
    steps_per_epoch = max(1, (len(train_items) + batch_size - 1) // batch_size)
    total_steps = steps_per_epoch * epochs
    warmup = min(100, max(1, total_steps // 2))
    rng = torch.Generator().manual_seed(int(seed))

    def _lr_at(step: int) -> float:
        if step < warmup:
            return float(lr) * (step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return float(lr) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    log: list[dict[str, Any]] = []
    global_step = 0
    ckpt_path = out_dir / f"red_bc_{mode}.pt"
    for epoch in range(1, epochs + 1):
        t_ep = time.monotonic()
        order = torch.randperm(len(train_items), generator=rng).tolist()
        sum_lc = sum_lt = sum_kl = 0.0
        n_batches = n_nan = 0
        model.eval()  # deterministic LSTM/norm behaviour, exactly as in train_red_seat_bc
        for start in range(0, len(order), batch_size):
            idxs = order[start:start + batch_size]
            obs = concatenate_padded_tensor_records(tuple(train_items[i][0] for i in idxs)).to(device)
            acts = concatenate_padded_tensor_records(tuple(train_items[i][1] for i in idxs)).to(device)
            cl, ll, cm, tm = trbc._forward_cand_and_target(model, obs, acts, device)
            with torch.no_grad():
                acl, all_, _, _ = trbc._forward_cand_and_target(anchor, obs, acts, device)
            tgt_c = acts.candidate_index[:, 0].long()
            tgt_l = acts.target_cell[:, 0].long()
            loss_c = F.cross_entropy(cl, tgt_c)
            loss_t = F.cross_entropy(ll, tgt_l)
            c_lp = F.log_softmax(cl, dim=-1)
            ac_lp = F.log_softmax(acl, dim=-1)
            kl_c = torch.where(cm, c_lp.exp() * (c_lp - ac_lp), torch.zeros_like(c_lp)).sum(dim=-1).mean()
            l_lp = F.log_softmax(ll, dim=-1)
            al_lp = F.log_softmax(all_, dim=-1)
            if tm is not None:
                kl_t = torch.where(tm, l_lp.exp() * (l_lp - al_lp), torch.zeros_like(l_lp)).sum(dim=-1).mean()
            else:
                kl_t = (l_lp.exp() * (l_lp - al_lp)).sum(dim=-1).mean()
            kl = kl_c + kl_t
            loss = loss_c + loss_t + float(kl_coef) * kl
            if not bool(torch.isfinite(loss)):
                n_nan += 1
                opt.zero_grad(set_to_none=True)
                continue
            for pg in opt.param_groups:
                pg["lr"] = _lr_at(global_step)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            global_step += 1
            sum_lc += float(loss_c.detach().cpu())
            sum_lt += float(loss_t.detach().cpu())
            sum_kl += float(kl.detach().cpu())
            n_batches += 1
        rec = {
            "epoch": epoch, "batches": n_batches, "nan_count": n_nan,
            "loss_candidate": round(sum_lc / max(1, n_batches), 4),
            "loss_target": round(sum_lt / max(1, n_batches), 4),
            "kl": round(sum_kl / max(1, n_batches), 4),
            "seconds": round(time.monotonic() - t_ep, 1),
        }
        log.append(rec)
        print(f"[B0 train/{mode}] epoch {epoch}: lc={rec['loss_candidate']} "
              f"lt={rec['loss_target']} kl={rec['kl']} nan={n_nan} "
              f"({rec['seconds']}s)", flush=True)

    val_metrics = _evaluate_val_nll(model, val_items, device)
    out_ckpt = dict(template)
    out_ckpt["model_state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    out_ckpt["live_opponent_bc_meta"] = {
        "mode": mode, "seed": seed, "epochs": epochs, "lr": lr,
        "kl_coef": kl_coef, "n_train_rows": len(train_items),
        "n_val_rows": len(val_items), "val_metrics": val_metrics,
        "generated_utc": now_utc(),
    }
    torch.save(out_ckpt, ckpt_path)
    return {
        "mode": mode,
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "trainable_tensors": len(trainable_names),
        "trainable_param_count": sum(int(p.numel()) for p in trainable),
        "trainable_prefixes": sorted({n.split(".")[0] for n in trainable_names}),
        "n_train_rows": len(train_items),
        "n_val_rows": len(val_items),
        "epochs": log,
        "wall_seconds": round(time.monotonic() - t0, 1),
        "val_metrics": val_metrics,
        "peak_rss_gb": peak_rss_gb(),
    }


def run_train(
    *,
    train_mode: str = "head",
    epochs: int = 3,
    batch_size: int = 32,
    lr: float = 5e-5,
    kl_coef: float = 0.05,
    seed: int = 20261226,
    device: str = "cpu",
) -> dict[str, Any]:
    import torch
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    modes = ["head", "partial"] if train_mode == "both" else [train_mode]
    print(f"[B0 train] tensorizing exact opponent-play BC datasets ({modes})...", flush=True)
    tr_items, tr_stats = trbc._tensorize_dataset(OUT / "bc_dataset_train.jsonl")
    va_items, va_stats = trbc._tensorize_dataset(OUT / "bc_dataset_val.jsonl")
    print(f"[B0 train] train={len(tr_items)} val={len(va_items)} "
          f"tensorize_stats train={tr_stats} val={va_stats}", flush=True)
    if not tr_items or not va_items:
        raise RuntimeError("empty tensorized dataset")

    results = []
    for mode in modes:
        results.append(train_one_mode(
            mode, tr_items, va_items, epochs=epochs, batch_size=batch_size,
            lr=lr, kl_coef=kl_coef, seed=seed, device=device, out_dir=OUT,
        ))
    best = min(results, key=lambda r: r["val_metrics"]["val_total_nll"])
    report = {
        "generated_utc": now_utc(),
        "wall_seconds": round(time.monotonic() - t0, 1),
        "base_checkpoint": trbc.V80_CKPT,
        "base_checkpoint_sha256": sha256_file(trbc.V80_CKPT),
        "bc_tooling_by_import": [
            "hog26.train_red_seat_bc._tensorize_dataset / _forward_cand_and_target / V80_CKPT",
            "hog26.finetune_everlight.load_model",
            "royaleimitate.split.is_validation (session-disjoint split in decode)",
            "royalelearn.obs_layout (installed stack used by native_runner tensorizer)",
        ],
        "config": {
            "train_mode": train_mode, "epochs": epochs, "batch_size": batch_size,
            "lr": lr, "kl_coef": kl_coef, "seed": seed, "device": device,
            "loss": "CE(candidate) + CE(target) + kl_coef * KL(pi || pi_v80)",
            "session_disjoint": True,
        },
        "tensorize_stats": {"train": tr_stats, "val": va_stats},
        "runs": results,
        "selected_checkpoint": best["checkpoint"],
        "selected_mode": best["mode"],
        "selection_rule": "lowest session-held-out val_total_nll",
        "peak_rss_gb": peak_rss_gb(),
        "standing_rule_r1": STANDING_RULE_R1,
    }
    write_json(OUT / "train_report.json", report)
    print(f"[B0 train] DONE selected={report['selected_checkpoint']} "
          f"wall={report['wall_seconds']}s peak_rss={report['peak_rss_gb']} GB", flush=True)
    return report


# ---------------------------------------------------------------------------
# STEP 3: versioned pool + B0 calibration gate
# ---------------------------------------------------------------------------

def build_pool_b0(red_ckpt: str) -> dict[str, Any]:
    """Create the versioned 300-spec B0 pool with fresh, reserved-disjoint seeds."""
    lp.assert_seed_range_disjoint(B0_SEED_BASE, B0_N_GAMES)
    base_specs = lp.build_live_specs(n=B0_N_GAMES, seed_base=B0_SEED_BASE)
    prof_doc = json.loads((OUT / "evo_hero_profiles.json").read_text(encoding="utf-8"))
    profiles = prof_doc["profiles"]

    # Per-deck observed (evolved, heroes) profile frequencies from all 569 games.
    deck_profiles: dict[tuple[str, ...], Counter[tuple[tuple[str, ...], tuple[str, ...]]]] = defaultdict(Counter)
    for p in profiles:
        key = tuple(sorted(p["deck"]))
        if not key or len(key) != 8:
            continue
        deck_profiles[key][(tuple(p["evolved"]), tuple(p["heroes"]))] += 1

    all_profiles = Counter()
    for c in deck_profiles.values():
        all_profiles.update(c)

    specs: list[dict[str, Any]] = []
    fallback = 0
    for s in base_specs:
        key = tuple(sorted(s["deck"]))
        counts = deck_profiles.get(key)
        if not counts:
            # Unseen deck in the fresh spec set: use the modal full-corpus profile
            # (only non-empty forms, so we never invent a form never seen live).
            evo = tuple(sorted({c for (ev, _he), _n in all_profiles.items() for c in ev}))
            he = tuple(sorted({c for (_ev, he_), _n in all_profiles.items() for c in he}))
            fallback += 1
        else:
            # Largest-remainder apportionment across this deck's observed profiles.
            quota = lp.largest_remainder(counts, 1)
            ev, he = next(iter(quota))
        # Only keep cards actually in this deck (build_seat_forms enforces this too).
        ev = tuple(sorted(set(ev) & set(s["deck"])))
        he = tuple(sorted(set(he) & set(s["deck"])))
        spec = dict(s)
        spec["evolved"] = list(ev)
        spec["heroes"] = list(he)
        spec["opp_ckpt"] = str(red_ckpt)
        spec["opp_gate"] = 0.50
        spec["pool_version"] = "b0_full_corpus_v1"
        specs.append(spec)

    pool_path = OUT / "pool_b0.json"
    write_json(pool_path, specs)
    meta = {
        "pool_path": str(pool_path.relative_to(ROOT)),
        "pool_sha256": sha256_file(pool_path),
        "n_specs": len(specs),
        "seed_base": B0_SEED_BASE,
        "seed_range": [B0_SEED_BASE, B0_SEED_BASE + len(specs)],
        "reserved_range_assertion": "lp.assert_seed_range_disjoint passed",
        "archetype_counts": dict(Counter(s["opp_archetype"] for s in specs)),
        "unique_decks": len({tuple(sorted(s["deck"])) for s in specs}),
        "specs_with_evolved": sum(1 for s in specs if s["evolved"]),
        "specs_with_heroes": sum(1 for s in specs if s["heroes"]),
        "evo_hero_source": "evo_hero_profiles.json reconstructed from all 569 indexed games",
        "unseen_deck_modal_fallback_count": fallback,
        "opp_ckpt": str(red_ckpt),
        "opp_gate": 0.50,
        "pool_json_and_pool_v2_untouched": True,
    }
    write_json(OUT / "pool_b0_meta.json", meta)
    return meta


# Per-process bridge cache for the gate runner (reuses warmup across games).
_BRIDGE_CACHE: dict[tuple[str, int, str], Any] = {}


def _get_bridge(ckpt: str, team: int, kind: str, gate_bias: float = 0.50):
    key = (ckpt, int(team), kind)
    b = _BRIDGE_CACHE.get(key)
    if b is None:
        if kind == "blue":
            b = SyncedFirstLightBridge(
                ckpt, team=team, gate_bias=gate_bias, ot_gate_bias=None,
                sample=False, anti_leak_ticks=40, bridge_defense_ticks=0,
                hero_coding="off", enable_hero_abilities=False, synced=True,
            )
        else:
            b = FirstLightBridge(
                ckpt, team=team, gate_bias=gate_bias,
                anti_leak_ticks=40, bridge_defense_ticks=0, counter_efficiency=False,
            )
        _BRIDGE_CACHE[key] = b
    b.reset()
    return b


def _gate_one_game(task: dict[str, Any]) -> dict[str, Any]:
    """Play one accurate-gym game: blue checkpoint vs the red-BC opponent."""
    row: dict[str, Any] = {
        "ckpt": str(task["ckpt_name"]), "seed": int(task["seed"]),
        "seat": int(task["seat"]), "opp_archetype": str(task["opp_archetype"]),
        "deck": list(task["deck"]), "evolved": list(task.get("evolved", ())),
        "heroes": list(task.get("heroes", ())),
        "win": None, "ticks": 0, "overtime": False, "game_over": False,
        "seconds": 0.0, "error": None,
    }
    t0 = time.monotonic()
    env = None
    try:
        seat = int(task["seat"])
        opp_seat = 1 - seat
        opp_spec = DeckSpec(
            name=f"b0_{hashlib.sha1(str(task['deck']).encode()).hexdigest()[:10]}",
            cards=tuple(task["deck"]),
            evolved=tuple(task.get("evolved", ())),
            heroes=tuple(task.get("heroes", ())),
        )
        blue = HOG26_HERO_IG if seat == 0 else opp_spec
        red = opp_spec if seat == 0 else HOG26_HERO_IG
        decision_ms = int(task["decision_ms"])
        max_steps = int(math.ceil(315_000 / decision_ms))
        env = ag.build_accurate_env(
            blue, red, client=DEFAULT_CLIENT,
            command_delay_ticks=int(task["command_delay_ticks"]),
            decision_ms=decision_ms,
        )
        env.reset(seed=int(task["seed"]))
        me = _get_bridge(str(task["blue_ckpt"]), seat, "blue", 0.50)
        opp = _get_bridge(str(task["red_ckpt"]), opp_seat, "red", float(task["opp_gate"]))
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in range(max_steps):
                st = env.battle_state
                if st.game_over:
                    break
                fr_me = state_to_frame(env, st, seat)
                fr_opp = state_to_frame(env, st, opp_seat)
                p_me = me.step(fr_me)
                p_opp = opp.step(fr_opp)
                if p_me is not None:
                    me.sent(True, p_me)
                if p_opp is not None:
                    opp.sent(True, p_opp)
                a_me = _enc_local(env, p_me, seat)
                a_opp = _enc_local(env, p_opp, opp_seat)
                env.step({
                    "blue": a_me if seat == 0 else a_opp,
                    "red": a_opp if seat == 0 else a_me,
                })
            st = env.battle_state
            row["win"] = 1 if (st.game_over and int(st.winner) == seat) else 0
            row["ticks"] = int(st.tick)
            row["overtime"] = int(st.tick) >= 3600
            row["game_over"] = bool(st.game_over)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        row["seconds"] = round(time.monotonic() - t0, 1)
    return row


def _build_gate_tasks(specs: Sequence[Mapping[str, Any]], ckpt_name: str, blue_ckpt: str,
                      red_ckpt: str, n_games: int) -> list[dict[str, Any]]:
    out = []
    for s in list(specs)[:n_games]:
        out.append({
            "ckpt_name": ckpt_name,
            "blue_ckpt": blue_ckpt,
            "red_ckpt": red_ckpt,
            "opp_gate": float(s["opp_gate"]),
            "seed": int(s["seed"]),
            "seat": int(s["seat"]),
            "opp_archetype": str(s["opp_archetype"]),
            "deck": list(s["deck"]),
            "evolved": list(s.get("evolved", ())),
            "heroes": list(s.get("heroes", ())),
            "decision_ms": 500,
            "command_delay_ticks": int(ag.load_calibration()["deploy_delay_ticks"]),
        })
    return out


def run_gate(
    *,
    red_ckpt: str | None = None,
    workers: int = 8,
    n_games: int = B0_N_GAMES,
    checkpoints: Sequence[str] = ("r3", "stageC3", "best_league2", "stageC4"),
) -> dict[str, Any]:
    import torch
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    if red_ckpt is None:
        tr = json.loads((OUT / "train_report.json").read_text(encoding="utf-8"))
        red_ckpt = str((ROOT / tr["selected_checkpoint"]).resolve())
    red_ckpt = str(Path(red_ckpt).resolve())
    if not Path(red_ckpt).is_file():
        raise FileNotFoundError(f"red-BC checkpoint missing: {red_ckpt}")

    pool_meta = build_pool_b0(red_ckpt)
    specs = json.loads((OUT / "pool_b0.json").read_text(encoding="utf-8"))
    calibration = ag.load_calibration()
    tasks: list[dict[str, Any]] = []
    for name in checkpoints:
        info = BLUE_CHECKPOINTS[name]
        tasks.extend(_build_gate_tasks(specs, name, str((ROOT / info["path"]).resolve()), red_ckpt, n_games))

    print(f"[B0 gate] {len(tasks)} games ({len(checkpoints)} ckpts x {n_games}), "
          f"workers={workers}, red={Path(red_ckpt).name}", flush=True)
    rows: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(_gate_one_game, tasks, chunksize=1), 1):
            rows.append(r)
            if i % 40 == 0 or i == len(tasks):
                errs = sum(1 for x in rows if x.get("error"))
                print(f"  [{i}/{len(tasks)}] ({time.monotonic()-t0:.0f}s) errors={errs}", flush=True)

    rows_path = OUT / "gate_rows.jsonl"
    rows_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")

    arches = sorted(lp.LIVE_ARCHETYPE_COUNTS)
    live_wr_by_arch = {a: 100.0 * lp.LIVE_ARCHETYPE_WINS.get(a, 0) / lp.LIVE_ARCHETYPE_COUNTS[a]
                       for a in arches}
    n_ge_6 = [a for a in arches if lp.LIVE_ARCHETYPE_COUNTS[a] >= 6]

    # Spearman of 16 archetypes uses zero sim WR for any archetype with 0 sim games
    # (same convention as S1's evaluation: artifacts/live_pool_eval_r3/eval.json).
    per_ckpt: dict[str, dict[str, Any]] = {}
    for name in checkpoints:
        cr = [r for r in rows if r["ckpt"] == name]
        done = [r for r in cr if r.get("error") is None and r.get("win") is not None]
        by_a: dict[str, list[int]] = defaultdict(list)
        for r in done:
            by_a[r["opp_archetype"]].append(int(r["win"]))
        sim_wr_by_a = {a: (100.0 * sum(by_a[a]) / len(by_a[a]) if by_a[a] else 0.0) for a in arches}
        sim_vec = [sim_wr_by_a[a] for a in arches]
        live_vec = [live_wr_by_arch[a] for a in arches]
        rho16 = spearman(sim_vec, live_vec)
        rho6 = spearman([sim_wr_by_a[a] for a in n_ge_6], [live_wr_by_arch[a] for a in n_ge_6])
        live_info = BLUE_CHECKPOINTS[name]
        live_wr_pct = 100.0 * float(live_info["live_wr"])
        sim_wr_pct = 100.0 * sum(int(r["win"]) for r in done) / max(1, len(done))
        ci = wilson90(sum(int(r["win"]) for r in done), len(done))
        per_ckpt[name] = {
            "path": live_info["path"],
            "checkpoint_sha256": sha256_file(ROOT / live_info["path"]),
            "n_games": len(cr), "completed": len(done),
            "errors": len(cr) - len(done),
            "wins": sum(int(r["win"]) for r in done),
            "sim_wr_pct": round(sim_wr_pct, 2),
            "sim_wilson90_pct": [round(100 * ci[0], 2), round(100 * ci[1], 2)],
            "live_wr_pct": round(live_wr_pct, 2),
            "live_n": live_info["live_n"],
            "live_wr_is_upper_bound": bool(live_info.get("live_wr_is_upper_bound", False)),
            "live_wr_provenance": live_info["live_wr_provenance"],
            "delta_pp": round(sim_wr_pct - live_wr_pct, 2),
            "abs_err_pp": round(abs(sim_wr_pct - live_wr_pct), 2),
            "within_5pp": bool(abs(sim_wr_pct - live_wr_pct) <= 5.0),
            "overtime_pct": round(100.0 * sum(1 for r in done if r["overtime"]) / max(1, len(done)), 1),
            "spearman_all_16_vs_r3_live": round(rho16, 4),
            "spearman_live_n_ge_6_vs_r3_live": round(rho6, 4),
            "per_archetype_sim_wr_pct": {a: round(sim_wr_by_a[a], 2) for a in arches},
            "per_archetype_sim_n": {a: len(by_a[a]) for a in arches},
        }

    # Pre-registered gate arithmetic (memo:111).
    within = [n for n in checkpoints if per_ckpt[n]["within_5pp"]]
    sim_order = sorted(checkpoints, key=lambda n: per_ckpt[n]["sim_wr_pct"], reverse=True)
    live_order = sorted(checkpoints, key=lambda n: per_ckpt[n]["live_wr_pct"], reverse=True)
    sim_ranks = _rank_values([per_ckpt[n]["sim_wr_pct"] for n in checkpoints])
    live_ranks = _rank_values([per_ckpt[n]["live_wr_pct"] for n in checkpoints])
    ckpt_rho = _pearson(sim_ranks, live_ranks)
    # Primary S1-comparable Spearman: r3 checkpoint's archetype WR vs live r3 archetype WR.
    # Also report the mean across all 4 checkpoints.
    rho16_primary = per_ckpt["r3"]["spearman_all_16_vs_r3_live"]
    rho6_primary = per_ckpt["r3"]["spearman_live_n_ge_6_vs_r3_live"]
    rho16_mean = round(sum(per_ckpt[n]["spearman_all_16_vs_r3_live"] for n in checkpoints) / len(checkpoints), 4)
    rho6_mean = round(sum(per_ckpt[n]["spearman_live_n_ge_6_vs_r3_live"] for n in checkpoints) / len(checkpoints), 4)
    c1 = len(within) >= 2
    c2 = (sim_order == live_order) and (ckpt_rho > 0.999)
    c3 = (rho16_primary > S1_SPEARMAN_ALL16) and (rho6_primary > S1_SPEARMAN_NGE6)
    passed = bool(c1 and c2 and c3)

    calibrate = {
        "baseline_s1": {
            "source": "artifacts/live_pool_eval_r3/eval.json:858,880 (memo:111 rounds to 0.23 / 0.74)",
            "spearman_all_16": S1_SPEARMAN_ALL16,
            "spearman_live_n_ge_6": S1_SPEARMAN_NGE6,
        },
        "primary_r3_spearman": {"all_16": rho16_primary, "live_n_ge_6": rho6_primary},
        "mean_across_4_checkpoints": {"all_16": rho16_mean, "live_n_ge_6": rho6_mean},
        "checkpoint_order": {
            "sim_order": sim_order,
            "live_order": live_order,
            "sim_wr_pct": [per_ckpt[n]["sim_wr_pct"] for n in sim_order],
            "live_wr_pct": [per_ckpt[n]["live_wr_pct"] for n in sim_order],
            "checkpoint_spearman": round(ckpt_rho, 4),
        },
    }
    criteria = {
        "C1_at_least_2_within_5pp": {
            "pass": c1, "n_within_5pp": len(within), "checkpoints": within,
            "rule": ">=2 of the 4 blue checkpoints with |sim WR - live WR| <= 5.0 pp",
        },
        "C2_ranking_order_preserved": {
            "pass": c2, "sim_order": sim_order, "live_order": live_order,
            "checkpoint_spearman": round(ckpt_rho, 4),
            "rule": "strict same descending order of the 4 checkpoints (and checkpoint Spearman > 0.999)",
        },
        "C3_spearman_beats_s1": {
            "pass": c3,
            "all_16": {"value": rho16_primary, "threshold_exclusive": S1_SPEARMAN_ALL16,
                       "pass": bool(rho16_primary > S1_SPEARMAN_ALL16)},
            "live_n_ge_6": {"value": rho6_primary, "threshold_exclusive": S1_SPEARMAN_NGE6,
                            "pass": bool(rho6_primary > S1_SPEARMAN_NGE6)},
            "rule": "r3 archetype Spearman > S1's 0.2285 (all-16) and > 0.7416 (n>=6)",
        },
    }
    report = {
        "generated_utc": now_utc(),
        "stage": "B0 pre-registered offline calibration gate",
        "verdict": "PASS" if passed else "FAIL",
        "verdict_plain": (
            "B0 PASS — red-BC opponent calibration is credible; Stage B1 blue PPO authorized."
            if passed else
            "B0 FAIL — STOP per memo:111; do NOT train blue (Stage B1) on an uncalibrated opponent; pivot to Path D/C2."
        ),
        "wall_seconds": round(time.monotonic() - t0, 1),
        "workers": workers,
        "n_games_per_checkpoint": n_games,
        "total_games": len(rows),
        "errors": sum(1 for r in rows if r.get("error")),
        "red_bc_ckpt": str(Path(red_ckpt).relative_to(ROOT)),
        "red_bc_ckpt_sha256": sha256_file(red_ckpt),
        "pool": pool_meta,
        "accurate_gym_wiring": ag.calibration_wiring(calibration),
        "blue_bridge_flags": {
            "gate_bias": 0.50, "ot_gate_bias": None, "anti_leak_ticks": 40,
            "bridge_defense_ticks": 0, "hero_coding": "off", "commit_sync": True,
            "enable_hero_abilities": False,
        },
        "red_bridge_flags": {
            "gate_bias": float(specs[0]["opp_gate"]), "anti_leak_ticks": 40,
            "bridge_defense_ticks": 0, "counter_efficiency": False,
        },
        "live_archetype_wr_pct": {a: round(live_wr_by_arch[a], 2) for a in arches},
        "live_archetype_n": {a: lp.LIVE_ARCHETYPE_COUNTS[a] for a in arches},
        "per_checkpoint": per_ckpt,
        "calibration_vs_s1": calibrate,
        "criteria": criteria,
        "all_criteria_pass": passed,
        "peak_rss_gb": peak_rss_gb(),
        "peak_rss_approx_total_gb": peak_rss_total_gb(workers),
        "budget_ram_gb": 20,
        "standing_rule_r1": STANDING_RULE_R1,
    }
    write_json(OUT / "gate_report.json", report)
    (OUT / "report.md").write_text(render_gate_report(report), encoding="utf-8")
    print(f"[B0 gate] VERDICT {report['verdict']} | within5pp={within} | "
          f"order={sim_order} vs {live_order} (rho={ckpt_rho:.4f}) | "
          f"spearman all16={rho16_primary:.4f} n>=6={rho6_primary:.4f} | "
          f"wall={report['wall_seconds']}s", flush=True)
    return report


def render_gate_report(rep: Mapping[str, Any]) -> str:
    L: list[str] = []
    L.append("# Stage B0 — live-grounded red-BC opponent & pre-registered calibration gate")
    L.append("")
    L.append(f"Generated {rep['generated_utc']}; **VERDICT: {rep['verdict']}**.")
    L.append("")
    L.append("## Plain-language verdict for the hackathon owner")
    L.append("")
    L.append(f"**{rep['verdict_plain']}**")
    L.append("")
    L.append("No blue policy was trained, no live games were played, no protected file or "
             "existing pool/checkpoint/report was modified, and no promotion claim is made "
             "(R1 LIVE_ONLY_GATES stays binding).")
    L.append("")
    L.append("## Setup")
    L.append("")
    ds_path, tr_path = OUT / "decode_stats.json", OUT / "train_report.json"
    if ds_path.is_file():
        ds = json.loads(ds_path.read_text(encoding="utf-8"))
        L.append(f"- Decode: **{ds['total_reconstructed_opponent_plays']} exact opponent plays** "
                 f"from {ds['total_games']} games / {ds['total_frames']} frames, "
                 f"**{ds['total_unresolved_transitions']} unresolved transitions** "
                 f"({ds['coverage_pct']:.4f}% coverage); session-disjoint split "
                 f"({ds['split']['n_train_sessions']} train / {ds['split']['n_val_sessions']} val sessions), "
                 f"BC rows train={ds['bc_dataset_rows']['train']}, val={ds['bc_dataset_rows']['val']}.")
    if tr_path.is_file():
        tr = json.loads(tr_path.read_text(encoding="utf-8"))
        L.append(f"- Red-BC training: selected `{tr['selected_checkpoint']}` "
                 f"(mode `{tr['selected_mode']}`, {tr['config']['epochs']} epochs, "
                 f"lr={tr['config']['lr']}, kl_coef={tr['config']['kl_coef']}, "
                 f"wall={tr['wall_seconds']} s; see `train_report.json`).")
    pl = rep["pool"]
    w = rep["accurate_gym_wiring"]["wired_at_env_level"]
    L.append(f"- Red-BC checkpoint: `{rep['red_bc_ckpt']}` (sha256 `{rep['red_bc_ckpt_sha256'][:16]}…`).")
    L.append(f"- Versioned pool: `{pl['pool_path']}` ({pl['n_specs']} specs, fresh seeds "
             f"{pl['seed_base']}..{pl['seed_base'] + pl['n_specs'] - 1}, "
             f"{pl['specs_with_evolved']} with Evo, {pl['specs_with_heroes']} with Hero; "
             f"`pool.json` / `pool_v2.json` untouched).")
    L.append(f"- Accurate gym: command_delay_ticks={w['command_delay_ticks']}, "
             f"tower_levels={w['tower_levels']}, shuffle={w['shuffle']}, "
             f"client={w['client']}, Evo cycle gating from the engine.")
    L.append(f"- Games: {rep['total_games']} ({rep['n_games_per_checkpoint']} per checkpoint × "
             f"{len(rep['per_checkpoint'])}), workers={rep['workers']}, errors={rep['errors']}.")
    L.append("")
    L.append("## Per-checkpoint results (sim vs known live WR)")
    L.append("")
    L.append("| Checkpoint | Sim W/N | Sim WR | Live WR (n) | Δ pp | Within ±5pp | ρ all-16 | ρ n>=6 |")
    L.append("|---|---:|---:|---:|---:|---|---:|---:|")
    for name, d in rep["per_checkpoint"].items():
        bound = " (≤)" if d["live_wr_is_upper_bound"] else ""
        L.append(f"| `{name}` | {d['wins']}/{d['completed']} | {d['sim_wr_pct']:.1f}% | "
                 f"{d['live_wr_pct']:.1f}%{bound} (n={d['live_n']}) | "
                 f"{d['delta_pp']:+.1f} | {'YES' if d['within_5pp'] else 'NO'} | "
                 f"{d['spearman_all_16_vs_r3_live']:.4f} | "
                 f"{d['spearman_live_n_ge_6_vs_r3_live']:.4f} |")
    L.append("")
    L.append("Live WR provenance:")
    for name, d in rep["per_checkpoint"].items():
        L.append(f"- `{name}`: {d['live_wr_provenance']}")
    L.append("")
    L.append("## Exact pre-registered gate arithmetic (memo:111)")
    L.append("")
    c = rep["criteria"]
    L.append(f"1. **C1 ≥2 checkpoints within ±5 pp:** {c['C1_at_least_2_within_5pp']['n_within_5pp']}/4 "
             f"({', '.join(c['C1_at_least_2_within_5pp']['checkpoints']) or 'none'}) → "
             f"**{'PASS' if c['C1_at_least_2_within_5pp']['pass'] else 'FAIL'}**.")
    co = c["C2_ranking_order_preserved"]
    L.append(f"2. **C2 ranking order preserved:** sim `{', '.join(co['sim_order'])}` vs live "
             f"`{', '.join(co['live_order'])}`; checkpoint Spearman ρ = "
             f"{co['checkpoint_spearman']:.4f} → **{'PASS' if co['pass'] else 'FAIL'}**.")
    c3 = c["C3_spearman_beats_s1"]
    L.append(f"3. **C3 Spearman > S1** (r3 archetype-level, directly comparable to S1's "
             f"{rep['calibration_vs_s1']['baseline_s1']['spearman_all_16']:.4f} / "
             f"{rep['calibration_vs_s1']['baseline_s1']['spearman_live_n_ge_6']:.4f}): "
             f"all-16 ρ = {c3['all_16']['value']:.4f} (>{c3['all_16']['threshold_exclusive']}: "
             f"{'PASS' if c3['all_16']['pass'] else 'FAIL'}); live n≥6 ρ = "
             f"{c3['live_n_ge_6']['value']:.4f} (>{c3['live_n_ge_6']['threshold_exclusive']}: "
             f"{'PASS' if c3['live_n_ge_6']['pass'] else 'FAIL'}). Mean across all 4 "
             f"checkpoints: all-16 ρ = {rep['calibration_vs_s1']['mean_across_4_checkpoints']['all_16']:.4f}, "
             f"n≥6 ρ = {rep['calibration_vs_s1']['mean_across_4_checkpoints']['live_n_ge_6']:.4f}.")
    L.append("")
    L.append(f"**All criteria pass: {rep['all_criteria_pass']} → {rep['verdict']}.**")
    L.append("")
    L.append(f"Peak RSS: {rep['peak_rss_gb']} GiB self / {rep['peak_rss_approx_total_gb']} GiB "
             f"approx total (budget ≤{rep['budget_ram_gb']} GiB). Wall time: {rep['wall_seconds']} s.")
    L.append("")
    L.append(f"**{rep['standing_rule_r1']}**")
    L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hog26.live_opponent_bc")
    ap.add_argument("stage", choices=("decode", "train", "gate", "all"))
    ap.add_argument("--train-mode", choices=("head", "partial", "both"), default="head")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--kl-coef", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--red-ckpt", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-games", type=int, default=B0_N_GAMES)
    args = ap.parse_args(argv)

    if args.stage in ("decode", "all"):
        run_decode()
    if args.stage in ("train", "all"):
        run_train(train_mode=args.train_mode, epochs=args.epochs, batch_size=args.batch_size,
                  lr=args.lr, kl_coef=args.kl_coef, seed=args.seed, device=args.device)
    if args.stage in ("gate", "all"):
        rep = run_gate(red_ckpt=args.red_ckpt, workers=args.workers, n_games=args.n_games)
        # Exit 0 on both verdicts: B0 gate reports the verdict in gate_report.json.
        print(f"Stage B0 finished: {rep['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
