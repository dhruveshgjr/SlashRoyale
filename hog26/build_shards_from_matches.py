"""Turn recorded live matches into detailed training data.

Reads ``artifacts/matches/index.jsonl`` + its per-match JSONL files and writes:

* ``artifacts/matches/training/decisions.jsonl`` — one rich row per decision,
  with the full board context at the decision frame (both hands, elixir,
  cycle, crowns, tower HP, unit/spell counts), whether the play actually
  succeeded, and the match outcome label. No replay needed, so nothing is lost.
* ``artifacts/bc_live/<engine>/...`` — behaviour-cloning shards produced by the
  same ``write_rows`` pipeline as ``build_bc_v3``, so ``train_bc_v3`` can learn
  from your live games. Only our seat's plays are labelled; opponent plays are
  not in the live logs, so the replayed board has no enemy actions (the raw
  frames in the decisions export still contain the real enemy board).

Run from the repository root::

    .venv/bin/python -m hog26.build_shards_from_matches
    .venv/bin/python -m hog26.build_shards_from_matches --only-wins --matches 150
    .venv/bin/python -m hog26.build_shards_from_matches --activate  # point train_bc_v3 here
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import msgspec

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # running as a script, not -m: make `hog26` importable
    sys.path.insert(0, str(ROOT))

from royaleimitate.replays import CARD_NAMES  # noqa: E402
from royaleviser.model import Frame  # noqa: E402

from .build_bc_v2 import write_rows  # noqa: E402
from .env26 import build_env_26, make_learner_26  # noqa: E402

NAME_TO_KEY = {str(v): str(k) for k, v in CARD_NAMES.items()}
DEFAULT_MATCH_ROOT = ROOT / "artifacts" / "matches"
DEFAULT_SHARD_ROOT = ROOT / "artifacts" / "bc_live"
POINTER = ROOT / "artifacts" / "bc_v3" / "shards_v3.txt"


def slug(name: str) -> str:
    """Engine card name -> IL_Replay card_key slug."""
    key = NAME_TO_KEY.get(str(name))
    if key is not None:
        return key
    return re.sub(r"(?<!^)(?=[A-Z])", "-", str(name)).lower()


def load_matches(root: Path) -> list[tuple[dict[str, Any], list[list[str]] | None, list[dict]]]:
    """Read index + per-match files: (summary, decks, play/result events)."""
    index_path = root / "index.jsonl"
    if not index_path.is_file():
        raise SystemExit(f"{index_path} is missing; record matches first")
    out = []
    for line in index_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        path = root / row["file"]
        if not path.is_file():
            continue
        decks: list[list[str]] | None = None
        events: list[dict] = []
        for text in path.read_text(encoding="utf-8").splitlines():
            try:
                obj = json.loads(text)
            except json.JSONDecodeError:
                continue
            kind = obj.get("kind")
            if kind == "frame" and decks is None:
                try:
                    frame = msgspec.msgpack.decode(
                        base64.b64decode(obj["msgpack_b64"]), type=Frame
                    )
                    players = sorted(frame.players, key=lambda p: int(p.team))
                    decks = [[str(c) for c in (p.deck or [])] for p in players]
                except Exception:
                    pass
            elif kind in ("play", "play_result"):
                events.append(obj)
        out.append((row, decks, events))
    return out


def _results(events: list[dict]) -> tuple[dict[int, bool], dict[int, str]]:
    ok: dict[int, bool] = {}
    why: dict[int, str] = {}
    for e in events:
        if e.get("kind") == "play_result" and e.get("id") is not None:
            ok[int(e["id"])] = bool(e.get("ok"))
            why[int(e["id"])] = str(e.get("reason") or "")
    return ok, why


def export_decisions(root: Path, loaded) -> dict[str, Any]:
    """Flatten every recorded play into a detailed, labelled training row."""
    dest = root / "training"
    dest.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for summary, _decks, events in loaded:
        ok, why = _results(events)
        our = summary.get("our_team")
        for e in events:
            if e.get("kind") != "play":
                continue
            ctx = e.get("context") or {}
            players = {int(p.get("team", -1)): p for p in ctx.get("players", [])}
            us = players.get(our, {}) if our is not None else {}
            them = players.get(1 - our, {}) if our is not None else {}
            pid = e.get("id")
            rows.append({
                "match": summary.get("id"),
                "outcome": summary.get("outcome"),
                "winner_id": summary.get("winner_id"),
                "our_team": our,
                "tick": e.get("tick"),
                "seconds": round(int(e.get("tick", 0)) / 20, 2),
                "card": e.get("card"),
                "card_key": slug(e.get("card", "")),
                "hand_slot": e.get("hand_slot"),
                "x": e.get("x"),
                "y": e.get("y"),
                "play_id": pid,
                "made": ok.get(pid) if pid is not None else None,
                "reason": why.get(pid, ""),
                "elixir_before": us.get("elixir"),
                "hand_before": us.get("hand"),
                "deck": us.get("deck"),
                "cycle_before": us.get("cycle"),
                "next_card": us.get("next"),
                "crowns_before": us.get("crowns"),
                "tower_hp_before": us.get("tower_hp"),
                "opp_elixir_before": them.get("elixir"),
                "opp_hand_before": them.get("hand"),
                "opp_deck": them.get("deck"),
                "opp_cycle_before": them.get("cycle"),
                "opp_crowns_before": them.get("crowns"),
                "units_before": ctx.get("units"),
                "spells_before": ctx.get("spells"),
                "overtime": ctx.get("overtime"),
                "final_crowns": summary.get("crowns"),
                "final_tick": summary.get("ticks"),
                "label": "win" if summary.get("outcome") == "win" else
                         "loss" if summary.get("outcome") == "loss" else "draw",
            })
    path = dest / "decisions.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    report = {
        "decisions": len(rows),
        "matches": len({r["match"] for r in rows}),
        "labels": dict(Counter(r["label"] for r in rows)),
        "made": dict(Counter(str(r["made"]) for r in rows)),
        "file": str(path),
    }
    (dest / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"detailed decisions: {report['decisions']:,} rows from {report['matches']} matches "
          f"-> {path}")
    return report


def build_shards(loaded, out: Path, *, target: int, only: str, min_plays: int,
                 include_failed: bool, activate: bool) -> Path | None:
    candidates: list[dict] = []
    payloads: dict[str, dict] = {}
    skipped: Counter[str] = Counter()
    for summary, decks, events in loaded:
        if only == "wins" and summary.get("outcome") != "win":
            continue
        if only == "losses" and summary.get("outcome") != "loss":
            continue
        if decks is None or len(decks) != 2 or any(len(d) != 8 for d in decks):
            skipped["deck not fully observed"] += 1
            continue
        if any(c not in NAME_TO_KEY for d in decks for c in d):
            skipped["card not in catalogue"] += 1
            continue
        our = summary.get("our_team")
        if our not in (0, 1):
            skipped["our team unknown"] += 1
            continue
        ok, _why = _results(events)
        plays = []
        for e in events:
            if e.get("kind") != "play":
                continue
            pid = e.get("id")
            if not include_failed and pid is not None and ok.get(pid) is False:
                continue
            plays.append(e)
        if len(plays) < min_plays:
            skipped["too few plays"] += 1
            continue
        tag = hashlib.md5(str(summary.get("id", "")).encode()).hexdigest()[:15]
        battle = {}
        for seat, side in enumerate(("team", "opponent")):
            battle[side] = {"players": [{"deck": [
                {"card_key": slug(c)} for c in decks[seat]
            ]}]}
        payload_events = [{
            "kind": "play_card",
            "side": "team" if our == 0 else "opponent",
            "card_key": slug(e.get("card", "")),
            "replay_tick_20hz": int(e.get("tick", 0)),
            "source_index": i,
            "coordinates": {"native_world_units": {
                "x": int(e.get("x", 0)), "y": int(e.get("y", 0)),
            }},
        } for i, e in enumerate(plays)]
        payloads[tag] = {
            "battle": battle,
            "events": payload_events,
            "source": {"replay_tag": tag},
        }
        candidates.append({"tag": tag, "side": "team" if our == 0 else "opponent"})

    if not candidates:
        print("no matches selected for shard building")
        return None
    if target <= 0:
        target = len(candidates)  # write_rows breaks immediately on target=0
    out.mkdir(parents=True, exist_ok=True)
    learner = make_learner_26(device="cpu")
    env = build_env_26()
    catalogue = frozenset(card.name for card in env.engine.cards())
    started = time.monotonic()
    try:
        shards, record = write_rows(
            learner, out, candidates, payloads, catalogue, env, env, target=target
        )
    finally:
        close = getattr(env, "close", None)
        if close is not None:
            close()
    record["pre_skipped"] = dict(skipped)
    record["seconds"] = round(time.monotonic() - started, 1)
    (out / "build_live.json").write_text(json.dumps(record, indent=2) + "\n",
                                          encoding="utf-8")
    print(f"shards: {shards} ({record['matches']} matches, {record['rows']:,} rows, "
          f"skipped {record['skipped']}; pre-skipped {dict(skipped)})")
    if activate:
        POINTER.parent.mkdir(parents=True, exist_ok=True)
        POINTER.write_text(f"{shards}\n", encoding="utf-8")
        print(f"train_bc_v3 will now use {shards} (pointer: {POINTER})")
    return shards


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches-root", default=str(DEFAULT_MATCH_ROOT))
    parser.add_argument("--out", default=str(DEFAULT_SHARD_ROOT))
    parser.add_argument("--matches", type=int, default=0, help="max matches to replay (0 = all)")
    parser.add_argument("--only", choices=("all", "wins", "losses"), default="all")
    parser.add_argument("--min-plays", type=int, default=3)
    parser.add_argument("--include-failed", action="store_true",
                        help="also train on plays the engine refused to make")
    parser.add_argument("--activate", action="store_true",
                        help="write the shard path to artifacts/bc_v3/shards_v3.txt")
    parser.add_argument("--no-shards", action="store_true",
                        help="only export the detailed decisions dataset")
    args = parser.parse_args(argv)

    root = Path(args.matches_root)
    loaded = load_matches(root)
    print(f"loaded {len(loaded)} indexed matches from {root}", flush=True)
    export_decisions(root, loaded)
    if not args.no_shards:
        build_shards(loaded, Path(args.out), target=int(args.matches), only=args.only,
                     min_plays=int(args.min_plays), include_failed=args.include_failed,
                     activate=bool(args.activate))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
