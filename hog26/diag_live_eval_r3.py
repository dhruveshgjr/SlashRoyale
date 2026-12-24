"""Live-eval archaeology for r3 + Stage C: opponent decks from recorded frames.

NOTE (2026-12-24): the owner intended to paste their own version of this
script from chat; no paste had arrived when this was written, so this
implementation from the described spec stands in.  Overwrite freely with
the pasted version — the output contract (below) is what matters.

Recorded MatchRecorder frames carry BOTH players' full 8-card decks
(deck_known=True from tick 0 — verified on Stage C recordings), so the
opponent archetype is decoded directly from the first frame of each
match file instead of being inferred from played cards.

Outputs per-archetype W-L and OT-split (last tick >= 3600) tables for:
  * the 30 indexed r3 games (canary10 + canary10_part2 + live30)
  * Stage C live ABAB (40 games: A commit-sync ON, B commit-sync OFF)
Default output: artifacts/live_eval_40.json (Stage C), with r3 keys too.

Usage:
    .venv/bin/python -m hog26.diag_live_eval_r3 [--out artifacts/live_eval_40.json]
"""

from __future__ import annotations

import argparse
import base64
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import msgspec

ROOT = Path(__file__).resolve().parent.parent

SESSIONS: dict[str, list[str]] = {
    "r3_canary10": ["artifacts/matches/blue_league_r3_canary10"],
    "r3_canary10_part2": ["artifacts/matches/blue_league_r3_canary10_part2"],
    "r3_live30": ["artifacts/matches/blue_league_r3_live30"],
    "stageC_A": [f"artifacts/matches/task20_stageC_A_b{i}" for i in range(1, 5)],
    "stageC_B": [f"artifacts/matches/task20_stageC_B_b{i}" for i in range(1, 5)],
    "stageC_all": [f"artifacts/matches/task20_stageC_{arm}_b{i}"
                   for arm in "AB" for i in range(1, 5)],
    "r3_all": ["artifacts/matches/blue_league_r3_canary10",
               "artifacts/matches/blue_league_r3_canary10_part2",
               "artifacts/matches/blue_league_r3_live30"],
}


def wilson90(w: int, n: int, z: float = 1.6448536269514722) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = w / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(max(0.0, p * (1.0 - p) / n + z * z / (4.0 * n * n))) / d
    return [round(100.0 * (c - h), 1), round(100.0 * (c + h), 1)]


def first_opp_deck(match_path: Path, our_team: int, max_frames: int = 60) -> list[str] | None:
    """Opponent deck (8 card names) from the first frames of a match file."""
    from royaleviser.model import Frame

    opp = 1 - int(our_team)
    seen = 0
    with match_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = msgspec.json.decode(line.encode())
            if obj.get("kind") != "frame":
                continue
            seen += 1
            if seen > max_frames:
                break
            fr = msgspec.msgpack.decode(base64.b64decode(obj["msgpack_b64"]), type=Frame)
            try:
                pl = fr.players[opp]
            except Exception:
                continue
            deck = [str(c) for c in (getattr(pl, "deck", []) or [])]
            if len(deck) == 8:
                return deck
    return None


def session_rows(session_dir: str) -> list[dict]:
    from hog26.diag_matchup_profile import classify_archetype

    base = ROOT / session_dir
    index = base / "index.jsonl"
    if not index.is_file():
        return []
    rows: list[dict] = []
    for line in index.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        our_team = int(r.get("our_team", 0) or 0)
        deck = first_opp_deck(base / str(r["file"]), our_team)
        rows.append({
            "id": r.get("id"), "session": session_dir,
            "outcome": r.get("outcome"), "win": 1 if r.get("outcome") == "win" else 0,
            "ticks": int(r["ticks"]) if r.get("ticks") is not None else None,
            "overtime": bool(r.get("ticks") is not None and int(r["ticks"]) >= 3600),
            "crowns": r.get("crowns"),
            "opp_deck": deck,
            "archetype": classify_archetype(deck) if deck else "unknown",
            "final_stats": r.get("final_stats"),
        })
    return rows


def table(rows: list[dict]) -> dict:
    n = len(rows)
    w = sum(r["win"] for r in rows)

    def split(sub: list[dict]) -> dict:
        sw = sum(r["win"] for r in sub)
        return {"games": len(sub), "wins": sw,
                "wr_pct": round(100.0 * sw / max(1, len(sub)), 1),
                "ci90": wilson90(sw, len(sub))}

    per_arch: dict[str, dict] = {}
    archs = sorted({r["archetype"] for r in rows})
    for a in archs:
        sub = [r for r in rows if r["archetype"] == a]
        per_arch[a] = {
            **split(sub),
            "decks": dict(Counter(tuple(r["opp_deck"]) for r in sub if r["opp_deck"])),
            "ot": split([r for r in sub if r["overtime"]]),
            "regulation": split([r for r in sub if not r["overtime"]]),
        }
        # JSON object keys must be strings: encode deck tuples as join.
        per_arch[a]["decks"] = {", ".join(k): v for k, v in per_arch[a]["decks"].items()}
    return {
        "overall": split(rows),
        "overtime": split([r for r in rows if r["overtime"]]),
        "regulation": split([r for r in rows if not r["overtime"]]),
        "per_archetype": per_arch,
        "ot_fraction_pct": round(100.0 * sum(1 for r in rows if r["overtime"]) / max(1, n), 1),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="diag_live_eval_r3")
    ap.add_argument("--out", default="artifacts/live_eval_40.json")
    ap.add_argument("--sessions", default="", help="comma list (default: all SESSIONS keys)")
    args = ap.parse_args(argv)
    names = [s.strip() for s in args.sessions.split(",") if s.strip()] or list(SESSIONS)
    out: dict[str, Any] = {"sessions": {}}
    # rows cache per dir so overlapping groups (stageC_all vs A/B) stay cheap
    dir_cache: dict[str, list[dict]] = {}
    for name in names:
        rows: list[dict] = []
        for d in SESSIONS[name]:
            if d not in dir_cache:
                dir_cache[d] = session_rows(d)
            rows.extend(dir_cache[d])
        out["sessions"][name] = {"rows": rows, "table": table(rows)}
        t = out["sessions"][name]["table"]
        print(f"{name}: {t['overall']['wins']}W-{t['overall']['games']-t['overall']['wins']}L "
              f"WR={t['overall']['wr_pct']}% OTfrac={t['ot_fraction_pct']}% "
              f"OT-WR={t['overtime']['wr_pct']}% reg-WR={t['regulation']['wr_pct']}%")
        for a, v in sorted(t["per_archetype"].items()):
            print(f"  {a}: {v['wins']}W-{v['games']-v['wins']}L WR={v['wr_pct']}% n={v['games']} "
                  f"(OT {v['ot']['wins']}W-{v['ot']['games']-v['ot']['wins']}L)")
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
