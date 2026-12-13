"""Count Classic 2.6 sides in A1A2CV3/IL_Replay_1115 (Nov 2026), by league and result.

The replay parquet carries the league/result columns directly; the deck and the
evolution forms are in each row's ``payload_json``.  Only Classic 2.6 sides are
counted, and the winner is the side named by the row's ``result`` (relative to
``team``).  The scan also writes the list of winning Classic 2.6 sides so the
dataset builder can replay them without re-reading the parquet.

Run from the repository root::

    .venv/bin/python -m hog26.scan_replays_v2
"""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from .deck import EVOLVABLE_REPLAY_KEYS, REPLAY_KEYS
from .scan_replays import base_key

ROOT = Path("artifacts/bc_v2")
OUT = ROOT / "il_1115_scan.json"
WINNERS = ROOT / "il_1115_winners.json"


def league_of(row: dict) -> str:
    """The three groups the report asks about, plus anything else labelled once."""
    mode = str(row.get("game_mode") or "")
    if "challenge" in mode.lower() or row.get("challenge_wins_after") is not None:
        return "Grand Challenge"
    league = str(row.get("ranked_league") or "")
    if league == "Ultimate Champion":
        return "Ultimate Champion"
    if league == "Royal Champion":
        return "Royal Champion"
    return league or mode or "unknown"


def side_info(payload: dict, side: str) -> tuple[list[str], list[str]] | None:
    players = payload["battle"][side]["players"]
    if len(players) != 1:
        return None
    raw = [card["card_key"] for card in players[0]["deck"]]
    if len(raw) != 8 or {base_key(key) for key in raw} != REPLAY_KEYS:
        return None
    evolved = [base_key(key) for key in raw if key.endswith("-ev1")]
    return raw, evolved


def combo(evolved: list[str]) -> str:
    return "+".join(sorted(evolved)) if evolved else "none"


def main() -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    started = time.monotonic()
    root = Path(
        snapshot_download(
            "A1A2CV3/IL_Replay_1115",
            repo_type="dataset",
            allow_patterns=["replays/*.parquet"],
        )
    )
    parts = sorted((root / "replays").glob("*.parquet"))
    print(f"{len(parts)} replay parts in {root}", flush=True)

    counts: dict[str, Counter] = defaultdict(Counter)
    combos: dict[str, Counter] = defaultdict(Counter)
    cards: Counter = Counter()
    winning: list[dict] = []
    matches = 0
    sides_total = 0
    unparsed = 0

    for index, part in enumerate(parts, 1):
        table = pq.ParquetFile(part)
        columns = [
            "replay_tag",
            "result",
            "ranked_league",
            "game_mode",
            "challenge_wins_after",
            "payload_json",
        ]
        for batch in table.iter_batches(columns=columns, batch_size=512):
            rows = batch.to_pylist()
            for row in rows:
                matches += 1
                try:
                    payload = json.loads(row["payload_json"])
                except Exception:
                    unparsed += 1
                    continue
                league = league_of(row)
                result = str(row.get("result") or "")
                team_won = result == "victory"
                if result not in ("victory", "defeat"):
                    continue
                for side, won in (("team", team_won), ("opponent", not team_won)):
                    info = side_info(payload, side)
                    if info is None:
                        continue
                    raw, evolved = info
                    sides_total += 1
                    bucket = "winning" if won else "losing"
                    counts[league][bucket] += 1
                    combos[f"{league}|{bucket}"][combo(evolved)] += 1
                    if evolved:
                        cards.update(evolved)
                    if won:
                        winning.append(
                            {
                                "tag": row["replay_tag"],
                                "side": side,
                                "league": league,
                                "deck": raw,
                                "evolved": evolved,
                            }
                        )
        print(f"  part {index}/{len(parts)}: {part.name}", flush=True)

    out = {
        "dataset": "A1A2CV3/IL_Replay_1115",
        "matches": matches,
        "unparsed": unparsed,
        "classic_2_6_sides": sides_total,
        "winning_sides": len(winning),
        "by_league": {
            league: {
                "winning": value["winning"],
                "losing": value["losing"],
                "top_evo_combos": [
                    {"combo": name, "sides": count}
                    for name, count in combos[f"{league}|winning"].most_common(5)
                ],
            }
            for league, value in sorted(counts.items())
        },
        "top_evo_combos_all": [
            {"combo": name, "sides": count}
            for name, count in sum(combos.values(), Counter()).most_common(10)
        ],
        "card_evolutions": dict(cards.most_common()),
        "seconds": round(time.monotonic() - started, 1),
    }
    ROOT.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    WINNERS.write_text(json.dumps(winning, separators=(",", ":")) + "\n", encoding="utf-8")

    print(f"\nmatches scanned: {matches:,}; Classic 2.6 sides: {sides_total:,}")
    print(f"winning Classic 2.6 sides: {len(winning):,}")
    for league, value in out["by_league"].items():
        print(
            f"  {league:22s} {value['winning']:6,} winning / "
            f"{value['losing']:6,} losing"
        )
    print("top evolution combos (all Classic 2.6 sides):")
    for item in out["top_evo_combos_all"]:
        print(f"  {item['combo']:28s} {item['sides']:,}")
    print(f"wrote {OUT} and {WINNERS} in {out['seconds']}s")


if __name__ == "__main__":
    main()
