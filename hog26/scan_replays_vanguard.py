"""Count additional clean winning Classic 2.6 sides in VanguardX101/IL_Replay.

The VanguardX101 parquet has no ranked-league column, so "clean" here means:
game_mode Ranked (battle_type pathOfLegend), result victory/defeat, the winning
side's deck is exactly Classic 2.6 (8 cards, base keys == REPLAY_KEYS) with
evolution set exactly {cannon, skeletons}. Sides already present in
``artifacts/bc_v2/il_1115_winners.json`` (same tag+side) are excluded.

Writes ``artifacts/bc_v4/vanguard_winners.json`` + scan summary. Run::

    .venv/bin/python -m hog26.scan_replays_vanguard
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

from .deck import REPLAY_KEYS
from .scan_replays import base_key

ROOT = Path("artifacts/bc_v4")
OUT = ROOT / "vanguard_scan.json"
WINNERS = ROOT / "vanguard_winners.json"
EXISTING = Path("artifacts/bc_v2/il_1115_winners.json")
CLEAN_EVO = ["cannon", "skeletons"]


def main() -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    started = time.monotonic()
    root = Path(
        snapshot_download(
            "VanguardX101/IL_Replay",
            repo_type="dataset",
            allow_patterns=["replays/*.parquet"],
        )
    )
    parts = sorted((root / "replays").glob("*.parquet"))
    print(f"{len(parts)} replay parts in {root}", flush=True)

    existing = set()
    if EXISTING.is_file():
        for w in json.loads(EXISTING.read_text(encoding="utf-8")):
            existing.add((w["tag"], w["side"]))
    print(f"{len(existing)} existing 1115 winning sides (tag,side)", flush=True)

    counts: Counter[str] = Counter()
    winning: list[dict] = []
    for index, part in enumerate(parts, 1):
        table = pq.ParquetFile(part)
        columns = ["replay_tag", "result", "game_mode", "battle_type", "payload_json"]
        for batch in table.iter_batches(columns=columns, batch_size=512):
            for row in batch.to_pylist():
                counts["matches"] += 1
                result = str(row.get("result") or "")
                if result not in ("victory", "defeat"):
                    counts["result_other"] += 1
                    continue
                try:
                    payload = json.loads(row["payload_json"])
                except Exception:
                    counts["unparsed"] += 1
                    continue
                team_won = result == "victory"
                for side, won in (("team", team_won), ("opponent", not team_won)):
                    if not won:
                        continue
                    try:
                        players = payload["battle"][side]["players"]
                    except Exception:
                        counts["no_players"] += 1
                        continue
                    if len(players) != 1:
                        counts["multi_player"] += 1
                        continue
                    raw_cards = players[0]["deck"]
                    raw = [c["card_key"] for c in raw_cards]
                    if len(raw) != 8 or {base_key(k) for k in raw} != REPLAY_KEYS:
                        counts["not_classic26"] += 1
                        continue
                    evolved = sorted(base_key(k) for k in raw if k.endswith("-ev1"))
                    if evolved != CLEAN_EVO:
                        counts[f"evo_other:{'+'.join(evolved) or 'none'}"] += 1
                        continue
                    counts["clean_evo_winning_sides"] += 1
                    if (row["replay_tag"], side) in existing:
                        counts["already_in_1115"] += 1
                        continue
                    counts["additional"] += 1
                    counts[f"mode:{row.get('game_mode')}|{row.get('battle_type')}"] += 1
                    winning.append(
                        {
                            "tag": row["replay_tag"],
                            "side": side,
                            "league": "Ranked/pathOfLegend"
                            if row.get("battle_type") == "pathOfLegend"
                            else str(row.get("game_mode") or "unknown"),
                            "game_mode": row.get("game_mode"),
                            "battle_type": row.get("battle_type"),
                            "deck": raw,
                            "evolved": evolved,
                            "levels": [c.get("level") for c in raw_cards],
                        }
                    )
        print(f"  part {index}/{len(parts)}: {part.name} additional={counts['additional']}", flush=True)

    # Deterministic order: Ranked/pathOfLegend first, then tag, so a capped
    # subset is stable across runs.
    winning.sort(key=lambda w: (0 if w["battle_type"] == "pathOfLegend" else 1, w["tag"]))
    summary = {
        "dataset": "VanguardX101/IL_Replay",
        "seconds": round(time.monotonic() - started, 1),
        "counts": dict(counts.most_common()),
        "additional_winning_sides": len(winning),
        "additional_ranked_pathoflegend": sum(
            1 for w in winning if w["battle_type"] == "pathOfLegend"
        ),
    }
    ROOT.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    WINNERS.write_text(json.dumps(winning, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"wrote {OUT} and {WINNERS}")


if __name__ == "__main__":
    main()
