"""Count Classic 2.6 and Hog EQ 2.6 decks in IL_Replay's replay parquet files.

Only the ``replays/*.parquet`` parts are read: the deck is in each match's
``payload_json`` and the separate 1.06 GB ``actions/`` table adds nothing here.

Run from the repository root::

    .venv/bin/python -m hog26.scan_replays
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .deck import REPLAY_KEYS

#: The two decks this scan compares, in IL_Replay's base ``card_key`` spelling.
CLASSIC = REPLAY_KEYS
HOG_EQ = frozenset(
    {
        "hog-rider",
        "firecracker",
        "mighty-miner",
        "tesla",
        "the-log",
        "earthquake",
        "skeletons",
        "ice-spirit",
    }
)
DECKS = {"classic_2_6": CLASSIC, "hog_eq_2_6": HOG_EQ}

_FORM_SUFFIXES = ("-ev1", "-hero")


def base_key(key: str) -> str:
    """``knight-ev1`` -> ``knight``; ``berserker-hero`` -> ``berserker``."""
    changed = True
    while changed:
        changed = False
        for suffix in _FORM_SUFFIXES:
            if key.endswith(suffix):
                key, changed = key[: -len(suffix)], True
    return key


def side_decks(payload: dict) -> list[tuple[list[str], ...]]:
    """Each side's raw deck keys and their base keys, for the two players in one match."""
    battle = payload["battle"]
    sides = []
    for side in ("team", "opponent"):
        players = battle[side]["players"]
        if len(players) != 1:
            continue
        raw = [card["card_key"] for card in players[0]["deck"]]
        sides.append((raw, [base_key(key) for key in raw]))
    return sides


def _combo(evolved: list[str]) -> str:
    return "+".join(sorted(evolved)) if evolved else "none"


def scan_tables(tables) -> dict:
    """Scan an iterable of ``payload_json`` strings."""
    matches = 0
    stats: dict[str, dict] = {
        name: {
            "matches": 0,
            "mirror_matches": 0,
            "player_sides": 0,
            "evolved_sides": 0,
            "evolution_combos": Counter(),
            "card_evolutions": Counter(),
        }
        for name in DECKS
    }
    unparsed = 0

    for text in tables:
        try:
            payload = json.loads(text)
        except Exception:
            unparsed += 1
            continue
        matches += 1
        decks = side_decks(payload)
        for name, wanted in DECKS.items():
            running = []
            for raw, base in decks:
                if len(base) != 8 or set(base) != wanted:
                    continue
                evolved = [base_key(key) for key in raw if key.endswith("-ev1")]
                heroes = [base_key(key) for key in raw if key.endswith("-hero")]
                entry = stats[name]
                entry["player_sides"] += 1
                entry["evolution_combos"][_combo(evolved)] += 1
                if evolved:
                    entry["evolved_sides"] += 1
                    entry["card_evolutions"].update(evolved)
                running.append((evolved, heroes))
            if running:
                stats[name]["matches"] += 1
                if len(running) == 2:
                    stats[name]["mirror_matches"] += 1

    out = {"matches": matches, "unparsed": unparsed, "decks": {}}
    for name, entry in stats.items():
        total = entry["player_sides"]
        out["decks"][name] = {
            "matches": entry["matches"],
            "mirror_matches": entry["mirror_matches"],
            "player_sides": total,
            "evolved_sides": entry["evolved_sides"],
            "evolved_share": (entry["evolved_sides"] / total) if total else 0.0,
            "top_evolution_combos": [
                {"combo": combo, "sides": count}
                for combo, count in entry["evolution_combos"].most_common(3)
            ],
            "card_evolutions": dict(entry["card_evolutions"].most_common()),
        }
    return out


def main() -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    root = Path(
        snapshot_download(
            "VanguardX101/IL_Replay",
            repo_type="dataset",
            allow_patterns=["replays/*.parquet"],
        )
    )
    parts = sorted((root / "replays").glob("*.parquet"))
    print(f"{len(parts)} replay parts in {root}")

    def texts():
        for index, part in enumerate(parts, 1):
            table = pq.ParquetFile(part)
            for batch in table.iter_batches(columns=["payload_json"], batch_size=512):
                yield from batch.column(0).to_pylist()
            print(f"  part {index}/{len(parts)}: {part.name}", flush=True)

    result = scan_tables(texts())
    out = Path("artifacts/il_replay_scan.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"\nmatches scanned: {result['matches']:,} (unparsed {result['unparsed']})")
    for name, entry in result["decks"].items():
        print(f"\n{name}: {entry['matches']:,} matches")
        print(
            f"  {entry['player_sides']:,} player-sides, "
            f"{entry['mirror_matches']:,} mirror matches"
        )
        print(
            f"  evolutions on {entry['evolved_sides']:,} sides "
            f"({entry['evolved_share']:.1%} of sides)"
        )
        for combo in entry["top_evolution_combos"]:
            print(f"    {combo['combo']:24s} {combo['sides']:,}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
