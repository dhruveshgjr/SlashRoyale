"""Build the ``bc_v4`` corpus: bc_v3's clean pool + capped VanguardX101 additions,
each replayed twice (original + horizontal mirror).

* Base pool: the same 2,576 clean Cannon+Skeletons winners from
  ``A1A2CV3/IL_Replay_1115`` used by bc_v3 (2,143 written).
* Additions: up to ``--vanguard-cap`` Ranked/pathOfLegend, all-level-16 clean
  winning sides from ``artifacts/bc_v4/vanguard_winners.json`` (see
  ``hog26.scan_replays_vanguard``; deterministic tag order). The cap keeps the
  mirrored corpus trainable in ~30-45 min on MPS.
* Mirror: every candidate is replayed twice; the twin mirrors both seats' plays
  (``candidate["mirror"]`` in ``build_bc_v2.write_rows``) and keeps the same shard
  ``group`` id, so group-based splits never leak a pair across train/val.

Run from the repository root::

    .venv/bin/python -m hog26.build_bc_v4
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from royalelearn import Learner

from .build_bc_v2 import write_rows
from .build_bc_v3 import clean_winners
from .deck import DECK
from .env26 import build_env_26, make_learner_26

ROOT = Path("artifacts/bc_v4")
POINTER = ROOT / "shards_v4.txt"
BUILD = ROOT / "build_v4.json"
VANGUARD_WINNERS = ROOT / "vanguard_winners.json"


def vanguard_additions(cap: int) -> list[dict]:
    """First ``cap`` Ranked/pathOfLegend, all-level-16 Vanguard winners (tag order)."""
    if not VANGUARD_WINNERS.is_file() or cap <= 0:
        return []
    rows = json.loads(VANGUARD_WINNERS.read_text(encoding="utf-8"))
    picked = [
        w
        for w in rows
        if w.get("battle_type") == "pathOfLegend"
        and w.get("levels")
        and all(level == 16 for level in w["levels"])
    ]
    return picked[:cap]


def fetch_payloads(tags: set[str]) -> dict:
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    payloads: dict[str, dict] = {}
    for repo in ("A1A2CV3/IL_Replay_1115", "VanguardX101/IL_Replay"):
        root = Path(
            snapshot_download(
                repo,
                repo_type="dataset",
                allow_patterns=["replays/*.parquet"],
            )
        )
        for part in sorted((root / "replays").glob("*.parquet")):
            for row in pq.read_table(
                part, columns=["replay_tag", "payload_json"]
            ).to_pylist():
                if row["replay_tag"] in tags and row["replay_tag"] not in payloads:
                    payloads[row["replay_tag"]] = json.loads(row["payload_json"])
            if len(payloads) >= len(tags):
                break
        print(f"{repo}: {len(payloads)}/{len(tags)} payloads", flush=True)
        if len(payloads) >= len(tags):
            break
    return payloads


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vanguard-cap", type=int, default=1350)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    if POINTER.is_file() and not args.rebuild:
        path = Path(POINTER.read_text(encoding="utf-8").strip())
        if path.is_dir():
            print(f"using existing shards {path}; pass --rebuild to replay them")
            return

    base = clean_winners()
    extra = vanguard_additions(int(args.vanguard_cap))
    unique = base + extra
    # Interleave each original with its mirror twin; group id (from tag) is shared.
    candidates: list[dict] = []
    for w in unique:
        candidates.append({**w, "mirror": False})
        candidates.append({**w, "mirror": True})
    print(
        f"{len(base)} base (1115) + {len(extra)} Vanguard additions = {len(unique)} unique "
        f"winning sides; replaying {len(candidates)} (original + mirror twins)",
        flush=True,
    )

    tags = {w["tag"] for w in unique}
    payloads = fetch_payloads(tags)

    learner: Learner = make_learner_26(device="cpu")
    env = build_env_26()
    battle = env
    catalogue = frozenset(card.name for card in battle.engine.cards())
    ROOT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    shards, record = write_rows(
        learner,
        ROOT,
        candidates,
        payloads,
        catalogue,
        battle,
        env,
        target=len(candidates),
    )
    env.close()
    POINTER.write_text(f"{shards}\n", encoding="utf-8")
    record.update(
        {
            "shards": str(shards),
            "sources": ["A1A2CV3/IL_Replay_1115", "VanguardX101/IL_Replay"],
            "clean_evo": ["cannon", "skeletons"],
            "base_candidates": len(base),
            "vanguard_cap": int(args.vanguard_cap),
            "vanguard_additions": len(extra),
            "unique_candidates": len(unique),
            "replays_including_mirrors": len(candidates),
            "deck": list(DECK),
            "evolved": ["Cannon", "Skeletons"],
            "seconds": round(time.monotonic() - started, 1),
        }
    )
    BUILD.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nbuilt {record['matches']} side-replays (mirrors incl.), {record['rows']:,} rows "
        f"({record['seconds']}s); skipped: {record['skipped']}"
    )
    print(f"wrote {POINTER} and {BUILD}")


if __name__ == "__main__":
    main()
