"""Build the ``bc_v3`` BC corpus: CLEAN Classic 2.6 winning sides on the exact 2-Evo env.

Differences from ``build_bc_v2``:

* Candidates are filtered to winners whose evolution set is EXACTLY ``{cannon, skeletons}``
  (``EVO_CARDS_26``), so every labelled row's observation space matches the eval / PPO / live
  env — no Evo Musketeer / Evo Ice Spirits drift.
* The replay env is ``build_env_26`` (Evo Cannon + Evo Skeletons on both seats), matching
  ``build_eval_env`` and ``build_ppo_env``.
* Target is the full clean pool (2,576 sides in A1A2CV3/IL_Replay_1115), not 2,000.

Run from the repository root::

    .venv/bin/python -m hog26.build_bc_v3            # all clean winners (~2,576)
    .venv/bin/python -m hog26.build_bc_v3 --target 2000
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from royalelearn import Learner

from .build_bc_v2 import write_rows
from .deck import DECK
from .env26 import build_env_26, make_learner_26

ROOT = Path("artifacts/bc_v3")
WINNERS = Path("artifacts/bc_v2/il_1115_winners.json")
POINTER = ROOT / "shards_v3.txt"
BUILD = ROOT / "build_v3.json"
CLEAN_EVO = ("cannon", "skeletons")


def clean_winners() -> list[dict]:
    """Winning Classic 2.6 sides whose evo set is exactly cannon+skeletons, UC first."""
    winners = json.loads(WINNERS.read_text(encoding="utf-8"))
    clean = [
        w
        for w in winners
        if tuple(sorted(w["evolved"])) == CLEAN_EVO
    ]
    uc = [w for w in clean if w["league"] == "Ultimate Champion"]
    others = [w for w in clean if w["league"] != "Ultimate Champion"]
    return uc + others


def main() -> None:
    import argparse

    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=0, help="0 = all clean winners")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    if POINTER.is_file() and not args.rebuild:
        path = Path(POINTER.read_text(encoding="utf-8").strip())
        if path.is_dir():
            print(f"using existing shards {path}; pass --rebuild to replay them")
            return

    candidates = clean_winners()
    target = int(args.target) if args.target > 0 else len(candidates)
    print(f"{len(candidates)} clean cannon+skeletons winners; targeting {target}", flush=True)
    tags = {w["tag"] for w in candidates}

    root = Path(
        snapshot_download(
            "A1A2CV3/IL_Replay_1115",
            repo_type="dataset",
            allow_patterns=["replays/*.parquet"],
        )
    )
    payloads: dict[str, dict] = {}
    for part in sorted((root / "replays").glob("*.parquet")):
        for row in pq.read_table(part, columns=["replay_tag", "payload_json"]).to_pylist():
            if row["replay_tag"] in tags:
                payloads[row["replay_tag"]] = json.loads(row["payload_json"])
        if len(payloads) >= len(tags):
            break
    print(f"fetched {len(payloads):,} target payloads", flush=True)

    learner: Learner = make_learner_26(device="cpu")
    env = build_env_26()
    battle = env
    catalogue = frozenset(card.name for card in battle.engine.cards())
    ROOT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    shards, record = write_rows(
        learner, ROOT, candidates, payloads, catalogue, battle, env, target=target
    )
    env.close()
    POINTER.write_text(f"{shards}\n", encoding="utf-8")
    record.update(
        {
            "shards": str(shards),
            "sources": ["A1A2CV3/IL_Replay_1115"],
            "clean_evo": list(CLEAN_EVO),
            "candidates": len(candidates),
            "target": target,
            "deck": list(DECK),
            "evolved": ["Cannon", "Skeletons"],
            "seconds": round(time.monotonic() - started, 1),
        }
    )
    BUILD.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nbuilt {record['matches']} winning sides, {record['rows']:,} rows "
        f"({record['seconds']}s); skipped: {record['skipped']}"
    )
    print(f"wrote {POINTER} and {BUILD}")


if __name__ == "__main__":
    main()
