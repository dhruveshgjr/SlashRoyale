"""Build a pilot Behaviour-Cloning dataset of Classic 2.6 games from IL_Replay.

Replays the first matches whose decks contain Classic 2.6 on either seat, using
``royaleimitate.from_replays``, and writes the decisions of both seats as shards.
The separate ``actions/`` parquet files are not needed.

Run from the repository root::

    .venv/bin/python -m hog26.build_bc_shards
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from royaleimitate import from_replays
from royalelearn import Learner

from .deck import DECK, build_env

ROOT = Path("artifacts/bc_pilot")
POINTER = ROOT / "shards.txt"
BUILD = ROOT / "build.json"
TARGET_MATCHES = 150


def make_learner() -> Learner:
    """The learner whose network the clone trains.

    One inline environment is enough: building shards only needs an environment to
    replay into, and ``clone`` builds its own training run from this config.
    """
    return Learner(
        build_env,
        n_envs=1,
        device="cpu",
        save_dir=ROOT / "run",
        seed=0,
        trunk_channels=32,
        trunk_blocks=2,
    )


def keep_classic(match) -> bool:
    """True when either seat's dealt deck is exactly Classic 2.6."""
    return any(set(deck) == set(DECK) for deck in match.decks)


def find_shards() -> Path | None:
    if POINTER.is_file():
        path = Path(POINTER.read_text(encoding="utf-8").strip())
        if path.is_dir():
            return path
    for manifest in ROOT.glob("*/manifest.json"):
        return manifest.parent
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=int, default=TARGET_MATCHES)
    parser.add_argument(
        "--rebuild", action="store_true", help="delete the existing shard directory first"
    )
    args = parser.parse_args()

    existing = find_shards()
    if existing is not None and not args.rebuild:
        manifest = json.loads((existing / "manifest.json").read_text(encoding="utf-8"))
        print(
            f"using existing shards {existing} "
            f"({manifest['producer'].get('matches', '?')} matches, {manifest['rows']:,} rows); "
            "pass --rebuild to replay them"
        )
        return
    if existing is not None:
        print(f"removing {existing}")
        shutil.rmtree(existing)
        POINTER.unlink(missing_ok=True)
        BUILD.unlink(missing_ok=True)

    ROOT.mkdir(parents=True, exist_ok=True)
    learner = make_learner()
    started = time.monotonic()
    shards = from_replays(
        learner,
        ROOT,
        matches=int(args.matches),
        keep=keep_classic,
    )
    seconds = time.monotonic() - started
    POINTER.write_text(f"{shards}\n", encoding="utf-8")

    manifest = json.loads((shards / "manifest.json").read_text(encoding="utf-8"))
    producer = manifest["producer"]
    record = {
        "shards": str(shards),
        "dataset": producer.get("dataset"),
        "matches": producer.get("matches"),
        "rows": manifest["rows"],
        "validation_rows": manifest["validation_rows"],
        "skipped": producer.get("skipped", {}),
        "seconds": round(seconds, 3),
    }
    BUILD.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(
        f"built {record['matches']} matches, {record['rows']:,} rows "
        f"({record['validation_rows']:,} validation) in {seconds:.1f}s"
    )
    print(f"wrote {POINTER} and {BUILD}")


if __name__ == "__main__":
    main()
