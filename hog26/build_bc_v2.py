"""Build the fresh 2,000-side winning Classic 2.6 BC corpus for ``bc_v2``.

Sources, in priority order:
  1. Ultimate Champion winning Classic 2.6 sides in A1A2CV3/IL_Replay_1115;
  2. any other winning Classic 2.6 side in that dataset;
  3. (only if still short) winning Classic 2.6 sides in VanguardX101/IL_Replay.

Unlike ``royaleimitate.from_replays``, this adapter keeps the dataset's deck
evolution forms: it passes ``MatchSetup.forms`` alongside the dealt deck, so a
``cannon-ev1`` deck entry really plays as Evo Cannon.  Heroes are deliberately
played in base form (the learner's action parser has no ability buttons).  Only
the winning side's decisions are labelled; both seats' real plays are replayed so
the board state is the one the human saw.  The 5% validation split is the native
``royaleimitate.split`` by replay tag, so frames of one battle stay together.

Run from the repository root::

    .venv/bin/python -m hog26.build_bc_v2
"""

from __future__ import annotations

import json
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np

from royaleimitate.replays import match_plan
from royaleimitate.shards import ShardContext, ShardWriter
from royalelearn import Learner

from .deck import DECK, EVO_CARDS, make_learner_v2

ROOT = Path("artifacts/bc_v2")
TARGET = 2000
WINNERS = ROOT / "il_1115_winners.json"
POINTER = ROOT / "shards_v2.txt"
BUILD = ROOT / "build_v2.json"


def write_rows(
    learner: Learner,
    out: Path,
    candidates: list[dict],
    payloads: dict[str, dict],
    catalogue: frozenset[str],
    battle,
    env,
    target: int = TARGET,
) -> tuple[Path, dict]:
    """Replay candidates and write only the winning side's decisions as shard rows."""
    from royalegym.protocol import EMPTY_CARD, MatchSetup, ShuffleMode

    names = {card.name: card.card_id for card in battle.engine.cards()}
    parser = battle.action_parser
    tiles_x, tiles_y = parser.nx // parser.pitch_div, parser.ny // parser.pitch_div
    context = ShardContext.of_config(learner.config)
    skipped: Counter[str] = Counter()
    written = rows = 0
    producer = {
        "tool": "hog26.build_bc_v2",
        "dataset": "A1A2CV3/IL_Replay_1115",
        "forms": "evolution deck forms kept; heroes played as base form",
        "labelled_seat": "winning Classic 2.6 side only",
    }
    start = time.monotonic()
    with ShardWriter(out, context, producer=producer) as writer:
        for index, candidate in enumerate(candidates):
            if written >= target:
                break
            tag = candidate["tag"]
            payload = payloads.get(tag)
            if payload is None:
                skipped["payload not downloaded"] += 1
                continue
            plan = match_plan(payload, catalogue)
            if isinstance(plan, str):
                skipped[plan] += 1
                continue

            # Forms are parallel to the *dealt* deck, not the source deck order.
            forms: list[list[int]] = []
            for seat, side in enumerate(("team", "opponent")):
                raw = [c["card_key"] for c in payload["battle"][side]["players"][0]["deck"]]
                by_name = {
                    base: (1 if key.endswith("-ev1") else 0)
                    for key in raw
                    for base in [key.removesuffix("-ev1").removesuffix("-hero")]
                }
                forms.append([by_name.get(name, 0) for name in plan.decks[seat]])

            setup = MatchSetup(
                decks=[[names[name] for name in deck] for deck in plan.decks],
                shuffle=int(ShuffleMode.NONE),
                forms=forms,
            )
            try:
                obs, _info = env.reset(seed=index, options={"setup": setup})
            except Exception as error:  # a bad form/level combination
                skipped[f"reset refused: {type(error).__name__}"] += 1
                continue

            waiting = [deque(plan.plays[0]), deque(plan.plays[1])]
            label_seat = 0 if candidate["side"] == "team" else 1
            seat_rows: list[tuple] = []
            step = 0
            refused = None
            while env.agents:
                state = battle.battle_state
                actions = {}
                for seat in (0, 1):
                    action = 0
                    queue = waiting[seat]
                    if queue and queue[0].tick <= state.tick:
                        play = queue.popleft()
                        hand = list(state.players[seat].hand)
                        card = names[play.card]
                        if card not in hand or card == EMPTY_CARD:
                            refused = "card not in hand"
                            break
                        x = min(play.x * parser.nx // (tiles_x * 1000), parser.nx - 1)
                        y = min(play.y * parser.ny // (tiles_y * 1000), parser.ny - 1)
                        if seat == 1:
                            x, y = parser.nx - 1 - x, parser.ny - 1 - y
                        if candidate.get("mirror"):
                            # Replay-level horizontal mirror: both seats' plays are
                            # mirrored (egocentric x flip), so the env emits genuinely
                            # mirrored observations in a legal symmetric battle.
                            x = parser.nx - 1 - x
                        action = parser.encode(hand.index(card), x, y)
                        if not obs["blue" if seat == 0 else "red"]["action_mask"][action]:
                            refused = "play refused by the engine"
                            break
                    actions["blue" if seat == 0 else "red"] = action
                    if seat == label_seat:
                        agent = "blue" if seat == 0 else "red"
                        seat_rows.append(
                            (
                                agent,
                                {k: np.array(v) for k, v in obs[agent].items()},
                                action,
                                step,
                            )
                        )
                if refused:
                    break
                obs, _rewards, _terminated, _truncated, _info = env.step(actions)
                step += 1
            if refused:
                skipped[refused] += 1
                continue

            group = int(tag[:15], 16)
            for _agent, obs_row, action, tick in seat_rows:
                writer.add(
                    obs_row,
                    action=action,
                    weight=1.0,
                    group=group,
                    seat=label_seat,
                    tick=tick,
                )
            written += 1
            rows += len(seat_rows)
            if written % 250 == 0:
                print(f"  {written}/{target} winning sides written", flush=True)

    writer.manifest.producer.update(
        {
            "matches": written,
            "rows": rows,
            "skipped": dict(sorted(skipped.items())),
            "seconds": round(time.monotonic() - start, 1),
        }
    )
    return Path(out) / context.engine_key, {
        "matches": written,
        "rows": rows,
        "skipped": dict(sorted(skipped.items())),
        "seconds": round(time.monotonic() - start, 1),
    }


def main() -> None:
    import argparse

    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=TARGET)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    if POINTER.is_file() and not args.rebuild:
        path = Path(POINTER.read_text(encoding="utf-8").strip())
        if path.is_dir():
            print(f"using existing shards {path}; pass --rebuild to replay them")
            return

    winners = json.loads(WINNERS.read_text(encoding="utf-8"))
    uc = [w for w in winners if w["league"] == "Ultimate Champion"]
    others = [w for w in winners if w["league"] != "Ultimate Champion"]
    candidates = uc + others
    tags = {w["tag"] for w in candidates}
    print(f"{len(uc)} UC winners + {len(others)} other winners in IL_Replay_1115", flush=True)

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

    learner = make_learner_v2(device="cpu")
    env = learner.build_env()
    battle = env
    catalogue = frozenset(card.name for card in battle.engine.cards())
    ROOT.mkdir(parents=True, exist_ok=True)
    shards, record = write_rows(
        learner, ROOT, candidates, payloads, catalogue, battle, env, target=int(args.target)
    )
    env.close()
    POINTER.write_text(f"{shards}\n", encoding="utf-8")
    record.update(
        {
            "shards": str(shards),
            "sources": ["A1A2CV3/IL_Replay_1115"],
            "uc_candidates": len(uc),
            "target": int(args.target),
            "deck": list(DECK),
            "evolved": list(EVO_CARDS),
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
