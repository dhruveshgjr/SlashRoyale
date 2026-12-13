"""Measure the no-op bias in the pilot BC policy.

Human replays label one decision per 500 ms; almost all of them are no-ops.  A
policy that always says "no-op" therefore scores high top-1 accuracy while never
playing a card.  This script makes that visible from the validation split.

Run from the repository root::

    .venv/bin/python -m hog26.analyze_policy
"""

from __future__ import annotations

import json
import tempfile
from collections import Counter
from pathlib import Path

import torch

from royaleimitate.artifacts import read_actor_artifact
from royaleimitate.shards import ShardContext, ShardReader
from royalelearn.extensions import LearningCoordinator

from .build_bc_shards import make_learner

ROOT = Path("artifacts/bc_pilot")
POLICY = ROOT / "policy"
OUT = ROOT / "noop_analysis.json"


def main() -> None:
    shards = Path((ROOT / "shards.txt").read_text(encoding="utf-8").strip())
    learner = make_learner()
    reader = ShardReader(shards, ShardContext.of_config(learner.config), cache=False)
    artifact = read_actor_artifact(POLICY)

    kwargs = dict(getattr(learner, "_kwargs", {}))
    kwargs["printer"] = lambda _line: None
    kwargs["install_signal_handler"] = False
    with tempfile.TemporaryDirectory() as scratch:
        run = LearningCoordinator(
            learner.config,
            device=learner.device,
            resume=None,
            run_dir=Path(scratch) / "run",
            **kwargs,
        )
        with run:
            codec = run.row_codec()
            state = artifact.state
            if state and all(name.startswith("actor.") for name in state):
                state = {name.removeprefix("actor."): value for name, value in state.items()}
            run.model.actor.load_state_dict(state)
            run.model.actor.eval()

            total = noop = correct = correct_noop = correct_play = argmax_noop = 0
            games: Counter = Counter()
            for batch in reader.batches(
                codec, split="validation", batch_rows=512, seed=0
            ):
                with torch.no_grad():
                    distribution = run.model.actor.distribution(batch.obs)
                    predicted = distribution.mode()
                actions = batch.actions
                is_noop = actions == 0
                total += int(actions.numel())
                noop += int(is_noop.sum())
                correct += int((predicted == actions).sum())
                correct_noop += int(((predicted == actions) & is_noop).sum())
                correct_play += int(((predicted == actions) & ~is_noop).sum())
                argmax_noop += int((predicted == 0).sum())
                for group, play in zip(batch.groups.tolist(), (~is_noop).tolist(), strict=True):
                    games[int(group)] += int(play)

    plays = total - noop
    result = {
        "validation_rows": total,
        "validation_games": len(games),
        "noop_rows": noop,
        "noop_share": noop / max(total, 1),
        "play_rows": plays,
        "top1_all": correct / max(total, 1),
        "top1_noop_rows": correct_noop / max(noop, 1),
        "top1_play_rows": correct_play / max(plays, 1),
        "argmax_noop_share": argmax_noop / max(total, 1),
        "human_plays_per_side_per_game": (
            plays / (2 * len(games)) if games else 0.0
        ),
        "note": (
            "The validation split is dominated by no-ops, so a policy that always "
            "predicts no-op gets high top-1 accuracy.  The evaluation samples from "
            "the masked policy instead of taking its argmax."
        ),
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
