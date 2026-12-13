"""Train the pilot Classic 2.6 Behaviour-Cloning policy on CPU.

``royaleimitate.clone`` trains the learner's actor on the shards
``hog26.build_bc_shards`` wrote, keeps the best validation epoch, and writes a
native actor artifact folder.  This script also writes the requested
``policy.pt`` checkpoint and measures final train/validation NLL and top-1
action accuracy.

Run from the repository root::

    .venv/bin/python -m hog26.train_bc
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import torch

from royaleimitate import clone
from royaleimitate.artifacts import read_actor_artifact
from royaleimitate.shards import ShardContext, ShardReader
from royalelearn.extensions import LearningCoordinator

from .deck import DECK
from .build_bc_shards import BUILD, POINTER, make_learner

ROOT = Path("artifacts/bc_pilot")
POLICY = ROOT / "policy"
POLICY_PT = ROOT / "policy.pt"
METRICS = ROOT / "metrics.json"
EPOCHS = 1
BATCH_SIZE = 256


def measure(actor, reader, codec, split: str, *, batch_rows: int = 512) -> tuple[float, float, int]:
    """Weighted NLL and top-1 accuracy of ``actor`` over one split, and its row count."""
    total_loss = 0.0
    total_weight = 0.0
    correct = 0
    rows = 0
    for batch in reader.batches(
        codec, split=split, batch_rows=batch_rows, seed=12345, epoch=0
    ):
        with torch.no_grad():
            distribution = actor.distribution(batch.obs)
            log_probs = distribution.log_prob(batch.actions)
            predicted = distribution.mode()
        weights = batch.weights
        loss = -(log_probs * weights).sum() / weights.sum().clamp_min(1e-8)
        total_loss += float(loss) * float(weights.sum())
        total_weight += float(weights.sum())
        correct += int((predicted == batch.actions).sum())
        rows += int(batch.actions.numel())
    return total_loss / max(total_weight, 1e-8), correct / max(rows, 1), rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild", action="store_true", help="delete an existing policy and train again"
    )
    parser.add_argument(
        "--keep-cache",
        action="store_true",
        help="keep the multi-GB packed-row cache beside the shards",
    )
    args = parser.parse_args()

    if not POINTER.is_file():
        raise SystemExit(f"{POINTER} is missing; run `.venv/bin/python -m hog26.build_bc_shards`")
    shards = Path(POINTER.read_text(encoding="utf-8").strip())
    build_record = json.loads(BUILD.read_text(encoding="utf-8")) if BUILD.is_file() else {}
    if not shards.is_dir():
        raise SystemExit(f"the shard directory {shards} is missing; rebuild the shards")

    if POLICY.exists() and any(POLICY.iterdir()):
        if not args.rebuild:
            raise SystemExit(f"{POLICY} already exists; pass --rebuild to retrain it")
        print(f"removing {POLICY}")
        shutil.rmtree(POLICY)
    POLICY_PT.unlink(missing_ok=True)

    learner = make_learner()
    if build_record:
        print(
            f"training on {build_record.get('matches', '?')} matches, "
            f"{build_record.get('rows', 0):,} rows on CPU"
        )
    else:
        print("training on CPU")

    started = time.monotonic()
    digest = clone(
        learner,
        shards,
        POLICY,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=3e-4,
        weight_decay=0.01,
        patience=1,
        seed=0,
        cache="disk",
    )
    train_seconds = time.monotonic() - started

    spec = json.loads((POLICY / "spec.json").read_text(encoding="utf-8"))
    clone_meta = spec.get("meta", {}).get("clone", {})
    artifact = read_actor_artifact(POLICY)

    reader = ShardReader(shards, ShardContext.of_config(learner.config), cache="disk")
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

            train_nll, train_top1, train_rows = measure(
                run.model.actor, reader, codec, "train"
            )
            val_nll, val_top1, val_rows = measure(
                run.model.actor, reader, codec, "validation"
            )

    metrics = {
        "deck": list(DECK),
        "device": "cpu",
        "matches": build_record.get("matches"),
        "rows": reader.manifest.rows,
        "train_rows": train_rows,
        "validation_rows": val_rows,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "train_seconds": round(train_seconds, 3),
        "shard_build_seconds": build_record.get("seconds"),
        "validation_nll_history": clone_meta.get("validation_nll", []),
        "initial_validation_nll": (clone_meta.get("validation_nll") or [None])[0],
        "best_validation_nll": clone_meta.get("best_validation_nll"),
        "final_train_nll": round(train_nll, 6),
        "final_validation_nll": round(val_nll, 6),
        "train_top1": round(train_top1, 6),
        "validation_top1": round(val_top1, 6),
        "artifact_digest": digest,
        "policy_folder": str(POLICY),
        "checkpoint": str(POLICY_PT),
    }

    torch.save(
        {
            "format": 1,
            "deck": list(DECK),
            "state_dict": artifact.state,
            "snapshot_spec": spec,
            "metrics": metrics,
        },
        POLICY_PT,
    )
    METRICS.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    if not args.keep_cache:
        packed = shards / "packed"
        if packed.is_dir():
            shutil.rmtree(packed, ignore_errors=True)

    print("\n=== pilot BC result ===")
    print(f"training time       {train_seconds:.1f}s ({EPOCHS} epoch, CPU)")
    print(f"validation NLL      {metrics['initial_validation_nll']:.4f} -> {val_nll:.4f}")
    print(f"train NLL           {train_nll:.4f}")
    print(f"top-1 accuracy      train {train_top1:.1%}, validation {val_top1:.1%}")
    print(f"native policy       {POLICY}")
    print(f"checkpoint          {POLICY_PT}")
    print(f"metrics             {METRICS}")


if __name__ == "__main__":
    main()
