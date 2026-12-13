"""Train ``bc_v2`` on the fresh winning Classic 2.6 corpus, fixing the no-op trap.

The native ``royaleimitate.clone`` accepts a row's ``weight`` but has no knob to
rescale it, so this trainer reads the same shards through ``ShardReader.batches``
and passes a ``weight_of`` that multiplies card-play rows by ``--play-weight``.
Everything else -- the AdamW optimizer, cosine schedule, best-validation
checkpoint, probe rows and native ``Learner.load_policy`` artifact -- is the
same layout ``clone`` writes.

Run from the repository root::

    .venv/bin/python -m hog26.train_bc_v2 --epochs 6 --play-weight 5.0
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import msgspec
import numpy as np
import torch

from royaleimitate.artifacts import ProbeSet, probe_log_probs, write_actor_artifact
from royaleimitate.shards import ShardContext, ShardReader
from royalelearn.extensions import LearningCoordinator, write_environment_record, write_policy_record
from royalegym.action import NOOP

from .build_bc_v2 import BUILD, POINTER, ROOT
from .deck import DECK, EVO_CARDS, make_learner_v2

POLICY = ROOT / "policy"
METRICS = ROOT / "train_v2.json"


def measure(actor, reader, codec, *, split: str, batch_rows: int = 1024, seed: int = 7) -> dict:
    """Overall / play-only NLL, play-only top-1 card accuracy, argmax no-op rate.

    All four are on the named split, with the shard's own (unscaled) weights.
    A play's card slot is ``(action - 1) // tiles``; tile count is fixed by the
    action space (2305 actions = NOOP + 8 slots x 288 tiles).
    """
    tiles = (reader.manifest.context.n_actions - 1) // 8
    total_nll = total_weight = 0.0
    play_nll = play_weight = 0.0
    play_rows = play_top1 = play_exact = 0
    noop_rows = rows = 0
    for batch in reader.batches(codec, split=split, batch_rows=batch_rows, seed=seed, epoch=0):
        with torch.no_grad():
            distribution = actor.distribution(batch.obs)
            log_probs = distribution.log_prob(batch.actions)
            mode = distribution.mode()
        weights = batch.weights
        actions = batch.actions
        total_nll += float(-(log_probs * weights).sum())
        total_weight += float(weights.sum())
        play = actions != NOOP
        if play.any():
            play_nll += float(-(log_probs[play] * weights[play]).sum())
            play_weight += float(weights[play].sum())
            play_rows += int(play.sum())
            play_top1 += int(((mode[play] - 1) // tiles == (actions[play] - 1) // tiles).sum())
            play_exact += int((mode[play] == actions[play]).sum())
        noop_rows += int((mode == NOOP).sum())
        rows += int(actions.numel())
    return {
        "rows": rows,
        "nll": total_nll / max(total_weight, 1e-8),
        "play_rows": play_rows,
        "play_nll": play_nll / max(play_weight, 1e-8),
        "play_top1_card": play_top1 / max(play_rows, 1),
        "play_top1_action": play_exact / max(play_rows, 1),
        "argmax_noop_rate": noop_rows / max(rows, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--play-weight", type=float, default=5.0)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(POLICY))
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    if not POINTER.is_file():
        raise SystemExit(f"{POINTER} is missing; run `.venv/bin/python -m hog26.build_bc_v2`")
    shards = Path(POINTER.read_text(encoding="utf-8").strip())
    if not shards.is_dir():
        raise SystemExit(f"the shard directory {shards} is missing")
    output = Path(args.out)
    if output.exists() and any(output.iterdir()):
        if not args.rebuild:
            raise SystemExit(f"{output} exists; pass --rebuild to retrain")
        print(f"removing {output}")
        shutil.rmtree(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    learner = make_learner_v2(device=args.device)
    build = json.loads(BUILD.read_text(encoding="utf-8")) if BUILD.is_file() else {}
    print(
        f"training on {build.get('matches', '?')} winning sides, "
        f"{build.get('rows', 0):,} rows, device {args.device}, "
        f"play weight {args.play_weight:g}, {args.epochs} epochs"
    )

    reader = ShardReader(shards, ShardContext.of_config(learner.config), cache="disk")
    kwargs = dict(getattr(learner, "_kwargs", {}))
    kwargs["printer"] = lambda _line: None
    kwargs["install_signal_handler"] = False
    started = time.monotonic()
    factor = float(args.play_weight)
    weight_of = lambda columns: np.where(columns["action"] == NOOP, 1.0, factor).astype(np.float32)

    with tempfile.TemporaryDirectory() as scratch:
        run = LearningCoordinator(
            learner.config,
            device=learner.device,
            resume=None,
            run_dir=Path(scratch) / "run",
            **kwargs,
        )
        with run:
            torch.manual_seed(int(args.seed))
            codec = run.row_codec()
            actor = run.model.actor
            optimizer = torch.optim.AdamW(
                actor.parameters(), lr=args.lr, weight_decay=args.weight_decay
            )
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, args.epochs)
            )

            def epoch_loss(epoch: int) -> float:
                total, weight = 0.0, 0.0
                for batch in reader.batches(
                    codec,
                    split="train",
                    batch_rows=args.batch_size,
                    seed=int(args.seed),
                    epoch=epoch,
                    weight_of=weight_of,
                ):
                    distribution = actor.distribution(batch.obs)
                    log_probs = distribution.log_prob(batch.actions)
                    loss = -(log_probs * batch.weights).sum() / batch.weights.sum().clamp_min(1e-8)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    total += float(loss.detach()) * float(batch.weights.sum())
                    weight += float(batch.weights.sum())
                return total / max(weight, 1e-8)

            history: list[dict] = []
            val0 = measure(actor, reader, codec, split="validation")
            history.append({"epoch": 0, **val0})
            best = val0["nll"]
            best_state = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
            best_epoch, waited = 0, 0
            print(
                f"epoch 0: overall val NLL {val0['nll']:.4f}, "
                f"play NLL {val0['play_nll']:.4f}, argmax no-op {val0['argmax_noop_rate']:.1%}"
            )
            for epoch in range(1, int(args.epochs) + 1):
                began = time.monotonic()
                train_loss = epoch_loss(epoch - 1)
                schedule.step()
                val = measure(actor, reader, codec, split="validation")
                val["epoch"] = epoch
                val["train_loss"] = train_loss
                val["seconds"] = round(time.monotonic() - began, 1)
                history.append(val)
                print(
                    f"epoch {epoch}/{args.epochs}: overall val NLL {val['nll']:.4f}, "
                    f"play NLL {val['play_nll']:.4f}, "
                    f"play top-1 card {val['play_top1_card']:.1%}, "
                    f"argmax no-op {val['argmax_noop_rate']:.1%} "
                    f"({val['seconds']}s)"
                )
                if val["nll"] < best:
                    best = val["nll"]
                    best_state = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
                    best_epoch, waited = epoch, 0
                else:
                    waited += 1
                if waited >= args.patience:
                    print(f"no better for {args.patience} epochs; keeping epoch {best_epoch}")
                    break
            actor.load_state_dict(best_state)
            actor.eval()

            probe_rows = []
            for index in range(len(reader.manifest.parts)):
                packed, _scalars = reader.packed(index, codec, split="validation")
                probe_rows.append(packed)
                if sum(row.shape[0] for row in probe_rows) >= 1024:
                    break
            probe = np.concatenate(probe_rows)[:1024]
            log_probs, _mask = probe_log_probs(actor, codec, probe)
            template = run.snapshot_template
            spec = msgspec.structs.replace(
                template,
                meta={
                    **template.meta,
                    "clone": {
                        "validation_nll": [round(h["nll"], 6) for h in history],
                        "best_validation_nll": round(best, 6),
                        "best_epoch": best_epoch,
                        "play_weight": factor,
                        "demonstration_rows": int(reader.manifest.rows),
                        "engine_key": reader.manifest.engine_key,
                        "dataset": "A1A2CV3/IL_Replay_1115",
                        "evolutions": list(EVO_CARDS),
                    },
                },
            )
            write_actor_artifact(
                output,
                actor.state_dict(),
                spec,
                probe=ProbeSet(rows=probe, log_probs=log_probs),
            )
            write_policy_record(output, run.spec, learner.config.net)
            write_environment_record(output, learner.environment)

    final = measure(actor, reader, codec, split="validation")
    metrics = {
        "deck": list(DECK),
        "evolved": list(EVO_CARDS),
        "device": args.device,
        "play_weight": factor,
        "epochs_requested": int(args.epochs),
        "best_epoch": best_epoch,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "train_seconds": round(time.monotonic() - started, 1),
        "shards": str(shards),
        "train_rows": reader.manifest.rows,
        "validation_rows": reader.manifest.validation_rows,
        "history": history,
        "final_validation": final,
        "policy_folder": str(output),
    }
    METRICS.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nbest epoch {best_epoch}; final val: overall NLL {final['nll']:.4f}, "
        f"play NLL {final['play_nll']:.4f}, play top-1 card {final['play_top1_card']:.1%}, "
        f"argmax no-op {final['argmax_noop_rate']:.1%}"
    )
    print(f"native policy folder: {output}")
    print(f"metrics: {METRICS}")


if __name__ == "__main__":
    main()
