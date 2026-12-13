"""Train ``bc_v3`` on the clean 2-Evo Classic 2.6 corpus with a sane play weight.

Fixes over ``train_bc_v2``:

* Trains on ``build_bc_v3`` shards (winners whose evo set is exactly Cannon+Skeletons,
  replayed on the ``EVO_CARDS_26`` env) — no Evo Musketeer / Ice Spirits observation drift.
* ``--play-weight`` defaults to 5.0 (bc_v2 used 400, which inverted the play/NOOP gate:
  argmax wanted to play on 58% of rows and the policy spam-played 71 cards/game).
* Writes ``artifacts/bc_v3/policy`` in the same native ``Learner.load_policy`` layout.

Run from the repository root::

    .venv/bin/python -m hog26.train_bc_v3 --epochs 6 --play-weight 5.0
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

from .build_bc_v3 import BUILD, POINTER
from .deck import DECK
from .env26 import make_learner_26
from .train_bc_v2 import measure

POLICY = Path("artifacts/bc_v3/policy")
METRICS = Path("artifacts/bc_v3/train_v3.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--play-weight", type=float, default=5.0)
    parser.add_argument(
        "--card-weight",
        default="",
        help="comma-separated name=weight overrides for specific cards, e.g. "
        "'Musketeer=2.0,IceGolemite=0.7' (multiplies the play weight per card)",
    )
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
        raise SystemExit(f"{POINTER} is missing; run `.venv/bin/python -m hog26.build_bc_v3`")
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

    learner = make_learner_26(device=args.device)
    build = json.loads(BUILD.read_text(encoding="utf-8")) if BUILD.is_file() else {}
    print(
        f"training on {build.get('matches', '?')} clean 2-evo winning sides, "
        f"{build.get('rows', 0):,} rows, device {args.device}, "
        f"play weight {args.play_weight:g}, {args.epochs} epochs"
    )

    reader = ShardReader(shards, ShardContext.of_config(learner.config), cache="disk")
    kwargs = dict(getattr(learner, "_kwargs", {}))
    kwargs["printer"] = lambda _line: None
    kwargs["install_signal_handler"] = False
    started = time.monotonic()
    factor = float(args.play_weight)
    card_weights: dict[str, float] = {}
    if args.card_weight.strip():
        for part in args.card_weight.split(","):
            name, _, value = part.partition("=")
            card_weights[name.strip()] = float(value)

    # Per-card play weights: map (group, tick) -> card name once, then multiply each play
    # row's weight by its card's multiplier. NOOP rows keep weight 1.0.
    card_mult: dict[tuple[int, int], float] = {}
    if card_weights:
        lookup_path = Path("artifacts/bc_v3/card_lookup.npz")
        if not lookup_path.is_file():
            raise SystemExit(f"{lookup_path} missing; rebuild the card lookup first")
        with np.load(lookup_path) as z:
            for g, t, c in zip(z["group"].tolist(), z["tick"].tolist(), z["card"].tolist()):
                if c in card_weights:
                    card_mult[(int(g), int(t))] = float(card_weights[c])
        print(f"per-card weights active for {len(card_weights)} cards, "
              f"{len(card_mult)} rows boosted", flush=True)

    def weight_of(columns):
        base = np.where(columns["action"] == NOOP, 1.0, factor).astype(np.float32)
        if card_mult:
            groups = columns["group"].astype(np.int64)
            ticks = columns["tick"].astype(np.int64)
            for i in range(len(base)):
                mult = card_mult.get((int(groups[i]), int(ticks[i])))
                if mult is not None:
                    base[i] *= mult
        return base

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
                        "dataset": "A1A2CV3/IL_Replay_1115 (clean cannon+skeletons winners)",
                        "evolutions": ["Cannon", "Skeletons"],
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
        "evolved": ["Cannon", "Skeletons"],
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
