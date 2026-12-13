"""Short CPU-vs-MPS PPO throughput/finiteness benchmark (Step 1 of the smoke plan).

Both devices run the identical short bounded PPO job (8 parallel CPU battles,
same seed, same step budget).  MPS uses the documented runtime float32 override
in ``hog26.mps_float32_patch``; site-packages are never modified.  The report is
appended to ``artifacts/ppo_v1_smoke/device_bench.json``.

Run from the repository root::

    .venv/bin/python -m hog26.bench_ppo_device --device cpu
    .venv/bin/python -m hog26.bench_ppo_device --device mps
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

from royalelearn import Learner
from royalegym import make_env

from .deck import DECK, EVO_CARDS

ROOT = Path("artifacts/ppo_v1_smoke")
OUT = ROOT / "device_bench.json"


def build_bench_env():
    """Evolution-enabled Classic 2.6, Evo Cannon + Evo Skeletons, default card table."""
    return make_env(deck=DECK, evolved=("Cannon", "Skeletons"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    parser.add_argument("--steps", type=int, default=8192)
    parser.add_argument("--steps-per-update", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()

    ROOT.mkdir(parents=True, exist_ok=True)
    patch_note = ""
    if args.device == "mps":
        from .mps_float32_patch import apply

        patch_note = apply()
        print(patch_note)

    save_dir = ROOT / f"bench_{args.device}"
    if save_dir.exists():
        shutil.rmtree(save_dir)

    learner = Learner(
        build_bench_env,
        n_envs=8,
        device=args.device,
        save_dir=save_dir,
        resume=False,
        seed=0,
        steps_per_update=args.steps_per_update,
        ppo_epochs=args.epochs,
        checkpoint_every=10**9,  # no mid-run checkpoints: only the final one
        verbose=False,
    )
    note = f"device resolved to {learner.device}"
    print(note)
    started = time.monotonic()
    learner.learn(total_steps=args.steps)
    wall = time.monotonic() - started

    rows = [json.loads(line) for line in (save_dir / "metrics.jsonl").read_text().splitlines()]
    watch = (
        "ppo/policy_loss",
        "ppo/value_loss",
        "ppo/kl",
        "ppo/clip_fraction",
        "ppo/explained_variance",
        "ppo/entropy",
        "throughput/overall_steps_per_second",
        "throughput/collected_steps_per_second",
        "run/cumulative_env_steps",
        "env/episodes_completed",
    )
    nonfinite = {
        key: [r.get("run/iteration") for r in rows if isinstance(r.get(key), float) and not math.isfinite(r[key])]
        for key in watch
    }
    nonfinite = {k: v for k, v in nonfinite.items() if v}
    last = rows[-1] if rows else {}
    identity = {}
    identity_path = save_dir / "identity.json"
    if identity_path.is_file():
        identity = json.loads(identity_path.read_text())
    report = {
        "device_requested": args.device,
        "device_resolved": learner.device,
        "patch_note": patch_note,
        "note": note,
        "total_steps": args.steps,
        "iterations": len(rows),
        "wall_seconds": round(wall, 1),
        "steps_per_second": round(args.steps / wall, 1),
        "battles_min": round(
            (last.get("env/episodes_completed") or 0) / wall * 60, 2
        ),
        "last_iteration": {key: last.get(key) for key in watch if key in last},
        "nonfinite_fields": nonfinite,
        "clean": not nonfinite,
        "identity": identity,
    }
    existing = json.loads(OUT.read_text()) if OUT.is_file() else []
    existing = [r for r in existing if r["device_requested"] != args.device]
    existing.append(report)
    OUT.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
