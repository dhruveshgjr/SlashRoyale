"""Bake the human-cadence NOOP bias into ``bc_v3`` to produce ``bc_v3_cal``.

``bc_v3`` is trained on the clean 2-Evo corpus with ``--play-weight 5``; its
sampled decoder wants to play too often (~68 cards/game). Adding a positive bias
to ``head.noop.bias`` lowers P(play) to the dataset's ~43 cards/game. The bias is
baked into the artifact weights (exactly like ``bc_v2_cal``), so every consumer —
sim eval, PPO's KL reference and live ``play_live --mode sampled`` — sees the same
calibrated policy. No site-packages are touched.

Run from the repository root::

    .venv/bin/python -m hog26.calibrate_bc_v3 --noop-bias 1.2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .train_ppo import prepare_calibrated_bc

SOURCE = Path("artifacts/bc_v3/policy")
TARGET = Path("artifacts/bc_v3/policy_cal")
META = Path("artifacts/bc_v3/calibration.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(SOURCE))
    parser.add_argument("--target", default=str(TARGET))
    parser.add_argument("--noop-bias", type=float, default=1.2)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    target = prepare_calibrated_bc(
        Path(args.source),
        Path(args.target),
        noop_bias_delta=float(args.noop_bias),
        device=args.device,
        rebuild=bool(args.rebuild),
    )
    meta = {
        "source": str(args.source),
        "target": str(target),
        "noop_bias_delta": float(args.noop_bias),
        "cadence_target_cards_per_game": 43,
        "decoder": "sampled (royalelearn masked sampling)",
        "evolutions": ["Cannon", "Skeletons"],
    }
    META.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"bc_v3_cal: {target} (noop bias +{args.noop_bias:g})")
    print(f"calibration meta: {META}")


if __name__ == "__main__":
    main()
