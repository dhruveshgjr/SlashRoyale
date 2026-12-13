"""Diagnose / calibrate a BC policy on the exact 2-Evo eval env.

Examples (from the repository root)::

    # Step 1 root cause: calibrated bc_v2, factorized decode, 10 games vs defend
    .venv/bin/python -m hog26.diag_bc_v3 \
        --policy artifacts/ppo_v1_smoke/bc_v2_calibrated \
        --modes factorized:threshold_0.25 \
        --opponents defend --games-per-opp 10 --out artifacts/bc_v2/diag_bc_v2_cal.json

    # Step 2: compare bc_v3 candidates and sweep the play threshold for ~43 cards/game
    .venv/bin/python -m hog26.diag_bc_v3 --sweep 0.05,0.10,0.15,0.20,0.25,0.30 \
        --opponents defend --games-per-opp 5
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .bc_v3_tools import run_games


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy", default="artifacts/bc_v3/policy",
        help="comma-separated policy folders to evaluate",
    )
    parser.add_argument(
        "--modes", default="sampled,factorized:threshold_0.25,joint:threshold_0.25",
        help="comma-separated decode modes",
    )
    parser.add_argument("--noop-bias", type=float, default=0.0)
    parser.add_argument("--opponents", default="defend")
    parser.add_argument("--games-per-opp", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=20261211)
    parser.add_argument("--sweep", default="", help="comma-separated thresholds to sweep (factorized)")
    parser.add_argument(
        "--sweep-bias", default="", help="comma-separated NOOP biases to sweep"
    )
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    policies = [Path(p.strip()) for p in args.policy.split(",") if p.strip()]
    opponents = tuple(o.strip() for o in args.opponents.split(",") if o.strip())
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    report: dict = {"policies": [str(p) for p in policies], "opponents": list(opponents)}
    started = time.monotonic()
    for policy in policies:
        key = str(policy)
        report[key] = {}
        biases = [float(args.noop_bias)]
        if args.sweep_bias.strip():
            biases = [float(b.strip()) for b in args.sweep_bias.split(",") if b.strip()]
        configured = list(modes)
        if args.sweep.strip():
            configured += [f"factorized:threshold_{t.strip()}" for t in args.sweep.split(",") if t.strip()]
        for bias in biases:
            for mode in configured:
                label = f"{mode}|bias_{bias:g}"
                print(f"\n== {policy}  {mode}  bias={bias:g} ==", flush=True)
                r = run_games(
                    policy,
                    mode=mode,
                    noop_bias=bias,
                    opponents=opponents,
                    games_per_opp=int(args.games_per_opp),
                    base_seed=int(args.base_seed),
                )
                report[key][label] = r
                print(
                    f"  win {r['total']['win_rate']:.0%}  cards/game {r['cards_per_game']:.2f}  "
                    f"per-card {r['per_card_plays']}",
                    flush=True,
                )
                print(
                    f"  hi-elixir slot mass: {r['hi_elixir']['slot_mass']}\n"
                    f"  hi-elixir tile-max:  {r['hi_elixir']['tile_max_frac']}",
                    flush=True,
                )
    report["seconds"] = round(time.monotonic() - started, 1)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
