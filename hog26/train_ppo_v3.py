"""STAGED — overnight ``ppo_v3`` from a CLEAN ``bc_v3`` start.

A full 9M-step run completed on 2026-12-10 (see ``artifacts/ppo_v3``); do not re-run
as-is: its monitor flagged a Fireball collapse that the alert-only design did not stop.

This deliberately throws away ``ppo_v2_league`` (the corner-spam checkpoint):
there is no ``--init-checkpoint`` flag and no code path that reads it. PPO starts
from ``artifacts/bc_v3/policy_cal`` (the calibrated 2-Evo human clone) and the
same artifact is the KL reference, so the anchor keeps the policy at real 2.6
card usage instead of drifting to bridge-corner spam.

Differences from ``hog26.train_ppo``:

* **Clean bc_v3 start.** ``init_dir = calib_dir = bc_v3_cal``. Any attempt to
  point this module at ``ppo_v2_league`` is rejected in :func:`main`.
* **Stronger KL anchor.** ``kl_coef_start=0.8`` / ``kl_coef_min=0.05`` and a
  tighter ``0.05 -> 0.15`` budget over 4M steps (vs 0.3/0.01 and 0.15->0.40).
* **Per-card usage monitoring every 25 iters.** A checkpoint is exported and
  evaluated on ``defend``/``patient`` (5 games each, both seats); Cannon,
  Musketeer and Fireball per-game counts plus top-tile concentration are logged
  to ``card_usage.jsonl`` with a loud ``CARD COLLAPSE`` warning. This catches a
  Cannon/Fireball collapse within a few hundred thousand steps, not 8 hours later.
* **Anti-bridge-spam opponent pool.** ``ANTI_SPAM_FIELD_DECKS`` replaces
  ``FIELD_DECKS`` for this run: Hog Mirror x2 (baseline), PEKKA bridge spam x2,
  Mega Knight, Valkyrie/Bowler splash, LavaLoon, Log Bait. All card names are
  verified present in the 143-card royalesim catalogue.
* **MPS-safe overnight run.** ``torch.mps.synchronize()/empty_cache()`` every 10
  iters and after every monitoring evaluation; defaults to 420 wall minutes.

Launch command (ONLY after the bc_v3 8-card gate passes and the user approves)::

    cd <repo-root> && \\
    .venv/bin/python -m hog26.train_ppo_v3 \\
      --minutes 420 --max-steps 9_000_000 --steps-per-iter 16_384 \\
      --lr-actor 8e-5 --lr-critic 2e-4 \\
      --workers 8 --games-per-worker 4 --shards-per-worker 2 \\
      --device mps --seed 20261211

No training is launched by importing this module.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from . import train_ppo
from .bc_v3_tools import run_games
from .deck import DECK as DECK_NAMES

ROOT = Path("artifacts/ppo_v3")
BC_V3_CAL = Path("artifacts/bc_v3/policy_cal")

# Opponent pool: Hog Mirror x2, PEKKA bridge spam x2, Mega Knight,
# Valkyrie/Bowler splash, LavaLoon, Log Bait. Duplicates raise sampling weight.
ANTI_SPAM_FIELD_DECKS: tuple[tuple[str, ...], ...] = (
    DECK_NAMES,  # 1. Hog Mirror (control)
    DECK_NAMES,  # 2. Hog Mirror (control)
    ("Pekka", "BattleRam", "Assassin", "ElectroWizard", "Ghost", "Minions", "Poison", "Zap"),  # 3. PEKKA bridge spam
    ("Pekka", "BattleRam", "Assassin", "ElectroWizard", "Ghost", "Minions", "Poison", "Zap"),  # 4. PEKKA bridge spam (x2)
    ("MegaKnight", "BattleRam", "ElectroWizard", "Bats", "Lightning", "Fireball", "Zap", "Miner"),  # 5. Mega Knight
    ("Valkyrie", "Bowler", "Tombstone", "Skeletons", "IceSpirits", "Fireball", "Log", "Tornado"),  # 6. Valkyrie/Bowler splash
    ("LavaHound", "Balloon", "MegaMinion", "Minions", "Barbarians", "Tombstone", "Fireball", "Zap"),  # 7. LavaLoon
    ("GoblinBarrel", "Princess", "Knight", "GoblinGang", "InfernoTower", "Rocket", "Log", "IceSpirits"),  # 8. Log Bait
)

MONITOR_EVERY = 25
MONITOR_GAMES_PER_OPP = 5
# Collapse thresholds per Stage 3 spec: alert when Cannon < 1.5 or Fireball < 0.5.
MIN_CANNON, MIN_MUSKETEER, MIN_FIREBALL = 1.5, 2.0, 0.5
FORBIDDEN_PATHS = ("ppo_v2_league",)


def _mps_empty_cache() -> None:
    import torch

    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()


def monitor_card_usage(
    checkpoint: Path,
    *,
    log_path: Path,
    device: str,
    tag: str,
) -> dict:
    """Evaluate one checkpoint on defend/patient and log 8-card usage + collapse flags."""
    r = run_games(
        checkpoint,
        mode="sampled",
        noop_bias=0.0,
        opponents=("defend", "patient"),
        games_per_opp=MONITOR_GAMES_PER_OPP,
        base_seed=20261211,
    )
    per_game = r["per_card_per_game"]
    flags = {
        "cannon_ok": per_game["Cannon"] >= MIN_CANNON,
        "musketeer_ok": per_game["Musketeer"] >= MIN_MUSKETEER,
        "fireball_ok": per_game["Fireball"] >= MIN_FIREBALL,
        "cards_per_game_ok": 35.0 <= r["cards_per_game"] <= 50.0,
    }
    flag = "CARD COLLAPSE" if not all(flags.values()) else "healthy"
    entry = {
        "tag": tag,
        "checkpoint": str(checkpoint),
        "window_games": 2 * MONITOR_GAMES_PER_OPP,
        "cards_per_game": r["cards_per_game"],
        "per_card_per_game": per_game,
        "top_tiles": {
            c: [{"xy": t["xy"], "n": t["n"]} for t in r["top_tiles"][c]]
            for c in ("Cannon", "Musketeer", "Fireball", "HogRider")
        },
        "flags": flags,
        "status": flag,
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    if flag != "healthy":
        print(
            f"  WARNING {flag}: c/g={r['cards_per_game']:.1f} "
            f"Cannon={per_game['Cannon']:.2f} Musketeer={per_game['Musketeer']:.2f} "
            f"Fireball={per_game['Fireball']:.2f} -- check {log_path}",
            flush=True,
        )
    else:
        print(
            f"  card usage ok: c/g={r['cards_per_game']:.1f} "
            f"Cannon={per_game['Cannon']:.2f} Musketeer={per_game['Musketeer']:.2f} "
            f"Fireball={per_game['Fireball']:.2f}",
            flush=True,
        )
    if device == "mps":
        _mps_empty_cache()
    return entry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=float, default=420.0)
    parser.add_argument("--max-steps", type=int, default=9_000_000)
    parser.add_argument("--steps-per-iter", type=int, default=16_384)
    parser.add_argument("--warmup-iters", type=int, default=6)
    parser.add_argument("--lr-actor", type=float, default=8e-5)
    parser.add_argument("--lr-critic", type=float, default=2e-4)
    parser.add_argument("--kl-budget-start", type=float, default=0.05)
    parser.add_argument("--kl-budget-end", type=float, default=0.15)
    parser.add_argument("--kl-budget-steps", type=int, default=4_000_000)
    parser.add_argument("--kl-coef-start", type=float, default=0.8)
    parser.add_argument("--kl-coef-min", type=float, default=0.05)
    parser.add_argument("--cosine-decay-steps", type=int, default=8_000_000)
    parser.add_argument("--cosine-min-scale", type=float, default=0.25)
    parser.add_argument("--opponent-mode", default="plugin:hog26.sharp_decode:sharp_tau025")
    parser.add_argument("--init-bc", default=str(BC_V3_CAL),
                        help="clean bc_v3 artifact to warm-start from (no ppo_v2 checkpoints)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--games-per-worker", type=int, default=4)
    parser.add_argument("--shards-per-worker", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--checkpoint-every", type=int, default=1_000_000)
    parser.add_argument("--candidate-every", type=int, default=500_000)
    parser.add_argument("--floor-admit-every", type=int, default=1_000_000)
    parser.add_argument("--monitor-every", type=int, default=MONITOR_EVERY)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--root-dir", default=str(ROOT))
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    # Hard guard: never resume or warm-start from the discarded corner-spam run.
    for value in (args.root_dir, args.init_bc):
        if any(tok in str(value) for tok in FORBIDDEN_PATHS):
            raise SystemExit(f"ppo_v3 refuses to touch the discarded checkpoint: {value}")
    if not Path(args.init_bc).is_dir():
        raise SystemExit(
            f"{args.init_bc} is missing; run hog26.calibrate_bc_v3 first (bc_v3 8-card gate)"
        )

    from royalelearn.extensions import LearningCoordinator, write_environment_record, write_policy_record

    root_dir = Path(args.root_dir)
    run_dir = root_dir / "run"
    if args.device == "mps":
        from .mps_float32_patch import apply

        print(apply(), flush=True)

    if run_dir.exists() and args.rebuild:
        shutil.rmtree(run_dir)
    root_dir.mkdir(parents=True, exist_ok=True)

    init_dir = Path(args.init_bc)   # bc_v3_cal: clean start AND KL reference
    calib_dir = init_dir
    bc_dir = init_dir

    # Swap ONLY this run's opponent pool; the module default stays untouched.
    train_ppo.FIELD_DECKS = ANTI_SPAM_FIELD_DECKS
    config, env_config = train_ppo.build_run_config(
        run_dir=run_dir,
        init_dir=init_dir,
        calib_dir=calib_dir,
        bc_dir=bc_dir,
        device=args.device,
        workers=args.workers,
        games_per_worker=args.games_per_worker,
        shards_per_worker=args.shards_per_worker,
        steps_per_iter=args.steps_per_iter,
        warmup_iters=args.warmup_iters,
        lr_actor=args.lr_actor,
        lr_critic=args.lr_critic,
        kl_threshold_backoff=0.02,  # tighter backoff -> keep the bc_v3 anchor
        kl_budget_start=args.kl_budget_start,
        kl_budget_end=args.kl_budget_end,
        kl_budget_steps=args.kl_budget_steps,
        kl_coef_start=args.kl_coef_start,
        kl_coef_min=args.kl_coef_min,
        cosine_decay_steps=args.cosine_decay_steps,
        cosine_min_scale=args.cosine_min_scale,
        opponent_mode=args.opponent_mode,
        candidate_every=args.candidate_every,
        floor_admit_every=args.floor_admit_every,
        seed=args.seed,
        checkpoint_every=args.checkpoint_every,
        viser=False,
    )
    print(
        f"ppo_v3: clean init+KL reference {init_dir}; "
        f"KL coef {args.kl_coef_start}->{args.kl_coef_min}, "
        f"budget {args.kl_budget_start}->{args.kl_budget_end}/{args.kl_budget_steps}; "
        f"{len(ANTI_SPAM_FIELD_DECKS)} anti-bridge-spam field decks",
        flush=True,
    )

    resume_ckpt = None
    if args.resume:
        from royalelearn.checkpoint import DirCheckpointStore

        resume_ckpt = DirCheckpointStore(run_dir).latest()
        if resume_ckpt is None:
            raise SystemExit(f"--resume requested but no checkpoint under {run_dir}")

    usage_log = root_dir / "card_usage.jsonl"
    started = time.monotonic()
    max_seconds = float(args.minutes) * 60.0
    stop_reason = "completed"
    monitor_interval = max(1, int(args.monitor_every))
    with LearningCoordinator(
        config,
        device=args.device,
        resume=resume_ckpt,
        run_dir=run_dir,
        install_signal_handler=True,
        printer=lambda line: print(line, flush=True),
    ) as run:
        write_policy_record(run_dir, run.spec, config.net)
        write_environment_record(run_dir, env_config)

        while run.cumulative_timesteps < int(args.max_steps):
            if time.monotonic() - started >= max_seconds:
                stop_reason = f"wall_clock_{args.minutes:.1f}m"
                break
            status = run.iterate()
            if args.device == "mps" and run.iteration % 10 == 0:
                _mps_empty_cache()
            if run.iteration > 0 and run.iteration % monitor_interval == 0:
                ckpt = Path(run.checkpoint())
                print(f"[iter {run.iteration}] per-card usage monitor -> {ckpt}", flush=True)
                monitor_card_usage(
                    ckpt, log_path=usage_log, device=args.device,
                    tag=f"iter_{run.iteration}",
                )
            if status == "q":
                stop_reason = "quit"
                break

        ckpt_path = run.checkpoint()
    summary = {
        "stage": "ppo_v3",
        "init_dir": str(init_dir),
        "discarded": "ppo_v2_league",
        "kl_coef_start": args.kl_coef_start,
        "kl_coef_min": args.kl_coef_min,
        "field_decks": [list(d) for d in ANTI_SPAM_FIELD_DECKS],
        "monitor_every": monitor_interval,
        "stop_reason": stop_reason,
        "wall_seconds": round(time.monotonic() - started, 1),
        "cumulative_env_steps": int(run.cumulative_timesteps),
        "final_checkpoint": str(ckpt_path),
        "card_usage_log": str(usage_log),
    }
    (root_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nfinished ({stop_reason}) -> {ckpt_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
