"""STAGED — ``ppo_v4`` from a CLEAN mirrored ``bc_v4_cal`` start (see ppo_v4_plan.md).

Fixes vs ``ppo_v3`` (whose 9M-step run collapsed Fireball 2.55 -> 0.20/g while its
alert-only monitor watched): constant KL budget with a high coef floor, a DemoBC
regulariser, optimizer-throughput fixes (32 steps/iter, adam_eps 1e-6), a
mirror-heavier opponent mix with factorized opponent decode, and a **hard auto-abort
after 2 consecutive collapsed monitor windows**.

* **Clean bc_v4 start.** ``init_dir = calib_dir = bc_v4_cal`` (mirror-augmented
  corpus); any attempt to point this module at ``ppo_v2_league`` is rejected.
* **KL anchor that cannot decay to decorative.** ``budget=ConstantSpec(0.06)``,
  ``coef.start=1.0``, ``coef.min=0.5``, ``up=2.0/down=1.25/band=1.25``. Stock
  royaleimitate reports the noop/card/tile KL split only — a second regulariser,
  ``DemoBCSpec(coef=0.10)`` on the bc_v4 shards, anchors human card usage directly.
* **Per-card monitoring + auto-abort.** Every 25 iters on defend/patient (5 games
  each); a window "collapses" if Fireball<0.5/g or Cannon<1.5/g or Musketeer<2.0/g
  or Hog left-lane share <35%. Two consecutive collapsed windows abort the run.
* **Opponent pool.** ``ANTI_SPAM_FIELD_DECKS`` (Hog Mirror x2, PEKKA x2, Mega
  Knight, Valkyrie/Bowler, LavaLoon, Log Bait); ladder mix (0.50, 0.35, 0.15),
  scripted = defend/push (duplicates are rejected by config validation), pool decode via
  ``factorized_tile_sharp_tau02``.
* **Throughput.** batch 2048 / minibatch 256 / 4 epochs (32 optimizer steps per
  16,384-step iteration vs v3's 6), lr_actor 1.5e-4, adam_eps 1e-6, gae_lambda 0.995.

Launch commands (ONLY after bc_v4_cal passes its gate and the user approves)::

    # smoke gate (~250k steps, then STOP and review metrics):
    .venv/bin/python -m hog26.train_ppo_v4 --minutes 40 --max-steps 250_000 \\
      --workers 8 --games-per-worker 4 --shards-per-worker 2 --device mps --seed 20261211
    # long run (only if the smoke passes every check in artifacts/ppo_v4_plan.md):
    .venv/bin/python -m hog26.train_ppo_v4 --minutes 360 --max-steps 6_000_000 \\
      --workers 8 --games-per-worker 4 --shards-per-worker 2 --device mps --seed 20261211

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

ROOT = Path("artifacts/ppo_v4")
BC_V4_CAL = Path("artifacts/bc_v4/policy_cal")
BC_V4_SHARDS_POINTER = Path("artifacts/bc_v4/shards_v4.txt")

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
    parser.add_argument("--minutes", type=float, default=360.0)
    parser.add_argument("--max-steps", type=int, default=6_000_000)
    parser.add_argument("--steps-per-iter", type=int, default=16_384)
    parser.add_argument("--warmup-iters", type=int, default=6)
    parser.add_argument("--lr-actor", type=float, default=1.5e-4)
    parser.add_argument("--lr-critic", type=float, default=3e-4)
    parser.add_argument("--kl-budget-start", type=float, default=0.06)
    parser.add_argument("--kl-budget-end", type=float, default=0.06,
                        help="equal to start -> ConstantSpec budget (no relaxation)")
    parser.add_argument("--kl-budget-steps", type=int, default=4_000_000)
    parser.add_argument("--kl-coef-start", type=float, default=1.0)
    parser.add_argument("--kl-coef-min", type=float, default=0.5)
    parser.add_argument("--demo-coef", type=float, default=0.10)
    parser.add_argument("--adam-eps", type=float, default=1e-6)
    parser.add_argument("--cosine-decay-steps", type=int, default=6_000_000)
    parser.add_argument("--cosine-min-scale", type=float, default=0.25)
    parser.add_argument("--opponent-mode",
                        default="plugin:hog26.sharp_decode:factorized_tile_sharp_tau02")
    parser.add_argument("--init-bc", default=str(BC_V4_CAL),
                        help="clean bc_v4 artifact to warm-start from (no ppo_v2 checkpoints)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--games-per-worker", type=int, default=4)
    parser.add_argument("--shards-per-worker", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--checkpoint-every", type=int, default=500_000)
    parser.add_argument("--candidate-every", type=int, default=250_000)
    parser.add_argument("--floor-admit-every", type=int, default=500_000)
    parser.add_argument("--monitor-every", type=int, default=MONITOR_EVERY)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--root-dir", default=str(ROOT))
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    # Hard guard: never resume or warm-start from the discarded corner-spam run.
    for value in (args.root_dir, args.init_bc):
        if any(tok in str(value) for tok in FORBIDDEN_PATHS):
            raise SystemExit(f"ppo_v4 refuses to touch the discarded checkpoint: {value}")
    if not Path(args.init_bc).is_dir():
        raise SystemExit(
            f"{args.init_bc} is missing; build+train+calibrate bc_v4 first (bc_v4 8-card gate)"
        )
    if not BC_V4_SHARDS_POINTER.is_file():
        raise SystemExit(
            f"{BC_V4_SHARDS_POINTER} is missing; run hog26.build_bc_v4 first (DemoBC shards)"
        )
    import hashlib

    bc4_shards = Path(BC_V4_SHARDS_POINTER.read_text(encoding="utf-8").strip())
    bc4_manifest = bc4_shards / "manifest.json"
    if not bc4_manifest.is_file():
        raise SystemExit(f"bc_v4 shard manifest missing at {bc4_manifest}")
    demo_sha = hashlib.sha256(bc4_manifest.read_bytes()).hexdigest()

    from royalelearn.extensions import LearningCoordinator, write_environment_record, write_policy_record

    root_dir = Path(args.root_dir)
    run_dir = root_dir / "run"
    if args.device == "mps":
        from .mps_float32_patch import apply

        print(apply(), flush=True)

    if run_dir.exists() and args.rebuild:
        shutil.rmtree(run_dir)
    root_dir.mkdir(parents=True, exist_ok=True)

    init_dir = Path(args.init_bc)   # bc_v4_cal: clean start AND KL reference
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
        kl_threshold_backoff=0.02,  # tighter backoff -> keep the bc_v4 anchor
        kl_budget_start=args.kl_budget_start,
        kl_budget_end=args.kl_budget_end,
        kl_budget_steps=args.kl_budget_steps,
        kl_coef_start=args.kl_coef_start,
        kl_coef_min=args.kl_coef_min,
        kl_coef_up=2.0,
        kl_coef_down=1.25,
        kl_coef_band=1.25,
        kl_coef_max=4.0,
        batch_divisor=8,        # batch 2048 at 16,384 steps/iter
        minibatch_divisor=64,   # minibatch 256
        n_epochs=4,             # 32 optimizer steps/iter (v3: 6)
        adam_eps=float(args.adam_eps),
        ent_coef_value=0.001,
        ent_coef_noop_value=0.01,
        ent_noop_linear_steps=3_000_000,
        gae_lambda=0.995,
        ladder_mix=(0.50, 0.35, 0.15),
        scripted_opponents=("scripted:defend", "scripted:push"),
        gate_champion_games=60,
        gate_anchor_games=40,
        demo_shards_path=str(bc4_shards),
        demo_shards_sha256=demo_sha,
        demo_coef=float(args.demo_coef),
        demo_batch_rows=128,
        demo_seed=int(args.seed),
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
        f"ppo_v4: clean init+KL reference {init_dir}; "
        f"KL coef {args.kl_coef_start}->min {args.kl_coef_min} (up2.0/down1.25/band1.25), "
        f"budget const {args.kl_budget_start}; DemoBC coef {args.demo_coef} on {bc4_shards}; "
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
    consecutive_collapses = 0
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
                entry = monitor_card_usage(
                    ckpt, log_path=usage_log, device=args.device,
                    tag=f"iter_{run.iteration}",
                )
                per = entry["per_card_per_game"]
                hog_top = entry["top_tiles"].get("HogRider", [])
                hog_total = sum(t["n"] for t in hog_top)
                hog_left = sum(t["n"] for t in hog_top if t["xy"][0] <= 8)
                left_share = hog_left / hog_total if hog_total >= 20 else None
                core_collapse = (
                    per["Fireball"] < MIN_FIREBALL
                    or per["Cannon"] < MIN_CANNON
                    or per["Musketeer"] < MIN_MUSKETEER
                    or (left_share is not None and left_share < 0.35)
                )
                consecutive_collapses = consecutive_collapses + 1 if core_collapse else 0
                print(
                    f"  [monitor] core_collapse={core_collapse} "
                    f"consecutive={consecutive_collapses} hog_left_share="
                    f"{left_share if left_share is None else round(left_share, 3)}",
                    flush=True,
                )
                if consecutive_collapses >= 2:
                    stop_reason = "abort_card_collapse"
                    print(
                        "ABORT: 2 consecutive collapsed monitor windows — stopping run "
                        f"(see {usage_log})",
                        flush=True,
                    )
                    break
            if status == "q":
                stop_reason = "quit"
                break

        ckpt_path = run.checkpoint()
    summary = {
        "stage": "ppo_v4",
        "init_dir": str(init_dir),
        "discarded": "ppo_v2_league",
        "kl_coef_start": args.kl_coef_start,
        "kl_coef_min": args.kl_coef_min,
        "kl_budget": args.kl_budget_start,
        "demo_coef": float(args.demo_coef),
        "demo_shards": str(bc4_shards),
        "consecutive_collapses_at_stop": consecutive_collapses,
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
