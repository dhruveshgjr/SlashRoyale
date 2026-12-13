"""Stage 1/2 PPO trainer (``ppo_v1_smoke`` / ``ppo_v2_league``).

Trains Classic 2.6 Hog with Evo Cannon + Evo Skeletons on the default November
card table (``cards-160635007-20261103.2``), using:

1. Calibrated ``bc_v2`` reference (``+4.0`` on ``head.noop.bias`` in
   ``artifacts/ppo_v1_smoke/bc_v2_calibrated/``).
2. Warm-start from either a prior PPO checkpoint (e.g. ``ppo_v1_smoke``
   ``ckpt-721216``) or ``bc_v2_calibrated``, with critic warmup
   (``actor_lr_scale = 0.0`` for the first ``--warmup-iters`` iterations) and
   gentle cosine decay thereafter.
3. Joint forward KL anchor ``ReferenceKL`` whose budget relaxes over the run
   (e.g. ``0.15 -> 0.40`` over 6M env steps) so PPO ``kl`` stays productive.
4. Upgraded mixed opponent pool: 35% mirror, 45% pool (frozen ``bc_v2_cal``,
   frozen ``bc_v2``, and admitted PPO snapshots decoded via sharp-play
   ``plugin:hog26.sharp_decode:sharp_tau025``), and 20% scripted (``defend``,
   ``patient``, ``push``) playing 8 meta archetypes.
5. Runtime-only MPS float32 + ``_StagingRing`` ``torch.mps.Event`` patch
   (``hog26.mps_float32_patch``; site-packages untouched).

Run Stage 2 League from the repository root::

    .venv/bin/python -m hog26.train_ppo --stage league --minutes 120 --viser --rebuild
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path

import msgspec
from royaleimitate.artifacts import (
    ProbeSet,
    artifact_digest,
    probe_log_probs,
    read_actor_artifact,
    write_actor_artifact,
)
from royaleimitate.config import (
    CoefSpec,
    DemoBCSpec,
    DemoShards,
    ImitationSection,
    InitSpec,
    ReferenceKLSpec,
    SnapshotReferenceSpec,
    WarmStartSection,
)
from royalelearn import config as cfg
from royalelearn.api.rollout import EnvSpec
from royalelearn.coordinator import LearningCoordinator
from royalelearn.extensions import (
    ConstantSpec,
    PiecewiseConstantSpec,
    with_sections,
    write_environment_record,
    write_policy_record,
)
from royalelearn.ladder.snapshots import _decode_tensors, weights_sha256
from royalelearn.learner import _bot_files

from .arena import EVO_CARDS_26, FIELD_DECKS, build_ppo_env
from .deck import DECK, make_learner_v2

BC_V2_POLICY = Path("artifacts/bc_v2/policy")
SMOKE_ROOT = Path("artifacts/ppo_v1_smoke")
SMOKE_BEST_CKPT = SMOKE_ROOT / "run/checkpoints/000000721216"
CALIBRATED_DIR = SMOKE_ROOT / "bc_v2_calibrated"
LEAGUE_ROOT = Path("artifacts/ppo_v2_league")


def prepare_calibrated_bc(
    source_dir: Path,
    target_dir: Path,
    *,
    noop_bias_delta: float,
    device: str,
    rebuild: bool = False,
) -> Path:
    """Create a calibrated copy of ``bc_v2`` with ``head.noop.bias += noop_bias_delta``."""
    if target_dir.exists() and (target_dir / "actor.safetensors").is_file() and not rebuild:
        meta_path = target_dir / "calibration.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if abs(float(meta.get("noop_bias_delta", 0.0)) - noop_bias_delta) < 1e-6:
                return target_dir
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    artifact = read_actor_artifact(source_dir)
    assert artifact.probe is not None, f"{source_dir} is missing probe.safetensors"

    record_file, _weights = _bot_files(source_dir)
    record = msgspec.json.decode(record_file.read_bytes())
    spec = msgspec.convert(record["env_spec"], EnvSpec)
    net = msgspec.convert(record["net"], cfg.NetConfig)

    learner = make_learner_v2(device=device)
    with tempfile.TemporaryDirectory() as scratch:
        tmp_run = LearningCoordinator(
            learner.config,
            device=learner.device,
            resume=None,
            run_dir=Path(scratch) / "run",
            printer=lambda _line: None,
            install_signal_handler=False,
        )
        with tmp_run:
            codec = tmp_run.row_codec()
            actor = tmp_run.model.actor
            state = {k: v.clone() for k, v in artifact.state.items()}
            if noop_bias_delta != 0.0:
                bias_key = "head.noop.bias"
                if bias_key not in state:
                    raise KeyError(f"Expected {bias_key!r} in {source_dir} state dict")
                state[bias_key] = state[bias_key] + float(noop_bias_delta)
            actor.load_state_dict(state)
            actor.eval()
            log_probs, _mask = probe_log_probs(actor, codec, artifact.probe.rows)
            state_to_save = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}

    new_spec = msgspec.structs.replace(
        artifact.spec,
        meta={
            **artifact.spec.meta,
            "noop_bias_delta": float(noop_bias_delta),
            "calibrated_from": str(source_dir),
        },
    )
    write_actor_artifact(
        target_dir,
        state_to_save,
        new_spec,
        probe=ProbeSet(rows=artifact.probe.rows, log_probs=log_probs),
    )
    write_policy_record(target_dir, spec, net)
    shutil.copy2(source_dir / "environment.json", target_dir / "environment.json")
    (target_dir / "calibration.json").write_text(
        json.dumps(
            {
                "source": str(source_dir),
                "noop_bias_delta": float(noop_bias_delta),
                "artifact_digest": artifact_digest(target_dir),
                "weights_sha256": weights_sha256(target_dir),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return target_dir


def prepare_init_from_checkpoint(
    ckpt_dir: Path,
    probe_source_dir: Path,
    target_dir: Path,
    *,
    device: str,
    rebuild: bool = False,
) -> Path:
    """Export a PPO checkpoint's actor as a self-tested ``royaleimitate`` init artifact."""
    if target_dir.exists() and (target_dir / "actor.safetensors").is_file() and not rebuild:
        return target_dir
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    probe_art = read_actor_artifact(probe_source_dir)
    assert probe_art.probe is not None

    record_file, weights_file = _bot_files(ckpt_dir)
    record = msgspec.json.decode(record_file.read_bytes())
    spec = msgspec.convert(record["env_spec"], EnvSpec)
    net = msgspec.convert(record["net"], cfg.NetConfig)

    raw_state = _decode_tensors(weights_file.read_bytes(), "cpu")
    if raw_state and all(name.startswith("actor.") for name in raw_state):
        raw_state = {name.removeprefix("actor."): val for name, val in raw_state.items()}

    learner = make_learner_v2(device=device)
    with tempfile.TemporaryDirectory() as scratch:
        tmp_run = LearningCoordinator(
            learner.config,
            device=learner.device,
            resume=None,
            run_dir=Path(scratch) / "run",
            printer=lambda _line: None,
            install_signal_handler=False,
        )
        with tmp_run:
            codec = tmp_run.row_codec()
            actor = tmp_run.model.actor
            actor.load_state_dict(raw_state)
            actor.eval()
            log_probs, _mask = probe_log_probs(actor, codec, probe_art.probe.rows)
            state_to_save = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}

    new_spec = msgspec.structs.replace(
        probe_art.spec,
        meta={**probe_art.spec.meta, "exported_from_checkpoint": str(ckpt_dir)},
    )
    write_actor_artifact(
        target_dir,
        state_to_save,
        new_spec,
        probe=ProbeSet(rows=probe_art.probe.rows, log_probs=log_probs),
    )
    write_policy_record(target_dir, spec, net)
    shutil.copy2(probe_source_dir / "environment.json", target_dir / "environment.json")
    return target_dir


def build_cosine_actor_schedule(
    warmup_steps: int,
    decay_end_steps: int,
    *,
    min_scale: float = 0.25,
    n_points: int = 12,
) -> PiecewiseConstantSpec | None:
    """Zero during critic warmup, then cosine-stepped from 1.0 down to ``min_scale``."""
    if warmup_steps <= 0 and min_scale >= 1.0:
        return None
    points: list[tuple[int, float]] = []
    if warmup_steps > 0:
        points.append((0, 0.0))
    span = max(1, decay_end_steps - warmup_steps)
    for i in range(n_points + 1):
        step = warmup_steps + (span * i) // n_points
        frac = i / n_points
        scale = min_scale + (1.0 - min_scale) * 0.5 * (1.0 + math.cos(math.pi * frac))
        if not points or step > points[-1][0]:
            points.append((step, round(scale, 4)))
        elif i == 0 and points[-1][0] == step:
            points[-1] = (step, round(scale, 4))
    return PiecewiseConstantSpec(points)


def build_run_config(
    *,
    run_dir: Path,
    init_dir: Path,
    calib_dir: Path,
    bc_dir: Path,
    device: str,
    workers: int,
    games_per_worker: int,
    shards_per_worker: int,
    steps_per_iter: int,
    warmup_iters: int,
    lr_actor: float,
    lr_critic: float,
    kl_threshold_backoff: float,
    kl_budget_start: float,
    kl_budget_end: float,
    kl_budget_steps: int,
    kl_coef_start: float,
    kl_coef_min: float,
    kl_coef_up: float = 1.5,
    kl_coef_down: float = 1.5,
    kl_coef_band: float = 1.5,
    kl_coef_max: float = 4.0,
    batch_divisor: int = 2,
    minibatch_divisor: int = 16,
    n_epochs: int = 3,
    adam_eps: float = 1e-5,
    ent_coef_value: float = 0.003,
    ent_coef_noop_value: float = 0.003,
    ent_noop_linear_steps: int = 0,
    gae_lambda: float = 0.99,
    ladder_mix: tuple[float, float, float] = (0.35, 0.45, 0.20),
    scripted_opponents: tuple[str, ...] = ("scripted:defend", "scripted:patient", "scripted:push"),
    gate_champion_games: int = 100,
    gate_anchor_games: int = 40,
    demo_shards_path: str = "",
    demo_shards_sha256: str = "",
    demo_coef: float = 0.10,
    demo_batch_rows: int = 128,
    demo_seed: int = 0,
    cosine_decay_steps: int,
    cosine_min_scale: float,
    opponent_mode: str,
    candidate_every: int,
    floor_admit_every: int,
    seed: int,
    checkpoint_every: int,
    viser: bool,
) -> tuple[cfg.RunConfig, dict]:
    """Assemble the RoyaleLearn + RoyaleImitate RunConfig."""
    env = build_ppo_env()
    try:
        env_config = msgspec.json.decode(msgspec.json.encode(env.config()))
        decision_ms = int(env_config.get("decision_ms", 500))
    finally:
        env.close()

    env_spec = msgspec.structs.replace(cfg.default_env_spec(), decision_ms=decision_ms)

    init_digest = artifact_digest(init_dir)
    calib_digest = artifact_digest(calib_dir)

    n_battles = int(workers) * int(games_per_worker)
    mirror_battles = round(0.35 * n_battles)
    learner_rows_per_cycle = n_battles + mirror_battles
    cycles_per_iter = math.ceil(int(steps_per_iter) / max(1, learner_rows_per_cycle))
    env_steps_per_iter = cycles_per_iter * n_battles
    warmup_steps = max(0, int(warmup_iters)) * env_steps_per_iter

    actor_schedule = build_cosine_actor_schedule(
        warmup_steps,
        max(warmup_steps + env_steps_per_iter, int(cosine_decay_steps)),
        min_scale=cosine_min_scale,
    )

    sinks = [cfg.SinkSpec("jsonl"), cfg.SinkSpec("console", options={"brief": True})]
    if viser:
        sinks.append(cfg.SinkSpec("viser"))

    seed_snaps = (
        cfg.SeedSnapshot(
            name="bc_v2",
            path=str(bc_dir),
            sha256=weights_sha256(bc_dir),
            weight=0.5,
        ),
        cfg.SeedSnapshot(
            name="bc_v2_cal",
            path=str(calib_dir),
            sha256=weights_sha256(calib_dir),
            weight=1.0,
        ),
    )

    kl_budget_spec = (
        cfg.LinearSpec(float(kl_budget_start), float(kl_budget_end), int(kl_budget_steps))
        if kl_budget_end != kl_budget_start and kl_budget_steps > 0
        else ConstantSpec(float(kl_budget_start))
    )

    base = cfg.RunConfig(
        run_name=run_dir.name,
        runs_dir=str(run_dir.parent),
        master_seed=int(seed),
        profile="laptop",
        env=env_spec,
        extra_component_modules=["hog26."],
        obs=cfg.ObsConfig(frame_stack=1),
        rollout=cfg.RolloutConfig(
            source="process",
            workers=int(workers),
            games_per_worker=int(games_per_worker),
            shards_per_worker=int(shards_per_worker),
            launch_delay_s=0.1,
            eval_workers=1,
            eval_games_per_worker=10,
        ),
        net=cfg.NetConfig(
            channels=32,
            blocks=2,
            norm_groups=4,
            card_embed=32,
            value_hidden=64,
            separate_trunks=False,
            autocast_dtype="float32",
            device=device,
        ),
        advantage=cfg.AdvantageConfig(gae_lambda=float(gae_lambda)),
        ppo=cfg.PPOConfig(
            timesteps_per_iteration=int(steps_per_iter),
            batch_size=max(2, int(steps_per_iter) // int(batch_divisor)),
            minibatch_size=max(1, int(steps_per_iter) // int(minibatch_divisor)),
            n_epochs=int(n_epochs),
            lr_actor=float(lr_actor),
            lr_critic=float(lr_critic),
            clip_range=0.2,
            adam_eps=float(adam_eps),
            ent_coef=ConstantSpec(float(ent_coef_value)),
            ent_coef_noop=(
                cfg.LinearSpec(float(ent_coef_noop_value), 0.0, int(ent_noop_linear_steps))
                if int(ent_noop_linear_steps) > 0
                else ConstantSpec(float(ent_coef_noop_value))
            ),
            lr_backoff=cfg.LrBackoffConfig(
                kl_threshold=float(kl_threshold_backoff), patience=3, factor=0.5, lr_min=2e-5
            ),
        ),
        ladder=cfg.LadderConfig(
            mix=tuple(float(x) for x in ladder_mix),
            max_resident_opponents=3,
            pfsp_weighting="hard",
            pfsp_uniform_floor=0.25,
            opponent_mode=opponent_mode,
            candidate_every_env_steps=int(candidate_every),
            floor_admit_every_env_steps=int(floor_admit_every),
            admit_refused=True,
            scripted_opponents=tuple(scripted_opponents),
            seed_snapshots=seed_snaps,
            seat_decks=cfg.SeatDecks(
                deck=DECK,
                field=FIELD_DECKS,
                cls="hog26.arena.EvoDeckCurriculumStateMutator",
                kwargs={"evolved": list(EVO_CARDS_26)},
            ),
            gate=cfg.GateConfig(
                champion_games=int(gate_champion_games),
                anchor_games=int(gate_anchor_games),
                stratified_snapshots=4,
                stratified_games=20,
            ),
            eval_seed_count=100,
        ),
        checkpoint=cfg.CheckpointConfig(every_env_steps=int(checkpoint_every), keep=12),
        metrics=cfg.MetricsConfig(sinks=sinks),
        determinism=cfg.DeterminismConfig(tier="throughput", torch_threads=8),
    )

    warm_start = WarmStartSection(
        init=InitSpec(path=str(init_dir), sha256=init_digest, self_test_atol=1e-4),
        actor_lr_scale=actor_schedule,
    )
    imitation = ImitationSection(
        references={
            "bc_ref": SnapshotReferenceSpec(
                path=str(calib_dir), sha256=calib_digest, self_test_atol=1e-4
            )
        },
        regularisers=[
            ReferenceKLSpec(
                name="bc_kl",
                reference="bc_ref",
                factor="joint",
                budget=kl_budget_spec,
                coef=CoefSpec(
                    start=float(kl_coef_start),
                    max=float(kl_coef_max),
                    min=ConstantSpec(float(kl_coef_min)),
                    up=float(kl_coef_up),
                    down=float(kl_coef_down),
                    band=float(kl_coef_band),
                ),
            )
        ]
        + (
            [
                DemoBCSpec(
                    name="demo_bc",
                    shards=[
                        DemoShards(path=str(demo_shards_path), sha256=str(demo_shards_sha256))
                    ],
                    coef=ConstantSpec(float(demo_coef)),
                    batch_rows=int(demo_batch_rows),
                    seed=int(demo_seed),
                )
            ]
            if demo_shards_path and demo_shards_sha256
            else []
        ),
    )
    full = cfg.validate(with_sections(base, warm_start=warm_start, imitation=imitation))
    return full, env_config


def _fmt(val: object, spec: str = ".4f") -> str:
    if isinstance(val, (int, float)) and math.isfinite(float(val)):
        return format(float(val), spec)
    return "n/a"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "league"), default="league")
    parser.add_argument("--minutes", type=float, default=120.0)
    parser.add_argument("--max-steps", type=int, default=12_000_000)
    parser.add_argument("--steps-per-iter", type=int, default=16_384)
    parser.add_argument("--warmup-iters", type=int, default=10)
    parser.add_argument("--lr-actor", type=float, default=1.2e-4)
    parser.add_argument("--lr-critic", type=float, default=3e-4)
    parser.add_argument("--noop-bias-delta", type=float, default=4.0)
    parser.add_argument("--kl-budget-start", type=float, default=0.15)
    parser.add_argument("--kl-budget-end", type=float, default=0.40)
    parser.add_argument("--kl-budget-steps", type=int, default=6_000_000)
    parser.add_argument("--kl-coef-start", type=float, default=0.4)
    parser.add_argument("--kl-coef-min", type=float, default=0.01)
    parser.add_argument("--cosine-decay-steps", type=int, default=9_500_000)
    parser.add_argument("--cosine-min-scale", type=float, default=0.25)
    parser.add_argument("--opponent-mode", default="plugin:hog26.sharp_decode:sharp_tau025")
    parser.add_argument("--init-checkpoint", default=str(SMOKE_BEST_CKPT))
    parser.add_argument("--init-bc", action="store_true", help="warm-start from bc_v2_calibrated")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--games-per-worker", type=int, default=4)
    parser.add_argument("--shards-per-worker", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--checkpoint-every", type=int, default=1_000_000)
    parser.add_argument("--candidate-every", type=int, default=500_000)
    parser.add_argument("--floor-admit-every", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--root-dir", default="")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--resume", action="store_true", help="resume from latest checkpoint in run_dir")
    parser.add_argument("--viser", action="store_true", help="enable ROYALEVISER=1 live stream")
    args = parser.parse_args()

    if args.stage == "smoke":
        root_dir = Path(args.root_dir) if args.root_dir else SMOKE_ROOT
        args.lr_actor = 5e-5
        args.kl_budget_end = args.kl_budget_start
        args.cosine_min_scale = 1.0
        args.opponent_mode = "stochastic"
        args.init_bc = True
    else:
        root_dir = Path(args.root_dir) if args.root_dir else LEAGUE_ROOT

    run_dir = root_dir / "run"

    if args.device == "mps":
        from .mps_float32_patch import apply

        print(apply(), flush=True)

    if args.viser:
        os.environ.setdefault("ROYALEVISER", "127.0.0.1:9870")
        print(
            "RoyaleViser live stream enabled. Attach in another terminal with:\n"
            "  .venv/bin/royaleviser --stream 127.0.0.1:9870 --learning 127.0.0.1:9871",
            flush=True,
        )

    if run_dir.exists() and args.rebuild:
        shutil.rmtree(run_dir)
    root_dir.mkdir(parents=True, exist_ok=True)
    run_dir.parent.mkdir(parents=True, exist_ok=True)

    calib_dir = prepare_calibrated_bc(
        BC_V2_POLICY,
        CALIBRATED_DIR,
        noop_bias_delta=args.noop_bias_delta,
        device=args.device,
        rebuild=False,
    )
    print(f"calibrated bc_v2 reference: {calib_dir} (+{args.noop_bias_delta:.1f} noop bias)", flush=True)

    if args.init_bc:
        init_dir = calib_dir
    else:
        ckpt = Path(args.init_checkpoint)
        init_dir = prepare_init_from_checkpoint(
            ckpt,
            calib_dir,
            root_dir / "init_actor",
            device=args.device,
            rebuild=args.rebuild,
        )
    print(f"warm-start init actor: {init_dir}", flush=True)

    config, env_config = build_run_config(
        run_dir=run_dir,
        init_dir=init_dir,
        calib_dir=calib_dir,
        bc_dir=BC_V2_POLICY,
        device=args.device,
        workers=args.workers,
        games_per_worker=args.games_per_worker,
        shards_per_worker=args.shards_per_worker,
        steps_per_iter=args.steps_per_iter,
        warmup_iters=args.warmup_iters,
        lr_actor=args.lr_actor,
        lr_critic=args.lr_critic,
        kl_threshold_backoff=0.03,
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
        viser=True,
    )

    max_seconds = float(args.minutes) * 60.0
    metrics_file = run_dir / "metrics.jsonl"
    seen_lines = (
        len(metrics_file.read_text(encoding="utf-8").splitlines())
        if args.resume and metrics_file.is_file()
        else 0
    )
    stop_reason = "completed"
    neg_ev_streak = 0

    resume_ckpt = None
    if args.resume:
        from royalelearn.checkpoint import DirCheckpointStore

        resume_ckpt = DirCheckpointStore(run_dir).latest()
        if resume_ckpt is None:
            raise SystemExit(f"--resume requested but no checkpoint found under {run_dir}")
        print(f"resuming from checkpoint: {resume_ckpt}", flush=True)

    started = time.monotonic()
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
            elapsed = time.monotonic() - started
            if elapsed >= max_seconds:
                stop_reason = f"wall_clock_{args.minutes:.1f}m"
                break

            status = run.iterate()

            if args.device == "mps" and run.iteration % 20 == 0:
                import torch

                torch.mps.synchronize()
                torch.mps.empty_cache()

            if metrics_file.is_file():
                lines = metrics_file.read_text(encoding="utf-8").splitlines()
                for line in lines[seen_lines:]:
                    row = json.loads(line)
                    it = row.get("run/iteration", 0)
                    steps = row.get("run/cumulative_env_steps", 0)
                    sps = row.get("throughput/overall_steps_per_second")
                    pl = row.get("ppo/policy_loss")
                    vl = row.get("ppo/value_loss")
                    ev = row.get("ppo/explained_variance")
                    ent = row.get("ppo/entropy")
                    kl = row.get("ppo/kl")
                    clip = row.get("ppo/clip_fraction")
                    leak = row.get("env/elixir_leak_frac")
                    cards = row.get("policy/cards_per_match")
                    frozen = row.get("ppo/actor_frozen", 0.0)
                    ref_kl = row.get("imitation/bc_kl/kl")
                    pool_sz = row.get("ladder/pool_size")
                    gate_wr = row.get("ladder/gate_observed_rate")
                    lr_act = row.get("run/lr_actor")
                    print(
                        f"iter {int(it):3d} steps {int(steps):9,d} "
                        f"sps={_fmt(sps, '.0f')} frozen={int(bool(frozen))} "
                        f"lr={_fmt(lr_act, '.1e')} pl={_fmt(pl, '.4f')} vl={_fmt(vl, '.4f')} "
                        f"ev={_fmt(ev, '.3f')} ent={_fmt(ent, '.3f')} kl={_fmt(kl, '.5f')} "
                        f"clip={_fmt(clip, '.3f')} refKL={_fmt(ref_kl, '.3f')} "
                        f"leak={_fmt(leak, '.3f')} cards={_fmt(cards, '.1f')} "
                        f"pool={_fmt(pool_sz, '.0f')} gateWR={_fmt(gate_wr, '.2f')}",
                        flush=True,
                    )
                    for k, v in (
                        ("policy_loss", pl),
                        ("value_loss", vl),
                        ("kl", kl),
                        ("entropy", ent),
                    ):
                        if isinstance(v, float) and not math.isfinite(v):
                            stop_reason = f"nonfinite_{k}"
                            break
                    if stop_reason != "completed":
                        break
                    if not bool(frozen):
                        if isinstance(kl, float) and kl > 0.05:
                            stop_reason = f"kl_spike_{kl:.4f}"
                            break
                        if isinstance(ev, float) and ev < -0.5:
                            neg_ev_streak += 1
                            if neg_ev_streak >= 4:
                                stop_reason = f"ev_collapse_{ev:.3f}"
                                break
                        else:
                            neg_ev_streak = 0
                seen_lines = len(lines)

            if stop_reason != "completed" or status == "q":
                break

        ckpt_path = run.checkpoint()
        wall = time.monotonic() - started
        summary = {
            "stage": args.stage,
            "stop_reason": stop_reason,
            "wall_seconds": round(wall, 1),
            "cumulative_env_steps": int(run.cumulative_timesteps),
            "final_checkpoint": str(ckpt_path),
            "run_dir": str(run_dir),
            "init_dir": str(init_dir),
            "device": args.device,
            "noop_bias_delta": float(args.noop_bias_delta),
            "warmup_iters": int(args.warmup_iters),
            "lr_actor": float(args.lr_actor),
            "lr_critic": float(args.lr_critic),
            "kl_budget_start": float(args.kl_budget_start),
            "kl_budget_end": float(args.kl_budget_end),
            "opponent_mode": args.opponent_mode,
        }
        (root_dir / "train_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nfinished ({stop_reason}) in {wall:.1f}s -> {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
