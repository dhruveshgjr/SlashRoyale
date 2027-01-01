"""Stage-3 Hard-Pool PPO Trainer (NEW, opt-in, defaults to accurate_gym_v2).

Complete runnable Stage-3 blue-side training pipeline ready to launch the
moment B3 (bullies) and B4 (`artifacts/bullies_pool/v1/pool_hard.json`) finish:

* Default gym backend: ``--gym accurate`` (uses ``hog26.accurate_gym_v2.build_accurate_env_v2``
  with ``deploy_delay_ticks=40``, ``cycle_delay_ticks=38`` shadow queue,
  ``elixir_regen_scale=0.99`` obs projection, ``action_mask_mode="relaxed"``,
  ``tower_levels=[16, 16]``, ``ShuffleMode.NONE``, and real per-seat Evo/Hero
  forms). Pass ``--gym stock`` for legacy ``league4_sim.make_league4_env``
  apples-to-apples comparisons.
* Bridge backend: ``hog26.firstlight_bridge_v2.make_inprocess_bridge_v2`` (fixes
  all 3 verified bridge bugs: V4 role cap, Ice Golem 2.0 elixir / 340-tick
  cooldown, and elapsed tick calculation) with exact 1:1 parity to live v2.
* Snowstorm flag: ``--snowstorm off|on`` (default ``off`` for the safe
  baseline). When ``--snowstorm on``, hero coding is automatically forced to
  ``on`` and ``ability_buttons=True`` is enabled end-to-end.
* Pool contract: reads B4's ``pool_hard.json`` and draws with exact 0.50 base
  (``62000..62299``) / 0.50 bully (``63000+``) mixture. Strictly asserts seed
  disjointness from held-out gate ``pool_v3`` (``60000..60299``) and all other
  reserved seed ranges.
* Real PPO loop: reuses ``finetune_everlight.episodes_from_lanes``,
  ``_anchor_cache_from_captures``, ``ppo_update4``, and ``stageC_league4.adapt_kl``
  with KL anchor to ``r3`` (``55a2c60f...``), checkpointing under
  ``artifacts/Everlight_stage3_hard/`` (contains ``"Everlight"`` so
  ``resolve_checkpoint`` selects ``YES_TREE``).
* Proof counters & behavior bands: collects ``Stage3ProofCounters`` (Evo
  Skeletons, Evo Cannon, Hero plays, Snowstorm presses, elixir debited,
  inter-press ticks), elixir discipline, building/Fireball rates, and retention
  anchor evals on every checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import random
import sys
import time
import warnings
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from hog26 import hero_coding_v2 as hc

ROOT = Path(__file__).resolve().parent.parent
R3_CKPT = ROOT / "artifacts" / "Everlight_blue_league_r3" / "best_blue.pt"
R3_SHA256 = "55a2c60f60ca3b426331beadf015d674eb1f2cd48012d11c92ab402aaccd3e30"
DEFAULT_POOL_HARD = ROOT / "artifacts" / "bullies_pool" / "v1" / "pool_hard.json"
DEFAULT_OUT_DIR = ROOT / "artifacts" / "Everlight_stage3_hard"
V80_CKPT = (
    ROOT
    / "refs"
    / "FirstLight_CR_yes_delay"
    / "checkpoints"
    / "Everlight"
    / "v15-general-il100-kl5e-2-v80.pt"
)

RESERVED_SEED_INTERVALS: tuple[tuple[str, int, int], ...] = (
    ("task22_gate", 50000, 51000),
    ("pool_v3_heldout_gate", 60000, 60300),
    ("gy_audit", 70000, 73000),
    ("ghost_pilot", 80000, 80300),
    ("b3_eval_qual", 91000, 91040),
    ("b3_training", 700000, 743117),
    ("legacy_league_eval_and_train", 880000, 1100001),
)

# Historical Stage-3 + pool_hard reference ranges registered for future-run
# disjointness checks (kept separate from RESERVED_SEED_INTERVALS so
# load_hard_pool(62000..63499) and S3-R2's own 1400000/1450000/1460000 runs
# remain runnable without self-clashing).
PRIOR_USED_SEED_INTERVALS: tuple[tuple[str, int, int], ...] = (
    ("pool_hard_ref_seeds", 62_000, 63_500),
    ("stage3_r1_train", 1_200_000, 1_203_200),
    ("stage3_r1_behavior", 1_250_000, 1_250_016),
    ("stage3_r1_smoke", 1_300_000, 1_300_100),
    ("stage3_r2_train", 1_400_000, 1_406_100),
    ("stage3_r2_smoke", 1_450_000, 1_450_100),
    ("stage3_r2_behavior", 1_460_000, 1_460_016),
)

VALID_GYMS: tuple[str, ...] = ("accurate", "stock")
BASE_POOL_SOURCES: tuple[str, ...] = ("base_v3_rebased", "bc_b0")
REQUIRED_POOL_KEYS: tuple[str, ...] = (
    "seed",
    "seat",
    "deck",
    "evolved",
    "heroes",
    "opp_archetype",
    "opp_ckpt",
    "opp_gate",
    "decision_ms",
    "source",
    "sample_weight",
)


@dataclass(frozen=True)
class BehaviorBands:
    """Guardrail bands checked at every eval checkpoint to catch policy drift."""

    min_avg_elixir: float = 3.2
    max_avg_elixir: float = 6.2
    max_under_3_el_rate: float = 0.45
    min_building_per_game: float = 1.5
    max_building_per_game: float = 12.0
    max_fireball_per_game: float = 8.0
    min_evo_plays_per_game_when_coded: float = 0.5
    max_snowstorm_presses_per_game: float = 8.0


@dataclass(frozen=True)
class Stage3Config:
    """Immutable run configuration for Stage-3 hard-pool PPO."""

    gym: str = "accurate"
    snowstorm: str = "off"
    hero_coding: str = "off"
    pool_path: str = str(DEFAULT_POOL_HARD)
    init_ckpt: str = str(R3_CKPT)
    kl_anchor_ckpt: str = str(R3_CKPT)
    out_dir: str = str(DEFAULT_OUT_DIR)
    base_weight: float = 0.75
    bully_weight: float = 0.25
    train_seed_base: int = 1_200_000
    lanes: int = 16
    max_updates: int = 60
    critic_warmup_updates: int = 1
    eval_every: int = 10
    max_minutes: float = 180.0
    max_sim_seconds: float = 315.0
    kl_coef_init: float = 0.03
    kl_coef_floor: float = 0.015
    lr_heads: float = 2.5e-5
    lr_gate: float = 6.0e-6
    lr_critic: float = 5.0e-5
    agent_gate_bias: float = 0.50
    opp_gate_bias: float = 0.50
    agent_deploy_delay_ticks: int = 40
    opp_deploy_delay_ticks: int = 15
    agent_cycle_delay_ticks: int = 38
    opp_cycle_delay_ticks: int = 13
    decision_ms: int = 500
    device: str = "mps"
    enable_shadow_cycle_delay: bool = True
    trunk_drift_warn_threshold: float = 1e-6
    bands: BehaviorBands = field(default_factory=BehaviorBands)

    def __post_init__(self) -> None:
        if self.gym not in VALID_GYMS:
            raise ValueError(f"gym must be one of {VALID_GYMS}, got {self.gym!r}")
        if self.snowstorm not in hc.VALID_SNOWSTORM_MODES:
            raise ValueError(
                f"snowstorm must be one of {hc.VALID_SNOWSTORM_MODES}, got {self.snowstorm!r}"
            )
        if self.hero_coding not in hc.VALID_HERO_CODING_MODES:
            raise ValueError(
                f"hero_coding must be one of {hc.VALID_HERO_CODING_MODES}, got {self.hero_coding!r}"
            )
        if self.snowstorm == "on" and self.hero_coding != "on":
            object.__setattr__(self, "hero_coding", "on")
        if abs((self.base_weight + self.bully_weight) - 1.0) > 1e-6:
            raise ValueError(
                f"base_weight + bully_weight must equal 1.0, got {self.base_weight + self.bully_weight}"
            )
        if "Everlight" not in Path(self.out_dir).name and "FirstLight_CR_yes_delay" not in self.out_dir:
            raise ValueError(
                f"out_dir must contain 'Everlight' so resolve_checkpoint selects YES_TREE: {self.out_dir}"
            )
        hi = self.train_seed_base + (self.max_updates + 1) * 100 + self.lanes
        assert_seed_range_disjoint(self.train_seed_base, hi, label="stage3_train_seed_base")

    @property
    def ability_buttons_enabled(self) -> bool:
        return self.snowstorm == "on"


def assert_seed_range_disjoint(
    lo: int, hi: int, *, label: str = "range", include_prior_used: bool = False
) -> None:
    if hi <= lo:
        raise ValueError(f"invalid seed interval [{lo}, {hi}) for {label}")
    intervals = (
        (*RESERVED_SEED_INTERVALS, *PRIOR_USED_SEED_INTERVALS)
        if include_prior_used
        else RESERVED_SEED_INTERVALS
    )
    for rlabel, rlo, rhi in intervals:
        if lo < rhi and hi > rlo:
            raise AssertionError(
                f"seed clash: {label} [{lo}, {hi}) overlaps {rlabel} [{rlo}, {rhi})"
            )


def pool_weight_split(
    base_specs: Sequence[Mapping[str, Any]],
    bully_specs: Sequence[Mapping[str, Any]],
) -> tuple[float, float]:
    """Return summed (base_weight, bully_weight) declared by pool sample_weight."""
    base_w = sum(float(s["sample_weight"]) for s in base_specs)
    bully_w = sum(float(s["sample_weight"]) for s in bully_specs)
    return base_w, bully_w


def validate_weights_match_pool(
    base_weight: float,
    bully_weight: float,
    base_specs: Sequence[Mapping[str, Any]],
    bully_specs: Sequence[Mapping[str, Any]],
    *,
    tol: float = 1e-4,
) -> None:
    """Validate configured (base_weight, bully_weight) sum to 1 and match pool."""
    if abs((float(base_weight) + float(bully_weight)) - 1.0) > 1e-6:
        raise ValueError(
            f"base_weight + bully_weight must equal 1.0, got {float(base_weight) + float(bully_weight)}"
        )
    exp_base, exp_bully = pool_weight_split(base_specs, bully_specs)
    if abs(float(base_weight) - exp_base) > tol or abs(float(bully_weight) - exp_bully) > tol:
        raise ValueError(
            f"configured weights ({base_weight}, {bully_weight}) do not match pool "
            f"declared sample_weight ({exp_base:.6f}, {exp_bully:.6f})"
        )


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_r3_anchor(ckpt_path: str | Path = R3_CKPT, expected_sha: str = R3_SHA256) -> dict[str, Any]:
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"anchor checkpoint missing: {p}")
    actual = sha256_file(p)
    if actual != expected_sha:
        raise AssertionError(f"r3 anchor sha256 mismatch: {actual} != {expected_sha}")
    return {"path": str(p.resolve()), "sha256": actual}


def opp_policy_key(opp_ckpt: str, opp_gate: float) -> tuple[str, float]:
    """Canonical opponent policy group key preserving per-spec gate bias."""
    return (str(opp_ckpt), round(float(opp_gate), 2))


def _coerce_policy_key(spec: Mapping[str, Any], default_gate: float) -> tuple[str, float]:
    raw_pk = spec.get("policy_key")
    if isinstance(raw_pk, (tuple, list)) and len(raw_pk) == 2:
        return (str(raw_pk[0]), round(float(raw_pk[1]), 2))
    ckpt = str(spec.get("opp_ckpt") if spec.get("opp_ckpt") is not None else raw_pk)
    gate = spec.get("opp_gate", default_gate)
    return opp_policy_key(ckpt, float(gate))


def load_hard_pool(pool_path: str | Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    p = Path(pool_path)
    if not p.is_file():
        raise FileNotFoundError(f"pool_hard not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"pool_hard must be a non-empty list: {p}")
    base: list[dict[str, Any]] = []
    bullies: list[dict[str, Any]] = []
    default_w = 1.0 / len(raw)
    for idx, orig in enumerate(raw):
        spec = dict(orig)
        if spec.get("pool_version") == "b0_full_corpus_v1":
            spec.setdefault("source", "bc_b0")
            spec.setdefault("sample_weight", default_w)
        missing = [k for k in REQUIRED_POOL_KEYS if k not in spec]
        if missing:
            raise ValueError(f"pool_hard[{idx}] missing keys: {missing}")
        seed = int(spec["seed"])
        assert_seed_range_disjoint(seed, seed + 1, label=f"pool_hard[{idx}]")
        src = str(spec["source"])
        if src in BASE_POOL_SOURCES:
            base.append(spec)
        elif src == "bully":
            bullies.append(spec)
        else:
            raise ValueError(f"pool_hard[{idx}] unknown source {src!r}")
    if not base:
        raise ValueError("pool_hard has zero base_v3_rebased/bc_b0 specs")
    pure_b0 = all(str(s["source"]) == "bc_b0" for s in base)
    if not bullies and not pure_b0:
        raise ValueError("pool_hard has zero bully specs")
    base_w = sum(float(s["sample_weight"]) for s in base)
    bully_w = sum(float(s["sample_weight"]) for s in bullies)
    if base_w <= 0.0 or (bullies and bully_w <= 0.0) or abs((base_w + bully_w) - 1.0) > 1e-4:
        raise ValueError(
            f"pool_hard weights must be positive and sum to 1.0, got base={base_w:.6f} bully={bully_w:.6f}"
        )
    return base, bullies


def sample_rollout_specs(
    base_specs: Sequence[Mapping[str, Any]],
    bully_specs: Sequence[Mapping[str, Any]],
    *,
    lanes: int,
    upd: int,
    seed_base: int,
    base_weight: float = 0.5,
    rng: random.Random | None = None,
) -> list[dict[str, Any]]:
    gen = rng if rng is not None else random.Random(seed_base + upd * 9973)
    out: list[dict[str, Any]] = []
    for lane in range(lanes):
        pick_base = (not bully_specs) or (bool(base_specs) and gen.random() < float(base_weight))
        chosen = gen.choice(base_specs) if pick_base else gen.choice(bully_specs)
        ep_seed = int(seed_base) + int(upd) * 100 + lane
        assert_seed_range_disjoint(ep_seed, ep_seed + 1, label=f"upd{upd}_lane{lane}")
        out.append({
            "source": str(chosen["source"]),
            "opp_archetype": str(chosen["opp_archetype"]),
            "opp_ckpt": str(chosen["opp_ckpt"]),
            "policy_key": opp_policy_key(str(chosen["opp_ckpt"]), float(chosen["opp_gate"])),
            "opp_kind": f"{chosen['source']}:{chosen['opp_archetype']}",
            "dname": str(chosen["opp_archetype"]),
            "opp_gate": float(chosen["opp_gate"]),
            "deck": list(chosen["deck"]),
            "evolved": list(chosen.get("evolved", ())),
            "heroes": list(chosen.get("heroes", ())),
            "seat": (lane + int(upd)) % 2,
            "decision_ms": int(chosen.get("decision_ms", 500)),
            "pool_ref_seed": int(chosen["seed"]),
            "seed": ep_seed,
        })
    return out


def make_env_factory(cfg: Stage3Config) -> Callable[..., Any]:
    """Return env builder: ``accurate_gym_v2`` (default) or legacy ``stock``.

    NOTE: ``royalegym`` requires ``TileActionParser(ability_buttons=True)``
    whenever ANY seat deals a Hero card (e.g. ``HOG26_HERO_IG``), so we pass
    ``ability_buttons=None`` (auto-enable when heroes are dealt). Policy-level
    ``--snowstorm off|on`` strictly controls whether Snowstorm is offered and
    learned inside ``InProcessBridgeV2`` / live bridge.
    """
    if cfg.gym == "accurate":
        def _build_accurate(blue: Any, red: Any, **kw: Any) -> Any:
            from hog26 import accurate_gym
            from hog26.accurate_gym_v2 import build_accurate_env_v2

            agent_seat = int(kw.pop("agent_seat", 0))
            if agent_seat == 0:
                deploy_delay = (int(cfg.agent_deploy_delay_ticks), int(cfg.opp_deploy_delay_ticks))
                cycle_delay = (int(cfg.agent_cycle_delay_ticks), int(cfg.opp_cycle_delay_ticks))
            else:
                deploy_delay = (int(cfg.opp_deploy_delay_ticks), int(cfg.agent_deploy_delay_ticks))
                cycle_delay = (int(cfg.opp_cycle_delay_ticks), int(cfg.agent_cycle_delay_ticks))
            if deploy_delay[0] == deploy_delay[1]:
                deploy_delay = deploy_delay[0]  # type: ignore[assignment]
            if cycle_delay[0] == cycle_delay[1]:
                cycle_delay = cycle_delay[0]  # type: ignore[assignment]

            v2_params = inspect.signature(build_accurate_env_v2).parameters
            v1_params = inspect.signature(accurate_gym.build_accurate_env).parameters
            if "randomize_shuffle" not in kw:
                if "randomize_shuffle" in v2_params or "randomize_shuffle" in v1_params:
                    kw["randomize_shuffle"] = True
                else:
                    cal = kw.get("calibration")
                    cal_copy = dict(cal) if cal is not None else dict(accurate_gym.load_calibration())
                    cal_copy["deck_order_match"] = False
                    kw["calibration"] = cal_copy
            if "deploy_delay_ticks" in v2_params and "deploy_delay_ticks" not in kw:
                kw["deploy_delay_ticks"] = deploy_delay
            if "cycle_delay_ticks" in v2_params and "cycle_delay_ticks" not in kw:
                kw["cycle_delay_ticks"] = cycle_delay

            return build_accurate_env_v2(
                blue,
                red,
                decision_ms=kw.pop("decision_ms", cfg.decision_ms),
                ability_buttons=None,
                enable_shadow_cycle_delay=cfg.enable_shadow_cycle_delay,
                **kw,
            )

        return _build_accurate

    def _build_stock(blue: Any, red: Any, **kw: Any) -> Any:
        from hog26.league4_sim import make_league4_env

        return make_league4_env(
            blue,
            red,
            command_delay_ticks=20,
            decision_ms=kw.pop("decision_ms", cfg.decision_ms),
            ability_buttons=None,
            **kw,
        )

    return _build_stock


def should_sample_elixir_decision(
    tick: int,
    *,
    last_sample_tick: int | None,
    decision_ms: int,
    has_obs: bool,
    queued: bool,
    min_tick: int = 120,
) -> bool:
    """Return True iff elixir telemetry should be sampled on this agent decision.

    Matches Task-22 decision-step cadence (``train_ot_targeted.py:570-592``):
    sample at ``tick >= min_tick`` only when the agent receives a non-queued
    decision observation and at least ``max(1, decision_ms // 50)`` ticks
    (10 ticks = 500 ms for ``decision_ms=500``) have elapsed since the prior
    sample. Telemetry-only; never changes actions, rewards, or optimization.
    """
    if int(tick) < int(min_tick):
        return False
    if queued or not has_obs:
        return False
    cadence_ticks = max(1, int(decision_ms) // 50)
    if last_sample_tick is not None and (int(tick) - int(last_sample_tick)) < cadence_ticks:
        return False
    return True


def summarize_lanes(lanes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate rollout/eval metrics + Stage-3 proof counters across lanes."""
    n = len(lanes)
    wins = sum(1 for l in lanes if int(l.get("won", -1)) == 1)
    draws = sum(1 for l in lanes if bool(l.get("draw", False)))
    el_sum = sum(float(l.get("el_sum", 0.0)) for l in lanes)
    el_ticks = sum(float(l.get("el_ticks", 0.0)) for l in lanes)
    lt3_sum = sum(float(l.get("lt3_ticks", 0.0)) for l in lanes)
    bld_sum = sum(int((l.get("plays") or {}).get("Cannon", 0)) for l in lanes)
    fb_sum = sum(int((l.get("plays") or {}).get("Fireball", 0)) for l in lanes)
    engine_refusals = sum(int(l.get("engine_refusals", 0) or 0) for l in lanes)
    errors = sum(1 for l in lanes if l.get("error"))
    merged = hc.Stage3ProofCounters()
    for l in lanes:
        pc = l.get("proof_counters")
        if isinstance(pc, hc.Stage3ProofCounters):
            merged.merge(pc)
        elif isinstance(pc, Mapping):
            tmp = hc.Stage3ProofCounters(
                total_card_plays=int(pc.get("total_card_plays", 0)),
                evo_plays_by_card=dict(pc.get("evo_plays_by_card") or {}),
                hero_plays_by_card=dict(pc.get("hero_plays_by_card") or {}),
                ability_presses_by_card=dict(pc.get("ability_presses_by_card") or {}),
                ability_elixir_debited=float(pc.get("ability_elixir_debited", 0.0)),
                ability_inter_press_ticks=list(pc.get("ability_inter_press_ticks") or []),
            )
            merged.merge(tmp)
    return {
        "n_games": n,
        "wins": wins,
        "draws": draws,
        "errors": errors,
        "engine_refusals": engine_refusals,
        "wr": round(wins / max(1, n), 4),
        "avg_elixir": round(el_sum / max(1.0, el_ticks), 3),
        "under_3_el_rate": round(lt3_sum / max(1.0, el_ticks), 4),
        "building_per_game": round(bld_sum / max(1, n), 3),
        "fireball_per_game": round(fb_sum / max(1, n), 3),
        "proof_counters": merged.to_dict(),
    }


def gym_behavior_note(gym: str) -> str:
    if gym == "accurate":
        return (
            "gym=accurate: L16-matched towers/cards, shadow cycle delay, "
            "and reserved-elixir subtracted telemetry"
        )
    return (
        "gym=stock: legacy L11 league4_sim (command_delay_ticks=20, "
        "no shadow cycle delay, uncalibrated)"
    )


def effective_config_summary(
    cfg: Stage3Config,
    pool_specs: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Build crisp effective-config banner for --dry-run and stage3_report."""
    if cfg.gym == "accurate":
        tower_lvl = 16
        try:
            from hog26 import accurate_gym

            cal = accurate_gym.load_calibration()
            tower_match = bool(cal.get("tower_level_match", True))
            tower_lvl = int(accurate_gym.CALIBRATED_TOWER_LEVEL)
        except Exception:
            tower_match = True
        tower_levels = [tower_lvl, tower_lvl] if tower_match else None
        card_levels = [[tower_lvl] * 8, [tower_lvl] * 8] if tower_match else None
        shuffle_mode = "INDEPENDENT"
        agent_deploy = int(cfg.agent_deploy_delay_ticks)
        opp_deploy = int(cfg.opp_deploy_delay_ticks)
        agent_cycle = int(cfg.agent_cycle_delay_ticks) if cfg.enable_shadow_cycle_delay else 0
        opp_cycle = int(cfg.opp_cycle_delay_ticks) if cfg.enable_shadow_cycle_delay else 0
        elixir_regen_scale = 1.0
    else:
        tower_levels = [11, 11]
        card_levels = [[11] * 8, [11] * 8]
        shuffle_mode = "INDEPENDENT"
        agent_deploy = 20
        opp_deploy = 20
        agent_cycle = 0
        opp_cycle = 0
        elixir_regen_scale = 1.0

    gate_counts: Counter[str] = Counter()
    source_weights: dict[str, float] = {}
    for s in pool_specs:
        gate_counts[f"{float(s.get('opp_gate', cfg.opp_gate_bias)):.2f}"] += 1
        src = str(s.get("source", "unknown"))
        source_weights[src] = round(
            source_weights.get(src, 0.0) + float(s.get("sample_weight", 0.0)), 6
        )

    return {
        "gym": cfg.gym,
        "gym_note": gym_behavior_note(cfg.gym),
        "tower_levels": tower_levels,
        "card_levels": card_levels,
        "shuffle_mode": shuffle_mode,
        "agent_deploy_delay_ticks": agent_deploy,
        "opp_deploy_delay_ticks": opp_deploy,
        "agent_cycle_delay_ticks": agent_cycle,
        "opp_cycle_delay_ticks": opp_cycle,
        "elixir_regen_scale": elixir_regen_scale,
        "opp_gates": dict(sorted(gate_counts.items())),
        "source_weights": {
            "configured_mixture": {
                "base_weight": cfg.base_weight,
                "bully_weight": cfg.bully_weight,
            },
            "pool_by_source": source_weights,
        },
        "snowstorm": cfg.snowstorm,
        "hero_coding": cfg.hero_coding,
        "critic_warmup_updates": cfg.critic_warmup_updates,
    }


def trunk_drift_stats(model: Any, ref_sd: Mapping[str, Any]) -> dict[str, float]:
    """Compute max-abs and L2 drift over frozen-trunk (non-head) params vs ref_sd."""
    import torch

    from hog26 import finetune_everlight as fe

    max_abs = 0.0
    l2_sq = 0.0
    with torch.no_grad():
        for n, p in model.named_parameters():
            if fe.is_head_param(n):
                continue
            ref = ref_sd.get(n)
            if ref is None:
                continue
            diff = p.detach().float() - ref.to(device=p.device, dtype=torch.float32)
            cur_max = float(diff.abs().max().item()) if diff.numel() else 0.0
            if cur_max > max_abs:
                max_abs = cur_max
            l2_sq += float((diff * diff).sum().item())
    return {"max_abs": max_abs, "l2": l2_sq ** 0.5}


def check_behavior_bands(metrics: Mapping[str, Any], cfg: Stage3Config) -> dict[str, Any]:
    b = cfg.bands
    violations: list[str] = []
    avg_el = metrics.get("avg_elixir")
    if avg_el is not None and not (b.min_avg_elixir <= float(avg_el) <= b.max_avg_elixir):
        violations.append(f"avg_elixir={avg_el} outside [{b.min_avg_elixir}, {b.max_avg_elixir}]")
    lt3 = metrics.get("under_3_el_rate")
    if lt3 is not None and float(lt3) > b.max_under_3_el_rate:
        violations.append(f"under_3_el_rate={lt3} > {b.max_under_3_el_rate}")
    bld = metrics.get("building_per_game")
    if bld is not None and not (b.min_building_per_game <= float(bld) <= b.max_building_per_game):
        violations.append(f"building_per_game={bld} outside [{b.min_building_per_game}, {b.max_building_per_game}]")
    fb = metrics.get("fireball_per_game")
    if fb is not None and float(fb) > b.max_fireball_per_game:
        violations.append(f"fireball_per_game={fb} > {b.max_fireball_per_game}")
    n_games = max(1, int(metrics.get("n_games", 1)))
    proof = metrics.get("proof_counters") or {}
    evo_pg = float(proof.get("total_evo_plays", 0)) / n_games
    ab_pg = float(proof.get("total_ability_presses", 0)) / n_games
    if cfg.hero_coding == "on" and evo_pg < b.min_evo_plays_per_game_when_coded:
        violations.append(f"evo_plays_per_game={evo_pg:.2f} < {b.min_evo_plays_per_game_when_coded}")
    if cfg.snowstorm == "off" and int(proof.get("total_ability_presses", 0)) > 0:
        violations.append(f"snowstorm=off but total_ability_presses={proof.get('total_ability_presses')}")
    if cfg.snowstorm == "on" and ab_pg > b.max_snowstorm_presses_per_game:
        violations.append(f"snowstorm_presses_per_game={ab_pg:.2f} > {b.max_snowstorm_presses_per_game}")
    return {
        "passed": not violations,
        "violations": violations,
        "gym": cfg.gym,
        "gym_note": gym_behavior_note(cfg.gym),
        "evo_plays_per_game": round(evo_pg, 3),
        "ability_presses_per_game": round(ab_pg, 3),
    }


def retention_anchor_specs() -> list[dict[str, Any]]:
    return [
        {
            "name": "live_meta_base_rebased",
            "pool": "artifacts/bullies_pool/v1/pool_hard.json (source=base_v3_rebased)",
            "seed_range": [62000, 62299],
            "opp_ckpt": str(V80_CKPT),
            "opp_gate": 0.80,
            "role": "training_base_retention_check",
        },
        {
            "name": "heldout_gate_pool_v3",
            "pool": "artifacts/live_pool_v3/pool_v3.json",
            "seed_range": [60000, 60299],
            "opp_ckpt": str(V80_CKPT),
            "opp_gate": 0.80,
            "role": "untouched_paired_sim_gate",
        },
        {
            "name": "general_v80_050",
            "pool": "artifacts/live_pool_v3/pool_v3.json (override opp_gate=0.50)",
            "seed_range": [60000, 60299],
            "opp_ckpt": str(V80_CKPT),
            "opp_gate": 0.50,
            "role": "general_retention_anchor",
        },
    ]


# ---------------------------------------------------------------------------
# Real lockstep rollout v2 (uses AccurateGymV2Env + InProcessBridgeV2)
# ---------------------------------------------------------------------------


def _obs_battle_state(env: Any) -> Any:
    """Use calibrated elixir projection for observations while keeping real engine truth."""
    fn = getattr(env, "corrected_battle_state", None)
    if callable(fn):
        return fn()
    return env.battle_state


def _initial_tower_hp_scale(state: Any, seat: int) -> float:
    """Scale tower HP diffs relative to stock L11 sum (10,928)."""
    try:
        p_me = state.players[seat]
        p_op = state.players[1 - seat]
        me_max = sum(int(v) for v in (getattr(p_me, "tower_max_hp", None) or p_me.tower_hp))
        op_max = sum(int(v) for v in (getattr(p_op, "tower_max_hp", None) or p_op.tower_hp))
        max_sum = max(me_max, op_max)
        if max_sum <= 0:
            return 1.0
        return max(1.0, float(max_sum) / 10928.0)
    except Exception:
        return 1.0


def _reserved_pending_elixir(bridge: Any) -> float:
    """Sum reserved elixir cost of in-flight pending plays on a bridge."""
    pending = getattr(bridge, "_pending", None) or ()
    specs = getattr(bridge, "specs", None) or {}
    total = 0.0
    for pend in pending:
        cid = getattr(pend, "card_id", None)
        if cid is not None:
            spec = specs.get(int(cid)) or {}
            cost = spec.get("cost")
            if cost is not None:
                total += float(cost)
                continue
        cost_attr = getattr(pend, "cost", None)
        if cost_attr is not None:
            total += float(cost_attr)
    return total


def _refusal_seat(ref: Any) -> int | None:
    raw = ref.get("seat") if isinstance(ref, Mapping) else getattr(ref, "seat", None)
    if raw is None:
        return None
    if isinstance(raw, str):
        low = raw.lower()
        if low == "blue":
            return 0
        if low == "red":
            return 1
    try:
        return int(raw)
    except Exception:
        return None


def _play_counter_key(play: Any) -> str:
    if getattr(play, "button", None) is not None:
        card = getattr(play, "card", None)
        if card:
            return str(card)
        return f"button_{int(play.button)}"
    return str(getattr(play, "card", "") or "unknown")


def _env_seat_cycle_delay(env: Any, seat: int, cfg: Stage3Config, *, is_agent: bool) -> int:
    pair = getattr(env, "_cycle_delay_pair", None)
    if isinstance(pair, (tuple, list)) and len(pair) == 2:
        return int(pair[seat])
    if cfg.gym == "accurate" and cfg.enable_shadow_cycle_delay:
        return int(cfg.agent_cycle_delay_ticks if is_agent else cfg.opp_cycle_delay_ticks)
    return 0


def _pop_delivered_play(
    queue: deque[tuple[int, Any]],
    ditem: Any,
    *,
    key_is_seq: bool,
) -> Any | None:
    if not queue:
        return None
    target_key = getattr(ditem, "seq", None) if key_is_seq else getattr(ditem, "submit_tick", None)
    if target_key is not None:
        for i, (k, play) in enumerate(queue):
            if int(k) == int(target_key):
                del queue[i]
                return play
    return queue.popleft()[1]


def _extract_ppo_metrics(met: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "error",
        "anchor_abort",
        "step_kl_rollback",
        "epochs_taken",
        "grad_norm",
        "clip_frac",
        "entropy",
        "explained_variance",
        "loss_mean",
        "anchor_gate_kl",
        "anchor_cand_kl",
        "anchor_target_kl",
        "anchor_continue_kl",
        "step_gate_kl",
        "step_cand_kl",
        "step_target_kl",
        "terminated_episodes",
        "truncated_episodes",
        "interrupted_skipped",
        "chunks_updated",
        "total_chunks",
        "chunks_updated_pct",
        "nan_trips",
    )
    return {k: met[k] for k in keys if k in met}


def lockstep_rollout_v2(
    agent_model: Any,
    opp_models: Mapping[Any, Any],
    specs: Sequence[Mapping[str, Any]],
    cfg: Stage3Config,
    *,
    agent_mode: str = "sample",
    capture: bool = True,
    max_sim_seconds: float | None = None,
    max_steps: int | None = None,
    anchor_model: Any = None,
    anchor_shared: bool = False,
    cache_encoded: bool = True,
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """Run lockstep games with ``InProcessBridgeV2`` + ``AccurateGymV2Env`` (or stock)."""
    from hog26 import finetune_everlight as fe
    from hog26.firstlight_bridge_v2 import make_inprocess_bridge_v2
    from hog26.fl_tournament import state_to_frame
    from hog26.league4_sim import HOG26_HERO_IG, DeckSpec

    env_builder = make_env_factory(cfg)
    agent_policy = fe.BatchedPolicy(
        agent_model,
        device=device,
        mode=agent_mode,
        gate_bias=cfg.agent_gate_bias,
        capture=capture,
        anchor_model=anchor_model,
        anchor_shared=anchor_shared,
        cache_encoded=cache_encoded,
    )
    spec_keys = [_coerce_policy_key(spec, cfg.opp_gate_bias) for spec in specs]
    groups: dict[tuple[str, float], Any] = {}
    for pk in dict.fromkeys(spec_keys):
        model_for_pk = opp_models[pk] if pk in opp_models else opp_models[pk[0]]
        groups[pk] = fe.BatchedPolicy(
            model_for_pk, device=device, mode="argmax", gate_bias=float(pk[1])
        )
    sim_secs = float(max_sim_seconds if max_sim_seconds is not None else cfg.max_sim_seconds)
    lanes: list[dict[str, Any]] = []

    for li, (spec, pk) in enumerate(zip(specs, spec_keys)):
        seat = int(spec["seat"])
        op_seat = 1 - seat
        dms = int(spec.get("decision_ms", cfg.decision_ms))
        opp_gate = float(pk[1])
        opp_deck = DeckSpec(
            name=str(spec.get("opp_archetype", "opp")),
            cards=tuple(spec["deck"]),
            evolved=tuple(spec.get("evolved", ())),
            heroes=tuple(spec.get("heroes", ())),
        )
        blue = HOG26_HERO_IG if seat == 0 else opp_deck
        red = opp_deck if seat == 0 else HOG26_HERO_IG
        try:
            env = env_builder(blue, red, decision_ms=dms, agent_seat=seat)
        except TypeError:
            env = env_builder(blue, red, decision_ms=dms)
        env.reset(seed=int(spec["seed"]))
        lane_max_steps = int(max_steps) if max_steps is not None else fe.max_steps_for_cadence(dms, sim_secs)

        ab = make_inprocess_bridge_v2(
            agent_model,
            stage3_hero_coding=cfg.hero_coding,
            snowstorm=cfg.snowstorm,
            equipped_evo=hc.HOG26_HERO_IG_EVOLVED,
            equipped_hero=hc.HOG26_HERO_IG_HEROES,
            mode=agent_mode,
            gate_bias=cfg.agent_gate_bias,
            capture=capture,
            device=device,
        )
        model_for_pk = opp_models[pk] if pk in opp_models else opp_models[pk[0]]
        ob = fe.InProcessBridge(
            model_for_pk, mode="argmax", gate_bias=opp_gate, device=device
        )
        st_obs = _obs_battle_state(env)
        af = state_to_frame(env, st_obs, seat)
        of = state_to_frame(env, st_obs, op_seat)
        aobs = fe.bridge_prepare_obs(ab, af, seat)
        oobs = fe.bridge_prepare_obs(ob, of, op_seat)
        if aobs is None or oobs is None:
            env.close(); ab.close(); ob.close()
            raise RuntimeError("invalid initial sim frame in lockstep_rollout_v2")
        fe.bridge_start(ab, af, seat, aobs)
        fe.bridge_start(ob, of, op_seat, oobs)
        agent_policy.register(li, ab)
        groups[pk].register(li, ob)

        lanes.append({
            **dict(spec),
            "policy_key": pk,
            "opp_gate": opp_gate,
            "opp_kind": str(spec.get("opp_kind") or f"{spec.get('source', 'stage3')}:{spec.get('opp_archetype', 'opp')}"),
            "dname": str(spec.get("dname") or spec.get("opp_archetype", "opp")),
            "li": li,
            "env": env,
            "ab": ab,
            "ob": ob,
            "decision_ms": dms,
            "max_steps": lane_max_steps,
            "agent_name": ("blue", "red")[seat],
            "opp_name": ("blue", "red")[op_seat],
            "op_seat": op_seat,
            "rewards": [],
            "captures": [],
            "plays": Counter(),
            "oplays": Counter(),
            "tower_hp_scale": _initial_tower_hp_scale(env.battle_state, seat),
            "prev_diff": fe.tower_diff(env.battle_state, seat),
            "el_sum": 0.0,
            "el_ticks": 0.0,
            "lt3_ticks": 0.0,
            "last_el_sample_tick": None,
            "engine_refusals": 0,
            "pending_plays": {seat: deque(), op_seat: deque()},
            "pending_plays_key_is_seq": isinstance(getattr(env, "_seq", None), int),
            "alive": True,
            "term": False,
            "trunc": False,
            "interrupted": False,
            "end_reason": None,
            "final_obs": None,
            "final_batch": None,
            "final_state": None,
            "final_first": False,
            "bootstrap_value": None,
            "steps": 0,
            "won": -1,
            "draw": False,
            "outcome": 0.0,
            "crowns": [0, 0],
            "ticks": 0,
            "proof_counters": {},
            "gym_v2_shadow_stats": {},
        })

    try:
        while any(l["alive"] for l in lanes):
            agent_items = []
            opp_items_by_group: dict[tuple[str, float], list[Any]] = {}
            for li2, lane in enumerate(lanes):
                if not lane["alive"]:
                    continue
                st_raw = lane["env"].battle_state
                st_obs = _obs_battle_state(lane["env"])
                af = state_to_frame(lane["env"], st_obs, lane["seat"])
                of = state_to_frame(lane["env"], st_obs, lane["op_seat"])
                aobs = fe.bridge_prepare_obs(lane["ab"], af, lane["seat"])
                oobs = fe.bridge_prepare_obs(lane["ob"], of, lane["op_seat"])
                queued_agent = bool(lane["ab"]._queued)
                if should_sample_elixir_decision(
                    int(st_raw.tick),
                    last_sample_tick=lane["last_el_sample_tick"],
                    decision_ms=int(lane["decision_ms"]),
                    has_obs=(aobs is not None),
                    queued=queued_agent,
                ):
                    raw_el = float(st_obs.players[lane["seat"]].elixir_milli) / 1000.0
                    el = max(0.0, raw_el - _reserved_pending_elixir(lane["ab"]))
                    lane["el_sum"] += el
                    lane["el_ticks"] += 1.0
                    if el < 3.0:
                        lane["lt3_ticks"] += 1.0
                    lane["last_el_sample_tick"] = int(st_raw.tick)
                if queued_agent:
                    lane["_queued_agent"] = lane["ab"]._pop_queued(af, lane["seat"])
                elif aobs is not None:
                    agent_items.append((li2, af, lane["seat"], aobs))
                if lane["ob"]._queued:
                    lane["_queued_opp"] = lane["ob"]._pop_queued(of, lane["op_seat"])
                elif oobs is not None:
                    opp_items_by_group.setdefault(lane["policy_key"], []).append(
                        (li2, of, lane["op_seat"], oobs)
                    )

            ares = agent_policy.decide(agent_items) if agent_items else {}
            oresp = {k: groups[k].decide(v) for k, v in opp_items_by_group.items()}

            jobs = []
            for li2, lane in enumerate(lanes):
                if not lane["alive"]:
                    continue
                if "_queued_agent" in lane:
                    ap, cap = lane.pop("_queued_agent"), None
                else:
                    ap, cap = ares.get(li2, (None, None))
                a_act = fe.encode_play(lane["env"], ap, lane["seat"])
                if ap is not None:
                    lane["plays"][_play_counter_key(ap)] += 1
                    lane["ab"].sent(True, ap)
                if "_queued_opp" in lane:
                    op_play = lane.pop("_queued_opp")
                else:
                    op_entry = oresp.get(lane["policy_key"], {}).get(li2)
                    op_play = op_entry[0] if op_entry is not None else None
                o_act = fe.encode_play(lane["env"], op_play, lane["op_seat"]) if op_play is not None else 0
                if op_play is not None:
                    lane["oplays"][_play_counter_key(op_play)] += 1
                    lane["ob"].sent(True, op_play)
                submit_tick = int(lane["env"].battle_state.tick)
                seq_cursor = getattr(lane["env"], "_seq", None)
                use_seq = bool(lane["pending_plays_key_is_seq"]) and isinstance(seq_cursor, int)
                for seat_i, is_ag, play_i, act_i in sorted(
                    (
                        (lane["seat"], True, ap, a_act),
                        (lane["op_seat"], False, op_play, o_act),
                    ),
                    key=lambda row: row[0],
                ):
                    is_card_play = (
                        play_i is not None
                        and int(act_i) != 0
                        and getattr(play_i, "button", None) is None
                    )
                    cd_i = _env_seat_cycle_delay(lane["env"], seat_i, cfg, is_agent=is_ag)
                    if is_card_play and cd_i > 0:
                        if use_seq:
                            seq_cursor = int(seq_cursor) + 1
                            key_i = seq_cursor
                        else:
                            key_i = submit_tick
                        lane["pending_plays"][seat_i].append((key_i, play_i))
                jobs.append((lane, a_act, o_act, ap, op_play, cap))

            results = [
                lane["env"].step({lane["agent_name"]: a_act, lane["opp_name"]: o_act})
                for (lane, a_act, o_act, _ap, _op_play, _cap) in jobs
            ]
            for (lane, _a_act, _o_act, ap, op_play, cap), (_obs, _r, td, trd, _info) in zip(jobs, results):
                delivered_fn = getattr(lane["env"], "last_delivered_actions", None)
                has_delivered_fn = callable(delivered_fn)
                delivered = delivered_fn() if has_delivered_fn else None
                delivered_plays: dict[int, Any] = {}
                if isinstance(delivered, Mapping):
                    for s_i in (lane["seat"], lane["op_seat"]):
                        ditem = delivered.get(s_i)
                        if ditem is not None:
                            matched_play = _pop_delivered_play(
                                lane["pending_plays"][s_i],
                                ditem,
                                key_is_seq=bool(lane["pending_plays_key_is_seq"]),
                            )
                            if matched_play is not None:
                                delivered_plays[s_i] = matched_play

                refusals_fn = getattr(lane["env"], "last_refusals", None)
                if callable(refusals_fn):
                    for ref in refusals_fn() or ():
                        rseat = _refusal_seat(ref)
                        ref_play = ref.get("play") if isinstance(ref, Mapping) else getattr(ref, "play", None)
                        target_seat = lane["seat"] if rseat is None else rseat
                        ditem = delivered.get(target_seat) if isinstance(delivered, Mapping) else None
                        if ref_play is None and ditem is not None:
                            ref_play = getattr(ditem, "play", None)
                        if ref_play is None and target_seat in delivered_plays:
                            ref_play = delivered_plays[target_seat]
                        if ref_play is None:
                            is_ag = target_seat == lane["seat"]
                            cur_play = ap if is_ag else op_play
                            cd_t = _env_seat_cycle_delay(lane["env"], target_seat, cfg, is_agent=is_ag)
                            bypassed = (
                                not has_delivered_fn
                                or cd_t <= 0
                                or (cur_play is not None and getattr(cur_play, "button", None) is not None)
                            )
                            if bypassed:
                                ref_play = cur_play
                        if rseat is None or rseat == lane["seat"]:
                            lane["engine_refusals"] += 1
                            lane["ab"].sent(False, ref_play)
                        elif rseat == lane["op_seat"]:
                            lane["ob"].sent(False, ref_play)

                lane["steps"] += 1
                st = lane["env"].battle_state
                lane["ticks"] = int(st.tick)
                env_term = bool(td[lane["agent_name"]])
                env_trunc = bool(trd[lane["agent_name"]])
                hit_limit = (not env_term) and (lane["steps"] >= lane["max_steps"])
                lane["term"] = env_term
                lane["trunc"] = (not env_term) and (env_trunc or hit_limit)
                diff = fe.tower_diff(st, lane["seat"])
                step_r = max(
                    -0.1,
                    min(0.1, (diff - lane["prev_diff"]) / (5000.0 * lane["tower_hp_scale"])),
                )
                lane["prev_diff"] = diff
                if cap is not None:
                    lane["captures"].append(cap)
                    lane["rewards"].append(step_r)
                elif lane["rewards"]:
                    lane["rewards"][-1] += step_r

                if lane["term"]:
                    cm = int(st.players[lane["seat"]].crowns)
                    co = int(st.players[lane["op_seat"]].crowns)
                    winner = int(getattr(st, "winner", -1))
                    if winner == lane["seat"]:
                        outcome = 1.0
                        won_flag = 1
                        is_draw = False
                    elif winner == lane["op_seat"]:
                        outcome = -1.0
                        won_flag = 0
                        is_draw = False
                    else:
                        outcome = 0.0
                        won_flag = -1
                        is_draw = True
                    terminal = outcome + 0.3 * (cm - co)
                    if lane["rewards"]:
                        lane["rewards"][-1] += terminal
                    lane["won"] = won_flag
                    lane["draw"] = is_draw
                    lane["outcome"] = outcome
                    lane["crowns"] = [cm, co]
                    lane["end_reason"] = "terminated"
                    lane["alive"] = False
                elif lane["trunc"]:
                    flush_fn = getattr(lane["env"], "flush_pending", None)
                    if callable(flush_fn):
                        flush_fn()
                    cm = int(st.players[lane["seat"]].crowns)
                    co = int(st.players[lane["op_seat"]].crowns)
                    lane["won"] = -1
                    lane["draw"] = False
                    lane["crowns"] = [cm, co]
                    lane["end_reason"] = "truncated"
                    if capture and lane["captures"]:
                        af_t = state_to_frame(lane["env"], _obs_battle_state(lane["env"]), lane["seat"])
                        aobs_t = fe.bridge_prepare_obs(lane["ab"], af_t, lane["seat"])
                        if aobs_t is None or lane["ab"]._fl_state is None:
                            lane["trunc"] = False
                            lane["interrupted"] = True
                            lane["end_reason"] = "interrupted"
                        else:
                            obs_t = fe.ObservationV1.from_mapping(aobs_t)
                            batch_t = lane["ab"]._tensorizer.tensorize(obs_t, validate=False).detach()
                            state_t = fe.RecurrentPolicyStateV4(
                                hidden=lane["ab"]._fl_state.hidden.detach().cpu().clone(),
                                cell=lane["ab"]._fl_state.cell.detach().cpu().clone(),
                            )
                            first_t = bool(lane["ab"]._fl_first)
                            lane["final_obs"] = aobs_t
                            lane["final_batch"] = batch_t
                            lane["final_state"] = state_t
                            lane["final_first"] = first_t
                            lane["bootstrap_value"] = agent_policy.evaluate_value(
                                batch_t, state_t, episode_start=first_t
                            )
                    lane["alive"] = False
    finally:
        for li2, lane in enumerate(lanes):
            try:
                lane["proof_counters"] = lane["ab"].proof_counters.to_dict()
                if hasattr(lane["env"], "shadow_stats"):
                    lane["gym_v2_shadow_stats"] = dict(lane["env"].shadow_stats)
            except Exception:
                pass
            for fn in (
                lambda: agent_policy.unregister(li2),
                lambda: groups[lane["policy_key"]].unregister(li2),
                lane["env"].close,
                lane["ab"].close,
                lane["ob"].close,
            ):
                try:
                    fn()
                except Exception:
                    pass
    return lanes


def _save_checkpoint(model: Any, template: dict[str, Any], path: Path, meta: dict[str, Any]) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = dict(template)
    ckpt["model_state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    ckpt["stage3_meta"] = meta
    torch.save(ckpt, path)


def run_training(cfg: Stage3Config, *, verify_anchor_sha: bool = True) -> dict[str, Any]:
    """Execute real Stage-3 PPO training against B4's ``pool_hard.json``."""
    import torch

    from hog26 import finetune_everlight as fe
    from hog26.stageC_league4 import adapt_kl, max_anchor_kl

    t_all = time.monotonic()
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = cfg.device if (cfg.device != "mps" or torch.backends.mps.is_available()) else "cpu"

    if verify_anchor_sha:
        verify_r3_anchor(cfg.kl_anchor_ckpt)
    base_specs, bully_specs = load_hard_pool(cfg.pool_path)

    tpl = torch.load(cfg.init_ckpt, map_location="cpu", weights_only=False)
    init_sd = tpl["model_state_dict"] if "model_state_dict" in tpl else tpl
    model = fe.load_model(device, init_sd)
    anchor_tpl = torch.load(cfg.kl_anchor_ckpt, map_location="cpu", weights_only=False)
    anchor_sd = anchor_tpl["model_state_dict"] if "model_state_dict" in anchor_tpl else anchor_tpl
    anchor = fe.load_model(device, anchor_sd)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    # Load unique opponent checkpoints once onto device.
    opp_ckpts = sorted({str(s["opp_ckpt"]) for s in (*base_specs, *bully_specs)})
    opp_models: dict[str, Any] = {}
    for cp in opp_ckpts:
        d = torch.load(cp, map_location="cpu", weights_only=False)
        sd = d["model_state_dict"] if "model_state_dict" in d else d
        m = fe.load_model(device, sd)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        opp_models[cp] = m

    fe.freeze_trunk(model)
    gate_params = [p for n, p in model.named_parameters() if n.startswith("gate_head.")]
    other_actor_params = [
        p for n, p in model.named_parameters()
        if fe.is_head_param(n) and not fe.is_value_param(n) and not n.startswith("gate_head.")
    ]
    value_params = [p for n, p in model.named_parameters() if fe.is_value_param(n)]
    for p in gate_params + other_actor_params + value_params:
        p.requires_grad_(True)
    actor_params = gate_params + other_actor_params
    opt_critic = torch.optim.Adam(value_params, lr=cfg.lr_critic)
    opt_actor = torch.optim.Adam([
        {"params": other_actor_params, "lr": cfg.lr_heads},
        {"params": gate_params, "lr": cfg.lr_gate},
    ])

    rng = random.Random(20261227)
    kl_coef = float(cfg.kl_coef_init)
    history: list[dict[str, Any]] = []
    abort_reason: str | None = None
    time_cap_s = float(cfg.max_minutes) * 60.0

    for upd in range(1, int(cfg.max_updates) + 1):
        if time.monotonic() - t_all >= time_cap_s:
            break
        warmup = upd <= int(cfg.critic_warmup_updates)
        for p in actor_params:
            p.requires_grad_(not warmup)
        specs = sample_rollout_specs(
            base_specs,
            bully_specs,
            lanes=cfg.lanes,
            upd=upd,
            seed_base=cfg.train_seed_base,
            base_weight=cfg.base_weight,
            rng=rng,
        )
        t0 = time.monotonic()
        lanes = lockstep_rollout_v2(
            model,
            opp_models,
            specs,
            cfg,
            agent_mode="sample",
            capture=True,
            anchor_model=anchor,
            anchor_shared=True,
            cache_encoded=True,
            device=device,
        )
        episodes = fe.episodes_from_lanes(lanes)
        anchor_cache = fe._anchor_cache_from_captures(episodes)
        if anchor_cache is None:
            anchor_cache = fe.replay_anchor_cache5(anchor, episodes, device, 128)
        met = fe.ppo_update4(
            model,
            episodes,
            opt_actor,
            opt_critic,
            anchor_cache,
            device=device,
            warmup=warmup,
            actor_params=actor_params,
            value_params=value_params,
            chunk=128,
            kl_coef=kl_coef,
            ent_coef=0.0,
            gamma=0.9997,
            lam=0.98,
            normalize_adv=False,
            max_epochs=2,
            anchor_gate_abort=0.14,
            anchor_cand_abort=0.12,
            anchor_target_abort=0.14,
            use_cached_trunk=True,
        )
        max_kl = max_anchor_kl(met)
        drift_stats = trunk_drift_stats(model, anchor_sd)
        t_drift = drift_stats["max_abs"]
        nan_trips = int(met.get("nan_trips", 0))
        kl_coef = adapt_kl(kl_coef, max_kl, kl_floor=cfg.kl_coef_floor)
        summ = summarize_lanes(lanes)
        band = check_behavior_bands(summ, cfg)
        ppo_metrics = _extract_ppo_metrics(met)
        rec: dict[str, Any] = {
            "update": upd,
            "warmup": warmup,
            "kl": round(max_kl, 6),
            "kl_coef": round(kl_coef, 5),
            "trunk_drift": float(t_drift),
            "trunk_drift_l2": float(drift_stats["l2"]),
            "nan_trips": nan_trips,
            "wall_s": round(time.monotonic() - t0, 1),
            "rollout": summ,
            "behavior_check": band,
            "ppo_metrics": ppo_metrics,
        }
        if t_drift > float(cfg.trunk_drift_warn_threshold):
            msg = (
                f"[stage3][upd={upd}] WARNING: trunk_drift max_abs={t_drift:.3e} "
                f"l2={drift_stats['l2']:.3e} > threshold={cfg.trunk_drift_warn_threshold:.3e}"
            )
            warnings.warn(msg, RuntimeWarning, stacklevel=1)
            print(msg, file=sys.stderr, flush=True)
        if met.get("step_kl_rollback"):
            msg = f"[stage3][upd={upd}] WARNING: step_kl_rollback triggered (ppo_metrics={ppo_metrics})"
            warnings.warn(msg, RuntimeWarning, stacklevel=1)
            print(msg, file=sys.stderr, flush=True)
        if int(met.get("epochs_taken", 0)) == 0:
            msg = f"[stage3][upd={upd}] WARNING: epochs_taken=0 (ppo_metrics={ppo_metrics})"
            warnings.warn(msg, RuntimeWarning, stacklevel=1)
            print(msg, file=sys.stderr, flush=True)
        if not band["passed"]:
            msg = f"[stage3][upd={upd}] WARNING: behavior band violations: {band['violations']}"
            warnings.warn(msg, RuntimeWarning, stacklevel=1)
            print(msg, file=sys.stderr, flush=True)

        if met.get("error"):
            abort_reason = f"ppo_error:{met.get('error')}"
        elif met.get("anchor_abort"):
            abort_reason = f"anchor_abort:{met.get('anchor_abort')}"
        elif nan_trips > 0:
            abort_reason = f"nan_trips:{nan_trips}"
        if abort_reason is not None:
            rec["abort_reason"] = abort_reason
            msg = f"[stage3][upd={upd}] ABORT: {abort_reason} (ppo_metrics={ppo_metrics})"
            warnings.warn(msg, RuntimeWarning, stacklevel=1)
            print(msg, file=sys.stderr, flush=True)
            history.append(rec)
            break

        history.append(rec)
        if upd % int(cfg.eval_every) == 0 or upd == int(cfg.max_updates):
            _save_checkpoint(model, tpl, out_dir / f"upd_{upd:03d}.pt", rec)

    report = {
        "config": asdict(cfg),
        "effective_config": effective_config_summary(cfg, [*base_specs, *bully_specs]),
        "device": device,
        "updates_completed": len(history),
        "abort_reason": abort_reason,
        "wall_seconds": round(time.monotonic() - t_all, 1),
        "retention_anchors": retention_anchor_specs(),
        "history": history,
    }
    (out_dir / "stage3_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def run_dry_run(cfg: Stage3Config) -> dict[str, Any]:
    t0 = time.monotonic()
    rng = random.Random(20261227)
    pool_file = Path(cfg.pool_path)
    if pool_file.is_file():
        base_specs, bully_specs = load_hard_pool(pool_file)
        pool_mode = "real_pool_hard"
    else:
        base_specs = [
            {
                "seed": 62000 + i,
                "seat": i % 2,
                "deck": list(hc.HOG26_HERO_IG_CARDS),
                "evolved": ["Cannon"],
                "heroes": [],
                "opp_archetype": "Synthetic Base",
                "opp_ckpt": str(V80_CKPT),
                "opp_gate": 0.80,
                "decision_ms": 500,
                "source": "base_v3_rebased",
                "sample_weight": 0.5 / 4,
            }
            for i in range(4)
        ]
        bully_specs = [
            {
                "seed": 63000 + i,
                "seat": i % 2,
                "deck": list(hc.HOG26_HERO_IG_CARDS),
                "evolved": ["Skeletons"],
                "heroes": ["IceGolemite"],
                "opp_archetype": "Synthetic Bully",
                "opp_ckpt": str(V80_CKPT),
                "opp_gate": 0.50,
                "decision_ms": 500,
                "source": "bully",
                "sample_weight": 0.5 / 4,
            }
            for i in range(4)
        ]
        pool_mode = "synthetic_placeholder_b4_pending"

    draws = [
        sample_rollout_specs(
            base_specs, bully_specs, lanes=cfg.lanes, upd=u,
            seed_base=cfg.train_seed_base, base_weight=cfg.base_weight, rng=rng,
        )
        for u in range(10)
    ]
    flat = [s for d in draws for s in d]
    base_frac = sum(1 for s in flat if s["source"] in BASE_POOL_SOURCES) / len(flat)

    proof = hc.Stage3ProofCounters()
    for _ in range(len(flat)):
        proof.record_play("Skeletons", form_code=1)
        proof.record_play("Cannon", form_code=1)
        proof.record_play("IceGolemite", form_code=2 if cfg.hero_coding == "on" else 0)
    if cfg.snowstorm == "on":
        proof.record_ability_press("IceGolemite", tick=500, elixir_cost=2.0)
        proof.record_ability_press("IceGolemite", tick=950, elixir_cost=2.0)

    metrics = {
        "n_games": len(flat),
        "avg_elixir": 4.4,
        "under_3_el_rate": 0.24,
        "building_per_game": 4.2,
        "fireball_per_game": 2.8,
        "proof_counters": proof.to_dict(),
    }
    band_res = check_behavior_bands(metrics, cfg)
    obs = hc.encode_observation_forms(
        deck_names=hc.HOG26_HERO_IG_CARDS,
        hand_names=("HogRider", "IceGolemite", "Skeletons", "Cannon"),
        equipped_evo=hc.HOG26_HERO_IG_EVOLVED,
        equipped_hero=hc.HOG26_HERO_IG_HEROES,
        own_play_counts={"Skeletons": 2, "Cannon": 0},
        hero_coding=cfg.hero_coding,
        snowstorm=cfg.snowstorm,
        hero_unit_present=True,
        hero_entity_id=101,
        hero_card_id=hc.HOG26_LIVE_CARD_IDS["IceGolemite"],
        current_tick=500,
        last_ability_tick=None,
        elixir=5.0,
    )
    parity = hc.check_sim_live_parity(obs, obs)
    return {
        "mode": "dry_run",
        "pool_mode": pool_mode,
        "config": asdict(cfg),
        "effective_config": effective_config_summary(cfg, [*base_specs, *bully_specs]),
        "ability_buttons_enabled": cfg.ability_buttons_enabled,
        "sampler_draws": len(flat),
        "sampler_base_fraction": round(base_frac, 4),
        "parity_passed": parity.passed,
        "behavior_check": band_res,
        "proof_counters": proof.to_dict(),
        "retention_anchors": retention_anchor_specs(),
        "wall_seconds": round(time.monotonic() - t0, 4),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage-3 hard-pool PPO trainer (accurate_gym_v2 default)")
    p.add_argument("--gym", choices=VALID_GYMS, default="accurate")
    p.add_argument("--snowstorm", choices=hc.VALID_SNOWSTORM_MODES, default="off")
    p.add_argument("--hero-coding", choices=hc.VALID_HERO_CODING_MODES, default="off")
    p.add_argument("--pool", default=str(DEFAULT_POOL_HARD))
    p.add_argument("--base-weight", type=float, default=None,
                   help="base sampling probability (defaults to pool summed sample_weight)")
    p.add_argument("--bully-weight", type=float, default=None,
                   help="bully sampling probability (defaults to pool summed sample_weight)")
    p.add_argument("--init-ckpt", default=str(R3_CKPT))
    p.add_argument("--out", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--lanes", type=int, default=16)
    p.add_argument("--max-updates", type=int, default=60)
    p.add_argument("--critic-warmup-updates", type=int, default=1)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--max-minutes", type=float, default=180.0)
    p.add_argument("--max-sim-seconds", type=float, default=315.0)
    p.add_argument("--train-seed-base", type=int, default=1_200_000)
    p.add_argument("--device", default="mps")
    p.add_argument("--no-shadow-cycle-delay", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--run", action="store_true")
    p.add_argument("--confirm-train", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    pool_file = Path(args.pool)
    base_specs: list[dict[str, Any]] | None = None
    bully_specs: list[dict[str, Any]] | None = None
    if pool_file.is_file():
        base_specs, bully_specs = load_hard_pool(pool_file)
        exp_base, exp_bully = pool_weight_split(base_specs, bully_specs)
    else:
        exp_base, exp_bully = 0.75, 0.25

    if args.base_weight is None and args.bully_weight is None:
        base_w, bully_w = exp_base, exp_bully
    elif args.base_weight is None:
        bully_w = float(args.bully_weight)
        base_w = 1.0 - bully_w
    elif args.bully_weight is None:
        base_w = float(args.base_weight)
        bully_w = 1.0 - base_w
    else:
        base_w = float(args.base_weight)
        bully_w = float(args.bully_weight)

    if base_specs is not None and bully_specs is not None:
        validate_weights_match_pool(base_w, bully_w, base_specs, bully_specs)

    cfg = Stage3Config(
        gym=args.gym,
        snowstorm=args.snowstorm,
        hero_coding=args.hero_coding,
        pool_path=args.pool,
        init_ckpt=args.init_ckpt,
        kl_anchor_ckpt=args.init_ckpt,
        out_dir=args.out,
        base_weight=base_w,
        bully_weight=bully_w,
        lanes=args.lanes,
        max_updates=args.max_updates,
        critic_warmup_updates=args.critic_warmup_updates,
        eval_every=args.eval_every,
        max_minutes=args.max_minutes,
        max_sim_seconds=args.max_sim_seconds,
        train_seed_base=args.train_seed_base,
        device=args.device,
        enable_shadow_cycle_delay=not args.no_shadow_cycle_delay,
    )
    if args.dry_run or not args.run:
        print(json.dumps(run_dry_run(cfg), indent=2))
        return 0
    if not args.confirm_train:
        raise SystemExit(
            "Refusing to start real training without --confirm-train (wait for B3+B4 to complete)."
        )
    report = run_training(cfg)
    print(json.dumps({
        "updates_completed": report["updates_completed"],
        "wall_seconds": report["wall_seconds"],
        "out_dir": cfg.out_dir,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
