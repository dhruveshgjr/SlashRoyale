"""Stage C League-4 KL-anchored PPO fine-tuning inside league4_sim.py.

Warm-starts AND KL-anchors to the current live champion
``artifacts/Everlight_stageB_curriculum/best_league2.pt`` (STRICTLY READ-ONLY).

Key upgrades over Stage B / phase2_run3:
  * Truthful League-4 sim (``client="16.635"``, independent per-seat Evos +
    Heroes + ``ability_buttons=True``) via :func:`hog26.league4_sim.make_league4_env`.
  * All 8 real League-4 boss decks (including ``Graveyard``, ``GoblinDrill``,
    ``Bowler+GiantSkeleton+Ram``, ``Giant+ZapMachine+Rage``,
    ``Lightning+Cannon+MinionGiant``).
  * Trains at live ``agent_gate_bias=0.50`` against active ``0.50 / 0.80``
    opponents (alternating per update) instead of sleepy ``v80 @ 0.35``.
  * Full 315s match horizon (3:00 reg + 2:00 OT + 15s tiebreaker).
  * Frozen trunk, detached value head, tight KL anchor, hard safety aborts.

Artifacts live under ``artifacts/Everlight_stageC_league4/`` behind symlink
``artifacts/stageC_league4`` (so ``play_live`` resolves the yes-delay tree).

Usage::

    # 1-update smoke test
    .venv/bin/python -m hog26.stageC_league4 --updates 1 --lanes 8 --max-sim-seconds 90 --out-dir artifacts/Everlight_stageC_smoke

    # Full 16-update training run
    caffeinate -i .venv/bin/python -m hog26.stageC_league4 --updates 16 --lanes 24
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch

import hog26.finetune_everlight as fe
from hog26.league4_sim import (
    DEFAULT_CLIENT,
    HOG26_HERO_IG,
    LEAGUE4_BOSS_DECKS,
    DeckSpec,
    make_league4_env,
)

ROOT = fe.ROOT
CHAMP_CKPT = ROOT / "artifacts" / "Everlight_stageB_curriculum" / "best_league2.pt"
REAL_DIR = ROOT / "artifacts" / "Everlight_stageC_league4"
LINK_DIR = ROOT / "artifacts" / "stageC_league4"

BOSS_ORDER = tuple(LEAGUE4_BOSS_DECKS.keys())  # 8 real decks


def ensure_dirs(real_dir: Path, link_dir: Path | None = None) -> Path:
    real_dir.mkdir(parents=True, exist_ok=True)
    if link_dir is not None:
        if link_dir.is_symlink():
            if link_dir.resolve() != real_dir.resolve():
                raise RuntimeError(f"{link_dir} points to {link_dir.resolve()}, expected {real_dir}")
        elif link_dir.exists():
            raise RuntimeError(f"{link_dir} exists and is not a symlink; refusing to clobber")
        else:
            link_dir.symlink_to(real_dir.name, target_is_directory=True)
    return real_dir


def actor_lr_at(upd: int, total_updates: int, lr_max: float = 1.5e-5, lr_min: float = 5.0e-6) -> float:
    """Updates 1-2 critic warmup (0.0); gentle cosine decay afterwards."""
    if upd <= 2:
        return 0.0
    if total_updates <= 3:
        return float(lr_max)
    prog = min(1.0, max(0.0, (upd - 3) / max(1, total_updates - 3)))
    return float(lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog)))


def adapt_kl(kl_coef: float, max_kl: float, *, kl_floor: float = 0.005) -> float:
    if max_kl > 0.040:
        return min(0.50, kl_coef * 1.35)
    if max_kl < 0.012:
        return max(float(kl_floor), kl_coef / 1.20)
    return float(kl_coef)


def max_anchor_kl(met: dict[str, Any]) -> float:
    return max(
        float(met.get("anchor_gate_kl", 0) or 0),
        float(met.get("anchor_cand_kl", 0) or 0),
        float(met.get("anchor_target_kl", 0) or 0),
        float(met.get("anchor_continue_kl", 0) or 0),
    )


def _card_bad(fb: float, cn: float, hg: float) -> bool:
    return fb < 1.2 or cn < 2.5 or hg < 4.0


def build_specs(upd: int, lanes: int, client: str, seed_base: int = 120000, balanced_mix: bool = False) -> list[dict[str, Any]]:
    """Build balanced League-4 specs across boss decks, seats, and cadences."""
    specs: list[dict[str, Any]] = []
    if balanced_mix:
        # 50% mirror/playable League-4 decks, 50% hardest killer decks.
        easy_pool = ("hog_mirror", "l4_hog_eq_tesla", "l4_logbait_ghost_prince", "l4_goblin_drill")
        hard_pool = tuple(k for k in BOSS_ORDER if k not in easy_pool)
        deck_seq = [
            easy_pool[(i // 2 + upd) % len(easy_pool)] if (i % 2 == 0)
            else hard_pool[(i // 2 + upd) % len(hard_pool)]
            for i in range(lanes)
        ]
    else:
        deck_seq = [BOSS_ORDER[(i + upd) % len(BOSS_ORDER)] for i in range(lanes)]
    for i in range(lanes):
        boss_name = deck_seq[i]
        boss_spec: DeckSpec = LEAGUE4_BOSS_DECKS[boss_name]
        seat = (i + upd) % 2
        # Live-matched 500ms cadence (10 ticks/step): 2x faster AND matches live ~46 plays/g.
        lane_dms = 500
        # 2/3 anchor opponent (with real League-4 decks), 1/3 self-play snapshot.
        policy_key = "snapshot" if (i % 3 == 2) else "anchor"
        blue = HOG26_HERO_IG if seat == 0 else boss_spec
        red = boss_spec if seat == 0 else HOG26_HERO_IG
        deck_pair = [list(blue.cards), list(red.cards)]

        def _make_env(dms: int, _b: DeckSpec = blue, _r: DeckSpec = red, _cl: str = client):
            return make_league4_env(_b, _r, client=_cl, command_delay_ticks=20, decision_ms=dms)

        specs.append({
            "policy_key": policy_key,
            "opp_kind": f"{policy_key}:{boss_name}",
            "dname": boss_name,
            "deck_pair": deck_pair,
            "seat": seat,
            "decision_ms": lane_dms,
            "seed": seed_base + upd * 100 + i,
            "env_factory": _make_env,
        })
    return specs


def save_ckpt(model: torch.nn.Module, template: dict[str, Any], path: Path, meta: dict[str, Any]) -> None:
    ckpt = dict(template)
    ckpt["model_state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    ckpt["stageC_meta"] = meta
    torch.save(ckpt, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-ckpt", default=str(CHAMP_CKPT))
    ap.add_argument("--out-dir", default=str(REAL_DIR))
    ap.add_argument("--client", default=DEFAULT_CLIENT)
    ap.add_argument("--updates", type=int, default=16)
    ap.add_argument("--lanes", type=int, default=24)
    ap.add_argument("--agent-bias", type=float, default=0.50)
    ap.add_argument("--max-sim-seconds", type=float, default=fe.DEFAULT_MAX_SIM_SECONDS)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--kl-coef", type=float, default=0.020)
    ap.add_argument("--kl-floor", type=float, default=0.005)
    ap.add_argument("--balanced-mix", action="store_true")
    ap.add_argument("--lr-actor-max", type=float, default=1.5e-5)
    ap.add_argument("--lr-critic", type=float, default=5.0e-5)
    ap.add_argument("--save-every", type=int, default=4)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args(argv)

    seed_path = Path(args.seed_ckpt).resolve()
    out_dir = Path(args.out_dir).resolve()
    link_dir = LINK_DIR if out_dir == REAL_DIR.resolve() else None
    ensure_dirs(out_dir, link_dir)
    history_path = out_dir / "history.json"

    device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"

    print(
        f"[stageC] START seed={seed_path.name} anchor={seed_path.name} client={args.client} "
        f"updates={args.updates} lanes={args.lanes} agent_bias={args.agent_bias} "
        f"max_sim_s={args.max_sim_seconds} device={device} out={out_dir}",
        flush=True,
    )

    template = torch.load(seed_path, map_location="cpu", weights_only=False)
    seed_sd = template["model_state_dict"]

    model = fe.load_model(device, seed_sd)
    fe.attach_detached_value(model)
    anchor = fe.load_model(device, seed_sd)
    anchor.eval()
    snap_model = fe.load_model(device, seed_sd)
    snap_model.eval()
    snap_name = seed_path.name

    fe.freeze_trunk(model)
    anchor_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    actor_params = [
        p for n, p in model.named_parameters()
        if fe.is_head_param(n) and not fe.is_value_param(n)
    ]
    value_params = [p for n, p in model.named_parameters() if fe.is_value_param(n)]
    opt_critic = torch.optim.Adam(value_params, lr=float(args.lr_critic))
    opt_actor: torch.optim.Adam | None = None

    kl_coef = float(args.kl_coef)
    bad_card_streak = 0
    history: list[dict[str, Any]] = []
    abort_reason: str | None = None

    for upd in range(1, args.updates + 1):
        warmup = upd <= 2
        if warmup:
            lr_actor_now = 0.0
            for p in actor_params:
                p.requires_grad_(False)
        else:
            for p in actor_params:
                p.requires_grad_(True)
            lr_actor_now = actor_lr_at(upd, args.updates, lr_max=float(args.lr_actor_max))
            if opt_actor is None:
                opt_actor = torch.optim.Adam(actor_params, lr=lr_actor_now)
            for g in opt_actor.param_groups:
                g["lr"] = lr_actor_now

        # Alternate active League-4 opponent bias: 0.50 (balanced) / 0.80 (aggressive punish).
        opp_bias = 0.50 if (upd % 2 == 1) else 0.80
        specs = build_specs(upd, int(args.lanes), args.client, balanced_mix=bool(args.balanced_mix))
        profile: dict[str, float] = {}
        print(
            f"[stageC] upd{upd}/{args.updates} phase={'critic_warmup' if warmup else 'full_ppo'} "
            f"lanes={args.lanes} opp_bias={opp_bias:.2f} kl={kl_coef:.5f} "
            f"lr_actor={lr_actor_now:.2e} snap={snap_name}",
            flush=True,
        )

        t0 = time.perf_counter()
        lanes = fe._lockstep_games(
            model,
            agent_mode="sample",
            agent_gate_bias=float(args.agent_bias),
            opp_gate_bias=opp_bias,
            capture=True,
            opp_models={"anchor": anchor, "snapshot": snap_model},
            specs=specs,
            device=device,
            decision_ms=250,
            max_sim_seconds=float(args.max_sim_seconds),
            anchor_model=anchor,
            anchor_shared=True,
            cache_encoded=True,
            profile=profile,
            trunk_dtype=None,
        )
        rollout_s = time.perf_counter() - t0
        episodes = fe.episodes_from_lanes(lanes)
        rates: Counter = Counter()
        wins = sum(1 for l in lanes if l.get("won"))
        ot_games = sum(1 for l in lanes if int(l.get("end_tick", l.get("ticks", 0)) or 0) > 3620)
        for l in lanes:
            rates.update(l["plays"])
        n_eps = max(1, len(episodes))

        t1 = time.perf_counter()
        anchor_cache = fe._anchor_cache_from_captures(episodes)
        anchor_source = "folded_anchor_shared"
        if anchor_cache is None:
            print("[stageC] WARNING anchor_shared incomplete; fallback replay_anchor_cache5", flush=True)
            anchor_cache = fe.replay_anchor_cache5(anchor, episodes, device, int(args.chunk))
            anchor_source = "replay_fallback"

        met = fe.ppo_update4(
            model,
            episodes,
            opt_actor if opt_actor is not None else opt_critic,
            opt_critic,
            anchor_cache,
            device=device,
            warmup=warmup,
            actor_params=actor_params,
            value_params=value_params,
            chunk=int(args.chunk),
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
            profile_out=profile,
        )
        update_s = time.perf_counter() - t1

        t_drift = fe.trunk_drift_vs(model, anchor_sd)
        max_kl = max_anchor_kl(met)
        fb_g = round(rates.get("Fireball", 0) / n_eps, 2)
        cn_g = round(rates.get("Cannon", 0) / n_eps, 2)
        hg_g = round(rates.get("HogRider", 0) / n_eps, 2)
        nan_trips = int(met.get("nan_trips", 0))
        kl_next = adapt_kl(kl_coef, max_kl, kl_floor=float(args.kl_floor)) if not warmup else kl_coef

        rec = {
            "update": upd,
            "phase": "critic_warmup" if warmup else "full_ppo",
            "opp_bias": opp_bias,
            "wins": wins,
            "games": len(lanes),
            "wr": round(wins / max(1, len(lanes)), 3),
            "ot_games": ot_games,
            "fb_per_g": fb_g,
            "cannon_per_g": cn_g,
            "hog_per_g": hg_g,
            "kl_coef": round(kl_coef, 6),
            "kl_next": round(kl_next, 6),
            "max_anchor_kl": round(max_kl, 6),
            "anchor_source": anchor_source,
            "trunk_drift": float(t_drift),
            "nan_trips": nan_trips,
            "lr_actor": lr_actor_now,
            "rollout_s": round(rollout_s, 1),
            "update_s": round(update_s, 1),
            "total_s": round(rollout_s + update_s, 1),
            "rss_mb": round(fe.rss_mb(), 0),
        }
        history.append(rec)
        history_path.write_text(
            json.dumps({"seed": str(seed_path), "client": args.client, "abort": abort_reason, "history": history}, indent=2) + "\n"
        )
        print(
            f"[stageC] upd{upd} DONE wr={wins}/{len(lanes)} ({100*rec['wr']:.1f}%) ot={ot_games} "
            f"FB={fb_g} CN={cn_g} HG={hg_g} maxKL={max_kl:.4f} drift={t_drift:.1f} "
            f"nan={nan_trips} time={rec['total_s']:.1f}s (roll={rollout_s:.1f}s upd={update_s:.1f}s)",
            flush=True,
        )

        # Safety aborts.
        if nan_trips > 0:
            abort_reason = f"nan_trips={nan_trips} at upd{upd}"
        elif float(t_drift) != 0.0:
            abort_reason = f"trunk_drift={t_drift} at upd{upd}"
        elif met.get("abort"):
            abort_reason = f"ppo_abort={met.get('abort')} at upd{upd}"
        elif not warmup and _card_bad(fb_g, cn_g, hg_g):
            bad_card_streak += 1
            if bad_card_streak >= 2:
                abort_reason = f"card_health_streak FB={fb_g} CN={cn_g} HG={hg_g} at upd{upd}"
        else:
            bad_card_streak = 0

        if abort_reason is not None:
            print(f"[stageC] ABORT: {abort_reason}", flush=True)
            break

        kl_coef = kl_next
        if upd % int(args.save_every) == 0 or upd == args.updates:
            ckpt_path = out_dir / f"upd_{upd:03d}.pt"
            save_ckpt(model, template, ckpt_path, rec)
            print(f"[stageC] saved {ckpt_path.name}", flush=True)
            if not warmup:
                snap_model.load_state_dict({k: v.to(device) for k, v in model.state_dict().items()}, strict=True)
                snap_model.eval()
                snap_name = ckpt_path.name

    history_path.write_text(
        json.dumps({"seed": str(seed_path), "client": args.client, "abort": abort_reason, "history": history}, indent=2) + "\n"
    )
    print(f"[stageC] FINISHED updates_done={len(history)} abort={abort_reason} out={out_dir}", flush=True)
    return 0 if abort_reason is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
