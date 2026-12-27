"""Stage D League-4 KL-anchored PPO with unfrozen ``lstm_core`` + heads.

Warm-starts AND KL-anchors to the current live champion
``artifacts/Everlight_stageC3_tight/upd_012.pt`` (STRICTLY READ-ONLY).

Why Stage D:
  * In ALL prior runs (Stage B, Stage C, C2, C3, C4), ``lstm_core`` (4.72M
    params, 27.1% of the network — responsible for Overtime flow, elixir/cycle
    tracking, and push timing) was completely frozen.
  * Stage D keeps all spatial/relation/card/event/action encoders strictly
    frozen (``encoder_drift == 0.0``) and unfreezes ``lstm_core.`` alongside
    the policy/value heads using differential learning rates and a tight KL
    anchor inside our accurate 500ms 16-deck League-4 simulator.
  * Crucially passes ``use_cached_trunk=False`` to ``fe.ppo_update4`` so real
    gradients flow through ``torch._VF.lstm`` on every PPO chunk.

Usage::

    # 1-update smoke test
    .venv/bin/python -m hog26.stageD_lstm --updates 1 --lanes 8 --max-sim-seconds 90 --out-dir artifacts/Everlight_stageD_smoke

    # Full 12-update training run
    caffeinate -i .venv/bin/python -m hog26.stageD_lstm --updates 12 --lanes 32 --balanced-mix --kl-coef 0.10 --kl-floor 0.06
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch

import hog26.finetune_everlight as fe
from hog26.league4_sim import DEFAULT_CLIENT
from hog26.stageC_league4 import (
    _card_bad,
    adapt_kl,
    build_specs,
    ensure_dirs,
    max_anchor_kl,
)

ROOT = fe.ROOT
CHAMP_CKPT = ROOT / "artifacts" / "Everlight_stageC3_tight" / "upd_012.pt"
REAL_DIR = ROOT / "artifacts" / "Everlight_stageD_lstm"
LINK_DIR = ROOT / "artifacts" / "stageD_lstm"

LSTM_PREFIX = "lstm_core."


def is_lstm_param(name: str) -> bool:
    return name.startswith(LSTM_PREFIX)


def freeze_encoders_keep_heads_and_lstm(model: torch.nn.Module) -> dict[str, int]:
    """Freeze every encoder; leave ``HEAD_TRAINABLE_PREFIXES`` + ``lstm_core.`` trainable."""
    counts = {
        "total": 0,
        "actor_heads": 0,
        "value_heads": 0,
        "lstm_core": 0,
        "frozen_encoders": 0,
    }
    for n, p in model.named_parameters():
        counts["total"] += p.numel()
        if fe.is_value_param(n):
            counts["value_heads"] += p.numel()
            p.requires_grad_(True)
        elif fe.is_head_param(n):
            counts["actor_heads"] += p.numel()
            p.requires_grad_(True)
        elif is_lstm_param(n):
            counts["lstm_core"] += p.numel()
            p.requires_grad_(True)
        else:
            counts["frozen_encoders"] += p.numel()
            p.requires_grad_(False)
    return counts


def drift_vs(model: torch.nn.Module, ref_sd: dict[str, torch.Tensor]) -> tuple[float, float, float]:
    """Return ``(encoder_drift, lstm_drift, head_drift)`` max |delta|."""
    enc_d = 0.0
    lstm_d = 0.0
    head_d = 0.0
    msd = model.state_dict()
    for n, _p in model.named_parameters():
        d = float((msd[n].detach().cpu().float() - ref_sd[n].float()).abs().max())
        if fe.is_head_param(n):
            head_d = max(head_d, d)
        elif is_lstm_param(n):
            lstm_d = max(lstm_d, d)
        else:
            enc_d = max(enc_d, d)
    return enc_d, lstm_d, head_d


def cosine_lr(upd: int, total_updates: int, lr_max: float, lr_min: float, warmup_updates: int) -> float:
    if upd <= warmup_updates:
        return 0.0
    if total_updates <= warmup_updates + 1:
        return float(lr_max)
    prog = min(1.0, max(0.0, (upd - (warmup_updates + 1)) / max(1, total_updates - (warmup_updates + 1))))
    return float(lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog)))


def save_ckpt(model: torch.nn.Module, template: dict[str, Any], path: Path, meta: dict[str, Any]) -> None:
    ckpt = dict(template)
    ckpt["model_state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    ckpt["stageD_meta"] = meta
    torch.save(ckpt, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-ckpt", default=str(CHAMP_CKPT))
    ap.add_argument("--out-dir", default=str(REAL_DIR))
    ap.add_argument("--client", default=DEFAULT_CLIENT)
    ap.add_argument("--updates", type=int, default=12)
    ap.add_argument("--warmup-updates", type=int, default=2)
    ap.add_argument("--lanes", type=int, default=32)
    ap.add_argument("--agent-bias", type=float, default=0.50)
    ap.add_argument("--max-sim-seconds", type=float, default=fe.DEFAULT_MAX_SIM_SECONDS)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--kl-coef", type=float, default=0.10)
    ap.add_argument("--kl-floor", type=float, default=0.06)
    ap.add_argument("--balanced-mix", action="store_true")
    ap.add_argument("--lr-actor-max", type=float, default=5.0e-6)
    ap.add_argument("--lr-actor-min", type=float, default=1.5e-6)
    ap.add_argument("--lr-lstm-max", type=float, default=1.5e-6)
    ap.add_argument("--lr-lstm-min", type=float, default=5.0e-7)
    ap.add_argument("--lr-critic", type=float, default=5.0e-5)
    ap.add_argument("--save-every", type=int, default=4)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seed-base", type=int, default=140000)
    args = ap.parse_args(argv)

    seed_path = Path(args.seed_ckpt).resolve()
    out_dir = Path(args.out_dir).resolve()
    link_dir = LINK_DIR if out_dir == REAL_DIR.resolve() else None
    ensure_dirs(out_dir, link_dir)
    history_path = out_dir / "history.json"

    device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"

    template = torch.load(seed_path, map_location="cpu", weights_only=False)
    seed_sd = template["model_state_dict"]

    model = fe.load_model(device, seed_sd)
    fe.attach_detached_value(model)
    anchor = fe.load_model(device, seed_sd)
    anchor.eval()
    snap_model = fe.load_model(device, seed_sd)
    snap_model.eval()
    snap_name = seed_path.name

    census = freeze_encoders_keep_heads_and_lstm(model)
    anchor_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    actor_head_params = [
        p for n, p in model.named_parameters()
        if fe.is_head_param(n) and not fe.is_value_param(n)
    ]
    lstm_params = [
        p for n, p in model.named_parameters()
        if is_lstm_param(n)
    ]
    actor_all_params = actor_head_params + lstm_params
    value_params = [p for n, p in model.named_parameters() if fe.is_value_param(n)]

    opt_critic = torch.optim.Adam(value_params, lr=float(args.lr_critic))
    opt_actor: torch.optim.Adam | None = None

    print(
        f"[stageD] START seed={seed_path.name} client={args.client} "
        f"updates={args.updates} warmup={args.warmup_updates} lanes={args.lanes} "
        f"agent_bias={args.agent_bias} kl={args.kl_coef}/{args.kl_floor} "
        f"balanced_mix={bool(args.balanced_mix)} device={device} "
        f"census={census} out={out_dir}",
        flush=True,
    )

    kl_coef = float(args.kl_coef)
    bad_card_streak = 0
    history: list[dict[str, Any]] = []
    abort_reason: str | None = None

    for upd in range(1, args.updates + 1):
        warmup = upd <= int(args.warmup_updates)
        if warmup:
            lr_head_now = 0.0
            lr_lstm_now = 0.0
            for p in actor_all_params:
                p.requires_grad_(False)
        else:
            for p in actor_all_params:
                p.requires_grad_(True)
            lr_head_now = cosine_lr(upd, args.updates, float(args.lr_actor_max), float(args.lr_actor_min), int(args.warmup_updates))
            lr_lstm_now = cosine_lr(upd, args.updates, float(args.lr_lstm_max), float(args.lr_lstm_min), int(args.warmup_updates))
            if opt_actor is None:
                opt_actor = torch.optim.Adam([
                    {"params": actor_head_params, "lr": lr_head_now},
                    {"params": lstm_params, "lr": lr_lstm_now},
                ])
            else:
                opt_actor.param_groups[0]["lr"] = lr_head_now
                opt_actor.param_groups[1]["lr"] = lr_lstm_now

        opp_bias = 0.50 if (upd % 2 == 1) else 0.80
        specs = build_specs(
            upd, int(args.lanes), args.client,
            seed_base=int(args.seed_base),
            balanced_mix=bool(args.balanced_mix),
        )
        profile: dict[str, float] = {}
        print(
            f"[stageD] upd{upd}/{args.updates} phase={'critic_warmup' if warmup else 'lstm_ppo'} "
            f"lanes={args.lanes} opp_bias={opp_bias:.2f} kl={kl_coef:.5f} "
            f"lr_head={lr_head_now:.2e} lr_lstm={lr_lstm_now:.2e} snap={snap_name}",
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
            decision_ms=500,
            max_sim_seconds=float(args.max_sim_seconds),
            anchor_model=anchor,
            anchor_shared=True,
            cache_encoded=False,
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
            print("[stageD] WARNING anchor_shared incomplete; fallback replay_anchor_cache5", flush=True)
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
            actor_params=actor_all_params,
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
            use_cached_trunk=False,
            profile_out=profile,
        )
        update_s = time.perf_counter() - t1

        enc_drift, lstm_drift, head_drift = drift_vs(model, anchor_sd)
        max_kl = max_anchor_kl(met)
        fb_g = round(rates.get("Fireball", 0) / n_eps, 2)
        cn_g = round(rates.get("Cannon", 0) / n_eps, 2)
        hg_g = round(rates.get("HogRider", 0) / n_eps, 2)
        nan_trips = int(met.get("nan_trips", 0))
        kl_next = adapt_kl(kl_coef, max_kl, kl_floor=float(args.kl_floor)) if not warmup else kl_coef

        rec = {
            "update": upd,
            "phase": "critic_warmup" if warmup else "lstm_ppo",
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
            "encoder_drift": float(enc_drift),
            "lstm_drift": float(lstm_drift),
            "head_drift": float(head_drift),
            "nan_trips": nan_trips,
            "lr_head": lr_head_now,
            "lr_lstm": lr_lstm_now,
            "rollout_s": round(rollout_s, 1),
            "update_s": round(update_s, 1),
            "total_s": round(rollout_s + update_s, 1),
            "rss_mb": round(fe.rss_mb(), 0),
        }
        history.append(rec)
        history_path.write_text(
            json.dumps({
                "seed": str(seed_path),
                "client": args.client,
                "abort": abort_reason,
                "census": census,
                "history": history,
            }, indent=2) + "\n"
        )
        print(
            f"[stageD] upd{upd} DONE wr={wins}/{len(lanes)} ({100*rec['wr']:.1f}%) ot={ot_games} "
            f"FB={fb_g} CN={cn_g} HG={hg_g} maxKL={max_kl:.4f} "
            f"encD={enc_drift:.1e} lstmD={lstm_drift:.2e} headD={head_drift:.2e} "
            f"nan={nan_trips} time={rec['total_s']:.1f}s (roll={rollout_s:.1f}s upd={update_s:.1f}s)",
            flush=True,
        )

        # Safety aborts.
        if nan_trips > 0:
            abort_reason = f"nan_trips={nan_trips} at upd{upd}"
        elif float(enc_drift) != 0.0:
            abort_reason = f"encoder_drift={enc_drift} at upd{upd}"
        elif met.get("abort"):
            abort_reason = f"ppo_abort={met.get('abort')} at upd{upd}"
        elif not warmup and _card_bad(fb_g, cn_g, hg_g):
            bad_card_streak += 1
            if bad_card_streak >= 2:
                abort_reason = f"card_health_streak FB={fb_g} CN={cn_g} HG={hg_g} at upd{upd}"
        else:
            bad_card_streak = 0

        if abort_reason is not None:
            print(f"[stageD] ABORT: {abort_reason}", flush=True)
            break

        kl_coef = kl_next
        if upd % int(args.save_every) == 0 or upd == args.updates:
            ckpt_path = out_dir / f"upd_{upd:03d}.pt"
            save_ckpt(model, template, ckpt_path, rec)
            print(f"[stageD] saved {ckpt_path.name}", flush=True)
            if not warmup:
                snap_model.load_state_dict({k: v.to(device) for k, v in model.state_dict().items()}, strict=True)
                snap_model.eval()
                snap_name = ckpt_path.name

    history_path.write_text(
        json.dumps({
            "seed": str(seed_path),
            "client": args.client,
            "abort": abort_reason,
            "census": census,
            "history": history,
        }, indent=2) + "\n"
    )
    print(f"[stageD] FINISHED updates_done={len(history)} abort={abort_reason} out={out_dir}", flush=True)
    return 0 if abort_reason is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
