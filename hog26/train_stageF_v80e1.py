"""Task 11: Stage F — PPO fine-tune stageC3 against v80 + red start_elixir +1.

Mirrors the exact Stage C3 recipe (hog26/stageC_league4.py):
  - Init: artifacts/Everlight_stageC3_tight/upd_012.pt (read-only)
  - Trainable: heads only via fe.freeze_trunk(model) (encoders + LSTM frozen,
    matching Stage C3 exactly).
  - Red seat: frozen v80 general (v15-general-il100-kl5e-2-v80.pt) with
    MatchSetup.elixir_milli=[6000, 7000] (red +1 elixir, the Task 5/6 honest gate).
  - Deck mix: 50% hard archetypes (l4_goblin_drill, l4_gy_huts_poison,
    l4_logbait_ghost_prince, l4_giant_sparky_rage), 50% remaining 12 boss decks.
  - Scale: 12 updates x 32 lanes = 384 full games.
  - Optimizer: lr_actor_max=6e-6, cosine decay; kl_coef=0.08, kl_floor=0.06.
  - Save: upd_004.pt, upd_008.pt, upd_012.pt in artifacts/Everlight_stageF_v80e1/.
  - Eval: automatic 32-game eval per saved checkpoint vs v80 + elixir+1.

Usage:
    # Fast 1-update smoke test
    .venv/bin/python -m hog26.train_stageF_v80e1 --updates 1 --lanes 8 --max-sim-seconds 60 --skip-eval

    # Full run (12 updates x 32 lanes + 3x32 eval)
    .venv/bin/python -m hog26.train_stageF_v80e1 --updates 12 --lanes 32 --workers 6
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

import hog26.finetune_everlight as fe
from hog26.diag_red_handicap import LOSS_DRIVER_ARCHS, _make_handicap_mutator, _wilson90
from hog26.eval_league4 import V80_CKPT, build_suite
from hog26.firstlight_bridge import HOG_DECK_NAMES
from hog26.league4_sim import (
    DEFAULT_CLIENT,
    HOG26_HERO_IG,
    LEAGUE4_BOSS_DECKS,
    DeckSpec,
    make_league4_env,
)
from hog26.stageC_league4 import actor_lr_at, adapt_kl, max_anchor_kl, save_ckpt
from hog26.train_stage_e_redo import BASELINES, STAGE_C3_LOSS_DRIVERS, _eval_game_elixir_plus1

ROOT = fe.ROOT
DEFAULT_SEED = ROOT / "artifacts" / "Everlight_stageC3_tight" / "upd_012.pt"
DEFAULT_CKPT_DIR = ROOT / "artifacts" / "Everlight_stageF_v80e1"
DEFAULT_OUT_JSON = ROOT / "artifacts" / "stageF_v80e1" / "eval.json"

HARD_POOL = (
    "l4_goblin_drill",
    "l4_gy_huts_poison",
    "l4_logbait_ghost_prince",
    "l4_giant_sparky_rage",
)
OTHER_POOL = tuple(k for k in LEAGUE4_BOSS_DECKS if k not in HARD_POOL)


def build_stagef_specs(upd: int, lanes: int, client: str, seed_base: int = 240000) -> list[dict[str, Any]]:
    """50% hard archetypes, 50% remaining boss decks; red seat = v80 + elixir +1."""
    specs: list[dict[str, Any]] = []
    for i in range(lanes):
        if i % 2 == 0:
            boss_name = HARD_POOL[(i // 2 + upd) % len(HARD_POOL)]
        else:
            boss_name = OTHER_POOL[(i // 2 + upd) % len(OTHER_POOL)]
        boss_spec: DeckSpec = LEAGUE4_BOSS_DECKS[boss_name]
        seat = (i + upd) % 2
        opp_seat = 1 - seat
        blue = HOG26_HERO_IG if seat == 0 else boss_spec
        red = boss_spec if seat == 0 else HOG26_HERO_IG

        def _make_env(dms: int, _b: DeckSpec = blue, _r: DeckSpec = red, _cl: str = client, _opp: int = opp_seat):
            env = make_league4_env(_b, _r, client=_cl, command_delay_ticks=20, decision_ms=dms)
            # Honest gate handicap: red starts at 7 elixir (blue starts at 6).
            env.state_mutator = _make_handicap_mutator(env.state_mutator, _opp, "start_elixir", 1.0)
            return env

        specs.append({
            "policy_key": "v80",
            "opp_kind": f"v80_e1:{boss_name}",
            "dname": boss_name,
            "deck_pair": [list(blue.cards), list(red.cards)],
            "seat": seat,
            "decision_ms": 500,
            "seed": seed_base + upd * 100 + i,
            "env_factory": _make_env,
        })
    return specs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-ckpt", default=str(DEFAULT_SEED))
    ap.add_argument("--ckpt-dir", default=str(DEFAULT_CKPT_DIR))
    ap.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    ap.add_argument("--client", default=DEFAULT_CLIENT)
    ap.add_argument("--updates", type=int, default=12)
    ap.add_argument("--lanes", type=int, default=32)
    ap.add_argument("--agent-bias", type=float, default=0.50)
    ap.add_argument("--lr-actor-max", type=float, default=6.0e-6)
    ap.add_argument("--lr-critic", type=float, default=5.0e-5)
    ap.add_argument("--kl-coef", type=float, default=0.08)
    ap.add_argument("--kl-floor", type=float, default=0.06)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--max-sim-seconds", type=float, default=fe.DEFAULT_MAX_SIM_SECONDS)
    ap.add_argument("--save-every", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--device", default="mps")
    args = ap.parse_args(argv)

    t_all = time.monotonic()
    ckpt_dir = Path(args.ckpt_dir).resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.out_json).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    device = args.device if (args.device != "mps" or torch.backends.mps.is_available()) else "cpu"

    seed_path = Path(args.seed_ckpt).resolve()
    template = torch.load(seed_path, map_location="cpu", weights_only=False)
    seed_sd = template["model_state_dict"]
    model = fe.load_model(device, seed_sd)
    # KL anchor = stageC3_tight/upd_012.pt (read-only)
    anchor = fe.load_model(device, seed_sd)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)
    # Red seat opponent = frozen v80 general (NOT trained)
    v80_ckpt = torch.load(V80_CKPT, map_location="cpu", weights_only=False)
    v80_sd = v80_ckpt["model_state_dict"] if "model_state_dict" in v80_ckpt else v80_ckpt
    v80_opp = fe.load_model(device, v80_sd)
    v80_opp.eval()
    for p in v80_opp.parameters():
        p.requires_grad_(False)

    # Confirm Stage C3 freeze recipe: encoders + LSTM frozen, heads trainable.
    fe.freeze_trunk(model)
    actor_params = [
        p for n, p in model.named_parameters()
        if fe.is_head_param(n) and not fe.is_value_param(n)
    ]
    value_params = [p for n, p in model.named_parameters() if fe.is_value_param(n)]
    opt_critic = torch.optim.Adam(value_params, lr=float(args.lr_critic))
    opt_actor: torch.optim.Adam | None = None

    kl_coef = float(args.kl_coef)
    kl_high_streak = 0
    baseline_card_rates: dict[str, float] | None = None
    per_card_collapse_triggered = False
    abort_reason: str | None = None
    training_log: list[dict[str, Any]] = []
    saved_ckpts: list[tuple[str, Path]] = []

    print(
        f"[stageF_v80e1] START seed={seed_path.name} updates={args.updates} lanes={args.lanes} "
        f"lr_max={args.lr_actor_max:.1e} kl={kl_coef} floor={args.kl_floor} device={device}",
        flush=True,
    )

    for upd in range(1, int(args.updates) + 1):
        warmup = upd <= 2
        if warmup:
            lr_actor_now = 0.0
            for p in actor_params:
                p.requires_grad_(False)
        else:
            for p in actor_params:
                p.requires_grad_(True)
            lr_actor_now = actor_lr_at(upd, int(args.updates), lr_max=float(args.lr_actor_max))
            if opt_actor is None:
                opt_actor = torch.optim.Adam(actor_params, lr=lr_actor_now)
            for g in opt_actor.param_groups:
                g["lr"] = lr_actor_now

        opp_bias = 0.50 if (upd % 2 == 1) else 0.80
        specs = build_stagef_specs(upd, int(args.lanes), args.client)
        profile: dict[str, float] = {}

        t0 = time.perf_counter()
        lanes = fe._lockstep_games(
            model,
            agent_mode="sample",
            agent_gate_bias=float(args.agent_bias),
            opp_gate_bias=opp_bias,
            capture=True,
            opp_models={"v80": v80_opp},
            specs=specs,
            device=device,
            decision_ms=500,
            max_sim_seconds=float(args.max_sim_seconds),
            anchor_model=anchor,
            anchor_shared=True,
            cache_encoded=True,
            profile=profile,
            trunk_dtype=None,
        )
        rollout_s = time.perf_counter() - t0
        episodes = fe.episodes_from_lanes(lanes)
        n_eps = max(1, len(episodes))
        wins = sum(1 for l in lanes if l.get("won"))
        rates: Counter = Counter()
        for l in lanes:
            rates.update(l["plays"])
        card_rates = {c: round(rates.get(c, 0) / n_eps, 3) for c in HOG_DECK_NAMES}

        if baseline_card_rates is None:
            baseline_card_rates = {c: max(0.5, v) for c, v in card_rates.items()}

        max_drop_pp = 0.0
        worst_card = ""
        for c, b_val in baseline_card_rates.items():
            cur_val = card_rates.get(c, 0.0)
            drop_pp = (b_val - cur_val) / b_val * 100.0
            if drop_pp > max_drop_pp:
                max_drop_pp = drop_pp
                worst_card = c

        t1 = time.perf_counter()
        anchor_cache = fe._anchor_cache_from_captures(episodes)
        if anchor_cache is None:
            anchor_cache = fe.replay_anchor_cache5(anchor, episodes, device, int(args.chunk))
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

        max_kl = max_anchor_kl(met)
        nan_trips = int(met.get("nan_trips", 0))
        kl_next = adapt_kl(kl_coef, max_kl, kl_floor=float(args.kl_floor)) if not warmup else kl_coef

        rec = {
            "update": upd,
            "phase": "critic_warmup" if warmup else "full_ppo",
            "opp_bias": opp_bias,
            "wins": wins,
            "games": len(lanes),
            "wr": round(wins / max(1, len(lanes)), 4),
            "kl_coef": round(kl_coef, 5),
            "max_kl": round(max_kl, 6),
            "nan_count": nan_trips,
            "max_card_collapse_pp": round(max_drop_pp, 1),
            "worst_card": worst_card,
            "card_rates": card_rates,
            "time_sec": round(rollout_s + update_s, 1),
        }
        training_log.append(rec)
        print(
            f"  upd {upd:2d}/{args.updates}: wr={wins}/{len(lanes)} ({rec['wr']*100:.1f}%) "
            f"kl={rec['max_kl']:.5f} nan={nan_trips} maxDrop={rec['max_card_collapse_pp']:.1f}pp ({worst_card}) "
            f"({rec['time_sec']:.1f}s)",
            flush=True,
        )

        if upd % int(args.save_every) == 0 or upd == int(args.updates):
            cname = f"upd_{upd:03d}.pt"
            cpath = ckpt_dir / cname
            save_ckpt(model, template, cpath, rec)
            saved_ckpts.append((cname, cpath))

        # Safety abort checks.
        if nan_trips > 0:
            abort_reason = f"nan_count={nan_trips} at upd {upd}"
            break
        if max_kl > 0.5:
            kl_high_streak += 1
            if kl_high_streak >= 2:
                abort_reason = f"kl > 0.5 for 2 consecutive updates at upd {upd}"
                break
        else:
            kl_high_streak = 0
        if not warmup and max_drop_pp > 50.0:
            per_card_collapse_triggered = True
            abort_reason = f"card collapse >50% on {worst_card} ({max_drop_pp:.1f}%) at upd {upd}"
            break

        kl_coef = kl_next

    evals: list[dict[str, Any]] = []
    if not args.skip_eval and saved_ckpts:
        suite = build_suite(seed_base=12000, decision_ms=500)
        for cname, cpath in saved_ckpts:
            print(f"[stageF_v80e1] evaluating {cname} vs v80+elixir+1 (32 games, {args.workers} workers)...", flush=True)
            tasks = [
                {
                    "blue_ckpt": str(cpath.resolve()),
                    "seat": int(s["seat"]),
                    "opp_bias": float(s["opp_bias"]),
                    "deck": str(s["deck"]),
                    "seed": int(s["seed"]),
                    "decision_ms": 500,
                    "client": args.client,
                }
                for s in suite
            ]
            t_ev = time.monotonic()
            rows: list[dict[str, Any]] = []
            with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
                for i, r in enumerate(ex.map(_eval_game_elixir_plus1, tasks), 1):
                    rows.append(r)
                    if i % 8 == 0 or i == len(tasks):
                        print(f"    eval {cname} {i}/{len(tasks)} ({time.monotonic() - t_ev:.1f}s)", flush=True)
            n = len(rows)
            w = sum(r["win"] for r in rows)
            wr = w / max(1, n)
            tot_t = max(1, sum(r["ticks_total"] for r in rows))
            avg_el = sum(r["el_sum"] for r in rows) / tot_t
            lt3_frac = sum(r["ticks_low3"] for r in rows) / tot_t
            by_a: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in rows:
                by_a[r["archetype"]].append(r)
            loss_vec = {
                a: round(sum(x["win"] for x in by_a[a]) / max(1, len(by_a[a])), 4)
                for a in LOSS_DRIVER_ARCHS if a in by_a
            }
            delta_vs_c3 = {
                a: round((loss_vec[a] - STAGE_C3_LOSS_DRIVERS[a]) * 100.0, 2)
                for a in loss_vec if a in STAGE_C3_LOSS_DRIVERS
            }
            improved_10pp = sum(1 for d in delta_vs_c3.values() if d >= 10.0)
            evals.append({
                "checkpoint": cname,
                "n_games": n,
                "wins": w,
                "losses": n - w,
                "wr": round(wr, 4),
                "ci90": list(_wilson90(w, n)),
                "avg_el": round(avg_el, 3),
                "lt3_el_frac": round(lt3_frac, 4),
                "net_dmg": round(sum(r["net_dmg"] for r in rows) / max(1, n), 1),
                "ot_count": sum(1 for r in rows if r["real_ot"]),
                "loss_driver_wr_vector": loss_vec,
                "delta_vs_stageC3_pp": delta_vs_c3,
                "loss_drivers_improved_ge_10pp": improved_10pp,
            })

    if evals:
        best = max(evals, key=lambda x: (x["wr"], -x["lt3_el_frac"]))
        crit_wr = best["wr"] >= 0.55
        crit_el = best["lt3_el_frac"] <= 0.14
        crit_ld = best["loss_drivers_improved_ge_10pp"] >= 2
        calibrated = bool(crit_wr and crit_el and crit_ld)
        wrs = [e["wr"] for e in evals]
        monotonic_worse = len(wrs) >= 2 and all(wrs[i] > wrs[i + 1] for i in range(len(wrs) - 1))
        ship_gate = {
            "crit_wr_ge_55": crit_wr,
            "crit_lt3_el_le_14pct": crit_el,
            "crit_2_loss_drivers_up_10pp": crit_ld,
            "stageF_calibrated": calibrated,
            "monotonic_worse": monotonic_worse,
        }
        verdicts = {
            "stageF_calibrated": calibrated,
            "best_checkpoint": f"{best['checkpoint']} (WR={best['wr']*100:.1f}%, CI90={best['ci90']}, <3el={best['lt3_el_frac']*100:.1f}%, loss_drivers={best['loss_driver_wr_vector']})",
            "improvement_vs_stageC3_wr": round((best["wr"] - 0.500) * 100.0, 2),
            "improvement_vs_stageC3_loss_drivers": best["delta_vs_stageC3_pp"],
            "per_card_collapse_triggered": per_card_collapse_triggered,
            "recommended_next": "live_validate_best_checkpoint" if calibrated else "ppo_self_play_red_seat",
        }
    else:
        ship_gate = None
        verdicts = {"abort_reason": abort_reason, "per_card_collapse_triggered": per_card_collapse_triggered, "note": "eval skipped"}

    report = {
        "freeze_recipe": "fe.freeze_trunk(model) — encoders + LSTM frozen, heads trainable (mirrors stageC_league4.py:199)",
        "abort_reason": abort_reason,
        "training": training_log,
        "evals": evals,
        "baselines": BASELINES,
        "ship_gate_check": ship_gate,
        "verdicts": verdicts,
        "elapsed_seconds": round(time.monotonic() - t_all, 1),
    }
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_json} in {time.monotonic() - t_all:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
