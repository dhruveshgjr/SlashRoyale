"""Task 10: Stage E redo — head-only BC from 240 hardest-matchup pro replays.

Fixes the original Stage E bankruptcy failure:
  - Init: artifacts/Everlight_stageC3_tight/upd_012.pt
  - Frozen: ALL encoders, lstm_core., gate_head., value_head.,
    delay_offset_head., continue_head.
  - Trainable (17 tensors): candidate_query, candidate_key, location_condition,
    location_film, location_key, location_query, no_target_embedding.
  - gate_act_weight = 1.0 (not 8.0), NO gate loss, NO value loss.
  - KL anchor to stageC3 candidate + target distributions (kl_coef=0.15).
  - Eval: 32 games/epoch vs v80 + MatchSetup.elixir_milli=[6000, 7000].

Outputs:
  - artifacts/Everlight_stageE_redo/epoch_001.pt ... _003.pt
  - artifacts/stageE_redo/eval.json

Usage:
    # 64-row smoke test
    .venv/bin/python -m hog26.train_stage_e_redo --max-matches 8 --max-rows 64 --epochs 1 --skip-eval

    # Full run (240 pro replays, 3 epochs + 3x32 eval vs v80+elixir+1)
    .venv/bin/python -m hog26.train_stage_e_redo --workers 6
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import io
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

import hog26.finetune_everlight as fe
from hog26.diag_matchup_profile import classify_archetype
from hog26.diag_red_handicap import LOSS_DRIVER_ARCHS, _make_handicap_mutator, _wilson90
from hog26.eval_league4 import V80_CKPT, _enc_action, _tower_hp_sum, build_suite
from hog26.firstlight_bridge import FirstLightBridge
from hog26.fl_tournament import state_to_frame
from hog26.league4_sim import (
    DEFAULT_CLIENT,
    DEFAULT_COMMAND_DELAY_TICKS,
    HOG26_HERO_IG,
    LEAGUE4_BOSS_DECKS,
    DeckSpec,
    make_league4_env,
)
from hog26.stageE_bc import load_vanguard_payloads, replay_to_il_episode
from hog26.train_red_seat_bc import _forward_cand_and_target, _is_trainable_head

_FL_ROOT = str(fe.ROOT / "refs" / "FirstLight_CR_yes_delay")
if _FL_ROOT not in sys.path:
    sys.path.insert(0, _FL_ROOT)

from native_runner.training.v4.tensors import GATE_ACT, concatenate_padded_tensor_records

ROOT = fe.ROOT
DEFAULT_CHAMP = ROOT / "artifacts" / "Everlight_stageC3_tight" / "upd_012.pt"
DEFAULT_CKPT_DIR = ROOT / "artifacts" / "Everlight_stageE_redo"
DEFAULT_OUT_JSON = ROOT / "artifacts" / "stageE_redo" / "eval.json"

STAGE_C3_LOSS_DRIVERS = {"Goblin Drill": 0.375, "Graveyard": 0.0, "Log Bait": 0.0, "Sparky": 0.50}
BASELINES = {
    "stageC3_v80_elixir_plus1_task5": {
        "sim_wr": 0.500,
        "n_games": 64,
        "avg_el": 5.856,
        "loss_driver_wr_vector": STAGE_C3_LOSS_DRIVERS,
    },
    "best_league2_v80_elixir_plus1_task6": {
        "sim_wr": 0.5625,
        "n_games": 64,
        "live_wr": 0.475,
        "overrate_pp": 8.75,
        "loss_driver_wr_vector": {"Goblin Drill": 0.50, "Graveyard": 0.0, "Log Bait": 0.50, "Sparky": 0.50},
    },
    "stageC4_v80_elixir_plus1_task6": {
        "sim_wr": 0.375,
        "n_games": 64,
        "note": "correctly rejected",
    },
    "live_stageC3_n35": {
        "wr": 0.486,
        "loss_driver_wr_vector": {"Goblin Drill": 0.0, "Graveyard": 0.0, "Log Bait": 0.0, "Sparky": 0.286},
    },
}


def _collect_act_items(max_matches: int, client: str, max_rows: int | None = None) -> tuple[list[tuple[Any, Any]], dict[str, Any]]:
    probe_env = make_league4_env(HOG26_HERO_IG, HOG26_HERO_IG, client=client, command_delay_ticks=20, decision_ms=500)
    cards = probe_env.engine.cards()
    catalogue = frozenset(c.name for c in cards)
    name_to_id = {c.name: int(c.card_id) for c in cards}

    cands = load_vanguard_payloads(max_matches, hard_first=True)
    stats: Counter = Counter()
    items: list[tuple[Any, Any]] = []
    episodes_kept = 0
    for idx, (cand, payload) in enumerate(cands):
        if episodes_kept >= max_matches:
            break
        if max_rows is not None and len(items) >= max_rows:
            break
        ep = replay_to_il_episode(cand, payload, catalogue, name_to_id, client, decision_ms=500, seed=idx, stats=stats)
        if ep is None:
            continue
        episodes_kept += 1
        for obs, act in zip(ep["obs"], ep["acts"]):
            if int(act.gate[0].item()) != GATE_ACT:
                continue
            if int(act.candidate_index[0, 0].item()) < 0 or int(act.target_cell[0, 0].item()) < 0:
                continue
            items.append((obs, act))
            if max_rows is not None and len(items) >= max_rows:
                break
        if episodes_kept % 40 == 0 or episodes_kept == max_matches:
            print(f"  replay progress kept={episodes_kept}/{max_matches} act_rows={len(items)}", flush=True)
    return items, {"episodes_kept": episodes_kept, "act_rows": len(items), **dict(stats)}


def _eval_game_elixir_plus1(task: dict[str, Any]) -> dict[str, Any]:
    blue_ckpt = str(task["blue_ckpt"])
    seat = int(task["seat"])
    opp_seat = 1 - seat
    opp_bias = float(task["opp_bias"])
    boss_name = str(task["deck"])
    boss_spec: DeckSpec = LEAGUE4_BOSS_DECKS[boss_name]
    blue_deck = HOG26_HERO_IG if seat == 0 else boss_spec
    red_deck = boss_spec if seat == 0 else HOG26_HERO_IG
    decision_ms = int(task["decision_ms"])
    client = str(task["client"])
    max_steps = int(math.ceil(315_000 / decision_ms))

    env = make_league4_env(blue_deck, red_deck, client=client, command_delay_ticks=DEFAULT_COMMAND_DELAY_TICKS, decision_ms=decision_ms)
    # MatchSetup.elixir_milli=[6000, 7000] (red +1 elixir)
    env.state_mutator = _make_handicap_mutator(env.state_mutator, opp_seat, "start_elixir", 1.0)
    env.reset(seed=int(task["seed"]))

    me = FirstLightBridge(blue_ckpt, team=seat, gate_bias=0.50, anti_leak_ticks=40, bridge_defense_ticks=0, counter_efficiency=False)
    opp = FirstLightBridge(V80_CKPT, team=opp_seat, gate_bias=opp_bias, anti_leak_ticks=40, bridge_defense_ticks=0, counter_efficiency=False)

    el_sum = 0.0
    ticks_total = ticks_low3 = 0
    hp0_me = hp0_opp = None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            me.reset()
            opp.reset()
            for _ in range(max_steps):
                st = env.battle_state
                if hp0_me is None:
                    hp0_me = _tower_hp_sum(st, seat)
                    hp0_opp = _tower_hp_sum(st, opp_seat)
                if st.game_over:
                    break
                fr_me = state_to_frame(env, st, seat)
                fr_opp = state_to_frame(env, st, opp_seat)
                if st.tick >= 120:
                    el = float(st.players[seat].elixir_milli) / 1000.0
                    ticks_total += 1
                    el_sum += el
                    if el < 3.0:
                        ticks_low3 += 1
                pm = me.step(fr_me)
                po = opp.step(fr_opp)
                am = _enc_action(env, pm, seat)
                ao = _enc_action(env, po, opp_seat)
                if pm is not None:
                    me.sent(True)
                if po is not None:
                    opp.sent(True)
                env.step({"blue": am, "red": ao} if seat == 0 else {"blue": ao, "red": am})
            st = env.battle_state
            hp1_me = _tower_hp_sum(st, seat)
            hp1_opp = _tower_hp_sum(st, opp_seat)
            net_dmg = ((hp0_opp or 0) - hp1_opp) - ((hp0_me or 0) - hp1_me)
            win = 1 if (st.game_over and int(st.winner) == seat) else 0
    finally:
        me.close()
        opp.close()

    return {
        "deck": boss_name,
        "archetype": classify_archetype(boss_spec.cards),
        "win": win,
        "net_dmg": int(net_dmg),
        "el_sum": el_sum,
        "ticks_total": ticks_total,
        "ticks_low3": ticks_low3,
        "real_ot": int(st.tick) > 3620,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-ckpt", default=str(DEFAULT_CHAMP))
    ap.add_argument("--ckpt-dir", default=str(DEFAULT_CKPT_DIR))
    ap.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    ap.add_argument("--client", default=DEFAULT_CLIENT)
    ap.add_argument("--max-matches", type=int, default=240)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--kl-coef", type=float, default=0.15)
    ap.add_argument("--gate-act-weight", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    ckpt_dir = Path(args.ckpt_dir).resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.out_json).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    device = args.device if (args.device != "mps" or torch.backends.mps.is_available()) else "cpu"

    print(f"[stageE_redo] replaying up to {args.max_matches} hardest-matchup pro replays...", flush=True)
    items, data_stats = _collect_act_items(int(args.max_matches), args.client, max_rows=args.max_rows)
    print(f"[stageE_redo] DATASET READY in {time.monotonic() - t0:.1f}s stats={data_stats}", flush=True)
    if not items:
        print("[stageE_redo] ERROR: 0 ACT rows!", flush=True)
        return 1

    seed_path = Path(args.seed_ckpt).resolve()
    template = torch.load(seed_path, map_location="cpu", weights_only=False)
    seed_sd = template["model_state_dict"]
    model = fe.load_model(device, seed_sd)
    anchor = fe.load_model(device, seed_sd)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    trainable_names: list[str] = []
    trainable_params: list[torch.nn.Parameter] = []
    gate_params: list[tuple[str, torch.nn.Parameter]] = []
    for n, p in model.named_parameters():
        if n.startswith("gate_head."):
            p.requires_grad_(False)
            gate_params.append((n, p))
        elif _is_trainable_head(n):
            p.requires_grad_(True)
            trainable_names.append(n)
            trainable_params.append(p)
        else:
            p.requires_grad_(False)

    assert not any(n.startswith("gate_head.") for n in trainable_names), "gate_head leaked into trainable_names!"
    print(f"[stageE_redo] trainable_tensors={len(trainable_names)} gate_head_frozen={len(gate_params)}", flush=True)

    opt = torch.optim.AdamW(trainable_params, lr=float(args.lr), weight_decay=0.0)
    bs = int(args.batch_size)
    steps_per_epoch = max(1, (len(items) + bs - 1) // bs)
    total_steps = steps_per_epoch * int(args.epochs)
    warmup = min(100, max(1, total_steps // 2))

    def _lr_for(step: int) -> float:
        if step < warmup:
            return float(args.lr) * float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return float(args.lr) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    rng = torch.Generator().manual_seed(20261221)
    training_log: list[dict[str, Any]] = []
    saved_ckpts: list[tuple[str, Path]] = []
    gate_grad_all_none = True
    global_step = 0

    for epoch in range(1, int(args.epochs) + 1):
        t_ep = time.monotonic()
        order = torch.randperm(len(items), generator=rng).tolist()
        sum_lc = sum_lt = sum_kl = 0.0
        n_batches = n_nan = 0
        model.eval()

        for start in range(0, len(order), bs):
            batch_idxs = order[start : start + bs]
            obs_batch = concatenate_padded_tensor_records(tuple(items[i][0] for i in batch_idxs)).to(device)
            act_batch = concatenate_padded_tensor_records(tuple(items[i][1] for i in batch_idxs)).to(device)

            cl, ll, cm, tm = _forward_cand_and_target(model, obs_batch, act_batch, device)
            with torch.no_grad():
                acl, all_, _acm, _atm = _forward_cand_and_target(anchor, obs_batch, act_batch, device)

            tgt_c = act_batch.candidate_index[:, 0].long()
            tgt_l = act_batch.target_cell[:, 0].long()

            loss_c = F.cross_entropy(cl, tgt_c)
            loss_t = F.cross_entropy(ll, tgt_l)

            c_lp = F.log_softmax(cl, dim=-1)
            ac_lp = F.log_softmax(acl, dim=-1)
            kl_c = torch.where(cm, c_lp.exp() * (c_lp - ac_lp), torch.zeros_like(c_lp)).sum(dim=-1).mean()

            l_lp = F.log_softmax(ll, dim=-1)
            al_lp = F.log_softmax(all_, dim=-1)
            if tm is not None:
                kl_t = torch.where(tm, l_lp.exp() * (l_lp - al_lp), torch.zeros_like(l_lp)).sum(dim=-1).mean()
            else:
                kl_t = (l_lp.exp() * (l_lp - al_lp)).sum(dim=-1).mean()
            kl = kl_c + kl_t
            loss = loss_c + loss_t + float(args.kl_coef) * kl

            if not bool(torch.isfinite(loss)):
                n_nan += 1
                opt.zero_grad(set_to_none=True)
                continue

            lr_now = _lr_for(global_step)
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if global_step == 0:
                gate_grad_all_none = all(p.grad is None for _n, p in gate_params)
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            global_step += 1

            sum_lc += float(loss_c.detach().cpu())
            sum_lt += float(loss_t.detach().cpu())
            sum_kl += float(kl.detach().cpu())
            n_batches += 1

        ckpt_name = f"epoch_{epoch:03d}.pt"
        ckpt_path = ckpt_dir / ckpt_name
        out_ckpt = dict(template)
        out_ckpt["model_state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        out_ckpt["stageE_redo_meta"] = {
            "epoch": epoch,
            "gate_act_weight": float(args.gate_act_weight),
            "kl_coef": float(args.kl_coef),
            "lr": float(args.lr),
            "gate_head_frozen": True,
        }
        torch.save(out_ckpt, ckpt_path)
        saved_ckpts.append((ckpt_name, ckpt_path))

        row = {
            "epoch": epoch,
            "checkpoint": ckpt_name,
            "batches": n_batches,
            "loss_candidate": round(sum_lc / max(1, n_batches), 4),
            "loss_target": round(sum_lt / max(1, n_batches), 4),
            "kl": round(sum_kl / max(1, n_batches), 4),
            "nan_count": n_nan,
            "time_sec": round(time.monotonic() - t_ep, 1),
        }
        training_log.append(row)
        print(f"  epoch {epoch}: lc={row['loss_candidate']} lt={row['loss_target']} kl={row['kl']} nan={n_nan} ({row['time_sec']}s)", flush=True)

    evals: list[dict[str, Any]] = []
    if not args.skip_eval:
        suite = build_suite(seed_base=12000, decision_ms=500)
        for ckpt_name, ckpt_path in saved_ckpts:
            print(f"[stageE_redo] evaluating {ckpt_name} vs v80+elixir+1 (32 games, {args.workers} workers)...", flush=True)
            tasks = [
                {
                    "blue_ckpt": str(ckpt_path.resolve()),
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
                        print(f"    eval {ckpt_name} {i}/{len(tasks)} ({time.monotonic() - t_ev:.1f}s)", flush=True)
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
                "epoch": ckpt_name,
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
        ship_gate = {
            "crit_wr_ge_55": crit_wr,
            "crit_lt3_el_le_14pct": crit_el,
            "crit_2_loss_drivers_up_10pp": crit_ld,
            "stageE_redo_calibrated": calibrated,
        }
        verdicts = {
            "stageE_redo_calibrated": calibrated,
            "best_epoch": f"{best['epoch']} (WR={best['wr']*100:.1f}%, CI90={best['ci90']}, <3el={best['lt3_el_frac']*100:.1f}%, loss_drivers={best['loss_driver_wr_vector']})",
            "improvement_vs_stageC3_wr": round((best["wr"] - 0.500) * 100.0, 2),
            "improvement_vs_stageC3_loss_drivers": best["delta_vs_stageC3_pp"],
            "gate_head_frozen_confirmed": gate_grad_all_none,
            "recommended_next": "live_validate_top_epoch" if calibrated else "diagnose_bc_generalization",
        }
    else:
        ship_gate = None
        verdicts = {"gate_head_frozen_confirmed": gate_grad_all_none, "note": "eval skipped (--skip-eval)"}

    report = {
        "data_stats": data_stats,
        "trainable_tensors": trainable_names,
        "gate_head_frozen_confirmed": gate_grad_all_none,
        "training": training_log,
        "evals": evals,
        "baselines": BASELINES,
        "ship_gate_check": ship_gate,
        "verdicts": verdicts,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    }
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_json} in {time.monotonic() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
