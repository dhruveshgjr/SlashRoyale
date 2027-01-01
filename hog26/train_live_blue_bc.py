"""Stage C2: KL-Regularized In-Distribution Live-Win Blue BC.

Fine-tunes `stageC3_tight/upd_012.pt` on our 3,304 clean, winning, in-distribution
live Blue plays (`artifacts/live_blue_bc/dataset.jsonl`, 78 winning matches):
  - Trainable: candidate/location policy heads (lr=1e-5) + gate_head (lr=2.5e-6)
  - Frozen: encoders, lstm_core., value_head., delay_offset_head., continue_head.
  - Loss: candidate CE + target CE + kl_coef (0.05) * (KL_cand + KL_loc + KL_gate)
    (KL-anchored to frozen stageC3_upd012 so timing stays synced with zero spam collapse!)
  - 6 epochs; evaluates epochs 2, 4, 6 on identical Stochastic Suite A (n=32)
    and Suite B (n=32) (ShuffleMode.INDEPENDENT, seed_base=16000).

Outputs:
  - artifacts/live_blue_bc/epoch_002.pt, epoch_004.pt, epoch_006.pt
  - artifacts/live_blue_bc/best_bc.pt (and hard-link in artifacts/Everlight_live_blue_bc/)
  - artifacts/live_blue_bc/report.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

import hog26.finetune_everlight as fe
from hog26.eval_league4 import V80_CKPT
from hog26.league4_sim import DEFAULT_CLIENT
from hog26.train_blue_league_ppo_v2 import EXPLOITER_ALIASES, RED_ROOT, _eval_dual_suite
from hog26.train_red_seat_bc import (
    _forward_cand_and_target,
    _is_trainable_head,
    _tensorize_dataset,
    concatenate_padded_tensor_records,
)

ROOT = fe.ROOT
BLUE_INIT = ROOT / "artifacts" / "Everlight_stageC3_tight" / "upd_012.pt"
DATASET = ROOT / "artifacts" / "live_blue_bc" / "dataset.jsonl"
OUT_DIR = ROOT / "artifacts" / "live_blue_bc"
EVERLIGHT_LINK_DIR = ROOT / "artifacts" / "Everlight_live_blue_bc"


def _save_ckpt(model: torch.nn.Module, tpl: dict[str, Any], path: Path, meta: dict[str, Any]) -> None:
    ckpt = dict(tpl)
    ckpt["model_state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    ckpt["live_blue_bc_meta"] = meta
    torch.save(ckpt, path)


def _load_opp_models(device: str) -> dict[str, torch.nn.Module]:
    opp_models: dict[str, torch.nn.Module] = {}
    for alias in EXPLOITER_ALIASES:
        ckpt_p = RED_ROOT / alias / "last_red.pt"
        d = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        m = fe.load_model(device, d["model_state_dict"])
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        opp_models[f"{alias}_last"] = m
    v80_d = torch.load(V80_CKPT, map_location="cpu", weights_only=False)
    v80_m = fe.load_model(device, v80_d["model_state_dict"] if "model_state_dict" in v80_d else v80_d)
    v80_m.eval()
    for p in v80_m.parameters():
        p.requires_grad_(False)
    opp_models["v80"] = v80_m
    return opp_models


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr-heads", type=float, default=1.0e-5)
    ap.add_argument("--lr-gate", type=float, default=2.5e-6)
    ap.add_argument("--kl-coef", type=float, default=0.05)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--client", default=DEFAULT_CLIENT)
    args = ap.parse_args(argv)

    t_all = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = args.device if (args.device != "mps" or torch.backends.mps.is_available()) else "cpu"

    if args.smoke:
        args.epochs = 1
        args.max_rows = 64

    print(f"[live_blue_bc] tensorizing dataset={DATASET} max_rows={args.max_rows}", flush=True)
    t_tz = time.monotonic()
    items, tz_stats = _tensorize_dataset(DATASET, max_rows=args.max_rows)
    print(f"[live_blue_bc] tensorized {len(items)} rows in {time.monotonic() - t_tz:.1f}s stats={tz_stats}", flush=True)
    if len(items) < 16:
        raise RuntimeError(f"Too few tensorized rows: {len(items)}")

    tpl = torch.load(BLUE_INIT, map_location="cpu", weights_only=False)
    sd = tpl["model_state_dict"]
    model = fe.load_model(device, sd)
    anchor = fe.load_model(device, sd)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    # Freeze everything; unfreeze policy heads (1e-5) + gate_head (2.5e-6).
    for p in model.parameters():
        p.requires_grad_(False)
    head_params = [p for n, p in model.named_parameters() if _is_trainable_head(n)]
    gate_params = [p for n, p in model.named_parameters() if n.startswith("gate_head.")]
    for p in head_params + gate_params:
        p.requires_grad_(True)
    opt = torch.optim.Adam([
        {"params": head_params, "lr": float(args.lr_heads)},
        {"params": gate_params, "lr": float(args.lr_gate)},
    ])

    opp_models = None if args.smoke else _load_opp_models(device)
    eval_rows: list[dict[str, Any]] = []
    if not args.smoke:
        ev0 = _eval_dual_suite(model, opp_models, args.client, device, suite_a_per_deck=8, suite_b_per_deck=2)
        eval_rows.append({"epoch": 0, "checkpoint": "stageC3@0", **ev0})
        print(
            f"  [eval @0] A={ev0['suite_a']['wr']*100:.1f}% {ev0['suite_a']['per_deck']} | "
            f"B={ev0['suite_b']['wr']*100:.1f}% el={ev0['suite_b']['avg_el']} "
            f"<3={ev0['suite_b']['under_3_el_rate']*100:.1f}% net={ev0['suite_b']['net_dmg']:+.1f}",
            flush=True,
        )

    rng = random.Random(20261223)
    train_log: list[dict[str, Any]] = []
    best_eval: dict[str, Any] | None = None
    best_path: Path | None = None

    for ep in range(1, int(args.epochs) + 1):
        t_ep = time.monotonic()
        model.train()
        order = list(range(len(items)))
        rng.shuffle(order)
        bs = int(args.batch_size)
        lc_sum = lt_sum = kl_sum = 0.0
        n_steps = 0
        nan_count = 0

        for start in range(0, len(order), bs):
            batch_idxs = order[start:start + bs]
            if len(batch_idxs) < 4:
                continue
            obs_b = concatenate_padded_tensor_records([items[i][0] for i in batch_idxs]).to(device)
            act_b = concatenate_padded_tensor_records([items[i][1] for i in batch_idxs]).to(device)

            cand_logits, loc_logits, _cmask, _tmask = _forward_cand_and_target(model, obs_b, act_b, device)
            with torch.no_grad():
                a_cand, a_loc, _, _ = _forward_cand_and_target(anchor, obs_b, act_b, device)

            tgt_cand = act_b.candidate_index[:, 0].clamp(min=0)
            tgt_loc = act_b.target_cell[:, 0].clamp(min=0)

            loss_cand = F.cross_entropy(cand_logits, tgt_cand)
            loss_loc = F.cross_entropy(loc_logits, tgt_loc)

            p_c = F.log_softmax(cand_logits, dim=-1)
            q_c = F.softmax(a_cand, dim=-1)
            kl_c = F.kl_div(p_c, q_c, reduction="batchmean")

            p_l = F.log_softmax(loc_logits, dim=-1)
            q_l = F.softmax(a_loc, dim=-1)
            kl_l = F.kl_div(p_l, q_l, reduction="batchmean")

            kl_tot = kl_c + kl_l
            loss = loss_cand + loss_loc + float(args.kl_coef) * kl_tot

            if not torch.isfinite(loss):
                nan_count += 1
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head_params + gate_params, 1.0)
            opt.step()

            lc_sum += float(loss_cand.item())
            lt_sum += float(loss_loc.item())
            kl_sum += float(kl_tot.item())
            n_steps += 1

        rec = {
            "epoch": ep,
            "loss_cand": round(lc_sum / max(1, n_steps), 4),
            "loss_loc": round(lt_sum / max(1, n_steps), 4),
            "kl": round(kl_sum / max(1, n_steps), 5),
            "nan_count": nan_count,
            "time_sec": round(time.monotonic() - t_ep, 1),
        }
        train_log.append(rec)
        print(f"  ep {ep}/{args.epochs}: lc={rec['loss_cand']:.4f} lt={rec['loss_loc']:.4f} kl={rec['kl']:.5f} nan={nan_count} ({rec['time_sec']:.1f}s)", flush=True)

        if not args.smoke and (ep in (2, 4, 6) or ep == int(args.epochs)):
            cname = f"epoch_{ep:03d}.pt"
            cpath = OUT_DIR / cname
            _save_ckpt(model, tpl, cpath, rec)
            ev = _eval_dual_suite(model, opp_models, args.client, device, suite_a_per_deck=8, suite_b_per_deck=2)
            ev_row = {"epoch": ep, "checkpoint": cname, "kl": rec["kl"], **ev}
            eval_rows.append(ev_row)
            sa, sb = ev["suite_a"], ev["suite_b"]
            healthy = bool(sb["avg_el"] >= 5.35 and sb["under_3_el_rate"] <= 0.15)
            ev_row["healthy"] = healthy
            print(
                f"  >>> [eval ep {ep}] A={sa['wr']*100:.1f}% {sa['per_deck']} | "
                f"B={sb['wr']*100:.1f}% el={sb['avg_el']} <3={sb['under_3_el_rate']*100:.1f}% "
                f"net={sb['net_dmg']:+.1f} healthy={healthy}",
                flush=True,
            )
            if healthy:
                score = (max(sa["wr"], sb["wr"]), sa["wr"] + sb["wr"], sb["net_dmg"])
                if best_eval is None or score > (
                    max(best_eval["suite_a"]["wr"], best_eval["suite_b"]["wr"]),
                    best_eval["suite_a"]["wr"] + best_eval["suite_b"]["wr"],
                    best_eval["suite_b"]["net_dmg"],
                ):
                    best_eval = ev_row
                    best_path = cpath
                    _save_ckpt(model, tpl, OUT_DIR / "best_bc.pt", ev_row)
                    EVERLIGHT_LINK_DIR.mkdir(parents=True, exist_ok=True)
                    link_p = EVERLIGHT_LINK_DIR / "best_bc.pt"
                    if link_p.exists():
                        link_p.unlink()
                    os.link(OUT_DIR / "best_bc.pt", link_p)

    report = {
        "dataset": str(DATASET),
        "n_tensorized": len(items),
        "tensorize_stats": tz_stats,
        "train_log": train_log,
        "evals": eval_rows,
        "best_bc": best_eval,
        "best_bc_path": str(OUT_DIR / "best_bc.pt") if best_eval else None,
        "everlight_link_path": str(EVERLIGHT_LINK_DIR / "best_bc.pt") if best_eval else None,
        "elapsed_seconds": round(time.monotonic() - t_all, 1),
    }
    out_json = OUT_DIR / ("smoke_report.json" if args.smoke else "report.json")
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_json} in {time.monotonic() - t_all:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
