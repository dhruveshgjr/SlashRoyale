"""Task 8: Head-only BC fine-tune of v80 from live League-4 opponent plays.

Trains ONLY candidate_query, candidate_key, location_condition, location_film,
location_key, location_query, and no_target_embedding on top of v80.
Freezes ALL encoders, lstm_core., gate_head., value_head., delay_offset_head.,
continue_head.

Outputs:
  - artifacts/red_seat_bc/red_seat_epoch_001.pt ... _003.pt
  - artifacts/red_seat_bc/train_and_eval.json

Usage:
    # Fast smoke test (64 rows, 1 epoch, skip eval)
    .venv/bin/python -m hog26.train_red_seat_bc --max-rows 64 --epochs 1 --skip-eval

    # Full run (1,904 rows, 3 epochs + 32-game eval per epoch)
    .venv/bin/python -m hog26.train_red_seat_bc --workers 6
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
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F

import hog26.finetune_everlight as fe
from hog26.diag_matchup_profile import classify_archetype
from hog26.diag_red_handicap import LOSS_DRIVER_ARCHS, _wilson90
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

_FL_ROOT = str(fe.ROOT / "refs" / "FirstLight_CR_yes_delay")
if _FL_ROOT not in sys.path:
    sys.path.insert(0, _FL_ROOT)

from native_runner.training.v4.tensors import (
    ActionSequenceV4,
    CANDIDATE_DEPLOY,
    GATE_ACT,
    RecurrentPolicyStateV4,
    concatenate_padded_tensor_records,
)

ROOT = fe.ROOT
DEFAULT_DATASET = ROOT / "artifacts" / "red_seat_bc" / "dataset.jsonl"
DEFAULT_CHAMP = ROOT / "artifacts" / "Everlight_stageC3_tight" / "upd_012.pt"
DEFAULT_OUT_DIR = ROOT / "artifacts" / "red_seat_bc"

TRAINABLE_PREFIXES = (
    "candidate_query.",
    "candidate_key.",
    "location_condition.",
    "location_film.",
    "location_key.",
    "location_query.",
    "no_target_embedding",
)

LIVE_TARGET_WR = 0.486
LIVE_LOSS_DRIVERS = {
    "Goblin Drill": 0.0,
    "Graveyard": 0.0,
    "Log Bait": 0.0,
    "Sparky": 0.286,
    "Giant Beatdown": 0.0,
}

BASELINES = {
    "stageC3_vs_v80_task3": {
        "sim_wr": 0.625,
        "ci90": [0.453, 0.771],
        "gap_vs_live_pp": 13.9,
        "loss_driver_wr_vector": {"Goblin Drill": 0.75, "Graveyard": 0.25, "Log Bait": 0.50, "Sparky": 0.75},
    },
    "stageC3_vs_v80_elixir_plus1_task5": {
        "sim_wr": 0.500,
        "ci90": [0.399, 0.601],
        "gap_vs_live_pp": 1.4,
        "loss_driver_wr_vector": {"Goblin Drill": 0.375, "Graveyard": 0.0, "Log Bait": 0.0, "Sparky": 0.50},
    },
    "live_stageC3_n35": {
        "wr": 0.486,
        "loss_driver_wr_vector": {"Goblin Drill": 0.0, "Graveyard": 0.0, "Log Bait": 0.0, "Sparky": 0.286},
    },
}


def _is_trainable_head(name: str) -> bool:
    return any(name.startswith(p) for p in TRAINABLE_PREFIXES)


def _obs_dict_to_frame(obs: dict[str, Any]) -> SimpleNamespace:
    """Build a RoyaleViser-style Frame namespace from a Task 7 compact observation."""
    opp_team = int(obs["opp_team"])
    blue_team = 1 - opp_team
    pl_opp = SimpleNamespace(
        team=opp_team,
        elixir_milli=int(obs["opp_elixir_milli"]),
        elixir_known=True,
        hand=list(obs.get("opp_hand") or []),
        hand_known=True,
        next_card=obs.get("opp_next_card"),
        cycle=list(obs.get("opp_cycle") or []),
        deck=list(obs.get("opp_deck") or []),
        deck_known=True,
        crowns=int((obs.get("crowns") or [0, 0])[opp_team] if len(obs.get("crowns") or []) > opp_team else 0),
        tower_hp=list(obs.get("opp_tower_hp") or [4824, 3052, 3052]),
        tower_max_hp=list(obs.get("opp_tower_max_hp") or [4824, 3052, 3052]),
        king_active=None,
        evo=[],
        abilities=[],
        ability_cooldowns=[],
        heroes=[],
    )
    pl_blue = SimpleNamespace(
        team=blue_team,
        elixir_milli=int(obs["blue_elixir_milli"]),
        elixir_known=True,
        hand=list(obs.get("blue_hand") or []),
        hand_known=True,
        next_card=obs.get("blue_next_card"),
        cycle=list(obs.get("blue_cycle") or []),
        deck=list(obs.get("blue_deck") or []),
        deck_known=True,
        crowns=int((obs.get("crowns") or [0, 0])[blue_team] if len(obs.get("crowns") or []) > blue_team else 0),
        tower_hp=list(obs.get("blue_tower_hp") or [4824, 3052, 3052]),
        tower_max_hp=list(obs.get("blue_tower_max_hp") or [4824, 3052, 3052]),
        king_active=None,
        evo=[],
        abilities=[],
        ability_cooldowns=[],
        heroes=[],
    )
    players = [pl_opp, pl_blue] if opp_team == 0 else [pl_blue, pl_opp]
    units = [
        SimpleNamespace(
            uid=int(u.get("uid", -1)),
            team=int(u.get("team", -1)),
            kind=2 if "KingTower" in str(u.get("name", "")) else (3 if "PrincessTower" in str(u.get("name", "")) else 0),
            name=str(u.get("name") or ""),
            x=int(u.get("x", 0)),
            y=int(u.get("y", 0)),
            hp=int(u.get("hp", 0)),
            max_hp=int(u.get("max_hp", 0)),
            radius=0,
            flying=bool(u.get("flying", False)),
            deploy_ticks=0,
            stun_ticks=0,
            target=None,
            path=[],
            direction=[0, 0],
            state=1,
            extra={},
            footprint=None,
            status=[],
        )
        for u in (obs.get("units") or [])
    ]
    return SimpleNamespace(
        tick=int(obs["tick"]),
        tick_ms=50,
        units_per_tile=1000,
        players=players,
        units=units,
        spells=[],
        projectiles=[],
        overtime=bool(obs.get("overtime", False)),
        game_over=False,
        winner=-1,
        crowns=list(obs.get("crowns") or [0, 0]),
        events=[],
    )


def _tensorize_dataset(dataset_path: Path, max_rows: int | None = None) -> tuple[list[tuple[Any, Any]], dict[str, int]]:
    stats: Counter = Counter()
    items: list[tuple[Any, Any]] = []
    with dataset_path.open("r", encoding="utf-8") as fh:
        lines = fh.readlines()
    if max_rows is not None:
        lines = lines[:max_rows]

    # Silence bridge spam during tensorization.
    with contextlib.redirect_stdout(io.StringIO()):
        for line in lines:
            row = json.loads(line)
            obs_raw = row["observation"]
            opp_team = int(obs_raw["opp_team"])
            slot = int(row.get("hand_slot", -1))
            rx, ry = int(row.get("x", -1)), int(row.get("y", -1))
            if slot < 0 or slot > 3 or rx < 0 or ry < 0:
                stats["skip:bad_label"] += 1
                continue

            frame = _obs_dict_to_frame(obs_raw)
            try:
                bridge = fe.InProcessBridge(None, team=opp_team)
                bridge.reset()
                obs_dict = fe.bridge_prepare_obs(bridge, frame, opp_team)
                if obs_dict is None:
                    stats["skip:obs_none"] += 1
                    continue
                obs_v1 = fe.ObservationV1.from_mapping(obs_dict)
                ep_cfg = fe.EpisodeConfigV1.from_mapping(bridge._episode_dict(opp_team))
                tensorizer = fe.build_episode_tensorizer_v4(ep_cfg, actor_owner=obs_v1.owner)
                tensorizer.start_episode(
                    obs_v1,
                    initial_elixir={int(k): float(v) for k, v in bridge._initial_elixir.items()},
                )
                batch = tensorizer.tensorize(obs_v1, validate=False)
            except Exception as exc:
                stats[f"skip:tensorize:{type(exc).__name__}"] += 1
                continue

            # Match candidate slot.
            cands = batch.candidates
            legal = cands.mask[0]
            matches = (
                legal
                & (cands.variant[0] == CANDIDATE_DEPLOY)
                & (cands.native_hand_slot[0] == slot)
            )
            idxs = matches.nonzero(as_tuple=False).flatten()
            if idxs.numel() < 1:
                stats["skip:no_matching_candidate"] += 1
                continue
            sel = int(idxs[0].item())

            gx = max(0, min(17, rx // 1000))
            gy = max(0, min(31, ry // 1000))
            if opp_team == 1:
                gx, gy = 17 - gx, 31 - gy
            target_cell = gy * 18 + gx

            tmask = getattr(cands, "target_mask", None)
            if tmask is not None and not bool(tmask[0, sel, target_cell].item()):
                # Snap to nearest legal tile for that candidate so spell/building spawns align cleanly.
                legal_cells = tmask[0, sel].nonzero(as_tuple=False).flatten()
                if legal_cells.numel() == 0:
                    stats["skip:no_legal_target"] += 1
                    continue
                lc_y = (legal_cells // 18).float()
                lc_x = (legal_cells % 18).float()
                dist2 = (lc_x - gx) ** 2 + (lc_y - gy) ** 2
                target_cell = int(legal_cells[int(torch.argmin(dist2).item())].item())
                stats["snapped_target"] += 1

            act_seq = ActionSequenceV4(
                gate=torch.tensor([GATE_ACT], dtype=torch.long),
                micro_action_count=torch.tensor([1], dtype=torch.long),
                candidate_index=torch.tensor([[sel, -1]], dtype=torch.long),
                candidate_uid=torch.tensor([[int(cands.uid[0, sel].item()), -1]], dtype=torch.long),
                target_cell=torch.tensor([[target_cell, -1]], dtype=torch.long),
                delay_offset_bin=torch.tensor([[0, -1]], dtype=torch.long),
            )
            items.append((batch, act_seq))
            stats["kept"] += 1

    return items, dict(stats)


def _forward_cand_and_target(model: torch.nn.Module, flat_obs: Any, flat_acts: Any, device: str):
    B = int(flat_obs.match_scalars.shape[0])
    hidden_dim = int(model.lstm_core.hidden_size)
    encoded = model.encode_observation(flat_obs, validate=False)
    core_input = model._core_input(encoded).unsqueeze(0).float()
    h0 = torch.zeros((1, B, hidden_dim), device=device, dtype=torch.float32)
    c0 = torch.zeros((1, B, hidden_dim), device=device, dtype=torch.float32)
    with torch.autocast(device_type=core_input.device.type, enabled=False):
        recurrent, _fh, _fc = torch._VF.lstm(
            core_input, (h0, c0),
            (model.lstm_core.weight_ih, model.lstm_core.weight_hh,
             model.lstm_core.bias_ih, model.lstm_core.bias_hh),
            True, 1, 0.0, False, False, False,
        )
    recurrent_flat = recurrent.squeeze(0)
    context = model._policy_context(encoded, recurrent_flat, torch.zeros_like(recurrent_flat))

    # Exact candidate logits via candidate_query / candidate_key.
    dec_h = model.decoder_norm(model.decoder_initial(context.policy_context))
    q_cand = model.candidate_query(dec_h)  # [B, D]
    k_cand = model.candidate_key(encoded.candidate_memory)  # [B, N, D]
    scale_c = math.sqrt(float(q_cand.shape[-1]))
    cand_logits = (k_cand * q_cand.unsqueeze(1)).sum(dim=-1) / scale_c  # [B, N]
    cand_mask = flat_obs.candidates.mask.bool()
    cand_logits_masked = cand_logits.float().masked_fill(~cand_mask, -1e9)

    sel_idx = flat_acts.candidate_index[:, 0].clamp(min=0)  # [B]
    sel_emb = encoded.candidate_memory[torch.arange(B, device=device), sel_idx]  # [B, D]

    # Exact target/location logits via location_condition / location_film / location_key / location_query.
    loc_in = torch.cat([dec_h, sel_emb], dim=-1)
    loc_cond = model.location_condition(loc_in)
    film = model.location_film(loc_cond)
    gamma, beta = film.chunk(2, dim=-1)
    sp = encoded.spatial_memory * (1.0 + gamma.unsqueeze(-1).unsqueeze(-1)) + beta.unsqueeze(-1).unsqueeze(-1)
    loc_k = model.location_key(sp).flatten(2)  # [B, 128, H*W]
    loc_q = model.location_query(loc_in)  # [B, 128]
    loc_logits = (loc_k * loc_q.unsqueeze(-1)).sum(dim=1) / math.sqrt(128.0)  # [B, H*W]

    tmask = getattr(flat_obs.candidates, "target_mask", None)
    if tmask is not None:
        sel_tmask = tmask[torch.arange(B, device=device), sel_idx].bool()  # [B, H*W]
        loc_logits_masked = loc_logits.float().masked_fill(~sel_tmask, -1e9)
    else:
        loc_logits_masked = loc_logits.float()

    return cand_logits_masked, loc_logits_masked, cand_mask, (sel_tmask if tmask is not None else None)


def _eval_pair_game(task: dict[str, Any]) -> dict[str, Any]:
    from royalegym.protocol import ShuffleMode

    champ_ckpt = str(task["champ_ckpt"])
    red_ckpt = str(task["red_ckpt"])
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
    if hasattr(env, "state_mutator") and env.state_mutator is not None and hasattr(env.state_mutator, "shuffle"):
        env.state_mutator.shuffle = ShuffleMode.NONE
    env.reset(seed=int(task["seed"]))

    # Keep lightweight local cache per process.
    me = FirstLightBridge(champ_ckpt, team=seat, gate_bias=0.50, anti_leak_ticks=40, bridge_defense_ticks=0, counter_efficiency=False)
    opp = FirstLightBridge(red_ckpt, team=opp_seat, gate_bias=opp_bias, anti_leak_ticks=40, bridge_defense_ticks=0, counter_efficiency=False)
    el_sum = 0.0
    ticks_total = 0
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
                    ticks_total += 1
                    el_sum += float(st.players[seat].elixir_milli) / 1000.0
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
        "avg_el": round(el_sum / max(1, ticks_total), 3),
        "real_ot": int(st.tick) > 3620,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--champ", default=str(DEFAULT_CHAMP))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--kl-coef", type=float, default=0.05)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device if (args.device != "mps" or torch.backends.mps.is_available()) else "cpu"

    print(f"[red_seat_bc] tensorizing {args.dataset}...", flush=True)
    items, t_stats = _tensorize_dataset(Path(args.dataset), max_rows=args.max_rows)
    print(f"[red_seat_bc] tensorized in {time.monotonic()-t0:.1f}s stats={t_stats}", flush=True)
    if not items:
        print("[red_seat_bc] ERROR: 0 tensorized rows!", flush=True)
        return 1

    # Load v80 trainable model + frozen anchor.
    v80_path = Path(V80_CKPT).resolve()
    template = torch.load(v80_path, map_location="cpu", weights_only=False)
    seed_sd = template["model_state_dict"]
    model = fe.load_model(device, seed_sd)
    anchor = fe.load_model(device, seed_sd)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    trainable_names = []
    trainable_params = []
    for n, p in model.named_parameters():
        if _is_trainable_head(n):
            p.requires_grad_(True)
            trainable_names.append(n)
            trainable_params.append(p)
        else:
            p.requires_grad_(False)
    print(f"[red_seat_bc] trainable_tensors={len(trainable_names)} device={device}", flush=True)

    opt = torch.optim.AdamW(trainable_params, lr=float(args.lr), weight_decay=0.0)
    bs = int(args.batch_size)
    steps_per_epoch = max(1, (len(items) + bs - 1) // bs)
    total_steps = steps_per_epoch * int(args.epochs)
    warmup = min(int(args.warmup_steps), max(1, total_steps // 2))

    def _lr_for(step: int) -> float:
        if step < warmup:
            return float(args.lr) * float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return float(args.lr) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    rng = torch.Generator().manual_seed(20261221)
    training_log: list[dict[str, Any]] = []
    saved_ckpts: list[tuple[str, Path]] = []
    global_step = 0

    for epoch in range(1, int(args.epochs) + 1):
        t_ep = time.monotonic()
        order = torch.randperm(len(items), generator=rng).tolist()
        sum_lc = sum_lt = sum_kl = 0.0
        n_batches = n_nan = 0
        model.eval()  # keep LSTM/norms deterministic, gradients still flow to trainable heads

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

            # KL(pi || pi_v80) on masked candidate & target distributions.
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
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            global_step += 1

            sum_lc += float(loss_c.detach().cpu())
            sum_lt += float(loss_t.detach().cpu())
            sum_kl += float(kl.detach().cpu())
            n_batches += 1

        # Save epoch checkpoint.
        ckpt_name = f"red_seat_epoch_{epoch:03d}.pt"
        ckpt_path = out_dir / ckpt_name
        out_ckpt = dict(template)
        out_ckpt["model_state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        out_ckpt["red_seat_bc_meta"] = {"epoch": epoch, "trainable_tensors": len(trainable_names), "kl_coef": float(args.kl_coef), "lr": float(args.lr)}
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
        champ_abs = str(Path(args.champ).resolve())
        for ckpt_name, ckpt_path in saved_ckpts:
            print(f"[red_seat_bc] evaluating stageC3 vs {ckpt_name} (32 games, {args.workers} workers)...", flush=True)
            tasks = [
                {
                    "champ_ckpt": champ_abs,
                    "red_ckpt": str(ckpt_path.resolve()),
                    "seat": int(s["seat"]),
                    "opp_bias": float(s["opp_bias"]),
                    "deck": str(s["deck"]),
                    "seed": int(s["seed"]),
                    "decision_ms": 500,
                    "client": DEFAULT_CLIENT,
                }
                for s in suite
            ]
            t_ev = time.monotonic()
            rows: list[dict[str, Any]] = []
            with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
                for i, r in enumerate(ex.map(_eval_pair_game, tasks), 1):
                    rows.append(r)
                    if i % 8 == 0 or i == len(tasks):
                        print(f"    eval {ckpt_name} {i}/{len(tasks)} ({time.monotonic()-t_ev:.1f}s)", flush=True)
            n = len(rows)
            w = sum(r["win"] for r in rows)
            wr = w / max(1, n)
            by_a: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in rows:
                by_a[r["archetype"]].append(r)
            loss_vec = {
                a: round(sum(x["win"] for x in by_a[a]) / max(1, len(by_a[a])), 4)
                for a in LOSS_DRIVER_ARCHS if a in by_a
            }
            within_20 = sum(1 for a, v in loss_vec.items() if abs(v - LIVE_LOSS_DRIVERS[a]) <= 0.20)
            evals.append({
                "epoch": ckpt_name,
                "n_games": n,
                "wins": w,
                "losses": n - w,
                "wr_stageC3": round(wr, 4),
                "ci90": list(_wilson90(w, n)),
                "gap_vs_live_pp": round((wr - LIVE_TARGET_WR) * 100.0, 2),
                "avg_el_stageC3": round(sum(r["avg_el"] for r in rows) / max(1, n), 3),
                "net_dmg_stageC3": round(sum(r["net_dmg"] for r in rows) / max(1, n), 1),
                "ot_count": sum(1 for r in rows if r["real_ot"]),
                "loss_driver_wr_vector": loss_vec,
                "loss_drivers_within_20pp_of_live": within_20,
            })

    total_nans = sum(r["nan_count"] for r in training_log)
    if evals:
        best = min(evals, key=lambda x: x["wr_stageC3"])
        c1 = 0.45 <= best["wr_stageC3"] <= 0.52
        c2 = best["loss_drivers_within_20pp_of_live"] >= 3
        c3 = total_nans == 0
        if c1 and c2 and c3:
            cal_status = "true"
            rec_next = "validate_red_seat_on_best_league2_and_stageC4"
        elif c1 and c3:
            cal_status = "partial"
            rec_next = "add_gate_training_with_negatives"
        else:
            cal_status = "false"
            rec_next = "investigate_bc_loss"
        verdicts = {
            "red_seat_bc_calibrated": cal_status,
            "best_epoch": f"{best['epoch']} (WR_stageC3={best['wr_stageC3']*100:.1f}%, CI90={best['ci90']}, loss_drivers={best['loss_driver_wr_vector']})",
            "red_seat_harder_than_v80": best["wr_stageC3"] < 0.625,
            "red_seat_harder_than_elixir_handicap": best["wr_stageC3"] < 0.500,
            "recommended_next": rec_next,
        }
    else:
        verdicts = {"note": "eval skipped (--skip-eval)"}

    report = {
        "tensorize_stats": t_stats,
        "trainable_tensors": trainable_names,
        "training": training_log,
        "evals": evals,
        "baselines": BASELINES,
        "verdicts": verdicts,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    }
    out_json = out_dir / "train_and_eval.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_json} in {time.monotonic() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
