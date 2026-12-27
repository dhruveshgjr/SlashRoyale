"""Stage E: KL-regularized Imitation / BC fine-tuning on Ranked PoL Hog 2.6 replays.

Warm-starts AND KL-anchors to ``artifacts/Everlight_stageC3_tight/upd_012.pt``
(STRICTLY READ-ONLY) and writes new checkpoints to ``artifacts/Everlight_stageE_bc/``.

Why Stage E:
  * Both frozen-trunk RL (Stage C4: 46.9%) and unfrozen-LSTM RL (Stage D: 56.2%)
    hit a ceiling below Stage C3 (62.5%) when only training against ``v80`` with
    PPO self-play.
  * We already have ``VanguardX101/IL_Replay`` cached locally (5,683 winning
    Ranked Path of Legends Hog 2.6 matches indexed in
    ``artifacts/bc_v4/vanguard_winners.json``).
  * Stage E replays those real pro matches in our faithful ``royalesim 0.1.73``
    (``client="16.635"``, ``500ms`` cadence) simulator, builds exact
    ``UniversalSemanticBatchV4`` + ``ActionSequenceV4`` trajectories, and runs
    gentle KL-regularized teacher-forced BC using FirstLight's native
    ``imitation_loss`` on heads + ``lstm_core.`` (encoders strictly frozen).

Usage::

    # Fast smoke test (8 matches, 1 epoch)
    .venv/bin/python -m hog26.stageE_bc --max-matches 8 --epochs 1 --out-dir artifacts/Everlight_stageE_smoke

    # Full run (240 hard-matchup pro replays, 3 epochs)
    caffeinate -i .venv/bin/python -m hog26.stageE_bc --max-matches 240 --epochs 3
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

import hog26.finetune_everlight as fe
from hog26.fl_tournament import state_to_frame
from hog26.league4_sim import DEFAULT_CLIENT, DeckSpec, make_league4_env
from hog26.stageD_lstm import (
    drift_vs,
    freeze_encoders_keep_heads_and_lstm,
    is_lstm_param,
)

# Ensure FirstLight native_runner is importable.
_FL_ROOT = str(fe.ROOT / "refs" / "FirstLight_CR_yes_delay")
if _FL_ROOT not in sys.path:
    sys.path.insert(0, _FL_ROOT)

from native_runner.training.v4.imitation import (
    ILSequenceV4,
    imitation_loss,
)
from native_runner.training.v4.learning import RecurrentEvaluationV4
from native_runner.training.v4.tensors import (
    ActionSequenceV4,
    CANDIDATE_DEPLOY,
    GATE_ACT,
    GATE_WAIT,
    RecurrentPolicyStateV4,
    concatenate_padded_tensor_records,
)
from royaleimitate.replays import match_plan

ROOT = fe.ROOT
CHAMP_CKPT = ROOT / "artifacts" / "Everlight_stageC3_tight" / "upd_012.pt"
OUT_DIR = ROOT / "artifacts" / "Everlight_stageE_bc"
VANGUARD_WINNERS = ROOT / "artifacts" / "bc_v4" / "vanguard_winners.json"

# Hardest live League-4 opponent cards (from our n=98 live match audit).
HARD_OPP_KEYS = frozenset({
    "graveyard", "goblin-drill", "bowler", "giant", "sparky", "goblin-hut",
    "lightning", "ice-wizard", "knight", "balloon", "golem", "pekka",
    "lumberjack", "poison", "witch", "mega-knight", "royal-hogs", "freeze",
    "tornado", "electro-wizard", "mini-pekka", "cannon", "rage", "snowball",
})


def _find_vanguard_snapshot() -> Path:
    hub = Path.home() / ".cache/huggingface/hub/datasets--VanguardX101--IL_Replay/snapshots"
    snaps = sorted(hub.iterdir())
    if not snaps:
        raise FileNotFoundError(f"No cached VanguardX101/IL_Replay snapshot in {hub}")
    return snaps[-1]


def load_vanguard_payloads(
    max_matches: int,
    *,
    hard_first: bool = True,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Load up to ``max_matches`` winning Ranked/PoL Hog 2.6 matches from local parquet cache."""
    winners = json.loads(VANGUARD_WINNERS.read_text(encoding="utf-8"))
    pol = [
        w for w in winners
        if w.get("battle_type") == "pathOfLegend"
        and w.get("levels")
        and all(int(lv) == 16 for lv in w["levels"])
    ]
    # Keep a generous candidate pool so we can prioritize hard matchups & skip any engine mismatches.
    pool_size = min(len(pol), max(max_matches * 3, 250))
    by_tag = {w["tag"]: w for w in pol[:pool_size]}

    snap = _find_vanguard_snapshot()
    found: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    seen: set[str] = set()
    for part in sorted((snap / "replays").glob("*.parquet")):
        if len(seen) >= len(by_tag):
            break
        table = pq.read_table(part, columns=["replay_tag", "payload_json"])
        tags = table["replay_tag"].to_pylist()
        for i, tag in enumerate(tags):
            if tag in by_tag and tag not in seen:
                seen.add(tag)
                payload = json.loads(table["payload_json"][i].as_py())
                w = by_tag[tag]
                opp_side = "team" if w["side"] == "opponent" else "opponent"
                opp_keys = {
                    c["card_key"].removesuffix("-ev1").removesuffix("-hero")
                    for c in payload["battle"][opp_side]["players"][0]["deck"]
                }
                score = len(opp_keys & HARD_OPP_KEYS) if hard_first else 0
                found.append((score, w, payload))
    found.sort(key=lambda item: (-item[0], item[1]["tag"]))
    return [(w, p) for _s, w, p in found]


def _deck_spec_from_plan(plan_deck: list[str], raw_deck: list[dict[str, Any]]) -> DeckSpec:
    evos: list[str] = []
    heroes: list[str] = []
    by_base: dict[str, str] = {}
    for c in raw_deck:
        k = str(c["card_key"])
        b = k.removesuffix("-ev1").removesuffix("-hero")
        by_base[b] = k
    # Map plan card names to forms using raw deck order (royalegym matches by base key).
    from royaleimitate.replays import CARD_NAMES
    name_to_key = {CARD_NAMES.get(k.removesuffix("-ev1").removesuffix("-hero")): k for k in by_base.values()}
    for name in plan_deck:
        k = name_to_key.get(name, "")
        if k.endswith("-ev1"):
            evos.append(name)
        elif k.endswith("-hero"):
            heroes.append(name)
    return DeckSpec(name="replay", cards=tuple(plan_deck), evolved=tuple(evos), heroes=tuple(heroes))


def replay_to_il_episode(
    cand: dict[str, Any],
    payload: dict[str, Any],
    catalogue: frozenset[str],
    name_to_id: dict[str, int],
    client: str,
    decision_ms: int = 500,
    seed: int = 0,
    stats: Counter | None = None,
) -> dict[str, Any] | None:
    """Replay one Vanguard match in ``royalesim`` and return its captured IL trajectory."""
    plan = match_plan(payload, catalogue)
    if isinstance(plan, str):
        if stats is not None:
            stats[f"skip:{plan}"] += 1
        return None

    specs: list[DeckSpec] = []
    for seat, side in enumerate(("team", "opponent")):
        raw = payload["battle"][side]["players"][0]["deck"]
        specs.append(_deck_spec_from_plan(list(plan.decks[seat]), raw))

    label_seat = 0 if cand["side"] == "team" else 1
    try:
        from royalegym.protocol import MatchSetup, ShuffleMode

        env = make_league4_env(
            specs[0], specs[1],
            client=client,
            command_delay_ticks=20,
            decision_ms=decision_ms,
        )
        forms_setup = [
            [2 if c in specs[s].heroes else (1 if c in specs[s].evolved else 0) for c in specs[s].cards]
            for s in (0, 1)
        ]
        setup = MatchSetup(
            decks=[[name_to_id[c] for c in specs[s].cards] for s in (0, 1)],
            shuffle=int(ShuffleMode.NONE),
            forms=forms_setup,
        )
        env.reset(seed=seed, options={"setup": setup})
    except Exception as exc:
        if stats is not None:
            stats[f"skip:reset:{type(exc).__name__}"] += 1
        return None

    # Build the exact same InProcessBridge -> EpisodeConfigV1 -> ObservationV1 -> tensorizer pipeline used in live & PPO.
    with contextlib.redirect_stdout(io.StringIO()):
        bridge = fe.InProcessBridge(None, team=label_seat)
        bridge.reset()
    tensorizer = None

    waiting = [deque(plan.plays[0]), deque(plan.plays[1])]
    obs_list = []
    act_list = []
    matched_plays = 0
    missed_plays = 0
    refused_plays = 0
    max_steps = int((315_000 + decision_ms - 1) // decision_ms)
    step_ticks = max(1, decision_ms // 50)

    for step in range(max_steps):
        st = env.battle_state
        if st.game_over:
            break
        cur_tick = int(st.tick)

        # Build the exact observation BEFORE advancing the engine.
        frame = state_to_frame(env, st, label_seat)
        try:
            obs_dict = fe.bridge_prepare_obs(bridge, frame, label_seat)
            if obs_dict is None:
                env.step({"blue": 0, "red": 0})
                continue
            obs_v1 = fe.ObservationV1.from_mapping(obs_dict)
            if tensorizer is None:
                ep_cfg = fe.EpisodeConfigV1.from_mapping(bridge._episode_dict(label_seat))
                tensorizer = fe.build_episode_tensorizer_v4(ep_cfg, actor_owner=obs_v1.owner)
                tensorizer.start_episode(
                    obs_v1,
                    initial_elixir={int(k): float(v) for k, v in bridge._initial_elixir.items()},
                )
                bridge._started = True
            batch = tensorizer.tensorize(obs_v1, validate=False)
        except Exception as exc:
            if stats is not None:
                stats[f"skip:tensorize:{type(exc).__name__}"] += 1
            return None

        # Decide actions for both seats in this decision window.
        env_acts = {}
        label_seq: ActionSequenceV4 | None = None
        for seat in (0, 1):
            a_env = 0
            q = waiting[seat]
            if q and int(q[0].tick) < cur_tick + step_ticks:
                play = q.popleft()
                cid = name_to_id.get(play.card)
                hand = list(st.players[seat].hand)
                if cid is not None and cid in hand:
                    slot = hand.index(cid)
                    gx, gy = int(play.x) // 1000, int(play.y) // 1000
                    # Parser tiles are in the acting seat's own frame.
                    if seat == 1:
                        mgx, mgy = 17 - gx, 31 - gy
                    else:
                        mgx, mgy = gx, gy
                    mgx = max(0, min(17, mgx))
                    mgy = max(0, min(31, mgy))
                    try:
                        a_env = int(env.action_parser.encode(slot, mgx, mgy))
                    except Exception:
                        a_env = 0
                        refused_plays += 1
                    if seat == label_seat and a_env > 0:
                        # Match the exact candidate row in batch.candidates.
                        cands = batch.candidates
                        legal = cands.mask[0]
                        matches = (
                            legal
                            & (cands.variant[0] == CANDIDATE_DEPLOY)
                            & (cands.native_hand_slot[0] == slot)
                        )
                        idxs = matches.nonzero(as_tuple=False).flatten()
                        if idxs.numel() >= 1:
                            sel = int(idxs[0].item())
                            target_cell = mgy * 18 + mgx
                            # Verify the exact tile is legal under the policy's target mask (avoids 1e38 masked log_prob).
                            tmask = getattr(cands, "target_mask", None)
                            if tmask is not None and not bool(tmask[0, sel, target_cell].item()):
                                missed_plays += 1
                                if stats is not None:
                                    stats["illegal_target"] += 1
                            else:
                                label_seq = ActionSequenceV4(
                                    gate=torch.tensor([GATE_ACT], dtype=torch.long),
                                    micro_action_count=torch.tensor([1], dtype=torch.long),
                                    candidate_index=torch.tensor([[sel, -1]], dtype=torch.long),
                                    candidate_uid=torch.tensor([[int(cands.uid[0, sel].item()), -1]], dtype=torch.long),
                                    target_cell=torch.tensor([[target_cell, -1]], dtype=torch.long),
                                    delay_offset_bin=torch.tensor([[0, -1]], dtype=torch.long),
                                )
                                matched_plays += 1
                        else:
                            missed_plays += 1
                else:
                    if seat == label_seat:
                        missed_plays += 1
            env_acts[seat] = a_env

        if label_seq is None:
            label_seq = ActionSequenceV4(
                gate=torch.tensor([GATE_WAIT], dtype=torch.long),
                micro_action_count=torch.tensor([0], dtype=torch.long),
                candidate_index=torch.tensor([[-1, -1]], dtype=torch.long),
                candidate_uid=torch.tensor([[-1, -1]], dtype=torch.long),
                target_cell=torch.tensor([[-1, -1]], dtype=torch.long),
                delay_offset_bin=torch.tensor([[-1, -1]], dtype=torch.long),
            )

        obs_list.append(batch)
        act_list.append(label_seq)
        tensorizer.record_action(label_seq, batch, row=0, validate=False)
        env.step({"blue": env_acts[0], "red": env_acts[1]})

    if len(obs_list) < 30 or matched_plays < 8:
        if stats is not None:
            stats["skip:too_few_matched_plays"] += 1
            stats["matched_plays"] += matched_plays
            stats["missed_plays"] += missed_plays
            stats["refused_plays"] += refused_plays
        return None
    if stats is not None:
        stats["kept"] += 1
        stats["matched_plays"] += matched_plays
        stats["missed_plays"] += missed_plays
        stats["refused_plays"] += refused_plays
    return {
        "tag": str(cand["tag"]),
        "obs": obs_list,
        "acts": act_list,
        "matched_plays": matched_plays,
        "frames": len(obs_list),
    }


def _eval_and_logits(
    model: torch.nn.Module,
    obs_d: tuple[Any, ...],
    acts_d: tuple[ActionSequenceV4, ...],
    init_state: RecurrentPolicyStateV4,
    device: str,
) -> tuple[RecurrentEvaluationV4, torch.Tensor, torch.Tensor]:
    T = len(obs_d)
    B = int(obs_d[0].match_scalars.shape[0])
    flat_obs = concatenate_padded_tensor_records(obs_d)
    flat_acts = concatenate_padded_tensor_records(acts_d)
    encoded = model.encode_observation(flat_obs, validate=False)
    core_input = model._core_input(encoded).reshape(T, B, -1)
    with torch.autocast(device_type=core_input.device.type, enabled=False):
        core_input = core_input.float()
        hidden = init_state.hidden.float().unsqueeze(0)
        cell = init_state.cell.float().unsqueeze(0)
        recurrent, final_h, final_c = torch._VF.lstm(
            core_input, (hidden, cell),
            (model.lstm_core.weight_ih, model.lstm_core.weight_hh,
             model.lstm_core.bias_ih, model.lstm_core.bias_hh),
            True, 1, 0.0, model.training, False, False,
        )
    recurrent_flat = recurrent.flatten(0, 1)
    context = model._policy_context(encoded, recurrent_flat, torch.zeros_like(recurrent_flat))
    gate_logits, cand_logits = fe.policy_head_logits(model, context)
    evaluated = model._evaluate_sparse_forced_actions(
        flat_obs, context, flat_acts,
        gate_temperature=float(model.ppo_gate_temperature),
        action_temperature=float(model.ppo_action_temperature),
        continue_temperature=float(model.ppo_continue_temperature),
        validate=False,
        return_components=True,
    )
    comp_raw = evaluated[2]
    if comp_raw is not None:
        from dataclasses import fields as dc_fields, replace as dc_replace
        updates = {}
        for f in dc_fields(comp_raw):
            val = getattr(comp_raw, f.name)
            if isinstance(val, torch.Tensor) and val.shape[0] == T * B:
                updates[f.name] = val.reshape(T, B, *val.shape[1:])
        comp = dc_replace(comp_raw, **updates)
    else:
        comp = None
    ev = RecurrentEvaluationV4(
        log_prob=evaluated[0].reshape(T, B),
        entropy=evaluated[1].reshape(T, B),
        value=context.value.reshape(T, B),
        final_state=RecurrentPolicyStateV4(hidden=final_h[0], cell=final_c[0]),
        components=comp,
    )
    return ev, gate_logits, cand_logits


def save_ckpt(model: torch.nn.Module, template: dict[str, Any], path: Path, meta: dict[str, Any]) -> None:
    ckpt = dict(template)
    ckpt["model_state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    ckpt["stageE_meta"] = meta
    torch.save(ckpt, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-ckpt", default=str(CHAMP_CKPT))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--client", default=DEFAULT_CLIENT)
    ap.add_argument("--max-matches", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--lr-head", type=float, default=8.0e-6)
    ap.add_argument("--lr-lstm", type=float, default=2.0e-6)
    ap.add_argument("--kl-coef", type=float, default=0.15)
    ap.add_argument("--gate-act-weight", type=float, default=1.0)
    ap.add_argument("--freeze-gate", action="store_true")
    ap.add_argument("--device", default="mps")
    args = ap.parse_args(argv)

    seed_path = Path(args.seed_ckpt).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device if (args.device != "mps" or torch.backends.mps.is_available()) else "cpu"

    print(
        f"[stageE] START seed={seed_path.name} max_matches={args.max_matches} "
        f"epochs={args.epochs} lr_head={args.lr_head:.1e} lr_lstm={args.lr_lstm:.1e} "
        f"kl_coef={args.kl_coef} device={device} out={out_dir}",
        flush=True,
    )

    # Probe engine catalogue once.
    from hog26.league4_sim import HOG26_HERO_IG
    probe_env = make_league4_env(HOG26_HERO_IG, HOG26_HERO_IG, client=args.client, command_delay_ticks=20, decision_ms=500)
    cards = probe_env.engine.cards()
    catalogue = frozenset(c.name for c in cards)
    name_to_id = {c.name: int(c.card_id) for c in cards}

    t0 = time.perf_counter()
    cands = load_vanguard_payloads(int(args.max_matches))
    print(f"[stageE] loaded {len(cands)} candidate Vanguard payloads in {time.perf_counter()-t0:.1f}s", flush=True)

    t1 = time.perf_counter()
    episodes: list[dict[str, Any]] = []
    stats: Counter = Counter()
    for idx, (cand, payload) in enumerate(cands):
        if len(episodes) >= int(args.max_matches):
            break
        ep = replay_to_il_episode(
            cand, payload, catalogue, name_to_id, args.client,
            decision_ms=500, seed=idx, stats=stats,
        )
        if ep is not None:
            episodes.append(ep)
        if (idx + 1) % 50 == 0 or len(episodes) == int(args.max_matches):
            print(
                f"  replay progress tried={idx+1} kept={len(episodes)}/{args.max_matches} "
                f"matched={stats['matched_plays']} missed={stats['missed_plays']} "
                f"({time.perf_counter()-t1:.1f}s)",
                flush=True,
            )
    if not episodes:
        print(f"[stageE] ERROR: 0 episodes replayed! stats={dict(stats)}", flush=True)
        return 1
    total_frames = sum(e["frames"] for e in episodes)
    total_acts = sum(e["matched_plays"] for e in episodes)
    print(
        f"[stageE] DATASET READY episodes={len(episodes)} frames={total_frames} "
        f"act_plays={total_acts} ({100*total_acts/max(1,total_frames):.1f}% act rate) "
        f"stats={dict(stats)} time={time.perf_counter()-t1:.1f}s",
        flush=True,
    )

    # Load model (trainable copy) + frozen KL anchor.
    template = torch.load(seed_path, map_location="cpu", weights_only=False)
    seed_sd = template["model_state_dict"]
    model = fe.load_model(device, seed_sd)
    anchor = fe.load_model(device, seed_sd)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    census = freeze_encoders_keep_heads_and_lstm(model)
    if args.freeze_gate:
        for n, p in model.named_parameters():
            if n.startswith("gate_head."):
                p.requires_grad_(False)
    anchor_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    head_params = [
        p for n, p in model.named_parameters()
        if fe.is_head_param(n) and p.requires_grad
    ]
    lstm_params = [p for n, p in model.named_parameters() if is_lstm_param(n)]
    all_trainable = head_params + lstm_params
    opt = torch.optim.Adam([
        {"params": head_params, "lr": float(args.lr_head)},
        {"params": lstm_params, "lr": float(args.lr_lstm)},
    ])
    print(f"[stageE] model census={census} freeze_gate={bool(args.freeze_gate)}", flush=True)

    history: list[dict[str, Any]] = []
    rng = torch.Generator().manual_seed(20261221)
    hidden_dim = int(model.lstm_core.hidden_size)

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        order = torch.randperm(len(episodes), generator=rng).tolist()
        ep_loss_sum = ep_il_sum = ep_kl_sum = 0.0
        n_chunks = 0
        nan_skips = 0
        t_ep = time.perf_counter()

        for ei in order:
            ep = episodes[ei]
            obs_all = ep["obs"]
            act_all = ep["acts"]
            T = len(obs_all)
            st_h = torch.zeros((1, hidden_dim), device=device)
            st_c = torch.zeros((1, hidden_dim), device=device)
            anc_h = torch.zeros((1, hidden_dim), device=device)
            anc_c = torch.zeros((1, hidden_dim), device=device)

            for start in range(0, T, int(args.chunk)):
                stop = min(T, start + int(args.chunk))
                clen = stop - start
                concat_o = concatenate_padded_tensor_records(tuple(obs_all[start:stop])).to(device)
                obs_d = tuple(concat_o.narrow_batch(i, 1) for i in range(clen))
                acts_d = tuple(a.to(device) for a in act_all[start:stop])

                init_st = RecurrentPolicyStateV4(hidden=st_h.detach(), cell=st_c.detach())
                anc_st = RecurrentPolicyStateV4(hidden=anc_h.detach(), cell=anc_c.detach())

                ev, g_logits, c_logits = _eval_and_logits(model, obs_d, acts_d, init_st, device)
                with torch.no_grad():
                    anc_ev, ag_logits, ac_logits = _eval_and_logits(anchor, obs_d, acts_d, anc_st, device)

                st_h, st_c = ev.final_state.hidden.detach(), ev.final_state.cell.detach()
                anc_h, anc_c = anc_ev.final_state.hidden.detach(), anc_ev.final_state.cell.detach()

                ep_start = torch.zeros((clen, 1), dtype=torch.bool, device=device)
                if start == 0:
                    ep_start[0, 0] = True
                seq = ILSequenceV4(
                    observations=obs_d,
                    actions=acts_d,
                    episode_start=ep_start,
                    valid_mask=torch.ones((clen, 1), dtype=torch.bool, device=device),
                    returns=torch.ones((clen, 1), dtype=torch.float32, device=device),
                    sequence_id=f"{ep['tag']}[{start}:{stop}]",
                )
                il = imitation_loss(
                    seq, ev,
                    gate_act_weight=float(args.gate_act_weight),
                )
                # Anchor KL(pi || pi_stageC3) on gate + candidate logits.
                g_logp = F.log_softmax(g_logits.float(), dim=-1)
                ag_logp = F.log_softmax(ag_logits.float(), dim=-1)
                gate_kl = (g_logp.exp() * (g_logp - ag_logp)).sum(dim=-1).mean()
                # Safe masked candidate KL (only finite entries).
                valid_c = torch.isfinite(ac_logits) & torch.isfinite(c_logits)
                if bool(valid_c.any()):
                    c_safe = torch.where(valid_c, c_logits.float(), torch.full_like(c_logits.float(), -1e9))
                    ac_safe = torch.where(valid_c, ac_logits.float(), torch.full_like(ac_logits.float(), -1e9))
                    c_lp = F.log_softmax(c_safe, dim=-1)
                    ac_lp = F.log_softmax(ac_safe, dim=-1)
                    cand_kl = torch.where(valid_c, c_lp.exp() * (c_lp - ac_lp), torch.zeros_like(c_lp)).sum(dim=-1).mean()
                else:
                    cand_kl = torch.zeros((), device=device)
                kl = gate_kl + cand_kl
                # When gate_head is frozen, exclude gate NLL from driving lstm_core toward ACT-spam.
                il_obj = (il.total - il.gate) if args.freeze_gate else il.total
                loss = il_obj + float(args.kl_coef) * kl

                if not bool(torch.isfinite(loss)) or float(il.total.detach().cpu()) > 50.0:
                    nan_skips += 1
                    opt.zero_grad(set_to_none=True)
                    continue
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
                if not bool(torch.isfinite(gn)):
                    nan_skips += 1
                    opt.zero_grad(set_to_none=True)
                    continue
                opt.step()

                ep_loss_sum += float(loss.detach().cpu())
                ep_il_sum += float(il.total.detach().cpu())
                ep_kl_sum += float(kl.detach().cpu())
                n_chunks += 1

        enc_d, lstm_d, head_d = drift_vs(model, anchor_sd)
        rec = {
            "epoch": epoch,
            "chunks": n_chunks,
            "nan_skips": nan_skips,
            "loss": round(ep_loss_sum / max(1, n_chunks), 5),
            "il_loss": round(ep_il_sum / max(1, n_chunks), 5),
            "kl": round(ep_kl_sum / max(1, n_chunks), 5),
            "encoder_drift": float(enc_d),
            "lstm_drift": float(lstm_d),
            "head_drift": float(head_d),
            "seconds": round(time.perf_counter() - t_ep, 1),
        }
        history.append(rec)
        ckpt_path = out_dir / f"epoch_{epoch:03d}.pt"
        save_ckpt(model, template, ckpt_path, rec)
        (out_dir / "history.json").write_text(
            json.dumps({
                "seed": str(seed_path),
                "episodes": len(episodes),
                "frames": total_frames,
                "act_plays": total_acts,
                "history": history,
            }, indent=2) + "\n"
        )
        print(
            f"[stageE] epoch {epoch}/{args.epochs} loss={rec['loss']:.4f} il={rec['il_loss']:.4f} "
            f"kl={rec['kl']:.4f} encD={enc_d:.1e} lstmD={lstm_d:.2e} headD={head_d:.2e} "
            f"nan={nan_skips} time={rec['seconds']:.1f}s saved={ckpt_path.name}",
            flush=True,
        )
        if float(enc_d) != 0.0:
            print(f"[stageE] ABORT: encoder_drift={enc_d}", flush=True)
            return 1

    print(f"[stageE] FINISHED epochs={len(history)} out={out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
