"""Stage A: 5-tick teacher -> 10-tick student distillation (preflight only).

The frozen v80 teacher runs at native 5-tick cadence (``decision_ms=250``,
``sample=True``, ``gate_bias=0.0`` so episodes never deadlock).  The student
warms up from ``Everlight_phase2_run3/upd_050.pt`` and is driven at a 10-tick
cadence while the teacher shadows every 5-tick frame with its own recurrent
state.  Only the ``lstm_core`` + post-LSTM skips/norms + policy/value/decoder
heads are trainable (8,871,978 params); the 7,920,643 pre-LSTM encoder/trunk
params are frozen with a per-epoch 0.0 drift assertion.

Every 10-tick transition (substeps t, t+5) trains four heads:

* gate KL with the 2-step hazard target
  ``p(WAIT) = p_T(WAIT|t) * p_T(WAIT|t+5)``;
* candidate / location / continue KL from the teacher's ACT-conditioned
  logits at t, masked strictly to the legal cells and weighted by
  ``max(p_target(ACT), 0.15)`` so rare cards stay sharp;
* value MSE to the teacher value at t.

Preflight smoke ONLY (the full run is intentionally not wired here)::

    .venv/bin/python -m hog26.distill_10t preflight \
        --iters 2 --games 20 --epochs 2 --chunk 64 --student-drive-prob 0.5
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

# MPS memory budget: ~20.8 GB hard cap / ~16 GB recycle on 32 GB unified memory.
# These MUST be set before torch initialises the MPS backend.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.65")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.50")

import torch

ROOT = Path(__file__).resolve().parent.parent
MAIN_ROOT = ROOT.parent
YES_TREE = ROOT / "refs" / "FirstLight_CR_yes_delay"
if str(YES_TREE) not in sys.path:
    sys.path.insert(0, str(YES_TREE))

import hog26.finetune_everlight as fe  # noqa: E402
from hog26.league2_decks import (  # noqa: E402
    HOG_MIRROR, OPPONENT_NAMES, OPPONENT_POOL,
)
from native_runner.training.v4.policy_session import load_policy_v4  # noqa: E402

V80_CKPT = fe.V80_CKPT
U50_CKPT = MAIN_ROOT / "artifacts" / "Everlight_phase2_run3" / "upd_050.pt"
OUT_DIR = ROOT / "artifacts" / "Everlight_stageA_distill10t"

# Pre-LSTM encoder/trunk (everything that feeds input_projection, inclusive).
# Sum is exactly 7,920,643; the complement (lstm_core + post-LSTM skips/norms
# + policy/value/decoder heads) is exactly 8,871,978.
FROZEN_MODULES = frozenset({
    "effect_encoder", "mechanic_profile_encoder", "active_effect_encoder",
    "card_encoder", "child_encoder", "group_encoder", "tower_encoder",
    "card_token_encoder", "spatial_encoder", "scalar_encoder", "event_encoder",
    "previous_action_encoder", "candidate_encoder", "relation_transformer",
    "input_projection",
})
FROZEN_COUNT = 7_920_643
TRAINABLE_COUNT = 8_871_978
LOSS_KEYS = ("gate_kl", "cand_kl", "loc_kl", "cont_kl", "value_mse")


# ---------------------------------------------------------------------------
# Model / parameter setup
# ---------------------------------------------------------------------------

def load_policy(path: Path, device: str):
    if not Path(path).is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    return load_policy_v4(str(path), device=device).model


def split_params(model):
    """Return (frozen, lstm, heads) param lists and their exact counts."""
    frozen, lstm, heads = [], [], []
    for name, p in model.named_parameters():
        top = name.split(".")[0]
        if top in FROZEN_MODULES:
            frozen.append(p)
        elif top == "lstm_core":
            lstm.append(p)
        else:
            heads.append(p)
    counts = tuple(sum(int(p.numel()) for p in group) for group in (frozen, lstm, heads))
    return frozen, lstm, heads, counts


def freeze_for_distill(model) -> dict:
    frozen, lstm, heads, counts = split_params(model)
    if counts[0] != FROZEN_COUNT:
        raise AssertionError(f"frozen pre-LSTM count {counts[0]} != {FROZEN_COUNT}")
    if counts[1] + counts[2] != TRAINABLE_COUNT:
        raise AssertionError(f"trainable count {counts[1] + counts[2]} != {TRAINABLE_COUNT}")
    for p in frozen:
        p.requires_grad_(False)
    for p in lstm + heads:
        p.requires_grad_(True)
    return {
        "total": counts[0] + counts[1] + counts[2],
        "frozen_pre_lstm": counts[0], "lstm_core": counts[1],
        "post_lstm_heads": counts[2], "trainable": counts[1] + counts[2],
    }


def make_optimizer(model, lr_lstm: float = 3e-5, lr_heads: float = 1e-4):
    _frozen, lstm, heads, _counts = split_params(model)
    return torch.optim.AdamW(
        ({"params": lstm, "lr": lr_lstm}, {"params": heads, "lr": lr_heads}),
        weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8,
    )


def frozen_snapshot(model) -> dict:
    msd = model.state_dict()
    return {n: msd[n].detach().cpu().clone() for n, _p in model.named_parameters()
            if n.split(".")[0] in FROZEN_MODULES}


def frozen_drift(model, ref: dict) -> float:
    """Max |drift| over frozen params; must be exactly 0.0 every epoch."""
    msd = model.state_dict()
    worst = 0.0
    for n, ref_t in ref.items():
        diff = (msd[n].detach().cpu().float() - ref_t.float()).abs().max()
        worst = max(worst, float(diff))
    return worst


def grad_norms(model) -> tuple[float, float]:
    _frozen, lstm, heads, _counts = split_params(model)
    def norm(params):
        sq = sum(float((p.grad.detach().float() ** 2).sum()) for p in params if p.grad is not None)
        return math.sqrt(sq)
    return norm(lstm), norm(heads)


# ---------------------------------------------------------------------------
# Logging bridge: FirstLight observation semantics + differentiable logits
# ---------------------------------------------------------------------------

class ContinueHook:
    """Capture the last ``continue_head`` logits (called once per decode)."""

    def __init__(self, model) -> None:
        self.logits = None
        self._handle = model.continue_head.register_forward_hook(self._hook)

    def _hook(self, _module, _inputs, output):
        self.logits = output

    def clear(self) -> None:
        self.logits = None

    def close(self) -> None:
        self._handle.remove()


def make_shadow(model, batch, *, allowed_delay_bins: bool = True):
    kwargs = {}
    if fe.elixir_multiplier_from_match_scalars is not None:
        kwargs["elixir_multiplier"] = fe.elixir_multiplier_from_match_scalars(batch.match_scalars)
    if allowed_delay_bins:
        kwargs["allowed_delay_bins"] = getattr(model, "_inference_delay_offset_mask", None)
    return fe.ShadowCandidateLegality(batch.candidates, model.config, **kwargs)


class CaptureBridge(fe.InProcessBridge):
    """InProcessBridge that also snapshots ACT-conditioned head logits."""

    def __init__(self, model, *, mode: str, gate_bias: float, device: str) -> None:
        self.capture = None
        self._last_ctx = None
        self._last_batch = None
        self._cont_hook = ContinueHook(model)
        super().__init__(model, mode=mode, gate_bias=gate_bias, capture=True,
                         device=device, spec="everlight")

    def _step(self, frame):
        # Observe-only frames never call _act: clear the snapshot here so a
        # stale capture cannot be mistaken for a fresh 10-tick student slot.
        self.capture = None
        return super()._step(frame)

    def _forward(self, batch, episode_start):
        ctx = super()._forward(batch, episode_start)
        self._last_ctx = ctx
        self._last_batch = batch
        return ctx

    def _act(self, observation) -> dict:
        self.capture = None
        self._last_ctx = None
        self._cont_hook.clear()
        result = super()._act(observation)
        if self._last_ctx is not None:
            with torch.no_grad():
                self.capture = self._make_capture()
        return result

    def _make_capture(self) -> dict:
        model, batch, ctx = self._fl_model, self._last_batch, self._last_ctx
        gate_logits = model.gate_head(ctx.policy_context)[0].float().detach().cpu()
        dec = model._decoder_context(model.decoder_initial(ctx.policy_context), ctx.encoded)
        cand_logits = model.candidate_logits(dec, ctx.encoded.candidate_memory)[0].float().detach().cpu()
        shadow = make_shadow(model, batch)
        legal = shadow.candidate_mask()[0].bool().detach().cpu()
        masked = cand_logits.masked_fill(~legal, -1e9)
        cand_idx = int(masked.argmax().item())
        dev = batch.candidates.mask.device
        idx_t = torch.tensor([cand_idx], dtype=torch.long, device=dev)
        sel_mem = model._selected_candidate_memory(ctx.encoded.candidate_memory, idx_t)
        loc_logits, _keys = model._location_logits(dec, sel_mem, ctx.encoded.spatial_memory)
        loc_logits = loc_logits[0].float().detach().cpu()  # [board_h, board_w]
        placement = shadow.selected_placement(idx_t)[0].bool().detach().cpu()
        cont = self._cont_hook.logits
        cont_logits = (cont[0].float().detach().cpu() if cont is not None
                       else torch.zeros(2, dtype=torch.float32))
        gate_mask = torch.tensor([True, bool(legal.any())])
        p = torch.softmax(gate_logits.masked_fill(~gate_mask, -1e9), dim=-1)
        last = self.trajectory[-1]
        return {
            "batch": last["batch"], "actions": last["actions"],
            "state_pre": last["state_pre"], "episode_start": bool(last["episode_start"]),
            "gate_logits": gate_logits, "cand_logits": cand_logits, "legal": legal,
            "cand_idx": cand_idx, "loc_logits": loc_logits, "placement": placement,
            "cont_logits": cont_logits, "cont_mask": gate_mask.clone(),
            "p_wait": float(p[0]), "p_act": float(p[1]),
            "value": float(last["value"]),
        }

    def close(self) -> None:
        self._cont_hook.close()
        super().close()


class SimpleAntiLeak:
    """Same guard contract as Step 1's live guard, kept local to avoid imports."""

    def __init__(self, ticks: int = 40, *, threshold_milli: int = 9800,
                 start_tick: int = 120) -> None:
        self.ticks, self.threshold_milli, self.start_tick = int(ticks), int(threshold_milli), int(start_tick)
        self.reset()

    def reset(self) -> None:
        self.count = 0
        self.last_tick: int | None = None
        self.n_legal = 0

    def observe(self, *, tick: int, elixir_milli: int, n_legal: int) -> None:
        self.n_legal = int(n_legal)
        dt = 1 if self.last_tick is None else max(1, int(tick) - int(self.last_tick))
        self.last_tick = int(tick)
        if self.ticks <= 0 or int(tick) < self.start_tick or int(elixir_milli) < self.threshold_milli or self.n_legal < 1:
            self.count = 0
            return
        self.count += dt

    def should_force(self, *, gate_wait: bool) -> bool:
        if self.ticks <= 0 or self.count < self.ticks:
            return False
        self.count = 0
        return bool(gate_wait)


class AntiLeakEvalBridge(fe.InProcessBridge):
    """Eval student at gate_bias=0.0 with the live anti-leak guard active.

    A bias of +5 for one act is equivalent to the live WAIT->ACT override:
    the normal decode records that ACT (state stays consistent), and the
    candidate/location are still the model's own argmax.
    """

    def __init__(self, model, *, device: str, anti_leak_ticks: int = 40,
                 base_bias: float = 0.0) -> None:
        self._guard = SimpleAntiLeak(anti_leak_ticks)
        self._last_gate_wait = False
        self._legal = 0
        self._forced_n = 0
        self._base_bias = float(base_bias)
        super().__init__(model, mode="argmax", gate_bias=self._base_bias, capture=True,
                         device=device, spec="everlight")

    def reset(self):
        self._guard.reset()
        self._last_gate_wait = False
        return super().reset()

    def _forward(self, batch, episode_start):
        ctx = super()._forward(batch, episode_start)
        with torch.no_grad():
            self._legal = int(make_shadow(self._fl_model, batch).candidate_mask().sum())
        return ctx

    def _step(self, frame):
        try:
            own = frame.players[int(self.team)]
            self._guard.observe(tick=int(frame.tick), elixir_milli=int(own.elixir_milli),
                                n_legal=self._legal)
        except Exception:
            pass
        return super()._step(frame)

    def _act(self, observation) -> dict:
        self._fl_gate_bias = (5.0 if self._guard.should_force(gate_wait=self._last_gate_wait)
                              else self._base_bias)
        if self._fl_gate_bias:
            self._forced_n += 1
        result = super()._act(observation)
        # decode_action_sequence_v4 emits a "wait" ActionV1 for a WAIT gate,
        # so the decoded list is never empty — read the gate tensor instead.
        if self.trajectory:
            self._last_gate_wait = int(self.trajectory[-1]["actions"].gate[0]) == 0
        return result

    @property
    def forced_count(self) -> int:
        return int(getattr(self, "_forced_n", 0))


class TenTickCaptureBridge(CaptureBridge):
    """Student: forward/decide only on 10-tick slots, observe every 5 ticks."""

    def reset(self):
        self._local_first_tick = None
        return super().reset()

    def _step(self, frame):
        if self._local_first_tick is None:
            self._local_first_tick = int(frame.tick)
        out = super()._step(frame)
        if ((int(frame.tick) - int(self._local_first_tick)) % 10 == 0
                and getattr(self, "_started", False)):
            self._next_act_tick = int(frame.tick) + 10
        return out


# ---------------------------------------------------------------------------
# Aligned 5t -> 10t collection
# ---------------------------------------------------------------------------

def step_bridge(bridge, frame):
    play = bridge.step(frame)
    return play, bridge.capture


def make_transition(student_cap: dict, tcap: dict, tcap_next: dict) -> dict | None:
    """One 10-tick student transition from (t, t+5) teacher frames."""
    if student_cap is None or tcap is None or tcap_next is None:
        return None
    legal = tcap["legal"]
    if student_cap["cand_logits"].shape[0] != legal.shape[0]:
        return None  # candidate views must align for strict masking
    p_wait = float(tcap["p_wait"]) * float(tcap_next["p_wait"])
    # Project the 2-step hazard onto the legal gate support at t: if ACT was
    # illegal at t the student has no ACT cell to put target mass on, and an
    # unprojected target would score a ~1e8 "KL" against the masked -1e9 logit.
    if not bool(tcap["cont_mask"][1]):
        p_wait = 1.0
    p_act = 1.0 - p_wait
    return {
        "batch": student_cap["batch"],
        "state_pre": student_cap["state_pre"],
        "episode_start": student_cap["episode_start"],
        "gate_target": torch.tensor([p_wait, p_act], dtype=torch.float32),
        "cand_logits": tcap["cand_logits"], "cand_mask": legal,
        "loc_logits": tcap["loc_logits"], "loc_mask": tcap["placement"],
        "cont_logits": tcap["cont_logits"], "cont_mask": tcap["cont_mask"],
        "cand_idx": tcap["cand_idx"],
        "value": torch.tensor(float(tcap["value"]), dtype=torch.float32),
        "weight": float(max(p_act, 0.15)),
    }


def collect_iteration(args, *, student_drive_prob: float, seed: int, device: str,
                      student_ckpt: Path | None = None, opponent_names: list[str] | None = None,
                      opponent_decks: dict | None = None):
    """Collect episodes; return per-game transition lists + collection metrics."""
    from royalegym import make_env
    from royalegym.env import AGENTS
    from hog26.arena import EVO_CARDS_26

    teacher = load_policy(V80_CKPT, "cpu")
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = load_policy(student_ckpt or U50_CKPT, device)
    census = freeze_for_distill(student)
    tb = CaptureBridge(teacher, mode="sample", gate_bias=0.0, device="cpu")
    sb = TenTickCaptureBridge(student, mode="argmax", gate_bias=0.0, device=device)
    # Separate recurrent state for the frozen opponent (same weights as the
    # teacher, never trained); teacher shadow and opponent stay independent.
    ob = fe.InProcessBridge(teacher, mode="sample", gate_bias=0.0, device="cpu")
    opp = fe.Opponent("v80", bridge=ob)
    rng = random.Random(seed)
    games: list[list[dict]] = []
    drive: Counter = Counter()
    max_steps = fe.max_steps_for_cadence(250)
    pool = opponent_decks if opponent_decks is not None else OPPONENT_POOL
    try:
        names = list(opponent_names or OPPONENT_NAMES)
        for g in range(args.games):
            name = names[g % len(names)]
            opp_deck = list(pool[name])
            # Mirrored seats: 2 games per deck -> one on each side.
            seat = g % 2
            pair = [list(HOG_MIRROR), opp_deck]
            if seat == 1:
                pair = pair[::-1]
            evolved = tuple(c for c in EVO_CARDS_26 if c in pair[0] and c in pair[1])
            agent_name, opp_name = AGENTS[seat], AGENTS[1 - seat]
            env = make_env(deck=pair, evolved=evolved,
                           command_delay_ticks=20, decision_ms=250)
            env.reset(seed=7000 + g * 131)
            tb.reset()
            sb.reset()
            opp.reset()
            transitions: list[dict] = []
            pending = None  # (student_cap, teacher_cap at t)
            try:
                for _step in range(max_steps):
                    frame = fe.state_to_frame(env, env.battle_state, seat)
                    t_play, t_cap = step_bridge(tb, frame)
                    s_play, s_cap = step_bridge(sb, frame)
                    # Pair the previous student slot's teacher frame t with
                    # this frame's teacher shadow at t+5.
                    if pending is not None and t_cap is not None:
                        tr = make_transition(pending[0], pending[1], t_cap)
                        if tr is not None:
                            transitions.append(tr)
                        pending = None
                    applied, applied_bridge = t_play, tb
                    if s_cap is not None:  # student 10-tick slot
                        pending = (s_cap, t_cap)
                        if rng.random() < student_drive_prob and s_play is not None:
                            applied, applied_bridge = s_play, sb
                            drive["student"] += 1
                        else:
                            drive["teacher"] += 1
                        # Release the unapplied bridge's reservation.
                        unused, unused_play = (
                            (sb, s_play) if applied_bridge is tb else (tb, t_play))
                        if unused_play is not None:
                            unused.sent(False, unused_play)
                    if applied is not None:
                        applied_bridge.sent(True, applied)
                    a_agent = fe.encode_play(env, applied, seat)
                    a_opp = opp.act_play(env, 1 - seat)
                    _obs, _r, term_d, trunc_d, _info = env.step(
                        {agent_name: a_agent, opp_name: a_opp})
                    if bool(term_d.get(agent_name, False)) or bool(trunc_d.get(agent_name, False)):
                        break
            finally:
                env.close()
            games.append(transitions)
    finally:
        tb.close()
        sb.close()
        ob.close()
    return games, {"census": census, "drive": dict(drive)}


# ---------------------------------------------------------------------------
# Distillation training (truncated BPTT, chunk = 64 ten-tick steps)
# ---------------------------------------------------------------------------

def train_chunk(model, chunk: list[dict], opt, hook: ContinueHook, device: str) -> dict:
    obs = [t["batch"].to(device) for t in chunk]
    init = chunk[0]["state_pre"]
    state = fe.RecurrentPolicyStateV4(
        hidden=init.hidden.to(device), cell=init.cell.to(device))
    acc = Counter({k: 0.0 for k in LOSS_KEYS})
    acc["nan"] = 0
    total_loss = None  # single backward per truncated BPTT chunk
    for i, tr in enumerate(chunk):
        ep_start = torch.tensor([bool(tr["episode_start"])], dtype=torch.bool, device=device)
        ctx = model.forward(obs[i], state, episode_start=ep_start, validate=False)
        state = ctx.next_state
        gate_logits, cand_logits = fe.policy_head_logits(model, ctx)
        # Use the TEACHER's strict legal masks for both sides of every KL:
        # a differing student-side mask would put -1e9 on a cell the target
        # assigns mass to, producing a bogus ~1e7 "KL".
        gmask = tr["cont_mask"].to(device)     # [WAIT, ACT] legality at t
        cmask = tr["cand_mask"].to(device)     # [C] legal candidates at t
        # gate KL (2-step hazard target)
        q = tr["gate_target"].to(device)
        s_gate_lp = torch.log_softmax(gate_logits[0].masked_fill(~gmask, -1e9), dim=-1)
        q_lp = torch.log(q.clamp_min(1e-12))
        gate_kl = (q * (q_lp - s_gate_lp)).sum()
        # candidate KL (teacher ACT-conditioned, strict legal mask)
        w = float(tr["weight"])
        t_cand_lp = torch.log_softmax(
            tr["cand_logits"].to(device).masked_fill(~cmask, -1e9), dim=-1).detach()
        s_cand_lp = torch.log_softmax(cand_logits[0].masked_fill(~cmask, -1e9), dim=-1)
        cand_kl = w * (t_cand_lp.exp() * (t_cand_lp - s_cand_lp)).sum()
        # location KL (conditioned on the teacher's argmax candidate)
        dec = model._decoder_context(model.decoder_initial(ctx.policy_context), ctx.encoded)
        idx_t = torch.tensor([int(tr["cand_idx"])], dtype=torch.long, device=device)
        sel_mem = model._selected_candidate_memory(ctx.encoded.candidate_memory, idx_t)
        loc_logits, _keys = model._location_logits(dec, sel_mem, ctx.encoded.spatial_memory)
        loc_mask = tr["loc_mask"].to(device).reshape(1, -1)
        t_loc_lp = torch.log_softmax(
            tr["loc_logits"].to(device).reshape(1, -1).masked_fill(~loc_mask, -1e9), dim=-1).detach()
        s_loc_lp = torch.log_softmax(loc_logits.flatten(1).masked_fill(~loc_mask, -1e9), dim=-1)
        loc_kl = w * (t_loc_lp.exp() * (t_loc_lp - s_loc_lp)).sum()
        # continue KL (ACT-conditioned logits from an argmax forced decode)
        hook.clear()
        model._select_action(obs[i], ctx, sample=False, preselected_act=True, validate=False)
        cmask2 = tr["cont_mask"].to(device)
        ccont = hook.logits[0] if hook.logits is not None else torch.zeros(2, device=device)
        t_cont_lp = torch.log_softmax(
            tr["cont_logits"].to(device).masked_fill(~cmask2, -1e9), dim=-1).detach()
        s_cont_lp = torch.log_softmax(ccont.masked_fill(~cmask2, -1e9), dim=-1)
        cont_kl = w * (t_cont_lp.exp() * (t_cont_lp - s_cont_lp)).sum()
        # value MSE to the teacher value at t
        value_mse = (ctx.value.reshape(-1)[0] - tr["value"].to(device)) ** 2
        parts = (gate_kl, cand_kl, loc_kl, cont_kl, value_mse)
        if not all(bool(torch.isfinite(p)) for p in parts):
            acc["nan"] += 1
            continue
        acc["gate_kl"] += float(gate_kl.detach())
        acc["cand_kl"] += float(cand_kl.detach())
        acc["loc_kl"] += float(loc_kl.detach())
        acc["cont_kl"] += float(cont_kl.detach())
        acc["value_mse"] += float(value_mse.detach())
        step_loss = gate_kl + cand_kl + loc_kl + cont_kl + value_mse
        total_loss = step_loss if total_loss is None else total_loss + step_loss
    if total_loss is not None and bool(torch.isfinite(total_loss)):
        # One backward for the whole chunk: the recurrent state carried from
        # step i into i+1 must stay in the same graph until this single call.
        total_loss.backward()
    else:
        acc["nan"] += 1
    lstm_n, head_n = grad_norms(model)
    all_train = [p for _n, p in model.named_parameters() if p.requires_grad]
    total_norm = torch.nn.utils.clip_grad_norm_(all_train, 1.0)
    if bool(torch.isfinite(total_norm)) and total_loss is not None:
        opt.step()
    else:
        acc["nan"] += 1
    opt.zero_grad(set_to_none=True)
    if device == "mps":
        torch.mps.empty_cache()
    acc["lstm_grad_norm"] = lstm_n
    acc["head_grad_norm"] = head_n
    return dict(acc)


def train_epochs(model, games, ref, args, opt, hook, device) -> list[dict]:
    epochs = []
    for epoch in range(args.epochs):
        acc = Counter({k: 0.0 for k in LOSS_KEYS})
        acc["nan"] = 0
        steps = 0
        for traj in games:
            for start in range(0, len(traj), args.chunk):
                chunk = traj[start:start + args.chunk]
                if not chunk:
                    continue
                one = train_chunk(model, chunk, opt, hook, device)
                steps += len(chunk)
                for k in LOSS_KEYS:
                    acc[k] += float(one[k])
                acc["nan"] += int(one["nan"])
        n = max(1, steps)
        drift = frozen_drift(model, ref)
        epochs.append({
            "epoch": epoch + 1, "steps": steps,
            **{k: round(float(acc[k]) / n, 6) for k in LOSS_KEYS},
            "nan": int(acc["nan"]),
            "frozen_drift": round(drift, 6),
            "lstm_grad_norm": round(float(one.get("lstm_grad_norm", 0.0)), 6),
            "head_grad_norm": round(float(one.get("head_grad_norm", 0.0)), 6),
        })
        print(f"[stageA] epoch {epoch + 1}: "
              + " ".join(f"{k}={epochs[-1][k]:.5f}" for k in LOSS_KEYS)
              + f" nan={epochs[-1]['nan']} drift={drift}", flush=True)
    return epochs


# ---------------------------------------------------------------------------
# Checkpointing / sanity eval
# ---------------------------------------------------------------------------

def save_checkpoint(path: Path, model, template, it: int, census: dict) -> Path:
    """Save a Stage-A checkpoint. ``template`` may be a dict or a ckpt path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(template, (str, Path)):
        template = torch.load(template, map_location="cpu", weights_only=False)
    payload = dict(template)
    payload["model_state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload["checkpoint_id"] = f"stageA_distill10t_iter{it:03d}"
    payload["update_step"] = int(it)
    extra = dict(template.get("extra") or {})
    extra.update({
        "stageA": "5t_teacher_to_10t_student_distill", "iteration": int(it),
        "frozen_pre_lstm_params": int(FROZEN_COUNT),
        "trainable_params": int(TRAINABLE_COUNT),
        "param_census": census,
        "teacher": str(V80_CKPT), "warm_start": str(U50_CKPT),
        "lr_lstm": 3e-5, "lr_heads": 1e-4, "bptt_chunk": 64,
    })
    payload["extra"] = extra
    torch.save(payload, path)
    return path


def sanity_eval(args, ckpt: Path, device: str) -> dict:
    """20 games, 10-tick, student argmax @ bias 0 vs u50 @ 0.50 argmax."""
    student = load_policy(ckpt, device)
    for p in student.parameters():
        p.requires_grad_(False)
    opponent = load_policy(U50_CKPT, device)
    for p in opponent.parameters():
        p.requires_grad_(False)
    # Bias 0.0 with the live Step-1 anti-leak guard active: the guard's
    # WAIT->ACT override is what keeps full-elixir frames from deadlocking.
    agent = AntiLeakEvalBridge(student, device=device, anti_leak_ticks=40)
    opp_bridge = fe.InProcessBridge(opponent, mode="argmax", gate_bias=0.50, device=device)
    wins = losses = draws = deadlocks = 0
    plays: Counter = Counter()
    t0 = time.perf_counter()
    try:
        for g in range(args.eval_games):
            name = OPPONENT_NAMES[g % len(OPPONENT_NAMES)]
            pair = [list(HOG_MIRROR), list(OPPONENT_POOL[name])]
            seat = g % 2
            if seat == 1:
                pair = pair[::-1]
            from royalegym import make_env
            env = make_env(deck=pair, evolved=(), command_delay_ticks=20, decision_ms=500)
            opp = fe.Opponent("v80", bridge=opp_bridge)
            try:
                ep = fe.run_episode(env, agent, opp, seat, 910000 + g * 131, capture=False)
            finally:
                env.close()
            wins += int(ep["won"] == 1)
            losses += int(ep["won"] == 0)
            draws += int(ep["won"] not in (0, 1))
            deadlocks += int(sum(ep["plays"].values()) == 0)
            plays.update(ep["plays"])
    finally:
        agent.close()
        opp_bridge.close()
    n = max(1, args.eval_games)
    return {
        "games": args.eval_games, "decision_ms": 500,
        "wins": wins, "losses": losses, "draws": draws, "deadlocks": deadlocks,
        "win_rate": round(wins / n, 3),
        "per_game": {c: round(float(plays.get(c, 0)) / n, 2)
                     for c in ("Fireball", "Cannon", "HogRider", "Log", "Musketeer", "Skeletons")},
        "cards_per_game": round(float(sum(plays.values())) / n, 2),
        "student_gate_bias": 0.0, "anti_leak_ticks": 40,
        "anti_leak_forced": int(getattr(agent, "_forced_n", 0)),
        "opponent": "p2r3_u50 @ 0.50 argmax",
        "seconds": round(time.perf_counter() - t0, 1),
    }


def live_check(ckpt: Path) -> dict:
    cmd = [sys.executable, "-m", "hog26.play_live",
           "--bot", f"firstlight:{ckpt}", "--check"]
    p = subprocess.run(cmd, cwd=str(MAIN_ROOT), capture_output=True, text=True, timeout=600)
    tail = (p.stdout + p.stderr).strip().splitlines()[-3:]
    return {"rc": int(p.returncode), "tail": tail}


# ---------------------------------------------------------------------------
# Preflight driver
# ---------------------------------------------------------------------------

def preflight(args) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(1234)
    template = torch.load(U50_CKPT, map_location="cpu", weights_only=False)
    collect_times: list[float] = []
    train_times: list[float] = []
    iterations: list[dict] = []
    last_ckpt: Path | None = None
    for it in range(1, args.iters + 1):
        t0 = time.perf_counter()
        games, cinfo = collect_iteration(
            args, student_drive_prob=args.student_drive_prob,
            seed=7000 + it * 977, device=device)
        t_collect = time.perf_counter() - t0
        student = load_policy(U50_CKPT, device)  # re-warm each mini-iteration
        census = freeze_for_distill(student)
        ref = frozen_snapshot(student)
        opt = make_optimizer(student)
        hook = ContinueHook(student)
        t1 = time.perf_counter()
        epochs = train_epochs(student, games, ref, args, opt, hook, device)
        hook.close()
        t_train = time.perf_counter() - t1
        drift = frozen_drift(student, ref)
        if drift != 0.0:
            raise AssertionError(f"frozen trunk drifted by {drift} in iteration {it}")
        last_ckpt = save_checkpoint(
            OUT_DIR / f"iter_{it:03d}.pt", student, template, it, census)
        del student, opt
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        collect_times.append(round(t_collect, 1))
        train_times.append(round(t_train, 1))
        rec = {
            "iteration": it, "games": args.games, "transitions": sum(map(len, games)),
            "collect_s": round(t_collect, 1), "train_s": round(t_train, 1),
            "epochs": epochs, "frozen_drift": drift,
            "census": cinfo["census"], "drive": cinfo["drive"],
            "peak_rss_gb": round(fe.rss_mb() / 1024.0, 2),
        }
        iterations.append(rec)
        print(f"[stageA] iter {it}: collect={t_collect:.1f}s train={t_train:.1f}s "
              f"transitions={rec['transitions']} rss={rec['peak_rss_gb']}GB", flush=True)
    eval_res = sanity_eval(args, last_ckpt, device)
    check = live_check(last_ckpt)
    report = {
        "stage": "A_distill10t_preflight", "device": device,
        "teacher": str(V80_CKPT), "teacher_mode": "sample@gate_bias=0.0",
        "teacher_decision_ms": 250, "student_warm_start": str(U50_CKPT),
        "student_drive_prob": args.student_drive_prob,
        "chunk": args.chunk, "epochs": args.epochs, "games_per_iter": args.games,
        "param_census": iterations[0]["census"],
        "iterations": iterations,
        "wall_s_per_iter": {
            "collect": round(sum(collect_times) / len(collect_times), 1),
            "train": round(sum(train_times) / len(train_times), 1),
            "total": round((sum(collect_times) + sum(train_times)) / len(collect_times), 1),
        },
        "peak_rss_gb": max(r["peak_rss_gb"] for r in iterations),
        "sanity_eval": eval_res, "play_live_check": check,
        "checkpoint": str(last_ckpt),
    }
    # Loss reduction: final epoch < first epoch for every loss head.
    first, last = iterations[0]["epochs"][0], iterations[-1]["epochs"][-1]
    report["loss_reduced"] = {k: bool(last[k] < first[k]) for k in LOSS_KEYS}
    report["zero_nans"] = bool(sum(int(e["nan"]) for i in iterations for e in i["epochs"]) == 0)
    report["gates"] = {
        "param_counts_exact": bool(
            report["param_census"]["frozen_pre_lstm"] == FROZEN_COUNT
            and report["param_census"]["trainable"] == TRAINABLE_COUNT),
        "frozen_drift_zero": bool(all(i["frozen_drift"] == 0.0 for i in iterations)),
        "grads_finite_nonzero": bool(all(
            math.isfinite(e["lstm_grad_norm"]) and e["lstm_grad_norm"] > 0.0
            and math.isfinite(e["head_grad_norm"]) and e["head_grad_norm"] > 0.0
            for i in iterations for e in i["epochs"])),
        "all_losses_reduced": bool(all(report["loss_reduced"].values())),
        "zero_nans": report["zero_nans"],
        "no_deadlocks": bool(eval_res["deadlocks"] == 0),
        "card_rates_healthy": bool(
            eval_res["per_game"]["HogRider"] >= 2.0
            and eval_res["per_game"]["Fireball"] >= 1.0
            and eval_res["per_game"]["Cannon"] >= 1.0),
        "play_live_check_rc0": bool(check["rc"] == 0),
    }
    out = OUT_DIR / "preflight_report.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["gates"], indent=2))
    print(f"[stageA] report: {out}")
    ok = all(report["gates"].values())
    print(f"[stageA] PREFLIGHT {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "verify-speedup"))
    parser.add_argument("--iters", type=int, default=2)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--student-drive-prob", type=float, default=0.5)
    parser.add_argument("--eval-games", type=int, default=20)
    args = parser.parse_args(argv)
    if args.command == "verify-speedup":
        return verify_speedup(args)
    return preflight(args)


# ---------------------------------------------------------------------------
# 20 GB fast path: 40-lane batched collection + RAM-cached encoder summaries
# ---------------------------------------------------------------------------

CACHE_BUDGET_BYTES = 10 * 1024 ** 3  # hard RAM guard for cached encoder tensors


def mps_hygiene() -> None:
    """Recycle MPS allocations and Python garbage at every iteration boundary."""
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


class DistillBatchPolicy(fe.BatchedPolicy):
    """BatchedPolicy that emits Stage-A distillation captures from one forward.

    The base class already runs one concatenated forward for the whole wave and
    records fp16 head logits.  We attach a ``continue_head`` hook and read the
    base class's retained ``_last_ctx`` to derive the *fp32* teacher targets
    (gate/candidate/location/continue logits, strict legal masks, 2-step gate
    probabilities) with no second model pass.
    """

    def __init__(self, model, *, device: str, mode: str, gate_bias: float = 0.0,
                 distill: bool = False) -> None:
        super().__init__(model, device=device, mode=mode, gate_bias=gate_bias,
                         capture=True, cache_encoded=True, trunk_dtype=None)
        self.distill = bool(distill)
        self._distill_hook = ContinueHook(model) if self.distill else None

    def decide(self, items):
        out = super().decide(items)
        if not self.distill or not out:
            return out
        ctx, model = self._last_ctx, self.model
        lane_ids = self._last_lane_ids
        dev = ctx.policy_context.device
        n = len(lane_ids)
        with torch.no_grad():
            gate_logits = model.gate_head(ctx.policy_context).float()
            dec = model._decoder_context(
                model.decoder_initial(ctx.policy_context), ctx.encoded)
            cand_logits = model.candidate_logits(dec, ctx.encoded.candidate_memory).float()
            batch_all = fe.concatenate_padded_tensor_records(
                tuple(self._last_batches)).to(dev)
            shadow = make_shadow(model, batch_all)
            legal = shadow.candidate_mask().bool()
            masked = cand_logits.masked_fill(~legal, -1e9)
            cand_idx = masked.argmax(dim=-1)
            sel_mem = model._selected_candidate_memory(ctx.encoded.candidate_memory, cand_idx)
            loc_logits, _keys = model._location_logits(dec, sel_mem, ctx.encoded.spatial_memory)
            placement = shadow.selected_placement(cand_idx).bool()
            gate_mask = torch.stack(
                (torch.ones(n, dtype=torch.bool, device=dev), legal.any(dim=-1)), dim=-1)
            probs = torch.softmax(gate_logits.masked_fill(~gate_mask, -1e9), dim=-1)
            p_wait = probs[:, 0].cpu().tolist()
            p_act = probs[:, 1].cpu().tolist()
            hook = self._distill_hook.logits
            if hook is not None and hook.shape[0] == n:
                cont = hook.float().cpu()
            else:
                cont = torch.zeros(n, 2, dtype=torch.float32)
        for j, lane in enumerate(lane_ids):
            play, cap = out[lane]
            if cap is None:
                continue
            # Cache the FULL frozen-encoder output for the LSTM-only epochs.
            # Summaries stay fp32; memories fp16. Spatial memory is kept even
            # for WAIT student slots because the location KL is ACT-conditioned
            # on the teacher's argmax candidate.
            e = ctx.encoded
            core_in = model._core_input(e)
            enc = {
                "core_input": core_in[j:j + 1].detach().float().cpu().clone(),
                "scene_state": e.scene_state[j:j + 1].detach().float().cpu().clone(),
                "previous_action_summary": e.previous_action_summary[j:j + 1].detach().float().cpu().clone(),
                "spatial_summary": e.spatial_summary[j:j + 1].detach().float().cpu().clone(),
                "scalar_summary": e.scalar_summary[j:j + 1].detach().float().cpu().clone(),
                "event_summary": e.event_summary[j:j + 1].detach().float().cpu().clone(),
                "candidate_summary": e.candidate_summary[j:j + 1].detach().float().cpu().clone(),
                "token_mask": e.token_mask[j:j + 1].detach().cpu().clone(),
                # fp32 memories: fp16 memories perturb continue-KL by
                # ~1.6e-4, breaking the strict 1e-4 parity gate.  fp32 still
                # fits the 10 GB RAM guard (~7.4 GB for 40 games).
                "token_memory": e.token_memory[j:j + 1].detach().float().cpu().clone(),
                "candidate_memory": e.candidate_memory[j:j + 1].detach().float().cpu().clone(),
                "own_card_memory": e.own_card_memory[j:j + 1].detach().float().cpu().clone(),
                "group_memory": e.group_memory[j:j + 1].detach().float().cpu().clone(),
                "child_memory": e.child_memory[j:j + 1].detach().float().cpu().clone(),
                "spatial_memory": e.spatial_memory[j:j + 1].detach().float().cpu().clone(),
            }
            cap["encoded"] = enc
            dcap = {
                "batch": cap["batch"], "actions": cap["actions"],
                "state_pre": cap["state_pre"], "episode_start": cap["episode_start"],
                "gate_logits": gate_logits[j].float().cpu(),
                "cand_logits": cand_logits[j].float().cpu(),
                "legal": legal[j].bool().cpu(),
                "cand_idx": int(cand_idx[j].item()),
                "loc_logits": loc_logits[j].float().cpu(),
                "placement": placement[j].bool().cpu(),
                "cont_logits": cont[j].float().cpu(),
                "cont_mask": gate_mask[j].bool().cpu(),
                "p_wait": float(p_wait[j]), "p_act": float(p_act[j]),
                "value": float(cap["value"]),
                "encoded": enc,
            }
            out[lane] = (play, dcap)
        return out

    def close(self) -> None:
        if self._distill_hook is not None:
            self._distill_hook.close()
            self._distill_hook = None


def _cache_bytes(enc: dict | None) -> int:
    if not enc:
        return 0
    return sum(int(t.numel()) * t.element_size() for t in enc.values()
               if isinstance(t, torch.Tensor))


def collect_iteration_batched(args, *, student_drive_prob: float, seed: int,
                              device: str, student_ckpt: Path | None = None,
                              opponent_names: list[str] | None = None,
                              opponent_decks: dict | None = None,
                              max_cache_bytes: int = CACHE_BUDGET_BYTES):
    """40 lanes in 1 wave (or 2x20 if the RAM guard trips)."""
    from royalegym import make_env
    from royalegym.env import AGENTS
    from hog26.arena import EVO_CARDS_26

    teacher = load_policy(V80_CKPT, device)
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = load_policy(student_ckpt or U50_CKPT, device)
    census = freeze_for_distill(student)
    # Frozen opponent with independent weights/recurrent state.
    opponent = load_policy(V80_CKPT, device)
    for p in opponent.parameters():
        p.requires_grad_(False)

    tp = DistillBatchPolicy(teacher, device=device, mode="sample", gate_bias=0.0, distill=True)
    sp = DistillBatchPolicy(student, device=device, mode="argmax", gate_bias=0.0, distill=True)
    op = DistillBatchPolicy(opponent, device=device, mode="sample", gate_bias=0.0)

    names = list(opponent_names or OPPONENT_NAMES)
    pool = opponent_decks if opponent_decks is not None else OPPONENT_POOL
    n_lanes = int(args.games)
    # Conservative up-front estimate: ~max_steps/10 student slots per lane.
    est_per_slot = 600_000  # bytes, fp32 memories dominate
    est_total = n_lanes * (fe.max_steps_for_cadence(250) // 4) * est_per_slot
    waves = [list(range(n_lanes))] if est_total <= max_cache_bytes else \
        [list(range(0, n_lanes, 2)), list(range(1, n_lanes, 2))]
    if len(waves) == 2:
        # Split into two contiguous 20-lane waves (not interleaved) so the
        # per-lane RNG consumption order stays 0..N-1.
        half = (n_lanes + 1) // 2
        waves = [list(range(0, half)), list(range(half, n_lanes))]

    lanes: list[dict] = []
    rng = random.Random(seed)
    drive: Counter = Counter()
    cache_bytes = 0
    max_steps = fe.max_steps_for_cadence(250)
    use_2_waves = False
    try:
        for g in range(n_lanes):
            name = names[g % len(names)]
            opp_deck = list(pool[name])
            seat = g % 2
            pair = [list(HOG_MIRROR), opp_deck]
            if seat == 1:
                pair = pair[::-1]
            evolved = tuple(c for c in EVO_CARDS_26 if c in pair[0] and c in pair[1])
            agent_name, opp_name = AGENTS[seat], AGENTS[1 - seat]
            env = make_env(deck=pair, evolved=evolved,
                           command_delay_ticks=20, decision_ms=250)
            env.reset(seed=7000 + g * 131)
            tb = CaptureBridge(teacher, mode="sample", gate_bias=0.0, device=device)
            sb = TenTickCaptureBridge(student, mode="argmax", gate_bias=0.0, device=device)
            ob = fe.InProcessBridge(opponent, mode="sample", gate_bias=0.0, device=device)
            af = fe.state_to_frame(env, env.battle_state, seat)
            of = fe.state_to_frame(env, env.battle_state, 1 - seat)
            tobs = fe.bridge_prepare_obs(tb, af, seat)
            sobs = fe.bridge_prepare_obs(sb, af, seat)
            oobs = fe.bridge_prepare_obs(ob, of, 1 - seat)
            if not (tobs and sobs and oobs):
                raise RuntimeError(f"invalid initial frame for lane {g}")
            fe.bridge_start(tb, af, seat, tobs)
            fe.bridge_start(sb, af, seat, sobs)
            fe.bridge_start(ob, of, 1 - seat, oobs)
            tp.register(g, tb)
            sp.register(g, sb)
            op.register(g, ob)
            lanes.append({
                "g": g, "env": env, "seat": seat, "tb": tb, "sb": sb, "ob": ob,
                "agent_name": agent_name, "opp_name": opp_name,
                "transitions": [], "pending": None, "alive": True,
            })

        for _step in range(max_steps):
            if not any(l["alive"] for l in lanes):
                break
            active_waves = waves
            for w in active_waves:
                t_items, s_items, o_items = [], [], []
                queued_t, queued_s, queued_o = {}, {}, {}
                for g in w:
                    l = lanes[g]
                    if not l["alive"]:
                        continue
                    af = fe.state_to_frame(l["env"], l["env"].battle_state, l["seat"])
                    of = fe.state_to_frame(l["env"], l["env"].battle_state, 1 - l["seat"])
                    tick = int(af.tick)
                    l["af_tick"] = tick
                    if l["tb"]._queued:
                        queued_t[g] = l["tb"]._pop_queued(af, l["seat"])
                    else:
                        o = fe.bridge_prepare_obs(l["tb"], af, l["seat"])
                        if o is not None and tick >= l["tb"]._next_act_tick:
                            t_items.append((g, af, l["seat"], o))
                    if l["sb"]._queued:
                        queued_s[g] = l["sb"]._pop_queued(af, l["seat"])
                    else:
                        o = fe.bridge_prepare_obs(l["sb"], af, l["seat"])
                        if o is not None and tick >= l["sb"]._next_act_tick:
                            s_items.append((g, af, l["seat"], o))
                    if l["ob"]._queued:
                        queued_o[g] = l["ob"]._pop_queued(of, 1 - l["seat"])
                    else:
                        o = fe.bridge_prepare_obs(l["ob"], of, 1 - l["seat"])
                        if o is not None and tick >= l["ob"]._next_act_tick:
                            o_items.append((g, of, 1 - l["seat"], o))
                tres = tp.decide(t_items)
                sres = sp.decide(s_items)
                ores = op.decide(o_items)
                t_g = {x[0] for x in t_items}
                s_g = {x[0] for x in s_items}
                o_g = {x[0] for x in o_items}
                for g in w:
                    l = lanes[g]
                    if g in t_g:
                        l["tb"]._next_act_tick = l["af_tick"] + 5
                    if g in s_g:
                        l["sb"]._next_act_tick = l["af_tick"] + 10
                    if g in o_g:
                        l["ob"]._next_act_tick = l["af_tick"] + 5
                for g in w:
                    l = lanes[g]
                    if not l["alive"]:
                        continue
                    if g in queued_t:
                        t_play, t_cap = queued_t[g], None
                    else:
                        t_play, t_cap = tres.get(g, (None, None))
                    if g in queued_s:
                        s_play, s_cap = queued_s[g], None
                    else:
                        s_play, s_cap = sres.get(g, (None, None))
                    o_play = queued_o.get(g, None) if g in queued_o else ores.get(g, (None, None))[0]
                    if l["pending"] is not None and t_cap is not None:
                        tr = make_transition(l["pending"][0], l["pending"][1], t_cap)
                        if tr is not None:
                            tr["encoded"] = l["pending"][0].get("encoded")
                            l["transitions"].append(tr)
                            cache_bytes += _cache_bytes(tr["encoded"])
                        l["pending"] = None
                    applied, applied_bridge = t_play, l["tb"]
                    if s_cap is not None:
                        l["pending"] = (s_cap, t_cap)
                        if rng.random() < student_drive_prob and s_play is not None:
                            applied, applied_bridge = s_play, l["sb"]
                            drive["student"] += 1
                        else:
                            drive["teacher"] += 1
                        unused, unused_play = ((l["sb"], s_play) if applied_bridge is l["tb"]
                                               else (l["tb"], t_play))
                        if unused_play is not None:
                            unused.sent(False, unused_play)
                    if applied is not None:
                        applied_bridge.sent(True, applied)
                    a_agent = fe.encode_play(l["env"], applied, l["seat"])
                    a_opp = fe.encode_play(l["env"], o_play, 1 - l["seat"])
                    if o_play is not None:
                        l["ob"].sent(True, o_play)
                    _obs, _r, td, trd, _info = l["env"].step(
                        {l["agent_name"]: a_agent, l["opp_name"]: a_opp})
                    if bool(td.get(l["agent_name"], False)) or bool(trd.get(l["agent_name"], False)):
                        l["alive"] = False
            if cache_bytes > max_cache_bytes and not use_2_waves:
                use_2_waves = True
                half = (n_lanes + 1) // 2
                waves = [list(range(0, half)), list(range(half, n_lanes))]
    finally:
        for l in lanes:
            tp.unregister(l["g"])
            sp.unregister(l["g"])
            op.unregister(l["g"])
            try:
                l["env"].close()
                l["tb"].close(); l["sb"].close(); l["ob"].close()
            except Exception:
                pass
        tp.close(); sp.close(); op.close()
    games = [l["transitions"] for l in lanes]
    return games, {"census": census, "drive": dict(drive),
                   "cache_bytes": cache_bytes, "waves": len(waves),
                   "switched_to_2_waves": use_2_waves}


def _enc_from_cache(enc: dict, device: str):
    fields = {}
    for name in fe._ENCODED_FP32_FIELDS:
        t = enc.get(name)
        if t is None:
            continue
        fields[name] = t.to(device)
    missing = [name for name in fe._ENCODED_FP32_FIELDS if name not in fields]
    if missing:
        raise RuntimeError(f"cached encoder fields missing: {missing}")
    return fe._cast_encoded_fp32(fe.EncodedObservationV4(**fields))


def train_chunk_cached(model, chunk: list[dict], opt, hook: ContinueHook,
                       device: str) -> dict:
    """Same losses/grads as train_chunk, but the frozen encoder is never run."""
    encs = [_enc_from_cache(t["encoded"], device) for t in chunk]
    cores = [t["encoded"]["core_input"].to(device) for t in chunk]
    init = chunk[0]["state_pre"]
    state = fe.RecurrentPolicyStateV4(
        hidden=init.hidden.to(device), cell=init.cell.to(device))
    acc = Counter({k: 0.0 for k in LOSS_KEYS})
    acc["nan"] = 0
    total_loss = None
    for i, tr in enumerate(chunk):
        ep_start = torch.tensor([bool(tr["episode_start"])], dtype=torch.bool, device=device)
        # Frozen encoders AND input_projection are bypassed: only the
        # trainable lstm_core + post-LSTM skips/norms/heads run here.
        keep = (~ep_start).unsqueeze(-1).to(torch.float32)
        hidden = state.hidden.float() * keep
        cell = state.cell.float() * keep
        with torch.autocast(device_type=device, enabled=False):
            next_h, next_c = model.lstm_core(cores[i].float(), (hidden, cell))
        ctx = model._policy_context(encs[i], next_h, next_c)
        state = ctx.next_state
        gate_logits, cand_logits = fe.policy_head_logits(model, ctx)
        gmask = tr["cont_mask"].to(device)
        cmask = tr["cand_mask"].to(device)
        q = tr["gate_target"].to(device)
        s_gate_lp = torch.log_softmax(gate_logits[0].masked_fill(~gmask, -1e9), dim=-1)
        q_lp = torch.log(q.clamp_min(1e-12))
        gate_kl = (q * (q_lp - s_gate_lp)).sum()
        w = float(tr["weight"])
        t_cand_lp = torch.log_softmax(
            tr["cand_logits"].to(device).masked_fill(~cmask, -1e9), dim=-1).detach()
        s_cand_lp = torch.log_softmax(cand_logits[0].masked_fill(~cmask, -1e9), dim=-1)
        cand_kl = w * (t_cand_lp.exp() * (t_cand_lp - s_cand_lp)).sum()
        dec = model._decoder_context(model.decoder_initial(ctx.policy_context), ctx.encoded)
        idx_t = torch.tensor([int(tr["cand_idx"])], dtype=torch.long, device=device)
        sel_mem = model._selected_candidate_memory(ctx.encoded.candidate_memory, idx_t)
        loc_logits, _keys = model._location_logits(dec, sel_mem, ctx.encoded.spatial_memory)
        loc_mask = tr["loc_mask"].to(device).reshape(1, -1)
        t_loc_lp = torch.log_softmax(
            tr["loc_logits"].to(device).reshape(1, -1).masked_fill(~loc_mask, -1e9), dim=-1).detach()
        s_loc_lp = torch.log_softmax(loc_logits.flatten(1).masked_fill(~loc_mask, -1e9), dim=-1)
        loc_kl = w * (t_loc_lp.exp() * (t_loc_lp - s_loc_lp)).sum()
        hook.clear()
        model._select_action(tr["batch"].to(device), ctx,
                             sample=False, preselected_act=True, validate=False)
        cmask2 = tr["cont_mask"].to(device)
        ccont = hook.logits[0] if hook.logits is not None else torch.zeros(2, device=device)
        t_cont_lp = torch.log_softmax(
            tr["cont_logits"].to(device).masked_fill(~cmask2, -1e9), dim=-1).detach()
        s_cont_lp = torch.log_softmax(ccont.masked_fill(~cmask2, -1e9), dim=-1)
        cont_kl = w * (t_cont_lp.exp() * (t_cont_lp - s_cont_lp)).sum()
        value_mse = (ctx.value.reshape(-1)[0] - tr["value"].to(device)) ** 2
        parts = (gate_kl, cand_kl, loc_kl, cont_kl, value_mse)
        if not all(bool(torch.isfinite(p)) for p in parts):
            acc["nan"] += 1
            continue
        for k, p in zip(LOSS_KEYS, parts):
            acc[k] += float(p.detach())
        step_loss = gate_kl + cand_kl + loc_kl + cont_kl + value_mse
        total_loss = step_loss if total_loss is None else total_loss + step_loss
    if total_loss is not None and bool(torch.isfinite(total_loss)):
        total_loss.backward()
    else:
        acc["nan"] += 1
    lstm_n, head_n = grad_norms(model)
    all_train = [p for _n, p in model.named_parameters() if p.requires_grad]
    total_norm = torch.nn.utils.clip_grad_norm_(all_train, 1.0)
    if bool(torch.isfinite(total_norm)) and total_loss is not None:
        opt.step()
    else:
        acc["nan"] += 1
    opt.zero_grad(set_to_none=True)
    if device == "mps":
        torch.mps.empty_cache()
    acc["lstm_grad_norm"], acc["head_grad_norm"] = lstm_n, head_n
    return dict(acc)


def train_epochs_cached(model, games, ref, args, opt, hook, device) -> list[dict]:
    epochs = []
    for epoch in range(args.epochs):
        acc = Counter({k: 0.0 for k in LOSS_KEYS})
        acc["nan"] = 0
        steps = 0
        one = {}
        for traj in games:
            for start in range(0, len(traj), args.chunk):
                chunk = traj[start:start + args.chunk]
                if not chunk:
                    continue
                one = train_chunk_cached(model, chunk, opt, hook, device)
                steps += len(chunk)
                for k in LOSS_KEYS:
                    acc[k] += float(one[k])
                acc["nan"] += int(one["nan"])
        n = max(1, steps)
        drift = frozen_drift(model, ref)
        epochs.append({
            "epoch": epoch + 1, "steps": steps,
            **{k: round(float(acc[k]) / n, 6) for k in LOSS_KEYS},
            "nan": int(acc["nan"]), "frozen_drift": round(drift, 6),
            "lstm_grad_norm": round(float(one.get("lstm_grad_norm", 0.0)), 6),
            "head_grad_norm": round(float(one.get("head_grad_norm", 0.0)), 6),
        })
    return epochs


def _populate_cache_from_batches(model, games, device) -> int:
    """Populate the RAM cache from OLD transitions with the frozen encoder.

    Used by the parity benchmark so OLD and NEW training see *identical*
    gameplay data; the only difference under test is the training forward.
    """
    n = 0
    for traj in games:
        for tr in traj:
            with torch.no_grad():
                e = model.encode_observation(tr["batch"].to(device), validate=False)
                core_in = model._core_input(e)
            enc = {"core_input": core_in[0:1].detach().float().cpu().clone()}
            for name in fe._ENCODED_FP32_FIELDS:
                t = getattr(e, name)[0:1].detach()
                enc[name] = (t.cpu().clone() if name == "token_mask"
                             else t.float().cpu().clone())
            tr["encoded"] = enc
            n += 1
    return n


def _semantic_check(games, cinfo) -> dict:
    total = bad_target = bad_mask = nans = 0
    for traj in games:
        for tr in traj:
            total += 1
            q = tr["gate_target"]
            if abs(float(q[0]) + float(q[1]) - 1.0) > 1e-6 or not (
                    0.0 <= float(q[0]) <= 1.0):
                bad_target += 1
            # Empty candidate/placement masks are legitimate at low elixir;
            # WAIT must always stay legal, and ACT must be legal iff there is
            # at least one legal candidate.
            for key in ("cand_mask", "loc_mask", "cont_mask"):
                if tr[key].dtype != torch.bool:
                    bad_mask += 1
            cont = tr["cont_mask"]
            if not bool(cont[0]) or (bool(cont[1]) != (int(tr["cand_mask"].sum()) > 0)):
                bad_mask += 1
            if int(tr["loc_mask"].numel()) != int(tr["loc_logits"].numel()):
                bad_mask += 1
            for key in ("cand_logits", "loc_logits", "cont_logits"):
                if not bool(torch.isfinite(tr[key]).all()):
                    nans += 1
    return {
        "transitions": total, "drive": cinfo["drive"],
        "bad_2step_targets": bad_target, "bad_legal_masks": bad_mask,
        "nonfinite_targets": nans,
        "waves": cinfo["waves"], "cache_gb": round(cinfo["cache_bytes"] / 1024 ** 3, 2),
        "pass": bool(total > 0 and bad_target == 0 and bad_mask == 0 and nans == 0),
    }


def verify_speedup(args) -> int:
    """Fixed-seed 1-iteration benchmark: training parity, integrity, throughput."""
    OUT = OUT_DIR / "speedup_verify"
    OUT.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(1234)
    template = torch.load(U50_CKPT, map_location="cpu", weights_only=False)
    seed = 7000 + 977
    names = OPPONENT_NAMES[:args.games]

    def _train(games, cached):
        student = load_policy(U50_CKPT, device)
        census = freeze_for_distill(student)
        ref = frozen_snapshot(student)
        opt = make_optimizer(student)
        hook = ContinueHook(student)
        fn = train_epochs_cached if cached else train_epochs
        t0 = time.perf_counter()
        epochs = fn(student, games, ref, args, opt, hook, device)
        dt = time.perf_counter() - t0
        hook.close()
        drift = frozen_drift(student, ref)
        del student, opt
        mps_hygiene()
        return epochs, dt, drift, census

    # OLD collector supplies the fixed-seed gameplay data for BOTH trainers.
    t0 = time.perf_counter()
    games_old, c_old = collect_iteration(
        args, student_drive_prob=args.student_drive_prob, seed=seed,
        device=device, opponent_names=names)
    t_collect_old = time.perf_counter() - t0
    enc_model = load_policy(U50_CKPT, device)
    n_cached = _populate_cache_from_batches(enc_model, games_old, device)
    del enc_model
    mps_hygiene()
    old_epochs, t_train_old, drift_old, census = _train(games_old, False)
    new_epochs, t_train_new, drift_new, _census = _train(games_old, True)

    diff = {k: round(abs(float(old_epochs[-1][k]) - float(new_epochs[-1][k])), 9)
            for k in LOSS_KEYS + ("lstm_grad_norm", "head_grad_norm")}
    nans = sum(e["nan"] for e in old_epochs + new_epochs)

    # NEW batched collector: same seed/games; action trajectories are NOT
    # bit-identical (batched sampling consumes RNG in lane order rather than
    # game order), so this check validates target/mask semantics, not actions.
    t0 = time.perf_counter()
    games_new, c_new = collect_iteration_batched(
        args, student_drive_prob=args.student_drive_prob, seed=seed,
        device=device, opponent_names=names)
    t_collect_new = time.perf_counter() - t0
    semantics = _semantic_check(games_new, c_new)

    ckpt = save_checkpoint(OUT / "verify_iter.pt", load_policy(U50_CKPT, device),
                           template, 1, census)
    check = live_check(ckpt)
    mps_hygiene()

    # 40-game throughput with the NEW path.
    big = argparse.Namespace(**vars(args))
    big.games = 40
    t0 = time.perf_counter()
    games40, c40 = collect_iteration_batched(
        big, student_drive_prob=args.student_drive_prob, seed=seed, device=device)
    t_collect40 = time.perf_counter() - t0
    student = load_policy(U50_CKPT, device)
    ref = frozen_snapshot(student)
    freeze_for_distill(student)
    opt = make_optimizer(student)
    hook = ContinueHook(student)
    t0 = time.perf_counter()
    ep40 = train_epochs_cached(student, games40, ref, big, opt, hook, device)
    t_train40 = time.perf_counter() - t0
    hook.close()
    del student, opt
    mps_hygiene()
    peak_rss = round(fe.rss_mb() / 1024.0, 2)
    report = {
        "games": args.games, "seed": seed, "epochs": args.epochs, "chunk": args.chunk,
        "device": device, "env": {
            "PYTORCH_MPS_HIGH_WATERMARK_RATIO": os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO"),
            "PYTORCH_MPS_LOW_WATERMARK_RATIO": os.environ.get("PYTORCH_MPS_LOW_WATERMARK_RATIO"),
            "trunk_dtype": None,
        },
        "train_parity": diff,
        "parity_pass": bool(all(v < 1e-4 for v in diff.values())),
        "integrity": {
            "nan": nans, "frozen_drift_old": drift_old,
            "frozen_drift_new": drift_new, "play_live_check": check,
        },
        "integrity_pass": bool(nans == 0 and drift_old == 0.0 and drift_new == 0.0
                               and check["rc"] == 0),
        "collection": {
            "old": {"collect_s": round(t_collect_old, 1),
                    "transitions": sum(map(len, games_old)), "drive": c_old["drive"]},
            "new": {"collect_s": round(t_collect_new, 1),
                    "transitions": sum(map(len, games_new)), "drive": c_new["drive"]},
            "semantics": semantics,
            "note": "OLD/NEW action trajectories diverge: batched sampling consumes "
                    "the global RNG in lane order, not sequential game order. Loss "
                    "parity is therefore measured on identical OLD-collected data.",
        },
        "train_times_s": {"old": round(t_train_old, 1), "new": round(t_train_new, 1),
                          "cached_transitions": n_cached},
        "throughput_40": {
            "collect_s": round(t_collect40, 1), "train_s": round(t_train40, 1),
            "total_s_per_iter": round(t_collect40 + t_train40, 1),
            "peak_rss_gb": peak_rss, "waves": c40["waves"],
            "switched_to_2_waves": c40["switched_to_2_waves"],
            "cache_gb": round(c40["cache_bytes"] / 1024 ** 3, 2),
            "epochs": ep40,
        },
        "ram_pass": bool(peak_rss <= 20.0),
    }
    report["pass"] = bool(report["parity_pass"] and report["integrity_pass"]
                          and report["ram_pass"] and semantics["pass"])
    out = OUT / "speedup_report.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in
                      ("train_parity", "parity_pass", "integrity_pass", "ram_pass", "pass")}, indent=2))
    print(f"[speedup] report: {out}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
