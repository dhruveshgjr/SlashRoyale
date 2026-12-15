"""Stage 1 controlled throughput experiments on the frozen-trunk Everlight V4 PPO.

This module is an *experimental* harness.  It never writes to production
checkpoints: every artifact lives under artifacts/stage1_throughput/<tag>/.
All optimizations are feature-flagged and default off, so the immutable
Phase 0.6 baseline remains reproducible from the same harness.

Modes:
  smoke            small disposable rollout + one update, with diagnostics
  verify-capture   FP32 original vs optimized capture equivalence
  verify-precollate original vs pre-collated PPO on deterministic data
  fp16-fidelity    >=10k deterministic observations, fp32 vs fp16 rollout forward
  batch-bench      B=40+40 separate vs B=80 combined frozen-trunk forward
  full             limited-update 40-lane controlled comparison

Usage: PYTHONPATH=. .venv/bin/python -m hog26.stage1_pipeline --mode ... --tag ...
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import json
import math
import resource
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import torch

import hog26.finetune_everlight as fe
from hog26.phase2_run3 import OPP_GROUPS, build_specs

ROOT = fe.ROOT
OUT_ROOT = ROOT / "artifacts" / "stage1_throughput"
LIVE_WARM = Path("/Users/dhruveshgujar/Desktop/Slash_royale/artifacts/Everlight_phase2_run2/upd_075.pt")
SEED = 20261215

# ---------------------------------------------------------------------------
# instrumentation

class Timer:
    """Accumulate wall-clock seconds per named component."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.t: dict[str, float] = Counter()
        self.calls: dict[str, int] = Counter()

    @contextlib.contextmanager
    def measure(self, key: str):
        if not self.enabled:
            yield
            return
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.t[key] += time.perf_counter() - t0
            self.calls[key] += 1

    def snapshot(self) -> dict[str, float]:
        return {f"{k}_s": round(float(v), 4) for k, v in self.t.items()} | {
            f"{k}_calls": int(v) for k, v in self.calls.items()
        }


_TIMER: Timer | None = None
_MODEL_KEYS: dict[int, str] = {}
_PATCHES: list[tuple[object, str, object]] = []


def _patch(obj, name: str, value) -> None:
    _PATCHES.append((obj, name, getattr(obj, name)))
    setattr(obj, name, value)


def install_profiler(timer: Timer, models: dict[str, object]) -> None:
    """Instrument high-level components without changing any computation."""
    global _TIMER
    _TIMER = timer
    _MODEL_KEYS.clear()
    for key, m in models.items():
        _MODEL_KEYS[id(m)] = key

    orig_forward = type(next(iter(models.values()))).forward

    def timed_forward(self, batch, state, *args, **kwargs):
        key = _MODEL_KEYS.get(id(self), "other")
        with timer.measure(f"forward_{key}"):
            return orig_forward(self, batch, state, *args, **kwargs)

    _patch(type(next(iter(models.values()))), "forward", timed_forward)

    orig_heads = fe.policy_head_logits

    def timed_heads(model, ctx):
        key = _MODEL_KEYS.get(id(model), "other")
        with timer.measure(f"head_logits_{key}"):
            return orig_heads(model, ctx)

    _patch(fe, "policy_head_logits", timed_heads)

    orig_cat = fe.concatenate_padded_tensor_records

    def timed_cat(values):
        with timer.measure("tensorize_concat"):
            return orig_cat(values)

    _patch(fe, "concatenate_padded_tensor_records", timed_cat)

    orig_decode = fe.decode_action_sequence_v4

    def timed_decode(*args, **kwargs):
        with timer.measure("decode"):
            return orig_decode(*args, **kwargs)

    _patch(fe, "decode_action_sequence_v4", timed_decode)

    orig_gae = fe.prepare_episode_gae

    def timed_gae(*args, **kwargs):
        with timer.measure("gae"):
            return orig_gae(*args, **kwargs)

    _patch(fe, "prepare_episode_gae", timed_gae)

    orig_audit = fe.epoch_kl_audit_full

    def timed_audit(*args, **kwargs):
        with timer.measure("anchor_audit"):
            return orig_audit(*args, **kwargs)

    _patch(fe, "epoch_kl_audit_full", timed_audit)


def remove_profiler() -> None:
    global _TIMER
    for obj, name, old in reversed(_PATCHES):
        try:
            setattr(obj, name, old)
        except Exception:
            pass
    _PATCHES.clear()
    _MODEL_KEYS.clear()
    _TIMER = None


def mem_state() -> dict:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = raw / 1048576.0 if sys.platform == "darwin" else raw / 1024.0
    out = {"rss_mb": round(rss_mb, 1), "mps_mb": 0.0, "mem_pressure_free_pct": None}
    if torch.backends.mps.is_available():
        try:
            out["mps_mb"] = round(torch.mps.current_allocated_memory() / 1e6, 1)
        except Exception:
            pass
    try:
        txt = subprocess.run(["memory_pressure"], capture_output=True, text=True,
                             timeout=5, check=False).stdout
        for line in txt.splitlines():
            if "System-wide memory free percentage" in line:
                out["mem_pressure_free_pct"] = int(line.rsplit(":", 1)[1].strip().rstrip("%"))
    except Exception:
        pass
    return out


def check_memory_guard(state: dict, *, hard: bool = True) -> str | None:
    if state["rss_mb"] >= 22000:
        return f"HARD STOP: RSS {state['rss_mb']:.0f} MB >= 22000 MB"
    if state["rss_mb"] >= 20000:
        return f"SOFT STOP: RSS {state['rss_mb']:.0f} MB >= 20000 MB"
    if state["mem_pressure_free_pct"] is not None and state["mem_pressure_free_pct"] < 10:
        return f"SOFT STOP: memory free {state['mem_pressure_free_pct']}% < 10%"
    return None


# ---------------------------------------------------------------------------
# optimized capture path (Optimization A)

def fast_decide(self, items):
    """Drop-in BatchedPolicy.decide with bulk capture/copy and no dead per-lane GPU ops."""
    if not items:
        return {}
    from royaleviser.model import Names  # noqa: F401

    _pt = time.perf_counter() if self.profile is not None else 0.0
    batches, obs_maps, lane_ids = [], {}, []
    for lane, frame, team, obs in items:
        observation = ObservationV1.from_mapping(obs)
        batch = self.bridges[lane]._tensorizer.tensorize(observation, validate=False)
        batches.append(batch)
        obs_maps[lane] = (observation, frame, team)
        lane_ids.append(lane)
    batch_cpu = fe.concatenate_padded_tensor_records(tuple(batches))
    batch = batch_cpu.to(self.device)
    if self.profile is not None:
        self.profile[f"{self.profile_prefix}_tensorize"] += time.perf_counter() - _pt
        _pt = time.perf_counter()
    hidden = torch.cat([self.bridges[i]._fl_state.hidden for i in lane_ids], 0).to(self.device)
    cell = torch.cat([self.bridges[i]._fl_state.cell for i in lane_ids], 0).to(self.device)
    state = fe.RecurrentPolicyStateV4(hidden=hidden, cell=cell)
    ep_start = torch.tensor(
        [bool(self.bridges[i]._fl_first) for i in lane_ids], dtype=torch.bool, device=self.device)
    model = self.model
    _bf16_ctx = (torch.autocast("mps", dtype=torch.bfloat16)
                 if self.bf16_nograd and self.device.type == "mps" else contextlib.nullcontext())
    with torch.no_grad():
        ctx = fe._forward_policy_context(
            model, batch, state, ep_start, device=self.device,
            trunk_dtype=self.trunk_dtype, bf16_nograd=self.bf16_nograd)
        with _bf16_ctx:
            cap_gate = cap_cand = None
            if self.capture:
                cap_gate, cap_cand = fe.policy_head_logits(model, ctx)
            if self.mode == "sample":
                output = model._select_action(batch, ctx, sample=True, validate=False)
            else:
                gate_mask, cand_mask = fe.legality_masks(model, batch)
                gate_logits = model.gate_head(ctx.policy_context).float()
                masked = gate_logits.clone()
                masked[:, 1] = masked[:, 1].masked_fill(~cand_mask.any(dim=-1), -1e9)
                biased = masked.clone()
                biased[:, 1] += self.gate_bias
                preselected = torch.argmax(biased, dim=-1)
                output = model._decode(
                    batch, ctx, sample=False, forced_actions=None,
                    gate_temperature=1.0, action_temperature=1.0, continue_temperature=1.0,
                    validate=False, preselected_gate=preselected)
        if self.anchor_shared and self.anchor_model is not None:
            _at0 = time.perf_counter()
            actx = self.anchor_model._policy_context(
                ctx.encoded, ctx.next_state.hidden, ctx.next_state.cell)
            ag_t, ac_t = fe.policy_head_logits(self.anchor_model, actx)
            agm_t, acm_t = fe.legality_masks(self.anchor_model, batch)
            aev = self.anchor_model._evaluate_sparse_forced_actions(
                batch, actx, output.actions,
                gate_temperature=float(self.anchor_model.ppo_gate_temperature),
                action_temperature=float(self.anchor_model.ppo_action_temperature),
                continue_temperature=float(self.anchor_model.ppo_continue_temperature),
                validate=False, return_components=True)
            _acomp = aev[2]
            ag_cpu = ag_t.half().cpu()
            ac_cpu = ac_t.half().cpu()
            agm_cpu = agm_t.cpu()
            acm_cpu = acm_t.cpu()
            at_cpu = _acomp.target_log_prob.reshape(len(lane_ids), -1).sum(dim=-1).detach().cpu().float()
            acont_cpu = _acomp.continue_log_prob.reshape(len(lane_ids)).detach().cpu().float()
            if self.profile is not None:
                _k = f"{self.profile_prefix}_anchor_forward"
                self.profile[_k] = self.profile.get(_k, 0.0) + (time.perf_counter() - _at0)
        elif self.anchor_model is not None:
            _at0 = time.perf_counter()
            ah, ac_ = [], []
            for i in lane_ids:
                st = self._anchor_states.get(i)
                if st is None:
                    st = self.anchor_model.initial_state(1, device=self.device)
                ah.append(st.hidden)
                ac_.append(st.cell)
            a_state = fe.RecurrentPolicyStateV4(
                hidden=torch.cat(ah, 0).to(self.device), cell=torch.cat(ac_, 0).to(self.device))
            _abf16 = (torch.autocast("mps", dtype=torch.bfloat16)
                      if self.anchor_bf16 and self.device.type == "mps" else contextlib.nullcontext())
            with _abf16:
                actx = self.anchor_model.forward(batch, a_state, episode_start=ep_start, validate=False)
                ag_t, ac_t = fe.policy_head_logits(self.anchor_model, actx)
                agm_t, acm_t = fe.legality_masks(self.anchor_model, batch)
            for j2, i in enumerate(lane_ids):
                self._anchor_states[i] = fe.RecurrentPolicyStateV4(
                    hidden=actx.next_state.hidden[j2:j2 + 1].detach().clone(),
                    cell=actx.next_state.cell[j2:j2 + 1].detach().clone())
            ag_cpu = ag_t.half().cpu()
            ac_cpu = ac_t.half().cpu()
            agm_cpu = agm_t.cpu()
            acm_cpu = acm_t.cpu()
            at_cpu = acont_cpu = None
            if self.profile is not None:
                _k = f"{self.profile_prefix}_anchor_forward"
                self.profile[_k] = self.profile.get(_k, 0.0) + (time.perf_counter() - _at0)
    if self.profile is not None:
        self.profile[f"{self.profile_prefix}_forward"] += time.perf_counter() - _pt
        _pt = time.perf_counter()

    # --- OPT A: one bulk transfer per field instead of per-lane GPU clones ---
    _cp = time.perf_counter() if _TIMER is not None else 0.0
    actions_cpu = output.actions.to("cpu") if self.cpu_decode else output.actions
    dec_batch = batch_cpu if self.cpu_decode else batch
    bulk: dict[str, object] = {}
    if self.capture:
        bulk["logp"] = output.log_prob.detach().cpu()
        bulk["value"] = output.value.detach().cpu()
        bulk["gate_logp"] = output.action_components.gate_log_prob.detach().cpu()
        bulk["cand_logp"] = output.action_components.candidate_log_prob.detach().cpu().sum(dim=-1)
        bulk["target_logp"] = output.action_components.target_log_prob.detach().cpu().sum(dim=-1)
        bulk["cont_logp"] = output.action_components.continue_log_prob.detach().cpu()
        bulk["gate"] = actions_cpu.gate
        bulk["ep"] = ep_start.detach().cpu()
        bulk["hidden_pre"] = hidden.detach().cpu()
        bulk["cell_pre"] = cell.detach().cpu()
        bulk["hidden_next"] = output.next_state.hidden.detach().cpu()
        bulk["cell_next"] = output.next_state.cell.detach().cpu()
        if cap_gate is not None:
            bulk["gate_logits"] = cap_gate.half().cpu()
            bulk["cand_logits"] = cap_cand.half().cpu()
        if self.cache_encoded:
            e = ctx.encoded
            enc_cpu: dict[str, torch.Tensor] = {}
            for name in ("scene_state", "spatial_summary", "scalar_summary",
                         "event_summary", "candidate_summary", "token_mask"):
                enc_cpu[name] = getattr(e, name).detach().cpu()
            for name in ("token_memory", "candidate_memory"):
                enc_cpu[name] = getattr(e, name).detach().half().cpu()
            act_rows = [j for j, lane in enumerate(lane_ids)
                        if int(bulk["gate"][j]) == fe.GATE_ACT]
            if act_rows:
                idx = torch.tensor(act_rows, device=e.spatial_memory.device)
                enc_cpu["spatial_memory"] = e.spatial_memory.index_select(0, idx).detach().half().cpu()
            else:
                enc_cpu["spatial_memory"] = None
            enc_cpu["spatial_shape"] = tuple(int(s) for s in e.spatial_memory.shape[1:])
            bulk["encoded"] = enc_cpu
    out: dict[int, tuple] = {}
    for j, lane in enumerate(lane_ids):
        bridge = self.bridges[lane]
        observation, frame, team = obs_maps[lane]
        decoded = fe.decode_action_sequence_v4(
            actions_cpu, dec_batch.candidates, row=j, observation=observation,
            catalog=bridge._tensorizer.catalog, deck=bridge._tensorizer.deck,
            card_costs=bridge._tensorizer.card_costs,
            ability_id_by_vocab_id=bridge._tensorizer.ability_id_by_vocab_id,
            horizontal_mirror=bridge._tensorizer.perspective.horizontal_mirror,
            hand_slot_permutation=bridge._tensorizer.perspective.hand_slot_permutation,
            config=bridge._tensorizer.config, base_latency_ticks=1, base_latency_ms=0.0,
            validate=False)
        bridge._tensorizer.record_action(actions_cpu, dec_batch, row=j, validate=False)
        # Recurrent state stays on the policy device (cpu copies here wedged
        # the earlier Metal run); one row-clone per lane, as in the baseline.
        bridge._fl_state = fe.RecurrentPolicyStateV4(
            hidden=output.next_state.hidden[j:j + 1].detach().clone(),
            cell=output.next_state.cell[j:j + 1].detach().clone())
        bridge._fl_first = False
        bridge._pending_events = []
        play = bridge._actions_to_play(frame, team, [a.to_dict() for a in decoded.actions])
        cap = None
        if self.capture:
            act_j = bool(int(bulk["gate"][j]) == fe.GATE_ACT)
            enc_row = None
            if self.cache_encoded:
                ec = bulk["encoded"]
                enc_row = {k: ec[k][j:j + 1].clone()
                           for k in ("scene_state", "spatial_summary", "scalar_summary",
                                     "event_summary", "candidate_summary", "token_mask",
                                     "token_memory", "candidate_memory")}
                sp = ec["spatial_memory"]
                if sp is not None:
                    pos = sum(1 for jj in range(j) if int(bulk["gate"][jj]) == fe.GATE_ACT)
                    enc_row["spatial_memory"] = sp[pos:pos + 1].clone()
                else:
                    enc_row["spatial_memory"] = None
                enc_row["spatial_shape"] = ec["spatial_shape"]
            cap = {
                "batch": batches[j].detach(),
                # Copy, not a view: record_action mutates actions_cpu for later
                # lanes, and a view would silently change earlier captures.
                "actions": (actions_cpu.index_select(torch.tensor([j]))
                            if self.cpu_decode else output.actions.index_select(
                                torch.tensor([j], device=self.device)).detach()),
                "logp": float(bulk["logp"][j]),
                "value": float(bulk["value"][j]),
                "gate_logp": float(bulk["gate_logp"][j]),
                "cand_logp": float(bulk["cand_logp"][j]),
                "target_logp": float(bulk["target_logp"][j]),
                "continue_logp": float(bulk["cont_logp"][j]),
                "state_pre": fe.RecurrentPolicyStateV4(
                    hidden=bulk["hidden_pre"][j:j + 1].clone(),
                    cell=bulk["cell_pre"][j:j + 1].clone()),
                "episode_start": bool(bulk["ep"][j]),
                "tick": int(frame.tick),
                "act": act_j,
                "encoded": enc_row,
                "hidden_next": bulk["hidden_next"][j:j + 1].float().clone(),
                "cell_next": bulk["cell_next"][j:j + 1].float().clone(),
                "gate_logits": bulk["gate_logits"][j:j + 1].clone()
                if "gate_logits" in bulk else None,
                "cand_logits": bulk["cand_logits"][j:j + 1].clone()
                if "cand_logits" in bulk else None,
                "anchor_gate": ag_cpu[j:j + 1].clone() if ag_cpu is not None else None,
                "anchor_cand": ac_cpu[j:j + 1].clone() if ac_cpu is not None else None,
                "anchor_gate_mask": agm_cpu[j:j + 1].clone() if agm_cpu is not None else None,
                "anchor_cand_mask": acm_cpu[j:j + 1].clone() if acm_cpu is not None else None,
                "anchor_target_logp": float(at_cpu[j]) if at_cpu is not None else None,
                "anchor_continue_logp": float(acont_cpu[j]) if acont_cpu is not None else None,
            }
        out[lane] = (play, cap)
    if _TIMER is not None:
        _TIMER.t["capture_copy"] += time.perf_counter() - _cp
        _TIMER.calls["capture_copy"] += 1
    if self.profile is not None:
        self.profile[f"{self.profile_prefix}_decode"] += time.perf_counter() - _pt
    return out


ObservationV1 = fe.ObservationV1


# ---------------------------------------------------------------------------
# pre-collated PPO (Optimization B)

def _build_precollated(episodes, anchor_cache, adv_returns, *, device, chunk, normalize_adv,
                       adv_mean, adv_std, model, profile, warmup: bool = False):
    """Materialize every chunk's immutable tensors once, outside epoch loops."""
    chunks = []
    with profile.measure("precollation"):
        for epi, ep, adv_raw, ret in adv_returns:
            traj = ep["trajectory"]
            T = len(traj)
            cache = anchor_cache[epi]
            adv_n = ((adv_raw - adv_mean) / adv_std if normalize_adv else adv_raw - adv_mean)
            adv_n = adv_n.to(device)
            ret_d = ret.to(device)
            for start in range(0, T, chunk):
                sl = slice(start, min(start + chunk, T))
                rows = traj[sl]
                clen = len(rows)
                obs = tuple(t["batch"] for t in rows)
                acts = tuple(t["actions"] for t in rows)
                obs_concat = fe.concatenate_padded_tensor_records(obs)
                acts_concat = fe.concatenate_padded_tensor_records(acts).to(device)
                obs_d = tuple(obs_concat.narrow_batch(i, 1) for i in range(clen))
                obs_concat_dev = obs_concat.to(device)
                # Zero-copy device views of the one bulk transfer, not B tiny
                # .to() calls (the latter cost ~60 s on a 40-lane rollout).
                obs_d_dev = tuple(obs_concat_dev.narrow_batch(i, 1) for i in range(clen))
                ep_start_cpu = torch.tensor([[t["episode_start"]] for t in rows],
                                            dtype=torch.bool)
                ep_start = ep_start_cpu.to(device)
                init_state = rows[0]["state_pre"]
                if warmup:
                    # Critic-only steps never read cached encodings or anchor
                    # logits; building them here wastes seconds and MPS memory.
                    chunks.append({
                        "clen": clen, "obs_d": obs_d, "obs_d_dev": obs_d_dev,
                        "acts": acts, "obs_concat": obs_concat_dev,
                        "ep_start_cpu": ep_start_cpu, "init_state": init_state,
                        "old_val": torch.tensor([t["value"] for t in rows],
                                                dtype=torch.float32, device=device),
                        "ret_c": ret_d[sl].clone(),
                    })
                    continue
                encoded = fe._encoded_from_captures(rows, device)
                hidden = torch.cat([t["hidden_next"] for t in rows], 0).to(device)
                cell = torch.cat([t["cell_next"] for t in rows], 0).to(device)
                old_logp = torch.tensor([t["logp"] for t in rows], dtype=torch.float32, device=device)
                old_val = torch.tensor([t["value"] for t in rows], dtype=torch.float32, device=device)
                adv_c = adv_n[sl].clone()
                ret_c = ret_d[sl].clone()
                act_mask = torch.tensor([bool(t.get("act", False)) for t in rows], device=device)
                ag = cache["gate"][start:start + clen].to(device).float().reshape(-1, 2)
                ac = cache["cand"][start:start + clen].to(device).float()
                ac = ac.reshape(-1, ac.shape[-1])
                agm = cache["gate_mask"][start:start + clen].to(device).reshape(-1, 2)
                acm = cache["cand_mask"][start:start + clen].to(device)
                acm = acm.reshape(-1, acm.shape[-1])
                og = torch.stack([t["gate_logits"].float() for t in rows]).to(device).reshape(-1, 2)
                oc = torch.stack([t["cand_logits"].float() for t in rows]).to(device)
                oc = oc.reshape(-1, oc.shape[-1])
                t_anchor = None
                cont_anchor = None
                old_target = None
                old_cont = None
                if cache.get("target_logp") is not None and len(cache["target_logp"]):
                    t_anchor = cache["target_logp"][start:start + clen].to(device).float().reshape(-1)
                    cont_anchor = cache["continue_logp"][start:start + clen].to(device).float().reshape(-1)
                    old_target = torch.tensor([float(t["target_logp"]) for t in rows],
                                              dtype=torch.float32, device=device)
                    old_cont = torch.tensor([float(t.get("continue_logp", 0.0)) for t in rows],
                                            dtype=torch.float32, device=device)
                chunks.append({
                    "clen": clen, "obs_d": obs_d, "obs_d_dev": obs_d_dev, "acts": acts,
                    "obs_concat": obs_concat_dev, "acts_concat": acts_concat,
                    "encoded": encoded,
                    "hidden": hidden, "cell": cell, "ep_start": ep_start,
                    "ep_start_cpu": ep_start_cpu,
                    "init_state": init_state, "old_logp": old_logp, "old_val": old_val,
                    "adv_c": adv_c, "ret_c": ret_c, "act_mask": act_mask,
                    "ag": ag, "ac": ac, "agm": agm, "acm": acm,
                    "og": og, "oc": oc, "t_anchor": t_anchor, "cont_anchor": cont_anchor,
                    "old_target": old_target, "old_cont": old_cont,
                })
    return chunks


def _set_metrics(metrics: dict, values: dict) -> None:
    """Assign (not Counter-add) metric values; keeps repeated epochs idempotent."""
    for k, v in values.items():
        metrics[k] = v


def _eval_precollated(model, c, device):
    """Math-identical twin of fe._eval_chunk_cached_with_logits using cached tensors."""
    T, B = c["clen"], 1
    context = model._policy_context(
        c["encoded"], c["hidden"], torch.zeros_like(c["hidden"]))
    gate_logits, cand_logits = fe.policy_head_logits(model, context)
    evaluated = model._evaluate_sparse_forced_actions(
        c["obs_concat"], context, c["acts_concat"],
        gate_temperature=float(model.ppo_gate_temperature),
        action_temperature=float(model.ppo_action_temperature),
        continue_temperature=float(model.ppo_continue_temperature),
        validate=False, return_components=True)
    import types
    ev = types.SimpleNamespace(
        log_prob=evaluated[0].reshape(T, B),
        entropy=evaluated[1].reshape(T, B),
        value=context.value.reshape(T, B),
        components=evaluated[2] if len(evaluated) > 2 else None,
        final_state=fe.RecurrentPolicyStateV4(hidden=c["hidden"][-B:], cell=c["cell"][-B:]),
    )
    return ev, gate_logits, cand_logits


def ppo_update4_precollated(model, episodes, opt_actor, opt_critic, anchor_cache, *,
                            device, warmup: bool, actor_params, value_params, chunk: int = 128,
                            clip: float = 0.2, vf_coef: float = 0.5, ent_coef: float = 0.0,
                            kl_coef: float = 0.4, normalize_adv: bool = False,
                            max_epochs: int = 2, step_gate_limit: float = 0.012,
                            step_cand_limit: float = 0.008, step_hard_limit: float = 0.025,
                            anchor_gate_abort: float = 0.15, anchor_cand_abort: float = 0.10,
                            anchor_target_abort: float = 0.50,
                            gamma: float = 0.9997, lam: float = 0.98,
                            profile_out: dict | None = None, trunk_dtype: str | None = None):
    """Pre-collated equivalent of fe.ppo_update4 for the cached-trunk path."""
    if profile_out is None:
        profile_out = {}
    profile = Timer(True)
    metrics: Counter = Counter()
    adv_returns = []
    bootstrap_values = []
    for ep_idx, ep in enumerate(episodes):
        res = fe.prepare_episode_gae(ep, model=model, device=device, gamma=gamma, lam=lam,
                                     trunk_dtype=trunk_dtype)
        status = res["status"]
        if status == "empty":
            continue
        if status == "interrupted":
            metrics["interrupted_skipped"] += 1
            continue
        if status == "terminated":
            metrics["terminated_episodes"] += 1
        elif status == "truncated":
            metrics["truncated_episodes"] += 1
            if res["bootstrap_value"] is not None:
                bootstrap_values.append(float(res["bootstrap_value"]))
        adv_returns.append((ep_idx, ep, res["adv"], res["ret"]))
    if bootstrap_values:
        metrics["bootstrap_value_mean"] = round(sum(bootstrap_values) / len(bootstrap_values), 6)
    if not adv_returns:
        return {**dict(metrics), "error": "no prepared episodes"}
    all_adv = torch.cat([a for _i, _e, a, _r in adv_returns])
    adv_mean, adv_std = float(all_adv.mean()), float(all_adv.std() + 1e-8)
    total_steps = int(sum(len(ep["trajectory"]) for _i, ep, _a, _r in adv_returns))
    total_chunks = sum((len(ep["trajectory"]) + chunk - 1) // chunk
                       for _i, ep, _a, _r in adv_returns)
    with profile.measure("anchor_audit"):
        audit = fe.epoch_kl_audit_full(model, episodes, anchor_cache)
    anc_g, anc_c = audit["gate"], audit["cand"]
    anc_t, anc_cont = audit["target_act"], audit["continue_act"]
    _set_metrics(metrics, {
        "anchor_gate_kl": round(anc_g, 6), "anchor_cand_kl": round(anc_c, 6),
        "anchor_target_kl": round(anc_t, 6),
        "anchor_target_kl_allrows": round(audit["target_allrows"], 6),
        "anchor_continue_kl": round(anc_cont, 6),
        "anchor_kl_max": round(max(anc_g, anc_c, anc_t, anc_cont), 6),
        "anchor_has_target": int(audit["has_target"]),
        "gate_kl": round(anc_g, 6), "cand_kl": round(anc_c, 6),
        "target_kl": round(anc_t, 6), "continue_kl": round(anc_cont, 6),
        "step_gate_kl": 0.0, "step_cand_kl": 0.0, "step_target_kl": 0.0,
        "step_continue_kl": 0.0, "epochs_taken": 0, "step_kl_rollback": 0,
        "nan_rollback": 0, "rollback_events": 0, "non_finite_grad_events": 0,
        "non_finite_loss_events": 0, "failed_optimizer_steps": 0,
        "actor_grad_norm": 0.0, "critic_grad_norm": 0.0, "lstm_grad_norm": 0.0,
        "anchor_abort": 0, "kl_epoch_stop": 0,
    })
    if (not warmup) and (anc_g > anchor_gate_abort or anc_c > anchor_cand_abort
                         or (audit["has_target"] and anc_t > anchor_target_abort)):
        metrics["anchor_abort"] = 1
        metrics["kl_trigger_gate"] = round(anc_g, 6)
        metrics["kl_trigger_cand"] = round(anc_c, 6)
        return {**dict(metrics), "chunks": 0, "chunks_updated": 0,
                "total_chunks": total_chunks, "steps": 0, "total_steps": total_steps,
                "clip_frac": 0.0, "entropy": 0.0, "grad_norm": 0.0,
                "loss_mean": 0.0, "nan_trips": 0, "explained_variance": 0.0,
                "explained_variance_pooled": None, "error": "anchor_safety_abort"}
    metrics["kl_trigger_gate"] = None
    metrics["kl_trigger_cand"] = None
    chunks = _build_precollated(episodes, anchor_cache, adv_returns, device=device, chunk=chunk,
                                normalize_adv=normalize_adv, adv_mean=adv_mean, adv_std=adv_std,
                                model=model, profile=profile, warmup=warmup)
    profile_out["precollate_s"] = profile_out.get("precollate_s", 0.0) + profile.t["precollation"]
    profile_out["precollate_chunks"] = len(chunks)

    def accumulate(epoch_idx):
        if not warmup:
            opt_actor.zero_grad(set_to_none=True)
        opt_critic.zero_grad(set_to_none=True)
        st = {"losses": [], "steps": 0, "chunks": 0, "nan": 0, "nf_loss": 0, "nf_grad": 0,
              "failed_steps": 0, "clip": 0.0, "ent": 0.0, "kpg": 0.0, "kpc": 0.0,
              "kpt": 0.0, "kpcont": 0.0, "g_sum": 0.0, "c_gn_sum": 0.0,
              "c_sum": 0.0, "c_rows": 0, "sg_sum": 0.0, "sg_rows": 0,
              "sc_sum": 0.0, "sc_rows": 0, "st_sum": 0.0, "st_rows": 0,
              "scont_sum": 0.0, "scont_rows": 0}
        for c in chunks:
            clen = c["clen"]
            w = clen / max(1, total_steps)
            t0 = time.perf_counter()
            if warmup:
                ev = fe._eval_chunk_dev(model, c["obs_d_dev"], c["acts"], c["ep_start_cpu"],
                                        c["init_state"], device)
                g_logits = c_logits = None
            else:
                ev, g_logits, c_logits = _eval_precollated(model, c, device)
            profile_out["ppo_heads_s"] = profile_out.get("ppo_heads_s", 0.0) \
                + (time.perf_counter() - t0)
            new_logp = ev.log_prob.reshape(-1)
            new_val = ev.value.reshape(-1)
            old_val, ret_c = c["old_val"], c["ret_c"]
            old_logp = c.get("old_logp")
            v_clipped = old_val + torch.clamp(new_val - old_val, -clip, clip)
            v_loss = torch.max((new_val - ret_c) ** 2, (v_clipped - ret_c) ** 2).mean()
            if warmup:
                loss = vf_coef * v_loss
                if not bool(torch.isfinite(loss)):
                    st["nan"] += 1; st["nf_loss"] += 1; st["failed_steps"] += 1
                    opt_critic.zero_grad(set_to_none=True)
                    continue
                opt_critic.zero_grad(set_to_none=True)
                loss.backward()
                c_gn = fe._param_grad_norm(value_params)
                gn = torch.nn.utils.clip_grad_norm_(value_params, 1.0)
                if not (math.isfinite(c_gn) and bool(torch.isfinite(gn))):
                    st["nan"] += 1; st["nf_grad"] += 1; st["failed_steps"] += 1
                    opt_critic.zero_grad(set_to_none=True)
                    continue
                opt_critic.step()
                st["losses"].append(float(loss.detach().cpu()))
                st["steps"] += clen; st["chunks"] += 1
                st["c_gn_sum"] += float(c_gn)
                if device == "mps":
                    torch.mps.empty_cache()
                continue
            g_flat = g_logits.reshape(-1, g_logits.shape[-1])
            c_flat = c_logits.reshape(-1, c_logits.shape[-1])
            act_mask = c["act_mask"]
            ratio = torch.exp(new_logp - old_logp)
            surr = torch.min(ratio * c["adv_c"], torch.clamp(ratio, 1 - clip, 1 + clip) * c["adv_c"])
            pg_loss = -surr.mean()
            ent = ev.entropy.reshape(-1).mean()
            a_gkl = fe.analytic_kl(g_flat, c["ag"], c["agm"], model.ppo_gate_temperature)
            a_ckl = fe.analytic_kl(c_flat, c["ac"], c["acm"], model.ppo_action_temperature)
            anc_g_mean = a_gkl.mean()
            anc_c_mean = ((a_ckl * act_mask.float()).sum() / act_mask.float().sum().clamp_min(1.0)
                          if bool(act_mask.any()) else torch.zeros((), device=device))
            t_learner = cont_learner = None
            if c["t_anchor"] is not None and ev.components is not None:
                t_learner = ev.components.target_log_prob.reshape(clen, -1).sum(dim=-1)
                a_tkl = fe.sampled_kl_k3(t_learner, c["t_anchor"])
                cont_learner = ev.components.continue_log_prob.reshape(clen)
                a_contkl = fe.binary_kl_from_selected_log_prob(cont_learner, c["cont_anchor"])
            else:
                a_tkl = torch.zeros(clen, device=device)
                a_contkl = torch.zeros(clen, device=device)
            anc_t_mean = ((a_tkl * act_mask.float()).sum() / act_mask.float().sum().clamp_min(1.0)
                          if bool(act_mask.any()) else torch.zeros((), device=device))
            anc_cont_mean = ((a_contkl * act_mask.float()).sum() / act_mask.float().sum().clamp_min(1.0)
                             if bool(act_mask.any()) else torch.zeros((), device=device))
            loss = (pg_loss + vf_coef * v_loss - ent_coef * ent
                    + kl_coef * (anc_g_mean + anc_c_mean + anc_t_mean) + kl_coef * anc_cont_mean)
            if not bool(torch.isfinite(loss)):
                st["nan"] += 1; st["nf_loss"] += 1
                continue
            with torch.no_grad():
                s_gkl = fe.analytic_kl(g_flat.detach(), c["og"], c["agm"], model.ppo_gate_temperature)
                s_ckl = fe.analytic_kl(c_flat.detach(), c["oc"], c["acm"], model.ppo_action_temperature)
                st["sg_sum"] += float(s_gkl.sum().cpu()); st["sg_rows"] += int(s_gkl.shape[0])
                if bool(act_mask.any()):
                    st["sc_sum"] += float(s_ckl[act_mask].sum().cpu())
                    st["sc_rows"] += int(act_mask.sum().cpu())
                if t_learner is not None and c["old_target"] is not None:
                    s_tkl = fe.sampled_kl_k3(t_learner.detach(), c["old_target"])
                    if bool(act_mask.any()):
                        st["st_sum"] += float(s_tkl[act_mask].sum().cpu())
                        st["st_rows"] += int(act_mask.sum().cpu())
                if cont_learner is not None and c["old_cont"] is not None:
                    s_contkl = fe.binary_kl_from_selected_log_prob(cont_learner.detach(), c["old_cont"])
                    if bool(act_mask.any()):
                        st["scont_sum"] += float(s_contkl[act_mask].sum().cpu())
                        st["scont_rows"] += int(act_mask.sum().cpu())
                st["g_sum"] += float(a_gkl.detach().sum().cpu())
                if bool(act_mask.any()):
                    st["c_sum"] += float(a_ckl[act_mask].sum().cpu())
            t0 = time.perf_counter()
            (loss * w).backward()
            profile_out["ppo_heads_s"] = profile_out.get("ppo_heads_s", 0.0) \
                + (time.perf_counter() - t0)
            st["losses"].append(float(loss.detach().cpu()))
            st["steps"] += clen; st["chunks"] += 1
            st["clip"] += float(((ratio - 1).abs() > clip).float().mean().detach().cpu())
            st["ent"] += float(ent.detach().cpu())
            st["kpg"] += float(anc_g_mean.detach().cpu())
            st["kpc"] += float(anc_c_mean.detach().cpu())
            st["kpt"] += float(anc_t_mean.detach().cpu())
            st["kpcont"] += float(anc_cont_mean.detach().cpu())
            if device == "mps":
                torch.mps.empty_cache()
        return st

    def epoch_kl(st):
        return {"gate": round(st["sg_sum"] / max(1, st["sg_rows"]), 6),
                "cand": round(st["sc_sum"] / max(1, st["sc_rows"]), 6),
                "target": round(st["st_sum"] / max(1, st["st_rows"]), 6),
                "continue": round(st["scont_sum"] / max(1, st["scont_rows"]), 6)}

    def step_epoch(st):
        actor_gn = fe._param_grad_norm(actor_params)
        critic_gn = fe._param_grad_norm(value_params)
        gn = torch.nn.utils.clip_grad_norm_(actor_params + value_params, 1.0)
        finite = (math.isfinite(actor_gn) and math.isfinite(critic_gn) and bool(torch.isfinite(gn)))
        if not finite:
            return False, {"grad_norm": 0.0,
                           "actor_grad_norm": 0.0 if not math.isfinite(actor_gn) else round(actor_gn, 5),
                           "critic_grad_norm": 0.0 if not math.isfinite(critic_gn) else round(critic_gn, 5),
                           "lstm_grad_norm": 0.0, "non_finite": True}
        opt_actor.step(); opt_critic.step()
        return True, {"grad_norm": round(float(gn.detach().cpu()), 5),
                      "actor_grad_norm": round(actor_gn, 5),
                      "critic_grad_norm": round(critic_gn, 5),
                      "lstm_grad_norm": 0.0, "non_finite": False}

    if warmup:
        st = accumulate(0)
        _set_metrics(metrics, {"epochs_taken": 1, "chunks": st["chunks"], "steps": st["steps"],
                        "nan_trips": st["nan"], "non_finite_loss_events": st["nf_loss"],
                        "non_finite_grad_events": st["nf_grad"],
                        "failed_optimizer_steps": st["failed_steps"],
                        "grad_norm": round(st["g_sum"] / max(1, st["chunks"]), 5),
                        "actor_grad_norm": 0.0,
                        "critic_grad_norm": round(st["c_gn_sum"] / max(1, st["chunks"]), 5),
                        "loss_mean": round(sum(st["losses"]) / max(1, len(st["losses"])), 5)})
    else:
        snap = fe._snapshot_params_and_opts(model, [opt_actor, opt_critic])
        st1 = accumulate(0)
        e1 = epoch_kl(st1)
        for k, v in e1.items():
            metrics[f"epoch1_step_{k}_kl"] = v
        metrics["non_finite_loss_events"] = st1["nf_loss"]
        ok1, g1 = step_epoch(st1)
        if not ok1:
            _set_metrics(metrics, {"nan_trips": st1["nan"] + 1, "non_finite_grad_events": 1,
                            "failed_optimizer_steps": 1 + st1["nf_loss"], "nan_rollback": 1,
                            "rollback_events": 1, "epochs_taken": 0, "chunks": 0, "steps": 0,
                            "grad_norm": 0.0, "actor_grad_norm": g1["actor_grad_norm"],
                            "critic_grad_norm": g1["critic_grad_norm"], "lstm_grad_norm": 0.0,
                            "loss_mean": round(sum(st1["losses"]) / max(1, len(st1["losses"])), 5)})
            fe._restore_params_and_opts(model, [opt_actor, opt_critic], snap)
        else:
            _set_metrics(metrics, {"epochs_taken": 1, "chunks": st1["chunks"], "steps": st1["steps"],
                            "nan_trips": st1["nan"], "failed_optimizer_steps": st1["nf_loss"],
                            "grad_norm": g1["grad_norm"], "actor_grad_norm": g1["actor_grad_norm"],
                            "critic_grad_norm": g1["critic_grad_norm"], "lstm_grad_norm": 0.0,
                            "loss_mean": round(sum(st1["losses"]) / max(1, len(st1["losses"])), 5)})
            if max_epochs >= 2:
                st2 = accumulate(1)
                e2 = epoch_kl(st2)
                for k, v in e2.items():
                    metrics[f"epoch2_step_{k}_kl"] = v
                metrics["step_gate_kl"] = e2["gate"]
                metrics["step_cand_kl"] = e2["cand"]
                metrics["step_target_kl"] = e2["target"]
                metrics["step_continue_kl"] = e2["continue"]
                metrics["nan_trips"] = int(metrics["nan_trips"]) + st2["nan"]
                metrics["non_finite_loss_events"] = int(metrics["non_finite_loss_events"]) + st2["nf_loss"]
                metrics["failed_optimizer_steps"] = int(metrics["failed_optimizer_steps"]) + st2["nf_loss"]
                if e2["gate"] > step_hard_limit or e2["cand"] > step_hard_limit:
                    fe._restore_params_and_opts(model, [opt_actor, opt_critic], snap)
                    metrics["step_kl_rollback"] = 1
                    metrics["rollback_events"] = 1
                    metrics["epochs_taken"] = 0
                elif e2["gate"] <= step_gate_limit and e2["cand"] <= step_cand_limit:
                    ok2, g2 = step_epoch(st2)
                    if ok2:
                        _set_metrics(metrics, {"epochs_taken": 2, "grad_norm": g2["grad_norm"],
                                        "actor_grad_norm": g2["actor_grad_norm"],
                                        "critic_grad_norm": g2["critic_grad_norm"],
                                        "lstm_grad_norm": 0.0,
                                        "loss_mean": round(sum(st1["losses"] + st2["losses"])
                                                           / max(1, len(st1["losses"] + st2["losses"])), 5)})
                else:
                    opt_actor.zero_grad(set_to_none=True); opt_critic.zero_grad(set_to_none=True)
    if not warmup:
        opt_actor.zero_grad(set_to_none=True)
    opt_critic.zero_grad(set_to_none=True)
    all_vals = torch.cat([torch.tensor([t["value"] for t in ep["trajectory"]], dtype=torch.float32)
                          for _i, ep, _a, _r in adv_returns])
    all_rets = torch.cat([r.float() for _i, _e, _a, r in adv_returns])
    var_ret = float(all_rets.var(unbiased=False))
    var_err = float((all_rets - all_vals).var(unbiased=False))
    metrics["explained_variance_pooled"] = (round(1.0 - var_err / var_ret, 4)
                                            if var_ret > 1e-8 else None)
    metrics["total_steps"] = total_steps
    metrics["total_chunks"] = total_chunks
    metrics["chunks_updated"] = int(metrics.get("chunks", 0))
    return dict(metrics)


# ---------------------------------------------------------------------------
# shared setup / trial driver

def make_models(device: str, *, seed: int = SEED):
    torch.manual_seed(seed)
    warm = torch.load(LIVE_WARM, map_location="cpu", weights_only=False)
    v80 = torch.load(fe.V80_CKPT, map_location="cpu", weights_only=False)
    learner = fe.load_model(device, warm["model_state_dict"])
    fe.attach_detached_value(learner)
    learner.train()
    anchor = fe.load_model(device, v80["model_state_dict"])
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)
    snap = fe.load_model(device, warm["model_state_dict"])
    snap.eval()
    for p in snap.parameters():
        p.requires_grad_(False)
    ref = {k: v.detach().cpu().clone() for k, v in anchor.state_dict().items()}
    counts = fe.freeze_trunk(learner)
    actor_params = [p for n, p in learner.named_parameters()
                    if fe.is_head_param(n) and not fe.is_value_param(n)]
    value_params = [p for n, p in learner.named_parameters() if fe.is_value_param(n)]
    opt_actor = torch.optim.Adam(actor_params, lr=3e-5)
    opt_critic = torch.optim.Adam(value_params, lr=5e-5)
    return {"learner": learner, "anchor": anchor, "snapshot": snap, "ref": ref,
            "counts": counts, "actor_params": actor_params, "value_params": value_params,
            "opt_actor": opt_actor, "opt_critic": opt_critic}


def deck_context(device: str):
    probe = fe.InProcessBridge(make_models(device)["snapshot"], mode="argmax", device=device)
    decks = fe.covered_decks(probe, strict=True)
    probe.close()
    meta = [n for n in fe.META_DECKS.keys() if n in decks]
    ladder_names = [n for n in ("log_bait_rocket", "evo_mk_fc", "pekka_bridge",
                                "lava_loon", "mortar_bats", "beatdown") if n in decks]
    ladder = [decks[n] for n in ladder_names]
    return decks, meta, ladder, ladder_names


def run_rollout(bundle, specs, device, profile, *, fp16: bool, capture_opt: bool,
                timer: Timer):
    orig = fe.BatchedPolicy.decide
    if capture_opt:
        fe.BatchedPolicy.decide = fast_decide
    try:
        with timer.measure("rollout_total"):
            lanes = fe._lockstep_games(
                bundle["learner"], agent_mode="sample", agent_gate_bias=1.5,
                capture=True,
                opp_models={"v80": bundle["anchor"], "snapshot": bundle["snapshot"]},
                specs=specs, device=device, decision_ms=250, max_steps=specs[0].get("max_steps"),
                max_sim_seconds=None,
                anchor_model=bundle["anchor"], anchor_shared=True, cache_encoded=True,
                profile=profile, trunk_dtype="fp16" if fp16 else None)
    finally:
        fe.BatchedPolicy.decide = orig
    episodes = fe.episodes_from_lanes(lanes)
    return lanes, episodes


def run_update(bundle, episodes, device, *, precollate: bool, profile, timer: Timer,
               warmup: bool, kl_coef: float = 0.04, chunk: int = 128):
    t0 = time.perf_counter()
    with timer.measure("anchor_cache"):
        anchor_cache = fe._anchor_cache_from_captures(episodes)
        if anchor_cache is None:
            anchor_cache = fe.replay_anchor_cache5(bundle["anchor"], episodes, device, chunk)
    cache_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    kw = dict(device=device, warmup=warmup, actor_params=bundle["actor_params"],
              value_params=bundle["value_params"], chunk=chunk, kl_coef=kl_coef,
              ent_coef=0.0, gamma=0.9997, lam=0.98, normalize_adv=False, max_epochs=2,
              anchor_gate_abort=0.14, anchor_cand_abort=0.12, anchor_target_abort=0.14,
              profile_out=profile)
    # Critic-only warmup keeps the baseline path: pre-collated device tensors
    # stay resident for the whole update and make those tiny steps slower.
    if precollate and not warmup:
        met = ppo_update4_precollated(
            bundle["learner"], episodes,
            bundle["opt_actor"] if bundle["opt_actor"] is not None else bundle["opt_critic"],
            bundle["opt_critic"], anchor_cache, **kw)
    else:
        met = fe.ppo_update4(
            bundle["learner"], episodes,
            bundle["opt_actor"] if bundle["opt_actor"] is not None else bundle["opt_critic"],
            bundle["opt_critic"], anchor_cache,
            use_cached_trunk=True, **kw)
    update_s = time.perf_counter() - t0
    return met, cache_s, update_s


def trial_record(bundle, episodes, met, *, rollout_s, update_s, cache_s, profile, timer,
                 mem_start, mem_end, prefix: str) -> dict:
    prof = dict(profile)
    prof.update(timer.snapshot())
    invalid = sum(1 for ep in episodes for t in ep["trajectory"]
                  if (not math.isfinite(float(t.get("logp", 0.0))))
                  or (not math.isfinite(float(t.get("cand_logp", 0.0)))))
    return {
        f"{prefix}_rollout_s": round(rollout_s, 3),
        f"{prefix}_anchor_cache_s": round(cache_s, 3),
        f"{prefix}_update_s": round(update_s, 3),
        f"{prefix}_total_s": round(rollout_s + cache_s + update_s, 3),
        f"{prefix}_episodes": len(episodes),
        f"{prefix}_steps": int(sum(len(e["trajectory"]) for e in episodes)),
        f"{prefix}_nan": int(met.get("nan_trips", 0)),
        f"{prefix}_nf_grad": int(met.get("non_finite_grad_events", 0)),
        f"{prefix}_nf_loss": int(met.get("non_finite_loss_events", 0)),
        f"{prefix}_failed_opt": int(met.get("failed_optimizer_steps", 0)),
        f"{prefix}_rollbacks": int(met.get("rollback_events", 0)),
        f"{prefix}_actor_gn": met.get("actor_grad_norm"),
        f"{prefix}_critic_gn": met.get("critic_grad_norm"),
        f"{prefix}_anchor_gate_kl": met.get("anchor_gate_kl"),
        f"{prefix}_anchor_cand_kl": met.get("anchor_cand_kl"),
        f"{prefix}_anchor_target_kl": met.get("anchor_target_kl"),
        f"{prefix}_anchor_cont_kl": met.get("anchor_continue_kl"),
        f"{prefix}_step_gate_kl": met.get("step_gate_kl"),
        f"{prefix}_step_cand_kl": met.get("step_cand_kl"),
        f"{prefix}_ev_pooled": met.get("explained_variance_pooled"),
        f"{prefix}_epochs": met.get("epochs_taken"),
        f"{prefix}_terminated": int(met.get("terminated_episodes", 0)),
        f"{prefix}_truncated": int(met.get("truncated_episodes", 0)),
        f"{prefix}_interrupted": int(met.get("interrupted_skipped", 0)),
        f"{prefix}_decks": dict(Counter(e["dname"] for e in episodes)),
        f"{prefix}_invalid_actions": invalid,
        f"{prefix}_end_reasons": dict(Counter(e.get("end_reason") for e in episodes)),
        f"{prefix}_bootstrap_mean": met.get("bootstrap_value_mean"),
        f"{prefix}_bootstrap_min": met.get("bootstrap_value_min"),
        f"{prefix}_bootstrap_max": met.get("bootstrap_value_max"),
        f"{prefix}_cadence": dict(Counter(e["decision_ms"] for e in episodes)),
        f"{prefix}_opp_mix": dict(Counter(e["opp_kind"] for e in episodes)),
        f"{prefix}_mem_start": mem_start,
        f"{prefix}_mem_end": mem_end,
        "profile": prof,
    }


# ---------------------------------------------------------------------------
# modes

def mode_smoke(args):
    out = OUT_ROOT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    decks, meta, ladder, ladder_names = deck_context(device)
    specs = build_specs(1, decks, meta, ladder, ladder_names)[:args.lanes]
    for s in specs:
        s["max_steps"] = args.max_steps
        s["seed"] += args.seed_offset
    bundle = make_models(device)
    timer = Timer(not args.no_profile)
    install_profiler(timer, {k: bundle[k] for k in ("learner", "anchor", "snapshot")})
    profile: dict = {}
    m0 = mem_state()
    try:
        t0 = time.perf_counter()
        lanes, episodes = run_rollout(
            bundle, specs, device, profile, fp16="fp16" in args.opts,
            capture_opt="capture" in args.opts, timer=timer)
        rollout_s = time.perf_counter() - t0
        met, cache_s, update_s = run_update(
            bundle, episodes, device, precollate="precollate" in args.opts,
            profile=profile, timer=timer, warmup=args.warmup)
    finally:
        remove_profiler()
    m1 = mem_state()
    drift = fe.trunk_drift_vs(bundle["learner"], bundle["ref"])
    rec = trial_record(bundle, episodes, met, rollout_s=rollout_s, update_s=update_s,
                       cache_s=cache_s, profile=profile, timer=timer,
                       mem_start=m0, mem_end=m1, prefix="trial")
    rec.update({"tag": args.tag, "device": device, "opts": args.opts,
                "lanes": args.lanes, "max_steps": args.max_steps,
                "trunk_counts": bundle["counts"], "trunk_drift": drift,
                "guard": check_memory_guard(m1)})
    (out / "result.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "decks"}, indent=2))
    return 0


def _captures_equal(a, b, *, tol: float = 1e-6, recurrent_tol: float = 3e-5) -> dict:
    """Compare two episode lists field by field (MPS has ~1e-6 noise floor)."""
    if len(a) != len(b):
        return {"episode_count": [len(a), len(b)], "equal": False}
    worst: dict[str, float] = {}
    keys = ("logp", "value", "gate_logp", "cand_logp", "target_logp", "continue_logp",
            "hidden_next", "cell_next", "gate_logits", "cand_logits",
            "anchor_gate", "anchor_cand", "anchor_target_logp", "anchor_continue_logp")
    for ea, eb in zip(a, b):
        ta, tb = ea["trajectory"], eb["trajectory"]
        if len(ta) != len(tb):
            return {"step_count": [len(ta), len(tb)], "equal": False}
        for t1, t2 in zip(ta, tb):
            for k in keys:
                v1, v2 = t1.get(k), t2.get(k)
                if v1 is None or v2 is None:
                    if (v1 is None) != (v2 is None):
                        return {"key": k, "none_mismatch": True, "equal": False}
                    continue
                if isinstance(v1, torch.Tensor):
                    d = float((v1.float() - v2.float()).abs().max())
                else:
                    d = abs(float(v1) - float(v2))
                worst[k] = max(worst.get(k, 0.0), d)
            if bool(t1.get("act")) != bool(t2.get("act")):
                return {"key": "act", "equal": False}
            for fld in ("gate", "micro_action_count", "candidate_uid", "target_cell",
                        "delay_offset_bin"):
                x = getattr(t1["actions"], fld).cpu()
                y = getattr(t2["actions"], fld).cpu()
                d = float((x.float() - y.float()).abs().max()) if x.numel() else 0.0
                worst[f"actions_{fld}"] = max(worst.get(f"actions_{fld}", 0.0), d)
            xb = t1["batch"].candidates.uid.cpu()
            yb = t2["batch"].candidates.uid.cpu()
            worst["candidates_uid"] = max(worst.get("candidates_uid", 0.0),
                                          float((xb.float() - yb.float()).abs().max()))
    equal = all(v < (recurrent_tol if k in ("hidden_next", "cell_next") else tol)
                for k, v in worst.items())
    return {"max_diffs": worst, "tol": tol, "recurrent_tol": recurrent_tol, "equal": equal}


def mode_verify_capture(args):
    out = OUT_ROOT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    decks, meta, ladder, ladder_names = deck_context(device)
    specs = build_specs(1, decks, meta, ladder, ladder_names)[:args.lanes]
    for s in specs:
        s["max_steps"] = args.max_steps
    results = {}
    eps = {}
    for name, opt in (("original", False), ("original_repeat", False), ("fast", True)):
        bundle = make_models(device)
        timer = Timer(False)
        profile = {}
        t0 = time.perf_counter()
        _lanes, episodes = run_rollout(bundle, specs, device, profile, fp16=False,
                                        capture_opt=opt, timer=timer)
        rollout_s = time.perf_counter() - t0
        met, cache_s, update_s = run_update(bundle, episodes, device, precollate=False,
                                            profile=profile, timer=timer, warmup=False)
        eps[name] = (bundle, episodes, met)
        results[name] = {"rollout_s": round(rollout_s, 3), "update_s": round(update_s, 3),
                         "nan": met.get("nan_trips"), "epochs": met.get("epochs_taken"),
                         "loss_mean": met.get("loss_mean"),
                         "actor_gn": met.get("actor_grad_norm"),
                         "critic_gn": met.get("critic_grad_norm"),
                         "anchor_gate_kl": met.get("anchor_gate_kl"),
                         "step_gate_kl": met.get("step_gate_kl")}
    eq = _captures_equal(eps["original"][1], eps["fast"][1])
    floor = _captures_equal(eps["original"][1], eps["original_repeat"][1])
    a, b = eps["original"][0], eps["fast"][0]
    sd_diff = max(float((a["learner"].state_dict()[k].detach().float()
                         - b["learner"].state_dict()[k].detach().float()).abs().max())
                  for k in a["learner"].state_dict())
    floor_sd = max(float((a["learner"].state_dict()[k].detach().float()
                          - eps["original_repeat"][0]["learner"].state_dict()[k].detach().float()).abs().max())
                   for k in a["learner"].state_dict())
    report = {"cases": results, "capture_equivalence": eq,
              "baseline_repeat_noise_floor": floor,
              "model_state_max_diff": sd_diff,
              "baseline_repeat_model_state_diff": floor_sd,
              "equal": bool(eq.get("equal")) and sd_diff <= max(1e-6, floor_sd * 2),
              "lanes": args.lanes, "max_steps": args.max_steps}
    (out / "capture_equivalence.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["equal"] else 2


def mode_verify_precollate(args):
    out = OUT_ROOT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    decks, meta, ladder, ladder_names = deck_context(device)
    specs = build_specs(1, decks, meta, ladder, ladder_names)[:args.lanes]
    for s in specs:
        s["max_steps"] = args.max_steps
    bundle = make_models(device)
    timer = Timer(False)
    profile = {}
    _lanes, episodes = run_rollout(bundle, specs, device, profile, fp16=False,
                                    capture_opt=False, timer=timer)
    cache = fe._anchor_cache_from_captures(episodes)
    if cache is None:
        cache = fe.replay_anchor_cache5(bundle["anchor"], episodes, device, 128)
    results, bundles = {}, {}
    for name, pre in (("original", False), ("original_repeat", False), ("precollated", True)):
        b = make_models(device)
        def run(pre=pre, b=b):
            kw = dict(device=device, warmup=False, actor_params=b["actor_params"],
                      value_params=b["value_params"], chunk=128, kl_coef=0.04,
                      ent_coef=0.0, gamma=0.9997, lam=0.98, normalize_adv=False,
                      max_epochs=2, profile_out={})
            if pre:
                return ppo_update4_precollated(b["learner"], episodes, b["opt_actor"],
                                               b["opt_critic"], cache, **kw)
            return fe.ppo_update4(b["learner"], episodes, b["opt_actor"], b["opt_critic"],
                                  cache, use_cached_trunk=True, **kw)
        torch.manual_seed(SEED)
        t0 = time.perf_counter()
        met = run()
        elapsed = time.perf_counter() - t0
        bundles[name] = b
        results[name] = {"elapsed_s": round(elapsed, 3),
                         "loss_mean": met.get("loss_mean"),
                         "epochs": met.get("epochs_taken"),
                         "nan": met.get("nan_trips"),
                         "nf_grad": met.get("non_finite_grad_events"),
                         "failed_opt": met.get("failed_optimizer_steps"),
                         "actor_gn": met.get("actor_grad_norm"),
                         "critic_gn": met.get("critic_grad_norm"),
                         "anchor_gate_kl": met.get("anchor_gate_kl"),
                         "anchor_cand_kl": met.get("anchor_cand_kl"),
                         "step_gate_kl": met.get("step_gate_kl"),
                         "step_cand_kl": met.get("step_cand_kl"),
                         "ev_pooled": met.get("explained_variance_pooled")}
    sd_diff = max(float((bundles["original"]["learner"].state_dict()[k].detach().float()
                         - bundles["precollated"]["learner"].state_dict()[k].detach().float()).abs().max())
                  for k in bundles["original"]["learner"].state_dict())
    floor_sd = max(float((bundles["original"]["learner"].state_dict()[k].detach().float()
                          - bundles["original_repeat"]["learner"].state_dict()[k].detach().float()).abs().max())
                   for k in bundles["original"]["learner"].state_dict())
    metric_keys = [k for k in results["original"] if k != "elapsed_s"]
    metric_diffs = {k: abs(float(results["original"][k] or 0) - float(results["precollated"][k] or 0))
                    for k in metric_keys if isinstance(results["original"][k], (int, float))}
    report = {"cases": results, "model_state_max_diff": sd_diff,
              "baseline_repeat_model_state_diff": floor_sd,
              "metric_abs_diffs": metric_diffs,
              "equal": sd_diff <= max(1e-6, floor_sd * 2)
              and all(v < 1e-4 for v in metric_diffs.values()),
              "lanes": args.lanes, "max_steps": args.max_steps}
    (out / "precollate_equivalence.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["equal"] else 2


def mode_fp16_fidelity(args):
    out = OUT_ROOT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    decks, meta, ladder, ladder_names = deck_context(device)
    specs = build_specs(40, decks, meta, ladder, ladder_names)
    for s in specs:
        s["max_steps"] = args.max_steps
    bundle = make_models(device)
    profile = {}
    timer = Timer(False)
    _lanes, episodes = run_rollout(bundle, specs, device, profile, fp16=False,
                                    capture_opt=False, timer=timer)
    model = bundle["learner"]
    model.eval()
    rows = []
    for ep in episodes:
        for t in ep["trajectory"]:
            rows.append({"batch": t["batch"], "state": t["state_pre"],
                         "ep": t["episode_start"], "act": bool(t.get("act"))})
    rows = rows[:args.n_obs]
    stats = {"n": len(rows), "gate_max": 0.0, "gate_sum": 0.0, "cand_max": 0.0,
             "cand_sum": 0.0, "value_max": 0.0, "value_sum": 0.0,
             "greedy_disagree": 0, "sample_disagree": 0,
             "greedy_action_disagree": 0, "sample_action_disagree": 0,
             "gate_kl_sum": 0.0, "gate_kl_max": 0.0,
             "cand_kl_sum": 0.0, "cand_kl_max": 0.0,
             "close_gap_count": 0, "close_gap_disagree": 0,
             "t_fp32_s": 0.0, "t_fp16_s": 0.0}

    def _action_tuple(actions):
        return tuple(getattr(actions, f).cpu()
                     for f in ("gate", "micro_action_count", "candidate_index",
                               "candidate_uid", "target_cell", "delay_offset_bin"))

    def _dist_kl(p, q):
        return ((p * (p.clamp_min(1e-12).log() - q.clamp_min(1e-12).log()))
                .where(p > 0, torch.zeros_like(p)).sum(dim=-1))
    B = args.batch
    for start in range(0, len(rows), B):
        chunk = rows[start:start + B]
        batch = fe.concatenate_padded_tensor_records(tuple(r["batch"] for r in chunk)).to(device)
        h = torch.cat([r["state"].hidden for r in chunk], 0).to(device)
        c = torch.cat([r["state"].cell for r in chunk], 0).to(device)
        ep = torch.tensor([bool(r["ep"]) for r in chunk], dtype=torch.bool, device=device)
        outs = {}
        dtypes = (None, "fp16") if (start // B) % 2 == 0 else ("fp16", None)
        for dtype in dtypes:
            torch.manual_seed(SEED + start)
            t0 = time.perf_counter()
            with torch.no_grad():
                # One untimed warmup forward removes per-dtype kernel-cache bias.
                fe._forward_policy_context(model, batch, fe.RecurrentPolicyStateV4(h, c), ep,
                                           device=device, trunk_dtype=dtype)
                torch.mps.synchronize() if device == "mps" else None
                t0 = time.perf_counter()
                ctx = fe._forward_policy_context(model, batch, fe.RecurrentPolicyStateV4(h, c), ep,
                                                 device=device, trunk_dtype=dtype)
                g, cd = fe.policy_head_logits(model, ctx)
                gm, cm = fe.legality_masks(model, batch)
                sg = torch.softmax(g.float() / model.ppo_gate_temperature, dim=-1)
                sc = fe._masked_log_softmax(cd.float(), cm, model.ppo_action_temperature).exp()
                greedy = model._select_action(batch, ctx, sample=False, validate=False).actions
                sample = model._select_action(batch, ctx, sample=True, validate=False).actions
                outs[dtype] = {"g": g.float().cpu(), "c": cd.float().cpu(),
                               "v": ctx.value.float().cpu().reshape(-1),
                               "sg": sg.float().cpu(), "sc": sc.float().cpu(),
                               "greedy": greedy.gate.cpu(), "sample": sample.gate.cpu(),
                               "greedy_act": _action_tuple(greedy),
                               "sample_act": _action_tuple(sample),
                               "cm": cm.cpu()}
            if device == "mps":
                torch.mps.synchronize()
            key = "t_fp32_s" if dtype is None else "t_fp16_s"
            stats[key] += time.perf_counter() - t0
        a, b = outs[None], outs["fp16"]
        for key, cap in (("g", "gate"), ("c", "cand")):
            d = (a[key] - b[key]).abs()
            stats[f"{cap}_max"] = max(stats[f"{cap}_max"], float(d.max()))
            stats[f"{cap}_sum"] += float(d.sum())
        vd = (a["v"] - b["v"]).abs()
        stats["value_max"] = max(stats["value_max"], float(vd.max()))
        stats["value_sum"] += float(vd.sum())
        for key in ("gate", "cand"):
            k = _dist_kl(a[f"s{key[0]}"], b[f"s{key[0]}"])
            stats[f"{key}_kl_sum"] += float(k.sum())
            stats[f"{key}_kl_max"] = max(stats[f"{key}_kl_max"], float(k.max()))
        gate_dis = (a["greedy"] != b["greedy"]).sum().item()
        samp_dis = (a["sample"] != b["sample"]).sum().item()
        stats["greedy_disagree"] += int(gate_dis)
        stats["sample_disagree"] += int(samp_dis)
        def _act_disagree(pair_a, pair_b):
            parts = []
            for x, y in zip(pair_a, pair_b):
                if x.numel() == 0:
                    continue
                parts.append((x != y).reshape(x.shape[0], -1).any(1))
            return torch.stack(parts).any(0) if parts else torch.zeros(
                a["greedy"].shape[0], dtype=torch.bool)

        ga_full = _act_disagree(a["greedy_act"], b["greedy_act"])
        sa_full = _act_disagree(a["sample_act"], b["sample_act"])
        stats["greedy_action_disagree"] += int(ga_full.sum())
        stats["sample_action_disagree"] += int(sa_full.sum())
        top2 = a["sc"].topk(2, dim=-1).values
        gap = (top2[:, 0] - top2[:, 1]).abs()
        close = gap < 0.02
        stats["close_gap_count"] += int(close.sum())
        if int(close.sum()):
            # sampled action disagreement on close-probability rows
            diff = (a["sample"] != b["sample"]) & close
            stats["close_gap_disagree"] += int(diff.sum())
    n = max(1, len(rows))
    report = {
        "n_obs": len(rows), "batch": B, "device": device,
        "max_gate_logit_diff": stats["gate_max"], "mean_gate_logit_diff": stats["gate_sum"] / n,
        "max_cand_logit_diff": stats["cand_max"], "mean_cand_logit_diff": stats["cand_sum"] / n,
        "max_value_diff": stats["value_max"], "mean_value_diff": stats["value_sum"] / n,
        "greedy_gate_disagreement": stats["greedy_disagree"],
        "sampled_gate_disagreement": stats["sample_disagree"],
        "greedy_full_action_disagreement": stats["greedy_action_disagree"],
        "sampled_full_action_disagreement": stats["sample_action_disagree"],
        "max_gate_distribution_kl": stats["gate_kl_max"],
        "mean_gate_distribution_kl": stats["gate_kl_sum"] / n,
        "max_candidate_distribution_kl": stats["cand_kl_max"],
        "mean_candidate_distribution_kl": stats["cand_kl_sum"] / n,
        "close_probability_rows": stats["close_gap_count"],
        "close_probability_disagreements": stats["close_gap_disagree"],
        "fp32_forward_s": round(stats["t_fp32_s"], 3),
        "fp16_forward_s": round(stats["t_fp16_s"], 3),
        "fp16_speedup_pct": round(100 * (stats["t_fp32_s"] / max(1e-9, stats["t_fp16_s"]) - 1), 1),
        "mem": mem_state(),
    }
    (out / "fp16_fidelity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


def mode_batch_bench(args):
    out = OUT_ROOT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    decks, meta, ladder, ladder_names = deck_context(device)
    specs = build_specs(40, decks, meta, ladder, ladder_names)
    for s in specs:
        s["max_steps"] = args.max_steps
    bundle = make_models(device)
    timer = Timer(False)
    profile = {}
    _lanes, episodes = run_rollout(bundle, specs, device, profile, fp16=False,
                                    capture_opt=True, timer=timer)
    rows = [t for ep in episodes for t in ep["trajectory"]][:80]
    def prep(rows):
        batch = fe.concatenate_padded_tensor_records(tuple(r["batch"] for r in rows)).to(device)
        h = torch.cat([r["state_pre"].hidden for r in rows], 0).to(device)
        c = torch.cat([r["state_pre"].cell for r in rows], 0).to(device)
        ep = torch.tensor([bool(r["episode_start"]) for r in rows], dtype=torch.bool, device=device)
        return batch, fe.RecurrentPolicyStateV4(h, c), ep
    b1, s1, e1 = prep(rows[:40])
    b2, s2, e2 = prep(rows[40:80])
    b_all, s_all, e_all = prep(rows)
    model = bundle["learner"]
    model.eval()
    # trunk identity check (frozen trunk must be byte-identical)
    trunk_equal = all(bool(torch.equal(bundle["learner"].state_dict()[k].float(),
                                       bundle["anchor"].state_dict()[k].float()))
                      for k in bundle["learner"].state_dict() if not fe.is_head_param(k))
    reps = args.repeats
    with torch.no_grad():
        t0 = time.perf_counter()
        for _ in range(reps):
            c1 = fe._forward_policy_context(model, b1, s1, e1, device=device)
            c2 = fe._forward_policy_context(bundle["anchor"], b2, s2, e2, device=device)
            if device == "mps":
                torch.mps.synchronize()
        sep_s = (time.perf_counter() - t0) / reps
        t0 = time.perf_counter()
        for _ in range(reps):
            ca = fe._forward_policy_context(model, b_all, s_all, e_all, device=device)
            if device == "mps":
                torch.mps.synchronize()
        comb_s = (time.perf_counter() - t0) / reps
        # per-row equivalence of the combined trunk pass
        max_diff = 0.0
        for name, ctx, part in (("a", ca, c1), ("b", ca, c2)):
            sl = slice(0, 40) if name == "a" else slice(40, 80)
            for fld in ("scene_state", "spatial_summary", "scalar_summary"):
                x, y = getattr(ctx.encoded, fld)[sl].float(), getattr(part.encoded, fld).float()
                max_diff = max(max_diff, float((x - y).abs().max()))
            x, y = ctx.next_state.hidden[sl].float(), part.next_state.hidden.float()
            max_diff = max(max_diff, float((x - y).abs().max()))
    report = {"device": device, "trunk_weights_identical": trunk_equal,
              "separate_40_plus_40_s": round(sep_s, 4),
              "combined_80_s": round(comb_s, 4),
              "combined_speedup_pct": round(100 * (sep_s / max(1e-9, comb_s) - 1), 1),
              "max_rowwise_encoded_hidden_diff": max_diff,
              "mem": mem_state(), "repeats": reps}
    (out / "batch_bench.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


def mode_full(args):
    out = OUT_ROOT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    decks, meta, ladder, ladder_names = deck_context(device)
    bundle = make_models(device)
    history = []
    for upd in range(1, args.updates + 1):
        warmup = upd <= 2
        for p in bundle["actor_params"]:
            p.requires_grad_(not warmup)
        specs = build_specs(upd, decks, meta, ladder, ladder_names)
        for s in specs:
            s["max_steps"] = args.max_steps
            s["seed"] += args.seed_offset
        profile: dict = {}
        timer = Timer(not args.no_profile)
        install_profiler(timer, {k: bundle[k] for k in ("learner", "anchor", "snapshot")})
        m0 = mem_state()
        guard = check_memory_guard(m0)
        if guard:
            print(f"[stage1] {guard}", flush=True)
            break
        try:
            t0 = time.perf_counter()
            _lanes, episodes = run_rollout(bundle, specs, device, profile,
                                            fp16="fp16" in args.opts,
                                            capture_opt="capture" in args.opts, timer=timer)
            rollout_s = time.perf_counter() - t0
            met, cache_s, update_s = run_update(
                bundle, episodes, device, precollate="precollate" in args.opts,
                profile=profile, timer=timer, warmup=warmup)
        finally:
            remove_profiler()
        m1 = mem_state()
        drift = fe.trunk_drift_vs(bundle["learner"], bundle["ref"])
        rec = trial_record(bundle, episodes, met, rollout_s=rollout_s, update_s=update_s,
                           cache_s=cache_s, profile=profile, timer=timer,
                           mem_start=m0, mem_end=m1, prefix=f"upd{upd}")
        rec.update({"update": upd, "warmup": warmup, "trunk_drift": drift,
                    "decision_ms": dict(Counter(s["decision_ms"] for s in specs)),
                    "opp_mix": dict(Counter(s["opp_kind"] for s in specs)),
                    "guard": check_memory_guard(m1)})
        history.append(rec)
        print(f"[stage1] {args.tag} upd{upd} rollout={rollout_s:.1f}s ppo={update_s:.1f}s "
              f"total={rollout_s + cache_s + update_s:.1f}s nans={rec[f'upd{upd}_nan']} "
              f"nf_grad={rec[f'upd{upd}_nf_grad']} rb={rec[f'upd{upd}_rollbacks']} "
              f"trunk_drift={drift} rss={m1['rss_mb']:.0f}MB mps={m1['mps_mb']:.0f}MB",
              flush=True)
        if rec["guard"]:
            print(f"[stage1] guard: {rec['guard']}", flush=True)
            break
        if drift != 0.0:
            print("[stage1] trunk drift detected; stopping", flush=True)
            break
    report = {"tag": args.tag, "opts": args.opts, "device": device,
              "lanes": 40, "max_steps": args.max_steps, "updates": len(history),
              "history": history, "mem_final": mem_state()}
    (out / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=("smoke", "full", "verify-capture",
                                                      "verify-precollate", "fp16-fidelity",
                                                      "batch-bench"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--opts", default="none", help="comma list: capture,precollate,fp16")
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--updates", type=int, default=3)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--n-obs", type=int, default=10000)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--warmup", action="store_true")
    ap.add_argument("--no-profile", action="store_true")
    args = ap.parse_args()
    args.opts = [o for o in args.opts.split(",") if o and o != "none"]
    print(f"[stage1] mode={args.mode} tag={args.tag} opts={args.opts} "
          f"lanes={args.lanes} max_steps={args.max_steps}", flush=True)
    return {"smoke": mode_smoke, "full": mode_full, "verify-capture": mode_verify_capture,
            "verify-precollate": mode_verify_precollate, "fp16-fidelity": mode_fp16_fidelity,
            "batch-bench": mode_batch_bench}[args.mode](args)


if __name__ == "__main__":
    raise SystemExit(main())
