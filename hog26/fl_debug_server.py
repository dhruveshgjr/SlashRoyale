"""Debug variant of FirstLight serve_policy: exposes gate/candidate probs.

Run inside a FirstLight tree (cwd + sys.path set from argv):
    python hog26/fl_debug_server.py <tree> <checkpoint>
Protocol: newline JSON ops {op: start|observe|act|end, ...}; act replies
include debug={p_wait, p_act, top_candidates:[{card_id, hand_slot, p}...]}.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def decode_plan(gate_bias: float, sample: bool) -> str:
    """Task 20D.5: decode branch selection.

    Historical bug: the gate_bias branch was checked first, so
    sample=True was silently ignored whenever gate_bias was set (the
    A6_sample sim arm was a provable no-op).  Sampling now takes
    precedence; the bias is applied to the ACT logit before sampling
    the gate ("sampled_biased").
    """
    if sample:
        return "sampled_biased" if gate_bias else "sampled"
    return "biased_argmax" if gate_bias else "argmax"


def biased_gate_probs(gate_logits: list[float], gate_bias: float) -> list[float]:
    """Softmax over [WAIT, ACT] logits with gate_bias added to ACT (pure)."""
    import math

    a, b = float(gate_logits[0]), float(gate_logits[1]) + float(gate_bias)
    m = max(a, b)
    ea, eb = math.exp(a - m), math.exp(b - m)
    tot = ea + eb
    return [ea / tot, eb / tot]


def retarget_sequence(seq, cell: int):
    """Copy an ActionSequenceV4 with micro-action 0's target_cell replaced.

    Phase 2B (§4A): the live bridge may nudge a building tile after the
    server recorded the model's placement.  ``record_action`` copies
    ``target_cell`` verbatim into previous_action (tensorizer.py:463) and
    resolves the candidate by UID, so a retargeted clone of the per-slot
    sequence records exactly the executed tile.  Shallow copy: tensor
    fields other than target_cell are shared (record_action only reads
    them); the original sequence is never mutated.
    """
    import copy

    out = copy.copy(seq)
    target = seq.target_cell.clone()
    target[0, 0] = int(cell)
    out.target_cell = target
    return out


def main() -> int:
    tree, checkpoint = sys.argv[1], sys.argv[2]
    sys.path.insert(0, tree)
    import torch

    torch.set_num_threads(1)
    from native_runner.contracts import EpisodeConfigV1, ObservationV1
    from native_runner.training.v4.decoding import decode_action_sequence_v4
    from native_runner.training.v4.factory import build_episode_tensorizer_v4
    from native_runner.training.v4.model import ShadowCandidateLegality
    from native_runner.training.v4.policy_session import load_policy_v4
    try:  # yes-delay tree only; main tree ShadowCandidateLegality takes 2 args
        from native_runner.training.v4.decoding import elixir_multiplier_from_match_scalars
    except ImportError:
        elixir_multiplier_from_match_scalars = None  # type: ignore[assignment]

    loaded = load_policy_v4(checkpoint, device="cpu")
    model = loaded.model
    state_holder: dict = {
        "session_tensorizer": None, "state": None, "first": True,
        "last_batch": None, "last_seq_by_slot": {}, "last_wait_seq": None,
        "last_forced_seq": None, "last_model_seq": None,
        "last_committed_mode": None, "commit_count": 0,
    }

    def end():
        t = state_holder["session_tensorizer"]
        if t is not None:
            try:
                t.end_episode()
            except Exception:
                pass
        state_holder.update(
            session_tensorizer=None, state=None, first=True,
            last_batch=None, last_seq_by_slot={}, last_wait_seq=None,
            last_forced_seq=None, last_model_seq=None,
            last_committed_mode=None,
        )

    def handle(req):
        op = req["op"]
        if op == "end":
            end()
            return {"ok": True}
        if op == "start":
            end()
            episode = EpisodeConfigV1.from_mapping(req["episode"])
            observation = ObservationV1.from_mapping(req["observation"])
            tensorizer = build_episode_tensorizer_v4(episode, actor_owner=observation.owner)
            tensorizer.start_episode(
                observation,
                initial_elixir={int(k): float(v) for k, v in req["initial_elixir"].items()},
            )
            state_holder.update(
                session_tensorizer=tensorizer,
                state=model.initial_state(1, device=torch.device("cpu")),
                first=True,
            )
            return {"ok": True, "checkpoint_id": loaded.checkpoint_id}
        tensorizer = state_holder["session_tensorizer"]
        if tensorizer is None:
            raise ValueError("no episode")
        if op == "commit_action":
            # Sync tensorizer.previous_action with the *actual* executed or
            # vetoed action so overrides/HOLDs never desync the LSTM input.
            last_batch = state_holder.get("last_batch")
            if last_batch is None:
                return {"ok": False, "error": "no pending act batch"}
            mode = str(req.get("mode") or "model")
            seq = None
            if mode == "wait":
                seq = state_holder.get("last_wait_seq")
            elif mode == "forced":
                seq = state_holder.get("last_forced_seq") or state_holder.get("last_wait_seq")
            elif mode == "slot":
                slot = int(req.get("hand_slot", -1))
                seq = (state_holder.get("last_seq_by_slot") or {}).get(slot)
            elif mode == "slot_cell":
                # Phase 2B: per-slot sequence with the *executed* (nudged)
                # target cell.  cell = gy*board_width + gx (decoding.py:448-450).
                slot = int(req.get("hand_slot", -1))
                cell = int(req.get("target_cell", -1))
                base_seq = (state_holder.get("last_seq_by_slot") or {}).get(slot)
                if base_seq is not None and 0 <= cell < 576:
                    seq = retarget_sequence(base_seq, cell)
            else:
                seq = state_holder.get("last_model_seq")
            if seq is None:
                return {"ok": False, "error": f"missing seq for mode={mode}"}
            tensorizer.record_action(seq, last_batch, row=0, validate=False)
            state_holder["last_committed_mode"] = mode
            state_holder["commit_count"] = int(state_holder.get("commit_count", 0)) + 1
            return {"ok": True, "committed_mode": mode, "commit_count": state_holder["commit_count"]}
        observation = ObservationV1.from_mapping(req["observation"])
        if op == "observe":
            tensorizer.tensorize(observation, validate=False)
            return {"ok": True}
        if op != "act":
            raise ValueError(f"bad op {op}")
        sample = bool(req.get("sample", False))
        gate_bias = float(req.get("gate_bias", 0.0))
        from native_runner.contracts import ObservationTier  # noqa: F401

        batch = tensorizer.tensorize(observation, validate=False)
        episode_start = torch.tensor([state_holder["first"]], dtype=torch.bool)
        with torch.inference_mode():
            context = model.forward(batch, state_holder["state"], episode_start=episode_start, validate=False)
            if elixir_multiplier_from_match_scalars is not None:
                shadow = ShadowCandidateLegality(
                    batch.candidates,
                    model.config,
                    elixir_multiplier=elixir_multiplier_from_match_scalars(batch.match_scalars),
                    allowed_delay_bins=getattr(model, "_inference_delay_offset_mask", None),
                )
            else:
                shadow = ShadowCandidateLegality(batch.candidates, model.config)
            legal = shadow.candidate_mask()
            gate_logits = model.gate_head(context.policy_context)[0].float()
            masked = gate_logits.clone()
            if not bool(legal.any()):
                masked[1] = -1e9
            probs = torch.softmax(masked, dim=-1)
            decoder_base = model.decoder_initial(context.policy_context)
            decoder_context = model._decoder_context(decoder_base, context.encoded)
            cand_logits = model.candidate_logits(decoder_context, context.encoded.candidate_memory)[0].float()
            cand_masked = cand_logits.masked_fill(~legal[0], -1e9)
            cand_probs = torch.softmax(cand_masked, dim=-1)
            topk = torch.topk(cand_probs, k=min(5, cand_probs.numel()))
            cands = batch.candidates
            top_candidates = []
            for idx, p in zip(topk.indices.tolist(), topk.values.tolist()):
                top_candidates.append({
                    "idx": int(idx),
                    "p": round(float(p), 6),
                    "card_id": int(cands.native_visible_card_id[0, idx]) if hasattr(cands, "native_visible_card_id") else -1,
                    "hand_slot": int(cands.native_hand_slot[0, idx]) if hasattr(cands, "native_hand_slot") else -1,
                    "legal": bool(legal[0, idx]),
                })
            # Per-hand-slot candidate decode: exposes the model's own argmax
            # legal placement + probability for every legal card in hand (at
            # most 4 cards).  Used by hog26.counter_efficiency to pick the
            # minimum-sufficient counter without ever inventing a tile.
            candidate_actions = []
            seq_by_slot: dict[int, Any] = {}
            wait_seq = None
            try:
                from native_runner.training.v4.tensors import ActionSequenceV4, TARGET_GRID

                max_micro = int(model.config.max_micro_actions)
                wait_seq = ActionSequenceV4(
                    gate=torch.tensor([0], dtype=torch.long),
                    micro_action_count=torch.tensor([0], dtype=torch.long),
                    candidate_index=torch.full((1, max_micro), -1, dtype=torch.long),
                    candidate_uid=torch.full((1, max_micro), -1, dtype=torch.long),
                    target_cell=torch.full((1, max_micro), -1, dtype=torch.long),
                    delay_offset_bin=torch.full((1, max_micro), -1, dtype=torch.long),
                )
                seen_slots: set[int] = set()
                legal_order = torch.argsort(cand_masked, descending=True).tolist()
                for cand_i in legal_order:
                    if not bool(legal[0, cand_i]):
                        continue
                    slot_raw = int(cands.native_hand_slot[0, cand_i]) if hasattr(cands, "native_hand_slot") else -1
                    if slot_raw < 0 or slot_raw in seen_slots:
                        continue
                    seen_slots.add(slot_raw)
                    sel_cand = torch.tensor([cand_i], dtype=torch.long)
                    sel_mem = model._selected_candidate_memory(context.encoded.candidate_memory, sel_cand)
                    sel_mode = int(cands.target_mode[0, cand_i])
                    if sel_mode == TARGET_GRID:
                        loc_logits, _ = model._location_logits(
                            decoder_context, sel_mem, context.encoded.spatial_memory
                        )
                        placement = shadow.selected_placement(sel_cand).flatten(1)
                        if bool(placement.any()):
                            loc_masked = loc_logits.flatten(1).masked_fill(~placement, -1e9)
                            cell_i = int(torch.argmax(loc_masked, dim=-1)[0])
                        else:
                            cell_i = -1
                    else:
                        cell_i = -1
                    delay_mask = shadow.delay_offset_mask(step=0, candidate_index=sel_cand)
                    delay_i = int(torch.argmax(delay_mask.int(), dim=-1)[0]) if bool(delay_mask.any()) else 0
                    c_idx = torch.full((1, max_micro), -1, dtype=torch.long)
                    c_uid = torch.full((1, max_micro), -1, dtype=torch.long)
                    c_tgt = torch.full((1, max_micro), -1, dtype=torch.long)
                    c_dly = torch.full((1, max_micro), -1, dtype=torch.long)
                    c_idx[0, 0] = int(cand_i)
                    c_uid[0, 0] = int(cands.uid[0, cand_i])
                    c_tgt[0, 0] = int(cell_i)
                    c_dly[0, 0] = int(delay_i)
                    seq = ActionSequenceV4(
                        gate=torch.tensor([1], dtype=torch.long),
                        micro_action_count=torch.tensor([1], dtype=torch.long),
                        candidate_index=c_idx,
                        candidate_uid=c_uid,
                        target_cell=c_tgt,
                        delay_offset_bin=c_dly,
                    )
                    dec_cand = decode_action_sequence_v4(
                        seq,
                        batch.candidates,
                        row=0,
                        observation=observation,
                        catalog=tensorizer.catalog,
                        deck=tensorizer.deck,
                        card_costs=tensorizer.card_costs,
                        ability_id_by_vocab_id=tensorizer.ability_id_by_vocab_id,
                        horizontal_mirror=tensorizer.perspective.horizontal_mirror,
                        hand_slot_permutation=tensorizer.perspective.hand_slot_permutation,
                        config=tensorizer.config,
                        base_latency_ticks=1,
                        base_latency_ms=0.0,
                        validate=False,
                    )
                    if dec_cand.actions:
                        act_dict = dec_cand.actions[0].to_dict()
                        mapped_slot = int(act_dict.get("hand_slot", slot_raw))
                        seq_by_slot[mapped_slot] = seq
                        candidate_actions.append({
                            "idx": int(cand_i),
                            "p": round(float(cand_probs[cand_i]), 6),
                            "card_id": int(cands.native_visible_card_id[0, cand_i]) if hasattr(cands, "native_visible_card_id") else -1,
                            "hand_slot": mapped_slot,
                            "action": act_dict,
                        })
                    if len(seen_slots) >= 4:
                        break
            except Exception as _cand_exc:
                candidate_actions = []
                _cand_err = f"{type(_cand_exc).__name__}: {_cand_exc}"
            else:
                _cand_err = ""
            plan = decode_plan(gate_bias, sample)
            if plan == "sampled_biased":
                # Task 20D.5 fix: sample the gate from bias-adjusted probs,
                # then stochastic decode (was: sample silently ignored).
                biased = masked.clone()
                biased[1] += gate_bias
                gate_probs_t = torch.softmax(biased, dim=-1)
                preselected = torch.multinomial(gate_probs_t, 1).reshape(1)
                output = model._decode(
                    batch, context, sample=True, forced_actions=None,
                    gate_temperature=getattr(model, "ppo_gate_temperature", 1.0),
                    action_temperature=getattr(model, "ppo_action_temperature", 1.0),
                    continue_temperature=getattr(model, "ppo_continue_temperature", 1.0),
                    validate=False, preselected_gate=preselected,
                )
            elif plan == "biased_argmax":
                # Forced-gate replay: ACT iff biased argmax says ACT.
                biased = masked.clone()
                biased[1] += gate_bias
                preselected = torch.argmax(biased).reshape(1)
                output = model._decode(
                    batch, context, sample=False, forced_actions=None,
                    gate_temperature=1.0, action_temperature=1.0, continue_temperature=1.0,
                    validate=False, preselected_gate=preselected,
                )
            elif plan == "sampled":
                output = model._select_action(batch, context, sample=True, validate=False)
            else:
                output = model._select_action(batch, context, sample=False, validate=False)
            # Anti-leak shadow decode: the model's own argmax legal candidate +
            # location under a forced ACT gate.  Pure w.r.t. recurrent state:
            # only ``output`` (the gate-selected action) is recorded below.
            # With no legal candidate a forced ACT is meaningless, so skip it
            # rather than letting an all-masked categorical raise here.
            forced_output = (
                model._select_action(batch, context, sample=False, validate=False, preselected_act=True)
                if bool(legal.any()) else None
            )
        output.actions.validate(model.config, candidate_count=int(batch.candidates.mask.shape[1]))
        if forced_output is not None:
            forced_output.actions.validate(model.config, candidate_count=int(batch.candidates.mask.shape[1]))
            forced_decoded = decode_action_sequence_v4(
                forced_output.actions,
                batch.candidates,
                row=0,
                observation=observation,
                catalog=tensorizer.catalog,
                deck=tensorizer.deck,
                card_costs=tensorizer.card_costs,
                ability_id_by_vocab_id=tensorizer.ability_id_by_vocab_id,
                horizontal_mirror=tensorizer.perspective.horizontal_mirror,
                hand_slot_permutation=tensorizer.perspective.hand_slot_permutation,
                config=tensorizer.config,
                base_latency_ticks=1,
                base_latency_ms=0.0,
                validate=False,
            )
        decoded = decode_action_sequence_v4(
            output.actions,
            batch.candidates,
            row=0,
            observation=observation,
            catalog=tensorizer.catalog,
            deck=tensorizer.deck,
            card_costs=tensorizer.card_costs,
            ability_id_by_vocab_id=tensorizer.ability_id_by_vocab_id,
            horizontal_mirror=tensorizer.perspective.horizontal_mirror,
            hand_slot_permutation=tensorizer.perspective.hand_slot_permutation,
            config=tensorizer.config,
            base_latency_ticks=1,
            base_latency_ms=0.0,
            validate=False,
        )
        tensorizer.record_action(output.actions, batch, row=0, validate=False)
        state_holder["last_batch"] = batch
        state_holder["last_seq_by_slot"] = seq_by_slot
        state_holder["last_wait_seq"] = wait_seq
        state_holder["last_model_seq"] = output.actions
        state_holder["last_forced_seq"] = forced_output.actions if forced_output is not None else None
        state_holder["last_committed_mode"] = "model"
        state_holder["state"] = output.next_state
        state_holder["first"] = False
        return {
            "ok": True,
            "tick": observation.tick,
            "actions": [a.to_dict() for a in decoded.actions],
            "forced_actions": (
                [a.to_dict() for a in forced_decoded.actions] if forced_output is not None else []
            ),
            "debug": {
                # Task 21.1: value-head output exposed (log/shadow only;
                # the bridge ignores unknown debug keys).  context.value is
                # computed by forward() regardless — serialization is free.
                "value": (round(float(output.value.reshape(-1)[0]), 6)
                          if getattr(output, "value", None) is not None else None),
                "gate": int(output.actions.gate[0]),  # GATE_WAIT=0, GATE_ACT=1
                "forced_gate": int(forced_output.actions.gate[0]) if forced_output is not None else -1,
                "p_wait": round(float(probs[0]), 6),
                "p_act": round(float(probs[1]), 6),
                "gate_logits": [round(float(x), 4) for x in gate_logits.tolist()],
                "n_legal_candidates": int(legal.sum()),
                "match_scalars": [round(float(x), 4) for x in batch.match_scalars[0].tolist()],
                "top_candidates": top_candidates,
                "candidate_actions": candidate_actions,
                "candidate_actions_error": _cand_err,
                "sample": sample,
                "gate_bias": gate_bias,
            },
        }

    for line in sys.stdin:
        try:
            result = handle(json.loads(line))
        except Exception as exc:  # mirror serve_policy failure semantics
            end()
            result = {"ok": False, "error": str(exc)}
        print(json.dumps(result), flush=True)
    end()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
