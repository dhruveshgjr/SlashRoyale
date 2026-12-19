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
    state_holder: dict = {"session_tensorizer": None, "state": None, "first": True}

    def end():
        t = state_holder["session_tensorizer"]
        if t is not None:
            try:
                t.end_episode()
            except Exception:
                pass
        state_holder.update(session_tensorizer=None, state=None, first=True)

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
            if gate_bias:
                # Forced-gate replay: ACT iff biased argmax says ACT.
                biased = masked.clone()
                biased[1] += gate_bias
                preselected = torch.argmax(biased).reshape(1)
                output = model._decode(
                    batch, context, sample=False, forced_actions=None,
                    gate_temperature=1.0, action_temperature=1.0, continue_temperature=1.0,
                    validate=False, preselected_gate=preselected,
                )
            elif sample:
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
                "gate": int(output.actions.gate[0]),  # GATE_WAIT=0, GATE_ACT=1
                "forced_gate": int(forced_output.actions.gate[0]) if forced_output is not None else -1,
                "p_wait": round(float(probs[0]), 6),
                "p_act": round(float(probs[1]), 6),
                "gate_logits": [round(float(x), 4) for x in gate_logits.tolist()],
                "n_legal_candidates": int(legal.sum()),
                "match_scalars": [round(float(x), 4) for x in batch.match_scalars[0].tolist()],
                "top_candidates": top_candidates,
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
