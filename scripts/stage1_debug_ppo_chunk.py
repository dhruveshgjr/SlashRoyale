"""Debug: locate the first PPO chunk that fails after a fast-capture rollout."""
from __future__ import annotations

import torch

import hog26.finetune_everlight as fe
from hog26 import stage1_pipeline as sp

device = "mps" if torch.backends.mps.is_available() else "cpu"
decks, meta, ladder, ladder_names = sp.deck_context(device)
specs = sp.build_specs(1, decks, meta, ladder, ladder_names)
for s in specs:
    s["max_steps"] = 180
bundle = sp.make_models(device)
_lanes, episodes = sp.run_rollout(bundle, specs, device, {}, fp16=False,
                                  capture_opt=True, timer=sp.Timer(False))
model = bundle["learner"]
cache = fe._anchor_cache_from_captures(episodes)
for ei, ep in enumerate(episodes):
    traj = ep["trajectory"]
    for start in range(0, len(traj), 128):
        rows = traj[start:start + 128]
        obs = [t["batch"] for t in rows]
        acts = [t["actions"] for t in rows]
        concat = fe.concatenate_padded_tensor_records(tuple(obs)).to(device)
        obs_d = tuple(concat.narrow_batch(i, 1) for i in range(len(rows)))
        try:
            fe._eval_chunk_cached_with_logits(model, obs_d, acts, rows, device)
        except Exception as exc:
            fc = fe.concatenate_padded_tensor_records(tuple(acts)).to(device)
            active = (fc.gate == fe.GATE_ACT)
            badrow = int(active.nonzero().flatten()[0]) if active.any() else 0
            print("CAP20", "gate", int(rows[badrow]["actions"].gate[0]),
                  "uids", rows[badrow]["actions"].candidate_uid[0].tolist()[:3],
                  "shapes", tuple(rows[badrow]["actions"].candidate_uid.shape))
            print("ROW", badrow, "gate", int(fc.gate[badrow]),
                  "micro", int(fc.micro_action_count[badrow]),
                  "uids", fc.candidate_uid[badrow].tolist()[:6],
                  "cap_gate", bool(rows[badrow].get("act")),
                  "cap_logp", rows[badrow].get("logp"))
            print("FAIL", ei, start, "rows", len(rows),
                  "obs_rows", concat.match_scalars.shape[0],
                  "act_rows", fc.gate.shape[0],
                  "act_idx_max", int(active.nonzero().flatten().max()) if active.any() else None,
                  "cand_uid_max", int(fc.candidate_uid[active].max()) if active.any() else None,
                  "cand_count", int(fe.concatenate_padded_tensor_records(tuple(obs)).candidates.uid.shape[1]),
                  repr(exc)[:100], flush=True)
            raise SystemExit(0)
print("NO FAILURE", flush=True)
