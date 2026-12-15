"""Debug: find chunks where concatenated obs/action row counts differ."""
from __future__ import annotations

import torch

import hog26.finetune_everlight as fe
from hog26 import stage1_pipeline as sp

device = "mps" if torch.backends.mps.is_available() else "cpu"
decks, meta, ladder, ladder_names = sp.deck_context(device)
specs = sp.build_specs(1, decks, meta, ladder, ladder_names)
for s in specs:
    s["max_steps"] = 180
for name, opt in (("orig", False), ("fast", True)):
    bundle = sp.make_models(device)
    _lanes, episodes = sp.run_rollout(bundle, specs, device, {}, fp16=False,
                                      capture_opt=opt, timer=sp.Timer(False))
    bad = []
    for ei, ep in enumerate(episodes):
        traj = ep["trajectory"]
        for start in range(0, len(traj), 128):
            sl = traj[start:start + 128]
            obs = fe.concatenate_padded_tensor_records(tuple(t["batch"] for t in sl))
            acts = fe.concatenate_padded_tensor_records(tuple(t["actions"] for t in sl))
            ob, ac = obs.match_scalars.shape[0], acts.gate.shape[0]
            if ob != ac or ob != len(sl):
                bad.append((ei, start, len(sl), ob, ac))
    print(name, "bad_chunks", len(bad), "sample", bad[:8], flush=True)
