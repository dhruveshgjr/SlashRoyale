"""Debug: use the model's own resolver to find invalid captured actions."""
from __future__ import annotations

import sys

import torch

import hog26.finetune_everlight as fe
from hog26 import stage1_pipeline as sp

device = "mps" if torch.backends.mps.is_available() else "cpu"
decks, meta, ladder, ladder_names = sp.deck_context(device)
specs = sp.build_specs(1, decks, meta, ladder, ladder_names)
for s in specs:
    s["max_steps"] = int(sys.argv[1]) if len(sys.argv) > 1 else 180
for name, opt in (("orig", False), ("fast", True)):
    bundle = sp.make_models(device)
    model = bundle["learner"]
    _lanes, episodes = sp.run_rollout(bundle, specs, device, {}, fp16=False,
                                      capture_opt=opt, timer=sp.Timer(False))
    bad_rows = []
    for ei, ep in enumerate(episodes):
        for ti, t in enumerate(ep["trajectory"]):
            b = t["batch"].to(device)
            a = t["actions"].to(device)
            try:
                model._resolve_candidate_indices(b, a)
            except Exception as exc:
                bad_rows.append((ei, ti, str(exc)[:60]))
    print(name, "bad_rows", len(bad_rows), "sample", bad_rows[:5], flush=True)
