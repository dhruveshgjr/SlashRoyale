"""Debug: count invalid stored candidate UIDs in captures, original vs fast."""
from __future__ import annotations

import json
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
    _lanes, episodes = sp.run_rollout(bundle, specs, device, {}, fp16=False,
                                      capture_opt=opt, timer=sp.Timer(False))
    bad = 0
    total = 0
    worst = 0
    for ep in episodes:
        for t in ep["trajectory"]:
            b = t["batch"].to(device)
            a = t["actions"].to(device)
            active = (torch.arange(a.gate.shape[1] if a.gate.ndim > 1 else 1, device=device)
                      < a.micro_action_count.reshape(-1)[0])
            active = active.to(device)
            matches = (b.candidates.uid[None, :] == a.candidate_uid.reshape(-1)[:, None]) \
                & b.candidates.mask[None, :]
            cnt = matches.sum(-1)
            bad += int((active & (cnt != 1)).sum())
            total += int(active.sum())
            worst = max(worst, int(a.candidate_uid.max()))
    print(name, "bad", bad, "total", total, "max_uid", worst, flush=True)
