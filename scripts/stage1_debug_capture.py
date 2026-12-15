"""Debug: compare original vs fast captures at 40 lanes without PPO."""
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
eps = {}
second_opt = (len(sys.argv) > 2 and sys.argv[2] == "fast")
for name, opt in (("orig", False), ("second", second_opt)):
    bundle = sp.make_models(device)
    timer = sp.Timer(False)
    profile = {}
    _lanes, episodes = sp.run_rollout(bundle, specs, device, profile, fp16=False,
                                      capture_opt=opt, timer=timer)
    eps[name] = episodes
    print(name, len(episodes), sum(len(e["trajectory"]) for e in episodes), flush=True)
eq = sp._captures_equal(eps["orig"], eps["second"])
print(json.dumps(eq, indent=2))
