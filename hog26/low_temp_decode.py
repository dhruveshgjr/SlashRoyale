"""A RoyaleLearn decode plugin that samples at temperature 0.7.

RoyaleLearn's frozen-policy decoder accepts ``plugin:module:function``; the
function gets masked log-probabilities, the action mask and the observation
vector for a batch of one row, and returns one legal action.  The global torch
generator is seeded per battle by the evaluation driver, so a replay is exact.
"""

from __future__ import annotations

import torch

TEMPERATURE = 0.7


def sample_07(log_probs, mask, vector):
    """One temperature-0.7 sample from the masked distribution, per row."""
    scaled = (log_probs.float() / TEMPERATURE).exp()
    scaled = scaled * mask.to(scaled.dtype)
    scaled = scaled / scaled.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.multinomial(scaled, 1).squeeze(-1)
