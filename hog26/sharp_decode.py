"""Two-stage sharp-play decoders for policies with calibrated NOOP logit bias.

Stage 1 decides ``play`` vs ``NOOP`` from ``P(play) = 1 - P(NOOP)`` (either
via a probability threshold ``tau`` or Bernoulli sampling on ``P(play)``).
Stage 2 picks the sharpest legal ``(slot, tile)`` among non-NOOP actions only
(either ``argmax`` or low-temperature ``temp=0.3`` sampling).

Also provides ``royalelearn`` decode-plugin entrypoints
(``plugin:hog26.sharp_decode:<fn>``) taking ``(log_probs, mask, vector)``.
"""

from __future__ import annotations

import torch
from royalegym.action import NOOP


def sharp_decode_batch(
    log_probs: torch.Tensor,
    mask: torch.Tensor,
    *,
    gate: str = "bernoulli",
    tau: float = 0.45,
    tile_mode: str = "argmax",
    tile_temp: float = 0.3,
    uniforms: torch.Tensor | None = None,
) -> torch.Tensor:
    """Two-stage sharp decode on masked ``(B, n_actions)`` log-probabilities.

    Args:
        log_probs: Masked log-probabilities ``(B, A)``.
        mask: Boolean legal action mask ``(B, A)``.
        gate: ``"bernoulli"`` (sample play vs hold from ``P(play)``) or
            ``"threshold"`` (play iff ``P(play) >= tau``).
        tau: Play probability threshold when ``gate == "threshold"``.
        tile_mode: ``"argmax"`` or ``"temp"`` among non-NOOP legal actions.
        tile_temp: Temperature when ``tile_mode == "temp"``.
        uniforms: Optional ``(B,)`` uniforms in ``[0, 1)`` for ``"bernoulli"``.
    """
    bsz = log_probs.shape[0]
    device = log_probs.device
    play_mask = mask[:, 1:]
    has_play = play_mask.any(dim=-1)

    p_noop = log_probs[:, NOOP].float().exp().clamp(0.0, 1.0)
    p_play = 1.0 - p_noop

    if gate == "threshold":
        should_play = (p_play >= float(tau)) & has_play
    elif gate == "bernoulli":
        if uniforms is None:
            u = torch.rand(bsz, device=device, dtype=torch.float32)
        else:
            u = uniforms.to(device=device, dtype=torch.float32)
        should_play = (u < p_play) & has_play
    else:
        raise ValueError(f"Unknown gate {gate!r}; expected 'bernoulli' or 'threshold'")

    play_logits = log_probs[:, 1:].float().masked_fill(~play_mask, -1e9)
    if tile_mode == "argmax":
        best_non_noop = 1 + play_logits.argmax(dim=-1)
    elif tile_mode == "temp":
        scaled = play_logits / float(tile_temp)
        scaled = scaled - scaled.max(dim=-1, keepdim=True).values
        probs = scaled.exp() * play_mask.to(torch.float32)
        # Fallback to uniform legal (or slot 0 on forced-NOOP rows so multinomial never sees 0-sum).
        row_sum = probs.sum(dim=-1, keepdim=True)
        fallback = torch.where(
            has_play.unsqueeze(-1),
            play_mask.to(torch.float32) / play_mask.sum(dim=-1, keepdim=True).clamp_min(1),
            torch.nn.functional.one_hot(torch.zeros(bsz, dtype=torch.int64, device=device), probs.shape[-1]).to(torch.float32),
        )
        probs = torch.where(row_sum > 0, probs / row_sum.clamp_min(1e-12), fallback)
        best_non_noop = 1 + torch.multinomial(probs, 1).squeeze(-1)
    else:
        raise ValueError(f"Unknown tile_mode {tile_mode!r}; expected 'argmax' or 'temp'")

    noop_tensor = torch.full((bsz,), NOOP, dtype=torch.int64, device=device)
    return torch.where(should_play, best_non_noop.to(torch.int64), noop_tensor)


def sharp_bernoulli(
    log_probs: torch.Tensor, mask: torch.Tensor, vector: torch.Tensor
) -> torch.Tensor:
    """RoyaleLearn decode plugin: Bernoulli(P(play)) gate + argmax non-NOOP."""
    return sharp_decode_batch(log_probs, mask, gate="bernoulli", tile_mode="argmax")


def sharp_tau025(
    log_probs: torch.Tensor, mask: torch.Tensor, vector: torch.Tensor
) -> torch.Tensor:
    """RoyaleLearn decode plugin: P(play) >= 0.25 gate + argmax non-NOOP."""
    return sharp_decode_batch(log_probs, mask, gate="threshold", tau=0.25, tile_mode="argmax")


def sharp_tau030(
    log_probs: torch.Tensor, mask: torch.Tensor, vector: torch.Tensor
) -> torch.Tensor:
    """RoyaleLearn decode plugin: P(play) >= 0.30 gate + argmax non-NOOP."""
    return sharp_decode_batch(log_probs, mask, gate="threshold", tau=0.30, tile_mode="argmax")


#: royalegym GridActionParser layout: 4 hand slots x (18 x 32) tiles = 2304 + NOOP.
N_SLOTS = 4
N_TILES = 576


def sharp_factorized_decode_batch(
    log_probs: torch.Tensor,
    mask: torch.Tensor,
    *,
    gate: str = "threshold",
    tau: float = 0.25,
    uniforms: torch.Tensor | None = None,
) -> torch.Tensor:
    """Factorized sharp decode: gate on total ``P(play) = 1 - P(NOOP)``, then pick the
    argmax *card slot* by its marginal probability (summed over that slot's tiles), then
    the argmax *tile* within that slot.

    This fixes the joint-argmax failure mode of :func:`sharp_decode_batch`: a card whose
    probability mass is spread across many legal tiles (buildings, spells) can have a high
    total ``p(card)`` yet lose the per-tile joint argmax to a troop whose mass is concentrated
    on a few high-value tiles. Factorizing picks the most likely *card* first, then its best
    tile, so spread-mass cards are no longer starved.

    Args:
        log_probs: Masked log-probabilities ``(B, 1 + N_SLOTS * N_TILES)``.
        mask: Boolean legal action mask ``(B, 1 + N_SLOTS * N_TILES)``.
        gate: ``"threshold"`` (play iff ``P(play) >= tau``) or ``"bernoulli"``.
        tau: Play probability threshold when ``gate == "threshold"``.
        uniforms: Optional ``(B,)`` uniforms in ``[0, 1)`` for ``"bernoulli"``.
    """
    bsz = log_probs.shape[0]
    device = log_probs.device
    n_actions = log_probs.shape[1]
    if n_actions != 1 + N_SLOTS * N_TILES:
        raise ValueError(
            f"factorized decode expects {1 + N_SLOTS * N_TILES} actions "
            f"(1 + {N_SLOTS} slots x {N_TILES} tiles), got {n_actions}"
        )
    play_mask = mask[:, 1:]
    has_play = play_mask.any(dim=-1)

    p_noop = log_probs[:, NOOP].float().exp().clamp(0.0, 1.0)
    p_play = 1.0 - p_noop

    if gate == "threshold":
        should_play = (p_play >= float(tau)) & has_play
    elif gate == "bernoulli":
        if uniforms is None:
            u = torch.rand(bsz, device=device, dtype=torch.float32)
        else:
            u = uniforms.to(device=device, dtype=torch.float32)
        should_play = (u < p_play) & has_play
    else:
        raise ValueError(f"Unknown gate {gate!r}; expected 'bernoulli' or 'threshold'")

    # (B, N_SLOTS * N_TILES) probabilities; masked entries are ~0 after exp of log_softmax.
    probs = log_probs[:, 1:].float().exp() * play_mask.to(torch.float32)
    tiles = probs.view(bsz, N_SLOTS, N_TILES)
    tile_mask = play_mask.view(bsz, N_SLOTS, N_TILES)

    # Stage 2a: argmax card slot by marginal probability over its tiles.
    slot_probs = tiles.sum(dim=-1)  # (B, N_SLOTS)
    slot_legal = tile_mask.any(dim=-1)  # (B, N_SLOTS)
    slot_probs = slot_probs.masked_fill(~slot_legal, -1.0)
    best_slot = slot_probs.argmax(dim=-1)  # (B,)

    # Stage 2b: argmax tile within the chosen slot (legal tiles only).
    # gather along axis 1 (slots): pick row best_slot[b] of tiles -> (B, 1, N_TILES).
    slot_idx = best_slot.view(-1, 1, 1).expand(-1, 1, N_TILES)  # (B, 1, N_TILES)
    chosen = tiles.gather(1, slot_idx).squeeze(1)  # (B, N_TILES)
    chosen_mask = tile_mask.gather(1, slot_idx).squeeze(1)  # (B, N_TILES)
    scaled = chosen.masked_fill(~chosen_mask, -1e9)
    best_tile = scaled.argmax(dim=-1)  # (B,)

    action = 1 + best_slot * N_TILES + best_tile
    noop = torch.full((bsz,), NOOP, dtype=torch.int64, device=device)
    return torch.where(should_play, action.to(torch.int64), noop)


def sharp_factorized_tau025(
    log_probs: torch.Tensor, mask: torch.Tensor, vector: torch.Tensor
) -> torch.Tensor:
    """RoyaleLearn decode plugin: P(play) >= 0.25 gate + argmax slot marginal + argmax tile."""
    return sharp_factorized_decode_batch(log_probs, mask, gate="threshold", tau=0.25)


def factorized_tile_sharp_decode_batch(
    log_probs: torch.Tensor,
    mask: torch.Tensor,
    *,
    gate: str = "bernoulli",
    tau: float = 0.45,
    tile_tau: float = 0.0,
    card_mode: str = "sample",
    uniforms: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Factorized tile-sharp decode for a calibrated policy.

    Three explicit stages, keeping the policy's play cadence but removing tile whiffs:

    1. **Play vs NOOP** uses the exact policy probability ``P(play) = 1 - P(NOOP)``:
       Bernoulli sampling (``gate="bernoulli"``, the default, matching ``--mode sampled``
       cadence) or a threshold on that total probability (``gate="threshold"``).
    2. **Card** is drawn from the marginal ``sum_tiles p(card, tile)`` (``card_mode="sample"``,
       the default, which preserves the policy's 8-card play frequencies), or taken by
       argmax (``card_mode="argmax"``). Either way a spell or building whose mass is
       spread over many legal tiles is not penalised by the joint argmax (the
       ``sharp_tau025`` failure mode).
    3. **Tile** is chosen sharply *within that card* only. ``tile_tau=0`` is argmax;
       ``tile_tau>0`` is sampling from ``p(tile | card) ** (1 / tile_tau)`` masked to
       legal tiles, giving a tunable sharpness knob independent of the play gate.

    Args:
        log_probs: Masked log-probabilities ``(B, 1 + 4 * 576)``.
        mask: Boolean legal-action mask, same shape.
        gate: ``"bernoulli"`` or ``"threshold"`` for stage 1.
        tau: Play-probability threshold when ``gate == "threshold"``.
        tile_tau: Tile temperature (0 = argmax, 0.2 / 0.35 = increasingly soft).
        card_mode: ``"sample"`` (marginal sample, default) or ``"argmax"``.
        uniforms: Optional ``(B,)`` uniforms for the Bernoulli gate (reproducibility).
        generator: Optional torch generator for tile sampling (reproducibility).
    """
    bsz = log_probs.shape[0]
    device = log_probs.device
    n_actions = log_probs.shape[1]
    if n_actions != 1 + N_SLOTS * N_TILES:
        raise ValueError(
            f"factorized tile decode expects {1 + N_SLOTS * N_TILES} actions "
            f"(1 + {N_SLOTS} slots x {N_TILES} tiles), got {n_actions}"
        )
    play_mask = mask[:, 1:]
    has_play = play_mask.any(dim=-1)

    p_noop = log_probs[:, NOOP].float().exp().clamp(0.0, 1.0)
    p_play = (1.0 - p_noop).clamp(0.0, 1.0)
    if gate == "threshold":
        should_play = (p_play >= float(tau)) & has_play
    elif gate == "bernoulli":
        if uniforms is None:
            u = (
                torch.rand(bsz, device=device, dtype=torch.float32, generator=generator)
                if generator is not None
                else torch.rand(bsz, device=device, dtype=torch.float32)
            )
        else:
            u = uniforms.to(device=device, dtype=torch.float32)
        should_play = (u < p_play) & has_play
    else:
        raise ValueError(f"Unknown gate {gate!r}; expected 'bernoulli' or 'threshold'")

    probs = log_probs[:, 1:].float().exp() * play_mask.to(torch.float32)
    tiles = probs.view(bsz, N_SLOTS, N_TILES)
    tile_mask = play_mask.view(bsz, N_SLOTS, N_TILES)

    # Stage 2: card from its marginal mass over its own legal tiles.
    slot_probs = tiles.sum(dim=-1)
    slot_legal = tile_mask.any(dim=-1)
    if card_mode == "argmax":
        best_slot = slot_probs.masked_fill(~slot_legal, -1.0).argmax(dim=-1)
    elif card_mode == "sample":
        safe = slot_probs * slot_legal.to(slot_probs.dtype)
        row_sum = safe.sum(dim=-1, keepdim=True)
        # Illegal slots must get probability 0; rows with no legal play fall back to
        # slot 0 (the stage-1 gate already forces NOOP there, so the slot is unused).
        fallback = torch.nn.functional.one_hot(
            torch.zeros(bsz, dtype=torch.int64, device=device), N_SLOTS
        ).to(slot_probs.dtype)
        slot_p = torch.where(row_sum > 0, safe / row_sum.clamp_min(1e-12), fallback)
        if generator is not None:
            best_slot = torch.multinomial(slot_p, 1, generator=generator).squeeze(-1)
        else:
            best_slot = torch.multinomial(slot_p, 1).squeeze(-1)
    else:
        raise ValueError(f"Unknown card_mode {card_mode!r}; expected 'sample' or 'argmax'")
    slot_idx = best_slot.view(-1, 1, 1).expand(-1, 1, N_TILES)
    chosen = tiles.gather(1, slot_idx).squeeze(1)
    chosen_mask = tile_mask.gather(1, slot_idx).squeeze(1)

    # Stage 3: sharp tile within the chosen card.
    if float(tile_tau) <= 0.0:
        best_tile = chosen.masked_fill(~chosen_mask, -1e9).argmax(dim=-1)
    else:
        chosen_logp = (
            log_probs[:, 1:].float().view(bsz, N_SLOTS, N_TILES).gather(1, slot_idx).squeeze(1)
        )
        scaled = chosen_logp / float(tile_tau)
        scaled = scaled.masked_fill(~chosen_mask, -1e9)
        scaled = scaled - scaled.max(dim=-1, keepdim=True).values
        w = scaled.exp() * chosen_mask.to(torch.float32)
        row_sum = w.sum(dim=-1, keepdim=True)
        fallback = torch.where(
            chosen_mask.any(dim=-1, keepdim=True),
            chosen_mask.to(torch.float32)
            / chosen_mask.sum(dim=-1, keepdim=True).clamp_min(1),
            torch.nn.functional.one_hot(
                torch.zeros(bsz, dtype=torch.int64, device=device), N_TILES
            ).to(torch.float32),
        )
        w = torch.where(row_sum > 0, w / row_sum.clamp_min(1e-12), fallback)
        if generator is not None:
            best_tile = torch.multinomial(w, 1, generator=generator).squeeze(-1)
        else:
            best_tile = torch.multinomial(w, 1).squeeze(-1)

    action = 1 + best_slot * N_TILES + best_tile
    noop = torch.full((bsz,), NOOP, dtype=torch.int64, device=device)
    return torch.where(should_play, action.to(torch.int64), noop)


def factorized_tile_sharp_tau0(
    log_probs: torch.Tensor, mask: torch.Tensor, vector: torch.Tensor
) -> torch.Tensor:
    """Plugin: Bernoulli(P(play)) + card sampled from its tile-marginal + argmax tile."""
    return factorized_tile_sharp_decode_batch(log_probs, mask, tile_tau=0.0, card_mode="sample")


def factorized_tile_sharp_tau02(
    log_probs: torch.Tensor, mask: torch.Tensor, vector: torch.Tensor
) -> torch.Tensor:
    """Plugin: Bernoulli(P(play)) + card sampled from its tile-marginal + tile temp 0.2."""
    return factorized_tile_sharp_decode_batch(log_probs, mask, tile_tau=0.2, card_mode="sample")


def factorized_tile_sharp_tau035(
    log_probs: torch.Tensor, mask: torch.Tensor, vector: torch.Tensor
) -> torch.Tensor:
    """Plugin: Bernoulli(P(play)) + card sampled from its tile-marginal + tile temp 0.35."""
    return factorized_tile_sharp_decode_batch(log_probs, mask, tile_tau=0.35, card_mode="sample")
