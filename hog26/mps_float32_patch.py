"""Clean, documented MPS float32 + StagingRing sync override for royalelearn 0.5.27.

WHY THIS EXISTS
---------------
Apple's MPS backend in torch 2.15 has two gaps in ``royalelearn`` 0.5.27:

1. **No float64 on MPS.** Three device-side reductions in ``royalelearn`` explicitly
   cast to ``torch.float64``:

  * ``royalelearn/learn/inference.py:652-653`` -- ``_StatAccumulator.policy``: the
    gap / legal-log summary of each rollout round (hit on EVERY iteration).
  * ``royalelearn/learn/ppo.py:820`` -- ``_Diagnostics._pool_term_measurements``
    (DDP only).
  * ``royalelearn/learn/ppo.py:1842-1845`` -- ``_Diagnostics.pack`` (DDP only).
  * ``royalelearn/learn/returns.py:184`` -- ``_as_float64`` asks for a device->CPU
    cast *with* dtype=float64 in one step; MPS cannot produce float64 even as a
    transfer target.  Moving to CPU first and casting there is equivalent.

2. **Async ``non_blocking=True`` copies in ``_StagingRing`` without MPS events.**
   ``royalelearn/learn/buffer.py:199-264`` (``_StagingRing``) only allocates
   synchronisation events when ``device.type == "cuda"``, assuming CPU copies on
   non-CUDA devices are synchronous. On MPS in torch 2.15, ``.to("mps",
   non_blocking=True)`` is asynchronous: when ``_StagingRing`` wraps around its 4
   slabs (during ``chunked_critic_pass`` or rollout rounds), the CPU overwrites a
   slab while MPS is still reading it, corrupting packed masks and triggering
   ``_one_action_rows_took_their_one_action`` failures. Adding ``torch.mps.Event()``
   per slot (and synchronous 1D staging in ``RolloutInference._up``) fixes the race.

WHAT THIS MODULE DOES
---------------------
At call time it monkeypatches those methods in the *running process* only. It does
NOT touch site-packages -- nothing on disk is modified and there is no silent
corruption.  Call ``apply()`` once before ``Learner.learn()``.  The host-side
``float64`` sums (returns.py, gae.py, ddp.py, metrics) are left untouched: they
run on CPU/numpy, where float64 is fully supported.
"""

from __future__ import annotations

import torch

_APPLIED = False


def _policy_float32(self, distribution, rows, choice_index=None, choice_count=None):
    """``_StatAccumulator.policy`` with device reductions kept in float32."""
    self.rows += rows
    p_noop = distribution.p_noop()
    n_legal = distribution.n_legal()
    offered = n_legal > 1
    if choice_index is None:
        choice_index = torch.nonzero(offered).view(-1)
        choice_count = int(choice_index.numel())
    assert choice_count is not None
    held = p_noop.index_select(0, choice_index)
    widths = n_legal.index_select(0, choice_index).to(held.dtype)
    gap = distribution.hold_gap().index_select(0, choice_index).to(torch.float32)
    legal_log = widths.to(torch.float32).log()
    self._pending.append(
        (
            torch.stack(
                [
                    distribution.entropy().sum(),
                    p_noop.sum(),
                    held.sum(),
                    (held * widths).sum(),
                    widths.sum(),
                ]
            ),
            torch.stack(
                [
                    gap.sum(),
                    (gap * gap).sum(),
                    legal_log.sum(),
                    (legal_log * legal_log).sum(),
                    (gap * legal_log).sum(),
                ]
            ),
            torch.stack([n_legal.sum(), offered.sum()]),
            int(choice_count),
            offered,
            choice_index,
        )
    )


def _pool_term_measurements_float32(self, group):
    """``_Diagnostics._pool_term_measurements`` with float32 device sums."""
    tensors = [
        tensor
        for term in self.extra_actor_terms
        for tensor in (getattr(term, "measurement_tensors", lambda: ())() or ())
    ]
    if not tensors:
        return
    flat = torch.cat([t.detach().reshape(-1).to(torch.float32) for t in tensors])
    summed = group.reduce_sum(flat)
    if summed is None:
        return
    sizes = [t.numel() for t in tensors]
    with torch.no_grad():
        for tensor, piece in zip(tensors, summed.split(sizes), strict=True):
            tensor.copy_(piece.view_as(tensor).to(tensor.dtype))


def _pack_float32(self, stages):
    """``_Diagnostics.pack`` with the accumulator vector kept in float32."""
    names = STAGE_KEYS if stages else ()
    parts = [
        self._chose,
        *self._sums.values(),
        *self._epoch_kl,
        *self._epoch_clip,
        *self._epoch_n,
        *(
            torch.as_tensor(self._stage_sums.get(name, 0.0), device=self.device)
            for name in names
        ),
    ]
    flat = torch.stack([part.to(device=self.device, dtype=torch.float32) for part in parts])
    counts = torch.tensor(
        [float(getattr(self, name)) for name in self._COUNTS],
        dtype=torch.float32,
        device=self.device,
    )
    self._packed_stages = bool(stages)
    return torch.cat([flat, counts])


def _as_float64_host_first(values):
    """``returns._as_float64``: move to CPU before casting to float64 (MPS-safe)."""
    import numpy as np

    if isinstance(values, np.ndarray):
        return values.astype(np.float64, copy=False)
    return values.detach().cpu().to(torch.float64).numpy()


def _install_mps_staging_sync() -> None:
    """Attach ``torch.mps.Event`` to ``_StagingRing`` and sync ``BatchedInference._up`` on MPS."""
    from royalelearn.learn.buffer import _StagingRing
    from royalelearn.learn.inference import BatchedInference

    orig_init = _StagingRing.__init__
    orig_copied = _StagingRing.copied

    def _init_with_mps_events(self, slots, rows, frames, row_bytes, device=None, *, columns=False):
        orig_init(self, slots, rows, frames, row_bytes, device, columns=columns)
        if self.device.type == "mps":
            self.events = [torch.mps.Event() for _ in range(len(self.slabs))]

    def _copied_with_mps_events(self):
        event = self.events[self._held]
        if event is not None and self.device.type == "mps":
            event.record()
            return
        orig_copied(self)

    def _up_mps_safe(self, staging, values):
        staged = staging[: values.size]
        staged.numpy()[...] = values
        out = torch.empty(values.size, dtype=staging.dtype, device=self.device)
        out.copy_(staged, non_blocking=(self.device.type == "cuda"))
        return out

    _StagingRing.__init__ = _init_with_mps_events
    _StagingRing.copied = _copied_with_mps_events
    BatchedInference._up = _up_mps_safe


def apply() -> str:
    """Apply the runtime override once; return a one-line description for logs."""
    global _APPLIED
    if _APPLIED:
        return NOTE
    from royalelearn.learn import returns as returns_mod
    from royalelearn.learn.inference import _StatAccumulator
    from royalelearn.learn.ppo import STAGE_KEYS, _Diagnostics

    globals()["STAGE_KEYS"] = STAGE_KEYS
    _StatAccumulator.policy = _policy_float32
    _Diagnostics._pool_term_measurements = _pool_term_measurements_float32
    _Diagnostics.pack = _pack_float32
    returns_mod._as_float64 = _as_float64_host_first
    _install_mps_staging_sync()
    _APPLIED = True
    return NOTE


NOTE = (
    "MPS override applied at runtime: _StatAccumulator.policy and "
    "_Diagnostics.{pack,_pool_term_measurements} kept float32; "
    "returns._as_float64 casts on host; _StagingRing uses torch.mps.Event; "
    "site-packages untouched"
)
