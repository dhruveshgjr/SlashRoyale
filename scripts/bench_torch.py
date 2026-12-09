"""Tiny learner step timing: ~5M-parameter MLP, CPU vs MPS (forward + backward)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, width: int = 1536, out: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def bench(device: str, batch: int, iters: int, warmup: int) -> dict:
    torch.manual_seed(0)
    model = MLP().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randn(batch, 1536, device=device)
    y = torch.randn(batch, 64, device=device)
    loss_fn = nn.MSELoss()

    def sync() -> None:
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()

    for _ in range(warmup):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
    sync()

    t0 = time.perf_counter()
    for _ in range(iters):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
    sync()
    elapsed = time.perf_counter() - t0
    n_params = sum(p.numel() for p in model.parameters())
    return {
        "device": device,
        "params_m": n_params / 1e6,
        "batch": batch,
        "iters": iters,
        "ms_per_step": 1000.0 * elapsed / iters,
        "steps_per_s": iters / elapsed,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    print(f"torch={torch.__version__} threads={torch.get_num_threads()} "
          f"mps={torch.backends.mps.is_available()}")
    rows = []
    for dev in ("cpu", "mps"):
        if dev == "mps" and not torch.backends.mps.is_available():
            print("mps unavailable, skipping")
            continue
        try:
            r = bench(dev, batch=256, iters=20, warmup=5)
            rows.append(r)
            print(
                f"{r['device']:>3}: params={r['params_m']:.2f}M batch={r['batch']} "
                f"{r['ms_per_step']:.2f} ms/step  {r['steps_per_s']:.1f} steps/s"
            )
        except Exception as exc:  # noqa: BLE001 - report, don't hide
            print(f"{dev}: FAIL {type(exc).__name__}: {exc}")
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps({"torch": torch.__version__, "threads": torch.get_num_threads(),
                                      "mps_available": torch.backends.mps.is_available(),
                                      "results": rows}, indent=2))


if __name__ == "__main__":
    main()
