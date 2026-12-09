"""Throughput: random-vs-random RoyaleSim battles per second, 1 vs N worker processes.

Each worker builds one env and plays battles back-to-back for --seconds. The
reported rate excludes process startup; wall time is printed separately.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

from royalegym import make_env, play_battle


def _worker(args: tuple[float, int]) -> tuple[int, int]:
    seconds, seed0 = args
    env = make_env()
    n = ticks = 0
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        battle = play_battle(env, blue="random", red="random", seed=seed0 + n)
        n += 1
        ticks += int(battle.ticks)
    try:
        env.close()
    except Exception:
        pass
    return n, ticks


def run(workers: int, seconds: float) -> dict:
    jobs = [(seconds, 100_000 * (i + 1)) for i in range(workers)]
    t0 = time.monotonic()
    if workers == 1:
        results = [_worker(jobs[0])]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers) as pool:
            results = pool.map(_worker, jobs)
    wall = time.monotonic() - t0
    battles = sum(r[0] for r in results)
    ticks = sum(r[1] for r in results)
    return {
        "workers": workers,
        "seconds": seconds,
        "battles": battles,
        "battles_per_s": battles / seconds,
        "ticks_per_s": ticks / seconds,
        "wall_s": wall,
        "per_worker": [r[0] for r in results],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    print(f"cpu_count={os.cpu_count()}  seconds={a.seconds}")
    rows = []
    for w in a.workers:
        r = run(w, a.seconds)
        rows.append(r)
        print(
            f"workers={w:2d}  battles={r['battles']:4d}  "
            f"battles/s={r['battles_per_s']:7.2f}  ticks/s={r['ticks_per_s']:10.0f}  "
            f"wall={r['wall_s']:5.1f}s  per_worker={r['per_worker']}"
        )
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps({"cpu_count": os.cpu_count(), "results": rows}, indent=2))


if __name__ == "__main__":
    main()
