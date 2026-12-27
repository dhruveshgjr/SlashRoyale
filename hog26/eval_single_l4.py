"""Fast single-arm League-4 held-out evaluator (mirrors stageC3_vs_bestL2_eval.json)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
from pathlib import Path

from hog26.eval_league4 import build_suite, run_one, summarize_arm
from hog26.league4_sim import DEFAULT_CLIENT


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="Pairs of label=path")
    ap.add_argument("--seed-base", type=int, default=12000)
    ap.add_argument("--decision-ms", type=int, default=500)
    ap.add_argument("--gate-bias", type=float, default=0.50)
    ap.add_argument("--client", default=DEFAULT_CLIENT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    suite = build_suite(seed_base=int(args.seed_base), decision_ms=int(args.decision_ms))
    all_summaries = {}
    all_rows = []
    t_all = time.monotonic()

    for item in args.ckpts:
        label, ckpt = item.split("=", 1)
        tasks = [(label, ckpt, float(args.gate_bias), None, spec, args.client) for spec in suite]
        print(f"=== EVAL {label} ({len(tasks)} games, seed_base={args.seed_base}, {args.decision_ms}ms) ===", flush=True)
        t0 = time.monotonic()
        rows = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
            for i, r in enumerate(ex.map(run_one, tasks), 1):
                rows.append(r)
                if i % 8 == 0 or i == len(tasks):
                    print(f"  progress {i}/{len(tasks)} ({time.monotonic() - t0:.1f}s) last={r['deck']} w={r['win']} t={r['ticks']}", flush=True)
        s = summarize_arm(label, rows)
        all_summaries[label] = s
        all_rows.extend(rows)
        print(
            f"  {label:20s}: {s['wins']:2d}W-{s['games']-s['wins']:2d}L = {s['wr_pct']:5.1f}% "
            f"CI{s['ci95']}  reg={s['reg_wr_pct']}%({s['reg_n']})  ot={s['ot_wr_pct']}%({s['ot_n']})  "
            f"avgEl={s['avg_el']}  otEl={s['ot_avg_el']}  <3el={s['pct_lt_3el']}%  net={s['net_dmg_per_g']:+.0f}",
            flush=True,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"seed_base": args.seed_base, "summaries": all_summaries, "rows": all_rows}, indent=2) + "\n")
    print(f"\nSaved {out_path} in {time.monotonic() - t_all:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
