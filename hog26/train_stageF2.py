"""Task 12 Part B: Stage F2 — 40 more PPO updates from stageF_v80e1/upd_012.pt.

Copies artifacts/Everlight_stageF_v80e1/upd_012.pt -> artifacts/Everlight_stageF2_v80e1/init.pt
(never modifies the original). Trains 40 updates x 32 lanes against the honest gate
(v80 + MatchSetup.elixir_milli=[6000, 7000]), saving every 8 updates
(upd_008.pt ... upd_040.pt), then evaluates all 5 saved checkpoints (32 games each).

Usage:
    caffeinate -i .venv/bin/python -m hog26.train_stageF2 --workers 6 --device mps
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

from hog26.train_stageF_v80e1 import main as stagef_main

ROOT = Path(__file__).resolve().parent.parent
SRC_UPD12 = ROOT / "artifacts" / "Everlight_stageF_v80e1" / "upd_012.pt"
F2_CKPT_DIR = ROOT / "artifacts" / "Everlight_stageF2_v80e1"
F2_INIT_COPY = F2_CKPT_DIR / "init.pt"
F2_OUT_JSON = ROOT / "artifacts" / "stageF2_v80e1" / "eval.json"
STAGE_F_UPD12_WR = 0.5312


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--updates", type=int, default=40)
    ap.add_argument("--lanes", type=int, default=32)
    ap.add_argument("--save-every", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    F2_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    if not F2_INIT_COPY.exists():
        shutil.copy2(SRC_UPD12, F2_INIT_COPY)
    print(f"[stageF2] copied {SRC_UPD12} -> {F2_INIT_COPY}", flush=True)

    rc = stagef_main([
        "--seed-ckpt", str(F2_INIT_COPY),
        "--ckpt-dir", str(F2_CKPT_DIR),
        "--out-json", str(F2_OUT_JSON),
        "--updates", str(args.updates),
        "--lanes", str(args.lanes),
        "--save-every", str(args.save_every),
        "--lr-actor-max", "6.0e-6",
        "--kl-coef", "0.08",
        "--kl-floor", "0.06",
        "--workers", str(args.workers),
        "--device", str(args.device),
    ])
    if rc != 0 or not F2_OUT_JSON.exists():
        return rc or 1

    data = json.loads(F2_OUT_JSON.read_text(encoding="utf-8"))
    evals = data.get("evals") or []
    if evals:
        best = max(evals, key=lambda x: (x["wr"], -x["lt3_el_frac"]))
        best_wr = float(best["wr"])
        delta_pp = round((best_wr - STAGE_F_UPD12_WR) * 100.0, 2)
        last2 = evals[-2:] if len(evals) >= 2 else evals
        plateaued = all(float(e["wr"]) <= best_wr for e in last2) and float(last2[-1]["wr"]) < best_wr + 1e-9
        # Specifically: last 2 checkpoints (upd_032, upd_040) both show WR <= best with neither improving.
        if len(evals) >= 2:
            tail_max = max(float(e["wr"]) for e in evals[-2:])
            plateaued = bool(tail_max <= best_wr and best["checkpoint"] not in {evals[-1]["checkpoint"]})
        if best_wr >= 0.55 or (best_wr - STAGE_F_UPD12_WR) >= 0.02:
            rec = "live_validate_stageF2_best"
        elif best_wr <= STAGE_F_UPD12_WR:
            rec = "stop_stageF_recipe"
        else:
            rec = "live_validate_stageF2_best"
        data["stageF2_verdicts"] = {
            "stageF2_best_checkpoint": f"{best['checkpoint']} (WR={best_wr*100:.1f}%, CI90={best['ci90']})",
            "stageF2_vs_stageF": f"{delta_pp:+.2f} pp vs upd_012 (53.1%)",
            "stageF2_plateaued": plateaued,
            "recommendation": rec,
        }
        F2_OUT_JSON.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"[stageF2] DONE in {time.monotonic() - t0:.1f}s verdicts={data['stageF2_verdicts']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
