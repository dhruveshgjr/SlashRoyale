"""Task 9: Validate red_seat_epoch_001.pt as a ranking gate on best_league2 & stageC4.

Read-only on all existing checkpoints. No training, no edits to existing files.

Usage:
    .venv/bin/python -m hog26.validate_red_seat_001 --workers 6
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from hog26.diag_red_handicap import LOSS_DRIVER_ARCHS, _wilson90
from hog26.eval_league4 import build_suite
from hog26.league4_sim import DEFAULT_CLIENT
from hog26.train_red_seat_bc import LIVE_LOSS_DRIVERS, _eval_pair_game

ROOT = Path(__file__).resolve().parent.parent
RED_SEAT_001 = str(ROOT / "artifacts" / "Everlight_red_seat_bc" / "red_seat_epoch_001.pt")
BEST_L2_CKPT = str(ROOT / "artifacts" / "Everlight_stageB_curriculum" / "best_league2.pt")
STAGE_C4_CKPT = str(ROOT / "artifacts" / "Everlight_stageC4_tight" / "upd_012.pt")
TASK8_JSON = ROOT / "artifacts" / "red_seat_bc" / "train_and_eval.json"
DEFAULT_OUT = ROOT / "artifacts" / "red_seat_bc" / "validation.json"

LIVE_WR = {"stageC3": 0.486, "best_league2": 0.475, "stageC4": None}


def _summarize(name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    w = sum(r["win"] for r in rows)
    wr = w / max(1, n)
    by_a: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_a[r["archetype"]].append(r)
    loss_vec = {
        a: round(sum(x["win"] for x in by_a[a]) / max(1, len(by_a[a])), 4)
        for a in LOSS_DRIVER_ARCHS if a in by_a
    }
    live_wr = LIVE_WR.get(name)
    return {
        "checkpoint": name,
        "n_games": n,
        "wins": w,
        "losses": n - w,
        "wr": round(wr, 4),
        "ci90": list(_wilson90(w, n)),
        "live_wr": live_wr,
        "abs_err_pp": round(abs(wr - live_wr) * 100.0, 2) if live_wr is not None else None,
        "avg_el": round(sum(r["avg_el"] for r in rows) / max(1, n), 3),
        "net_dmg": round(sum(r["net_dmg"] for r in rows) / max(1, n), 1),
        "ot_count": sum(1 for r in rows if r["real_ot"]),
        "loss_driver_wr_vector": loss_vec,
    }


def _load_stage_c3_epoch001() -> dict[str, Any]:
    t8 = json.loads(TASK8_JSON.read_text(encoding="utf-8"))
    for ev in t8.get("evals", []):
        if ev.get("epoch") == "red_seat_epoch_001.pt":
            wr = float(ev["wr_stageC3"])
            return {
                "checkpoint": "stageC3",
                "n_games": int(ev["n_games"]),
                "wins": int(ev["wins"]),
                "losses": int(ev["losses"]),
                "wr": wr,
                "ci90": list(ev["ci90"]),
                "live_wr": LIVE_WR["stageC3"],
                "abs_err_pp": round(abs(wr - LIVE_WR["stageC3"]) * 100.0, 2),
                "avg_el": float(ev["avg_el_stageC3"]),
                "net_dmg": float(ev["net_dmg_stageC3"]),
                "ot_count": int(ev["ot_count"]),
                "loss_driver_wr_vector": dict(ev["loss_driver_wr_vector"]),
            }
    raise RuntimeError("red_seat_epoch_001.pt eval not found in train_and_eval.json")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-base", type=int, default=12000)
    ap.add_argument("--decision-ms", type=int, default=500)
    ap.add_argument("--client", default=DEFAULT_CLIENT)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    stage_c3 = _load_stage_c3_epoch001()
    suite = build_suite(seed_base=int(args.seed_base), decision_ms=int(args.decision_ms))

    results: dict[str, dict[str, Any]] = {}
    for label, ckpt in (("best_league2", BEST_L2_CKPT), ("stageC4", STAGE_C4_CKPT)):
        print(f"[validate_001] {label} vs red_seat_epoch_001.pt ({len(suite)} games, {args.workers} workers)...", flush=True)
        tasks = [
            {
                "champ_ckpt": ckpt,
                "red_ckpt": RED_SEAT_001,
                "seat": int(s["seat"]),
                "opp_bias": float(s["opp_bias"]),
                "deck": str(s["deck"]),
                "seed": int(s["seed"]),
                "decision_ms": int(args.decision_ms),
                "client": args.client,
            }
            for s in suite
        ]
        t_ev = time.monotonic()
        rows: list[dict[str, Any]] = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
            for i, r in enumerate(ex.map(_eval_pair_game, tasks), 1):
                rows.append(r)
                if i % 8 == 0 or i == len(tasks):
                    print(f"  {label} progress {i}/{len(tasks)} ({time.monotonic() - t_ev:.1f}s)", flush=True)
        results[label] = _summarize(label, rows)

    best_l2 = results["best_league2"]
    stage_c4 = results["stageC4"]

    # Criteria (a), (b), (c)
    crit_a = bool(best_l2["abs_err_pp"] is not None and best_l2["abs_err_pp"] <= 5.0)
    crit_b = bool(stage_c4["wr"] <= 0.42)
    top_close = abs(stage_c3["wr"] - best_l2["wr"]) <= 0.05
    c4_last = (stage_c4["wr"] < stage_c3["wr"]) and (stage_c4["wr"] < best_l2["wr"])
    crit_c = bool(c4_last and (stage_c3["wr"] >= best_l2["wr"] or top_close))
    gate_validated = bool(crit_a and crit_b and crit_c)

    # Archetype comparison vs stageC3 and live
    per_arch: dict[str, Any] = {}
    for arch in LOSS_DRIVER_ARCHS:
        if arch not in stage_c3["loss_driver_wr_vector"]:
            continue
        c3_v = stage_c3["loss_driver_wr_vector"][arch]
        l2_v = best_l2["loss_driver_wr_vector"].get(arch)
        c4_v = stage_c4["loss_driver_wr_vector"].get(arch)
        live_v = LIVE_LOSS_DRIVERS.get(arch)
        per_arch[arch] = {
            "live_wr": live_v,
            "stageC3_wr": c3_v,
            "best_league2_wr": l2_v,
            "best_league2_vs_stageC3": ("beats" if (l2_v is not None and l2_v > c3_v) else ("ties" if l2_v == c3_v else "loses")),
            "stageC4_wr": c4_v,
            "stageC4_vs_stageC3": ("beats" if (c4_v is not None and c4_v > c3_v) else ("ties" if c4_v == c3_v else "loses")),
        }

    gate_comp = [
        {"gate": "v80 (Task 3)", "stageC3": 0.625, "best_league2": 0.594, "stageC4": 0.469, "best_league2_abs_err_pp": 11.9},
        {"gate": "v80 + elixir+1 (Task 6)", "stageC3": 0.500, "best_league2": 0.5625, "stageC4": 0.375, "best_league2_abs_err_pp": 8.75},
        {"gate": "red_seat_epoch_001.pt (Task 9)", "stageC3": stage_c3["wr"], "best_league2": best_l2["wr"], "stageC4": stage_c4["wr"], "best_league2_abs_err_pp": best_l2["abs_err_pp"]},
    ]

    verdicts = {
        "best_league2_at_epoch001_wr": f"{best_l2['wr']*100:.1f}% ({best_l2['wins']}W-{best_l2['losses']}L, abs_err={best_l2['abs_err_pp']:.2f} pp vs live 47.5%)",
        "stageC4_at_epoch001_wr": f"{stage_c4['wr']*100:.1f}% ({stage_c4['wins']}W-{stage_c4['losses']}L vs <=42% gate)",
        "epoch001_fixes_damage_policy_overrating": bool(crit_a and 8.75 > 5.0),
        "epoch001_still_rejects_stageC4": crit_b,
        "ranking_consistent_with_live": crit_c,
        "gate_validated": gate_validated,
        "recommended_next": "stageF_train_with_epoch001_gate" if gate_validated else "fix_archetype_calibration",
    }

    report = {
        "red_seat_ckpt": RED_SEAT_001,
        "stageC3": stage_c3,
        "best_league2": best_l2,
        "stageC4": stage_c4,
        "ranking": {
            "epoch001_order": [x["checkpoint"] for x in sorted([stage_c3, best_l2, stage_c4], key=lambda x: (-x["wr"], -x["net_dmg"]))],
            "crit_a_best_l2_within_5pp": crit_a,
            "crit_b_stageC4_le_42pct": crit_b,
            "crit_c_ranking_ok": crit_c,
        },
        "epoch001_vs_v80_elixir_baselines": gate_comp,
        "per_archetype": per_arch,
        "verdicts": verdicts,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path} in {time.monotonic() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
