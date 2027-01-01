"""Task 6: Validate the honest gate (v80 + red start_elixir +1) on best_league2 & stageC4.

Read-only on all existing checkpoints. No training, no edits to existing files.

Usage:
    .venv/bin/python -m hog26.diag_gate_validation --workers 6
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from hog26.diag_red_handicap import LOSS_DRIVER_ARCHS, _run_game, _wilson90
from hog26.eval_league4 import build_suite
from hog26.league4_sim import DEFAULT_CLIENT

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "artifacts" / "diag_transfer_l4" / "gate_validation.json"
TASK5_JSON = ROOT / "artifacts" / "diag_transfer_l4" / "red_handicap.json"

BEST_L2_CKPT = str(ROOT / "artifacts" / "Everlight_stageB_curriculum" / "best_league2.pt")
STAGE_C4_CKPT = str(ROOT / "artifacts" / "Everlight_stageC4_tight" / "upd_012.pt")

LIVE_WR = {"stageC3": 0.486, "best_league2": 0.475, "stageC4": None}
LIVE_LOSS_DRIVER_WR = {
    "Goblin Drill": 0.0,
    "Graveyard": 0.0,
    "Log Bait": 0.0,
    "Sparky": 0.286,
    "Giant Beatdown": 0.0,
}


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


def _load_stage_c3_from_task5() -> dict[str, Any]:
    t5 = json.loads(TASK5_JSON.read_text(encoding="utf-8"))
    for row in t5.get("calibrated_runs", []):
        if row.get("handicap_type") == "start_elixir" and row.get("level") == "+1":
            return {
                "checkpoint": "stageC3",
                "n_games": int(row["n_games"]),
                "wins": int(row["wins"]),
                "losses": int(row["losses"]),
                "wr": float(row["wr"]),
                "ci90": list(row["ci90"]),
                "live_wr": LIVE_WR["stageC3"],
                "abs_err_pp": float(row["abs_err_vs_live_pp"]),
                "avg_el": float(row["avg_el_blue"]),
                "net_dmg": float(row["net_dmg_blue"]),
                "ot_count": int(row["ot_count"]),
                "loss_driver_wr_vector": dict(row["loss_driver_wr_vector"]),
            }
    raise RuntimeError("Could not find cal64::start_elixir::+1 in red_handicap.json")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-base", type=int, default=12000)
    ap.add_argument("--decision-ms", type=int, default=500)
    ap.add_argument("--client", default=DEFAULT_CLIENT)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    stage_c3 = _load_stage_c3_from_task5()

    suite64 = build_suite(seed_base=int(args.seed_base), decision_ms=int(args.decision_ms)) + build_suite(
        seed_base=int(args.seed_base) + 1000, decision_ms=int(args.decision_ms)
    )
    tasks: list[dict[str, Any]] = []
    for label, ckpt in (("best_league2", BEST_L2_CKPT), ("stageC4", STAGE_C4_CKPT)):
        for spec in suite64:
            tasks.append({
                "tag": label,
                "champ_ckpt": ckpt,
                "seat": int(spec["seat"]),
                "opp_bias": float(spec["opp_bias"]),
                "deck": str(spec["deck"]),
                "seed": int(spec["seed"]),
                "decision_ms": int(args.decision_ms),
                "client": args.client,
                "h_type": "start_elixir",
                "h_val": 1.0,  # blue=6000, red=7000
            })

    print(f"=== TASK 6: Running {len(tasks)} games vs honest gate (v80 + red start_elixir +1, {args.workers} workers) ===", flush=True)
    by_tag: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        for i, r in enumerate(ex.map(_run_game, tasks), 1):
            by_tag[r["tag"]].append(r)
            if i % 16 == 0 or i == len(tasks):
                print(f"  progress {i}/{len(tasks)} ({time.monotonic() - t0:.1f}s)", flush=True)

    best_l2 = _summarize("best_league2", by_tag["best_league2"])
    stage_c4 = _summarize("stageC4", by_tag["stageC4"])

    three_way = [stage_c3, best_l2, stage_c4]
    sorted_names = [x["checkpoint"] for x in sorted(three_way, key=lambda x: (-x["wr"], -x["net_dmg"]))]
    ranking_match = (sorted_names == ["stageC3", "best_league2", "stageC4"])

    l2_cal_pass = bool(best_l2["abs_err_pp"] is not None and best_l2["abs_err_pp"] <= 5.0)
    c4_sep_pass = bool(stage_c4["wr"] <= 0.45)
    gate_pass = bool(l2_cal_pass and c4_sep_pass and ranking_match)

    per_arch_l2: dict[str, dict[str, Any]] = {}
    for arch, live_v in LIVE_LOSS_DRIVER_WR.items():
        sim_v = best_l2["loss_driver_wr_vector"].get(arch)
        if sim_v is None:
            per_arch_l2[arch] = {"sim_wr": None, "live_wr": live_v, "gap_pp": None, "flag_gt_20pp": False, "note": "not in 16 boss decks"}
        else:
            gap_pp = round((sim_v - live_v) * 100.0, 2)
            per_arch_l2[arch] = {"sim_wr": sim_v, "live_wr": live_v, "gap_pp": gap_pp, "flag_gt_20pp": abs(gap_pp) > 20.0}

    report = {
        "gate_spec": {
            "red_ckpt": "refs/FirstLight_CR_yes_delay/checkpoints/Everlight/v15-general-il100-kl5e-2-v80.pt",
            "handicap_knob": "MatchSetup.elixir_milli (blue=6000, red=7000; Task 5 confirmed name)",
            "seed_base": int(args.seed_base),
            "decision_ms": int(args.decision_ms),
            "shuffle": "ShuffleMode.NONE",
            "n_games_per_checkpoint": 64,
        },
        "stageC3": stage_c3,
        "best_league2": best_l2,
        "stageC4": stage_c4,
        "ranking": {
            "sim_order": sorted_names,
            "expected_live_order": ["stageC3", "best_league2", "stageC4"],
            "live_ranking_match": ranking_match,
        },
        "calibration": {
            "best_league2_abs_err_pp": best_l2["abs_err_pp"],
            "best_league2_within_5pp": l2_cal_pass,
            "stageC4_wr": stage_c4["wr"],
            "stageC4_le_45pct": c4_sep_pass,
            "gate_validation": "pass" if gate_pass else "fail",
        },
        "per_archetype_best_league2": per_arch_l2,
        "verdicts": {
            "best_league2_at_honest_gate_wr": f"{best_l2['wr']*100:.1f}% ({best_l2['wins']}W-{best_l2['losses']}L, abs_err={best_l2['abs_err_pp']:.2f} pp vs live 47.5%)",
            "stageC4_at_honest_gate_wr": f"{stage_c4['wr']*100:.1f}% ({stage_c4['wins']}W-{stage_c4['losses']}L vs <=45% gate)",
            "ranking_consistent_with_live": ranking_match,
            "gate_validation": "pass" if gate_pass else "fail",
            "recommended_next": "stageF_train_against_honest_gate" if gate_pass else "investigate_gate_dependence",
        },
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path} in {time.monotonic() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
