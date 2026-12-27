"""Phase 2B paired synchronization validation (Arm A stock vs Arm B synced).

Fixed design (see PHASE2B_SYNC_VALIDATION_REPORT.md):
- Checkpoint r3 best_blue.pt, gate_bias 0.50, deterministic, anti-leak 40,
  bridge-defense 0 — identical across arms; only the bridge class differs.
- Decks: l4_pekka_bridge, l4_goblin_drill, l4_gy_huts_poison, l4_hog_eq_tesla.
- Per deck: seeds {9100+100i, 9101+100i} × seats {0, 1} = 4 cells/deck,
  16 cells/arm, 32 games.  Same (deck, seed, seat) in both arms = paired.
- Plus 2 reproducibility repeats of the first stock cell.

Run: .venv/bin/python -m hog26.phase2b_paired_eval --out <results.json>
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from hog26.eval_league4_safe import DEFAULT_CKPT, run_one, wilson

DECKS = ["l4_pekka_bridge", "l4_goblin_drill", "l4_gy_huts_poison", "l4_hog_eq_tesla"]
SEED_BASE = 9100


def build_cells() -> list[dict[str, Any]]:
    cells = []
    for i, deck in enumerate(DECKS):
        for seed in (SEED_BASE + 100 * i, SEED_BASE + 100 * i + 1):
            for seat in (0, 1):
                cells.append({"deck": deck, "seat": seat,
                              "opp_bias": 0.50 if seat == 0 else 0.80,
                              "seed": seed, "decision_ms": 500})
    return cells


def _task(payload: dict[str, Any]) -> dict[str, Any]:
    cell, arm = payload["cell"], payload["arm"]
    row = run_one(
        ckpt=DEFAULT_CKPT, gate_bias=0.50, sample=False, spec=cell,
        synced=(arm == "synced"),
    )
    row["arm"] = arm
    row["cell_id"] = f"{cell['deck']}|seed={cell['seed']}|seat={cell['seat']}"
    return row


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def agg(rs: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rs)
        w = sum(int(r["win"]) for r in rs)
        cards: Counter = Counter()
        for r in rs:
            cards.update(r.get("card_counts") or {})
        return {
            "n": n, "wins": w,
            "wr_pct": round(100.0 * w / max(1, n), 1),
            "ci95": list(wilson(w, n)),
            "crowns_diff_per_g": round(sum(int(r["crowns_ours"]) - int(r["crowns_opp"]) for r in rs) / max(1, n), 2),
            "dmg_dealt_per_g": round(sum(int(r["dmg_dealt"]) for r in rs) / max(1, n), 0),
            "dmg_received_per_g": round(sum(int(r["dmg_received"]) for r in rs) / max(1, n), 0),
            "avg_el": round(sum(float(r["avg_el"]) for r in rs) / max(1, n), 3),
            "pct_lt3_mean": round(sum(float(r["pct_lt3"]) for r in rs) / max(1, n), 2),
            "act_rate": round(sum(int(r["acts"]) for r in rs) / max(1, sum(int(r["decisions"]) for r in rs)), 4),
            "lt3_act_rate": round(sum(int(r["lt3_acts"]) for r in rs) / max(1, sum(int(r["lt3_decisions"]) for r in rs)), 4),
            "cards_per_g": {k: round(v / max(1, n), 2) for k, v in sorted(cards.items())},
            "mean_step_ms": round(sum(float(r["mean_step_ms"]) for r in rs) / max(1, n), 2),
            "max_step_ms": max((float(r["max_step_ms"]) for r in rs), default=None),
        }

    out: dict[str, Any] = {"arms": {}, "paired": {}}
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if not str(r.get("arm", "")).startswith("stock_repeat"):
            by_arm[str(r["arm"])].append(r)
    for arm, rs in sorted(by_arm.items()):
        out["arms"][arm] = agg(rs)
        by_deck: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rs:
            by_deck[str(r["deck"])].append(r)
        out["arms"][arm]["by_deck"] = {d: agg(v) for d, v in sorted(by_deck.items())}

    a = {r["cell_id"]: r for r in by_arm.get("stock", [])}
    b = {r["cell_id"]: r for r in by_arm.get("synced", [])}
    shared = sorted(set(a) & set(b))
    discord_b_wins = [c for c in shared if b[c]["win"] == 1 and a[c]["win"] == 0]
    discord_a_wins = [c for c in shared if a[c]["win"] == 1 and b[c]["win"] == 0]
    both_win = [c for c in shared if a[c]["win"] == 1 and b[c]["win"] == 1]
    both_lose = [c for c in shared if a[c]["win"] == 0 and b[c]["win"] == 0]
    n = max(1, len(shared))
    diff = (len(discord_b_wins) - len(discord_a_wins)) / n
    se = math.sqrt(len(discord_b_wins) + len(discord_a_wins)) / n if shared else 0.0
    out["paired"] = {
        "n_pairs": len(shared),
        "both_win": both_win, "both_lose": both_lose,
        "synced_only_wins": discord_b_wins, "stock_only_wins": discord_a_wins,
        "win_diff_synced_minus_stock_pp": round(100.0 * diff, 1),
        "win_diff_se_pp": round(100.0 * se, 1),
        "win_diff_approx95_pp": [round(100.0 * (diff - 1.96 * se), 1), round(100.0 * (diff + 1.96 * se), 1)],
    }

    sync_keys = [
        "acts", "sync_gate_wait", "sync_gate_act", "anti_leak_forced",
        "bridge_defense_forced", "plays", "elixir_sanity_dropped",
        "building_tile_nudged", "building_blocked_dropped",
        "queued_elixir_dropped", "sync_queued_planned",
        "commit_forced", "commit_wait", "commit_slot", "commit_slot_cell",
        "commit_slot_fallback", "commit_failed", "commit_refused",
        "refusal_commit_missed", "refused_rollback", "act_failures",
        "episodes_started", "hand_substituted",
    ]
    out["sync_counters"] = {}
    for arm, rs in sorted(by_arm.items()):
        tot: Counter = Counter()
        for r in rs:
            tot.update(r.get("bridge_stats") or {})
        out["sync_counters"][arm] = {k: int(tot.get(k, 0)) for k in sync_keys}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="phase2b_paired_eval")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    cells = build_cells()
    tasks = [{"cell": c, "arm": arm} for arm in ("stock", "synced") for c in cells]
    # Reproducibility: repeat the first stock cell twice more.
    tasks += [{"cell": cells[0], "arm": "stock_repeat1"}, {"cell": cells[0], "arm": "stock_repeat2"}]
    rows: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, row in enumerate(ex.map(_task, tasks), 1):
            rows.append(row)
            print(f"[{i}/{len(tasks)}] {row['arm']} {row['cell_id']} win={row['win']} "
                  f"ticks={row['ticks']} plays={row['plays']}", flush=True)
    payload = {
        "design": {"checkpoint": DEFAULT_CKPT, "gate_bias": 0.50, "sample": False,
                   "anti_leak_ticks": 40, "bridge_defense_ticks": 0,
                   "decks": DECKS, "seed_base": SEED_BASE,
                   "n_cells_per_arm": len(cells)},
        "summary": summarize(rows),
        "rows": sorted(rows, key=lambda r: (str(r["arm"]), str(r["cell_id"]))),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2))
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
