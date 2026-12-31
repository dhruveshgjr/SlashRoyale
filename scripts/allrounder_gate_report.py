"""Gate report for all-rounder ability-enabled evaluation runs.

Reads `rows.jsonl` outputs from `hog26.live_pool_eval` for baseline (r3) and candidate
on the representative and holdout pools (same seeds/opponents/abilities settings),
then computes paired wins/losses, exact McNemar, Wilson90, per-archetype and behavior
diagnostics, and writes JSON + Markdown. Read-only analysis; no training/live play.

Usage:
  .venv/bin/python scripts/allrounder_gate_report.py \
      --base-rep artifacts/path_a/allrounder/eval_r3_rep \
      --cand-rep artifacts/path_a/allrounder/eval_cand_rep \
      --base-hold artifacts/path_a/allrounder/eval_r3_hold \
      --cand-hold artifacts/path_a/allrounder/eval_cand_hold \
      --out artifacts/path_a/allrounder/gate_report
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

Z90 = 1.6448536269514722
GATE_WR_PCT = 60.0


def wilson90(wins: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = wins / n
    z = Z90
    den = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return [round(100.0 * max(0.0, centre - half), 2), round(100.0 * min(1.0, centre + half), 2)]


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value (binomial on discordant pairs, p=0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def load_rows(eval_dir: Path) -> dict[int, dict[str, Any]]:
    rows_path = eval_dir / "rows.jsonl"
    out: dict[int, dict[str, Any]] = {}
    for line in rows_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("error") is None and r.get("win") is not None:
            out[int(r["seed"])] = r
    return out


def _agg(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    w = sum(int(r["win"]) for r in rows)
    ot = [r for r in rows if r.get("overtime")]
    ot_w = sum(int(r["win"]) for r in ot)
    reached = sum(
        1 for r in rows if r.get("min_opp_tower_hp") is not None and int(r["min_opp_tower_hp"]) < 1000
    )
    ability_fields = {
        k: sum(int(r.get(k, 0) or 0) for r in rows)
        for k in (
            "me_ability_emits",
            "opp_ability_emits",
            "me_ability_presses",
            "opp_ability_presses",
            "agent_ability_emits",
            "opponent_ability_emits",
        )
        if any(k in r for r in rows)
    }
    return {
        "n": n,
        "wins": w,
        "wr_pct": round(100.0 * w / n, 2) if n else 0.0,
        "wilson90": wilson90(w, n),
        "overtime_n": len(ot),
        "overtime_share_pct": round(100.0 * len(ot) / n, 1) if n else 0.0,
        "overtime_wins": ot_w,
        "overtime_wr_pct": round(100.0 * ot_w / len(ot), 1) if ot else 0.0,
        "reached_1000": reached,
        "reached_pct": round(100.0 * reached / n, 1) if n else 0.0,
        "ability_totals": ability_fields,
    }


def compare_pool(base_rows: Mapping[int, Mapping[str, Any]], cand_rows: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    seeds = sorted(set(base_rows) & set(cand_rows))
    base = [base_rows[s] for s in seeds]
    cand = [cand_rows[s] for s in seeds]
    b = sum(1 for s in seeds if int(cand_rows[s]["win"]) and not int(base_rows[s]["win"]))
    c = sum(1 for s in seeds if int(base_rows[s]["win"]) and not int(cand_rows[s]["win"]))
    bw = sum(int(r["win"]) for r in base)
    cw = sum(int(r["win"]) for r in cand)
    p = mcnemar_exact(b, c)
    seat = {}
    for st in (0, 1):
        ss = [s for s in seeds if int(base_rows[s].get("seat", -1)) == st]
        seat[str(st)] = {
            "n": len(ss),
            "base_wr_pct": round(100.0 * sum(int(base_rows[s]["win"]) for s in ss) / max(1, len(ss)), 2),
            "cand_wr_pct": round(100.0 * sum(int(cand_rows[s]["win"]) for s in ss) / max(1, len(ss)), 2),
        }
    by_arch: dict[str, dict[str, Any]] = {}
    arch_keys = sorted({str(r.get("opp_archetype", "?")) for r in base + cand})
    for arch in arch_keys:
        ss = [s for s in seeds if str(base_rows[s].get("opp_archetype", "?")) == arch]
        if not ss:
            continue
        bw_a = sum(int(base_rows[s]["win"]) for s in ss)
        cw_a = sum(int(cand_rows[s]["win"]) for s in ss)
        by_arch[arch] = {
            "n": len(ss),
            "base_wins": bw_a,
            "cand_wins": cw_a,
            "base_wr_pct": round(100.0 * bw_a / len(ss), 2),
            "cand_wr_pct": round(100.0 * cw_a / len(ss), 2),
            "delta_pp": round(100.0 * (cw_a - bw_a) / len(ss), 2),
        }
    regressions = {
        a: v["delta_pp"]
        for a, v in by_arch.items()
        if v["n"] >= 10 and v["delta_pp"] <= -10.0
    }
    return {
        "n_paired": len(seeds),
        "base": _agg(base),
        "cand": _agg(cand),
        "delta_pp": round(100.0 * (cw - bw) / max(1, len(seeds)), 2),
        "discordant": {"b_cand_only": b, "c_base_only": c},
        "mcnemar_p_two": round(p, 6),
        "by_seat": seat,
        "by_archetype": by_arch,
        "arch_regressions_le_-10pp_n>=10": regressions,
        "cand_wr_ge_60": bool(len(seeds) and (100.0 * cw / len(seeds)) >= GATE_WR_PCT),
        "cand_ge_base": bool(cw >= bw),
        "no_arch_collapse": not regressions,
    }


def render_md(result: Mapping[str, Any], base_ckpt: str, cand_ckpt: str) -> str:
    L: list[str] = []
    L.append("# All-rounder evaluation gate report")
    L.append("")
    L.append(f"- baseline: `{base_ckpt}`")
    L.append(f"- candidate: `{cand_ckpt}`")
    L.append(f"- pre-registered win-rate gate: candidate >= **{GATE_WR_PCT:.0f}%** on BOTH representative and holdout pools")
    L.append("")
    for pool_name in ("representative", "holdout"):
        p = result.get(pool_name)
        if not p:
            continue
        b, c = p["base"], p["cand"]
        L.append(f"## {pool_name} (n_paired={p['n_paired']})")
        L.append("")
        L.append(f"| | wins/n | WR% | Wilson90 | OT share | OT WR | reached<1000 |")
        L.append("|---|---:|---:|---|---:|---:|---:|")
        L.append(
            f"| base r3 | {b['wins']}/{b['n']} | {b['wr_pct']:.2f} | {b['wilson90']} | "
            f"{b['overtime_share_pct']:.1f}% | {b['overtime_wr_pct']:.1f}% | {b['reached_pct']:.1f}% |"
        )
        L.append(
            f"| candidate | {c['wins']}/{c['n']} | {c['wr_pct']:.2f} | {c['wilson90']} | "
            f"{c['overtime_share_pct']:.1f}% | {c['overtime_wr_pct']:.1f}% | {c['reached_pct']:.1f}% |"
        )
        L.append("")
        L.append(
            f"- delta: **{p['delta_pp']:+.2f} pp**; discordant b={p['discordant']['b_cand_only']} c={p['discordant']['c_base_only']}; "
            f"exact McNemar p_two={p['mcnemar_p_two']:.4f}"
        )
        L.append(f"- candidate >=60%: **{p['cand_wr_ge_60']}**; >=base: **{p['cand_ge_base']}**; no n>=10 arch regression <=-10pp: **{p['no_arch_collapse']}**")
        if b.get("ability_totals") or c.get("ability_totals"):
            L.append(f"- ability totals base={b.get('ability_totals')} cand={c.get('ability_totals')}")
        L.append("")
        L.append("| Archetype | n | base W/n | cand W/n | delta pp |")
        L.append("|---|---:|---:|---:|---:|")
        for a, v in p["by_archetype"].items():
            L.append(f"| {a} | {v['n']} | {v['base_wins']}/{v['n']} ({v['base_wr_pct']:.1f}%) | {v['cand_wins']}/{v['n']} ({v['cand_wr_pct']:.1f}%) | {v['delta_pp']:+.1f} |")
        L.append("")
    L.append("## Gate verdict")
    L.append("")
    L.append(f"- **PASS: {result.get('gate_pass')}**")
    L.append(f"- reasons: {result.get('gate_reasons')}")
    L.append("")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-rep", required=True)
    ap.add_argument("--cand-rep", required=True)
    ap.add_argument("--base-hold", required=True)
    ap.add_argument("--cand-hold", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-label", default="r3")
    ap.add_argument("--cand-label", default="candidate")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = compare_pool(load_rows(Path(args.base_rep)), load_rows(Path(args.cand_rep)))
    hold = compare_pool(load_rows(Path(args.base_hold)), load_rows(Path(args.cand_hold)))
    reasons: list[str] = []
    if not rep.get("cand_wr_ge_60"):
        reasons.append(f"representative WR {rep['cand']['wr_pct']:.2f}% < 60%")
    if not hold.get("cand_wr_ge_60"):
        reasons.append(f"holdout WR {hold['cand']['wr_pct']:.2f}% < 60%")
    if not rep.get("cand_ge_base"):
        reasons.append("representative WR below base")
    if not hold.get("cand_ge_base"):
        reasons.append("holdout WR below base")
    if not rep.get("no_arch_collapse"):
        reasons.append(f"representative arch collapse: {rep['arch_regressions_le_-10pp_n>=10']}")
    if not hold.get("no_arch_collapse"):
        reasons.append(f"holdout arch collapse: {hold['arch_regressions_le_-10pp_n>=10']}")
    gate_pass = not reasons
    result = {
        "base_label": args.base_label,
        "cand_label": args.cand_label,
        "gate_rule": "cand WR >= 60% on representative AND holdout, >= base on both, no n>=10 archetype regression <= -10pp",
        "representative": rep,
        "holdout": hold,
        "gate_pass": gate_pass,
        "gate_reasons": reasons,
    }
    (out_dir / "gate_report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out_dir / "gate_report.md").write_text(
        render_md(result, args.base_label, args.cand_label), encoding="utf-8"
    )
    print(f"gate_pass={gate_pass} reasons={reasons}")
    print(f"rep: base={rep['base']['wr_pct']}% cand={rep['cand']['wr_pct']}% delta={rep['delta_pp']:+.2f} p={rep['mcnemar_p_two']}")
    print(f"hold: base={hold['base']['wr_pct']}% cand={hold['cand']['wr_pct']}% delta={hold['delta_pp']:+.2f} p={hold['mcnemar_p_two']}")
    print(f"wrote {out_dir/'gate_report.json'} and gate_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
