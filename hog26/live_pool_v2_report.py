"""Render the C1 pool_v2 evaluation report from existing rows (no sim runs).

Reads ``artifacts/live_pool_v2/eval_r3/rows.jsonl``, the S1 v1 rows,
``artifacts/live_pool_v2/DECISION_RULE.json`` and ``pool_v2.json``; writes
``eval_v2.json`` and ``report.md`` inside ``artifacts/live_pool_v2/eval_r3``.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from hog26 import live_pool as lp

REPO = Path(__file__).resolve().parent.parent
DISASTER_ARCHETYPES = frozenset({
    "Royal Hogs", "Sparky", "Elixir Golem", "Goblin Drill",
    "Graveyard", "Lava Hound",
})
LIVE_OT_GAMES = 131
LIVE_OT_WINS = 57  # 66 total wins - 9 regulation wins (loss_review_by_archetype.md §2)


def wilson(w: int, n: int) -> list[float]:
    return lp.wilson90(w, n)


def overlap(a: Sequence[float], b: Sequence[float]) -> bool:
    return not (a[1] < b[0] or b[1] < a[0])


def fmt(ci: Sequence[float]) -> str:
    return f"[{ci[0]:.1f}, {ci[1]:.1f}]"


def rows_from(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def summarize(
    v2_rows: Sequence[Mapping[str, Any]],
    v1_rows: Sequence[Mapping[str, Any]],
    specs: Sequence[Mapping[str, Any]],
    rule: Mapping[str, Any],
    meta: Mapping[str, Any],
) -> dict[str, Any]:
    done = [r for r in v2_rows if r.get("error") is None and r.get("win") is not None]
    errors = [r for r in v2_rows if r.get("error")]
    v1_by_seed = {int(r["seed"]): r for r in v1_rows if r.get("error") is None}
    v2_by_seed = {int(r["seed"]): r for r in done}
    pairs = sorted(set(v1_by_seed) & set(v2_by_seed))

    def agg(rs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        n = len(rs)
        w = sum(int(r["win"]) for r in rs)
        ot = sum(1 for r in rs if r["overtime"])
        otw = sum(int(r["win"]) for r in rs if r["overtime"])
        return {
            "n": n, "wins": w, "wr_pct": round(100.0 * w / n, 1) if n else 0.0,
            "wilson90": wilson(w, n),
            "overtime_n": ot, "overtime_pct": round(100.0 * ot / n, 1) if n else 0.0,
            "overtime_wilson90": wilson(ot, n),
            "overtime_wins": otw,
            "overtime_win_pct": round(100.0 * otw / ot, 1) if ot else 0.0,
            "overtime_win_wilson90": wilson(otw, ot),
        }

    pooled_v2 = agg(done)
    pooled_v1 = agg([v1_by_seed[s] for s in pairs])
    live_n = lp.LIVE_ARCHETYPE_COUNTS
    live_w = lp.LIVE_ARCHETYPE_WINS
    total_live_n, total_live_w = sum(live_n.values()), sum(live_w.values())
    live_wr = 100.0 * total_live_w / total_live_n
    live_ci = wilson(total_live_w, total_live_n)

    by_arch_v2: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_arch_v1: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in done:
        by_arch_v2[str(r["opp_archetype"])].append(r)
    for s in pairs:
        by_arch_v1[str(v1_by_seed[s]["opp_archetype"])].append(v1_by_seed[s])

    arch_rows: dict[str, dict[str, Any]] = {}
    for arch in sorted(live_n, key=lambda a: (-live_n[a], a)):
        ln, lw = live_n[arch], live_w.get(arch, 0)
        lwr, lci = round(100.0 * lw / ln, 1), wilson(lw, ln)
        s1 = agg(by_arch_v1.get(arch, []))
        s2 = agg(by_arch_v2.get(arch, []))
        arch_rows[arch] = {
            "live_n": ln, "live_wins": lw, "live_wr_pct": lwr, "live_wilson90": lci,
            "v1": s1, "v1_delta_pp": round(s1["wr_pct"] - lwr, 1),
            "v2": s2, "v2_delta_pp": round(s2["wr_pct"] - lwr, 1),
            "ci90_overlap": overlap(lci, s2["wilson90"]),
            "v1_ci90_overlap": overlap(lci, s1["wilson90"]),
        }

    v1_w_l = sum(1 for s in pairs if int(v1_by_seed[s]["win"]) == 1 and int(v2_by_seed[s]["win"]) == 0)
    v2_w_l = sum(1 for s in pairs if int(v2_by_seed[s]["win"]) == 1 and int(v1_by_seed[s]["win"]) == 0)
    equal = sum(1 for s in pairs if int(v1_by_seed[s]["win"]) == int(v2_by_seed[s]["win"]))
    discordance = {
        "pairs": len(pairs), "equal_count": equal,
        "v1_win_v2_loss": v1_w_l, "v2_win_v1_loss": v2_w_l,
        "discordant_pairs": v1_w_l + v2_w_l,
    }

    dis_live_w = sum(live_w.get(a, 0) for a in DISASTER_ARCHETYPES)
    dis_live_n = sum(live_n.get(a, 0) for a in DISASTER_ARCHETYPES)
    dis_live_ci = wilson(dis_live_w, dis_live_n)
    dis_v2 = agg([r for r in done if r["opp_archetype"] in DISASTER_ARCHETYPES])
    dis_v1 = agg([v1_by_seed[s] for s in pairs if str(v1_by_seed[s]["opp_archetype"]) in DISASTER_ARCHETYPES])
    dis_live_wr = 100.0 * dis_live_w / dis_live_n

    ot_live_pct = 100.0 * LIVE_OT_GAMES / total_live_n
    ot_live_ci = wilson(LIVE_OT_GAMES, total_live_n)
    ot_win_live_pct = 100.0 * LIVE_OT_WINS / LIVE_OT_GAMES
    ot_win_live_ci = wilson(LIVE_OT_WINS, LIVE_OT_GAMES)

    primary = rule["primary"]
    prim = primary["criterion"]
    target = float(primary["live_wr_pct_rounded"])
    tol = float(primary["tolerance_pp"])
    delta_vs_live = pooled_v2["wr_pct"] - target
    verdict = "GO" if abs(delta_vs_live) <= tol + 1e-9 else "NO-GO"
    verdict_arithmetic = (
        f"|{pooled_v2['wr_pct']:.1f} - {target:.2f}| = {abs(delta_vs_live):.2f} pp "
        f"{'<= ' if verdict == 'GO' else '> '}{tol:.1f} pp -> {verdict}"
    )

    n_ge6 = [a for a in arch_rows if live_n[a] >= 6]
    ci_overlap_ge6 = sum(1 for a in n_ge6 if arch_rows[a]["ci90_overlap"])

    return {
        "config": dict(meta),
        "counts": {
            "expected": len(specs), "completed": len(done), "errors": len(errors),
            "start_failures": len(errors), "resumed": int(meta.get("resumed_count", 0)),
        },
        "run": {
            "wall_seconds": meta.get("wall_seconds"),
            "seconds_per_game": meta.get("seconds_per_game"),
            "workers": meta.get("workers"),
        },
        "pooled": {
            "v2": pooled_v2,
            "v1": pooled_v1,
            "live": {"n": total_live_n, "wins": total_live_w,
                     "wr_pct": round(live_wr, 1), "wilson90": live_ci},
            "delta_v2_vs_live_pp": round(pooled_v2["wr_pct"] - live_wr, 1),
            "delta_v1_vs_live_pp": round(pooled_v1["wr_pct"] - live_wr, 1),
            "delta_v2_vs_v1_pp": round(pooled_v2["wr_pct"] - pooled_v1["wr_pct"], 1),
            "v2_live_ci90_overlap": overlap(live_ci, pooled_v2["wilson90"]),
            "v1_live_ci90_overlap": overlap(live_ci, pooled_v1["wilson90"]),
        },
        "paired_discordance": discordance,
        "by_archetype": arch_rows,
        "secondary_descriptive": {
            "n_live_ge6_archetypes": len(n_ge6),
            "ci90_overlap_count_live_ge6": ci_overlap_ge6,
            "ci90_nonoverlap_archetypes_live_ge6": [a for a in n_ge6 if not arch_rows[a]["ci90_overlap"]],
            "mmrv": "deferred (single policy)",
            "rank_statistics": "none (no Spearman / no rank statistic as a criterion)",
        },
        "disaster_stratum": {
            "archetypes": sorted(DISASTER_ARCHETYPES),
            "live": {"n": dis_live_n, "wins": dis_live_w,
                     "wr_pct": round(dis_live_wr, 1), "wilson90": dis_live_ci},
            "v1": dis_v1, "v2": dis_v2,
            "v2_delta_pp": round(dis_v2["wr_pct"] - dis_live_wr, 1),
            "v1_delta_pp": round(dis_v1["wr_pct"] - dis_live_wr, 1),
            "v2_ci90_overlap": overlap(dis_live_ci, dis_v2["wilson90"]),
        },
        "overtime_share": {
            "live": {"n": total_live_n, "overtime_n": LIVE_OT_GAMES,
                     "overtime_pct": round(ot_live_pct, 1), "wilson90": ot_live_ci},
            "v2": {"n": pooled_v2["n"], "overtime_n": pooled_v2["overtime_n"],
                   "overtime_pct": pooled_v2["overtime_pct"],
                   "wilson90": pooled_v2["overtime_wilson90"]},
            "delta_pp": round(pooled_v2["overtime_pct"] - ot_live_pct, 1),
            "ci90_overlap": overlap(ot_live_ci, pooled_v2["overtime_wilson90"]),
        },
        "overtime_win_rate": {
            "live": {"overtime_n": LIVE_OT_GAMES, "overtime_wins": LIVE_OT_WINS,
                     "overtime_win_pct": round(ot_win_live_pct, 1),
                     "wilson90": ot_win_live_ci},
            "v2": {"overtime_n": pooled_v2["overtime_n"],
                   "overtime_wins": pooled_v2["overtime_wins"],
                   "overtime_win_pct": pooled_v2["overtime_win_pct"],
                   "wilson90": pooled_v2["overtime_win_wilson90"]},
            "delta_pp": round(pooled_v2["overtime_win_pct"] - ot_win_live_pct, 1),
            "ci90_overlap": overlap(ot_win_live_ci, pooled_v2["overtime_win_wilson90"]),
        },
        "specs_by_evolved": dict(sorted(Counter(len(s.get("evolved", ())) for s in specs).items())),
        "specs_by_hero": dict(sorted(Counter(len(s.get("heroes", ())) for s in specs).items())),
        "verdict": {
            "primary_criterion": prim,
            "abs_delta_pp": round(abs(delta_vs_live), 2),
            "tolerance_pp": tol,
            "outcome": verdict,
            "arithmetic": verdict_arithmetic,
        },
        "errors": errors,
    }


def render_report(s: Mapping[str, Any]) -> str:
    c, run, p = s["counts"], s["run"], s["pooled"]
    d, rule = s["paired_discordance"], s["verdict"]
    sec, dis, ots, otw = (
        s["secondary_descriptive"], s["disaster_stratum"],
        s["overtime_share"], s["overtime_win_rate"],
    )
    L: list[str] = []
    L.append(f"# C1 pool_v2 evaluation — r3 base arm ({c['completed']}/{c['expected']} games)")
    L.append("")
    L.append("Eval-side only: no training, no live games, no gate.json change, no promotion, "
             "no rank statistic as a criterion.")
    L.append("")
    L.append(f"**Pre-registered primary verdict: {rule['outcome']} — {rule['arithmetic']}.**")
    L.append("")
    L.append("## 1. Run metadata")
    L.append("")
    L.append(f"- Checkpoint: `{s['config']['ckpt']}` (base arm only); "
             f"pool: `{s['config']['pool']}` (sha256 `{s['config']['pool_sha256']}`), "
             f"seeds {s['config']['seed_base']}..{s['config']['seed_base'] + s['config']['n'] - 1}.")
    L.append(f"- Wall time: **{run['wall_seconds']} s**; **{run['seconds_per_game']} s/game**; "
             f"workers={run['workers']}; errors / start_failures: **{c['errors']}**; "
             f"resumed rows skipped: **{c['resumed']}**; completed: **{c['completed']}/{c['expected']}**.")
    L.append("- Env/bridge identical to S1: blue=`HOG26_HERO_IG`, red=`DeckSpec(name=live_<hash12>, "
             "cards=deck, evolved=evolved, heroes=heroes)`, client=16.635, command_delay_ticks=20, "
             "decision_ms=500; opponent v80 @ gate 0.50; our `SyncedFirstLightBridge` "
             "(gate_bias=0.50, ot_gate_bias=None, sample=False, anti_leak_ticks=40, "
             "bridge_defense_ticks=0, hero_coding=off, commit_sync=True).")
    L.append(f"- Specs by #evolved: {s['specs_by_evolved']}; by #heroes: {s['specs_by_hero']}.")
    L.append("")
    L.append("## 2. Pooled WR and paired-by-seed discordance (v1 vs v2)")
    L.append("")
    v2, v1, lv = p["v2"], p["v1"], p["live"]
    L.append(f"- **Pooled sim v2**: {v2['wins']}/{v2['n']} = **{v2['wr_pct']:.1f}%** "
             f"{fmt(v2['wilson90'])}; delta vs live {lv['wins']}/{lv['n']} = {lv['wr_pct']:.1f}% "
             f"{fmt(lv['wilson90'])}: **{p['delta_v2_vs_live_pp']:+.1f} pp** "
             f"(CI90 overlap: {'yes' if p['v2_live_ci90_overlap'] else 'no'}); "
             f"delta vs v1 sim {v1['wins']}/{v1['n']} = {v1['wr_pct']:.1f}% "
             f"{fmt(v1['wilson90'])}: **{p['delta_v2_vs_v1_pp']:+.1f} pp**.")
    L.append(f"- **Paired by seed** ({d['pairs']} pairs): v1-win / v2-loss = **{d['v1_win_v2_loss']}**, "
             f"v2-win / v1-loss = **{d['v2_win_v1_loss']}**, equal outcomes = **{d['equal_count']}**, "
             f"discordant = **{d['discordant_pairs']}**.")
    L.append("")
    L.append("## 3. Per-archetype (live | v1 delta | v2 WR + Wilson90 | v2 delta | CI90 overlap)")
    L.append("")
    L.append("Wilson90 z=1.64485; delta = sim WR − live WR (pp). No Spearman / rank statistic.")
    L.append("")
    L.append("| Archetype | live n | live WR + Wilson90 | sim v1 delta pp | sim v2 n | sim v2 WR + Wilson90 | v2 delta pp | CI90 overlap |")
    L.append("|---|---:|---|---:|---:|---|---:|---|")
    for arch, r in s["by_archetype"].items():
        v2r = r["v2"]
        L.append(
            f"| {arch} | {r['live_n']} | {r['live_wr_pct']:.1f} {fmt(r['live_wilson90'])} | "
            f"{r['v1_delta_pp']:+.1f} | {v2r['n']} | {v2r['wr_pct']:.1f} {fmt(v2r['wilson90'])} | "
            f"{r['v2_delta_pp']:+.1f} | {'yes' if r['ci90_overlap'] else '**no**'} |"
        )
    L.append("")
    L.append(f"CI90 overlap count over live n>=6 archetypes "
             f"({sec['n_live_ge6_archetypes']} archetypes): "
             f"**{sec['ci90_overlap_count_live_ge6']}/{sec['n_live_ge6_archetypes']}**; "
             f"non-overlap: " +
             (", ".join(f"**{a}**" for a in sec["ci90_nonoverlap_archetypes_live_ge6"]) or "none") + ".")
    L.append("")
    L.append("## 4. Disaster stratum, overtime share, overtime win rate")
    L.append("")
    dl, d1, d2 = dis["live"], dis["v1"], dis["v2"]
    L.append(f"- **Live-defined disaster stratum** ({', '.join(dis['archetypes'])}): "
             f"live **{dl['wins']}/{dl['n']}** = {dl['wr_pct']:.1f}% {fmt(dl['wilson90'])}; "
             f"sim v1 {d1['wins']}/{d1['n']} = {d1['wr_pct']:.1f}% {fmt(d1['wilson90'])} "
             f"({dis['v1_delta_pp']:+.1f} pp); sim v2 **{d2['wins']}/{d2['n']}** = "
             f"{d2['wr_pct']:.1f}% {fmt(d2['wilson90'])} ({dis['v2_delta_pp']:+.1f} pp); "
             f"CI90 overlap: {'yes' if dis['v2_ci90_overlap'] else 'no'}.")
    ol, o2 = ots["live"], ots["v2"]
    L.append(f"- **OT share** (ticks >= 3600): sim v2 **{o2['overtime_n']}/{o2['n']}** = "
             f"{o2['overtime_pct']:.1f}% {fmt(o2['wilson90'])} vs live "
             f"**{ol['overtime_n']}/{ol['n']}** = {ol['overtime_pct']:.1f}% {fmt(ol['wilson90'])}; "
             f"delta {ots['delta_pp']:+.1f} pp; CI90 overlap: "
             f"{'yes' if ots['ci90_overlap'] else 'no'}.")
    wl, w2 = otw["live"], otw["v2"]
    L.append(f"- **OT win rate**: sim v2 **{w2['overtime_wins']}/{w2['overtime_n']}** = "
             f"{w2['overtime_win_pct']:.1f}% {fmt(w2['wilson90'])} vs live "
             f"**{wl['overtime_wins']}/{wl['overtime_n']}** = {wl['overtime_win_pct']:.1f}% "
             f"{fmt(wl['wilson90'])} (not 50.4% = 66/131); delta {otw['delta_pp']:+.1f} pp; "
             f"CI90 overlap: {'yes' if otw['ci90_overlap'] else 'no'}.")
    L.append("")
    L.append("## 5. Pre-registered decision rule (arithmetic verdict)")
    L.append("")
    L.append(f"- Primary: `{rule['primary_criterion']}` with "
             f"`artifacts/live_pool_v2/DECISION_RULE.json`.")
    L.append(f"- Arithmetic: {rule['arithmetic']}.")
    L.append(f"- **Verdict: {rule['outcome']}**.")
    L.append(f"- Secondary, descriptive only: per-archetype delta pp + CI90 overlap "
             f"({sec['ci90_overlap_count_live_ge6']}/{sec['n_live_ge6_archetypes']} for live n>=6), "
             f"disaster stratum, OT share, OT WR. MMRV: deferred (single policy); "
             f"no Spearman or rank statistic.")
    L.append("")
    L.append("## 6. Errors")
    L.append("")
    if s["errors"]:
        for e in s["errors"]:
            L.append(f"- seed={e['seed']} seat={e['seat']} archetype={e['opp_archetype']}: `{e['error']}`")
    else:
        L.append("None (0 errors / 0 start failures).")
    L.append("")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hog26.live_pool_v2_report")
    ap.add_argument("--out", default=str(REPO / "artifacts" / "live_pool_v2" / "eval_r3"))
    ap.add_argument("--v1-rows", default=str(REPO / "artifacts" / "live_pool_eval_r3" / "rows.jsonl"))
    ap.add_argument("--pool", default=str(REPO / "artifacts" / "live_pool_v2" / "pool_v2.json"))
    ap.add_argument("--rule", default=str(REPO / "artifacts" / "live_pool_v2" / "DECISION_RULE.json"))
    args = ap.parse_args(argv)
    out_dir = Path(args.out)
    v2_rows = rows_from(out_dir / "rows.jsonl")
    v1_rows = rows_from(Path(args.v1_rows))
    specs = json.loads(Path(args.pool).read_text(encoding="utf-8"))
    rule = json.loads(Path(args.rule).read_text(encoding="utf-8"))
    ev = json.loads((out_dir / "eval.json").read_text(encoding="utf-8"))
    meta = ev["config"]
    summary = summarize(v2_rows, v1_rows, specs, rule, meta)
    (out_dir / "eval_v2.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "report.md").write_text(render_report(summary), encoding="utf-8")
    print(json.dumps({
        "completed": summary["counts"]["completed"],
        "errors": summary["counts"]["errors"],
        "pooled_v2": summary["pooled"]["v2"],
        "verdict": summary["verdict"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
