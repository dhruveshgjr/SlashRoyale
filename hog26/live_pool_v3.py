"""C1b opponent-strength probe: pool_v2 in the standard v80_080 style.

Reads ``artifacts/live_pool_v2/pool_v2.json`` without modifying it, emits
``artifacts/live_pool_v3/pool_v3.json`` (only ``opp_gate`` and ``opp_style``
changed on all 300 specs), and renders the r3 base-arm report from existing
rows. Eval-side only: no training, no live games, no gate changes, no promotion.

Usage::

    .venv/bin/python -m hog26.live_pool_v3                     # emit pool_v3.json
    .venv/bin/python -m hog26.live_pool_v3 --report            # emit eval_r3/report.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from hog26 import live_pool as lp
from hog26.league4_sim import build_seat_forms

REPO = Path(__file__).resolve().parent.parent
V2_POOL = REPO / "artifacts" / "live_pool_v2" / "pool_v2.json"
V2_SHA = "ea5be30088a77269eb30df3019d6bee99c43a86b51fb8f60cbb41363631e626e"
V3_OUT = REPO / "artifacts" / "live_pool_v3"
CHANGED_FIELDS = ("opp_gate", "opp_style")
DISASTER_ARCHETYPES = frozenset({
    "Royal Hogs", "Sparky", "Elixir Golem", "Goblin Drill",
    "Graveyard", "Lava Hound",
})
LIVE_OT_GAMES = 131
LIVE_OT_WINS = 57
LIVE_REACHED = 103
LIVE_FELL = 85


def build_pool_v3(v2_pool: Path = V2_POOL) -> tuple[list[dict[str, Any]], str]:
    """Copy pool_v2 changing ONLY opp_gate (0.50->0.80) and opp_style (v80_050->v80_080)."""
    raw = v2_pool.read_bytes()
    if hashlib.sha256(raw).hexdigest() != V2_SHA:
        raise AssertionError("pool_v2.json sha256 mismatch")
    v2 = json.loads(raw.decode("utf-8"))
    if len(v2) != 300:
        raise AssertionError(f"expected 300 specs, got {len(v2)}")
    lp.assert_seed_range_disjoint(60000, 300)
    v3: list[dict[str, Any]] = []
    for i, spec in enumerate(v2):
        row = dict(spec)
        if int(row["seed"]) != 60000 + i:
            raise AssertionError(f"seed mismatch at index {i}: {row['seed']}")
        if row.get("opp_gate") != 0.50 or row.get("opp_style") != "v80_050":
            raise AssertionError(f"unexpected v2 style/gate at seed {row['seed']}")
        deck = tuple(row["deck"])
        ev, he = tuple(row.get("evolved", ())), tuple(row.get("heroes", ()))
        if not set(ev).issubset(deck) or not set(he).issubset(deck):
            raise AssertionError(f"evolved/heroes not subset of deck at seed {row['seed']}")
        build_seat_forms(deck, ev, he)
        row["opp_gate"] = 0.80
        row["opp_style"] = "v80_080"
        v3.append(row)
    # Assertion: exactly those two fields differ on all 300 specs; all others equal.
    for a, b in zip(v2, v3):
        differing = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
        if differing != set(CHANGED_FIELDS):
            raise AssertionError(f"unexpected differing fields {sorted(differing)} at seed {a['seed']}")
    return v3, hashlib.sha256(raw).hexdigest()


def write_pool(out_dir: Path = V3_OUT) -> dict[str, Any]:
    specs, v2_sha = build_pool_v3()
    out_dir.mkdir(parents=True, exist_ok=True)
    pool_path = out_dir / "pool_v3.json"
    pool_bytes = (json.dumps(specs, indent=2, sort_keys=False) + "\n").encode("utf-8")
    pool_path.write_bytes(pool_bytes)
    return {
        "n_specs": len(specs),
        "pool_v3_sha256": hashlib.sha256(pool_bytes).hexdigest(),
        "pool_v2_sha256": v2_sha,
        "changed_fields": list(CHANGED_FIELDS),
        "opp_gate": 0.80,
        "opp_style": "v80_080",
        "seeds": [specs[0]["seed"], specs[-1]["seed"]],
    }


# --------------------------------------------------------------------------
# Report generation (from rows; no sim runs)
# --------------------------------------------------------------------------

def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _wilson(w: int, n: int) -> list[float]:
    return lp.wilson90(w, n)


def _overlap(a: Sequence[float], b: Sequence[float]) -> bool:
    return not (a[1] < b[0] or b[1] < a[0])


def _fmt(ci: Sequence[float]) -> str:
    return f"[{ci[0]:.1f}, {ci[1]:.1f}]"


def _agg(rs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rs)
    w = sum(int(r["win"]) for r in rs)
    ot = sum(1 for r in rs if r["overtime"])
    otw = sum(int(r["win"]) for r in rs if r["overtime"])
    hp = [r.get("min_opp_tower_hp") for r in rs]
    reach = sum(1 for v in hp if v is not None and v < 1000)
    fell = sum(1 for v in hp if v == 0)
    return {
        "n": n, "wins": w, "wr_pct": round(100.0 * w / n, 1) if n else 0.0,
        "wilson90": _wilson(w, n),
        "overtime_n": ot, "overtime_pct": round(100.0 * ot / n, 1) if n else 0.0,
        "overtime_wilson90": _wilson(ot, n),
        "overtime_wins": otw,
        "overtime_win_pct": round(100.0 * otw / ot, 1) if ot else 0.0,
        "overtime_win_wilson90": _wilson(otw, ot),
        "reached_n": reach, "reached_pct": round(100.0 * reach / n, 1) if n else 0.0,
        "fell_n": fell, "fell_pct": round(100.0 * fell / n, 1) if n else 0.0,
    }


def render(out_dir: Path = V3_OUT) -> dict[str, Any]:
    eval_dir = out_dir / "eval_r3"
    v3_rows = _rows(eval_dir / "rows.jsonl")
    v2_rows = _rows(REPO / "artifacts" / "live_pool_v2" / "eval_r3" / "rows.jsonl")
    v1_rows = _rows(REPO / "artifacts" / "live_pool_eval_r3" / "rows.jsonl")
    specs = json.loads((out_dir / "pool_v3.json").read_text(encoding="utf-8"))
    rule = json.loads((out_dir / "DECISION_RULE.json").read_text(encoding="utf-8"))
    meta = json.loads((eval_dir / "eval.json").read_text(encoding="utf-8"))["config"]

    done = [r for r in v3_rows if r.get("error") is None and r.get("win") is not None]
    errors = [r for r in v3_rows if r.get("error")]
    by_seed_v3 = {int(r["seed"]): r for r in done}
    by_seed_v2 = {int(r["seed"]): r for r in v2_rows if r.get("error") is None}
    by_seed_v1 = {int(r["seed"]): r for r in v1_rows if r.get("error") is None}
    pairs = sorted(set(by_seed_v3) & set(by_seed_v2))

    p3, p2, p1 = _agg(done), _agg([by_seed_v2[s] for s in pairs]), _agg([by_seed_v1[s] for s in pairs])
    live_n, live_w = lp.LIVE_ARCHETYPE_COUNTS, lp.LIVE_ARCHETYPE_WINS
    total_live_n, total_live_w = sum(live_n.values()), sum(live_w.values())
    live_wr = 100.0 * total_live_w / total_live_n
    live_ci = _wilson(total_live_w, total_live_n)
    target = float(rule["primary"]["live_wr_pct_rounded"])
    tol = float(rule["primary"]["tolerance_pp"])
    sim_wr = p3["wr_pct"]
    diff = sim_wr - target
    se = math.sqrt(
        (sim_wr / 100.0) * (1.0 - sim_wr / 100.0) / p3["n"]
        + (target / 100.0) * (1.0 - target / 100.0) / total_live_n
    ) * 100.0
    z = 1.6448536269514722
    diff_ci90 = [round(diff - z * se, 2), round(diff + z * se, 2)]
    verdict = "GO" if abs(diff) <= tol + 1e-9 else "NO-GO"
    arithmetic = f"|{sim_wr:.1f} - {target:.2f}| = {abs(diff):.2f} pp {'<= ' if verdict == 'GO' else '> '}{tol:.1f} pp -> {verdict}"

    v2_w_l = sum(1 for s in pairs if int(by_seed_v2[s]["win"]) == 1 and int(by_seed_v3[s]["win"]) == 0)
    v3_w_l = sum(1 for s in pairs if int(by_seed_v3[s]["win"]) == 1 and int(by_seed_v2[s]["win"]) == 0)
    equal = sum(1 for s in pairs if int(by_seed_v2[s]["win"]) == int(by_seed_v3[s]["win"]))
    discord = {"pairs": len(pairs), "v2win_v3loss": v2_w_l, "v3win_v2loss": v3_w_l,
               "equal": equal, "discordant": v2_w_l + v3_w_l}

    by_arch3: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_arch2: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in done:
        by_arch3[str(r["opp_archetype"])].append(r)
    for s in pairs:
        by_arch2[str(by_seed_v2[s]["opp_archetype"])].append(by_seed_v2[s])
    arch_rows: dict[str, dict[str, Any]] = {}
    for arch in sorted(live_n, key=lambda a: (-live_n[a], a)):
        ln, lw = live_n[arch], live_w.get(arch, 0)
        lwr, lci = round(100.0 * lw / ln, 1), _wilson(lw, ln)
        a2, a3 = _agg(by_arch2.get(arch, [])), _agg(by_arch3.get(arch, []))
        arch_rows[arch] = {
            "live_n": ln, "live_wins": lw, "live_wr_pct": lwr, "live_wilson90": lci,
            "v2": a2, "v2_delta_pp": round(a2["wr_pct"] - lwr, 1),
            "v3": a3, "v3_delta_pp": round(a3["wr_pct"] - lwr, 1),
            "ci90_overlap": _overlap(lci, a3["wilson90"]),
        }
    n_ge6 = [a for a in arch_rows if live_n[a] >= 6]
    overlap_ge6 = sum(1 for a in n_ge6 if arch_rows[a]["ci90_overlap"])

    dis_live_w = sum(live_w.get(a, 0) for a in DISASTER_ARCHETYPES)
    dis_live_n = sum(live_n.get(a, 0) for a in DISASTER_ARCHETYPES)
    dis_live_ci = _wilson(dis_live_w, dis_live_n)
    dis_live_wr = 100.0 * dis_live_w / dis_live_n
    dis3 = _agg([r for r in done if r["opp_archetype"] in DISASTER_ARCHETYPES])
    dis2 = _agg([by_seed_v2[s] for s in pairs if str(by_seed_v2[s]["opp_archetype"]) in DISASTER_ARCHETYPES])

    summary = {
        "config": dict(meta),
        "counts": {"expected": len(specs), "completed": len(done), "errors": len(errors),
                   "start_failures": len(errors), "resumed": int(meta.get("resumed_count", 0))},
        "run": {"wall_seconds": meta.get("wall_seconds"),
                "seconds_per_game": meta.get("seconds_per_game"),
                "workers": meta.get("workers")},
        "pooled": {
            "v3": p3, "v2": p2, "v1": p1,
            "live": {"n": total_live_n, "wins": total_live_w,
                     "wr_pct": round(live_wr, 1), "wilson90": live_ci},
            "delta_vs_live_pp": round(diff, 1),
            "delta_diff_ci90_normal": diff_ci90,
            "delta_vs_v2_pp": round(p3["wr_pct"] - p2["wr_pct"], 1),
            "ci90_overlap_live": _overlap(live_ci, p3["wilson90"]),
        },
        "paired_discordance_v2_to_v3": discord,
        "by_archetype": arch_rows,
        "ci90_overlap_count_live_ge6": overlap_ge6,
        "n_live_ge6": len(n_ge6),
        "nonoverlap_live_ge6": [a for a in n_ge6 if not arch_rows[a]["ci90_overlap"]],
        "disaster_stratum": {
            "archetypes": sorted(DISASTER_ARCHETYPES),
            "live": {"n": dis_live_n, "wins": dis_live_w,
                     "wr_pct": round(dis_live_wr, 1), "wilson90": dis_live_ci},
            "v2": dis2, "v3": dis3,
            "v3_delta_pp": round(dis3["wr_pct"] - dis_live_wr, 1),
            "v3_ci90_overlap": _overlap(dis_live_ci, dis3["wilson90"]),
        },
        "overtime_share": {
            "live": {"n": total_live_n, "overtime_n": LIVE_OT_GAMES,
                     "overtime_pct": round(100.0 * LIVE_OT_GAMES / total_live_n, 1),
                     "wilson90": _wilson(LIVE_OT_GAMES, total_live_n)},
            "v3": {"n": p3["n"], "overtime_n": p3["overtime_n"],
                   "overtime_pct": p3["overtime_pct"], "wilson90": p3["overtime_wilson90"]},
            "delta_pp": round(p3["overtime_pct"] - 100.0 * LIVE_OT_GAMES / total_live_n, 1),
        },
        "overtime_win_rate": {
            "live": {"overtime_n": LIVE_OT_GAMES, "overtime_wins": LIVE_OT_WINS,
                     "overtime_win_pct": round(100.0 * LIVE_OT_WINS / LIVE_OT_GAMES, 1),
                     "wilson90": _wilson(LIVE_OT_WINS, LIVE_OT_GAMES)},
            "v3": {"overtime_n": p3["overtime_n"], "overtime_wins": p3["overtime_wins"],
                   "overtime_win_pct": p3["overtime_win_pct"],
                   "wilson90": p3["overtime_win_wilson90"]},
            "delta_pp": round(p3["overtime_win_pct"] - 100.0 * LIVE_OT_WINS / LIVE_OT_GAMES, 1),
        },
        "reached_lt1000": {
            "live": {"n": total_live_n, "reached_n": LIVE_REACHED,
                     "reached_pct": round(100.0 * LIVE_REACHED / total_live_n, 1),
                     "wilson90": _wilson(LIVE_REACHED, total_live_n)},
            "v3": {"n": p3["n"], "reached_n": p3["reached_n"],
                   "reached_pct": p3["reached_pct"],
                   "wilson90": _wilson(p3["reached_n"], p3["n"])},
            "delta_pp": round(p3["reached_pct"] - 100.0 * LIVE_REACHED / total_live_n, 1),
        },
        "tower_fell": {
            "live": {"n": total_live_n, "fell_n": LIVE_FELL,
                     "fell_pct": round(100.0 * LIVE_FELL / total_live_n, 1),
                     "wilson90": _wilson(LIVE_FELL, total_live_n)},
            "v3": {"n": p3["n"], "fell_n": p3["fell_n"],
                   "fell_pct": p3["fell_pct"], "wilson90": _wilson(p3["fell_n"], p3["n"])},
            "delta_pp": round(p3["fell_pct"] - 100.0 * LIVE_FELL / total_live_n, 1),
        },
        "verdict": {
            "primary_criterion": rule["primary"]["criterion"],
            "arithmetic": arithmetic, "outcome": verdict,
            "diff_ci90_normal": diff_ci90,
        },
        "errors": errors,
    }
    (eval_dir / "eval_v3.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (eval_dir / "report.md").write_text(render_report(summary), encoding="utf-8")
    return summary


def render_report(s: Mapping[str, Any]) -> str:
    c, run, p, d = s["counts"], s["run"], s["pooled"], s["paired_discordance_v2_to_v3"]
    v3, v2, v1, lv = p["v3"], p["v2"], p["v1"], p["live"]
    ots, otw, rea, fel, dis, ver = (
        s["overtime_share"], s["overtime_win_rate"], s["reached_lt1000"],
        s["tower_fell"], s["disaster_stratum"], s["verdict"],
    )
    L: list[str] = []
    L.append(f"# C1b pool_v3 (v80_080) evaluation — r3 base arm ({c['completed']}/{c['expected']} games)")
    L.append("")
    L.append("Final sim-only probe; eval-side only (no training, no live games, no gate change, "
             "no promotion, no rank statistic).")
    L.append("")
    L.append(f"**Pre-registered primary verdict: {ver['outcome']} — {ver['arithmetic']} "
             f"(90% CI of difference, normal approx: {_fmt(ver['diff_ci90_normal'])} pp).**")
    L.append("")
    L.append("## 1. Run metadata")
    L.append("")
    L.append(f"- Checkpoint: `{s['config']['ckpt']}` (base arm only); pool: `{s['config']['pool']}` "
             f"(sha256 `{s['config']['pool_sha256']}`); seeds "
             f"{s['config']['seed_base']}..{s['config']['seed_base'] + s['config']['n'] - 1}; "
             f"opp_style=`v80_080`, opp_gate=0.80 (all else identical to pool_v2).")
    L.append(f"- Wall time: **{run['wall_seconds']} s**; **{run['seconds_per_game']} s/game**; "
             f"workers={run['workers']}; errors / start_failures: **{c['errors']}**; "
             f"resumed rows skipped: **{c['resumed']}**; completed: **{c['completed']}/{c['expected']}**.")
    L.append("- Env/bridge identical to S1/C1: blue=`HOG26_HERO_IG`, red=`DeckSpec(name, cards, evolved, heroes)` "
             "from spec, client=16.635, command_delay_ticks=20, decision_ms=500; our "
             "`SyncedFirstLightBridge` gate_bias=0.50, ot_gate_bias=None, sample=False, "
             "anti_leak_ticks=40, bridge_defense_ticks=0, hero_coding=off, commit_sync=True.")
    L.append("")
    L.append("## 2. Pooled WR and paired-by-seed discordance (v2 -> v3)")
    L.append("")
    L.append(f"- **Pooled sim v3**: {v3['wins']}/{v3['n']} = **{v3['wr_pct']:.1f}%** "
             f"{_fmt(v3['wilson90'])}; vs live {lv['wins']}/{lv['n']} = {lv['wr_pct']:.1f}% "
             f"{_fmt(lv['wilson90'])}: **{p['delta_vs_live_pp']:+.1f} pp** "
             f"(CI90 overlap: {'yes' if p['ci90_overlap_live'] else 'no'}; "
             f"90% CI of difference, normal approx: {_fmt(p['delta_diff_ci90_normal'])} pp).")
    L.append(f"- vs v1 (all-zero forms, v80_050) {v1['wins']}/{v1['n']} = {v1['wr_pct']:.1f}% "
             f"{_fmt(v1['wilson90'])}; vs v2 (reconstructed forms, v80_050) "
             f"{v2['wins']}/{v2['n']} = {v2['wr_pct']:.1f}% {_fmt(v2['wilson90'])} "
             f"(v3 − v2 = {p['delta_vs_v2_pp']:+.1f} pp).")
    L.append(f"- **Paired by seed** ({d['pairs']} pairs): v2win/v3loss = **{d['v2win_v3loss']}**, "
             f"v3win/v2loss = **{d['v3win_v2loss']}**, equal = **{d['equal']}**, "
             f"discordant = **{d['discordant']}**.")
    L.append("")
    L.append("## 3. Per-archetype (live | v2 delta | v3 WR + Wilson90 | v3 delta | CI90 overlap)")
    L.append("")
    L.append("Wilson90 z=1.64485; delta = sim WR − live WR (pp). No rank statistic.")
    L.append("")
    L.append("| Archetype | live n | live WR + Wilson90 | v2 delta pp | v3 n | v3 WR + Wilson90 | v3 delta pp | CI90 overlap |")
    L.append("|---|---:|---|---:|---:|---|---:|---|")
    for arch, r in s["by_archetype"].items():
        a3 = r["v3"]
        L.append(
            f"| {arch} | {r['live_n']} | {r['live_wr_pct']:.1f} {_fmt(r['live_wilson90'])} | "
            f"{r['v2_delta_pp']:+.1f} | {a3['n']} | {a3['wr_pct']:.1f} {_fmt(a3['wilson90'])} | "
            f"{r['v3_delta_pp']:+.1f} | {'yes' if r['ci90_overlap'] else '**no**'} |"
        )
    L.append("")
    L.append(f"CI90 overlap count over live n>=6 archetypes ({s['n_live_ge6']}): "
             f"**{s['ci90_overlap_count_live_ge6']}/{s['n_live_ge6']}**; non-overlap: " +
             (", ".join(f"**{a}**" for a in s["nonoverlap_live_ge6"]) or "none") + ".")
    L.append("")
    L.append("## 4. Disaster stratum, OT share, OT WR, reached, fell")
    L.append("")
    dl, d3 = dis["live"], dis["v3"]
    L.append(f"- **Disaster stratum** ({', '.join(dis['archetypes'])}): live **{dl['wins']}/{dl['n']}** = "
             f"{dl['wr_pct']:.1f}% {_fmt(dl['wilson90'])}; v3 **{d3['wins']}/{d3['n']}** = "
             f"{d3['wr_pct']:.1f}% {_fmt(d3['wilson90'])} ({dis['v3_delta_pp']:+.1f} pp; "
             f"CI90 overlap: {'yes' if dis['v3_ci90_overlap'] else 'no'}).")
    ol, o3 = ots["live"], ots["v3"]
    L.append(f"- **OT share** (ticks >= 3600): v3 **{o3['overtime_n']}/{o3['n']}** = "
             f"{o3['overtime_pct']:.1f}% {_fmt(o3['wilson90'])} vs live "
             f"**{ol['overtime_n']}/{ol['n']}** = {ol['overtime_pct']:.1f}% {_fmt(ol['wilson90'])} "
             f"({ots['delta_pp']:+.1f} pp).")
    wl, w3 = otw["live"], otw["v3"]
    L.append(f"- **OT WR**: v3 **{w3['overtime_wins']}/{w3['overtime_n']}** = "
             f"{w3['overtime_win_pct']:.1f}% {_fmt(w3['wilson90'])} vs live "
             f"**{wl['overtime_wins']}/{wl['overtime_n']}** = {wl['overtime_win_pct']:.1f}% "
             f"{_fmt(wl['wilson90'])} ({otw['delta_pp']:+.1f} pp).")
    rl, r3 = rea["live"], rea["v3"]
    L.append(f"- **Reached <1000 opponent tower HP**: v3 **{r3['reached_n']}/{r3['n']}** = "
             f"{r3['reached_pct']:.1f}% {_fmt(r3['wilson90'])} vs live "
             f"**{rl['reached_n']}/{rl['n']}** = {rl['reached_pct']:.1f}% {_fmt(rl['wilson90'])} "
             f"({rea['delta_pp']:+.1f} pp).")
    fl, f3 = fel["live"], fel["v3"]
    L.append(f"- **Tower fell** (`min_opp_tower_hp == 0`): v3 **{f3['fell_n']}/{f3['n']}** = "
             f"{f3['fell_pct']:.1f}% {_fmt(f3['wilson90'])} vs live "
             f"**{fl['fell_n']}/{fl['n']}** = {fl['fell_pct']:.1f}% {_fmt(fl['wilson90'])} "
             f"({fel['delta_pp']:+.1f} pp).")
    L.append("")
    L.append("## 5. Pre-registered decision rule (arithmetic verdict)")
    L.append("")
    L.append(f"- Primary: `{ver['primary_criterion']}` (`artifacts/live_pool_v3/DECISION_RULE.json`; "
             f"final sim-only probe; NO-GO ends sim calibration).")
    L.append(f"- Arithmetic: {ver['arithmetic']}; 90% CI of difference (normal approx): "
             f"{_fmt(ver['diff_ci90_normal'])} pp.")
    L.append(f"- **Verdict: {ver['outcome']}**.")
    L.append(f"- Secondary, descriptive only: per-archetype delta pp + CI90 overlap "
             f"({s['ci90_overlap_count_live_ge6']}/{s['n_live_ge6']} for live n>=6), "
             f"disaster stratum, OT share, OT WR, reached<1000, tower fell. "
             f"No rank statistic; MMRV deferred (single policy).")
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
    ap = argparse.ArgumentParser(prog="hog26.live_pool_v3")
    ap.add_argument("--out", default=str(V3_OUT))
    ap.add_argument("--report", action="store_true", help="render eval_r3/report.md from existing rows")
    args = ap.parse_args(argv)
    out_dir = Path(args.out)
    if args.report:
        res = render(out_dir)
        print(json.dumps({
            "completed": res["counts"]["completed"], "errors": res["counts"]["errors"],
            "pooled_v3": res["pooled"]["v3"], "verdict": res["verdict"],
        }, indent=2))
    else:
        print(json.dumps(write_pool(out_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
