"""Paired Stage-3 evaluation & gate comparison tool (NEW, standalone).

Compares a baseline ``rows.jsonl`` (e.g. ``r3`` on untouched ``pool_v3``
seeds ``60000..60299`` or rebased ``62000..62299``) against a candidate
``rows.jsonl`` on the exact same ``(seed, seat)`` pairs:

* Overall win rate with Wilson 90% CI for both arms + paired delta pp.
* Exact two-sided McNemar p-value (no scipy dependency).
* Per-archetype breakdown + regression flags.
* Overtime / ticks / error counts.
* Proof-counter summary (Evo plays, Snowstorm presses, elixir debited) when
  rows include optional telemetry fields.

Diagnostic/sim-gate helper only — remember R1: live games remain the final
promotion gate.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence


def wilson90(wins: int, n: int) -> tuple[float, float]:
    """Return 90% Wilson score interval in percentage points [lo, hi]."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.6448536269514722
    p = float(wins) / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2))


def exact_mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided binomial p-value for discordant pairs ``(b, c)``."""
    total = int(b) + int(c)
    if total == 0:
        return 1.0
    k = min(int(b), int(c))
    tail = sum(math.comb(total, i) for i in range(k + 1)) * (0.5 ** total)
    return round(min(1.0, 2.0 * tail), 6)


def load_rows_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"rows file not found: {p}")
    rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[int, int]] = set()
    for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise ValueError(f"{p}:{lineno} is not a JSON object")
        if "seed" in obj and "seat" in obj:
            key = _valid_pair_key(obj)
            if key in seen_keys:
                raise ValueError(f"{p}:{lineno} duplicate (seed, seat) key {key}")
            seen_keys.add(key)
        rows.append(obj)
    return rows


def _valid_pair_key(row: Mapping[str, Any]) -> tuple[int, int]:
    return (int(row["seed"]), int(row["seat"]))


def _is_valid_game(row: Mapping[str, Any]) -> bool:
    return row.get("error") is None and row.get("win") is not None


def _summarize_proof(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    evo_total = 0
    ability_total = 0
    ability_elixir = 0.0
    has_any = False
    for r in rows:
        if "evo_plays" in r or "ability_presses" in r:
            has_any = True
        evo_total += int(r.get("evo_plays", 0) or 0)
        ability_total += int(r.get("ability_presses", 0) or 0)
        ability_elixir += float(r.get("ability_elixir_debited", 0.0) or 0.0)
    n = len(rows)
    return {
        "telemetry_present": has_any,
        "evo_plays_total": evo_total,
        "evo_plays_per_game": round(evo_total / n, 3) if n else 0.0,
        "ability_presses_total": ability_total,
        "ability_presses_per_game": round(ability_total / n, 3) if n else 0.0,
        "ability_elixir_debited": round(ability_elixir, 2),
    }


def _check_pair_metadata(
    key: tuple[int, int],
    br: Mapping[str, Any],
    cr: Mapping[str, Any],
) -> None:
    if br.get("opp_archetype") is not None and cr.get("opp_archetype") is not None:
        if str(br["opp_archetype"]) != str(cr["opp_archetype"]):
            raise ValueError(
                f"pair {key} opp_archetype mismatch: {br['opp_archetype']!r} != {cr['opp_archetype']!r}"
            )
    if br.get("deck") is not None and cr.get("deck") is not None:
        if list(br["deck"]) != list(cr["deck"]):
            raise ValueError(f"pair {key} deck mismatch: {br['deck']!r} != {cr['deck']!r}")
    for field in ("evolved", "heroes"):
        if br.get(field) is not None and cr.get(field) is not None:
            if sorted(str(x) for x in br[field]) != sorted(str(x) for x in cr[field]):
                raise ValueError(
                    f"pair {key} {field} mismatch: {br[field]!r} != {cr[field]!r}"
                )


def _pair_stats(pairs: Sequence[tuple[int, int]]) -> dict[str, Any]:
    both_win = cand_only = base_only = both_loss = 0
    for bw, cw in pairs:
        if bw == 1 and cw == 1:
            both_win += 1
        elif bw == 0 and cw == 1:
            cand_only += 1
        elif bw == 1 and cw == 0:
            base_only += 1
        else:
            both_loss += 1
    n = len(pairs)
    base_wins = both_win + base_only
    cand_wins = both_win + cand_only
    base_wr = round(100.0 * base_wins / n, 2) if n else 0.0
    cand_wr = round(100.0 * cand_wins / n, 2) if n else 0.0
    return {
        "n": n,
        "base_wins": base_wins,
        "base_wr_pct": base_wr,
        "base_wilson90": list(wilson90(base_wins, n)),
        "cand_wins": cand_wins,
        "cand_wr_pct": cand_wr,
        "cand_wilson90": list(wilson90(cand_wins, n)),
        "delta_pp": round(cand_wr - base_wr, 2),
        "mcnemar_p_two_sided": exact_mcnemar_p(cand_only, base_only),
        "contingency": {
            "both_win": both_win,
            "cand_only": cand_only,
            "base_only": base_only,
            "both_loss": both_loss,
        },
    }


def compare_rows(
    base_rows: Sequence[Mapping[str, Any]],
    cand_rows: Sequence[Mapping[str, Any]],
    *,
    regression_delta_pp: float = -10.0,
    regression_min_n: int = 5,
    base_label: str = "baseline",
    cand_label: str = "candidate",
) -> dict[str, Any]:
    """Compare baseline and candidate rows paired strictly by ``(seed, seat)``."""
    base_map: dict[tuple[int, int], Mapping[str, Any]] = {}
    cand_map: dict[tuple[int, int], Mapping[str, Any]] = {}
    for r in base_rows:
        k = _valid_pair_key(r)
        if k in base_map:
            raise ValueError(f"duplicate (seed, seat) key in {base_label}: {k}")
        base_map[k] = r
    for r in cand_rows:
        k = _valid_pair_key(r)
        if k in cand_map:
            raise ValueError(f"duplicate (seed, seat) key in {cand_label}: {k}")
        cand_map[k] = r

    base_only_keys = sorted(set(base_map) - set(cand_map))
    cand_only_keys = sorted(set(cand_map) - set(base_map))
    shared_keys = sorted(set(base_map) & set(cand_map))

    base_errors = sum(1 for r in base_rows if r.get("error") is not None)
    cand_errors = sum(1 for r in cand_rows if r.get("error") is not None)

    pair_warnings: list[str] = []
    base_pool_shas = sorted({str(r["pool_sha256"]) for r in base_rows if r.get("pool_sha256")})
    cand_pool_shas = sorted({str(r["pool_sha256"]) for r in cand_rows if r.get("pool_sha256")})
    pool_sha_mismatch = False
    if base_pool_shas and cand_pool_shas and base_pool_shas != cand_pool_shas:
        pool_sha_mismatch = True
        msg = f"pool_sha256 mismatch: base={base_pool_shas} cand={cand_pool_shas}"
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        pair_warnings.append(msg)

    paired_valid: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    for k in shared_keys:
        br, cr = base_map[k], cand_map[k]
        if _is_valid_game(br) and _is_valid_game(cr):
            _check_pair_metadata(k, br, cr)
            paired_valid.append((br, cr))

    n = len(paired_valid)
    all_pairs: list[tuple[int, int]] = []
    by_arch: dict[str, list[tuple[int, int]]] = defaultdict(list)
    by_seat: dict[int, list[tuple[int, int]]] = defaultdict(list)
    base_ticks: list[int] = []
    cand_ticks: list[int] = []
    base_ot = cand_ot = 0

    for br, cr in paired_valid:
        bw = 1 if int(br["win"]) == 1 else 0
        cw = 1 if int(cr["win"]) == 1 else 0
        all_pairs.append((bw, cw))
        arch = str(br.get("opp_archetype") or cr.get("opp_archetype") or "Unknown")
        by_arch[arch].append((bw, cw))
        by_seat[int(br["seat"])].append((bw, cw))
        base_ticks.append(int(br.get("ticks", 0) or 0))
        cand_ticks.append(int(cr.get("ticks", 0) or 0))
        base_ot += 1 if br.get("overtime") else 0
        cand_ot += 1 if cr.get("overtime") else 0

    ov_stats = _pair_stats(all_pairs)
    arch_rows: list[dict[str, Any]] = []
    regressions: list[str] = []
    for arch in sorted(by_arch):
        ps = _pair_stats(by_arch[arch])
        flagged = ps["n"] >= regression_min_n and ps["delta_pp"] <= regression_delta_pp
        if flagged:
            regressions.append(arch)
        arch_rows.append({
            "archetype": arch,
            "n": ps["n"],
            "base_wins": ps["base_wins"],
            "base_wr_pct": ps["base_wr_pct"],
            "cand_wins": ps["cand_wins"],
            "cand_wr_pct": ps["cand_wr_pct"],
            "delta_pp": ps["delta_pp"],
            "mcnemar_p_two_sided": ps["mcnemar_p_two_sided"],
            "contingency": ps["contingency"],
            "regression_flagged": flagged,
        })

    seat_summary = {
        str(seat): _pair_stats(by_seat.get(seat, []))
        for seat in sorted({0, 1, *by_seat.keys()})
    }

    return {
        "labels": {"base": base_label, "cand": cand_label},
        "paired_n": n,
        "unpaired_base_keys": len(base_only_keys),
        "unpaired_cand_keys": len(cand_only_keys),
        "errors": {"base": base_errors, "cand": cand_errors},
        "pool_sha256_mismatch": pool_sha_mismatch,
        "warnings": pair_warnings,
        "overall": {
            "base_wins": ov_stats["base_wins"],
            "base_wr_pct": ov_stats["base_wr_pct"],
            "base_wilson90": ov_stats["base_wilson90"],
            "cand_wins": ov_stats["cand_wins"],
            "cand_wr_pct": ov_stats["cand_wr_pct"],
            "cand_wilson90": ov_stats["cand_wilson90"],
            "delta_pp": ov_stats["delta_pp"],
            "mcnemar_p_two_sided": ov_stats["mcnemar_p_two_sided"],
            "contingency": ov_stats["contingency"],
            "mean_ticks": {
                "base": round(sum(base_ticks) / n, 1) if n else 0.0,
                "cand": round(sum(cand_ticks) / n, 1) if n else 0.0,
            },
            "overtime_n": {"base": base_ot, "cand": cand_ot},
        },
        "by_seat": seat_summary,
        "proof_summary": {
            "base": _summarize_proof([p[0] for p in paired_valid]),
            "cand": _summarize_proof([p[1] for p in paired_valid]),
        },
        "per_archetype": arch_rows,
        "flagged_regressions": regressions,
        "governance_note": (
            "Paired sim-vs-sim diagnostic only (R1 LIVE_ONLY_GATES: live games remain "
            "the promotion gate)."
        ),
    }


def render_markdown(report: Mapping[str, Any]) -> str:
    ov = report["overall"]
    ct = ov["contingency"]
    bl = report["labels"]["base"]
    cl = report["labels"]["cand"]
    lines = [
        f"# Stage-3 Paired Comparison: {cl} vs {bl}",
        "",
        f"- Paired games: **{report['paired_n']}** "
        f"(unpaired base={report['unpaired_base_keys']}, cand={report['unpaired_cand_keys']}; "
        f"errors base={report['errors']['base']}, cand={report['errors']['cand']})",
        f"- **{bl}**: {ov['base_wins']}/{report['paired_n']} = **{ov['base_wr_pct']:.2f}%** "
        f"(Wilson90 {ov['base_wilson90']})",
        f"- **{cl}**: {ov['cand_wins']}/{report['paired_n']} = **{ov['cand_wr_pct']:.2f}%** "
        f"(Wilson90 {ov['cand_wilson90']})",
        f"- **Delta**: **{ov['delta_pp']:+.2f} pp** | "
        f"McNemar exact p = **{ov['mcnemar_p_two_sided']}** | "
        f"pairs (bothW={ct['both_win']}, candOnly={ct['cand_only']}, "
        f"baseOnly={ct['base_only']}, bothL={ct['both_loss']})",
        f"- Flagged regressions: "
        f"{', '.join(report['flagged_regressions']) if report['flagged_regressions'] else 'none'}",
    ]
    for w in report.get("warnings") or ():
        lines.append(f"- **WARNING**: {w}")
    by_seat = report.get("by_seat") or {}
    if by_seat:
        lines.extend([
            "",
            "## Seat-stratified summary",
            "",
            "| Seat | n | Base WR | Cand WR | Δ pp | McNemar p |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for seat_key in sorted(by_seat):
            sr = by_seat[seat_key]
            lines.append(
                f"| seat={seat_key} | {sr['n']} | {sr['base_wr_pct']:.1f}% | "
                f"{sr['cand_wr_pct']:.1f}% | {sr['delta_pp']:+.1f} | {sr['mcnemar_p_two_sided']:.6f} |"
            )
    lines.extend([
        "",
        "## Per-archetype breakdown",
        "",
        "| Archetype | n | Base WR | Cand WR | Δ pp | McNemar p | Flag |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    for r in report["per_archetype"]:
        flag = "REGR" if r["regression_flagged"] else ""
        lines.append(
            f"| {r['archetype']} | {r['n']} | {r['base_wr_pct']:.1f}% | "
            f"{r['cand_wr_pct']:.1f}% | {r['delta_pp']:+.1f} | "
            f"{r.get('mcnemar_p_two_sided', 1.0):.6f} | {flag} |"
        )
    lines.extend(["", f"_{report['governance_note']}_", ""])
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Paired Stage-3 rows.jsonl comparison")
    p.add_argument("--base", required=True, help="Baseline rows.jsonl (e.g. r3)")
    p.add_argument("--cand", required=True, help="Candidate rows.jsonl")
    p.add_argument("--base-label", default="r3_baseline")
    p.add_argument("--cand-label", default="stage3_cand")
    p.add_argument("--out-json", default=None)
    p.add_argument("--out-md", default=None)
    args = p.parse_args(argv)

    rep = compare_rows(
        load_rows_jsonl(args.base),
        load_rows_jsonl(args.cand),
        base_label=args.base_label,
        cand_label=args.cand_label,
    )
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    md = render_markdown(rep)
    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
