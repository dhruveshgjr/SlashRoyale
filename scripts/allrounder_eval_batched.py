"""Batched evaluation runner for all-rounder pools (accurate gym + optional abilities).

Uses the same batched rollout machinery as training (`fe._lockstep_games`) with
argmax agents and V2 in-process bridges (forms/abilities on both seats when
`--abilities both`), avoiding N separate server/worker processes contending for
the GPU/CPU. Writes `rows.jsonl` compatible with `scripts/allrounder_gate_report.py`.

Usage:
  .venv/bin/python scripts/allrounder_eval_batched.py \
    --ckpt artifacts/Everlight_blue_league_r3/best_blue.pt \
    --pool artifacts/path_a/allrounder/rep_eval_red_uc_bc.json \
    --abilities both --chunk 24 --device mps \
    --out artifacts/path_a/allrounder/eval_r3_rep

  --limit N / --start K selects a slice of specs; --opp-ckpt overrides opponent.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hog26 import finetune_everlight as fe
from hog26.league4_sim import DEFAULT_CLIENT, HOG26_HERO_IG, DeckSpec


def _load_model(device: str, path: str) -> torch.nn.Module:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    sd = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
    m = fe.load_model(device, sd)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _make_factory(spec: Mapping[str, Any], seat: int, abilities: bool):
    opp_spec = DeckSpec(
        name=str(spec.get("opp_archetype", "opp")),
        cards=tuple(spec["deck"]),
        evolved=tuple(spec.get("evolved", ()) or ()),
        heroes=tuple(spec.get("heroes", ()) or ()),
    )
    blue = HOG26_HERO_IG if seat == 0 else opp_spec
    red = opp_spec if seat == 0 else HOG26_HERO_IG

    def _build(lane_dms: int):
        from hog26.accurate_gym_v2 import build_accurate_env_v2

        return build_accurate_env_v2(
            blue,
            red,
            client=DEFAULT_CLIENT,
            decision_ms=int(lane_dms),
            ability_buttons=(True if abilities else None),
            randomize_shuffle=True,
        )

    return _build


def _spec_to_lane_spec(spec: Mapping[str, Any], abilities: bool, opp_ckpt_override: str | None) -> dict[str, Any]:
    seat = int(spec["seat"])
    opp_ckpt = str(opp_ckpt_override or spec["opp_ckpt"])
    hog_ev = tuple(HOG26_HERO_IG.evolved)
    hog_he = tuple(HOG26_HERO_IG.heroes)
    opp_ev = tuple(spec.get("evolved", ()) or ())
    opp_he = tuple(spec.get("heroes", ()) or ())
    if seat == 0:
        seat_forms = [(hog_ev, hog_he), (opp_ev, opp_he)]
        deck_pair = [list(HOG26_HERO_IG.cards), list(spec["deck"])]
    else:
        seat_forms = [(opp_ev, opp_he), (hog_ev, hog_he)]
        deck_pair = [list(spec["deck"]), list(HOG26_HERO_IG.cards)]
    key = opp_ckpt
    return {
        "policy_key": key,
        "opp_ckpt": opp_ckpt,
        "opp_gate": float(spec.get("opp_gate", 0.8)),
        "opp_archetype": str(spec.get("opp_archetype", "?")),
        "opp_style": str(spec.get("opp_style", "")),
        "deck_pair": deck_pair,
        "seat_forms": seat_forms,
        "seat": seat,
        "seed": int(spec["seed"]),
        "decision_ms": int(spec.get("decision_ms", 500)),
        "deck": list(spec["deck"]),
        "evolved": list(opp_ev),
        "heroes": list(opp_he),
        "env_factory": _make_factory(spec, seat, abilities),
    }


def run_eval(
    *,
    ckpt: str,
    pool_path: str,
    out_dir: Path,
    abilities: bool,
    chunk: int,
    device: str,
    limit: int | None = None,
    start: int = 0,
    max_sim_seconds: float = 315.0,
    opp_ckpt_override: str | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    specs_all = json.loads(Path(pool_path).read_text(encoding="utf-8"))
    specs_sel = specs_all[start:] if limit is None else specs_all[start : start + int(limit)]
    if not specs_sel:
        raise SystemExit("no specs selected")

    model = _load_model(device, ckpt)
    opp_paths = sorted({str(opp_ckpt_override or s["opp_ckpt"]) for s in specs_sel})
    opp_models = {p: _load_model(device, p) for p in opp_paths}

    rows: list[dict[str, Any]] = []
    t0 = time.monotonic()
    for b0 in range(0, len(specs_sel), int(chunk)):
        batch_specs = specs_sel[b0 : b0 + int(chunk)]
        by_gate: dict[float, list[dict[str, Any]]] = {}
        for s in batch_specs:
            lane_spec = _spec_to_lane_spec(s, abilities, opp_ckpt_override)
            by_gate.setdefault(round(float(lane_spec["opp_gate"]), 4), []).append(lane_spec)
        lanes: list[dict[str, Any]] = []
        for gate in sorted(by_gate):
            kw: dict[str, Any] = dict(
                agent_mode="argmax",
                agent_gate_bias=0.50,
                opp_gate_bias=float(gate),
                capture=False,
                opp_models=opp_models,
                specs=by_gate[gate],
                device=device,
                decision_ms=500,
                max_sim_seconds=float(max_sim_seconds),
                anchor_model=None,
                anchor_shared=False,
                cache_encoded=False,
            )
            if abilities:
                kw["bridge_v2"] = True
            with contextlib.redirect_stdout(io.StringIO()):
                part = fe._lockstep_games(model, **kw)
            lanes.extend(part)
        for lane in lanes:
            won = int(lane.get("won", -1))
            err = None
            if won not in (0, 1):
                err = f"non-terminal end_reason={lane.get('end_reason')}"
            rows.append(
                {
                    "seed": int(lane["seed"]),
                    "seat": int(lane["seat"]),
                    "arm": ckpt,
                    "opp_archetype": str(lane.get("opp_archetype", "?")),
                    "opp_style": str(lane.get("opp_style", "")),
                    "deck": list(lane.get("deck", [])),
                    "evolved": list(lane.get("evolved", [])),
                    "heroes": list(lane.get("heroes", [])),
                    "win": won if won in (0, 1) else None,
                    "error": err,
                    "end_reason": lane.get("end_reason"),
                    "crowns": lane.get("crowns", [0, 0]),
                    "me_ability_plays": dict(lane.get("agent_ability_plays", {}) or {}),
                    "opp_ability_plays": dict(lane.get("opp_ability_plays", {}) or {}),
                    "me_ability_emits": int(sum((lane.get("agent_ability_plays", {}) or {}).values())),
                    "opp_ability_emits": int(sum((lane.get("opp_ability_plays", {}) or {}).values())),
                    "agent_ability_state_ticks": int(lane.get("agent_ability_state_ticks", 0) or 0),
                    "opp_ability_state_ticks": int(lane.get("opp_ability_state_ticks", 0) or 0),
                }
            )
        done = len(rows)
        elapsed = time.monotonic() - t0
        wins = sum(1 for r in rows if r.get("win") == 1)
        print(
            f"[batched-eval] {done}/{len(specs_sel)} ({elapsed:.0f}s, {elapsed/max(1,done):.1f}s/game) "
            f"wins={wins} wr={100.0*wins/max(1,done):.2f}% last_batch_errors={sum(1 for r in rows[-len(lanes):] if r['error'])}",
            flush=True,
        )

    (out_dir / "rows.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=False) + "\n" for r in rows), encoding="utf-8"
    )
    valid = [r for r in rows if r.get("error") is None and r.get("win") is not None]
    wins = sum(int(r["win"]) for r in valid)
    n = len(valid)
    # Aggregate ability activity
    me_ab = Counter()
    opp_ab = Counter()
    for r in valid:
        me_ab.update(r.get("me_ability_plays") or {})
        opp_ab.update(r.get("opp_ability_plays") or {})
    summary = {
        "config": {
            "ckpt": str(Path(ckpt).resolve()),
            "pool": str(Path(pool_path).resolve()),
            "abilities": "both" if abilities else "off",
            "chunk": int(chunk),
            "device": device,
            "limit": limit,
            "start": start,
        },
        "counts": {"expected": len(specs_sel), "completed": n, "errors": len(rows) - n},
        "wall_seconds": round(time.monotonic() - t0, 1),
        "pooled": {
            "n": n,
            "wins": wins,
            "wr_pct": round(100.0 * wins / max(1, n), 2),
            "overtime_n": sum(1 for r in valid if r.get("overtime")),
        },
        "ability_totals": {
            "me": dict(sorted(me_ab.items())),
            "opp": dict(sorted(opp_ab.items())),
            "games_with_me_ability": sum(1 for r in valid if sum((r.get("me_ability_plays") or {}).values()) > 0),
            "games_with_opp_ability": sum(1 for r in valid if sum((r.get("opp_ability_plays") or {}).values()) > 0),
            "games_with_me_state": sum(1 for r in valid if int(r.get("agent_ability_state_ticks", 0)) > 0),
            "games_with_opp_state": sum(1 for r in valid if int(r.get("opp_ability_state_ticks", 0)) > 0),
        },
    }
    (out_dir / "eval.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[batched-eval] wrote {out_dir/'rows.jsonl'} and eval.json: {summary['pooled']}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--abilities", choices=("off", "both"), default="both")
    ap.add_argument("--chunk", type=int, default=24)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--max-sim-seconds", type=float, default=315.0)
    ap.add_argument("--opp-ckpt", default=None)
    args = ap.parse_args(argv)
    run_eval(
        ckpt=args.ckpt,
        pool_path=args.pool,
        out_dir=Path(args.out),
        abilities=(args.abilities == "both"),
        chunk=int(args.chunk),
        device=args.device,
        limit=args.limit,
        start=args.start,
        max_sim_seconds=float(args.max_sim_seconds),
        opp_ckpt_override=args.opp_ckpt,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
