"""Ablations for live WAIT-freeze root cause (teacher-forced replay)."""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path

import hog26.firstlight_bridge as fb
from hog26.replay_fl_debug import DebugBridge, load_segments


def run_one(bot: str, seg: dict, *, sample=False, gate_bias=0.0,
            no_hp_scale=False, no_evo_tags=False, no_frame_cycle=False) -> dict:
    bridge = DebugBridge(bot, sample=sample, gate_bias=gate_bias)
    frames = seg["frames"]
    if no_frame_cycle:
        frames = copy.deepcopy(frames)
        for f in frames:
            for p in f.players:
                p.cycle = []
    if no_hp_scale:
        bridge._hp_scale = lambda form, live_max: 1.0  # type: ignore[method-assign]
        fb.TOWER_L11_HP = {}
    if no_evo_tags:
        bridge._form_tags_for = lambda p, d, equipped_evo=None: (0,) * len(d)  # type: ignore[method-assign]
    plays = 0
    try:
        bridge.reset()
        for frame in frames:
            play = bridge.step(frame)
            if play is not None:
                plays += 1
                bridge.sent(True)
        dbg = bridge.debug_log
        rec = sorted(seg["plays"], key=lambda p: p["tick"])
        bounds = [90] + [p["tick"] for p in rec] + [frames[-1].tick]
        gap_pw = []
        for a, b in zip(bounds, bounds[1:]):
            if b - a <= 160:
                continue
            ds = [d for d in dbg if a <= int(d["tick"] or -1) < b]
            gap_pw += [d["p_wait"] for d in ds]
        scalars = [d.get("match_scalars") for d in dbg if d.get("match_scalars")]
        def smean(i):
            vals = [s[i] for s in scalars if len(s) > i]
            return round(sum(vals) / len(vals), 4) if vals else None
        return {
            "decisions": len(dbg),
            "plays": plays,
            "p_wait_mean": round(sum(d["p_wait"] for d in dbg) / max(1, len(dbg)), 4),
            "p_wait_gap_mean": round(sum(gap_pw) / len(gap_pw), 4) if gap_pw else None,
            "frac_wait_argmax": round(sum(d["p_wait"] > 0.5 for d in dbg) / max(1, len(dbg)), 4),
            "scalar_remaining_s_mean": smean(0),
            "scalar_own_elixir_mean": smean(4),
            "scalar_enemy_high_mean": smean(15),
            "scalar_enemy_width_mean": smean(16),
            "scalar_reserved_mean": smean(14),
            "stats": dict(bridge.stats),
        }
    finally:
        bridge.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bot", default="everlight")
    ap.add_argument("--session", default="artifacts/fl_everlight_t1_snapshot.jsonl")
    ap.add_argument("--matches", default="1,3")
    ap.add_argument("--out", default="artifacts/fl_ablations.json")
    args = ap.parse_args()
    segs = load_segments(args.session)
    wanted = [int(x) for x in args.matches.split(",") if x]
    variants = {
        "baseline": {},
        "no_hp_scale": {"no_hp_scale": True},
        "no_evo_tags": {"no_evo_tags": True},
        "no_frame_cycle": {"no_frame_cycle": True},
        "gate_bias_+1.5": {"gate_bias": 1.5},
        "gate_bias_+3": {"gate_bias": 3.0},
        "sample": {"sample": True},
    }
    out: dict = {}
    for mi in wanted:
        seg = segs[mi - 1]
        out[f"match{mi}"] = {}
        for name, kw in variants.items():
            r = run_one(args.bot, seg, **kw)
            out[f"match{mi}"][name] = r
            print(f"match{mi} {name}: plays={r['plays']} p_wait={r['p_wait_mean']} "
                  f"gap_pwait={r['p_wait_gap_mean']} fracWAIT={r['frac_wait_argmax']} "
                  f"enemy_high={r['scalar_enemy_high_mean']} width={r['scalar_enemy_width_mean']}", flush=True)
            # restore tower table after no_hp_scale variant
            fb.TOWER_L11_HP = {"king": 4824.0, "princess_left": 3052.0, "princess_right": 3052.0}
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"report: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
