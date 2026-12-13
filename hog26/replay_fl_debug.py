"""Replay live t1 JSONL through the bridge with serve-logits capture.

Teacher-forced: recorded frames (hands/units reflect the recorded plays),
but every model decision is logged with p(WAIT)/p(ACT) and top candidates.

    .venv/bin/python -m hog26.replay_fl_debug --bot everlight
    .venv/bin/python -m hog26.replay_fl_debug --bot everlight --gate-bias 1.0
    .venv/bin/python -m hog26.replay_fl_debug --bot everlight --sample
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import msgspec
from royaleviser.model import Frame

from .firstlight_bridge import FirstLightBridge
from .replay_fl_session import load_matches


def load_segments(path: str) -> list[dict]:
    segs: list[dict] = []
    cur: dict = {"frames": [], "plays": []}
    last = -1
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = msgspec.json.decode(line.encode())
        if obj.get("kind") == "play":
            cur["plays"].append(obj)
            continue
        frame = msgspec.msgpack.decode(base64.b64decode(obj["msgpack_b64"]), type=Frame)
        if int(frame.tick) < last - 100 and cur["frames"]:
            segs.append(cur)
            cur = {"frames": [], "plays": []}
        last = int(frame.tick)
        cur["frames"].append(frame)
    if cur["frames"]:
        segs.append(cur)
    return segs


class DebugBridge(FirstLightBridge):
    def __init__(self, spec: str, *, sample: bool = False, gate_bias: float = 0.0, team=None):
        self._dbg_sample = sample
        self._dbg_gate_bias = gate_bias
        self.debug_log: list[dict] = []
        super().__init__(spec, team=team)

    def _launch(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        server = Path(__file__).with_name("fl_debug_server.py")
        self._proc = subprocess.Popen(
            [sys.executable, str(server), str(self.tree), str(self.checkpoint)],
            cwd=str(self.tree), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1,
        )
        self.stats["launches"] += 1

    def _request(self, payload):
        if payload.get("op") == "act":
            payload = dict(payload)
            if self._dbg_sample:
                payload["sample"] = True
            if self._dbg_gate_bias:
                payload["gate_bias"] = self._dbg_gate_bias
        resp = super()._request(payload)
        if resp and resp.get("debug"):
            resp = dict(resp)
            dbg = dict(resp["debug"])
            dbg["tick"] = payload.get("observation", {}).get("tick")
            dbg["actions"] = resp.get("actions") or []
            self.debug_log.append(dbg)
        return resp


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bot", default="everlight")
    ap.add_argument("--session", default="artifacts/fl_everlight_t1_live.jsonl")
    ap.add_argument("--matches", default="")
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--gate-bias", type=float, default=0.0)
    ap.add_argument("--out", default="artifacts/fl_debug_replay.json")
    args = ap.parse_args()

    segs = load_segments(args.session)
    wanted = {int(x) for x in args.matches.split(",") if x} or set(range(1, len(segs) + 1))
    bridge = DebugBridge(args.bot, sample=args.sample, gate_bias=args.gate_bias)
    results: list[dict] = []
    try:
        for idx, seg in enumerate(segs, start=1):
            if idx not in wanted:
                continue
            bridge.reset()
            bridge.debug_log = []
            stats0 = Counter(bridge.stats)
            plays: list[dict] = []
            for frame in seg["frames"]:
                play = bridge.step(frame)
                if play is not None:
                    plays.append({"tick": int(play.tick), "card": str(play.card),
                                  "x": int(play.x), "y": int(play.y)})
                    bridge.sent(True)
            diff = {k: int(v) - int(stats0.get(k, 0)) for k, v in bridge.stats.items()
                    if int(v) - int(stats0.get(k, 0))}
            rec_plays = sorted(seg["plays"], key=lambda p: p["tick"])
            # gap analysis on recorded plays vs debug decisions
            gaps = []
            bounds = [90] + [p["tick"] for p in rec_plays] + [seg["frames"][-1].tick]
            for a, b in zip(bounds, bounds[1:]):
                if b - a <= 160:
                    continue
                dbg = [d for d in bridge.debug_log if a <= int(d["tick"] or -1) < b]
                if not dbg:
                    continue
                pw = [d["p_wait"] for d in dbg]
                top_cards = Counter()
                for d in dbg:
                    if d["top_candidates"]:
                        top_cards[d["top_candidates"][0]["card_id"]] += 1
                gaps.append({
                    "from": a, "to": b, "ticks": b - a,
                    "decisions": len(dbg),
                    "p_wait_mean": round(sum(pw) / len(pw), 4),
                    "p_wait_min": round(min(pw), 4),
                    "p_wait_max": round(max(pw), 4),
                    "frac_pwait_gt_0.5": round(sum(p > 0.5 for p in pw) / len(pw), 3),
                    "top_candidate_card_ids": {str(k): v for k, v in top_cards.most_common(4)},
                })
            rec = {
                "match": idx,
                "frames": len(seg["frames"]),
                "recorded_plays": len(rec_plays),
                "recorded_cards": dict(Counter(p["card"] for p in rec_plays)),
                "replay_plays": len(plays),
                "replay_cards": dict(Counter(p["card"] for p in plays)),
                "stats_diff": diff,
                "dropped_entities": len(bridge._dropped_uids),
                "unknown_cards": dict(bridge._dropped_names),
                "gaps": gaps,
                "debug_decisions": len(bridge.debug_log),
                "p_wait_all_mean": round(sum(d["p_wait"] for d in bridge.debug_log) / max(1, len(bridge.debug_log)), 4),
            }
            results.append(rec)
            print(f"match {idx}: recorded={len(rec_plays)} replay={len(plays)} "
                  f"acts={len(bridge.debug_log)} stats={diff} dropped={rec['dropped_entities']}", flush=True)
            for g in gaps:
                print(f"  GAP {g['from']}->{g['to']} ({g['ticks']}t) decisions={g['decisions']} "
                      f"p_wait mean={g['p_wait_mean']} min={g['p_wait_min']} frac>0.5={g['frac_pwait_gt_0.5']} "
                      f"top={g['top_candidate_card_ids']}", flush=True)
    finally:
        bridge.close()
    out = {"bot": args.bot, "sample": args.sample, "gate_bias": args.gate_bias, "matches": results}
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"report: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
