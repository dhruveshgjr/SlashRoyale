"""Replay a recorded live session through FirstLightBridge (offline).

Splits the JSONL into matches (tick resets), feeds every frame through
``bridge.step`` and reports per match: plays returned, dropped entities,
unknown card names, alias fallbacks, act failures, opponent-deck restarts,
and reaction latency (ticks from first BarrelGoblin sighting to the next
bridge play).

    .venv/bin/python -m hog26.replay_fl_session --bot everlight
    .venv/bin/python -m hog26.replay_fl_session --bot everlight --hide-opp-deck --matches 2
"""

from __future__ import annotations

import argparse
import base64
import copy
import json
from collections import Counter
from pathlib import Path

import msgspec
from royaleviser.model import Frame

from .firstlight_bridge import FirstLightBridge


def load_matches(path: str) -> list[list[Frame]]:
    matches: list[list[Frame]] = []
    cur: list[Frame] = []
    last = -1
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = msgspec.json.decode(line.encode())
        if obj.get("kind") != "frame":
            continue
        frame = msgspec.msgpack.decode(base64.b64decode(obj["msgpack_b64"]), type=Frame)
        if int(frame.tick) < last - 100 and cur:
            matches.append(cur)
            cur = []
        last = int(frame.tick)
        cur.append(frame)
    if cur:
        matches.append(cur)
    return matches


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bot", default="everlight")
    parser.add_argument("--gate-bias", type=float, default=None,
                        help="FirstLight ACT-gate logit bias (e.g. 0.50)")
    parser.add_argument("--anti-leak-ticks", type=int, default=40,
                        help="consecutive full-elixir frames before overriding WAIT (0 disables)")
    parser.add_argument("--session", default="artifacts/fl_everlight_session.jsonl")
    parser.add_argument("--matches", default="", help="comma list, 1-based; empty = all")
    parser.add_argument("--hide-opp-deck", action="store_true",
                        help="simulate ladder: hide opponent deck/elixir from frames")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    matches = load_matches(args.session)
    wanted = {int(x) for x in args.matches.split(",") if x} or set(range(1, len(matches) + 1))
    bridge = FirstLightBridge(args.bot, gate_bias=args.gate_bias,
                              anti_leak_ticks=int(args.anti_leak_ticks))
    results: list[dict] = []
    try:
        for idx, frames in enumerate(matches, start=1):
            if idx not in wanted:
                continue
            if args.hide_opp_deck:
                from royalebot.bridge import Bridge

                own_team = Bridge.detect_team(frames[0])
                frames = copy.deepcopy(frames)
                for f in frames:
                    for p in f.players:
                        if int(p.team) != int(own_team):
                            p.deck_known = False
                            p.deck = []
                            p.elixir_known = False
            bridge.reset()
            stats0 = Counter(bridge.stats)
            plays: list[dict] = []
            barrel_first: int | None = None
            barrel_reaction: int | None = None
            for frame in frames:
                if barrel_first is None and any(
                    str(u.name) == "BarrelGoblin" for u in frame.units
                ):
                    barrel_first = int(frame.tick)
                play = bridge.step(frame)
                if play is not None:
                    plays.append({"tick": int(play.tick), "card": str(play.card),
                                  "slot": int(play.hand_slot), "x": int(play.x), "y": int(play.y)})
                    if barrel_first is not None and barrel_reaction is None and int(play.tick) >= barrel_first:
                        barrel_reaction = int(play.tick) - barrel_first
            diff = {k: int(v) - int(stats0.get(k, 0)) for k, v in bridge.stats.items()
                    if int(v) - int(stats0.get(k, 0))}
            rec = {
                "match": idx,
                "frames": len(frames),
                "plays": len(plays),
                "play_cards": dict(Counter(p["card"] for p in plays)),
                "dropped_entities": len(bridge._dropped_uids),
                "unknown_cards": dict(bridge._dropped_names),
                "alias_fallbacks": int(diff.get("alias_fallbacks", 0)),
                "bottle_nominal_hp": int(diff.get("bottle_nominal_hp", 0)),
                "act_failures": int(diff.get("act_failures", 0)),
                "step_exceptions": int(diff.get("step_exceptions", 0)),
                "opp_deck_restarts": int(diff.get("opp_deck_restarts", 0)),
                "opp_unknown_deck_plays": int(diff.get("opp_unknown_deck_plays", 0)),
                "hand_substituted": int(diff.get("hand_substituted", 0)),
                "pending_timeouts": int(diff.get("pending_timeouts", 0)),
                "barrel_first_tick": barrel_first,
                "barrel_reaction_ticks": barrel_reaction,
                "stats_diff": diff,
            }
            results.append(rec)
            print(
                f"match {idx}: frames={rec['frames']} plays={rec['plays']} "
                f"dropped={rec['dropped_entities']} unknown={rec['unknown_cards']} "
                f"fallbacks={rec['alias_fallbacks']} act_fail={rec['act_failures']} "
                f"exc={rec['step_exceptions']} restarts={rec['opp_deck_restarts']} "
                f"barrel_reaction={barrel_reaction}t",
                flush=True,
            )
    finally:
        bridge.close()
    summary = {
        "bot": args.bot,
        "hide_opp_deck": bool(args.hide_opp_deck),
        "matches": results,
        "totals": {
            "plays": sum(r["plays"] for r in results),
            "dropped_entities": sum(r["dropped_entities"] for r in results),
            "alias_fallbacks": sum(r["alias_fallbacks"] for r in results),
            "act_failures": sum(r["act_failures"] for r in results),
            "step_exceptions": sum(r["step_exceptions"] for r in results),
            "opp_deck_restarts": sum(r["opp_deck_restarts"] for r in results),
        },
    }
    print(json.dumps(summary["totals"], indent=2))
    out = args.out or f"artifacts/replay_{args.bot.replace(':', '_')}{'_hideopp' if args.hide_opp_deck else ''}.json"
    Path(out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    ok = (
        summary["totals"]["dropped_entities"] == 0
        and summary["totals"]["act_failures"] == 0
        and summary["totals"]["step_exceptions"] == 0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
