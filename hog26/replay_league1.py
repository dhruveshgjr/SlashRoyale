"""League-1 verification: replay recorded matches through the live stack.

Feeds each recorded match JSONL (``artifacts/matches/matches/<id>.jsonl``)
through the exact live ordering used by ``hog26.play_live``::

    tapper.apply_virtual_elixir(frame)   # fold the pending ability cost in
    play = bridge.step(frame)            # FirstLight brain decides
    tapper.on_frame(frame, bridge)       # tactical/brain Hero tap for next tick

and reports the League-1 gates per match:

* ``alias_fallbacks`` / ``unknown_cards`` (Fix 2: no unrecognized live form)
* Hero triggers below the 5.5 elixir floor, or from the removed
  ``ready:timeout`` fallback (Fix 1.1/1.2)
* plays the phone could not pay for once the ability cost is accounted for
  (Fix 1.3: post-tap Fireball/Cannon refusals)

    .venv/bin/python -m hog26.replay_league1 --bot everlight
    .venv/bin/python -m hog26.replay_league1 --bot everlight --gate
    .venv/bin/python -m hog26.replay_league1 --bot everlight --no-virtual-elixir
"""

from __future__ import annotations

import argparse
import base64
import json
from collections import Counter
from pathlib import Path

import msgspec
from royaleviser.model import Frame

from .firstlight_bridge import FirstLightBridge
from .hero_ability import ABILITY_ELIXIR_COST, MIN_ELIXIR, HeroAbilityTapper

DEFAULT_MATCHES = ",".join(
    f"M20261215T{stamp}_92873_{idx:04d}.jsonl"
    for stamp, idx in (
        ("151124", 4), ("152954", 8), ("153639", 10), ("154059", 11),
    )
)
MATCH_DIR = Path("artifacts/matches/matches")


def load_frames(path: Path) -> list[Frame]:
    frames: list[Frame] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = msgspec.json.decode(line.encode())
        if obj.get("kind") != "frame":
            continue
        frames.append(msgspec.msgpack.decode(base64.b64decode(obj["msgpack_b64"]), type=Frame))
    return frames


def resolve_paths(spec: str) -> list[Path]:
    out: list[Path] = []
    for part in [p.strip() for p in spec.split(",") if p.strip()]:
        path = Path(part)
        if path.is_file():
            out.append(path)
            continue
        base = path if path.is_absolute() else MATCH_DIR / path.name
        hit = sorted(base.parent.glob(base.name))
        out.extend(h for h in hit if h.is_file())
    return out


def own_team(frame: Frame) -> int:
    for p in frame.players:
        if "Musketeer" in {str(c) for c in (p.deck or [])}:
            return int(p.team)
    return 0


def recorded_refusals(path: Path) -> list[dict]:
    """Plays the phone refused in the recorded match (ground truth)."""
    pending: dict[int, dict] = {}
    out: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = msgspec.json.decode(line.encode())
        kind = obj.get("kind")
        if kind == "play":
            pending[int(obj["id"])] = obj
        elif kind == "play_result" and not obj.get("ok"):
            pl = pending.get(int(obj.get("id", -1)), {})
            out.append({"id": int(obj.get("id", -1)), "tick": pl.get("tick"),
                        "card": pl.get("card"), "reason": str(obj.get("reason") or "")})
    return out


def card_cost(bridge: FirstLightBridge, name: str) -> float:
    cid = bridge._fl_card_id(name)
    spec = bridge.specs.get(int(cid)) if cid is not None else None
    return float((spec or {}).get("cost") or 0.0)


def replay(path: Path, bridge: FirstLightBridge, *, hero_mode: str,
           virtual_elixir: bool) -> dict:
    frames = load_frames(path)
    team = own_team(frames[0]) if frames else 0
    tapper: HeroAbilityTapper | None = None
    if hero_mode != "off":
        tapper = HeroAbilityTapper(mode=hero_mode, runner=lambda _cmd: None,
                                   log=lambda _m: None)
        tapper.set_in_battle(False)
        tapper.set_in_battle(True)
    bridge.reset()
    stats0 = Counter(bridge.stats)
    plays: list[dict] = []
    unaffordable: list[dict] = []
    window_plays: list[dict] = []
    for frame in frames:
        wire = int(frame.players[team].elixir_milli)
        # The tapper always tracks its pending-ability window (so the
        # affordability audit below is the same in both runs); only the
        # pre-fix run hands the undebited balance to the brain.
        pending = int(tapper.apply_virtual_elixir(frame)) if tapper is not None else 0
        ded = pending if virtual_elixir else 0
        if tapper is not None and not virtual_elixir:
            frame.players[team].elixir_milli = wire
        play = bridge.step(frame)
        if play is not None:
            cost = card_cost(bridge, str(play.card))
            avail = (wire - pending) / 1000.0
            rec = {"tick": int(play.tick), "card": str(play.card), "cost": cost,
                   "wire_elixir": wire / 1000.0, "available": round(avail, 3),
                   "deducted": ded}
            plays.append(rec)
            if pending:
                window_plays.append(dict(rec))
            if cost > avail + 1e-6:
                unaffordable.append(rec)
        if tapper is not None and not frame.game_over:
            tapper.on_frame(frame, bridge)
    diff = {k: int(v) - int(stats0.get(k, 0)) for k, v in bridge.stats.items()
            if int(v) - int(stats0.get(k, 0))}
    triggers = list(tapper.triggers) if tapper is not None else []
    reasons = Counter(str(e["reason"]).split(":", 1)[0] for e in triggers)
    min_elixir = min((float(e["elixir"]) for e in triggers), default=None)
    return {
        "file": path.name,
        "frames": len(frames),
        "team": team,
        "plays": len(plays),
        "play_cards": dict(Counter(p["card"] for p in plays)),
        "play_ticks": [[p["tick"], p["card"], p["cost"], p["wire_elixir"], p["available"]]
                       for p in plays],
        "dropped_entities": len(bridge._dropped_uids),
        "unknown_cards": dict(bridge._dropped_names),
        "alias_fallbacks": int(diff.get("alias_fallbacks", 0)),
        "step_exceptions": int(diff.get("step_exceptions", 0)),
        "act_failures": int(diff.get("act_failures", 0)),
        "visual_dummies_ignored": int(diff.get("visual_dummies_ignored", 0)),
        "hero": {
            "triggers": len(triggers),
            "trigger_ticks": [int(e["tick"]) for e in triggers][:20],
            "reasons": dict(reasons),
            "ready_timeout": int(reasons.get("ready", 0)),
            "min_elixir": min_elixir,
            "below_floor": [e for e in triggers if float(e["elixir"]) < MIN_ELIXIR],
        },
        "unaffordable_plays": unaffordable,
        "window_plays": window_plays,
        "recorded_refusals": recorded_refusals(path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bot", default="everlight")
    parser.add_argument("--matches", default=DEFAULT_MATCHES,
                        help="comma list of match JSONL paths / globs (each file = one match)")
    parser.add_argument("--hero-mode", default="tactical", choices=("tactical", "auto", "brain", "off"))
    parser.add_argument("--gate-bias", type=float, default=0.50,
                        help="FirstLight ACT gate bias (play_live --fl-gate-bias, League 1 = 0.50)")
    parser.add_argument("--sample", action="store_true", help="stochastic FL decode")
    parser.add_argument("--no-virtual-elixir", action="store_true",
                        help="replay the pre-fix behaviour (brain sees the undebited balance)")
    parser.add_argument("--gate", action="store_true", help="exit non-zero on any League-1 gate")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)

    paths = resolve_paths(args.matches)
    if not paths:
        print(f"no match files matched {args.matches!r}")
        return 2
    bridge = FirstLightBridge(args.bot, gate_bias=args.gate_bias, sample=args.sample)
    results: list[dict] = []
    try:
        for path in paths:
            rec = replay(path, bridge, hero_mode=args.hero_mode,
                         virtual_elixir=not args.no_virtual_elixir)
            rec["gate"] = {
                "alias_fallbacks": rec["alias_fallbacks"] == 0,
                "unknown_cards": rec["unknown_cards"] == {},
                "dropped_entities": rec["dropped_entities"] == 0,
                "ready_timeout": rec["hero"]["ready_timeout"] == 0,
                "elixir_floor": (rec["hero"]["min_elixir"] is None
                                 or rec["hero"]["min_elixir"] >= MIN_ELIXIR),
                "step_exceptions": rec["step_exceptions"] == 0,
                "affordable": rec["unaffordable_plays"] == [],
            }
            rec["passed"] = all(rec["gate"].values())
            results.append(rec)
            h = rec["hero"]
            failed = [k for k, v in rec["gate"].items() if not v]
            print(
                f"{rec['file']}: frames={rec['frames']} plays={rec['plays']} "
                f"fallbacks={rec['alias_fallbacks']} unknown={rec['unknown_cards']} "
                f"dropped={rec['dropped_entities']} exc={rec['step_exceptions']} "
                f"hero_triggers={h['triggers']} min_elixir={h['min_elixir']} "
                f"ready_timeout={h['ready_timeout']} "
                f"unaffordable={len(rec['unaffordable_plays'])} "
                f"in_window={len(rec['window_plays'])} "
                f"visual_dummies={rec['visual_dummies_ignored']} "
                f"{'PASS' if rec['passed'] else 'FAIL ' + str(failed)}",
                flush=True,
            )
            for bad in rec["unaffordable_plays"][:6]:
                print(f"    unpaid play: {bad}", flush=True)
            for win in rec["window_plays"][:6]:
                print(f"    post-tap play: {win}", flush=True)
    finally:
        bridge.close()
    totals = {
        "matches": len(results),
        "fallbacks": sum(r["alias_fallbacks"] for r in results),
        "unknown_cards": sum(len(r["unknown_cards"]) for r in results),
        "ready_timeout": sum(r["hero"]["ready_timeout"] for r in results),
        "below_floor": sum(len(r["hero"]["below_floor"]) for r in results),
        "unaffordable": sum(len(r["unaffordable_plays"]) for r in results),
        "dropped": sum(r["dropped_entities"] for r in results),
        "exceptions": sum(r["step_exceptions"] for r in results),
        "failed": sum(0 if r["passed"] else 1 for r in results),
    }
    summary = {
        "bot": args.bot,
        "gate_bias": args.gate_bias,
        "sample": bool(args.sample),
        "hero_mode": args.hero_mode,
        "virtual_elixir": not args.no_virtual_elixir,
        "ability_cost": ABILITY_ELIXIR_COST,
        "min_elixir": MIN_ELIXIR,
        "totals": totals,
        "matches": results,
    }
    print(json.dumps(totals, indent=2))
    out = args.out or (
        f"artifacts/replay_league1{'' if not args.no_virtual_elixir else '_novirtual'}"
        f"{'' if args.hero_mode == 'tactical' else '_' + args.hero_mode}.json"
    )
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    ok = totals["failed"] == 0
    print("LEAGUE-1 GATE:", "PASS" if ok else "FAIL")
    return 0 if (ok or not args.gate) else 1


if __name__ == "__main__":
    raise SystemExit(main())
