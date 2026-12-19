"""Split existing ``--record-session`` master JSONL logs into per-match files.

The live bot used to append every frame of every game to one big JSONL.  This
tool converts those logs into the same layout ``--record-matches`` writes::

    artifacts/matches/index.jsonl        one summary line per finished battle
    artifacts/matches/matches/<id>.jsonl frames + plays for each battle
    artifacts/matches/losses/<id>.jsonl  link/copy of the battles we lost

Usage::

    .venv/bin/python scripts/split_sessions.py artifacts/*_live.jsonl
    .venv/bin/python scripts/split_sessions.py artifacts/foo.jsonl --team 0

``--team`` is optional: the script infers our seat **per match** from which
player's hand held the played cards (seats can swap under auto-requeue), and
prints the vote counts. Pass ``--team`` to force a seat if inference is wrong
or a match has no plays.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import msgspec

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # running as a script: make `hog26` importable
    sys.path.insert(0, str(ROOT))

from hog26.firstlight_bridge import MatchRecorder  # noqa: E402
from royaleviser.model import CARDS_JSON, Frame  # noqa: E402


def _card_ids() -> dict[str, int]:
    try:
        data = json.loads(CARDS_JSON.read_text(encoding="utf-8"))
        return {str(k): int(v[0]) for k, v in data.items() if v}
    except Exception:
        return {}


def read_session(path: Path):
    """Yield ``("frame", Frame)`` / ``("play", play)`` in file order."""
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = msgspec.json.decode(line.encode())
        except Exception:
            continue
        kind = obj.get("kind")
        if kind == "frame":
            try:
                frame = msgspec.msgpack.decode(
                    base64.b64decode(obj["msgpack_b64"]), type=Frame
                )
            except Exception:
                continue
            yield "frame", frame
        elif kind == "play":
            yield "play", SimpleNamespace(
                tick=int(obj.get("tick", 0)), card=str(obj.get("card", "")),
                hand_slot=int(obj.get("hand_slot", 0)),
                x=int(obj.get("x", 0)), y=int(obj.get("y", 0)),
            )


def vote_team(play, frame, ids: dict[str, int]) -> int | None:
    """Which seat held the played card in its hand at the decision frame."""
    if frame is None:
        return None
    hands = {int(p.team): list(p.hand or ()) for p in frame.players}

    def held(hand, card: str) -> bool:
        return any(str(v) == card or (isinstance(v, int) and ids.get(card) == v)
                   for v in hand)

    has = [held(hands.get(team, ()), play.card) for team in (0, 1)]
    return (0 if has[0] else 1) if has[0] != has[1] else None


def expand(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if any(c in raw for c in "*?["):
            out.extend(sorted(p.parent.glob(p.name)))
        elif p.is_file():
            out.append(p)
        else:
            print(f"split_sessions: no such file: {p}", file=sys.stderr)
    return out


def split(paths: list[Path], out: str | Path, team: int | None = None) -> int:
    rec = MatchRecorder(out)
    total = 0
    ids = _card_ids()
    for path in paths:
        events = list(read_session(path))
        file_votes: Counter = Counter()
        unknown = 0
        in_battle = False
        votes: Counter = Counter()
        latest = None
        for kind, obj in events:
            if kind == "frame":
                latest = obj
                if not obj.game_over and not in_battle:
                    in_battle = True
                    votes = Counter()
                    rec.start_match()
                    rec.record_frame(obj)
                elif in_battle:
                    rec.record_frame(obj)
                    if obj.game_over:
                        # Seat can change between games under auto-requeue, so
                        # decide our team from THIS battle's plays, not the file.
                        our = (team if team is not None else
                               (votes.most_common(1)[0][0] if votes else None))
                        winner = (
                            "nobody" if our is None or int(obj.winner) not in (0, 1)
                            else ("us" if int(obj.winner) == our else "them")
                        )
                        rec.end_match(winner, crowns=obj.crowns, ticks=obj.tick,
                                      our_team=our, winner_id=int(obj.winner))
                        file_votes.update(votes)
                        unknown += our is None
                        in_battle = False
                        total += 1
            elif kind == "play" and in_battle:
                rec.record_play(obj, frame=latest)
                vote = vote_team(obj, latest, ids)
                if vote is not None:
                    votes[vote] += 1
        rec.close_current()
        note = "" if team is None else f" (team override {team})"
        if unknown:
            note += f", {unknown} match(es) with no plays to classify"
        print(f"{path}: {len(events)} events; inferred seats per match "
              f"{dict(file_votes)}{note}", flush=True)
    rec.close()
    print(f"wrote {total} matches to {rec.root} "
          f"(index {rec.index_path}, losses {rec.loss_dir})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sessions", nargs="+", help="master session JSONL path(s), globs allowed")
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "matches"),
                        help="output root (default: %(default)s)")
    parser.add_argument("--team", type=int, choices=(0, 1), default=None,
                        help="our seat; overrides inferred team")
    args = parser.parse_args(argv)
    return split(expand(args.sessions), args.out, args.team)


if __name__ == "__main__":
    raise SystemExit(main())
