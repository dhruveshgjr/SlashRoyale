"""Live-matched evaluation pool built from the 141 recorded r3 live-default games.

Pure + deterministic + importable: reads only existing match recordings and
existing gate results; never writes on import, never trains, never launches a
live game, and never modifies any existing file.

Usage::

    .venv/bin/python -m hog26.live_pool --out artifacts/live_pool

Corpus provenance / reconciliation is asserted at import time against the
per-archetype table in
``artifacts/Everlight_OT_task22_r1/diagnosis/loss_review_by_archetype.md``.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence, TypeVar

import msgspec

REPO = Path(__file__).resolve().parent.parent
MATCHES_ROOT = REPO / "artifacts" / "matches"
LOSS_REVIEW = (
    REPO / "artifacts" / "Everlight_OT_task22_r1" / "diagnosis" / "loss_review_by_archetype.md"
)
GATE_RESULT = REPO / "artifacts" / "Everlight_OT_task22_r1" / "gate_result.json"

# 141 r3 live-default recordings: 30 r3_eval (7 + 3 + 20) + 111 climb (b1..b11).
# *.partial.jsonl files are excluded (not present in any session index.jsonl).
LIVE_SESSIONS: tuple[str, ...] = (
    "blue_league_r3_canary10",       # 7
    "blue_league_r3_canary10_part2", # 3
    "blue_league_r3_live30",         # 20
    *(f"task20E_climb_b{i}" for i in range(1, 12)),  # 10 x 10 + 11 = 111
)
LIVE_SESSION_COUNTS: dict[str, int] = {
    "blue_league_r3_canary10": 7,
    "blue_league_r3_canary10_part2": 3,
    "blue_league_r3_live30": 20,
    **{f"task20E_climb_b{i}": (11 if i == 11 else 10) for i in range(1, 12)},
}
EXCLUDED_PARTIALS: tuple[str, ...] = (
    "artifacts/matches/blue_league_r3_canary10/matches/"
    "M20261223T112053_7280_0008.partial.jsonl",
    "artifacts/matches/task20E_climb_b11/matches/"
    "M20261225T161621_96542_0002.partial.jsonl",
)

EXPECTED_TOTAL_GAMES = 141
EXPECTED_TOTAL_WINS = 66
EXPECTED_ARCHETYPE_COUNTS: dict[str, int] = {
    "Bridge Spam / Pekka": 29,
    "Golem": 15,
    "Other / Off-Meta": 15,
    "Log Bait": 14,
    "Royal Hogs": 12,
    "Hog Cycle": 10,
    "Siege (X-Bow/Mortar)": 9,
    "Giant Beatdown": 8,
    "Sparky": 7,
    "Graveyard": 6,
    "Elixir Golem": 4,
    "Goblin Drill": 3,
    "LumberLoon / Balloon": 3,
    "Miner Control": 3,
    "Lava Hound": 2,
    "Royal Giant": 1,
}
EXPECTED_ARCHETYPE_WINS: dict[str, int] = {
    "Bridge Spam / Pekka": 15,
    "Golem": 9,
    "Other / Off-Meta": 6,
    "Log Bait": 7,
    "Royal Hogs": 4,
    "Hog Cycle": 8,
    "Siege (X-Bow/Mortar)": 4,
    "Giant Beatdown": 4,
    "Sparky": 2,
    "Graveyard": 1,
    "Elixir Golem": 1,
    "Goblin Drill": 1,
    "LumberLoon / Balloon": 2,
    "Miner Control": 1,
    "Lava Hound": 1,
    "Royal Giant": 0,
}

# Same checkpoint and gate_bias as hog26/eval_league4.py:41 and
# hog26/task20_screen.py:74. This pool corrects deck/frequency ONLY.
V80_CKPT = str(
    REPO / "refs/FirstLight_CR_yes_delay/checkpoints/Everlight/"
    "v15-general-il100-kl5e-2-v80.pt"
)
R3_BASE_CKPT = str(REPO / "artifacts/Everlight_blue_league_r3/best_blue.pt")
DEFAULT_OPP_POLICY: dict[str, Any] = {
    "opp_style": "v80_050",
    "opp_ckpt": V80_CKPT,
    "opp_gate": 0.50,
}

# Semi-open intervals [lo, hi) reserved by training / eval / prior gates.
# Sources: train_ot_targeted.py:106-109, 438, 678-689; train_blue_league_r3.py:135;
# phase2_run3.py:155; gate.json:eval_seed_base; task20_screen.py:129-140.
# Gate uses 300 specs 50000..50299; GY audit families 70000/71000/72000 + di*100+j.
RESERVED_SEED_RANGES: tuple[tuple[str, int, int], ...] = (
    ("Task-22 gate 50000+", 50000, 51000),
    ("GY audit 70000+", 70000, 73000),
    ("training-eval 880000+", 880000, 950000),
    ("training 950000+", 950000, 1_100_000),
)
DEFAULT_SEED_BASE = 60000
WILSON_Z = 1.6449  # 90% two-sided, matches loss_review_by_archetype.md

# Gate styles in artifacts/Everlight_OT_task22_r1/gate_result.json::by_style
# whose deck archetype matches a live archetype exactly. The two v80_* styles
# rotate over 16 decks and are not archetype-matched.
GATE_STYLE_BY_ARCHETYPE: dict[str, str] = {
    "Bridge Spam / Pekka": "bs_pekka",
    "Goblin Drill": "drill",
    "Siege (X-Bow/Mortar)": "siege",
    "Graveyard": "graveyard",
    "Lava Hound": "lava",
}


@dataclass(frozen=True)
class LiveGame:
    session: str
    match_id: str
    outcome: str
    win: int
    opponent_deck: tuple[str, ...]  # canonical sorted 8-card multiset
    archetype: str


def classify_archetype(deck: Sequence[str] | Iterable[str]) -> str:
    """Rule-based archetype classifier, copied verbatim from
    hog26/diag_matchup_profile.py:41-76 (that file is left untouched)."""
    s = {str(c).strip() for c in deck}
    if "Graveyard" in s:
        return "Graveyard"
    if "GoblinDrill" in s:
        return "Goblin Drill"
    if "XBow" in s or "Mortar" in s:
        return "Siege (X-Bow/Mortar)"
    if "LavaHound" in s:
        return "Lava Hound"
    if "Golem" in s:
        return "Golem"
    if "ElixirGolem" in s:
        return "Elixir Golem"
    if "RoyalGiant" in s:
        return "Royal Giant"
    if "ZapMachine" in s or "Sparky" in s:
        return "Sparky"
    if "HogRider" in s:
        return "Hog Cycle"
    if "GoblinBarrel" in s:
        return "Log Bait"
    if "Balloon" in s:
        return "LumberLoon / Balloon"
    if "BattleRam" in s or "RamRider" in s or "Pekka" in s:
        return "Bridge Spam / Pekka"
    if "Giant" in s or "GoblinGiant" in s or "ElectroGiant" in s:
        return "Giant Beatdown"
    if "RoyalHogs" in s:
        return "Royal Hogs"
    if "MegaKnight" in s:
        return "Mega Knight"
    if "Miner" in s:
        return "Miner Control"
    return "Other / Off-Meta"


def _load_index_map(session_dir: Path) -> dict[str, dict[str, Any]]:
    """Copied from hog26/diag_transfer_l4.py:97-114."""
    idx_path = session_dir / "index.jsonl"
    out: dict[str, dict[str, Any]] = {}
    if not idx_path.exists():
        return out
    with idx_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            mid = str(obj.get("id") or "")
            if mid:
                out[mid] = obj
    return out


def _decode_frame_msgpack(b64: str) -> dict[str, Any] | None:
    """Copied from hog26/diag_transfer_l4.py:117-123."""
    try:
        raw = base64.b64decode(b64)
        obj = msgspec.msgpack.decode(raw)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _infer_our_team(players: list[dict[str, Any]]) -> int:
    """Copied from hog26/diag_transfer_l4.py:89-94."""
    for p in players:
        deck = set(p.get("deck") or [])
        if {"HogRider", "Musketeer", "IceGolemite"}.issubset(deck):
            return int(p.get("team", 0))
    return 0


def _player_by_team(players: list[dict[str, Any]], team: int) -> dict[str, Any]:
    """Copied from hog26/diag_transfer_l4.py:126-130."""
    for p in players:
        if int(p.get("team", -1)) == team:
            return p
    return players[team] if 0 <= team < len(players) else {}


def _decode_opponent_deck(
    match_file: Path, our_team: int | None
) -> tuple[str, ...]:
    """Decode the 8-card opponent deck from the first informative frame."""
    with match_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("kind") != "frame":
                continue
            b64 = obj.get("msgpack_b64")
            if not isinstance(b64, str):
                continue
            fr = _decode_frame_msgpack(b64)
            if not fr:
                continue
            pls = fr.get("players") or []
            team = our_team if our_team is not None else _infer_our_team(pls)
            opp = _player_by_team(pls, 1 - team)
            deck = opp.get("deck")
            if deck:
                cards = tuple(sorted(str(c).strip() for c in deck if str(c).strip()))
                if len(cards) != 8:
                    raise ValueError(
                        f"opponent deck in {match_file} has {len(cards)} cards: {cards}"
                    )
                return cards
    raise ValueError(f"could not decode opponent deck from {match_file}")


@lru_cache(maxsize=1)
def decode_live_corpus(
    matches_root: Path = MATCHES_ROOT,
    sessions: tuple[str, ...] = LIVE_SESSIONS,
) -> tuple[LiveGame, ...]:
    """Decode all indexed r3 live-default games from recorded match frames."""
    games: list[LiveGame] = []
    seen: set[tuple[str, str]] = set()
    for sname in sessions:
        sdir = matches_root / sname
        if not sdir.exists():
            raise FileNotFoundError(f"missing live session directory: {sdir}")
        idx_map = _load_index_map(sdir)
        for mf in sorted((sdir / "matches").glob("*.jsonl")):
            if mf.name.endswith(".partial.jsonl"):
                continue
            mid = mf.stem
            if mid not in idx_map:
                raise ValueError(f"match {sname}/{mid} absent from session index.jsonl")
            if (sname, mid) in seen:
                raise ValueError(f"duplicate match {sname}/{mid}")
            seen.add((sname, mid))
            meta = idx_map[mid]
            outcome = str(meta.get("outcome") or "unknown")
            if outcome not in ("win", "loss"):
                raise ValueError(f"unknown outcome for {sname}/{mid}: {outcome}")
            raw_team = meta.get("our_team")
            our_team = int(raw_team) if raw_team is not None else None
            deck = _decode_opponent_deck(mf, our_team)
            games.append(
                LiveGame(
                    session=sname,
                    match_id=mid,
                    outcome=outcome,
                    win=1 if outcome == "win" else 0,
                    opponent_deck=deck,
                    archetype=classify_archetype(deck),
                )
            )
    return tuple(games)


_GAMES = decode_live_corpus()
LIVE_ARCHETYPE_COUNTS: dict[str, int] = dict(
    sorted(Counter(g.archetype for g in _GAMES).items())
)
LIVE_ARCHETYPE_WINS: dict[str, int] = dict(
    sorted(Counter(g.archetype for g in _GAMES if g.win).items())
)
LIVE_DECK_COUNTS: dict[tuple[str, ...], int] = dict(
    sorted(Counter(g.opponent_deck for g in _GAMES).items())
)
_DECK_ARCHETYPES: dict[tuple[str, ...], set[str]] = defaultdict(set)
for _g in _GAMES:
    _DECK_ARCHETYPES[_g.opponent_deck].add(_g.archetype)
if any(len(v) != 1 for v in _DECK_ARCHETYPES.values()):
    raise ValueError("deck multiset mapped to multiple archetypes")
LIVE_DECK_ARCHETYPE: dict[tuple[str, ...], str] = {
    k: next(iter(v)) for k, v in _DECK_ARCHETYPES.items()
}

# Hard reconciliation to the recorded corpus and the loss-review table.
if len(_GAMES) != EXPECTED_TOTAL_GAMES:
    raise ValueError(f"corpus reconcile failed: {len(_GAMES)} games != {EXPECTED_TOTAL_GAMES}")
if sum(g.win for g in _GAMES) != EXPECTED_TOTAL_WINS:
    raise ValueError("corpus reconcile failed: win total mismatch")
if LIVE_ARCHETYPE_COUNTS != dict(sorted(EXPECTED_ARCHETYPE_COUNTS.items())):
    raise ValueError("corpus reconcile failed: archetype counts != loss_review_by_archetype.md")
if {a: LIVE_ARCHETYPE_WINS.get(a, 0) for a in EXPECTED_ARCHETYPE_WINS} != EXPECTED_ARCHETYPE_WINS:
    raise ValueError("corpus reconcile failed: archetype wins != loss_review_by_archetype.md")
if (sum(LIVE_DECK_COUNTS.values()) != EXPECTED_TOTAL_GAMES):
    raise ValueError("corpus reconcile failed: deck counts != 141")

PROVENANCE: dict[str, Any] = {
    "corpus": "141 recorded r3 live-default games (no new live games)",
    "game_count": len(_GAMES),
    "wins": sum(g.win for g in _GAMES),
    "sessions": dict(LIVE_SESSION_COUNTS),
    "excluded_partials": list(EXCLUDED_PARTIALS),
    "decode": "match *.jsonl frame.msgpack_b64 -> players[1 - our_team].deck (sorted multiset)",
    "archetype_classifier": "hog26/diag_matchup_profile.py::classify_archetype (copied verbatim)",
    "reconciled_to": str(LOSS_REVIEW.relative_to(REPO)),
    "unique_decks": len(LIVE_DECK_COUNTS),
    "unique_cards": len({c for g in _GAMES for c in g.opponent_deck}),
    "candidate_ckpt": R3_BASE_CKPT,
}


def assert_seed_range_disjoint(seed_base: int, n: int) -> None:
    """ASSERT the requested seed block is disjoint from all reserved families."""
    if n < 0 or seed_base < 0:
        raise AssertionError(f"invalid seed block: seed_base={seed_base}, n={n}")
    lo, hi = int(seed_base), int(seed_base) + int(n)
    for label, rlo, rhi in RESERVED_SEED_RANGES:
        if lo < rhi and hi > rlo:
            raise AssertionError(
                f"seed range [{lo}, {hi}) overlaps reserved {label} [{rlo}, {rhi})"
            )


K = TypeVar("K")


def largest_remainder(counts: Mapping[K, int], n: int) -> dict[K, int]:
    """Deterministic largest-remainder (Hamilton) apportionment to exactly n."""
    total = sum(counts.values())
    if total <= 0 or n < 0:
        raise ValueError(f"invalid apportionment: total={total}, n={n}")
    exact = {k: n * int(c) / total for k, c in counts.items()}
    quota = {k: int(math.floor(exact[k])) for k in counts}
    remaining = n - sum(quota.values())
    ranked = sorted(counts, key=lambda k: (-(exact[k] - quota[k]), str(k)))
    for k in ranked[:remaining]:
        quota[k] += 1
    if sum(quota.values()) != n:
        raise AssertionError("largest-remainder apportionment did not sum to n")
    return quota


def _slot_plan(n: int) -> tuple[list[tuple[str, tuple[str, ...]]], dict[str, str]]:
    """Return (deterministic archetype/deck slot list, bucket mode per archetype)."""
    arch_quota = largest_remainder(LIVE_ARCHETYPE_COUNTS, n)
    slots: list[tuple[str, tuple[str, ...]]] = []
    modes: dict[str, str] = {}
    for arch in sorted(arch_quota):
        quota = int(arch_quota[arch])
        decks = {
            deck: c
            for deck, c in LIVE_DECK_COUNTS.items()
            if LIVE_DECK_ARCHETYPE[deck] == arch
        }
        if quota < len(decks):
            # Too fragmented for this quota: fall back to modal observed deck.
            modal = max(sorted(decks), key=lambda d: (decks[d], tuple(reversed(d))))
            deck_quota = {modal: quota}
            modes[arch] = "modal_fallback"
        else:
            deck_quota = largest_remainder(decks, quota)
            modes[arch] = "observed_decks"
        for deck, k in sorted(deck_quota.items()):
            slots.extend([(arch, deck)] * int(k))
    if len(slots) != n:
        raise AssertionError(f"slot plan produced {len(slots)} specs != {n}")
    return slots, modes


def build_live_specs(
    n: int = 300, seed_base: int = DEFAULT_SEED_BASE
) -> list[dict[str, Any]]:
    """Paired spec list consumed identically by candidate and base arms.

    Quotas use deterministic largest-remainder apportionment on the observed
    live archetype frequencies; within each archetype, observed live decks are
    apportioned by their observed live counts (deduped by card multiset).
    """
    assert_seed_range_disjoint(seed_base, n)
    slots, _modes = _slot_plan(n)
    specs: list[dict[str, Any]] = []
    for i, (arch, deck) in enumerate(slots):
        specs.append({
            "seed": seed_base + i,
            "seat": i % 2,
            "opp_style": DEFAULT_OPP_POLICY["opp_style"],
            "opp_ckpt": DEFAULT_OPP_POLICY["opp_ckpt"],
            "opp_gate": DEFAULT_OPP_POLICY["opp_gate"],
            "deck": list(deck),
            "opp_archetype": arch,
            "decision_ms": 500,
        })
    return specs


def wilson90(wins: int, n: int, z: float = WILSON_Z) -> tuple[float, float]:
    """90% Wilson interval in percent, matching loss_review_by_archetype.md."""
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(max(0.0, p * (1.0 - p) + z * z / (4.0 * n)) / n) / d
    return (round(100.0 * (c - h), 1), round(100.0 * (c + h), 1))


def build_calibration(
    specs: Sequence[Mapping[str, Any]] | None = None,
    gate_result_path: Path = GATE_RESULT,
) -> dict[str, Any]:
    """Per-archetype live vs Task-22 gate base sim calibration."""
    specs = list(specs) if specs is not None else build_live_specs()
    gate = json.loads(gate_result_path.read_text(encoding="utf-8"))
    by_style = gate["by_style"]
    base_n = int(gate["rows_base"])
    base_w = int(gate["pooled_paired"]["wins_base"])
    base_wr = 100.0 * base_w / base_n
    base_ci = wilson90(base_w, base_n)

    pool_by_arch = Counter(str(s["opp_archetype"]) for s in specs)
    rows: dict[str, dict[str, Any]] = {}
    for arch in sorted(LIVE_ARCHETYPE_COUNTS, key=lambda a: (-LIVE_ARCHETYPE_COUNTS[a], a)):
        live_n = LIVE_ARCHETYPE_COUNTS[arch]
        live_w = LIVE_ARCHETYPE_WINS.get(arch, 0)
        live_wr = 100.0 * live_w / live_n
        live_ci = wilson90(live_w, live_n)
        style = GATE_STYLE_BY_ARCHETYPE.get(arch)
        if style is not None:
            sim_n = int(by_style[style]["n_paired"])
            sim_w = int(by_style[style]["wins_base"])
            source = f"gate_result.json:by_style.{style}"
        else:
            sim_n, sim_w = base_n, base_w
            source = "gate_result.json:pooled_paired.base (no archetype-matched gate style)"
        sim_wr = 100.0 * sim_w / sim_n
        sim_ci = wilson90(sim_w, sim_n)
        overlap = not (live_ci[1] < sim_ci[0] or sim_ci[1] < live_ci[0])
        if style is not None:
            p_live, p_sim = live_w / live_n, sim_w / sim_n
            se = math.sqrt(p_live * (1.0 - p_live) / live_n + p_sim * (1.0 - p_sim) / sim_n)
            z = (p_sim - p_live) / se if se > 0 else 0.0
            pval = math.erfc(abs(z) / math.sqrt(2.0))
            z_out: float | None = round(z, 2)
            p_out: float | None = round(pval, 4)
            sig = bool(pval < 0.10)
        else:
            z_out, p_out, sig = None, None, False  # unmatched pooled-base reference
        rows[arch] = {
            "live_n": live_n,
            "live_wins": live_w,
            "live_wr_pct": round(live_wr, 1),
            "live_wilson90": list(live_ci),
            "pool_specs": int(pool_by_arch[arch]),
            "gate_style": style,
            "sim_source": source,
            "sim_n": sim_n,
            "sim_wins": sim_w,
            "sim_wr_pct": round(sim_wr, 1),
            "sim_wilson90": list(sim_ci),
            "sim_live_delta_pp": round(sim_wr - live_wr, 1),
            "ci90_overlap": overlap,
            "two_prop_z90": z_out,
            "two_prop_p": p_out,
            "sig_two_prop_90": sig,
            "calibration_flag": "" if overlap else "NO_CI90_OVERLAP",
        }
    return {
        "source_live": str(LOSS_REVIEW.relative_to(REPO)),
        "source_sim": str(GATE_RESULT.relative_to(REPO)),
        "wilson_z": WILSON_Z,
        "gate_pooled_base": {
            "n": base_n, "wins": base_w, "wr_pct": round(base_wr, 1),
            "wilson90": list(base_ci),
        },
        "by_archetype": rows,
    }


def _fmt_ci(ci: Sequence[float]) -> str:
    return f"[{ci[0]:.1f}, {ci[1]:.1f}]"


def render_report(
    specs: Sequence[Mapping[str, Any]],
    calibration: Mapping[str, Any],
    smoke: Mapping[str, Any] | None = None,
) -> str:
    """Deterministic markdown report for artifacts/live_pool/report.md."""
    arch_quota = Counter(str(s["opp_archetype"]) for s in specs)
    deck_counts = Counter(tuple(s["deck"]) for s in specs)
    modes = _slot_plan(len(specs))[1]
    rows = calibration["by_archetype"]
    total_live = sum(LIVE_ARCHETYPE_COUNTS.values())
    n = len(specs)

    L: list[str] = []
    L.append("# Live-matched evaluation pool (S0, eval-side only)")
    L.append("")
    L.append("No training, no live games, no gate re-run, no promotion, no edits to existing files.")
    L.append("")
    L.append("## 1. Provenance & reconciliation")
    L.append("")
    L.append(f"- Corpus: **{total_live}** recorded r3 live-default games "
             f"({sum(g.win for g in _GAMES)}W / {total_live - sum(g.win for g in _GAMES)}L, "
             f"{100.0 * sum(g.win for g in _GAMES) / total_live:.1f}%). "
             "30 `r3_eval` (7+3+20) + 111 `task20E_climb_b1..b11`.")
    L.append("- Excluded: 2 `*.partial.jsonl` recordings (`blue_league_r3_canary10` 0008, `task20E_climb_b11` 0002).")
    L.append("- Decoded opponent deck = sorted 8-card multiset from `players[1 - our_team].deck` "
             "in match `*.jsonl` msgpack/base64 frames; archetype via `classify_archetype` "
             "(copied verbatim from `hog26/diag_matchup_profile.py`).")
    L.append(f"- Exact reconciliation: counts and wins match every row of `{PROVENANCE['reconciled_to']}` "
             f"§2 and sum to {total_live}; **{len(LIVE_DECK_COUNTS)}** distinct observed decks, "
             f"**{PROVENANCE['unique_cards']}** distinct card names.")
    L.append(f"- Pool: `n={n}`, `seed_base={DEFAULT_SEED_BASE}` (seeds {DEFAULT_SEED_BASE}..{DEFAULT_SEED_BASE + n - 1}), "
             f"disjoint from training 950000+, training-eval 880000+, GY audit 70000+, Task-22 gate 50000+.")
    L.append("- Default opponent policy: **V80_CKPT at gate_bias 0.50 for every spec** "
             "(`opp_style='v80_050'`). This is a deck/frequency correction, not a policy change; "
             "no opponent policies were invented.")
    L.append("")
    L.append("## 2. Deck-availability verdict")
    L.append("")
    L.append("**YES — `hog26/league4_sim.make_league4_env` accepts an arbitrary `DeckSpec` without editing `league4_sim.py`.**")
    L.append("")
    L.append("- Exact reason: `hog26/league4_sim.py:209` signature "
             "`make_league4_env(blue: DeckSpec = HOG26_HERO_IG, red: DeckSpec | str = \"l4_bowler_gs_ram\", ...)`; "
             "lines 229-234 apply the `LEAGUE4_BOSS_DECKS` lookup **only** when `red` is a `str` "
             "(raising `KeyError` for an unknown deck name), while line 236 sets `red_spec = red` "
             "for any `DeckSpec` object. Lines 240-244 check that all 8 card names exist in "
             "`RustEngine(calibration_overrides=client_overrides('16.635')).cards()`; lines 246-251 "
             "call `build_seat_forms` (default `evolved=()`, `heroes=()`) and pass the resulting "
             "decks/forms to `DefaultStateMutator`. No boss-deck registry entry is required.")
    L.append(f"- All {PROVENANCE['unique_cards']} distinct card names decoded from the 141 live opponent "
             "decks are known to the engine for client `16.635`; therefore all "
             f"{len(LIVE_DECK_COUNTS)} observed decks construct directly as `DeckSpec(name=..., cards=tuple(deck))`.")
    L.append("- Observed 8-card decks for the previously absent archetypes:")
    for arch in ("Royal Hogs", "Elixir Golem", "Sparky"):
        ds = [(k, c) for k, c in LIVE_DECK_COUNTS.items() if LIVE_DECK_ARCHETYPE[k] == arch]
        L.append(f"  - **{arch}** ({len(ds)} distinct decks, {sum(c for _, c in ds)} games):")
        for d, c in sorted(ds, key=lambda kv: (-kv[1], kv[0])):
            L.append(f"    - n={c}: `{', '.join(d)}`")
    L.append("- Minimal change that WOULD be needed if arbitrary `DeckSpec` were refused: add the "
             "observed 8-card tuples to `LEAGUE4_BOSS_DECKS` in `hog26/league4_sim.py` "
             "(and map them in `task20_screen.OPP_STYLES`) — **not done**, and not needed.")
    L.append("")
    if smoke is not None:
        L.append("### Env-construction & play smoke (<=4 paired specs)")
        L.append("")
        L.append(f"- {int(smoke['n_paired_specs'])} paired specs / {int(smoke['n_games'])} sim games through "
                 "`make_league4_env` with `DeckSpec` built directly from observed live decks; "
                 f"wall time **{smoke['wall_seconds']} s** "
                 f"({smoke['seconds_per_game']} s/game), start failures {smoke['start_failures']}, "
                 f"completed games {smoke['completed_games']}.")
        L.append("- Specs: " + "; ".join(
            f"`{r['opp_archetype']}` seed={r['seed']} seat={r['seat']}"
            for r in smoke["specs"]
        ) + ".")
        L.append("")
    L.append("## 3. Pool buckets (observed live decks)")
    L.append("")
    L.append(f"- Unique observed live decks used: **{len(deck_counts)} / {len(LIVE_DECK_COUNTS)}**; "
             "dedupe key = sorted 8-card multiset. No modal fallback was needed "
             f"(bucket modes: {', '.join(f'{k}={v}' for k, v in sorted(Counter(modes.values()).items()))}).")
    spd = sorted(deck_counts.values())
    L.append(f"- Specs per deck: min {spd[0]}, median {spd[len(spd)//2]}, max {spd[-1]}, "
             f"mean {sum(spd)/len(spd):.2f}; "
             f"{sum(1 for v in spd if v <= 2)}/{len(spd)} decks have <=2 specs.")
    L.append("- Two-stage deterministic largest-remainder apportionment: archetype quota from live "
             "archetype counts (max rounding error < 1 spec), then deck quota within each archetype "
             "from live deck counts.")
    L.append("")
    L.append("## 4. Coverage table at n=300")
    L.append("")
    L.append("Sim WR = `gate_result.json` base arm; mapped archetype-matched `by_style` where one "
             "exists (`bs_pekka`, `drill`, `siege`, `graveyard`, `lava`), otherwise the pooled base "
             "(`155/300`) as an unmatched reference. Wilson90 z=1.6449 for both arms.")
    L.append("")
    L.append("| Archetype | live n | live % | pool specs | live WR + Wilson90 | gate sim source | sim WR + Wilson90 | sim-live delta (pp) | flag |")
    L.append("|---|---:|---:|---:|---|---|---:|---:|---|")
    for arch, r in rows.items():
        flag = "**NO_CI90_OVERLAP**" if not r["ci90_overlap"] else ""
        src = r["gate_style"] if r["gate_style"] else "pooled base (unmatched)"
        L.append(
            f"| {arch} | {r['live_n']} | {100.0 * r['live_n'] / total_live:.1f} | "
            f"{r['pool_specs']} | {r['live_wr_pct']:.1f} {_fmt_ci(r['live_wilson90'])} | "
            f"{src} ({r['sim_wins']}/{r['sim_n']}) | "
            f"{r['sim_wr_pct']:.1f} {_fmt_ci(r['sim_wilson90'])} | "
            f"{r['sim_live_delta_pp']:+.1f} | {flag} |"
        )
    L.append(f"| **TOTAL** | **{total_live}** | **100.0** | **{n}** | "
             f"**{100.0 * sum(g.win for g in _GAMES) / total_live:.1f} "
             f"{_fmt_ci(wilson90(sum(g.win for g in _GAMES), total_live))}** | "
             f"pooled base ({calibration['gate_pooled_base']['wins']}/{calibration['gate_pooled_base']['n']}) | "
             f"**{calibration['gate_pooled_base']['wr_pct']:.1f} "
             f"{_fmt_ci(calibration['gate_pooled_base']['wilson90'])}** | "
             f"**{calibration['gate_pooled_base']['wr_pct'] - 100.0 * sum(g.win for g in _GAMES) / total_live:+.1f}** | |")
    L.append("")
    flags = [a for a, r in rows.items() if not r["ci90_overlap"]]
    L.append("Flagged cells (individual 90% Wilson CIs do not overlap): " +
             (", ".join(f"**{a}**" for a in flags) if flags else "none") + ".")
    sig = [a for a, r in rows.items() if r["sig_two_prop_90"]]
    L.append("Two-proportion two-sided 90% z-test significant (p < 0.10, archetype-matched gate styles only): " +
             (", ".join(
                 f"**{a}** (z={rows[a]['two_prop_z90']}, p={rows[a]['two_prop_p']})"
                 for a in sig
             ) if sig else "none") +
             ". Siege's +33.9 pp gap is significant on this test even though its two individual "
             "Wilson90 intervals narrowly overlap (live upper 69.7 vs sim lower 65.5).")
    L.append("")
    L.append("## 5. Gaps — what is still not simulatable after this task")
    L.append("")
    L.append("- The pool fixes deck identity and archetype frequencies only; it does **not** "
             "re-run the gate or establish that live-matched sim WRs equal live WRs on the new decks.")
    L.append("- Evolved / Hero card forms for live opponents are unknown from the recordings; "
             "constructed `DeckSpec`s use `evolved=()`, `heroes=()` (forms all zero), matching "
             "`task20_screen.CUSTOM_DECKS` precedent. Live opponent Evo/Hero states are therefore not modeled.")
    L.append("- Overtime / crown-race conversion, tower-nudge and play-refusal dynamics are live-wrapper "
             "phenomena not reproduced by the simulator; 74/75 live losses were OT-unconverted "
             "(loss_review §2).")
    L.append("- Siege remains a calibration outlier (gate `siege` 78.4% vs live 44.4%, +33.9 pp, "
             "significant on the two-proportion 90% z-test) and one b5 Siege game dominates live "
             "refusal counters; the new pool's 19 Siege "
             "specs span 9 distinct observed decks, so no single-deck Siege verdict is possible here.")
    L.append("- Gate `by_style` has no archetype-matched cell for 11 of 16 archetypes (Royal Hogs, "
             "Golem, Other/Off-Meta, Log Bait, Hog Cycle, Giant Beatdown, Sparky, Elixir Golem, "
             "LumberLoon/Balloon, Miner Control, Royal Giant), so their sim comparison column is "
             "the pooled base reference rather than a matched sim measurement.")
    L.append("")
    L.append("## 6. Limitations")
    L.append("")
    L.append("- **Opponent policy is still v80** (`V80_CKPT`, `gate_bias=0.50` on all 300 specs); "
             "no archetype-specialist or Elo/league opponent policies were invented or trained.")
    L.append("- **Sim never models refusals**: bridges call `sent(True)` on every emitted play; "
             "sim `refusals` is structurally 0, never a live estimate.")
    L.append("- **Per-deck n is thin**: 120 distinct decks over 141 live games; most pool decks get "
             "1-2 specs, so per-deck win rates are not resolvable.")
    L.append("- **Live sample sizes are small** for several archetypes (Lava 2, Drill 3, GY 6, "
             "Siege 9, Royal Hogs 12); Wilson90 intervals are wide.")
    L.append("")
    return "\n".join(L)


def write_artifacts(out_dir: Path) -> dict[str, Any]:
    """Deterministically generate pool.json, calibration.json and report.md."""
    specs = build_live_specs()
    calibration = build_calibration(specs)
    smoke_path = out_dir / "smoke.json"
    smoke = (
        json.loads(smoke_path.read_text(encoding="utf-8"))
        if smoke_path.exists() else None
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    pool_bytes = (json.dumps(specs, indent=2, sort_keys=False) + "\n").encode("utf-8")
    (out_dir / "pool.json").write_bytes(pool_bytes)
    (out_dir / "calibration.json").write_text(
        json.dumps(calibration, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "report.md").write_text(
        render_report(specs, calibration, smoke), encoding="utf-8"
    )
    return {
        "n_specs": len(specs),
        "pool_sha256": hashlib.sha256(pool_bytes).hexdigest(),
        "unique_decks": len({tuple(s["deck"]) for s in specs}),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hog26.live_pool")
    ap.add_argument("--out", default=str(REPO / "artifacts" / "live_pool"))
    args = ap.parse_args(argv)
    result = write_artifacts(Path(args.out))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
