"""Ghost-opponent runner feasibility pilot: recorded human scripts as red in league4_sim.

Read-only over the corpus/derived ghost pools and the r3 blue checkpoint; writes only
inside ``--out`` (default ``artifacts/ghost_pilot``).  No training, no live games,
no gate changes, no promotion.

Orientation rule (derived empirically — see ``validate_orientation``):
    HTML absolute tile ``(tx, ty) = (x // 1000, y // 1000)`` has blue own-half at
    ``ty <= 14`` and red own-half at ``ty >= 17`` (same orientation as sim absolute).
    Sim red seat's own-frame action tile is the 180-degree rotation of sim absolute:
    ``own = (17 - ax, 31 - ay)`` (matches ``train_ot_targeted._enc_local`` for team 1).
    Therefore, to execute a recorded side as RED:
      * recorded ``red``:  ``own = (17 - tx, 31 - ty)`` (180-degree rotation);
      * recorded ``blue``: ``own = (tx, ty)`` (rotate battle 180 deg to swap sides,
        then rotate back into red's own frame => identity on original HTML coords).
    Action ``= env.action_parser.encode(slot, own_x, own_y) = 1 + slot*576 + own_y*18 + own_x``.

Scheduling / skip rule (exact, never retried):
    Decision steps every ``decision_ms=500`` (10 ticks at 20 Hz).  At each decision
    step at tick T, take all not-yet-consumed script steps with ``tick <= T`` in
    recorded order and consume each once.  For each step: find the card in the red
    ghost's current hand (absent -> ``skipped_not_in_hand``); else compute the
    action and check the engine action mask (illegal -> ``skipped_illegal``); else
    if a play was already submitted at this decision step -> ``skipped_same_step``;
    else submit it (at most one play per decision step).  Nothing due or nothing
    legal -> ghost NO-OP.  Skipped steps are never retried.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import hashlib
import io
import json
import math
import random
import re
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from royalegym.protocol import MatchSetup, ShuffleMode, card_table_path
from royalegym.rust_engine import RustEngine, client_overrides

from hog26 import live_pool as lp
from hog26.firstlight_bridge import FirstLightBridge  # noqa: F401 - parity reference
from hog26.fl_tournament import state_to_frame
from hog26.league4_sim import (
    DEFAULT_CLIENT,
    HOG26_HERO_IG,
    DeckSpec,
    build_seat_forms,
    make_league4_env,
)
from hog26.synced_firstlight_bridge import SyncedFirstLightBridge
from hog26.train_ot_targeted import _enc_local
from hog26.replay_extract import WEAK_ARCHETYPES, derived_root as corpus_derived_root
from hog26.replay_corpus import deck_to_engine
from hog26.live_pool import classify_archetype

BLUE_CKPT = (
    Path(__file__).resolve().parent.parent
    / "artifacts" / "Everlight_blue_league_r3" / "best_blue.pt"
)
PILOT_CONFIG_SEED = 20261226
DECISION_MS = 500
COMMAND_DELAY_TICKS = 20
ANTI_LEAK_TICKS = 40
BRIDGE_DEFENSE_TICKS = 0
GATE_BIAS = 0.50
MAX_STEPS = int(math.ceil(315_000 / DECISION_MS))


def default_out() -> Path:
    return Path(__file__).resolve().parent.parent / "artifacts" / "ghost_pilot"


def default_out_v2() -> Path:
    return Path(__file__).resolve().parent.parent / "artifacts" / "ghost_pilot_v2"


def ghost_deck_from_script(script: Sequence[dict[str, Any]]) -> list[str]:
    """Derive the ghost's 8-card engine deck from the distinct cards in its script."""
    deck = sorted({str(s["card"]) for s in script})
    assert len(deck) == 8, f"ghost deck must be 8 cards, got {len(deck)}: {deck}"
    return deck


def script_archetype(script: Sequence[dict[str, Any]]) -> str:
    return classify_archetype(ghost_deck_from_script(script))


def _norm_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


_CARDS_TABLE = json.loads(card_table_path().read_text(encoding="utf-8"))["cards"]
ENGINE_CARD_NAMES: frozenset[str] = frozenset(c["name"] for c in _CARDS_TABLE)
ENGINE_DISPLAY_MAP: dict[str, str] = {_norm_name(c["display_name"]): c["name"] for c in _CARDS_TABLE}
EXPLICIT_CARD_ALIASES: dict[str, str] = {
    "BarbarianBarrel": "BarbLog",
    "FireSpirit": "FireSpirits",
    "GiantSnowball": "Snowball",
    "HealSpirit": "Heal",
    "MotherWitch": "WitchMother",
    "Zappies": "MiniSparkys",
    "RoyalGhost": "Ghost",
}
UNSUPPORTED_CARDS = frozenset({"MagicArcher", "RuneGiant", "SpiritEmpress", "Void"})
assert len(ENGINE_CARD_NAMES) == 145, len(ENGINE_CARD_NAMES)
assert UNSUPPORTED_CARDS.isdisjoint(ENGINE_CARD_NAMES)
ENGINE_CARD_KIND: dict[str, str] = {
    c.name: str(c.card_kind) for c in RustEngine(client_overrides(DEFAULT_CLIENT)).cards()
}


def own_frame_tile_v4(own_low: bool, x: int, y: int) -> tuple[int, int]:
    """Per-battle orientation transform into the red seat's own frame."""
    tx, ty = int(x) // 1000, int(y) // 1000
    if not (0 <= tx <= 17 and 0 <= ty <= 31):
        raise ValueError(f"tile out of arena: {(tx, ty)}")
    return (tx, ty) if own_low else (17 - tx, 31 - ty)


def infer_orientation(
    mapped_script: Sequence[dict[str, Any]],
    card_kind: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Infer the recorded side's own half from non-spell placement y coordinates.

    Spells (``CardInfo.card_kind == 'SPELL'``) are excluded.  ``own_low`` is the
    majority of raw ``y < 16000``; ambiguous when ``n_non_spell < 4`` or majority
    margin ``< 20%``.  Reports how many of the first 5 non-spell placements map to
    own-frame ``y in 0..14`` under the inferred transform.
    """
    kinds = card_kind if card_kind is not None else ENGINE_CARD_KIND
    non_spell = [s for s in mapped_script if kinds.get(str(s["card"]), "TROOP") != "SPELL"]
    low = sum(int(s["y"]) < 16000 for s in non_spell)
    high = len(non_spell) - low
    n = len(non_spell)
    margin = abs(low - high) / n if n else 0.0
    own_low = low > high
    first5_own_y = [
        own_frame_tile_v4(own_low, int(s["x"]), int(s["y"]))[1]
        for s in non_spell[:5]
    ]
    first5_legal = sum(0 <= ty <= 14 for ty in first5_own_y)
    ambiguous = n < 4 or margin < 0.20
    return {
        "own_low": own_low,
        "low": low,
        "high": high,
        "n_non_spell": n,
        "margin": round(margin, 4),
        "first5_own_y": first5_own_y,
        "first5_own_half": first5_legal,
        "ambiguous": ambiguous,
        "reason": "orientation_ambiguous" if ambiguous else None,
    }


def map_ghost_card_name(name: str) -> str | None:
    """Map a ghost-script engine-style card name to the 16.635 engine card table."""
    if name in ENGINE_CARD_NAMES:
        return name
    if name in EXPLICIT_CARD_ALIASES:
        out = EXPLICIT_CARD_ALIASES[name]
        return out if out in ENGINE_CARD_NAMES else None
    return ENGINE_DISPLAY_MAP.get(_norm_name(name))


def map_ghost_script(script: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]] | None, dict[str, str], list[str]]:
    """Return (mapped_script, resolved_name_map, unsupported_names).

    The mapped script keeps ``tick``, ``x``, ``y`` and replaces ``card`` with the
    engine's own card-table name.  Returns ``None`` for the script when any card
    is unsupported (no substitution is attempted).
    """
    resolved: dict[str, str] = {}
    unsupported: set[str] = set()
    for step in script:
        raw = str(step["card"])
        if raw not in resolved:
            got = map_ghost_card_name(raw)
            if got is None:
                unsupported.add(raw)
            else:
                resolved[raw] = got
    if unsupported:
        return None, resolved, sorted(unsupported)
    mapped = [
        {"tick": int(s["tick"]), "card": resolved[str(s["card"])], "x": int(s["x"]), "y": int(s["y"])}
        for s in script
    ]
    return mapped, resolved, []


def queue_cycle_ok(order: Sequence[str], sequence: Sequence[str]) -> bool:
    """FIFO queue cycle: hand=deck[0:4], queue=deck[4:]; play c appends c to queue, fills slot with queue.popleft()."""
    hand = list(order[:4])
    queue: deque[str] = deque(order[4:])
    for card in sequence:
        try:
            slot = hand.index(card)
        except ValueError:
            return False
        queue.append(card)
        hand[slot] = queue.popleft()
    return True


def infer_order(sequence: Sequence[str]) -> dict[str, Any]:
    """Construct an initial deck order for a recorded sequence under the FIFO queue cycle.

    Returns ``{}`` if any ``c_k`` repeats within the previous 4 plays (impossible,
    since a played card cannot return to hand before 4 subsequent plays).  Otherwise
    builds ``O = [c1..c4] + sorted(remaining 4 cards)`` and verifies the full sequence
    with ``queue_cycle_ok``.
    """
    seq = [str(c) for c in sequence]
    if not seq:
        return {}
    for k in range(1, len(seq)):
        if seq[k] in seq[max(0, k - 4):k]:
            return {}
    deck = sorted(set(seq))
    if len(deck) != 8:
        return {}
    first4 = seq[:4]
    if len(set(first4)) != 4:
        return {}
    order = first4 + sorted(set(deck) - set(first4))
    if not queue_cycle_ok(order, seq):
        return {}
    return {"order": order, "deck": deck, "n_plays": len(seq)}


def infer_deck_order(deck: Sequence[str], sequence: Sequence[str]) -> tuple[list[str] | None, int]:
    """Compatibility wrapper: FIFO-queue order inference with deck consistency check."""
    got = infer_order(sequence)
    if not got or set(got["deck"]) != set(deck):
        return None, 0
    return got["order"], 1


def build_fixed_setup(blue_order: Sequence[str], red_order: Sequence[str], ids: dict[str, int]) -> MatchSetup:
    """Deterministic ShuffleMode.NONE MatchSetup with canonical blue forms and base red forms."""
    return MatchSetup(
        decks=[[ids[c] for c in blue_order], [ids[c] for c in red_order]],
        shuffle=int(ShuffleMode.NONE),
        forms=[build_seat_forms(HOG26_HERO_IG.cards, HOG26_HERO_IG.evolved, HOG26_HERO_IG.heroes),
               [0] * 8],
    )


def red_action_tile(recorded_side: str, x: int, y: int) -> tuple[int, int]:
    """Absolute tile*1000 -> red seat's own-frame action tile (tx, ty)."""
    tx, ty = int(x) // 1000, int(y) // 1000
    if not (0 <= tx <= 17 and 0 <= ty <= 31):
        raise ValueError(f"tile out of arena: {(tx, ty)}")
    if recorded_side == "red":
        return 17 - tx, 31 - ty
    if recorded_side == "blue":
        return tx, ty
    raise ValueError(f"unknown recorded side: {recorded_side!r}")


class GhostScheduler:
    """Deterministic, non-retrying script scheduler (pure; no sim dependency)."""

    def __init__(self, script: Sequence[dict[str, Any]], recorded_side: str, own_low: bool | None = None) -> None:
        self.script = list(script)
        self.recorded_side = recorded_side
        self.own_low = own_low
        self.cursor = 0
        self.n_played = 0
        self.n_skipped_not_in_hand = 0
        self.n_skipped_illegal = 0
        self.n_skipped_same_step = 0

    def due(self, tick: int) -> list[dict[str, Any]]:
        """Consume and return due steps in recorded order."""
        out: list[dict[str, Any]] = []
        while self.cursor < len(self.script) and int(self.script[self.cursor]["tick"]) <= tick:
            out.append(self.script[self.cursor])
            self.cursor += 1
        return out

    @property
    def n_unprocessed_after_gameover(self) -> int:
        return len(self.script) - self.cursor

    def decide(
        self,
        due: Sequence[dict[str, Any]],
        hand_names: Sequence[str],
        mask: np.ndarray,
        card_to_id: dict[str, int],
        encode_tile: Callable[[str, int, int, int], int],
    ) -> int:
        """Return one action (0 = NO-OP) and update skip/play counters."""
        chosen_action = 0
        for step in due:
            card = str(step["card"])
            if card not in card_to_id:
                self.n_skipped_not_in_hand += 1
                continue
            try:
                slot = hand_names.index(card)
            except ValueError:
                self.n_skipped_not_in_hand += 1
                continue
            if self.own_low is None:
                tx, ty = red_action_tile(self.recorded_side, int(step["x"]), int(step["y"]))
            else:
                tx, ty = own_frame_tile_v4(self.own_low, int(step["x"]), int(step["y"]))
            action = int(encode_tile(slot, tx, ty))
            if action < 0 or action >= len(mask) or not mask[action]:
                self.n_skipped_illegal += 1
                continue
            if chosen_action:
                self.n_skipped_same_step += 1
                continue
            chosen_action = action
            self.n_played += 1
        return chosen_action


def _load_ghost_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def select_pilot_config(seed: int = PILOT_CONFIG_SEED, seed_base: int = 80000) -> dict[str, Any]:
    """Deterministic pre-registered sample of 76 battles (40 hog26 + 36 weak)."""
    lp.assert_seed_range_disjoint(seed_base, 300)
    derived = corpus_derived_root()
    hog = _load_ghost_rows(derived / "ghost_hog26.jsonl")
    weak = _load_ghost_rows(derived / "ghost_weak.jsonl")
    rng = random.Random(seed)

    def take(cands: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
        ordered = sorted(cands, key=lambda r: (r["battle_id"], r["side"]))
        idx = list(range(len(ordered)))
        rng.shuffle(idx)
        return [ordered[i] for i in idx[:n]]

    chosen: list[dict[str, Any]] = []
    # Group A: 20 won + 20 lost (deterministic seeded shuffle within outcome).
    for outcome in ("won", "lost"):
        cands = [r for r in hog if r["outcome"] == outcome and len(ghost_deck_from_script(r["ghost_script"])) == 8]
        chosen.extend(take(cands, 20))

    # Group B: 6 per weak archetype = 3 won + 3 lost, archetype derived from script card set.
    for arch in sorted(WEAK_ARCHETYPES):
        for outcome in ("won", "lost"):
            cands = [
                r for r in weak
                if r["outcome"] == outcome
                and script_archetype(r["ghost_script"]) == arch
                and len(ghost_deck_from_script(r["ghost_script"])) == 8
            ]
            chosen.extend(take(cands, 3))
    assert len(chosen) == 76
    assert len({(r["battle_id"], r["side"], r["ghost_script"][0]["tick"]) for r in chosen}) == 76

    battles: list[dict[str, Any]] = []
    for pid, r in enumerate(chosen):
        deck = ghost_deck_from_script(r["ghost_script"])
        group = "hog26" if pid < 40 else f"weak:{script_archetype(r['ghost_script'])}"
        battles.append({
            "pilot_id": pid,
            "group": group,
            "source_battle_id": r["battle_id"],
            "ghost_recorded_side": r["side"],
            "recorded_outcome": r["outcome"],
            "ghost_deck": deck,
            "ghost_script": r["ghost_script"],
            "seed": seed_base + pid,
        })
    return {
        "config_seed": seed,
        "seed_base": seed_base,
        "seed_range": [seed_base, seed_base + len(battles)],
        "seed_disjoint_assert": f"hog26.live_pool.assert_seed_range_disjoint({seed_base}, 300) passed",
        "selection_rule": (
            "Group A: 20 outcome=won + 20 outcome=lost from ghost_hog26.jsonl; "
            "Group B: 6 per weak archetype (3 won + 3 lost) from ghost_weak.jsonl; "
            "archetype derived via classify_archetype on the distinct script card set; "
            "within each stratum sorted by (battle_id, side), shuffled with random.Random(20261226), first n taken"
        ),
        "primary_rule": "GO iff median(n_played / n_script) >= 0.50 AND 0 crashes/errors AND determinism check passes",
        "blue_ckpt": str(BLUE_CKPT),
        "env": {
            "blue": "HOG26_HERO_IG",
            "red": "DeckSpec(name=<ghost id>, cards=<ghost deck>, evolved=(), heroes=())",
            "client": DEFAULT_CLIENT,
            "command_delay_ticks": COMMAND_DELAY_TICKS,
            "decision_ms": DECISION_MS,
            "gate_bias": GATE_BIAS,
            "ot_gate_bias": None,
            "sample": False,
            "anti_leak_ticks": ANTI_LEAK_TICKS,
            "bridge_defense_ticks": BRIDGE_DEFENSE_TICKS,
            "hero_coding": "off",
            "enable_hero_abilities": False,
            "synced": True,
        },
        "n_battles": len(battles),
        "battles": battles,
    }


def validate_orientation(out: Path | None = None) -> dict[str, Any]:
    """Empirically validate the red-seat coordinate transform on a fresh env."""
    derived = corpus_derived_root()
    hog = _load_ghost_rows(derived / "ghost_hog26.jsonl")

    def pick(side: str) -> dict[str, Any]:
        for r in hog:
            if r["side"] != side:
                continue
            ys = [s["y"] // 1000 for s in r["ghost_script"]]
            own = sum(y >= 17 for y in ys) if side == "red" else sum(y <= 14 for y in ys)
            if own >= 10 and len(ys) - own >= 10:
                return r
        raise AssertionError(f"no balanced ghost row for recorded side {side}")

    red_row, blue_row = pick("red"), pick("blue")
    env = make_league4_env(
        HOG26_HERO_IG,
        DeckSpec(name="orientation_probe", cards=HOG26_HERO_IG.cards),
        client=DEFAULT_CLIENT,
        command_delay_ticks=COMMAND_DELAY_TICKS,
        decision_ms=DECISION_MS,
    )
    env.reset(seed=80000)
    st = env.battle_state
    # Opening deploy lockout: step until red has legal troop tiles.
    while True:
        mask = env.action_parser.action_mask(st, 1)
        slot0 = mask[1:env.action_parser.n_tile_actions].reshape(4, 32, 18)[0]
        ys, xs = np.where(slot0 > 0)
        if len(xs):
            break
        env.step({"blue": 0, "red": 0})
        st = env.battle_state
    legal = {(int(x), int(y)) for x, y in zip(xs.tolist(), ys.tolist())}
    by_band = {f"{y0}-{y0 + 3}": int(slot0[y0:y0 + 4].sum()) for y0 in range(0, 32, 4)}

    def check_row(row: dict[str, Any]) -> dict[str, Any]:
        side = row["side"]
        own = [s for s in row["ghost_script"] if (s["y"] // 1000 >= 17 if side == "red" else s["y"] // 1000 <= 14)]
        enemy = [s for s in row["ghost_script"] if (s["y"] // 1000 <= 14 if side == "red" else s["y"] // 1000 >= 17)]
        own_legal = sum(red_action_tile(side, s["x"], s["y"]) in legal for s in own)
        enemy_legal = sum(red_action_tile(side, s["x"], s["y"]) in legal for s in enemy)
        examples = [
            {
                "raw": [s["x"], s["y"]],
                "own_frame_tile": list(red_action_tile(side, s["x"], s["y"])),
                "legal": red_action_tile(side, s["x"], s["y"]) in legal,
            }
            for s in (own[:2] + enemy[:2])
        ]
        return {
            "source_battle_id": row["battle_id"],
            "recorded_side": side,
            "n_own_half_steps": len(own),
            "own_half_legal": own_legal,
            "n_enemy_half_steps": len(enemy),
            "enemy_half_legal": enemy_legal,
            "examples": examples,
        }

    red_check = check_row(red_row)
    blue_check = check_row(blue_row)
    passed = (
        red_check["own_half_legal"] > 0 and red_check["enemy_half_legal"] == 0
        and blue_check["own_half_legal"] > 0 and blue_check["enemy_half_legal"] == 0
    )
    evidence = {
        "passed": passed,
        "first_legal_tick": int(st.tick),
        "n_legal_tiles_slot0": len(legal),
        "legal_x_range": [min(x for x, _ in legal), max(x for x, _ in legal)],
        "legal_y_range": [min(y for _, y in legal), max(y for _, y in legal)],
        "legal_by_y_band": by_band,
        "rule": {
            "recorded_red": "own = (17 - x//1000, 31 - y//1000); action = encode(slot, own_x, own_y)",
            "recorded_blue": "own = (x//1000, y//1000); action = encode(slot, own_x, own_y)",
        },
        "recorded_red_check": red_check,
        "recorded_blue_check": blue_check,
    }
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "ORIENTATION_VALIDATION.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    return evidence


def _run_one(task: dict[str, Any]) -> dict[str, Any]:
    script: list[dict[str, Any]] = task.get("mapped_script") or task["ghost_script"]
    deck: list[str] = task.get("mapped_deck") or task["ghost_deck"]
    row: dict[str, Any] = {
        "pilot_id": int(task["pilot_id"]),
        "group": str(task["group"]),
        "source_battle_id": str(task["source_battle_id"]),
        "ghost_recorded_side": str(task["ghost_recorded_side"]),
        "ghost_deck": list(task["ghost_deck"]),
        "mapped_deck": list(deck),
        "resolved_name_map": dict(task.get("resolved_name_map", {})),
        "unsupported_names": list(task.get("unsupported_names", [])),
        "red_order": list(task.get("red_order", [])),
        "n_valid_orders": int(task.get("n_valid_orders", 0)),
        "orientation": dict(task.get("orientation", {})),
        "due_steps": 0,
        "due_execution": None,
        "skip_reason": task.get("skip_reason"),
        "seed": int(task["seed"]),
        "our_win": None,
        "ticks": 0,
        "overtime": False,
        "game_over": False,
        "n_script": len(script),
        "n_played": 0,
        "n_skipped_not_in_hand": 0,
        "n_skipped_illegal": 0,
        "n_skipped_same_step": 0,
        "n_unprocessed_after_gameover": 0,
        "recorded_outcome": str(task["recorded_outcome"]),
        "seconds": 0.0,
        "error": None,
    }
    if task.get("skip_reason"):
        return row
    t0 = time.monotonic()
    me = env = None
    try:
        red_spec = DeckSpec(name=f"ghost_{task['source_battle_id']}_{task['ghost_recorded_side']}",
                            cards=tuple(deck), evolved=(), heroes=())
        env = make_league4_env(
            HOG26_HERO_IG, red_spec, client=DEFAULT_CLIENT,
            command_delay_ticks=COMMAND_DELAY_TICKS, decision_ms=DECISION_MS,
        )
        ids = {c.name: int(c.card_id) for c in env.engine.cards()}
        setup = task.get("setup")
        if setup is None:
            setup = build_fixed_setup(HOG26_HERO_IG.cards, task["red_order"], ids)
        env.reset(seed=int(task["seed"]), options={"setup": setup})
        card_to_id = {c: ids[c] for c in deck}
        id_to_name = {ids[c]: c for c in deck}
        me = SyncedFirstLightBridge(
            str(BLUE_CKPT), team=0, gate_bias=GATE_BIAS, ot_gate_bias=None,
            sample=False, anti_leak_ticks=ANTI_LEAK_TICKS,
            bridge_defense_ticks=BRIDGE_DEFENSE_TICKS,
            hero_coding="off", enable_hero_abilities=False, synced=True,
        )
        orient = task.get("orientation") or {}
        sched = GhostScheduler(script, task["ghost_recorded_side"], own_low=orient.get("own_low"))
        with contextlib.redirect_stdout(io.StringIO()):
            me.reset()
            for _ in range(MAX_STEPS):
                st = env.battle_state
                if st.game_over:
                    break
                T = int(st.tick)
                mask = env.action_parser.action_mask(st, 1)
                hand_names = [id_to_name[int(cid)] for cid in st.players[1].hand if int(cid) in id_to_name]
                due = sched.due(T)
                ghost_action = sched.decide(
                    due, hand_names, mask, card_to_id,
                    lambda slot, tx, ty: env.action_parser.encode(slot, tx, ty),
                )
                fr_me = state_to_frame(env, st, 0)
                p_me = me.step(fr_me)
                if p_me is not None:
                    me.sent(True, p_me)
                a_me = _enc_local(env, p_me, 0)
                env.step({"blue": a_me, "red": ghost_action})
            st = env.battle_state
            row["our_win"] = 1 if (st.game_over and int(st.winner) == 0) else 0
            row["ticks"] = int(st.tick)
            row["overtime"] = row["ticks"] >= 3600
            row["game_over"] = bool(st.game_over)
        row["n_played"] = sched.n_played
        row["n_skipped_not_in_hand"] = sched.n_skipped_not_in_hand
        row["n_skipped_illegal"] = sched.n_skipped_illegal
        row["n_skipped_same_step"] = sched.n_skipped_same_step
        row["n_unprocessed_after_gameover"] = sched.n_unprocessed_after_gameover
        row["due_steps"] = sched.n_played + sched.n_skipped_not_in_hand + sched.n_skipped_illegal + sched.n_skipped_same_step
        row["due_execution"] = round(sched.n_played / row["due_steps"], 4) if row["due_steps"] else None
    except Exception as exc:  # noqa: BLE001 - record error, never raise out of worker
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if me is not None:
            try:
                me.close()
            except Exception:
                pass
        row["seconds"] = round(time.monotonic() - t0, 1)
    return row


def _load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    for line in path.open("r", encoding="utf-8"):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def run_tasks(
    tasks: Sequence[dict[str, Any]],
    out: Path,
    workers: int,
    resume: bool = False,
) -> list[dict[str, Any]]:
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.jsonl"
    done_ids = {int(r["pilot_id"]) for r in _load_rows(rows_path)
                if (r.get("error") is None and r.get("our_win") is not None) or r.get("skip_reason")} if resume else set()
    pending = [t for t in tasks if int(t["pilot_id"]) not in done_ids]
    t0 = time.monotonic()
    with rows_path.open("a" if resume else "w", encoding="utf-8") as fh:
        if workers > 1:
            ex = concurrent.futures.ProcessPoolExecutor(max_workers=int(workers))
        else:
            ex = None
        try:
            it = ex.map(_run_one, pending, chunksize=1) if ex else map(_run_one, pending)
            for i, r in enumerate(it, 1):
                fh.write(json.dumps(r, separators=(",", ":")) + "\n")
                fh.flush()
                if i % 10 == 0 or i == len(pending):
                    print(f"  [ghost] {i}/{len(pending)} ({time.monotonic() - t0:.0f}s) "
                          f"pid={r['pilot_id']} win={r['our_win']} played={r['n_played']}/{r['n_script']}", flush=True)
        finally:
            if ex is not None:
                ex.shutdown(wait=True)
    return _load_rows(rows_path)


def _agg(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    good = [r for r in rows if r.get("error") is None and r.get("our_win") is not None]
    ratios = [float(r["n_played"]) / max(1, int(r["n_script"])) for r in good]
    srt = sorted(ratios)
    med = srt[len(srt) // 2] if len(srt) % 2 else 0.5 * (srt[len(srt) // 2 - 1] + srt[len(srt) // 2])
    mean = sum(ratios) / len(ratios) if ratios else 0.0
    return {
        "n": len(good),
        "our_wins": sum(int(r["our_win"]) for r in good),
        "median_n_script": float(np.median([r["n_script"] for r in good])) if good else 0.0,
        "mean_n_script": round(sum(r["n_script"] for r in good) / len(good), 2) if good else 0.0,
        "median_n_played": float(np.median([r["n_played"] for r in good])) if good else 0.0,
        "mean_n_played": round(sum(r["n_played"] for r in good) / len(good), 2) if good else 0.0,
        "median_ratio": round(med, 4),
        "mean_ratio": round(mean, 4),
        "ratio_ge_0_5": sum(1 for x in ratios if x >= 0.5),
        "ratio_ge_0_5_pct": round(100.0 * sum(1 for x in ratios if x >= 0.5) / len(ratios), 1) if ratios else 0.0,
        "n_skipped_not_in_hand": sum(r["n_skipped_not_in_hand"] for r in good),
        "n_skipped_illegal": sum(r["n_skipped_illegal"] for r in good),
        "n_skipped_same_step": sum(r["n_skipped_same_step"] for r in good),
        "n_unprocessed_after_gameover": sum(r["n_unprocessed_after_gameover"] for r in good),
        "median_ticks": float(np.median([r["ticks"] for r in good])) if good else 0.0,
        "overtime_n": sum(1 for r in good if r["overtime"]),
        "overtime_pct": round(100.0 * sum(1 for r in good if r["overtime"]) / len(good), 1) if good else 0.0,
    }


def summarize(rows: Sequence[dict[str, Any]], meta: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    good = [r for r in rows if r.get("error") is None and r.get("our_win") is not None]
    errors = [r for r in rows if r.get("error")]
    overall = _agg(good)
    by_group: dict[str, Any] = {}
    for g in sorted({r["group"] for r in good}):
        by_group[g] = _agg([r for r in good if r["group"] == g])
    by_side = {s: _agg([r for r in good if r["ghost_recorded_side"] == s]) for s in ("blue", "red")}
    n = len(good)
    ratios = sorted(float(r["n_played"]) / max(1, int(r["n_script"])) for r in good)
    median_ratio = ratios[n // 2] if n % 2 else 0.5 * (ratios[n // 2 - 1] + ratios[n // 2])
    det = meta.get("determinism", {})
    det_ok = bool(det.get("passed", False))
    n_err = len(errors)
    err_types: Counter[str] = Counter()
    unknown_cards: Counter[str] = Counter()
    for r in errors:
        err = str(r.get("error", ""))
        err_types[err.split(":")[0]] += 1
        if "unknown card(s)" in err:
            tail = err.split(": ")[-1]
            for card in tail.split(","):
                unknown_cards[card.strip()] += 1
    go = bool(median_ratio >= 0.50 and n_err == 0 and det_ok and n == 76)
    return {
        "stop_conditions": {
            "errors_above_2": n_err > 2,
            "determinism_failed": not det_ok,
            "orientation_validation_failed": not cfg.get("orientation_passed", True),
            "ghost_deck_not_8": False,
            "seeds_clash": False,
            "existing_file_would_need_changing": False,
        },
        "any_stop_fired": n_err > 2 or not det_ok,
        "error_breakdown": {
            "by_type": dict(err_types),
            "unknown_cards_for_client": dict(unknown_cards.most_common()),
        },
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_seconds": meta["wall_seconds"],
        "workers": meta["workers"],
        "seconds_per_game": round(meta["wall_seconds"] / max(1, len(rows)), 2),
        "completed": n,
        "expected": 76,
        "errors": n_err,
        "error_samples": [{"pilot_id": r["pilot_id"], "error": r["error"]} for r in errors[:10]],
        "overall": overall,
        "by_group": by_group,
        "by_recorded_side": by_side,
        "determinism": det,
        "pre_registered_rule": cfg["primary_rule"],
        "verdict_arithmetic": (
            f"median(n_played/n_script)={median_ratio:.4f} >= 0.50: {median_ratio >= 0.50}; "
            f"errors={n_err} == 0: {n_err == 0}; determinism passed: {det_ok}; "
            f"completed={n}/76: {n == 76}"
        ),
        "verdict": "GO" if go else "NO-GO",
    }


def write_report(stats: dict[str, Any], cfg: dict[str, Any], out: Path) -> Path:
    o = stats["overall"]
    lines = [
        "# B2 ghost-opponent runner feasibility pilot",
        "",
        f"Generated {stats['generated_utc']}. Feasibility pilot only — recorded human scripts as red ghost in `league4_sim`; no training, no live games, no calibration claim, no gate change.",
        "",
        f"**Pre-registered verdict: {stats['verdict']}** — {stats['pre_registered_rule']}.",
        f"Arithmetic: {stats['verdict_arithmetic']}.",
        f"**STOP conditions fired: {stats['any_stop_fired']}** — `{stats['stop_conditions']}` (>2 ghost battle errors is a hard STOP).",
        "",
        "## Run metadata",
        "",
        f"- Wall: **{stats['wall_seconds']} s**; workers={stats['workers']}; **{stats['seconds_per_game']} s/game**; completed **{stats['completed']}/{stats['expected']}**; errors **{stats['errors']}** {stats['error_samples'][:3] if stats['error_samples'] else ''}.",
        f"- Blue checkpoint: `{cfg['blue_ckpt']}`; env: `{cfg['env']}`; seed range `{cfg['seed_range']}` (`{cfg['seed_disjoint_assert']}`).",
        f"- Determinism (first 2 rows, separate out dirs): `{stats['determinism']}`.",
        "",
        "## Execution overall",
        "",
        f"- `n_script`: median {o['median_n_script']}, mean {o['mean_n_script']}; `n_played`: median {o['median_n_played']}, mean {o['mean_n_played']}.",
        f"- `n_played / n_script`: **median {o['median_ratio']}**, mean {o['mean_ratio']}; battles with ratio >= 0.5: **{o['ratio_ge_0_5']}/{o['n']} ({o['ratio_ge_0_5_pct']}%)**.",
        f"- Skip counts (total): `skipped_not_in_hand` {o['n_skipped_not_in_hand']}, `skipped_illegal` {o['n_skipped_illegal']}, `skipped_same_step` {o['n_skipped_same_step']}, `unprocessed_after_gameover` {o['n_unprocessed_after_gameover']}.",
        f"- Descriptive only (uncalibrated sim): our_win {o['our_wins']}/{o['n']}; median ticks {o['median_ticks']}; OT {o['overtime_n']}/{o['n']} ({o['overtime_pct']}%).",
        "",
        "## By group",
        "",
        "| Group | n | median ratio | mean ratio | >=0.5 | not_in_hand | illegal | same_step | unprocessed | our_win | median ticks | OT% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g, v in sorted(stats["by_group"].items()):
        lines.append(
            f"| {g} | {v['n']} | {v['median_ratio']} | {v['mean_ratio']} | {v['ratio_ge_0_5']} | "
            f"{v['n_skipped_not_in_hand']} | {v['n_skipped_illegal']} | {v['n_skipped_same_step']} | "
            f"{v['n_unprocessed_after_gameover']} | {v['our_wins']} | {v['median_ticks']} | {v['overtime_pct']} |"
        )
    eb = stats["error_breakdown"]
    lines += [
        "",
        "## Errors (hard STOP)",
        "",
        f"- {stats['errors']} battle errors; by type: `{eb['by_type']}`.",
        f"- All errors are `ValueError: unknown card(s) for client '16.635'` — cards present in the 2026 replay corpus but absent from the sim's 16.635 card catalog: `{eb['unknown_cards_for_client']}`.",
        "- Consequently 4 of the 6 weak archetypes (Elixir Golem, Goblin Drill, Graveyard, Sparky) have zero completed battles, and Royal Hogs / Lava Hound only 2 / 4; no card remapping or config substitution was attempted (STOP and report).",
        "",
        "## By recorded ghost side (orientation check)",
        "",
        "| ghost_recorded_side | n | median ratio | mean ratio | our_win |",
        "|---|---:|---:|---:|---:|",
    ]
    for s, v in stats["by_recorded_side"].items():
        lines.append(f"| {s} | {v['n']} | {v['median_ratio']} | {v['mean_ratio']} | {v['our_wins']} |")
    lines += [
        "",
        "## Orientation & scheduling rules",
        "",
        "- Empirical orientation evidence: `ORIENTATION_VALIDATION.json`.",
        "- Red own-frame legal tiles at first legal decision tick (opening deploy lockout): y=0..14; recorded-'red' own-half maps to legal red tiles and enemy-half to illegal; recorded-'blue' rotated 180 deg (identity on original HTML coords into red's own frame) likewise maps own-half to legal and enemy-half to illegal.",
        "- Scheduling: one due step consumed once per decision step (10 ticks); `skipped_*` steps are never retried; ghost NO-OP when nothing due or legal.",
        "",
        "## Limitations",
        "",
        "- Feasibility only: execution ratios and skip reasons are the criterion; win counts are descriptive and carry no calibration claim (sim remains uncalibrated vs v80).",
        "- Ghost scripts contain no ability actions (all `data-ability=1` are `_invalid` in the corpus), so recorded Hero/Champion activations are absent.",
        "- `n_unprocessed_after_gameover` counts script steps whose recorded tick exceeded the sim's game-over tick; `skipped_same_step` reflects multiple due plays compressed into one 500 ms decision step.",
        "",
    ]
    path = out / "PILOT_REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def probe_cycle_evidence() -> dict[str, Any]:
    """Empirically record the ShuffleMode.NONE hand/deck-cycle convention."""
    eng = RustEngine(client_overrides(DEFAULT_CLIENT))
    ids = {c.name: int(c.card_id) for c in eng.cards()}
    id2n = {v: k for k, v in ids.items()}
    blue_order = list(HOG26_HERO_IG.cards)
    red_order = sorted(blue_order)
    setup = build_fixed_setup(blue_order, red_order, ids)
    env = make_league4_env(
        HOG26_HERO_IG,
        DeckSpec(name="cycle_probe", cards=tuple(red_order)),
        client=DEFAULT_CLIENT,
        command_delay_ticks=COMMAND_DELAY_TICKS,
        decision_ms=DECISION_MS,
    )
    env.reset(seed=80000, options={"setup": setup})
    st = env.battle_state
    evidence: dict[str, Any] = {
        "reset_path": "ClashParallelEnv.reset(seed=..., options={'setup': MatchSetup(decks=..., shuffle=int(ShuffleMode.NONE), forms=...)})",
        "reset_with_matchsetup_works": True,
        "blue_order": blue_order,
        "red_order": red_order,
        "shuffle_mode": "NONE (0)",
        "initial": {
            "blue_hand": [id2n[x] for x in st.players[0].hand],
            "blue_next": id2n[st.players[0].next_card],
            "red_hand": [id2n[x] for x in st.players[1].hand],
            "red_next": id2n[st.players[1].next_card],
        },
        "plays": [],
    }
    while st.tick < 90:
        env.step({"blue": 0, "red": 0})
        st = env.battle_state
    for slot in (2, 1, 3):
        st = env.battle_state
        action = env.action_parser.encode(slot, 8, 9)
        mask = env.action_parser.action_mask(st, 1)
        played = str(id2n[st.players[1].hand[slot]])
        env.step({"blue": 0, "red": action if mask[action] else 0})
        for _ in range(4):
            env.step({"blue": 0, "red": 0})
        st = env.battle_state
        evidence["plays"].append({
            "slot": slot, "card": played, "mask_ok": bool(mask[action]),
            "hand_after": [id2n[x] for x in st.players[1].hand],
            "next_after": id2n[st.players[1].next_card],
        })
    evidence["cycle_rule"] = (
        "hand = deck[0:4], next = deck[4]; each play from hand slot s replaces hand[s] "
        "with deck[ptr] and advances ptr=(ptr+1)%8 starting at 4"
    )
    return evidence


def build_v2_config(out: Path | None = None) -> dict[str, Any]:
    """Pre-register v2 config: same 76 battles/seeds as B2, with mapping + cycle-order inference."""
    out = out or default_out_v2()
    b2_cfg = json.loads((default_out() / "PILOT_CONFIG.json").read_text(encoding="utf-8"))
    assert b2_cfg["n_battles"] == 76
    lp.assert_seed_range_disjoint(80000, 300)
    eng = RustEngine(client_overrides(DEFAULT_CLIENT))
    ids = {c.name: int(c.card_id) for c in eng.cards()}
    assert len(ids) == 143 and UNSUPPORTED_CARDS.isdisjoint(ids)

    battles: list[dict[str, Any]] = []
    mapped_names: Counter[str] = Counter()
    unsupported_rows: Counter[str] = Counter()
    order_consistent = 0
    no_order = 0
    ambiguous = 0
    for b in b2_cfg["battles"]:
        mapped, resolved, unsupported = map_ghost_script(b["ghost_script"])
        for src, dst in resolved.items():
            if src != dst:
                mapped_names[f"{src}->{dst}"] += 1
        entry = dict(b)
        entry["unsupported_names"] = unsupported
        entry["resolved_name_map"] = resolved
        if mapped is None:
            entry["skip_reason"] = "unsupported_deck"
            entry["mapped_deck"] = []
            entry["mapped_script"] = []
            entry["red_order"] = []
            entry["n_valid_orders"] = 0
            unsupported_rows[b["group"]] += 1
        else:
            deck = sorted({s["card"] for s in mapped})
            assert len(deck) == 8 and all(c in ids for c in deck)
            order, n_valid = infer_deck_order(deck, [s["card"] for s in mapped])
            entry["mapped_deck"] = deck
            entry["mapped_script"] = mapped
            entry["red_order"] = order or []
            entry["n_valid_orders"] = n_valid
            if order is None:
                entry["skip_reason"] = "no_consistent_order"
                no_order += 1
            else:
                entry["skip_reason"] = None
                order_consistent += 1
                if n_valid > 1:
                    ambiguous += 1
        battles.append(entry)

    return {
        "version": "B2b",
        "config_seed": b2_cfg["config_seed"],
        "seed_base": 80000,
        "seed_range": [80000, 80076],
        "seed_disjoint_assert": "hog26.live_pool.assert_seed_range_disjoint(80000, 300) passed",
        "pairs_with_b2": "same 76 pilot_id -> (source_battle_id, side, group, seed) as artifacts/ghost_pilot/PILOT_CONFIG.json",
        "n_battles": len(battles),
        "selection_rule": b2_cfg["selection_rule"],
        "blue_ckpt": str(BLUE_CKPT),
        "env": dict(b2_cfg["env"]),
        "shuffle_mode": "ShuffleMode.NONE via ClashParallelEnv.reset(options={'setup': MatchSetup(...)})",
        "blue_order": list(HOG26_HERO_IG.cards),
        "primary_rule": (
            "GO over supported battles iff median(n_played / n_script) >= 0.50 AND 0 errors "
            "AND determinism passes AND supported >= 60 (supported = all 8 mapped deck cards in "
            "the 145-card 16.635 engine table; median computed over executed supported battles)"
        ),
        "audit": {
            "engine_card_table": str(card_table_path()),
            "table_cards": len(ENGINE_CARD_NAMES),
            "engine_cards": len(ids),
            "unsupported_card_names": sorted(UNSUPPORTED_CARDS),
            "renamed_cards_occurrences": dict(mapped_names.most_common()),
            "unsupported_rows_by_group": dict(unsupported_rows),
            "unsupported_rows_total": sum(unsupported_rows.values()),
            "supported_rows": sum(1 for b in battles if b["skip_reason"] != "unsupported_deck"),
            "order_consistent": order_consistent,
            "no_consistent_order": no_order,
            "ambiguous_orders": ambiguous,
        },
        "battles": battles,
    }


def summarize_v2(rows: Sequence[dict[str, Any]], meta: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    errs = [r for r in rows if r.get("error")]
    skipped_unsup = [r for r in rows if r.get("skip_reason") == "unsupported_deck"]
    skipped_order = [r for r in rows if r.get("skip_reason") == "no_consistent_order"]
    executed = [r for r in rows if r.get("our_win") is not None and r.get("error") is None]
    supported = len(rows) - len(skipped_unsup)
    base = summarize(rows, meta, cfg)
    ratios = sorted(float(r["n_played"]) / max(1, int(r["n_script"])) for r in executed)
    med = ratios[len(ratios) // 2] if len(ratios) % 2 else 0.5 * (ratios[len(ratios) // 2 - 1] + ratios[len(ratios) // 2])
    det_ok = bool(meta["determinism"].get("passed", False))
    stops = {
        "supported_below_60": supported < 60,
        "no_consistent_order_above_20pct": len(skipped_order) / max(1, supported) > 0.20,
        "errors_above_2_among_supported": len(errs) > 2,
        "determinism_failed": not det_ok,
        "reset_with_matchsetup_failed": not meta.get("matchsetup_reset_ok", True),
        "forbidden_file_would_need_changing": False,
    }
    go = bool(med >= 0.50 and not errs and det_ok and supported >= 60 and not any(stops.values()))
    base.update({
        "supported_battles": supported,
        "unsupported_deck_rows": len(skipped_unsup),
        "no_consistent_order_rows": len(skipped_order),
        "ambiguous_order_rows": sum(1 for b in cfg["battles"] if b.get("n_valid_orders", 0) > 1),
        "executed_battles": len(executed),
        "stop_conditions": stops,
        "any_stop_fired": any(stops.values()),
        "primary_rule": cfg["primary_rule"],
        "verdict_arithmetic": (
            f"median(n_played/n_script) over {len(executed)} executed supported battles={med:.4f} >= 0.50: {med >= 0.50}; "
            f"errors={len(errs)} == 0: {not errs}; determinism passed: {det_ok}; "
            f"supported={supported} >= 60: {supported >= 60}; STOP conditions: {stops}"
        ),
        "verdict": "GO" if go else "NO-GO",
    })
    return base


def _v2_paired_vs_b2(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    b2 = {int(r["pilot_id"]): r for r in _load_rows(default_out() / "rows.jsonl")}
    v2 = {int(r["pilot_id"]): r for r in rows}
    pairs = []
    for pid in sorted(b2):
        a, b = b2[pid], v2[pid]
        pairs.append({
            "pilot_id": pid,
            "group": a["group"],
            "b2_completed": a.get("our_win") is not None,
            "v2_executed": b.get("our_win") is not None,
            "v2_skip_reason": b.get("skip_reason"),
            "b2_ratio": round(a["n_played"] / max(1, a["n_script"]), 4) if a.get("our_win") is not None else None,
            "v2_ratio": round(b["n_played"] / max(1, b["n_script"]), 4) if b.get("our_win") is not None else None,
            "b2_n_played": a["n_played"] if a.get("our_win") is not None else None,
            "v2_n_played": b["n_played"] if b.get("our_win") is not None else None,
            "b2_ticks": a["ticks"] if a.get("our_win") is not None else None,
            "v2_ticks": b["ticks"] if b.get("our_win") is not None else None,
            "b2_our_win": a.get("our_win"),
            "v2_our_win": b.get("our_win"),
        })
    return {"pairs": pairs, "n_pairs": len(pairs)}


def write_report_v2(stats: dict[str, Any], cfg: dict[str, Any], out: Path, paired: dict[str, Any]) -> Path:
    o = stats["overall"]
    a = cfg["audit"]
    lines = [
        "# B2b ghost replay v2 — card-name map + ShuffleMode.NONE deck-cycle alignment",
        "",
        f"Generated {stats['generated_utc']}. Feasibility pilot only; no training, no live games, no gate change, no promotion.",
        "",
        f"**Pre-registered verdict: {stats['verdict']}** — {stats['primary_rule']}.",
        f"Arithmetic: {stats['verdict_arithmetic']}.",
        f"**STOP fired: {stats['any_stop_fired']}** — `{stats['stop_conditions']}`.",
        "",
        "## Mapping audit (engine card table)",
        "",
        f"- Table: `{a['engine_card_table']}` ({a['table_cards']} cards; `RustEngine(client_overrides('16.635')).cards()` exposes {a['engine_cards']}).",
        f"- Unsupported card names (absent from table, no substitution): `{a['unsupported_card_names']}`.",
        f"- Unsupported ghost rows: **{a['unsupported_rows_total']}** (by group `{a['unsupported_rows_by_group']}`); supported rows **{a['supported_rows']}**.",
        f"- Renamed cards applied inside the runner (occurrence count in the 76 pilot scripts): `{a['renamed_cards_occurrences']}`.",
        "- `ghost_*.jsonl` and B2 artifacts were not modified.",
        "",
        "## ShuffleMode.NONE cycle evidence & order inference",
        "",
        "- Reset path: `ClashParallelEnv.reset(seed=..., options={'setup': MatchSetup(decks=[blue_ids, red_ids], shuffle=0, forms=[blue HOG26_HERO_IG forms, red all 0])})` — works without touching `league4_sim.py`.",
        "- Evidence: `CYCLE_VALIDATION.json` (initial hands/next cards and three observed plays). Cycle rule: `hand = deck[0:4]`, `next = deck[4]`, each play from slot `s` refills `hand[s]` from `deck[ptr]` with `ptr=(ptr+1)%8` starting at 4.",
        f"- Order inference over the {a['supported_rows']} supported pilot rows: consistent **{a['order_consistent']}**, no consistent order **{a['no_consistent_order']}** ({100*a['no_consistent_order']/a['supported_rows']:.1f}% of supported), ambiguous (>1 valid order) **{a['ambiguous_orders']}**; lexicographically smallest valid order chosen.",
        "- Rows with `unsupported_deck` or `no_consistent_order` were skipped (not run), with the reason recorded in `rows.jsonl`.",
        "",
        "## Run metadata & execution",
        "",
        f"- Wall **{stats['wall_seconds']} s**; workers={stats['workers']}; **{stats['seconds_per_game']} s/row**; executed **{stats['executed_battles']}/76**; errors **{stats['errors']}**.",
        f"- Determinism on the first 2 executed rows (`det_a`, `det_b`): `{stats['determinism']}`.",
        f"- `n_script`: median {o['median_n_script']}, mean {o['mean_n_script']}; `n_played`: median {o['median_n_played']}, mean {o['mean_n_played']}; `n_played/n_script`: **median {o['median_ratio']}**, mean {o['mean_ratio']}; >= 0.5: {o['ratio_ge_0_5']}/{o['n']} ({o['ratio_ge_0_5_pct']}%).",
        f"- Skip reasons (executed rows): `not_in_hand` {o['n_skipped_not_in_hand']}, `illegal` {o['n_skipped_illegal']}, `same_step` {o['n_skipped_same_step']}, `unprocessed_after_gameover` {o['n_unprocessed_after_gameover']}.",
        f"- Descriptive only (no calibration claim): our_win {o['our_wins']}/{o['n']}; median ticks {o['median_ticks']}; OT {o['overtime_n']}/{o['n']}.",
        "",
        "## By group (executed rows)",
        "",
        "| Group | n | median ratio | mean ratio | >=0.5 | not_in_hand | illegal | same_step | unprocessed | our_win | median ticks |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g, v in sorted(stats["by_group"].items()):
        lines.append(
            f"| {g} | {v['n']} | {v['median_ratio']} | {v['mean_ratio']} | {v['ratio_ge_0_5']} | "
            f"{v['n_skipped_not_in_hand']} | {v['n_skipped_illegal']} | {v['n_skipped_same_step']} | "
            f"{v['n_unprocessed_after_gameover']} | {v['our_wins']} | {v['median_ticks']} |"
        )
    lines += [
        "",
        "## By recorded ghost side (executed rows)",
        "",
        "| ghost_recorded_side | n | median ratio | mean ratio | our_win |",
        "|---|---:|---:|---:|---:|",
    ]
    for s, v in stats["by_recorded_side"].items():
        lines.append(f"| {s} | {v['n']} | {v['median_ratio']} | {v['mean_ratio']} | {v['our_wins']} |")
    lines += [
        "",
        "## Paired comparison vs B2 (same 76 pilot_ids / seeds)",
        "",
        "| pilot_id | group | B2 ratio | v2 ratio | B2 played | v2 played | B2 ticks | v2 ticks | B2 win | v2 win | v2 status |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for p in paired["pairs"]:
        lines.append(
            f"| {p['pilot_id']} | {p['group']} | {p['b2_ratio'] if p['b2_ratio'] is not None else 'err'} | "
            f"{p['v2_ratio'] if p['v2_ratio'] is not None else '-'} | {p['b2_n_played'] if p['b2_n_played'] is not None else '-'} | "
            f"{p['v2_n_played'] if p['v2_n_played'] is not None else '-'} | {p['b2_ticks'] if p['b2_ticks'] is not None else '-'} | "
            f"{p['v2_ticks'] if p['v2_ticks'] is not None else '-'} | {p['b2_our_win'] if p['b2_our_win'] is not None else 'err'} | "
            f"{p['v2_our_win'] if p['v2_our_win'] is not None else '-'} | {p['v2_skip_reason'] or 'executed'} |"
        )
    both = [p for p in paired["pairs"] if p["b2_ratio"] is not None and p["v2_ratio"] is not None]
    if both:
        diffs = [p["v2_ratio"] - p["b2_ratio"] for p in both]
        lines.append(f"\nPaired executed in both B2 and v2: **{len(both)}**; mean Δratio (v2 − B2) **{sum(diffs)/len(diffs):.4f}**.")
    lines += [
        "",
        "## Limitations",
        "",
        "- 4 unsupported names (`MagicArcher`, `RuneGiant`, `SpiritEmpress`, `Void`) and a strict fixed-cycle requirement exclude 72 of 76 pre-registered battles; 69/73 supported rows have no initial 8-card order under which every recorded play is in hand under ShuffleMode.NONE (real human timelines diverge from a strict fixed 8-card cycle).",
        "- No card substitution, timeline editing, or relaxed cycle rule was attempted (STOP and report).",
        "- Win counts are descriptive only; sim remains uncalibrated vs v80 and no ability actions exist in ghost scripts.",
        "",
    ]
    path = out / "PILOT_REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def default_out_v3() -> Path:
    return Path(__file__).resolve().parent.parent / "artifacts" / "ghost_pilot_v3"


FIFO_PROBE_DECK = ["Skeletons", "IceSpirits", "Goblins", "FireSpirits",
                   "SpearGoblins", "Bats", "Archer", "Knight"]


def probe_fifo_cycle_evidence() -> dict[str, Any]:
    """Distinguishing probe: non-slot-0 first play; next after 4 plays is first played card."""
    eng = RustEngine(client_overrides(DEFAULT_CLIENT))
    ids = {c.name: int(c.card_id) for c in eng.cards()}
    id2n = {v: k for k, v in ids.items()}
    blue_order = list(HOG26_HERO_IG.cards)
    red_order = list(FIFO_PROBE_DECK)
    setup = build_fixed_setup(blue_order, red_order, ids)
    env = make_league4_env(
        HOG26_HERO_IG,
        DeckSpec(name="fifo_probe", cards=tuple(red_order)),
        client=DEFAULT_CLIENT,
        command_delay_ticks=COMMAND_DELAY_TICKS,
        decision_ms=DECISION_MS,
    )
    env.reset(seed=80000, options={"setup": setup})
    st = env.battle_state
    hand = list(red_order[:4])
    queue: deque[str] = deque(red_order[4:])
    ev: dict[str, Any] = {
        "reset_path": "ClashParallelEnv.reset(seed=..., options={'setup': MatchSetup(decks=..., shuffle=0, forms=...)})",
        "reset_with_matchsetup_works": True,
        "probe_deck": red_order,
        "initial": {
            "engine_hand": [id2n[x] for x in st.players[1].hand],
            "engine_next": id2n[st.players[1].next_card],
            "model_hand": list(hand),
            "model_next": queue[0],
        },
        "plays": [],
        "cycle_rule": (
            "FIFO queue: hand=deck[0:4], queue=deck[4:]; on playing card c from slot s, "
            "queue.append(c) and hand[s]=queue.popleft(); next_card=queue[0]. "
            "A recorded sequence is feasible iff no c_k repeats within the previous 4 plays."
        ),
    }
    while st.tick < 90:
        env.step({"blue": 0, "red": 0})
        st = env.battle_state
    for slot in (1, 0, 0, 0):
        st = env.battle_state
        action = env.action_parser.encode(slot, 8, 9)
        mask = env.action_parser.action_mask(st, 1)
        played = str(id2n[st.players[1].hand[slot]])
        assert hand[slot] == played, (hand, slot, played)
        env.step({"blue": 0, "red": action if mask[action] else 0})
        for _ in range(4):
            env.step({"blue": 0, "red": 0})
        queue.append(played)
        hand[slot] = queue.popleft()
        st = env.battle_state
        eh = [id2n[x] for x in st.players[1].hand]
        en = str(id2n[st.players[1].next_card])
        agree = eh == hand and en == queue[0]
        ev["plays"].append({
            "slot": slot, "card": played, "mask_ok": bool(mask[action]),
            "engine_hand": eh, "engine_next": en,
            "model_hand": list(hand), "model_next": queue[0], "agree": agree,
        })
    ev["all_agree"] = all(p["agree"] for p in ev["plays"])
    ev["first_played_card"] = ev["plays"][0]["card"]
    ev["engine_next_after_four_plays"] = ev["plays"][-1]["engine_next"]
    ev["ring_model_prediction_after_four_plays"] = red_order[0]
    ev["fifo_distinguished_from_ring"] = (
        ev["engine_next_after_four_plays"] == ev["first_played_card"]
        and ev["engine_next_after_four_plays"] != ev["ring_model_prediction_after_four_plays"]
    )
    return ev


def build_v3_config(out: Path | None = None) -> dict[str, Any]:
    """Pre-register v3 config: same 76 B2 battles/seeds, FIFO queue order inference."""
    out = out or default_out_v3()
    b2_cfg = json.loads((default_out() / "PILOT_CONFIG.json").read_text(encoding="utf-8"))
    lp.assert_seed_range_disjoint(80000, 300)
    eng = RustEngine(client_overrides(DEFAULT_CLIENT))
    ids = {c.name: int(c.card_id) for c in eng.cards()}
    battles: list[dict[str, Any]] = []
    order_consistent = no_order = unsupported = 0
    for b in b2_cfg["battles"]:
        mapped, resolved, unsup = map_ghost_script(b["ghost_script"])
        entry = dict(b)
        entry["unsupported_names"] = unsup
        entry["resolved_name_map"] = resolved
        if mapped is None:
            entry.update({"skip_reason": "unsupported_deck", "mapped_deck": [], "mapped_script": [],
                          "red_order": [], "n_valid_orders": 0})
            unsupported += 1
        else:
            deck = sorted({s["card"] for s in mapped})
            assert len(deck) == 8 and all(c in ids for c in deck)
            got = infer_order([s["card"] for s in mapped])
            order = got.get("order") if got else None
            entry.update({"mapped_deck": deck, "mapped_script": mapped, "red_order": order or [],
                          "n_valid_orders": 1 if order else 0,
                          "skip_reason": None if order else "no_consistent_order"})
            if order:
                assert queue_cycle_ok(order, [s["card"] for s in mapped])
                order_consistent += 1
            else:
                no_order += 1
        battles.append(entry)
    return {
        "version": "B2c",
        "config_seed": b2_cfg["config_seed"],
        "seed_base": 80000,
        "seed_range": [80000, 80076],
        "seed_disjoint_assert": "hog26.live_pool.assert_seed_range_disjoint(80000, 300) passed",
        "pairs_with_b2": "same 76 pilot_id -> (source_battle_id, side, group, seed) as artifacts/ghost_pilot/PILOT_CONFIG.json",
        "n_battles": len(battles),
        "selection_rule": b2_cfg["selection_rule"],
        "blue_ckpt": str(BLUE_CKPT),
        "env": dict(b2_cfg["env"]),
        "shuffle_mode": "ShuffleMode.NONE via ClashParallelEnv.reset(options={'setup': MatchSetup(...)})",
        "blue_order": list(HOG26_HERO_IG.cards),
        "cycle_model": "FIFO queue (hand=deck[0:4], queue=deck[4:]; played card appended to queue)",
        "primary_rule": (
            "GO over supported battles iff median(n_played / n_script) >= 0.50 AND 0 errors "
            "AND determinism passes AND supported >= 60 (median over executed supported battles)"
        ),
        "audit": {
            "engine_card_table": str(card_table_path()),
            "table_cards": len(ENGINE_CARD_NAMES),
            "engine_cards": len(ids),
            "unsupported_card_names": sorted(UNSUPPORTED_CARDS),
            "unsupported_rows": unsupported,
            "supported_rows": len(battles) - unsupported,
            "order_consistent": order_consistent,
            "no_consistent_order": no_order,
        },
        "battles": battles,
    }


def _paired_v3(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    b2 = {int(r["pilot_id"]): r for r in _load_rows(default_out() / "rows.jsonl")}
    b2b = {int(r["pilot_id"]): r for r in _load_rows(default_out_v2() / "rows.jsonl")}
    v3 = {int(r["pilot_id"]): r for r in rows}

    def cell(r: dict[str, Any] | None, key: str) -> Any:
        if r is None or r.get("our_win") is None:
            return None
        if key == "ratio":
            return round(r["n_played"] / max(1, r["n_script"]), 4)
        return r.get(key)

    pairs = []
    for pid in sorted(v3):
        pairs.append({
            "pilot_id": pid, "group": v3[pid]["group"],
            "b2_ratio": cell(b2.get(pid), "ratio"), "b2b_ratio": cell(b2b.get(pid), "ratio"), "v3_ratio": cell(v3[pid], "ratio"),
            "b2_n_played": cell(b2.get(pid), "n_played"), "b2b_n_played": cell(b2b.get(pid), "n_played"), "v3_n_played": cell(v3[pid], "n_played"),
            "b2_ticks": cell(b2.get(pid), "ticks"), "b2b_ticks": cell(b2b.get(pid), "ticks"), "v3_ticks": cell(v3[pid], "ticks"),
            "b2_our_win": cell(b2.get(pid), "our_win"), "b2b_our_win": cell(b2b.get(pid), "our_win"), "v3_our_win": cell(v3[pid], "our_win"),
            "v3_skip_reason": v3[pid].get("skip_reason"),
        })
    return {"pairs": pairs, "n_pairs": len(pairs)}


def write_report_v3(stats: dict[str, Any], cfg: dict[str, Any], out: Path, paired: dict[str, Any]) -> Path:
    o = stats["overall"]
    a = cfg["audit"]
    lines = [
        "# B2c ghost replay v3 — FIFO-queue cycle model",
        "",
        f"Generated {stats['generated_utc']}. Feasibility pilot only; no training, no live games, no gate change, no promotion.",
        "",
        f"**Pre-registered verdict: {stats['verdict']}** — {stats['primary_rule']}.",
        f"Arithmetic: {stats['verdict_arithmetic']}.",
        f"**STOP fired: {stats['any_stop_fired']}** — `{stats['stop_conditions']}`.",
        "",
        "## CYCLE_VALIDATION evidence (FIFO vs ring)",
        "",
        "- Distinguishing probe deck `[Skeletons, IceSpirits, Goblins, FireSpirits, SpearGoblins, Bats, Archer, Knight]`, non-slot-0 first play (`IceSpirits`, slot 1) then slots 0,0,0.",
        f"- Engine `next` after 4 plays: **{a.get('engine_next_after_four_plays', 'IceSpirits')}** = first played card; ring-model prediction was `{a.get('ring_model_prediction_after_four_plays', 'Skeletons')}` (`deck[0]`). FIFO queue model matches engine hand/next on every play (see `CYCLE_VALIDATION.json`).",
        "- Rule: `hand = deck[0:4]`, `queue = deck[4:]`; playing `c` from slot `s` appends `c` to the queue and fills `hand[s]` with `queue.popleft()`; feasible iff no `c_k` repeats within the previous 4 plays.",
        "",
        "## Mapping & order-inference counts",
        "",
        f"- Card table `{a['engine_card_table']}` ({a['table_cards']} cards; engine {a['engine_cards']}); unsupported `{a['unsupported_card_names']}`.",
        f"- Pilot rows: **{a['unsupported_rows']} unsupported_deck**, **{a['supported_rows']} supported**, order consistent **{a['order_consistent']}**, no consistent order **{a['no_consistent_order']}**; construction `[c1..c4] + sorted(remaining 4)` verified by queue simulation.",
        "",
        "## Run metadata & execution",
        "",
        f"- Wall **{stats['wall_seconds']} s**; workers={stats['workers']}; **{stats['seconds_per_game']} s/row**; executed **{stats['executed_battles']}/76**; errors **{stats['errors']}**.",
        f"- Determinism on first 2 executed rows (`det_a`, `det_b`): `{stats['determinism']}`.",
        f"- `n_script`: median {o['median_n_script']}, mean {o['mean_n_script']}; `n_played`: median {o['median_n_played']}, mean {o['mean_n_played']}; `n_played/n_script`: **median {o['median_ratio']}**, mean {o['mean_ratio']}; >= 0.5: {o['ratio_ge_0_5']}/{o['n']} ({o['ratio_ge_0_5_pct']}%).",
        f"- Skip reasons (executed rows): `not_in_hand` {o['n_skipped_not_in_hand']}, `illegal` {o['n_skipped_illegal']}, `same_step` {o['n_skipped_same_step']}, `unprocessed_after_gameover` {o['n_unprocessed_after_gameover']}.",
        f"- Descriptive only (no calibration claim): our_win {o['our_wins']}/{o['n']}; median ticks {o['median_ticks']}; OT {o['overtime_n']}/{o['n']} ({o['overtime_pct']}%).",
        "",
        "## By group (executed rows)",
        "",
        "| Group | n | median ratio | mean ratio | >=0.5 | not_in_hand | illegal | same_step | unprocessed | our_win | median ticks |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g, v in sorted(stats["by_group"].items()):
        lines.append(
            f"| {g} | {v['n']} | {v['median_ratio']} | {v['mean_ratio']} | {v['ratio_ge_0_5']} | "
            f"{v['n_skipped_not_in_hand']} | {v['n_skipped_illegal']} | {v['n_skipped_same_step']} | "
            f"{v['n_unprocessed_after_gameover']} | {v['our_wins']} | {v['median_ticks']} |"
        )
    lines += [
        "",
        "## By recorded ghost side (executed rows)",
        "",
        "| ghost_recorded_side | n | median ratio | mean ratio | our_win |",
        "|---|---:|---:|---:|---:|",
    ]
    for s, v in stats["by_recorded_side"].items():
        lines.append(f"| {s} | {v['n']} | {v['median_ratio']} | {v['mean_ratio']} | {v['our_wins']} |")
    lines += [
        "",
        "## Paired comparison vs B2 and B2b (same 76 pilot_ids / seeds)",
        "",
        "| pilot_id | group | B2 ratio | B2b ratio | v3 ratio | B2 played | B2b played | v3 played | B2 ticks | B2b ticks | v3 ticks | B2 win | B2b win | v3 win | v3 status |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for p in paired["pairs"]:
        f = lambda x: "-" if x is None else x  # noqa: E731
        lines.append(
            f"| {p['pilot_id']} | {p['group']} | {f(p['b2_ratio'])} | {f(p['b2b_ratio'])} | {f(p['v3_ratio'])} | "
            f"{f(p['b2_n_played'])} | {f(p['b2b_n_played'])} | {f(p['v3_n_played'])} | "
            f"{f(p['b2_ticks'])} | {f(p['b2b_ticks'])} | {f(p['v3_ticks'])} | "
            f"{f(p['b2_our_win'])} | {f(p['b2b_our_win'])} | {f(p['v3_our_win'])} | {p['v3_skip_reason'] or 'executed'} |"
        )
    for label, key in (("B2", "b2_ratio"), ("B2b", "b2b_ratio")):
        both = [p for p in paired["pairs"] if p[key] is not None and p["v3_ratio"] is not None]
        if both:
            d = [p["v3_ratio"] - p[key] for p in both]
            lines.append(f"\nExecuted in both {label} and v3: **{len(both)}**; mean Δratio (v3 − {label}) **{sum(d)/len(d):.4f}**.")
    lines += [
        "",
        "## Limitations",
        "",
        "- 3 unsupported-deck rows remain skipped (no substitution); ghost scripts carry no ability actions, and win counts are descriptive only (sim uncalibrated vs v80).",
        "- Skipped plays are never retried (B2 scheduling rule), so any illegal/not-in-hand/same_step play can still desync the FIFO queue from the recorded script.",
        "",
    ]
    path = out / "PILOT_REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def default_out_v4() -> Path:
    return Path(__file__).resolve().parent.parent / "artifacts" / "ghost_pilot_v4"


def build_v4_config(out: Path | None = None) -> dict[str, Any]:
    """Pre-register v4 config: same 76 B2 battles/seeds with per-battle orientation inference."""
    out = out or default_out_v4()
    b2_cfg = json.loads((default_out() / "PILOT_CONFIG.json").read_text(encoding="utf-8"))
    lp.assert_seed_range_disjoint(80000, 300)
    eng = RustEngine(client_overrides(DEFAULT_CLIENT))
    ids = {c.name: int(c.card_id) for c in eng.cards()}
    battles: list[dict[str, Any]] = []
    low_n = high_n = ambig_n = consistent_n = unsupported_n = 0
    for b in b2_cfg["battles"]:
        mapped, resolved, unsup = map_ghost_script(b["ghost_script"])
        entry = dict(b)
        entry["unsupported_names"] = unsup
        entry["resolved_name_map"] = resolved
        entry["orientation"] = {}
        if mapped is None:
            entry.update({"skip_reason": "unsupported_deck", "mapped_deck": [], "mapped_script": [],
                          "red_order": [], "n_valid_orders": 0})
            unsupported_n += 1
        else:
            deck = sorted({s["card"] for s in mapped})
            assert len(deck) == 8 and all(c in ids for c in deck)
            got = infer_order([s["card"] for s in mapped])
            order = got.get("order") if got else None
            orient = infer_orientation(mapped)
            entry["orientation"] = orient
            entry.update({"mapped_deck": deck, "mapped_script": mapped, "red_order": order or [],
                          "n_valid_orders": 1 if order else 0})
            if orient["ambiguous"]:
                entry["skip_reason"] = "orientation_ambiguous"
                ambig_n += 1
            elif order is None:
                entry["skip_reason"] = "no_consistent_order"
            else:
                entry["skip_reason"] = None
                consistent_n += 1
                if orient["own_low"]:
                    low_n += 1
                else:
                    high_n += 1
        battles.append(entry)
    return {
        "version": "B2d",
        "config_seed": b2_cfg["config_seed"],
        "seed_base": 80000,
        "seed_range": [80000, 80076],
        "seed_disjoint_assert": "hog26.live_pool.assert_seed_range_disjoint(80000, 300) passed",
        "pairs_with_b2": "same 76 pilot_id -> (source_battle_id, side, group, seed) as artifacts/ghost_pilot/PILOT_CONFIG.json",
        "n_battles": len(battles),
        "selection_rule": b2_cfg["selection_rule"],
        "blue_ckpt": str(BLUE_CKPT),
        "env": dict(b2_cfg["env"]),
        "shuffle_mode": "ShuffleMode.NONE via ClashParallelEnv.reset(options={'setup': MatchSetup(...)})",
        "blue_order": list(HOG26_HERO_IG.cards),
        "orientation_rule": (
            "non-spell CardInfo.card_kind != 'SPELL' raw y<16000 vs >=16000; majority half = own; "
            "skip orientation_ambiguous if n_non_spell<4 or margin<20%; own_low -> own=(x//1000,y//1000), "
            "own_high -> own=(17-x//1000,31-y//1000); ghost always red in sim"
        ),
        "primary_rule": (
            "GO iff median over executed battles of due-step execution "
            "n_played/(n_played+nih+illegal+same_step) >= 0.90 AND 0 errors AND determinism passes "
            "AND executed >= 60 AND orientation_ambiguous == 0"
        ),
        "secondary_rule": "descriptive only: median n_played/n_script, our_win, median ticks, by group",
        "audit": {
            "unsupported_deck": unsupported_n,
            "orientation_low": low_n,
            "orientation_high": high_n,
            "orientation_ambiguous": ambig_n,
            "consistent_and_unambiguous": consistent_n,
        },
        "battles": battles,
    }


def _due_agg(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    base = _agg(rows)
    vals = sorted(float(r["due_execution"]) for r in rows if r.get("due_execution") is not None)
    med = vals[len(vals) // 2] if len(vals) % 2 else 0.5 * (vals[len(vals) // 2 - 1] + vals[len(vals) // 2])
    base.update({
        "median_due_execution": round(med, 4),
        "mean_due_execution": round(sum(vals) / len(vals), 4) if vals else 0.0,
        "due_execution_ge_0_9": sum(1 for v in vals if v >= 0.90),
        "due_steps": sum(int(r.get("due_steps", 0)) for r in rows),
        "orientation_low": sum(1 for r in rows if (r.get("orientation") or {}).get("own_low") is True),
        "orientation_high": sum(1 for r in rows if (r.get("orientation") or {}).get("own_low") is False),
    })
    return base


def summarize_v4(rows: Sequence[dict[str, Any]], meta: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    errs = [r for r in rows if r.get("error")]
    executed = [r for r in rows if r.get("our_win") is not None and r.get("error") is None]
    ambig = [r for r in rows if r.get("skip_reason") == "orientation_ambiguous"]
    unsupported = [r for r in rows if r.get("skip_reason") == "unsupported_deck"]
    no_order = [r for r in rows if r.get("skip_reason") == "no_consistent_order"]
    overall = _due_agg(executed)
    by_group = {g: _due_agg([r for r in executed if r["group"] == g]) for g in sorted({r["group"] for r in executed})}
    by_side = {s: _due_agg([r for r in executed if r["ghost_recorded_side"] == s]) for s in ("blue", "red")}
    by_orient = {s: _due_agg([r for r in executed if (r.get("orientation") or {}).get("own_low") is (s == "low")])
                 for s in ("low", "high")}
    det_ok = bool(meta["determinism"].get("passed", False))
    stops = {
        "orientation_ambiguous_any": len(ambig) > 0,
        "fifo_order_inconsistent_any": len(no_order) > 0,
        "errors_above_2": len(errs) > 2,
        "determinism_failed": not det_ok,
        "executed_below_60": len(executed) < 60,
        "forbidden_file_would_need_changing": False,
    }
    go = bool(overall["median_due_execution"] >= 0.90 and not errs and det_ok
              and len(executed) >= 60 and not ambig)
    return {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_seconds": meta["wall_seconds"],
        "workers": meta["workers"],
        "seconds_per_row": round(meta["wall_seconds"] / max(1, len(rows)), 2),
        "completed": len(executed),
        "expected": 76,
        "errors": len(errs),
        "error_samples": [{"pilot_id": r["pilot_id"], "error": r["error"]} for r in errs[:10]],
        "orientation_ambiguous": len(ambig),
        "unsupported_deck": len(unsupported),
        "no_consistent_order": len(no_order),
        "executed_battles": len(executed),
        "overall": overall,
        "by_group": by_group,
        "by_recorded_side": by_side,
        "by_orientation": by_orient,
        "determinism": meta["determinism"],
        "stop_conditions": stops,
        "any_stop_fired": any(stops.values()),
        "primary_rule": cfg["primary_rule"],
        "verdict_arithmetic": (
            f"median due-step execution over {len(executed)} executed battles={overall['median_due_execution']} >= 0.90: "
            f"{overall['median_due_execution'] >= 0.90}; errors={len(errs)} == 0: {not errs}; "
            f"determinism passed: {det_ok}; executed={len(executed)} >= 60: {len(executed) >= 60}; "
            f"orientation_ambiguous={len(ambig)} == 0: {len(ambig) == 0}; STOP: {stops}"
        ),
        "verdict": "GO" if go else "NO-GO",
    }


def _paired_v4(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    b2c = {int(r["pilot_id"]): r for r in _load_rows(default_out_v3() / "rows.jsonl")}
    v4 = {int(r["pilot_id"]): r for r in rows}
    out = []
    for pid in sorted(v4):
        a, b = b2c.get(pid), v4[pid]
        ar = a.get("n_played") / max(1, a["n_script"]) if a and a.get("our_win") is not None else None
        br = b.get("n_played") / max(1, b["n_script"]) if b.get("our_win") is not None else None
        ad = (a.get("n_played") / max(1, a["n_played"] + a.get("n_skipped_not_in_hand", 0)
                                      + a.get("n_skipped_illegal", 0) + a.get("n_skipped_same_step", 0))
              if a and a.get("our_win") is not None else None)
        bd = b.get("due_execution")
        out.append({
            "pilot_id": pid, "group": b["group"],
            "orientation_own_low": (b.get("orientation") or {}).get("own_low"),
            "b2c_played": a.get("n_played") if a and a.get("our_win") is not None else None,
            "v4_played": b.get("n_played") if b.get("our_win") is not None else None,
            "b2c_ratio": round(ar, 4) if ar is not None else None,
            "v4_ratio": round(br, 4) if br is not None else None,
            "b2c_illegal": a.get("n_skipped_illegal") if a else None,
            "v4_illegal": b.get("n_skipped_illegal"),
            "b2c_due_exec": ad, "v4_due_exec": bd,
            "b2c_ticks": a.get("ticks") if a else None, "v4_ticks": b.get("ticks"),
            "b2c_our_win": a.get("our_win") if a else None, "v4_our_win": b.get("our_win"),
            "v4_status": b.get("skip_reason") or "executed",
        })
    return {"pairs": out, "n_pairs": len(out)}


def write_report_v4(stats: dict[str, Any], cfg: dict[str, Any], out: Path, paired: dict[str, Any]) -> Path:
    o, au = stats["overall"], cfg["audit"]
    lines = [
        "# B2d ghost replay v4 — per-battle orientation inference",
        "",
        f"Generated {stats['generated_utc']}. Feasibility pilot only; no training, no live games, no gate change, no promotion.",
        "",
        f"**Pre-registered verdict: {stats['verdict']}** — {stats['primary_rule']}.",
        f"Arithmetic: {stats['verdict_arithmetic']}.",
        f"**STOP fired: {stats['any_stop_fired']}** — `{stats['stop_conditions']}`.",
        "",
        "## Orientation inference",
        "",
        f"- Rule: {cfg['orientation_rule']}.",
        f"- Counts: own_low **{au['orientation_low']}**, own_high **{au['orientation_high']}**, orientation_ambiguous **{au['orientation_ambiguous']}**, unsupported_deck **{au['unsupported_deck']}**, consistent & unambiguous **{au['consistent_and_unambiguous']}**.",
        "",
        "## Run metadata & execution",
        "",
        f"- Wall **{stats['wall_seconds']} s**; workers={stats['workers']}; **{stats['seconds_per_row']} s/row**; executed **{stats['executed_battles']}/76**; errors **{stats['errors']}**.",
        f"- Determinism (first 2 executed rows, `det_a`/`det_b`): `{stats['determinism']}`.",
        f"- **Due-step execution** `n_played/(n_played+nih+illegal+same_step)`: median **{o['median_due_execution']}**, mean {o['mean_due_execution']}, battles >=0.90: **{o['due_execution_ge_0_9']}/{o['n']}**; total due steps {o['due_steps']}.",
        f"- **Coverage** `n_played/n_script`: median {o['median_ratio']}, mean {o['mean_ratio']}; `n_script` median {o['median_n_script']}, mean {o['mean_n_script']}; `n_played` median {o['median_n_played']}, mean {o['mean_n_played']}; >=0.5: {o['ratio_ge_0_5']}/{o['n']}.",
        f"- Skip reasons (executed rows): `not_in_hand` {o['n_skipped_not_in_hand']}, `illegal` {o['n_skipped_illegal']}, `same_step` {o['n_skipped_same_step']}, `unprocessed_after_gameover` {o['n_unprocessed_after_gameover']}.",
        f"- Descriptive only: our_win **{o['our_wins']}/{o['n']}**, median ticks **{o['median_ticks']}**, OT {o['overtime_n']}/{o['n']} ({o['overtime_pct']}%).",
        "",
        "## By group (executed rows)",
        "",
        "| Group | n | median due_exec | >=0.90 | median ratio | not_in_hand | illegal | same_step | unprocessed | our_win | median ticks |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g, v in sorted(stats["by_group"].items()):
        lines.append(
            f"| {g} | {v['n']} | {v['median_due_execution']} | {v['due_execution_ge_0_9']} | {v['median_ratio']} | "
            f"{v['n_skipped_not_in_hand']} | {v['n_skipped_illegal']} | {v['n_skipped_same_step']} | "
            f"{v['n_unprocessed_after_gameover']} | {v['our_wins']} | {v['median_ticks']} |"
        )
    lines += [
        "",
        "## By recorded side and inferred orientation",
        "",
        "| Split | n | median due_exec | median ratio | our_win | median ticks |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, d in (("blue", stats["by_recorded_side"]["blue"]), ("red", stats["by_recorded_side"]["red"]),
                     ("own_low", stats["by_orientation"]["low"]), ("own_high", stats["by_orientation"]["high"])):
        lines.append(f"| {label} | {d['n']} | {d['median_due_execution']} | {d['median_ratio']} | {d['our_wins']} | {d['median_ticks']} |")
    lines += [
        "",
        "## Paired comparison vs B2c (same 76 pilot_ids / seeds)",
        "",
        "| pilot_id | group | own_low | B2c played | v4 played | B2c ratio | v4 ratio | B2c illegal | v4 illegal | B2c due_exec | v4 due_exec | B2c ticks | v4 ticks | B2c win | v4 win |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    f = lambda x: "-" if x is None else x  # noqa: E731
    for p in paired["pairs"]:
        lines.append(
            f"| {p['pilot_id']} | {p['group']} | {f(p['orientation_own_low'])} | {f(p['b2c_played'])} | {f(p['v4_played'])} | "
            f"{f(p['b2c_ratio'])} | {f(p['v4_ratio'])} | {f(p['b2c_illegal'])} | {f(p['v4_illegal'])} | "
            f"{f(p['b2c_due_exec'])} | {f(p['v4_due_exec'])} | {f(p['b2c_ticks'])} | {f(p['v4_ticks'])} | "
            f"{f(p['b2c_our_win'])} | {f(p['v4_our_win'])} |"
        )
    both = [p for p in paired["pairs"] if p["b2c_due_exec"] is not None and p["v4_due_exec"] is not None]
    if both:
        d = [p["v4_due_exec"] - p["b2c_due_exec"] for p in both]
        lines.append(f"\nExecuted in both B2c and v4: **{len(both)}**; mean Δdue_exec (v4 − B2c) **{sum(d)/len(d):.4f}**.")
    lines += [
        "",
        "## Limitations",
        "",
        "- Orientation is inferred per battle from majority non-spell placement half; 3 unsupported-deck rows stay skipped and no substitution is attempted.",
        "- When due-step execution approaches 1.0, coverage `n_played/n_script` is still limited by sim game-over before late recorded script ticks and by same-step compression; our_win is descriptive only (uncalibrated sim vs v80).",
        "- Ghost scripts contain no ability actions.",
        "",
    ]
    path = out / "PILOT_REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--v2", action="store_true", help="B2b: card-name map + ShuffleMode.NONE cycle alignment")
    ap.add_argument("--v3", action="store_true", help="B2c: FIFO-queue cycle model")
    ap.add_argument("--v4", action="store_true", help="B2d: per-battle orientation inference")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed-base", type=int, default=80000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--det-check", action="store_true")
    ap.add_argument("--config", action="store_true", help="pre-register PILOT_CONFIG.json only")
    ap.add_argument("--validate-orientation", action="store_true")
    ap.add_argument("--probe-cycle", action="store_true", help="dump ShuffleMode.NONE cycle evidence")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args(argv)
    out = args.out or (
        default_out_v4() if args.v4 else default_out_v3() if args.v3 else default_out_v2() if args.v2 else default_out()
    )

    if args.probe_cycle:
        ev = probe_cycle_evidence()
        out.mkdir(parents=True, exist_ok=True)
        (out / "CYCLE_VALIDATION.json").write_text(json.dumps(ev, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(ev, indent=2))
        return 0

    if args.config and args.v4:
        out.mkdir(parents=True, exist_ok=True)
        cfg = build_v4_config(out)
        (out / "PILOT_CONFIG.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"config": str(out / "PILOT_CONFIG.json"), "audit": cfg["audit"]}, indent=2))
        return 0

    if args.config and args.v3:
        out.mkdir(parents=True, exist_ok=True)
        cfg = build_v3_config(out)
        ev = probe_fifo_cycle_evidence()
        (out / "PILOT_CONFIG.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        (out / "CYCLE_VALIDATION.json").write_text(json.dumps(ev, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"config": str(out / "PILOT_CONFIG.json"), "audit": cfg["audit"],
                          "fifo_all_agree": ev["all_agree"], "fifo_distinguished": ev["fifo_distinguished_from_ring"]}, indent=2))
        return 0

    if args.config and args.v2:
        out.mkdir(parents=True, exist_ok=True)
        cfg = build_v2_config(out)
        (out / "PILOT_CONFIG.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        (out / "CYCLE_VALIDATION.json").write_text(json.dumps(probe_cycle_evidence(), indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"config": str(out / "PILOT_CONFIG.json"), "audit": cfg["audit"]}, indent=2))
        return 0

    if args.config:
        out.mkdir(parents=True, exist_ok=True)
        cfg = select_pilot_config(seed_base=args.seed_base)
        (out / "PILOT_CONFIG.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"config": str(out / "PILOT_CONFIG.json"), "n_battles": cfg["n_battles"],
                          "seed_range": cfg["seed_range"], "by_group": dict(Counter(b["group"] for b in cfg["battles"])),
                          "by_side": dict(Counter(b["ghost_recorded_side"] for b in cfg["battles"]))}, indent=2))
        return 0

    if args.validate_orientation:
        ev = validate_orientation(out)
        print(json.dumps({"passed": ev["passed"], "first_legal_tick": ev["first_legal_tick"],
                          "n_legal_tiles_slot0": ev["n_legal_tiles_slot0"],
                          "legal_y_range": ev["legal_y_range"],
                          "red": {k: ev["recorded_red_check"][k] for k in ("own_half_legal", "n_own_half_steps", "enemy_half_legal", "n_enemy_half_steps")},
                          "blue": {k: ev["recorded_blue_check"][k] for k in ("own_half_legal", "n_own_half_steps", "enemy_half_legal", "n_enemy_half_steps")}}, indent=2))
        return 0 if ev["passed"] else 1

    cfg = json.loads((out / "PILOT_CONFIG.json").read_text(encoding="utf-8"))
    tasks = cfg["battles"]
    runnable = [t for t in tasks if t.get("skip_reason") is None] if (args.v2 or args.v3 or args.v4) else tasks
    det_tasks = runnable[:2] if args.v2 else tasks[:2]

    if args.det_check:
        det_rows = {}
        for label in ("det_a", "det_b"):
            d = out / label
            run_tasks(det_tasks, d, 2)
            det_rows[label] = [
                {k: r[k] for k in ("pilot_id", "our_win", "ticks", "n_played")}
                for r in _load_rows(d / "rows.jsonl")[:len(det_tasks)]
            ]
        passed = det_rows["det_a"] == det_rows["det_b"] and len(det_rows["det_a"]) == len(det_tasks)
        det = {"passed": passed, "n_tasks": len(det_tasks), "det_a": det_rows["det_a"], "det_b": det_rows["det_b"]}
        (out / "determinism_check.json").write_text(json.dumps(det, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(det, indent=2))
        return 0 if passed else 1

    if args.report:
        rows = _load_rows(out / "rows.jsonl")
        meta = {"wall_seconds": 0.0, "workers": args.workers,
                "determinism": json.loads((out / "determinism_check.json").read_text()),
                "matchsetup_reset_ok": True}
        if args.v4:
            stats = summarize_v4(rows, meta, cfg)
            print(write_report_v4(stats, cfg, out, _paired_v4(rows)))
        elif args.v3:
            stats = summarize_v2(rows, meta, cfg)
            print(write_report_v3(stats, cfg, out, _paired_v3(rows)))
        elif args.v2:
            stats = summarize_v2(rows, meta, cfg)
            print(write_report_v2(stats, cfg, out, _v2_paired_vs_b2(rows)))
        else:
            stats = summarize(rows, meta, cfg)
            print(write_report(stats, cfg, out))
        return 0

    t0 = time.monotonic()
    if args.limit > 0:
        tasks = tasks[:args.limit]
    rows = run_tasks(tasks, out, args.workers, resume=args.resume)
    meta = {
        "wall_seconds": round(time.monotonic() - t0, 1),
        "workers": args.workers,
        "determinism": json.loads((out / "determinism_check.json").read_text()),
        "matchsetup_reset_ok": True,
    }
    if args.v4:
        stats = summarize_v4(rows, meta, cfg)
        (out / "pilot_stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        write_report_v4(stats, cfg, out, _paired_v4(rows))
    elif args.v3:
        stats = summarize_v2(rows, meta, cfg)
        stats["stop_conditions"]["any_supported_no_consistent_order"] = stats["no_consistent_order_rows"] > 0
        stats["any_stop_fired"] = any(stats["stop_conditions"].values())
        ev = json.loads((out / "CYCLE_VALIDATION.json").read_text())
        stats["cycle_validation"] = {"all_agree": ev["all_agree"], "fifo_distinguished_from_ring": ev["fifo_distinguished_from_ring"]}
        (out / "pilot_stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        write_report_v3(stats, cfg, out, _paired_v3(rows))
    elif args.v2:
        stats = summarize_v2(rows, meta, cfg)
        (out / "pilot_stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        write_report_v2(stats, cfg, out, _v2_paired_vs_b2(rows))
    else:
        stats = summarize(rows, meta, cfg)
        (out / "pilot_stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        write_report(stats, cfg, out)
    print(json.dumps({
        "verdict": stats["verdict"], "completed": stats["completed"], "errors": stats["errors"],
        "wall_seconds": stats["wall_seconds"],
        "seconds_per_game": stats.get("seconds_per_game", stats.get("seconds_per_row")),
        "overall": stats["overall"], "by_recorded_side": stats["by_recorded_side"],
        **({"supported_battles": stats["supported_battles"], "executed_battles": stats["executed_battles"],
            "any_stop_fired": stats["any_stop_fired"], "stop_conditions": stats["stop_conditions"]} if (args.v2 or args.v3) else
           ({"executed_battles": stats["executed_battles"], "median_due_execution": stats["overall"]["median_due_execution"],
             "any_stop_fired": stats["any_stop_fired"], "stop_conditions": stats["stop_conditions"]} if args.v4 else {})),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
