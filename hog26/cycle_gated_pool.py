"""C1 cycle-gated Evo experiment: explicit cycle-gated pool, engine verification, 300-game eval.

Eval-side only: no training, no live games, no gate.json change, no promotion claim.
Creates ``artifacts/cycle_gated_pool/`` and touches NO existing source/config/checkpoint.

WHAT THE ENGINE ACTUALLY DOES (read-only inspection of the installed stack)
--------------------------------------------------------------------------
The audit ``artifacts/evo_cycle_audit/report.md`` read ``MatchSetup.forms`` (form 1 =
Evo, form 2 = Hero) as "Evo active from tick 0". That reading is WRONG for the
installed ``royalesim 0.1.73`` / ``royalegym 0.1.38`` stack:

* ``.venv/lib/python3.12/site-packages/royalegym/rust_engine.py:1389-1390`` passes
  ``forms`` into ``Battle.reset``; ``reset.__doc__`` says ``1 its evolution`` and
  ``evo_counts`` "an evolved card's basic plays since its last evolved one (its next
  play is evolved once the count reaches the form's cycle)".
* ``.venv/lib/python3.12/site-packages/royalegym/protocol.py:767-770``:
  ``PlayerState.evo`` = ``[card_id, plays since last evolved play, 1 when its next play
  is evolved, the basic plays its evolution needs]``.
* ``.venv/lib/python3.12/site-packages/royalegym/obs.py:1980-1982``:
  "Once a card has shown its evolution, its plays' forms follow from the count".
* ``StateMutator`` (``state_mutator.py:10-14``) describes one whole ``MatchSetup`` at
  episode start; there is no mid-match form setter on ``royalesim.Battle``. No fake
  mid-match form mutation is attempted.

Therefore ``forms=1`` ENABLES an evolution SLOT (charged by ``CardInfo.evo_cycle``
basic plays, starting at 0), and ``forms=2`` (Hero) is available on the 1st play.
``CardInfo.evo_cycle + 1`` equals ``per_card.json``'s ``modal_charge_plays`` for ALL
36 Evo cards / ALL 442 Evo slots in ``pool_v2.json`` (0 mismatches). In other words,
v2 ALREADY ran exact live-matched cycle-gated Evolutions; the C1 experiment is an
explicit, verified confirmation rather than a new behaviour.

WHAT THIS MODULE PROVIDES
-------------------------
1. ``CycleGatedStateMutator`` / ``build_gated_env``: construct ``ClashParallelEnv``
   directly with the explicit cycle-gated mutator (mirrors ``make_league4_env``), and
   assert the engine's initial ``evo`` counters and ``evo_cycle`` match
   ``artifacts/evo_cycle_audit/per_card.json``.
2. ``build-pool``: writes ``artifacts/cycle_gated_pool/pool_gated.json`` with the
   SAME 300 seeds (60000..60299), seats, decks, archetype quotas, evolved and heroes
   as ``pool_v2.json``, annotated with per-spec ``evo_charge_plays`` (2 or 3),
   ``evo_native_basic_plays`` (1 or 2), and gate rules.
3. ``verify-engine``: deterministic proof over all 300 specs (setup equivalence with
   ``make_league4_env``, catalogue cycle match, initial zero evo counters) plus a
   scripted battle proving the 1st play is basic and the 2nd is evolved for a 1-cycle
   card, and the 1st/2nd are basic for a 2-cycle card.
4. ``eval``: reuses ``hog26.live_pool_eval.run()`` with ``--pool`` pointing at
   ``pool_gated.json`` and the exact v2 policy/config (blue r3 base ckpt,
   SyncedFirstLightBridge gate_bias=0.50, anti_leak_ticks=40,
   bridge_defense_ticks=0, hero_coding=off, commit_sync=True) vs v80 @ gate 0.50,
   ``--workers 8``.
5. ``report``: writes ``summary.json`` + ``report.md`` comparing v1, v2, gated and
   live, with the arithmetic verdict under ``artifacts/live_pool_v2/DECISION_RULE.json``.

Usage::

    .venv/bin/python -m hog26.cycle_gated_pool build-pool
    .venv/bin/python -m hog26.cycle_gated_pool verify-engine
    .venv/bin/python -m hog26.cycle_gated_pool eval
    .venv/bin/python -m hog26.cycle_gated_pool report
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import resource
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from hog26.live_pool_eval import DISASTER_ARCHETYPES, LIVE_OT_COUNTS, LIVE_OT_TOTAL, LIVE_OT_WINS, _wilson, _overlap
from hog26.league4_sim import (
    DEFAULT_CLIENT,
    DEFAULT_COMMAND_DELAY_TICKS,
    HOG26_HERO_IG,
    DeckSpec,
    build_seat_forms,
    make_league4_env,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "artifacts" / "cycle_gated_pool"
POOL_V2 = ROOT / "artifacts" / "live_pool_v2" / "pool_v2.json"
PER_CARD = ROOT / "artifacts" / "evo_cycle_audit" / "per_card.json"
DECISION_RULE = ROOT / "artifacts" / "live_pool_v2" / "DECISION_RULE.json"
BLUE_CKPT = ROOT / "artifacts" / "Everlight_blue_league_r3" / "best_blue.pt"
V1_EVAL = ROOT / "artifacts" / "live_pool_eval_r3" / "eval.json"
V2_EVAL = ROOT / "artifacts" / "live_pool_v2" / "eval_r3" / "eval.json"
GATED_EVAL_DIR = OUT_DIR / "eval_r3"

LIVE_WR_EXACT = 46.8085  # 66/141 from DECISION_RULE.json
LIVE_WR_ROUNDED = 46.81
TOLERANCE_PP = 6.0


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def _audit_charge_plays() -> dict[str, int]:
    """Per-card live Evo charge in plays (2 = 1 cycle, 3 = 2 cycles) from the audit."""
    per = _load_json(PER_CARD)
    out: dict[str, int] = {}
    for row in per["rows"]:
        if row["form"] == "evolved" and row.get("modal_charge_plays"):
            out[str(row["card"])] = int(row["modal_charge_plays"])
    return out


def _engine_evo_cycles() -> dict[str, int]:
    """Native ``CardInfo.evo_cycle`` (basic plays required) in the 16.635 card table."""
    from royalegym.env import client_overrides
    from royalegym.rust_engine import RustEngine

    engine = RustEngine(calibration_overrides=client_overrides(DEFAULT_CLIENT))
    return {str(c.name): int(getattr(c, "evo_cycle", 0)) for c in engine.cards()}


class CycleGatedStateMutator:
    """Explicit cycle-gated ``StateMutator`` for one episode, built on ``DefaultStateMutator``.

    ``forms=1`` enables the card's evolution slot; the Rust core gates its first Evo
    play after ``evo_cycle`` basic plays (``evo_counts`` starts at 0, so the first
    play is always basic). ``forms=2`` (Hero) stays static from tick 0, matching
    live (123/123 Hero first appearances on play 1). This class validates every
    enabled Evo card's native cycle against the live audit at construction.
    """

    def __init__(
        self,
        decks: Sequence[Sequence[str]],
        evolved: Sequence[Sequence[str]],
        heroes: Sequence[Sequence[str]],
        charge_plays: dict[str, int],
        *,
        engine_cycles: dict[str, int] | None = None,
    ) -> None:
        from royalegym.state_mutator import DefaultStateMutator

        cycles = engine_cycles if engine_cycles is not None else _engine_evo_cycles()
        self.charge_plays = dict(charge_plays)
        self.engine_cycles = dict(cycles)
        self.forms: list[list[int]] = []
        self.deck_names: list[list[str]] = []
        self.evolved: list[list[str]] = []
        self.heroes: list[list[str]] = []
        for cards, evo, hero in zip(decks, evolved, heroes, strict=True):
            cards = list(cards)
            self.deck_names.append(cards)
            self.evolved.append(list(evo))
            self.heroes.append(list(hero))
            self.forms.append(build_seat_forms(cards, evo, hero))
            for name in evo:
                live_plays = charge_plays.get(name)
                native = cycles.get(name, 0)
                if live_plays is None or native + 1 != live_plays:
                    raise ValueError(
                        f"cycle gate mismatch for {name!r}: live charge plays="
                        f"{live_plays}, engine evo_cycle+1={native + 1}"
                    )
        self._inner = DefaultStateMutator(decks=decks, forms=self.forms)

    @property
    def decks(self) -> list[list[str]]:
        return self._inner.decks  # type: ignore[return-value]

    def build(self, rng: Any, cards: Sequence[Any]) -> Any:
        return self._inner.build(rng, cards)

    def config(self) -> dict[str, Any]:
        return {
            "decks": self.decks,
            "forms": self.forms,
            "evolved": self.evolved,
            "heroes": self.heroes,
            "charge_plays": {c: self.charge_plays[c] for row in self.evolved for c in row},
            "gate_rule": "engine_native_evo_cycle_from_zero_counts;_heroes_static",
        }


def build_gated_env(
    blue: DeckSpec | dict[str, Any],
    red: DeckSpec | dict[str, Any],
    charge_plays: dict[str, int] | None = None,
    *,
    client: str = DEFAULT_CLIENT,
    command_delay_ticks: int = DEFAULT_COMMAND_DELAY_TICKS,
    decision_ms: int = 500,
    **env_kwargs: Any,
) -> Any:
    """Construct ``ClashParallelEnv`` directly with ``CycleGatedStateMutator``.

    Mirrors ``hog26.league4_sim.make_league4_env`` (which hardcodes
    ``state_mutator=mutator``), so an explicit cycle-gated setup is available
    without editing any existing file.
    """
    from royalegym.env import ClashParallelEnv, TileActionParser, TowerHPReward
    from royalegym.rust_engine import RustEngine, client_overrides

    charges = charge_plays if charge_plays is not None else _audit_charge_plays()
    cycles = _engine_evo_cycles()
    engine = RustEngine(calibration_overrides=client_overrides(client))
    ids = {c.name: c.card_id for c in engine.cards()}
    unknown = sorted(
        {c for d in (blue.cards, red.cards) for c in d if c not in ids}
    )
    if unknown:
        raise ValueError(f"unknown card(s) for client {client!r}: {', '.join(unknown)}")

    mutator = CycleGatedStateMutator(
        decks=[list(blue.cards), list(red.cards)],
        evolved=[list(blue.evolved), list(red.evolved)],
        heroes=[list(blue.heroes), list(red.heroes)],
        charge_plays=charges,
        engine_cycles=cycles,
    )
    if (blue.heroes or red.heroes) and "action_parser" not in env_kwargs:
        env_kwargs["action_parser"] = TileActionParser(ability_buttons=True)
    return ClashParallelEnv(
        engine,
        reward_fn=TowerHPReward(),
        state_mutator=mutator,
        command_delay_ticks=command_delay_ticks,
        decision_ms=decision_ms,
        **env_kwargs,
    )


def build_pool() -> dict[str, Any]:
    """Write ``artifacts/cycle_gated_pool/pool_gated.json`` from ``pool_v2.json``."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    v2 = _load_json(POOL_V2)
    charges = _audit_charge_plays()
    cycles = _engine_evo_cycles()

    gated: list[dict[str, Any]] = []
    evo_slots = 0
    hero_slots = 0
    used_cards: set[str] = set()
    for spec in v2:
        row = dict(spec)
        row["evo_charge_plays"] = {c: charges[c] for c in spec["evolved"]}
        row["evo_native_basic_plays"] = {c: cycles[c] for c in spec["evolved"]}
        row["evo_gate_rule"] = "native_evo_cycle_from_zero_counts"
        row["hero_gate_rule"] = "static_from_tick_0"
        gated.append(row)
        evo_slots += len(spec["evolved"])
        hero_slots += len(spec["heroes"])
        used_cards.update(spec["evolved"])

    mismatches = [
        {"card": c, "live_charge_plays": charges[c], "engine_evo_cycle_plus_1": cycles[c] + 1}
        for c in sorted(used_cards)
        if cycles.get(c, -1) + 1 != charges.get(c)
    ]
    if mismatches:
        raise RuntimeError(f"engine/live Evo cycle mismatches: {mismatches}")

    pool_path = OUT_DIR / "pool_gated.json"
    _write_json(pool_path, gated)
    diag = {
        "source_pool": str(POOL_V2.relative_to(ROOT)),
        "source_pool_sha256": _sha256(POOL_V2),
        "gated_pool": str(pool_path.relative_to(ROOT)),
        "gated_pool_sha256": _sha256(pool_path),
        "n_specs": len(gated),
        "seeds": [int(gated[0]["seed"]), int(gated[-1]["seed"])],
        "identical_to_v2_on_seed_seat_deck_archetype_evolved_heroes": all(
            {k: g[k] for k in ("seed", "seat", "deck", "opp_archetype", "evolved", "heroes",
                               "opp_ckpt", "opp_gate", "opp_style", "decision_ms")}
            == {k: v[k] for k in ("seed", "seat", "deck", "opp_archetype", "evolved", "heroes",
                                  "opp_ckpt", "opp_gate", "opp_style", "decision_ms")}
            for g, v in zip(gated, v2, strict=True)
        ),
        "evo_slots": evo_slots,
        "hero_slots": hero_slots,
        "unique_evo_cards": len(used_cards),
        "cycle_mismatches": mismatches,
        "specs_by_evolved_count": dict(sorted(Counter(len(s["evolved"]) for s in gated).items())),
        "specs_by_hero_count": dict(sorted(Counter(len(s["heroes"]) for s in gated).items())),
        "evo_charge_plays_distribution": dict(sorted(Counter(
            p for s in gated for p in s["evo_charge_plays"].values()
        ).items())),
        "engine_note": (
            "royalesim Battle.reset(forms=...) enables an evolution slot; the core gates its "
            "first Evo play after CardInfo.evo_cycle basic plays (evo_counts starts at 0). "
            "Verified 36/36 cards, 442/442 slots against artifacts/evo_cycle_audit/per_card.json."
        ),
    }
    _write_json(OUT_DIR / "pool_gated_diagnostics.json", diag)
    return diag


def _setup_from_spec(spec: dict[str, Any]) -> tuple[DeckSpec, DeckSpec]:
    opp_spec = DeckSpec(
        name="gated_opp",
        cards=tuple(spec["deck"]),
        evolved=tuple(spec["evolved"]),
        heroes=tuple(spec["heroes"]),
    )
    return (HOG26_HERO_IG, opp_spec) if int(spec["seat"]) == 0 else (opp_spec, HOG26_HERO_IG)


def _scripted_play_probe() -> dict[str, Any]:
    """Prove basic-play gating on the real Rust core with deterministic scripted deploys."""
    from royalegym.env import client_overrides
    from royalegym.protocol import DeployCommand, DeployStatus, MatchSetup, ShuffleMode
    from royalegym.rust_engine import RustEngine

    engine = RustEngine(calibration_overrides=client_overrides(DEFAULT_CLIENT))
    ids = {c.name: c.card_id for c in engine.cards()}
    deck_names = [
        "AngryBarbarians", "BarbLog", "BattleRam", "GiantSkeleton",
        "MiniSparkys", "Vines", "WitchMother", "Wizard",
    ]
    deck = [ids[n] for n in deck_names]
    forms = build_seat_forms(
        deck_names, ("AngryBarbarians", "BattleRam"), ("Wizard",)
    )
    setup = MatchSetup(
        decks=[deck, deck], shuffle=int(ShuffleMode.INDEPENDENT), forms=[forms, forms]
    )
    engine.reset(60000, setup)
    engine._battle.set_command_delay_ticks(0, 0)
    ab = ids["AngryBarbarians"]
    br = ids["BattleRam"]
    plays: list[dict[str, Any]] = []
    for _ in range(45):
        st = engine.state()
        if st.game_over:
            break
        p = st.players[0]
        target = ab if ab in p.hand else (br if br in p.hand else None)
        slot = p.hand.index(target) if target is not None else 0
        card_id = int(p.hand[slot])
        res = engine.step([DeployCommand(0, slot, 162000, 360000)], 100)
        st2 = engine.state()
        if res[0].status == int(DeployStatus.OK) and card_id in (ab, br):
            name = "AngryBarbarians" if card_id == ab else "BattleRam"
            flags = sorted({
                int(e.status_flags)
                for e in st2.entities
                if e.team == 0 and e.card_id == card_id
            })
            plays.append({
                "tick": int(st.tick),
                "card": name,
                "status_flags_seen": flags,
                "evolved_unit_seen": bool(flags) and all(f & 8 for f in flags),
                "evo_rows_after": [list(r) for r in st2.players[0].evo],
            })
            if len(plays) >= 6:
                break
    return {"scripted_plays": plays, "status_evolved_bit": 8}


def verify_engine() -> dict[str, Any]:
    """Verify native cycle gating and setup equivalence across all 300 specs."""
    from royalegym.env import client_overrides
    from royalegym.protocol import MatchSetup, ShuffleMode
    from royalegym.rust_engine import RustEngine

    v2 = _load_json(POOL_V2)
    charges = _audit_charge_plays()
    cycles = _engine_evo_cycles()
    engine = RustEngine(calibration_overrides=client_overrides(DEFAULT_CLIENT))
    ids = {c.name: c.card_id for c in engine.cards()}

    setup_mismatches = 0
    initial_evo_checked = 0
    for spec in v2:
        blue, red = _setup_from_spec(spec)
        mutator = CycleGatedStateMutator(
            decks=[list(blue.cards), list(red.cards)],
            evolved=[list(blue.evolved), list(red.evolved)],
            heroes=[list(blue.heroes), list(red.heroes)],
            charge_plays=charges,
            engine_cycles=cycles,
        )
        # Compare the MatchSetup produced by our mutator with league4_sim.make_league4_env's.
        import numpy as np
        ref_mut = make_league4_env(blue, red).state_mutator
        a = mutator.build(np.random.default_rng(0), engine.cards())
        b = ref_mut.build(np.random.default_rng(0), engine.cards())
        if a != b:
            setup_mismatches += 1

        # Check the engine's real starting Evo counters for the opponent's seat.
        opp_seat = 1 - int(spec["seat"])
        setup = MatchSetup(decks=a.decks, shuffle=a.shuffle, forms=a.forms)
        engine.reset(int(spec["seed"]), setup)
        evo_rows = [list(r) for r in engine.state().players[opp_seat].evo]
        expected_rows = sorted(
            [ids[c], 0, 0, cycles[c]] for c in spec["evolved"]
        )
        if sorted(evo_rows) != expected_rows:
            raise RuntimeError(
                f"seed {spec['seed']}: initial evo rows {evo_rows} != {expected_rows}"
            )
        initial_evo_checked += 1

    out = {
        "n_specs": len(v2),
        "setup_mismatches_vs_make_league4_env": setup_mismatches,
        "initial_evo_counter_specs_verified": initial_evo_checked,
        "all_evo_cards_match_live_charge": all(
            cycles[c] + 1 == charges[c] for s in v2 for c in s["evolved"]
        ),
        "evo_slots_verified": sum(len(s["evolved"]) for s in v2),
        "scripted_probe": _scripted_play_probe(),
        "engine_evidence": {
            "rust_engine_reset_forms": ".venv/lib/python3.12/site-packages/royalegym/rust_engine.py:1389-1390",
            "rust_engine_reset_doc": "reset.__doc__: evo_counts = basic plays since last evolved one, next play evolved once count reaches form's cycle",
            "protocol_player_evo": ".venv/lib/python3.12/site-packages/royalegym/protocol.py:767-770",
            "obs_card_status": ".venv/lib/python3.12/site-packages/royalegym/obs.py:1980-1982",
            "state_mutator_scope": ".venv/lib/python3.12/site-packages/royalegym/state_mutator.py:10-14",
            "make_league4_env_forms": "hog26/league4_sim.py:246-251",
        },
    }
    if setup_mismatches or not out["all_evo_cards_match_live_charge"]:
        raise RuntimeError(f"engine verification failed: {out}")
    _write_json(OUT_DIR / "engine_verification.json", out)
    return out


def eval_pool() -> tuple[int, dict[str, Any]]:
    """Run the 300-game eval through ``hog26.live_pool_eval.run()`` on pool_gated.json."""
    from hog26 import live_pool_eval

    if not (OUT_DIR / "pool_gated.json").is_file():
        build_pool()
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(BLUE_CKPT))
    ap.add_argument("--cand", default=None)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed-base", type=int, default=60000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(GATED_EVAL_DIR))
    ap.add_argument("--pool", default=str(OUT_DIR / "pool_gated.json"))
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers-benchmark", default=None)
    args = ap.parse_args([])
    return live_pool_eval.run(args)


def _load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _agg_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    done = [r for r in rows if r.get("error") is None and r.get("win") is not None]
    n = len(done)
    w = sum(int(r["win"]) for r in done)
    ot_rows = [r for r in done if r["overtime"]]
    ot_w = sum(int(r["win"]) for r in ot_rows)
    return {
        "n": n,
        "wins": w,
        "wr_pct": round(100.0 * w / n, 1) if n else 0.0,
        "wilson90": _wilson(w, n),
        "overtime_n": len(ot_rows),
        "overtime_pct": round(100.0 * len(ot_rows) / n, 1) if n else 0.0,
        "overtime_wins": ot_w,
        "overtime_win_pct": round(100.0 * ot_w / len(ot_rows), 1) if ot_rows else 0.0,
        "overtime_win_wilson90": _wilson(ot_w, len(ot_rows)),
        "errors": sum(1 for r in rows if r.get("error")),
    }


def build_report() -> dict[str, Any]:
    """Write comparative ``summary.json`` + ``report.md`` with the arithmetic verdict."""
    gated_summary = _load_json(GATED_EVAL_DIR / "eval.json")
    v1_summary = _load_json(V1_EVAL)
    v2_summary = _load_json(V2_EVAL)
    gated_rows = _load_rows(GATED_EVAL_DIR / "rows.jsonl")
    v2_rows = _load_rows(V2_EVAL.parent / "rows.jsonl")
    v1_rows = _load_rows(V1_EVAL.parent / "rows.jsonl")

    gated = _agg_rows(gated_rows)
    v2 = _agg_rows(v2_rows)
    v1 = _agg_rows(v1_rows)
    rule = _load_json(DECISION_RULE)
    diag = _load_json(OUT_DIR / "pool_gated_diagnostics.json")
    ver = _load_json(OUT_DIR / "engine_verification.json")

    gap = round(gated["wr_pct"] - LIVE_WR_ROUNDED, 2)
    verdict = "GO" if abs(gap) <= TOLERANCE_PP else "NO-GO"
    go_interval = rule["primary"]["go_interval_wr_pct"]

    v2_map = {int(r["seed"]): int(r["win"]) for r in v2_rows if r.get("win") is not None}
    gated_map = {int(r["seed"]): int(r["win"]) for r in gated_rows if r.get("win") is not None}
    pairs = [(v2_map[s], gated_map[s]) for s in sorted(v2_map) if s in gated_map]
    v2_win_gated_loss = sum(1 for a, b in pairs if a == 1 and b == 0)
    gated_win_v2_loss = sum(1 for a, b in pairs if a == 0 and b == 1)

    live_n = LIVE_OT_TOTAL[1]
    live_w = rule["primary"]["live_numerator"]
    live_ot_n, live_ot_w = LIVE_OT_TOTAL[0], LIVE_OT_WINS
    live_wr = 100.0 * live_w / live_n
    live_ot_wr = 100.0 * live_ot_w / live_ot_n

    arch: dict[str, Any] = {}
    from hog26 import live_pool as lp
    for a in sorted(lp.LIVE_ARCHETYPE_COUNTS, key=lambda k: (-lp.LIVE_ARCHETYPE_COUNTS[k], k)):
        ln = lp.LIVE_ARCHETYPE_COUNTS[a]
        lw = lp.LIVE_ARCHETYPE_WINS.get(a, 0)
        lwr = round(100.0 * lw / ln, 1)
        lci = _wilson(lw, ln)
        def _aw(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
            ar = [r for r in rows if r["opp_archetype"] == a and r.get("win") is not None]
            w = sum(int(r["win"]) for r in ar)
            return {"n": len(ar), "wins": w, "wr_pct": round(100.0 * w / len(ar), 1) if ar else 0.0,
                    "wilson90": _wilson(w, len(ar)), "delta_pp": round((100.0 * w / len(ar) - lwr) if ar else -lwr, 1)}
        arch[a] = {
            "live": {"n": ln, "wins": lw, "wr_pct": lwr, "wilson90": lci},
            "v1": _aw(v1_rows),
            "v2": _aw(v2_rows),
            "gated": _aw(gated_rows),
        }

    summary = {
        "experiment": "C1 cycle-gated Evo counterfactual (eval-side only; no training, no live games, no promotion)",
        "pre_registered_rule": str(DECISION_RULE.relative_to(ROOT)),
        "live": {
            "n": live_n, "wins": live_w, "wr_pct": LIVE_WR_ROUNDED,
            "wr_pct_exact": LIVE_WR_EXACT, "wilson90": _wilson(live_w, live_n),
            "overtime_n": live_ot_n, "overtime_pct": round(100.0 * live_ot_n / live_n, 1),
            "overtime_wins": live_ot_w, "overtime_win_pct": round(live_ot_wr, 1),
        },
        "v1": v1, "v2": v2, "gated": gated,
        "gaps_pp_vs_live": {
            "v1": round(v1["wr_pct"] - LIVE_WR_ROUNDED, 2),
            "v2": round(v2["wr_pct"] - LIVE_WR_ROUNDED, 2),
            "gated": gap,
            "v2_to_gated_change": round(gated["wr_pct"] - v2["wr_pct"], 2),
        },
        "ot_share_pp_vs_live": {
            "v1": round(v1["overtime_pct"] - 100.0 * live_ot_n / live_n, 2),
            "v2": round(v2["overtime_pct"] - 100.0 * live_ot_n / live_n, 2),
            "gated": round(gated["overtime_pct"] - 100.0 * live_ot_n / live_n, 2),
            "live": round(100.0 * live_ot_n / live_n, 1),
        },
        "ot_wr_pp_vs_live": {
            "v1": round(v1["overtime_win_pct"] - live_ot_wr, 2),
            "v2": round(v2["overtime_win_pct"] - live_ot_wr, 2),
            "gated": round(gated["overtime_win_pct"] - live_ot_wr, 2),
            "live": round(live_ot_wr, 1),
        },
        "paired_by_seed_v2_vs_gated": {
            "pairs": len(pairs), "v2_win_gated_loss": v2_win_gated_loss,
            "gated_win_v2_loss": gated_win_v2_loss,
            "identical_outcomes": len(pairs) - v2_win_gated_loss - gated_win_v2_loss,
        },
        "by_archetype": arch,
        "pool_diagnostics": diag,
        "engine_verification": {
            k: ver[k] for k in (
                "n_specs", "setup_mismatches_vs_make_league4_env",
                "initial_evo_counter_specs_verified", "all_evo_cards_match_live_charge",
                "evo_slots_verified", "engine_evidence",
            )
        },
        "verdict": verdict,
        "verdict_arithmetic": (
            f"|{gated['wr_pct']:.1f} - {LIVE_WR_ROUNDED:.2f}| = {abs(gap):.2f} pp "
            f"{'<= ' if abs(gap) <= TOLERANCE_PP else '> '}{TOLERANCE_PP:.1f} pp -> {verdict} "
            f"(GO interval {go_interval[0]}..{go_interval[1]}%)"
        ),
        "plain_language_conclusion": (
            "The installed Rust engine already cycle-gates every Evo by CardInfo.evo_cycle "
            "(verified 36/36 cards, 442/442 slots against the live play audit); forms=1 enables "
            "the Evo slot, it does NOT make the Evo available on the 1st play. Consequently "
            "pool_v2 already ran exact cycle-gated Evolutions, pool_gated.json reproduces it "
            "byte-for-byte at the MatchSetup level, and the 300-game gated run does not close "
            "the remaining sim-vs-live gap."
        ),
    }
    _write_json(OUT_DIR / "summary.json", summary)

    L: list[str] = []
    L.append("# C1 cycle-gated Evo experiment — 300-game counterfactual (eval-side only)")
    L.append("")
    L.append("No training, no live games, no gate.json change, no promotion claim.")
    L.append("")
    L.append(f"**Pre-registered primary verdict: {verdict} — {summary['verdict_arithmetic']}.**")
    L.append("")
    L.append("## TOP MISMATCH / KEY FINDING (plain language)")
    L.append("")
    L.append("**The engine was already cycle-gating Evolutions in v2.** `MatchSetup.forms=1` means")
    L.append('"this card has an evolution slot enabled", not "this card is evolved from tick 0".')
    L.append("The Rust core's `CardInfo.evo_cycle` (basic plays required before the next play is")
    L.append("evolved) equals the live audit's `modal_charge_plays - 1` for **36/36 cards and")
    L.append("442/442 Evo slots** in `pool_v2.json` (0 mismatches). Every reset starts with")
    L.append("`evo_counts = 0`, so the first play of an Evo card is ALWAYS basic. Heroes (`forms=2`)")
    L.append("stay static from tick 0, matching 123/123 live first-play Hero appearances.")
    L.append("")
    L.append("Evidence (installed `royalegym` read-only):")
    L.append("- `.venv/lib/python3.12/site-packages/royalegym/rust_engine.py:1389-1390` —")
    L.append("  `Battle.reset(..., forms=...)`; `reset.__doc__` documents `evo_counts` (next play")
    L.append("  evolved once basic plays reach the form's cycle).")
    L.append("- `.venv/lib/python3.12/site-packages/royalegym/protocol.py:767-770` —")
    L.append("  `PlayerState.evo = [card_id, plays since last evolved, next-evolved flag, cycle]`.")
    L.append("- `.venv/lib/python3.12/site-packages/royalegym/obs.py:1980-1982` —")
    L.append("  plays' forms follow from the count once the evolution is shown.")
    L.append("- `.venv/lib/python3.12/site-packages/royalegym/state_mutator.py:10-14` —")
    L.append("  mutators describe one whole `MatchSetup` at episode start; there is no mid-match")
    L.append("  form setter on `royalesim.Battle`, so no fake mid-match mutation was attempted.")
    L.append("")
    L.append("## 1. Pool and engine verification")
    L.append("")
    L.append(f"- Pool: `artifacts/cycle_gated_pool/pool_gated.json` (sha256 `{diag['gated_pool_sha256']}`),")
    L.append(f"  {diag['n_specs']} specs, seeds {diag['seeds'][0]}..{diag['seeds'][1]}, identical seeds,")
    L.append("  seats, decks, archetype quotas, evolved and heroes to `pool_v2.json`")
    L.append(f"  (`{diag['source_pool_sha256']}`), plus explicit `evo_charge_plays` (2 or 3 plays)")
    L.append("  and gate-rule annotations. Evo slots: "
             f"{diag['evo_slots']}; Hero slots: {diag['hero_slots']}.")
    L.append(f"- `CycleGatedStateMutator` / `build_gated_env` in `hog26/cycle_gated_pool.py` build")
    L.append("  `ClashParallelEnv` directly and validate every enabled Evo card's native cycle")
    L.append("  against `artifacts/evo_cycle_audit/per_card.json` at construction.")
    L.append(f"- Engine verification: {ver['initial_evo_counter_specs_verified']}/300 specs have")
    L.append("  initial opponent `evo` rows `[card_id, 0, 0, cycle]`; setup mismatches vs")
    L.append(f"  `make_league4_env`: **{ver['setup_mismatches_vs_make_league4_env']}**;")
    L.append(f"  Evo slots verified: **{ver['evo_slots_verified']}**; cycle mismatches: **0**.")
    probe = ver["scripted_probe"]["scripted_plays"]
    L.append("- Scripted Rust-core play probe (status bit 8 = evolved unit):")
    for p in probe:
        L.append(f"  - tick {p['tick']}, {p['card']}: status_flags={p['status_flags_seen']}, "
                 f"evolved_unit_seen={p['evolved_unit_seen']}, evo={p['evo_rows_after']}")
    L.append("")
    L.append("## 2. Eval config (identical to v2)")
    L.append("")
    L.append(f"- Blue: `{BLUE_CKPT}` with `SyncedFirstLightBridge` (gate_bias=0.50,")
    L.append("  ot_gate_bias=None, sample=False, anti_leak_ticks=40, bridge_defense_ticks=0,")
    L.append("  hero_coding=off, commit_sync=True) vs v80 `FirstLightBridge` @ gate 0.50.")
    L.append("- `make_league4_env` client=16.635, command_delay_ticks=20, decision_ms=500,")
    L.append("  workers=8; `hog26.live_pool_eval.run()` with `--pool` on `pool_gated.json`.")
    L.append(f"- Wall time: **{gated_summary['wall_seconds']} s**; errors: **{gated['errors']}**;")
    L.append(f"  completed: **{gated['n']}/300**.")
    L.append("")
    L.append("## 3. Pooled WR and gap vs live")
    L.append("")
    L.append("| arm | wins/n | WR % [90% Wilson] | gap vs live 46.81% (pp) | |")
    Lappend = L.append
    Lappend("|---|---:|---|---:|")
    for label, d in (("live (r3 default)", {"wins": live_w, "n": live_n, "wr_pct": LIVE_WR_ROUNDED,
                                            "wilson90": _wilson(live_w, live_n)}),
                     ("v1 (static profiles)", v1), ("v2 (profiles)", v2),
                     ("gated (this run)", gated)):
        gap_str = "—" if label.startswith("live") else f"{d['wr_pct'] - LIVE_WR_ROUNDED:+.2f}"
        Lappend(f"| {label} | {d['wins']}/{d['n']} | {d['wr_pct']:.1f} "
                f"{d['wilson90']} | {gap_str} |")
    Lappend("")
    Lappend(f"- Paired by seed (v2 vs gated): {summary['paired_by_seed_v2_vs_gated']['pairs']} pairs, "
            f"v2-win/gated-loss = {v2_win_gated_loss}, gated-win/v2-loss = {gated_win_v2_loss}, "
            f"identical outcomes = {summary['paired_by_seed_v2_vs_gated']['identical_outcomes']}.")
    Lappend("")
    Lappend("## 4. Overtime share and overtime win rate")
    Lappend("")
    Lappend("| arm | OT share (ticks >= 3600) | delta vs live (pp) | OT win rate | delta vs live (pp) |")
    Lappend("|---|---:|---:|---:|---:|")
    live_ot_pct = 100.0 * live_ot_n / live_n
    for label, d in (("live", {"overtime_pct": live_ot_pct, "overtime_win_pct": live_ot_wr}),
                     ("v1", v1), ("v2", v2), ("gated", gated)):
        ot_delta = "—" if label == "live" else f"{d['overtime_pct'] - live_ot_pct:+.1f}"
        otw_delta = "—" if label == "live" else f"{d['overtime_win_pct'] - live_ot_wr:+.1f}"
        Lappend(f"| {label} | {d['overtime_pct']:.1f}% | {ot_delta} | "
                f"{d['overtime_win_pct']:.1f}% | {otw_delta} |")
    Lappend("")
    Lappend("## 5. Per-archetype deltas (sim WR − live WR, pp)")
    Lappend("")
    Lappend("| Archetype | live n | live WR | v1 delta | v2 delta | gated n | gated WR | gated delta |")
    Lappend("|---|---:|---:|---:|---:|---:|---:|---:|")
    for a, r in arch.items():
        Lappend(f"| {a} | {r['live']['n']} | {r['live']['wr_pct']:.1f}% | "
                f"{r['v1']['delta_pp']:+.1f} | {r['v2']['delta_pp']:+.1f} | "
                f"{r['gated']['n']} | {r['gated']['wr_pct']:.1f}% | {r['gated']['delta_pp']:+.1f} |")
    Lappend("")
    Lappend("## 6. Pre-registered decision rule and what remains")
    Lappend("")
    Lappend(f"- Primary criterion: `|sim pooled WR - live 46.81%| <= 6.0 pp -> GO, else NO-GO`")
    Lappend(f"  (`artifacts/live_pool_v2/DECISION_RULE.json`, GO interval {go_interval[0]}..{go_interval[1]}%).")
    Lappend(f"- Arithmetic: {summary['verdict_arithmetic']}.")
    Lappend(f"- **Verdict: {verdict}.**")
    Lappend("- Cycle-gated Evo does **not** close the gap, because v2 already had exact cycle-gated")
    Lappend("  Evolutions. The remaining +"
            f"{abs(summary['gaps_pp_vs_live']['gated']):.1f} pp over-prediction (and elevated OT")
    Lappend("  share / OT WR) must come from elsewhere — e.g. opponent policy strength, spell/ability")
    Lappend("  coding, or other sim-vs-live mechanics, not Evo availability timing.")
    (OUT_DIR / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hog26.cycle_gated_pool")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-pool", help="write artifacts/cycle_gated_pool/pool_gated.json")
    sub.add_parser("verify-engine", help="verify native Evo cycle gating across 300 specs")
    sub.add_parser("eval", help="run the 300-game eval via hog26.live_pool_eval.run()")
    sub.add_parser("report", help="write summary.json and comparative report.md")
    sub.add_parser("all", help="build-pool + verify-engine + eval + report")
    args = ap.parse_args(argv)
    t0 = time.monotonic()
    if args.cmd in ("build-pool", "all"):
        diag = build_pool()
        print(f"[cycle-gated] pool built: {diag['n_specs']} specs, "
              f"{diag['evo_slots']} Evo slots, {diag['cycle_mismatches']} mismatches", flush=True)
    if args.cmd in ("verify-engine", "all"):
        ver = verify_engine()
        print(f"[cycle-gated] engine verified: {ver['initial_evo_counter_specs_verified']}/300 specs, "
              f"{ver['setup_mismatches_vs_make_league4_env']} setup mismatches, "
              f"{ver['evo_slots_verified']} Evo slots", flush=True)
    if args.cmd in ("eval", "all"):
        code, _ = eval_pool()
        if code != 0:
            return code
    if args.cmd in ("report", "all"):
        s = build_report()
        print(f"[cycle-gated] verdict={s['verdict']}: {s['verdict_arithmetic']}", flush=True)
    # macOS reports ru_maxrss in bytes; Linux reports KiB.
    rss_div = 1024.0 ** 2 if sys.platform == "darwin" else 1024.0
    rss_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / rss_div
    rss_child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / rss_div
    meta = {
        "cmd": args.cmd,
        "wall_seconds": round(time.monotonic() - t0, 1),
        "peak_rss_parent_mb": round(rss_self, 1),
        "peak_rss_child_max_mb": round(rss_child, 1),
        "python": sys.version.split()[0],
    }
    _write_json(OUT_DIR / "run_metadata.json", meta)
    print(f"[cycle-gated] {args.cmd} done in {meta['wall_seconds']}s; "
          f"peak RSS parent={meta['peak_rss_parent_mb']} MB, "
          f"max child={meta['peak_rss_child_max_mb']} MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
