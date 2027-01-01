"""Standalone simulation-fidelity experiment for Classic 2.6 Hog on RoyaleGym/RoyaleSim.

Single source of truth for the sim env: ``hog26.env26.build_env_26()``
(``make_env(deck=DECK, evolved=EVO_CARDS_26)``).  All corrections live in the
``CalibratedEnv26`` wrapper in THIS file; ``royalesim`` / ``royalegym`` are never
patched, and no existing source file, test, config, checkpoint or APK is edited.

Outputs go ONLY to ``artifacts/sim_fidelity/``.

Modes
-----
``--measure``           Replay the 20 verified recorded live matches' own decision
                        sequence through ``build_env_26()`` and emit
                        ``parity_report.json`` ranking divergence sources.
``--calibrate``         Coordinate-descent search over parameterized wrapper
                        corrections; keep only corrections that measurably
                        reduce divergence; emit ``calibration_report.json``.
``--verify``            Re-run the parity suite on the calibrated config and emit
                        ``final_report.json`` with per-metric pass/fail against
                        the 10-check (8/10) gate.
``--opponent-fidelity`` Reconstruct opponent Evo/Hero forms from recorded
                        ``units[].name`` and run a bounded paired sim probe to
                        quantify how much of the +17.9 pp sim->live gap closes.
``--trial``             Paired 20-match simulation trial + live ingest helper
                        (never launches live device play).

Standing governance rules enforced by this file
-----------------------------------------------
* R1 ``LIVE_ONLY_GATES``: sim win rate is an UNCALIBRATED UPPER BOUND, diagnostic
  only; it is never used as fitness, candidate-selection or promotion evidence.
* R2 ``STOP_TRAINING_FINAL``: no BC/PPO/fine-tune training is launched or scripted.
* R3 ``NO protected edits``: protected bridge/env files, ``gate.json``,
  ``pool.json`` and the live checkpoint are read-only / untouched.
* R6 ``Fixed 2.6 Hog Cycle deck``: our deck never changes.

Known unfixable gaps (reported, never hidden)
---------------------------------------------
* Live logs contain ONLY our plays (``events`` empty, no opponent deploy
  tick/card/x/y), so opponent actions cannot be replayed; board/tower-HP
  divergence after the first engagement is structural.
* Six live cards are absent from the RoyaleSim 16.635 catalogue:
  Lumberjack, Bandit, SkeletonBarrel, Zappies, Momma, NightWitch.
* No GameLink hero-ability op is recorded, so live ability spends (3 elixir)
  cannot be reproduced by card-play replay.
* ``players[].evo`` / ``players[].heroes`` metadata is empty in every recorded
  frame; Evo/Hero presence is only observable via ``units[].name``.
* Sim bridges call ``sent(True)`` on every play; live play failures / commit
  cascades (100/6,816 in r3) cannot be reproduced without protected edits.

Usage::

    .venv/bin/python hog26/sim_fidelity_experiment.py --measure
    .venv/bin/python hog26/sim_fidelity_experiment.py --calibrate
    .venv/bin/python hog26/sim_fidelity_experiment.py --verify
    .venv/bin/python hog26/sim_fidelity_experiment.py --opponent-fidelity
    .venv/bin/python hog26/sim_fidelity_experiment.py --trial
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import resource
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import msgspec  # noqa: E402
from royaleviser.model import Frame  # noqa: E402

from hog26.arena import EVO_CARDS_26  # noqa: E402
from hog26.deck import DECK  # noqa: E402
from hog26.env26 import build_env_26  # noqa: E402
from royalegym.action import NOOP, TileActionParser  # noqa: E402
from royalegym.protocol import (  # noqa: E402
    HAND_SIZE,
    DeployCommand,
    DeployResult,
    DeployStatus,
    MatchSetup,
    ShuffleMode,
    TowerSlot,
    to_own,
)
from royalegym.state_mutator import DefaultStateMutator  # noqa: E402

OUT = ROOT / "artifacts" / "sim_fidelity"
MATCH_ROOT = ROOT / "artifacts" / "matches"
INDEX_PATH = MATCH_ROOT / "index.jsonl"
DECISIONS_PATH = MATCH_ROOT / "training" / "decisions.jsonl"

#: The 20 verified parity matches (10W/10L, 10 seat-0/10 seat-1, 8,465 frames,
#: 974 plays, 78,760 ticks).  Resolved by exact suffix against index.jsonl.
DEFAULT_SUITE_SUFFIXES: tuple[str, ...] = (
    "0001", "0002", "0003", "0004", "0005", "0006", "0007", "0008",
    "0010", "0011", "0012", "0013", "0014", "0015", "0021", "0038",
    "0040", "0041", "0051", "0053",
)
DEFAULT_SUITE_PREFIXES: tuple[str, ...] = (
    "M20261215T095950_82301_",
    "M20261215T095951_82301_",
    "M20261215T095952_82301_",
)

#: The 14 indexed r3 live-default sessions that make up the 141-game r3 corpus
#: (66W/141 = 46.8% live; 131/141 OT; regulation 9W-1L; OT 57W-74L = 43.5%).
R3_SESSIONS: tuple[str, ...] = (
    "blue_league_r3_canary10",
    "blue_league_r3_canary10_part2",
    "blue_league_r3_live30",
    *(f"task20E_climb_b{i}" for i in range(1, 12)),
)

#: Six live cards missing from royalesim 16.635 (docs/STAGE3_PLAN.md:54).
MISSING_CATALOGUE_CARDS: tuple[str, ...] = (
    "Lumberjack", "Bandit", "SkeletonBarrel", "Zappies", "Momma", "NightWitch",
)

LIVE_TICK_MS = 50
LIVE_UNITS_PER_TILE = 1000
REGULATION_TICKS = 3600
#: Known measured sim->live gap context (diagnostic only; LIVE_ONLY_GATES).
S1_SIM_WR_NUM, S1_SIM_WR_DEN = 194, 300
R3_LIVE_WR_NUM, R3_LIVE_WR_DEN = 66, 141
S1_SIM_OT_WR_NUM, S1_SIM_OT_WR_DEN = 194, 299
R3_LIVE_OT_WR_NUM, R3_LIVE_OT_WR_DEN = 57, 131

STANDING_RULES = {
    "R1_LIVE_ONLY_GATES": (
        "Sim win rate is an uncalibrated upper bound and diagnostic only; "
        "never fitness, selection or promotion evidence."
    ),
    "R2_STOP_TRAINING_FINAL": "No BC/PPO/fine-tune training launched or scripted.",
    "R3_NO_PROTECTED_EDITS": "Protected bridge/env files, gate.json, pool.json and best_blue.pt untouched.",
    "R6_FIXED_26_DECK": "Fixed Classic 2.6 Hog Cycle deck.",
}

#: Live unit-name -> engine card-name aliases for our 8-card deck (spawned forms).
OUR_CARD_TO_NAME_PATTERNS: dict[str, tuple[str, ...]] = {
    "HogRider": ("HogRider",),
    "Musketeer": ("Musketeer", "ThreeMusketeer"),
    "IceGolemite": ("IceGolemite", "Golemite"),
    "Cannon": ("Cannon",),
    "Fireball": ("Fireball",),
    "Log": ("Log", "LogProjectile"),
    "Skeletons": ("Skeleton",),
    "IceSpirits": ("IceSpirit", "IceSpirits"),
}
#: Spells that resolve without leaving a persistent unit entity.
SPELL_CARDS = frozenset({"Fireball", "Log", "Zap", "Arrows", "Rocket", "Poison", "Tornado", "Rage"})
EVO_NAME_MARKERS = ("_EV1", "Evo", "Evolved", "_EVOLVED")
HERO_NAME_MARKERS = ("Hero", "_HERO", "HeroForm")


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def peak_rss_gb() -> float:
    """Peak resident set size in GiB (macOS ru_maxrss is bytes)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (1024.0 ** 3), 3)


def write_json(name: str, payload: dict[str, Any]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _median(xs: Sequence[float]) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    mid = len(s) // 2
    return float(s[mid]) if len(s) % 2 else 0.5 * (s[mid - 1] + s[mid])


def _pct(xs: Sequence[float]) -> float:
    return 100.0 * _mean(xs) if xs else 0.0


def _load_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def _decode_frame(obj: dict[str, Any]) -> Frame | None:
    b64 = obj.get("msgpack_b64")
    if not b64:
        return None
    return msgspec.msgpack.decode(base64.b64decode(b64), type=Frame)


# ---------------------------------------------------------------------------
# Suite selection & streaming live data
# ---------------------------------------------------------------------------


def select_suite(suite: str = "default", *, limit: int | None = None,
                 index_path: Path = INDEX_PATH) -> list[dict[str, Any]]:
    """Resolve the verified 20-match parity suite (or all 563) against index.jsonl."""
    rows = list(_load_jsonl(index_path))
    if suite == "default":
        suffixes = set(DEFAULT_SUITE_SUFFIXES)
        prefixes = DEFAULT_SUITE_PREFIXES
        selected = [
            r for r in rows
            if r["id"].startswith(prefixes) and r["id"].rsplit("_", 1)[-1] in suffixes
        ]
        by_id = {r["id"]: r for r in selected}
        selected = [by_id[rid] for rid in sorted(by_id)]
        if len(selected) != len(DEFAULT_SUITE_SUFFIXES):
            raise RuntimeError(
                f"default parity suite resolved {len(selected)}/{len(DEFAULT_SUITE_SUFFIXES)} matches"
            )
    elif suite == "all":
        selected = rows
    else:
        wanted = {s.strip() for s in suite.split(",") if s.strip()}
        selected = [r for r in rows if r["id"] in wanted]
        if len(selected) != len(wanted):
            missing = sorted(wanted - {r["id"] for r in selected})
            raise RuntimeError(f"unknown suite match ids: {missing}")
    if limit is not None:
        selected = selected[:limit]
    return selected


def load_decisions_by_match(path: Path = DECISIONS_PATH) -> dict[str, list[dict[str, Any]]]:
    """Stream decisions.jsonl into per-match rows (opponent state snapshots only).

    ``made`` and ``play_id`` are null on all rows; never rely on them.
    """
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if not path.is_file():
        return dict(out)
    for row in _load_jsonl(path):
        out[str(row["match"])].append(row)
    return dict(out)


def load_live_match(path: Path) -> tuple[list[Frame], list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream one per-match JSONL into decoded frames, our plays, and play results."""
    frames: list[Frame] = []
    plays: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    for obj in _load_jsonl(path):
        kind = obj.get("kind")
        if kind == "frame":
            fr = _decode_frame(obj)
            if fr is not None:
                frames.append(fr)
        elif kind == "play":
            plays.append(obj)
        elif kind == "play_result":
            results.append(obj)
    frames.sort(key=lambda f: f.tick)
    plays.sort(key=lambda p: int(p.get("tick", 0)))
    return frames, plays, results


def _player(frame: Frame, team: int) -> Any:
    for p in frame.players:
        if int(p.team) == team:
            return p
    raise ValueError(f"team {team} absent from frame {frame.tick}")


def _deck_order(player: Any) -> list[str] | None:
    """Reconstruct the deterministic 8-card deal order from live hand + next + cycle.

    Live ``cycle`` holds the THREE cards after ``next_card``, so the engine's
    ``ShuffleMode.NONE`` deal order is ``hand[4] + [next_card] + cycle[3]``.
    """
    hand = list(player.hand or ())
    cycle = list(player.cycle or ())
    nxt = player.next_card
    if len(hand) != HAND_SIZE or len(cycle) != 3 or nxt is None:
        return None
    order = hand + [str(nxt)] + cycle
    if len(order) != 8 or len(set(order)) != 8:
        return None
    return order


def _tower_level_for_max_hp(engine: Any, live_max_hp: Sequence[int]) -> int:
    """Pick the engine tower_level whose max HP is closest to the live frame's."""
    best, best_err = 11, 10 ** 12
    for lvl in range(1, 31):
        try:
            setup = MatchSetup(
                decks=[[engine.cards()[0].card_id] * 8] * 2,
                shuffle=ShuffleMode.NONE,
                tower_levels=[lvl, lvl],
            )
            # Fast probe without touching the live replay engine: use a fresh engine
            # only when needed (cached below by lru-style dict on the function).
            hp = _tower_hp_for_level(engine, setup, lvl)
        except Exception:
            continue
        err = sum(abs(int(a) - int(b)) for a, b in zip(hp, live_max_hp, strict=False))
        if err < best_err:
            best, best_err = lvl, err
    return best


_TOWER_HP_CACHE: dict[tuple[int, tuple[int, ...]], list[int]] = {}


def _tower_hp_for_level(engine: Any, setup: MatchSetup, lvl: int) -> list[int]:
    key = (lvl, tuple(setup.decks[0]))
    if key in _TOWER_HP_CACHE:
        return _TOWER_HP_CACHE[key]
    import copy as _copy
    from royalegym.env import ClashParallelEnv
    from royalegym.rust_engine import RustEngine

    probe = ClashParallelEnv(
        RustEngine(calibration_overrides=getattr(engine, "calibration_overrides", None)),
        state_mutator=DefaultStateMutator(decks=[list(setup.decks[0]), list(setup.decks[0])],
                                          shuffle=ShuffleMode.NONE),
    )
    probe.reset(seed=0, options={"setup": setup})
    hp = list(probe.engine.state().players[0].tower_max_hp)
    probe.close()
    _TOWER_HP_CACHE[key] = hp
    return hp


# ---------------------------------------------------------------------------
# Calibration config & wrapper around build_env_26()
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CalibrationConfig:
    """Parameterized corrections applied by ``CalibratedEnv26`` (never patches royalesim)."""

    deploy_delay_ticks: int = 0       # total tap -> spawn/elixir-debit delay (live ~40 ticks)
    cycle_delay_ticks: int = 0        # tap -> hand/cycle refill (live ~38-39 ticks);
                                      # engine command_delay = max(0, deploy - cycle)
    elixir_regen_scale: float = 1.0   # observation-side regen scale
    evo_cycle_offset: int = 0         # observation-side evolution-cycle counter shift
    action_mask_mode: str = "engine"  # "engine" | "live_pending" | "relaxed"
    refusal_rate: float = 0.0         # deterministic play-refusal / commit-cascade model
    use_refusal_oracle: bool = False  # drop plays inferred refused from live frame elixir/hand/spawns
    use_live_exec_ticks: bool = False  # schedule our commands at live-observed execution ticks
    use_inferred_opponent: bool = False  # feed frame-inferred approximate enemy plays into sim
    our_heroes: tuple[str, ...] = ()
    opp_evolved: tuple[str, ...] = ()
    opp_heroes: tuple[str, ...] = ()
    tower_level_match: bool = True
    deck_order_match: bool = True

    def label(self) -> str:
        return (
            f"delay={self.deploy_delay_ticks}/cycle={self.cycle_delay_ticks}"
            f"/elixir={self.elixir_regen_scale:.3f}/evo={self.evo_cycle_offset}"
            f"/mask={self.action_mask_mode}/refusal={self.refusal_rate:.3f}"
            f"/execTicks={int(self.use_live_exec_ticks)}/refusalOracle={int(self.use_refusal_oracle)}"
            f"/oppEvo={len(self.opp_evolved)}/oppHero={len(self.opp_heroes)}"
            f"/ourHero={len(self.our_heroes)}"
        )


DEFAULT_CONFIG = CalibrationConfig()


def load_calibrated_config() -> CalibrationConfig:
    path = OUT / "calibration.json"
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        return CalibrationConfig(**{k: v for k, v in data.items() if k in CalibrationConfig.__dataclass_fields__})
    return DEFAULT_CONFIG


class CalibratedEnv26:
    """Wrapper around ``build_env_26()`` carrying all calibration corrections.

    Nothing in ``royalesim`` or ``royalegym`` is modified.  The wrapper:

    * sets the engine's native ``command_delay_ticks`` (deploy-delay offset);
    * holds our plays in a shadow queue for ``cycle_delay_ticks`` so hand cycling,
      elixir debit and unit spawn all happen at the live run tick
      (``cycles_at_run`` rather than the engine's ``cycles_at_touch``);
    * projects ``elixir_regen_scale`` and ``evo_cycle_offset`` onto the reported
      ``BattleState`` (observation-side only);
    * parameterizes action-mask accounting and a deterministic play-refusal rate;
    * installs per-seat Evo/Hero forms through ``MatchSetup``.
    """

    def __init__(self, cfg: CalibrationConfig) -> None:
        self.cfg = cfg
        self.env = build_env_26()
        self.engine = self.env.engine
        self.catalog = {c.name: c.card_id for c in self.engine.cards()}
        self.id_to_name = {c.card_id: c.name for c in self.engine.cards()}
        self.arena = self.engine.arena()
        self.scale = self.arena.subtile // LIVE_UNITS_PER_TILE  # 18
        self.start_tick = 0
        self.our_team = 1
        self.pending: list[tuple[int, int, int, int, int, int, int]] = []
        # (due_tick, team, slot, x, y, card_id, command_seq)
        self._seq = 0
        self._base_elixir: tuple[int, int] | None = None
        self._last_obs_elixir: list[int] = [0, 0]
        self.last_results: list[DeployResult] = []
        self.submitted: list[dict[str, Any]] = []
        self.refused: list[dict[str, Any]] = []
        want_buttons = bool(cfg.our_heroes or cfg.opp_heroes)
        if want_buttons and not getattr(self.env.action_parser, "ability_buttons", False):
            self.env.action_parser = TileActionParser(ability_buttons=True)
            self.env.action_parser.bind(self.engine)
            self.env.obs_builder.bind(self.engine, self.env.action_parser)
        self.set_delay(cfg.deploy_delay_ticks)

    def set_delay(self, delay: int) -> None:
        """Split total deploy delay into wrapper shadow-queue delay + engine command delay."""
        eng_delay = max(0, int(delay) - int(self.cfg.cycle_delay_ticks))
        self.engine.set_command_delay_ticks(eng_delay)
        self.env.obs_builder.command_delay = (eng_delay, eng_delay)

    def _forms_for(self, deck: Sequence[str], evolved: Sequence[str], heroes: Sequence[str]) -> list[int]:
        evo, hero = set(evolved), set(heroes)
        special = {c: 1 for c in evo} | {c: 2 for c in hero}
        return [special.get(c, 0) for c in deck]

    def _map_deck(self, names: Sequence[str]) -> tuple[list[int], list[str]]:
        """Map live deck names to engine ids; substitute catalogue placeholders for missing cards."""
        ids: list[int] = []
        mapped: list[str] = []
        pool = [c for c in DECK if c in self.catalog]
        pi = 0
        for n in names:
            n = str(n)
            if n in self.catalog:
                ids.append(self.catalog[n])
                mapped.append(n)
            else:
                sub = pool[pi % len(pool)]
                pi += 1
                ids.append(self.catalog[sub])
                mapped.append(sub)
        return ids, mapped

    def setup_for_frame(self, frame: Frame, our_team: int,
                        *, our_order: Sequence[str] | None = None,
                        opp_deck: Sequence[str] | None = None,
                        opp_evolved: Sequence[str] | None = None,
                        opp_heroes: Sequence[str] | None = None,
                        opp_order: Sequence[str] | None = None) -> tuple[MatchSetup, dict[str, Any]]:
        """Build a MatchSetup anchored to one live frame (tick, elixir, tower HP, deck order)."""
        us, them = _player(frame, our_team), _player(frame, 1 - our_team)
        our_names = list(our_order) if our_order is not None else (_deck_order(us) or list(us.deck or DECK))
        opp_names = list(opp_order) if opp_order is not None else (
            list(opp_deck) if opp_deck is not None else list(them.deck or DECK)
        )
        if len(our_names) != 8:
            our_names = list(DECK)
        if len(opp_names) != 8:
            opp_names = list(DECK)
        our_ids, our_mapped = self._map_deck(our_names)
        opp_ids, opp_mapped = self._map_deck(opp_names)
        opp_ev = tuple(opp_evolved if opp_evolved is not None else self.cfg.opp_evolved)
        opp_he = tuple(opp_heroes if opp_heroes is not None else self.cfg.opp_heroes)
        # Only ask for forms of cards actually present in the seat's deck.
        opp_ev = tuple(c for c in opp_ev if c in opp_mapped)
        opp_he = tuple(c for c in opp_he if c in opp_mapped)
        our_he = tuple(c for c in self.cfg.our_heroes if c in our_mapped)
        our_ev = tuple(c for c in EVO_CARDS_26 if c in our_mapped)
        decks = [None, None]
        forms = [None, None]
        decks[our_team] = our_ids
        forms[our_team] = self._forms_for(our_mapped, our_ev, our_he)
        decks[1 - our_team] = opp_ids
        forms[1 - our_team] = self._forms_for(opp_mapped, opp_ev, opp_he)
        shuffle = ShuffleMode.NONE if self.cfg.deck_order_match else ShuffleMode.INDEPENDENT
        if not self.cfg.deck_order_match:
            # Independent shuffle needs a seed search to match the deal; keep it simple.
            shuffle = ShuffleMode.NONE
        elixir = [0, 0]
        tower_hp = [[0, 0, 0], [0, 0, 0]]
        tower_levels = None
        for p in frame.players:
            t = int(p.team)
            elixir[t] = int(p.elixir_milli)
            tower_hp[t] = [int(v) for v in (p.tower_hp or [0, 0, 0])]
        if self.cfg.tower_level_match:
            live_max = [int(v) for v in (us.tower_max_hp or [])]
            if len(live_max) == 3:
                lvl = _tower_level_for_max_hp(self.engine, live_max)
                tower_levels = [lvl, lvl]
            else:
                lvl = _tower_level_for_max_hp(self.engine, [7728, 4858, 4858])
                tower_levels = [lvl, lvl]
        setup = MatchSetup(
            decks=[list(d) for d in decks if d is not None],
            shuffle=shuffle,
            start_tick=int(frame.tick),
            elixir_milli=elixir,
            tower_hp=tower_hp,
            forms=forms,
            tower_levels=tower_levels,
        )
        meta = {
            "our_mapped_deck": our_mapped,
            "opp_live_deck": opp_names,
            "opp_mapped_deck": opp_mapped,
            "opp_order": opp_names,
            "opp_evolved": list(opp_ev),
            "opp_heroes": list(opp_he),
            "our_heroes": list(our_he),
            "tower_levels": tower_levels,
            "missing_opp_cards": sorted({c for c in opp_names if c not in self.catalog}),
        }
        return setup, meta

    def reset(self, setup: MatchSetup, our_team: int, seed: int = 0) -> None:
        self.our_team = int(our_team)
        self.start_tick = int(setup.start_tick)
        self.pending.clear()
        self._seq = 0
        self.submitted.clear()
        self.refused.clear()
        self.last_results = []
        try:
            self.env.reset(seed=seed, options={"setup": setup})
        except ValueError as exc:
            # A setup that asks for forms without ability buttons (defensive fallback).
            if "ability" in str(exc).lower() and not getattr(self.env.action_parser, "ability_buttons", False):
                self.env.action_parser = TileActionParser(ability_buttons=True)
                self.env.action_parser.bind(self.engine)
                self.env.obs_builder.bind(self.engine, self.env.action_parser)
                self.env.reset(seed=seed, options={"setup": setup})
            else:
                raise
        st = self.engine.state()
        self._base_elixir = [int(p.elixir_milli) for p in st.players]
        self._last_obs_elixir = list(self._base_elixir)

    def _refusal(self, seq: int, team: int) -> bool:
        rate = float(self.cfg.refusal_rate)
        if rate <= 0.0:
            return False
        digest = hashlib.md5(f"{self.start_tick}:{team}:{seq}".encode()).digest()
        return (digest[0] / 255.0) < rate

    def queue_play(self, tick: int, team: int, hand_slot: int, card_id: int,
                   x: int, y: int, *, due_tick: int | None = None) -> dict[str, Any]:
        """Accept a recorded play at tick T; deliver it at T + cycle_delay_ticks (or due_tick)."""
        self._seq += 1
        seq = self._seq
        due = int(due_tick) if due_tick is not None else int(tick) + int(self.cfg.cycle_delay_ticks)
        refused = self._refusal(seq, team)
        rec = {
            "seq": seq, "play_tick": int(tick), "due_tick": due, "team": int(team),
            "hand_slot": int(hand_slot), "card_id": int(card_id),
            "card": self.id_to_name.get(int(card_id), "?"),
            "x": int(x), "y": int(y), "refused": refused,
        }
        self.submitted.append(rec)
        if refused:
            self.refused.append(rec)
            return rec
        self.pending.append((due, int(team), int(hand_slot), int(x), int(y), int(card_id), seq))
        return rec

    def step(self, tick: int) -> list[DeployResult]:
        """Advance the engine one tick, delivering due queued commands."""
        due_cmds: list[tuple[int, DeployCommand]] = []
        keep: list[tuple[int, int, int, int, int, int, int]] = []
        for item in self.pending:
            if item[0] <= tick:
                due_cmds.append((item[0], DeployCommand(item[1], item[2], item[3], item[4])))
            else:
                keep.append(item)
        self.pending = keep
        # Preserve tap order within one tick (stable sort on due tick).
        due_cmds.sort(key=lambda pair: pair[0])
        # Engine accepts at most ONE command per team per step (both seats act
        # simultaneously); stagger only extra commands of the SAME team.
        commands: list[DeployCommand] = []
        seen_teams: set[int] = set()
        for _, cmd in due_cmds:
            if cmd.team not in seen_teams:
                commands.append(cmd)
                seen_teams.add(cmd.team)
            else:
                self.pending.append((tick + 1, cmd.team, cmd.hand_slot, cmd.x, cmd.y, -1, 0))
        self.last_results = self.engine.step(commands, 1)
        st = self.engine.state()
        for t in (0, 1):
            v = int(st.players[t].elixir_milli)
            self._last_obs_elixir[t] = v
        return self.last_results

    def corrected_state(self) -> Any:
        """Observation-side projection of regen scale and evo-cycle offset."""
        st = self.engine.state()
        scale = float(self.cfg.elixir_regen_scale)
        if abs(scale - 1.0) > 1e-6 and self._base_elixir is not None:
            players = []
            for t, p in enumerate(st.players):
                delta = int(round((p.elixir_milli - self._base_elixir[t]) * scale))
                val = max(0, min(10000, self._base_elixir[t] + delta))
                players.append(msgspec.structs.replace(p, elixir_milli=val))
            st = msgspec.structs.replace(st, players=players)
        off = int(self.cfg.evo_cycle_offset)
        if off != 0:
            players = []
            for p in st.players:
                evo = [
                    [int(row[0]), max(0, int(row[1]) + off), int(row[2]), int(row[3])]
                    for row in (p.evo or [])
                ]
                players.append(msgspec.structs.replace(p, evo=evo))
            st = msgspec.structs.replace(st, players=players)
        return st

    def legal_action_index(self, state: Any, team: int, slot: int, x: int, y: int) -> tuple[bool, str]:
        """Check recorded play legality against the sim action mask + pending shadow plays."""
        if not (0 <= slot < HAND_SIZE):
            return False, "bad_slot"
        ox, oy = to_own(self.arena, team, int(x), int(y))
        tx, ty = ox // self.arena.subtile, oy // self.arena.subtile
        if not (0 <= tx < self.arena.tiles_x and 0 <= ty < self.arena.tiles_y):
            return False, "out_of_arena"
        idx = 1 + slot * self.arena.tiles_y * self.arena.tiles_x + ty * self.arena.tiles_x + tx
        mask = self.env.action_parser.action_mask(state, team)
        if not bool(mask[idx]):
            status = self.engine.check_deploy(DeployCommand(team, slot, int(x), int(y)))
            name = DeployStatus(status).name if 0 <= status < len(DeployStatus) else str(status)
            if self.cfg.action_mask_mode == "relaxed" and name in (
                "TOO_EARLY", "CARD_PENDING", "NOT_ENOUGH_ELIXIR"
            ):
                pass  # live client permits queueing; apply our own shadow-pending checks below
            else:
                return False, f"mask:{name}"
        if self.cfg.action_mask_mode in ("live_pending", "relaxed"):
            elixir_by_id = {int(c.card_id): int(c.elixir) for c in self.engine.cards()}
            reserved = sum(
                elixir_by_id.get(int(item[5]), 0)
                for item in self.pending
                if item[1] == team and int(item[5]) >= 0
            )
            cid = int(state.players[team].hand[slot])
            card_cost = elixir_by_id.get(cid, 0)
            if (self.cfg.action_mask_mode == "live_pending"
                    and state.players[team].elixir_milli - int(reserved) * 1000 < int(card_cost) * 1000):
                return False, "pending_elixir"
            if any(item[1] == team and item[2] == slot for item in self.pending):
                return False, "pending_slot"
        return True, "OK"

    def close(self) -> None:
        self.env.close()


# ---------------------------------------------------------------------------
# Live Evo/Hero reconstruction from units[].name
# ---------------------------------------------------------------------------


def name_matches_card(unit_name: str, card: str) -> bool:
    """Whether a live unit name belongs to a deck card (form suffixes stripped)."""
    u = str(unit_name)
    patterns = OUR_CARD_TO_NAME_PATTERNS.get(card)
    if patterns is not None:
        return any(p.lower() in u.lower() for p in patterns)
    base = re.sub(r"(?i)(_EV1|_EVOLVED|Evo|Hero|_HERO|HeroForm)$", "", card)
    return bool(base) and (base.lower() in u.lower() or card.lower() in u.lower())


def reconstruct_forms_from_frames(
    deck: Sequence[str], frames: Sequence[Frame], our_team: int
) -> dict[str, Any]:
    """Infer Evo/Hero forms from board `units[].name` (players[].evo/heroes are always empty)."""
    opp = 1 - int(our_team)
    evo_hits: Counter[str] = Counter()
    hero_hits: Counter[str] = Counter()
    live_names: Counter[str] = Counter()
    for fr in frames:
        for u in fr.units:
            uname = str(u.name)
            if int(u.team) != opp or uname in ("KingTower", "PrincessTower"):
                continue
            live_names[uname] += 1
            is_evo = any(m.lower() in uname.lower() for m in EVO_NAME_MARKERS)
            is_hero = any(m.lower() in uname.lower() for m in HERO_NAME_MARKERS)
            for card in deck:
                if name_matches_card(uname, card):
                    if is_evo:
                        evo_hits[card] += 1
                    if is_hero:
                        hero_hits[card] += 1
                    break
    return {
        "evolved": tuple(sorted(evo_hits)),
        "heroes": tuple(sorted(hero_hits)),
        "evo_hits": dict(evo_hits),
        "hero_hits": dict(hero_hits),
        "distinct_unit_names": len(live_names),
        "evo_present": bool(evo_hits),
        "hero_present": bool(hero_hits),
    }


def scan_opponent_fidelity(sessions: Sequence[str] = R3_SESSIONS,
                           *, limit: int | None = None) -> dict[str, Any]:
    """Scan recorded live sessions for Evo/Hero presence and metadata emptiness."""
    per_game: list[dict[str, Any]] = []
    frames_total = 0
    metadata_evo_set = 0
    metadata_hero_set = 0
    play_results: Counter[str] = Counter()
    play_total = 0
    reg_wins = reg_losses = ot_games = 0
    for sess in sessions:
        idx = MATCH_ROOT / sess / "index.jsonl"
        if not idx.is_file():
            continue
        for summary in _load_jsonl(idx):
            if limit is not None and len(per_game) >= limit:
                break
            path = MATCH_ROOT / sess / summary["file"]
            if not path.is_file():
                continue
            frames, plays, results = load_live_match(path)
            frames_total += len(frames)
            our_team = int(summary["our_team"])
            opp_deck = None
            for fr in frames:
                p = _player(fr, 1 - our_team)
                if p.deck and len(p.deck) == 8:
                    opp_deck = [str(c) for c in p.deck]
                    break
            rec = reconstruct_forms_from_frames(opp_deck or (), frames, our_team)
            rec["match"] = summary["id"]
            rec["session"] = sess
            rec["outcome"] = summary["outcome"]
            rec["ticks"] = int(summary.get("ticks", 0))
            rec["overtime"] = int(summary.get("ticks", 0)) >= REGULATION_TICKS
            for fr in frames:
                for p in fr.players:
                    metadata_evo_set += int(bool(p.evo))
                    metadata_hero_set += int(bool(p.heroes) or bool(p.abilities))
            for r in results:
                play_results[str(r.get("reason") or ("ok" if r.get("ok") else "failed"))] += 1
            play_total += len(plays)
            if rec["overtime"]:
                ot_games += 1
            elif summary["outcome"] == "win":
                reg_wins += 1
            else:
                reg_losses += 1
            per_game.append(rec)
    n = len(per_game)
    evo_games = sum(1 for r in per_game if r["evo_present"])
    hero_games = sum(1 for r in per_game if r["hero_present"])
    return {
        "generated_utc": now_utc(),
        "games": n,
        "frames": frames_total,
        "evo_games": evo_games,
        "hero_games": hero_games,
        "evo_presence_pct": round(100.0 * evo_games / n, 1) if n else 0.0,
        "hero_presence_pct": round(100.0 * hero_games / n, 1) if n else 0.0,
        "metadata_evo_populated_frames": metadata_evo_set,
        "metadata_hero_populated_frames": metadata_hero_set,
        "regulation_wins": reg_wins,
        "regulation_losses": reg_losses,
        "overtime_games": ot_games,
        "overtime_pct": round(100.0 * ot_games / n, 1) if n else 0.0,
        "play_results_total": sum(play_results.values()),
        "play_results_by_reason": dict(play_results),
        "regulatory_context": {
            "R1_LIVE_ONLY_GATES": STANDING_RULES["R1_LIVE_ONLY_GATES"],
            "R2_STOP_TRAINING_FINAL": STANDING_RULES["R2_STOP_TRAINING_FINAL"],
        },
        "per_game": per_game,
    }


# ---------------------------------------------------------------------------
# Live & sim spawn events
# ---------------------------------------------------------------------------


def infer_live_exec_ticks(frames: Sequence[Frame], plays: Sequence[dict[str, Any]],
                          spawns: Sequence[dict[str, Any]], our_team: int
                          ) -> list[int | None]:
    """Infer each play's live execution tick from the first hand-slot refill frame.

    The live client cycles a card at command run (``cycles_at_run``), so the
    frame where ``hand[slot]`` stops being the played card bounds the run tick
    to within one frame-sampling interval (~10 ticks / 500 ms).  No opponent
    actions are involved.
    """
    fbt = {int(f.tick): f for f in frames}
    max_tick = max(fbt, default=0)
    out: list[int | None] = []
    for q, sp in zip(plays, spawns, strict=True):
        card = str(q["card"])
        slot = int(q["hand_slot"])
        t = int(q["tick"])
        exec_tick: int | None = None
        for ft in range(t + 1, min(t + 120, max_tick) + 1):
            f = fbt.get(ft)
            if f is None:
                continue
            us = _player(f, our_team)
            hand = list(us.hand or ())
            if len(hand) > slot and hand[slot] != card:
                exec_tick = ft
                break
        if exec_tick is None and sp["spawn_tick"] is not None:
            exec_tick = int(sp["spawn_tick"])
        out.append(exec_tick)
    return out


_CARD_COST_CACHE: dict[str, int] | None = None


def _card_costs() -> dict[str, int]:
    global _CARD_COST_CACHE
    if _CARD_COST_CACHE is None:
        from royalegym.rust_engine import RustEngine
        _CARD_COST_CACHE = {str(c.name): int(c.elixir) for c in RustEngine().cards()}
    return _CARD_COST_CACHE


def infer_opponent_plays(frames: Sequence[Frame], opp_team: int
                         ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Infer approximate enemy plays from consecutive live frames (diagnostic only).

    Signal: an enemy hand slot changes by exactly one card while the cycle queue
    rotates and elixir drops by the card's cost minus the regen over the frame
    interval; new enemy units with the matching spawned form confirm the deploy
    and give an approximate tap position.  Returns inferred plays and coverage
    diagnostics.  NO opponent actions are present in the logs themselves.
    """
    costs = _card_costs()
    out: list[dict[str, Any]] = []
    seen_uids: set[int] = set()
    explained_enemy_spawns = 0
    total_enemy_spawns = 0
    evidence_counts: Counter[str] = Counter()
    for prev, cur in zip(frames, frames[1:], strict=False):
        pp, cp = _player(prev, opp_team), _player(cur, opp_team)
        dt = int(cur.tick) - int(prev.tick)
        if dt <= 0:
            continue
        new_units = [
            u for u in cur.units
            if int(u.uid) not in seen_uids and int(u.team) == opp_team
            and int(u.kind) not in (2, 3)
        ]
        total_enemy_spawns += len(new_units)
        ph, ch = [str(c) for c in (pp.hand or [])], [str(c) for c in (cp.hand or [])]
        changed = [i for i in range(min(len(ph), len(ch))) if ph[i] != ch[i]]
        if len(changed) != 1 or len(ph) != 4 or len(ch) != 4:
            seen_uids.update(int(u.uid) for u in cur.units)
            continue
        slot = changed[0]
        card = ph[slot]
        pc, cc = [str(c) for c in (pp.cycle or [])], [str(c) for c in (cp.cycle or [])]
        pn, cn = str(pp.next_card), str(cp.next_card)
        cycle_ok = (
            ch[slot] == pn
            and len(pc) == 3 and len(cc) == 3
            and cn == pc[0] and cc == pc[1:] + [card]
        )
        elixir_delta = int(cp.elixir_milli) - int(pp.elixir_milli)
        regen = 17.85 * dt * (2.0 if int(cur.tick) >= REGULATION_TICKS * 2 else 1.0)
        cost_milli = int(costs.get(card, 0)) * 1000
        elixir_ok = abs(elixir_delta - regen + cost_milli) <= 700
        # Spawned-form confirmation (best effort; handles Hero/Evo and multi-unit
        # spawn names such as SkeletonArmy -> Skeleton, MinionHorde -> Minion).
        pats = _card_name_patterns(card)
        uname_clean = re.sub(r"(?i)(_EV1|_EVOLVED|Evo|Hero|_HERO|HeroForm)$", "", card).lower()
        name_hits = [
            u for u in new_units
            if any(p.lower() in str(u.name).lower() for p in pats)
            or (len(uname_clean) >= 4 and (
                uname_clean[:5] in str(u.name).lower()
                or str(u.name).lower()[:5] in uname_clean
            ))
        ]
        # Tower damage from spells with no persistent unit: leave position unknown.
        if name_hits:
            # First wave = units with the highest deploy_ticks (spawned together).
            max_dt = max(int(u.deploy_ticks) for u in name_hits)
            wave = [u for u in name_hits if int(u.deploy_ticks) >= max_dt - 2]
            cx = sorted(int(u.x) for u in wave)[len(wave) // 2]
            cy = sorted(int(u.y) for u in wave)[len(wave) // 2]
            x = min(17000, max(1000, (cx // 1000) * 1000 + 500))
            y = min(31000, max(1000, (cy // 1000) * 1000 + 500))
            explained_enemy_spawns += len(wave)
        else:
            x, y = None, None
        confidence = (
            "high" if cycle_ok and elixir_ok and name_hits
            else "medium" if cycle_ok and elixir_ok
            else "low" if cycle_ok
            else "unconfirmed"
        )
        evidence_counts[confidence] += 1
        out.append({
            "tick": int(prev.tick),
            "observation_tick": int(cur.tick),
            "exec_tick": int(cur.tick),
            "team": int(opp_team),
            "hand_slot": int(slot),
            "card": card,
            "x": x, "y": y,
            "confidence": confidence,
            "cycle_ok": cycle_ok,
            "elixir_ok": elixir_ok,
            "elixir_delta": elixir_delta,
            "expected_delta": int(round(regen - cost_milli)),
            "spawn_units": len(name_hits),
        })
        seen_uids.update(int(u.uid) for u in cur.units)
    playable = [p for p in out if p["x"] is not None and p["confidence"] != "unconfirmed"]
    coverage = {
        "inferred_total": len(out),
        "playable_with_position": len(playable),
        "by_confidence": dict(evidence_counts),
        "high_confidence_pct": round(100.0 * evidence_counts["high"] / len(out), 1) if out else 0.0,
        "cycle_ok_pct": round(100.0 * sum(1 for p in out if p["cycle_ok"]) / len(out), 1) if out else 0.0,
        "elixir_ok_pct": round(100.0 * sum(1 for p in out if p["elixir_ok"]) / len(out), 1) if out else 0.0,
        "enemy_unit_spawns_explained": explained_enemy_spawns,
        "enemy_unit_spawns_total": total_enemy_spawns,
        "enemy_spawn_explained_pct": round(
            100.0 * explained_enemy_spawns / total_enemy_spawns, 1
        ) if total_enemy_spawns else 0.0,
        "note": (
            "Inferred from observable frame deltas only (no opponent actions exist in "
            "the logs); approximate tap position and execution tick carry <=1 frame "
            "quantization (~500 ms). Diagnostic only under R1 LIVE_ONLY_GATES."
        ),
    }
    return playable, coverage


def infer_live_play_made(frames: Sequence[Frame], plays: Sequence[dict[str, Any]],
                         spawns: Sequence[dict[str, Any]], our_team: int
                         ) -> list[bool]:
    """Infer which recorded plays actually executed from live frames alone.

    Uses observable frame evidence: a matching new our-team unit near the play
    (for troop/building cards), or the played slot refilling within 60 ticks
    (for spells and unspawned units).  Models the live refusal / commit-cascade
    gap without any opponent-action assumption.
    """
    fbt = {int(f.tick): f for f in frames}
    max_tick = max(fbt, default=0)
    out: list[bool] = []
    for q, sp in zip(plays, spawns, strict=True):
        if sp["units"]:
            out.append(True)
            continue
        card = str(q["card"])
        slot = int(q["hand_slot"])
        t = int(q["tick"])
        made = False
        for ft in range(t + 1, min(t + 60, max_tick) + 1):
            f = fbt.get(ft)
            if f is None:
                continue
            us = _player(f, our_team)
            hand = list(us.hand or ())
            if len(hand) > slot and hand[slot] != card:
                made = True
                break
        out.append(made)
    return out


def _card_name_patterns(card: str) -> tuple[str, ...]:
    return OUR_CARD_TO_NAME_PATTERNS.get(card, (card,))


def live_spawn_events(frames: Sequence[Frame], plays: Sequence[dict[str, Any]],
                      our_team: int, scale: int) -> list[dict[str, Any]]:
    """Find the first live frame after each play with matching newly spawned our units."""
    by_tick = {int(f.tick): f for f in frames}
    ticks = sorted(by_tick)
    out: list[dict[str, Any]] = []
    for q in plays:
        t = int(q["tick"])
        card = str(q["card"])
        px, py = int(q["x"]), int(q["y"])
        pats = _card_name_patterns(card)
        seen = {
            int(u.uid) for f in frames if int(f.tick) < t for u in f.units
        }
        found: dict[str, Any] | None = None
        for ft in ticks:
            if ft < t or ft > t + 120:
                continue
            fr = by_tick[ft]
            cands = [
                u for u in fr.units
                if int(u.team) == our_team
                and int(u.uid) not in seen
                and int(u.kind) not in (2, 3)
                and any(p.lower() in str(u.name).lower() for p in pats)
                and abs(int(u.x) - px) <= 2500
                and abs(int(u.y) - py) <= 2500
            ]
            if cands:
                found = {
                    "play_tick": t, "card": card, "x": px, "y": py,
                    "spawn_tick": ft, "delay_ticks": ft - t,
                    "hand_slot": int(q.get("hand_slot", -1)),
                    "units": [
                        {"name": str(u.name), "x": int(u.x), "y": int(u.y),
                         "deploy_ticks": int(u.deploy_ticks), "uid": int(u.uid)}
                        for u in cands
                    ],
                }
                break
        if found is None:
            found = {
                "play_tick": t, "card": card, "x": px, "y": py,
                "spawn_tick": None, "delay_ticks": None,
                "hand_slot": int(q.get("hand_slot", -1)), "units": [],
            }
        out.append(found)
    return out


def _new_sim_entities(prev_uids: set[int], state: Any, our_team: int) -> list[Any]:
    return [
        u for u in state.entities
        if int(u.team) == our_team and int(u.uid) not in prev_uids
        and int(u.kind) not in (2, 3)
    ]


def _sim_card_matches(card: str, ent: Any, id_to_name: dict[int, str]) -> bool:
    cname = id_to_name.get(int(ent.card_id), "")
    pats = _card_name_patterns(card)
    return any(p.lower() in cname.lower() for p in pats)


def sim_spawn_events(replay: dict[str, Any], scale: int) -> list[dict[str, Any]]:
    """Derive sim spawn events from the sim entity snapshots recorded at frame ticks."""
    return replay.get("sim_spawns", [])


# ---------------------------------------------------------------------------
# One-match replay
# ---------------------------------------------------------------------------


def replay_match(summary: dict[str, Any], cfg: CalibrationConfig,
                 decisions: Sequence[dict[str, Any]] | None = None,
                 *, collect_series: bool = False,
                 inferred_opp_plays: Sequence[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Stream one recorded match and replay our plays through CalibratedEnv26."""
    mid = str(summary["id"])
    path = MATCH_ROOT / summary["file"]
    frames, plays, results = load_live_match(path)
    if not frames or not plays:
        return {"match": mid, "error": "missing frames or plays"}
    our_team = int(summary["our_team"])
    opp_team = 1 - our_team
    wrap = CalibratedEnv26(cfg)
    try:
        # Anchor to the first frame before the first play where our deal is fully known.
        first_play_tick = int(plays[0]["tick"])
        anchor = next(
            (f for f in frames
             if int(f.tick) <= first_play_tick and _deck_order(_player(f, our_team)) is not None
             and _player(f, our_team).elixir_known),
            None,
        )
        if anchor is None:
            return {"match": mid, "error": "no valid anchor frame"}
        us0 = _player(anchor, our_team)
        our_order = _deck_order(us0)
        opp_deck = [str(c) for c in (_player(anchor, opp_team).deck or [])]
        if len(opp_deck) != 8:
            opp_deck = list(DECK)
        rec_forms = reconstruct_forms_from_frames(opp_deck, frames, our_team)
        opp_ev = cfg.opp_evolved or rec_forms["evolved"]
        opp_he = cfg.opp_heroes or rec_forms["heroes"]
        our_forms = reconstruct_forms_from_frames(
            list(us0.deck or DECK), frames, 1 - our_team
        ) if False else None
        # Our hero evidence comes from OUR team's units (our_team), not the opponent's.
        our_hero_hits: Counter[str] = Counter()
        our_evo_hits: Counter[str] = Counter()
        for fr in frames:
            for u in fr.units:
                if int(u.team) != our_team:
                    continue
                uname = str(u.name)
                for card in (us0.deck or DECK):
                    if name_matches_card(uname, str(card)):
                        if any(m.lower() in uname.lower() for m in HERO_NAME_MARKERS):
                            our_hero_hits[str(card)] += 1
                        if any(m.lower() in uname.lower() for m in EVO_NAME_MARKERS):
                            our_evo_hits[str(card)] += 1
                        break
        our_heroes = cfg.our_heroes or tuple(sorted(our_hero_hits))
        local_cfg = replace(cfg, our_heroes=our_heroes, opp_evolved=opp_ev, opp_heroes=opp_he)
        wrap.cfg = local_cfg
        # Ensure ability buttons exist if either seat has a hero form.
        if (our_heroes or opp_he) and not getattr(wrap.env.action_parser, "ability_buttons", False):
            wrap.env.action_parser = TileActionParser(ability_buttons=True)
            wrap.env.action_parser.bind(wrap.engine)
            wrap.env.obs_builder.bind(wrap.engine, wrap.env.action_parser)
        opp_order = _deck_order(_player(anchor, opp_team))
        setup, meta = wrap.setup_for_frame(
            anchor, our_team, our_order=our_order, opp_deck=opp_deck,
            opp_evolved=opp_ev, opp_heroes=opp_he, opp_order=opp_order,
        )
        wrap.reset(setup, our_team,
                   seed=sum(ord(c) for c in meta["our_mapped_deck"][0]) + int(anchor.tick))
        start_tick = int(anchor.tick)
        end_tick = min(int(summary.get("ticks", frames[-1].tick)), int(frames[-1].tick))
        live_max_ref = [
            [max(1, int(v)) for v in (p.tower_max_hp or [7728, 4858, 4858])]
            for p in anchor.players
        ]
        frame_by_tick = {int(f.tick): f for f in frames}
        plays_by_tick: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for q in plays:
            item = dict(q)
            item["_seat"] = "ours"
            plays_by_tick[int(q["tick"])].append(item)
        if cfg.use_inferred_opponent and inferred_opp_plays:
            for q in inferred_opp_plays:
                item = dict(q)
                item["_seat"] = "opponent"
                plays_by_tick[int(q["tick"])].append(item)
        decisions_by_tick = {int(d["tick"]): d for d in (decisions or []) if d.get("tick") is not None}

        live_spawns = live_spawn_events(frames, plays, our_team, wrap.scale)
        made_flags = infer_live_play_made(frames, plays, live_spawns, our_team)
        made_by_tick: dict[int, bool] = {
            int(q["tick"]): bool(m) for q, m in zip(plays, made_flags, strict=True)
        }
        exec_by_tick: dict[int, int | None] = {
            int(q["tick"]): e for q, e in zip(
                plays, infer_live_exec_ticks(frames, plays, live_spawns, our_team), strict=True
            )
        }
        eng_delay = max(0, int(cfg.deploy_delay_ticks) - int(cfg.cycle_delay_ticks))
        sim_spawns: list[dict[str, Any]] = []
        play_checks: list[dict[str, Any]] = []
        elixir_errors: list[float] = []
        tower_err_own: list[float] = []
        tower_err_opp: list[float] = []
        opp_snapshot_elixir_err: list[float] = []
        opp_snapshot_hand_mismatch = 0
        opp_snapshot_n = 0
        series: list[dict[str, Any]] = []
        prev_uids = {int(u.uid) for u in wrap.engine.state().entities}
        sim_new_by_tick: dict[int, list[dict[str, Any]]] = {}
        sim_first_spawn: dict[int, dict[str, Any]] = {}
        our_reg_concede = False
        opp_reg_concede = False
        legal_total = 0
        hand_cycle_match = 0
        # Shadow cycle queues (next_card + cycle[3]); advanced only on accepted plays.
        from collections import deque
        our_queue: deque[str] = deque(our_order[4:])
        opp_queue: deque[str] = deque((opp_order or [])[4:])

        for tick in range(start_tick, end_tick + 1):
            # 1) Queue our recorded plays (and, when enabled, inferred opponent plays).
            for q in plays_by_tick.get(tick, []):
                seat = q.get("_seat", "ours")
                team = our_team if seat == "ours" else opp_team
                card = str(q["card"])
                slot = int(q["hand_slot"])
                if q.get("x") is None or q.get("y") is None:
                    continue
                x_live, y_live = int(q["x"]), int(q["y"])
                x, y = x_live * wrap.scale, y_live * wrap.scale
                cid = wrap.catalog.get(card, -1)
                if seat == "opponent":
                    # Approximate enemy play: no legality/hand-cycle gate (inferred),
                    # schedule at observed frame tick minus engine delay.
                    due = max(tick, int(q.get("exec_tick", tick)) - eng_delay)
                    if cid >= 0:
                        wrap.queue_play(tick, team, slot, cid, x, y, due_tick=due)
                    continue
                st_before = wrap.corrected_state()
                legal, reason = wrap.legal_action_index(st_before, our_team, slot, x, y)
                # Hand/cycle identity at the decision tick.
                live_frame = frame_by_tick.get(tick)
                hand_ok = cycle_ok = False
                if live_frame is not None:
                    us = _player(live_frame, our_team)
                    sim_p = st_before.players[our_team]
                    sim_hand = [wrap.id_to_name.get(c, "?") for c in sim_p.hand]
                    hand_ok = sim_hand == [str(c) for c in (us.hand or [])]
                    live_hand_cycle = (
                        [str(c) for c in (us.hand or [])]
                        + ([str(us.next_card)] if us.next_card is not None else [])
                        + [str(c) for c in (us.cycle or [])]
                    )
                    sim_hand_cycle = sim_hand + list(our_queue)[:4]
                    cycle_ok = sim_hand_cycle == live_hand_cycle
                if legal:
                    legal_total += 1
                if hand_ok and cycle_ok:
                    hand_cycle_match += 1
                live_made = made_by_tick.get(tick, True)
                dropped = bool(cfg.use_refusal_oracle and not live_made)
                due_override = None
                if cfg.use_live_exec_ticks and exec_by_tick.get(tick) is not None:
                    due_override = max(tick, int(exec_by_tick[tick]) - eng_delay)
                cur_rec = (wrap.queue_play(tick, our_team, slot, cid, x, y, due_tick=due_override)
                           if cid >= 0 and not dropped else None)
                play_checks.append({
                    "tick": tick, "card": card, "slot": slot,
                    "x": x_live, "y": y_live, "legal": legal, "reason": reason,
                    "hand_ok": hand_ok, "cycle_ok": cycle_ok,
                    "live_made": live_made, "dropped": dropped,
                    "refused": bool(cur_rec and cur_rec["refused"]),
                })
            # 2) Advance one tick.
            wrap.step(tick)
            for res in wrap.last_results:
                if res.status == DeployStatus.OK:
                    if res.team == our_team:
                        if our_queue:
                            our_queue.popleft()
                        our_queue.append(wrap.id_to_name.get(int(res.card_id), "?"))
                    else:
                        if opp_queue:
                            opp_queue.popleft()
                        opp_queue.append(wrap.id_to_name.get(int(res.card_id), "?"))
            # 3) Record sim entities spawned at this tick (matched to plays after the loop,
            #    since a delayed command spawns units at T + deploy/cycle delay, not at T).
            st = wrap.corrected_state()
            new = _new_sim_entities(prev_uids, st, our_team)
            if new:
                sim_new_by_tick[tick] = [
                    {"name": wrap.id_to_name.get(int(u.card_id), "?"),
                     "x": int(u.x), "y": int(u.y),
                     "deploy_ticks": int(u.deploy_ticks), "uid": int(u.uid),
                     "entity": u}
                    for u in new
                ]
            prev_uids.update(int(u.uid) for u in st.entities)
            # 4) Tick-by-tick comparison at live frame ticks.
            lf = frame_by_tick.get(tick)
            if lf is not None and not st.game_over:
                sim_us, live_us = st.players[our_team], _player(lf, our_team)
                sim_them, live_them = st.players[opp_team], _player(lf, opp_team)
                elixir_errors.append(abs(int(sim_us.elixir_milli) - int(live_us.elixir_milli)) / 1000.0)
                for slot_i in range(3):
                    mx = live_max_ref[our_team][slot_i]
                    tower_err_own.append(
                        abs(int(sim_us.tower_hp[slot_i]) - int(live_us.tower_hp[slot_i])) / mx
                    )
                    mxo = live_max_ref[opp_team][slot_i]
                    tower_err_opp.append(
                        abs(int(sim_them.tower_hp[slot_i]) - int(live_them.tower_hp[slot_i])) / mxo
                    )
                if tick < REGULATION_TICKS:
                    our_reg_concede |= any(int(sim_them.tower_hp[i]) <= 0 for i in (1, 2))
                    opp_reg_concede |= any(int(sim_us.tower_hp[i]) <= 0 for i in (1, 2))
                dec = decisions_by_tick.get(tick)
                if dec is not None and dec.get("opp_elixir_before") is not None:
                    opp_snapshot_n += 1
                    opp_snapshot_elixir_err.append(
                        abs(sim_them.elixir_milli / 1000.0 - float(dec["opp_elixir_before"]))
                    )
                    live_opp_hand = dec.get("opp_hand_before")
                    if live_opp_hand:
                        sim_opp_hand = [wrap.id_to_name.get(c, "?") for c in sim_them.hand]
                        if sim_opp_hand != list(live_opp_hand):
                            opp_snapshot_hand_mismatch += 1
                if collect_series:
                    series.append({
                        "tick": tick,
                        "live_elixir": int(live_us.elixir_milli),
                        "sim_elixir": int(sim_us.elixir_milli),
                        "live_tower_own": [int(v) for v in live_us.tower_hp],
                        "sim_tower_own": [int(v) for v in sim_us.tower_hp],
                        "live_tower_opp": [int(v) for v in live_them.tower_hp],
                        "sim_tower_opp": [int(v) for v in sim_them.tower_hp],
                    })
            if st.game_over:
                break

        # Match each recorded play to the first sim tick (within 120 ticks) that
        # spawns a compatible our-team unit near the play's position.
        for q in plays:
            key = int(q["tick"])
            if cfg.use_refusal_oracle and not made_by_tick.get(key, True):
                continue
            px, py = int(q["x"]) * wrap.scale, int(q["y"]) * wrap.scale
            card = str(q["card"])
            for st_tick in range(key, min(key + 120, end_tick) + 1):
                cands = [u for u in sim_new_by_tick.get(st_tick, [])
                         if _sim_card_matches(card, u["entity"], wrap.id_to_name)
                         and abs(int(u["x"]) - px) <= wrap.arena.subtile
                         and abs(int(u["y"]) - py) <= wrap.arena.subtile]
                if cands:
                    sim_first_spawn[key] = {
                        "play_tick": key, "card": card,
                        "spawn_tick": st_tick, "delay_ticks": st_tick - key,
                        "units": [{k: v for k, v in u.items() if k != "entity"} for u in cands],
                    }
                    break
        sim_spawns = [sim_first_spawn[int(q["tick"])] for q in plays
                      if int(q["tick"]) in sim_first_spawn]
        # Pair live and sim spawn events by play tick; check within 1 tile (18000 subtiles).
        live_by_play = {int(e["play_tick"]): e for e in live_spawns}
        sim_by_play = {int(e["play_tick"]): e for e in sim_spawns}
        spawn_delays: list[float] = []
        spawns_within_tile = 0
        spawns_reproduced = 0
        spawns_considered = 0
        spawns_active_considered = 0
        spawns_active_within_tile = 0
        for pt, le in live_by_play.items():
            if not le["units"]:
                continue  # spell with no persistent unit; not a unit-spawn event
            if cfg.use_refusal_oracle and not made_by_tick.get(pt, True):
                continue
            spawns_considered += 1
            se = sim_by_play.get(pt)
            if se is None or le["delay_ticks"] is None:
                continue
            spawn_delays.append(float(se["delay_ticks"] - le["delay_ticks"]))
            if se["units"]:
                spawns_reproduced += 1
                tol = wrap.arena.subtile  # 1 tile in engine subtiles
                luc = le["units"][0]
                if any(abs(int(su["x"]) - int(luc["x"]) * wrap.scale) <= tol
                       and abs(int(su["y"]) - int(luc["y"]) * wrap.scale) <= tol
                       for su in se["units"]):
                    spawns_within_tile += 1
        # Enemy unit spawns observed in live frames (unfixable: no opponent actions in logs).
        live_enemy_spawns = 0
        prev_all = {int(u.uid) for u in frames[0].units}
        for fr in frames:
            new_ids = {int(u.uid) for u in fr.units} - prev_all
            live_enemy_spawns += sum(
                1 for u in fr.units if int(u.uid) in new_ids
                and int(u.team) == opp_team and int(u.kind) not in (2, 3)
            )
            prev_all.update(int(u.uid) for u in fr.units)

        final_sim = wrap.corrected_state()
        sim_end_tick = int(final_sim.tick)
        for pt, le in live_by_play.items():
            if not le["units"]:
                continue
            if cfg.use_refusal_oracle and not made_by_tick.get(pt, True):
                continue
            if pt + int(le["delay_ticks"] or 0) > sim_end_tick:
                continue  # sim battle ended before this live play could resolve
            spawns_active_considered += 1
            se = sim_by_play.get(pt)
            if se is not None and se["units"]:
                tol = wrap.arena.subtile
                luc = le["units"][0]
                if any(abs(int(su["x"]) - int(luc["x"]) * wrap.scale) <= tol
                       and abs(int(su["y"]) - int(luc["y"]) * wrap.scale) <= tol
                       for su in se["units"]):
                    spawns_active_within_tile += 1
        final_live = frame_by_tick.get(min(end_tick, max(frame_by_tick)))
        sim_final_winner = None
        if final_sim.game_over:
            sim_final_winner = "us" if final_sim.winner == our_team else "them"
        result: dict[str, Any] = {
            "match": mid,
            "outcome": summary["outcome"],
            "our_team": our_team,
            "frames": len(frames),
            "plays": len(plays),
            "ticks": end_tick - start_tick,
            "anchor_tick": start_tick,
            "config": asdict(cfg),
            "meta": meta,
            "our_hero_evidence": dict(our_hero_hits),
            "opp_evo_evidence": rec_forms["evo_hits"],
            "opp_hero_evidence": rec_forms["hero_hits"],
            "live_play_results": len(results),
            "live_play_failures": sum(1 for r in results if not r.get("ok")),
            "play_checks_n": len(play_checks),
            "play_legal_n": legal_total,
            "play_hand_cycle_match_n": hand_cycle_match,
            "play_illegal_reasons": dict(Counter(p["reason"] for p in play_checks if not p["legal"])),
            "elixir_mean_abs": _mean(elixir_errors),
            "elixir_rms": math.sqrt(_mean([e * e for e in elixir_errors])),
            "tower_err_own_mean": _mean(tower_err_own),
            "tower_err_opp_mean": _mean(tower_err_opp),
            "tower_err_all_mean": _mean(tower_err_own + tower_err_opp),
            "tower_err_all_max": max(tower_err_own + tower_err_opp, default=0.0),
            "deploy_offsets": spawn_delays,
            "deploy_offset_median": _median(spawn_delays),
            "spawns_considered": spawns_considered,
            "spawns_reproduced": spawns_reproduced,
            "spawns_within_tile": spawns_within_tile,
            "spawns_active_considered": spawns_active_considered,
            "spawns_active_within_tile": spawns_active_within_tile,
            "sim_end_tick": sim_end_tick,
            "live_enemy_spawns": live_enemy_spawns,
            "opp_snapshot_n": opp_snapshot_n,
            "opp_snapshot_elixir_mean_abs": _mean(opp_snapshot_elixir_err),
            "opp_snapshot_hand_mismatch": opp_snapshot_hand_mismatch,
            "our_reg_concede": our_reg_concede,
            "opp_reg_concede": opp_reg_concede,
            "live_reg_concede": (
                int(summary.get("ticks", 0)) < REGULATION_TICKS
                and summary["outcome"] == "win"
            ),
            "sim_final_winner": sim_final_winner,
            "live_final_winner": summary["outcome"],
            "sim_final_tick": int(final_sim.tick),
            "play_checks": play_checks,
            "sim_spawns": sim_spawns,
            "live_spawns": live_spawns,
            "refusal_rate_cfg": cfg.refusal_rate,
            "refused_plays": len(wrap.refused),
        }
        if collect_series:
            result["series"] = series
        return result
    finally:
        wrap.close()


def run_parity_suite(cfg: CalibrationConfig, suite: Sequence[dict[str, Any]],
                     decisions: dict[str, list[dict[str, Any]]] | None = None,
                     *, verbose: bool = False,
                     inferred_opponent: dict[str, list[dict[str, Any]]] | None = None) -> dict[str, Any]:
    t0 = time.monotonic()
    per_match: list[dict[str, Any]] = []
    for i, summary in enumerate(suite):
        r = replay_match(
            summary, cfg, (decisions or {}).get(str(summary["id"])),
            inferred_opp_plays=(inferred_opponent or {}).get(str(summary["id"])),
        )
        per_match.append(r)
        if verbose and (i + 1) % 5 == 0:
            print(f"  replayed {i + 1}/{len(suite)} matches", flush=True)
    agg = aggregate_parity(per_match, cfg)
    agg["runtime_s"] = round(time.monotonic() - t0, 2)
    agg["peak_rss_gb"] = peak_rss_gb()
    return agg


def aggregate_parity(per_match: Sequence[dict[str, Any]], cfg: CalibrationConfig) -> dict[str, Any]:
    errors = [r for r in per_match if "error" in r]
    ok = [r for r in per_match if "error" not in r]
    plays = sum(int(r["play_checks_n"]) for r in ok)
    legal = sum(int(r["play_legal_n"]) for r in ok)
    hand_cycle = sum(int(r["play_hand_cycle_match_n"]) for r in ok)
    offsets = [float(x) for r in ok for x in r["deploy_offsets"]]
    elixirs = [float(r["elixir_mean_abs"]) for r in ok]
    tower_own = [float(r["tower_err_own_mean"]) for r in ok]
    tower_opp = [float(r["tower_err_opp_mean"]) for r in ok]
    tower_all = [float(r["tower_err_all_mean"]) for r in ok]
    spawns_considered = sum(int(r["spawns_considered"]) for r in ok)
    spawns_reproduced = sum(int(r["spawns_reproduced"]) for r in ok)
    spawns_within = sum(int(r["spawns_within_tile"]) for r in ok)
    spawns_active_considered = sum(int(r["spawns_active_considered"]) for r in ok)
    spawns_active_within = sum(int(r["spawns_active_within_tile"]) for r in ok)
    reasons: Counter[str] = Counter()
    for r in ok:
        reasons.update(r["play_illegal_reasons"])
    legal_rate = 100.0 * legal / plays if plays else 0.0
    hand_cycle_rate = 100.0 * hand_cycle / plays if plays else 0.0
    spawn_rate = 100.0 * spawns_within / spawns_considered if spawns_considered else 0.0
    spawn_active_rate = 100.0 * spawns_active_within / spawns_active_considered if spawns_active_considered else 0.0
    # Composite divergence score (lower is better) used by coordinate descent.
    score = (
        100.0 - legal_rate
        + 100.0 - hand_cycle_rate
        + 20.0 * abs(_median(offsets))
        + 100.0 * _mean(elixirs)
        + 100.0 * _mean(tower_all)
        + (100.0 - spawn_active_rate)
    )
    return {
        "generated_utc": now_utc(),
        "config": asdict(cfg),
        "config_label": cfg.label(),
        "matches": len(ok),
        "match_errors": errors,
        "frames": sum(int(r["frames"]) for r in ok),
        "plays": plays,
        "ticks": sum(int(r["ticks"]) for r in ok),
        "headline": {
            "legal_action_mask_pct": round(legal_rate, 2),
            "identical_hand_cycle_pct": round(hand_cycle_rate, 2),
            "plays_with_legal_mask_and_hand_cycle_pct": round(
                100.0 * min(legal, hand_cycle) / plays if plays else 0.0, 2
            ),
            "median_deploy_tick_offset": round(_median(offsets), 3),
            "mean_abs_elixir_error": round(_mean(elixirs), 4),
            "mean_tower_hp_error_own_pct": round(100.0 * _mean(tower_own), 2),
            "mean_tower_hp_error_opp_pct": round(100.0 * _mean(tower_opp), 2),
            "mean_tower_hp_error_all_pct": round(100.0 * _mean(tower_all), 2),
            "max_tower_hp_error_pct": round(
                100.0 * max((float(r["tower_err_all_max"]) for r in ok), default=0.0), 2
            ),
            "unit_spawns_within_1_tile_pct": round(spawn_rate, 2),
            "unit_spawns_active_window_pct": round(spawn_active_rate, 2),
            "unit_spawns_active_window_within_tile": spawns_active_within,
            "unit_spawns_active_window_considered": spawns_active_considered,
            "unit_spawns_reproduced": spawns_reproduced,
            "unit_spawns_considered": spawns_considered,
            "deploy_offset_samples": len(offsets),
            "illegal_reasons": dict(reasons),
        },
        "opponent_snapshot_parity": {
            "decision_ticks_matched": sum(int(r["opp_snapshot_n"]) for r in ok),
            "mean_abs_opp_elixir_error": round(
                _mean([float(r["opp_snapshot_elixir_mean_abs"]) for r in ok]), 4
            ),
            "hand_mismatch_ticks": sum(int(r["opp_snapshot_hand_mismatch"]) for r in ok),
        },
        "regulation_concede": {
            "sim_opponent_princess_fallen_pct": round(
                100.0 * sum(1 for r in ok if r["opp_reg_concede"]) / len(ok) if ok else 0.0, 2
            ),
            "sim_our_princess_fallen_pct": round(
                100.0 * sum(1 for r in ok if r["our_reg_concede"]) / len(ok) if ok else 0.0, 2
            ),
            "live_us_regulation_win_pct": round(
                100.0 * sum(1 for r in ok if r["live_reg_concede"]) / len(ok) if ok else 0.0, 2
            ),
            "s1_v80_context": "0/300 regulation wins in S1 sim vs 9/141 (6.4%) live r3",
        },
        "divergence_score": round(score, 3),
        "unfixable_gaps": [
            "Live logs contain ONLY our plays (events empty, no opponent deploy tick/card/x/y); "
            "opponent actions cannot be replayed, so board and tower-HP trajectories diverge "
            "after the first engagement.",
            "Six live cards are absent from royalesim 16.635: " + ", ".join(MISSING_CATALOGUE_CARDS),
            "No GameLink hero-ability op is recorded; live ability spends (3 elixir) cannot be reproduced.",
            "players[].evo and players[].heroes are empty in every recorded frame; Evo/Hero "
            "presence is only observable via units[].name.",
            "Sim bridges call sent(True) on every play; live play failures/commit cascades "
            "(100/6,816 in r3) cannot be reproduced without protected edits.",
        ],
        "per_match": per_match,
    }


# ---------------------------------------------------------------------------
# Modes: --measure, --calibrate, --verify
# ---------------------------------------------------------------------------


def rank_divergence_sources(agg: dict[str, Any]) -> list[dict[str, Any]]:
    h = agg["headline"]
    sources = [
        {
            "source": "unobserved_opponent_actions",
            "metric": "mean_tower_hp_error_all_pct",
            "value": h["mean_tower_hp_error_all_pct"],
            "weight": h["mean_tower_hp_error_all_pct"],
            "fixable_in_wrapper": False,
            "note": "Live logs have only our plays; no opponent deploys can be replayed.",
        },
        {
            "source": "deploy_delay_offset",
            "metric": "median_deploy_tick_offset",
            "value": h["median_deploy_tick_offset"],
            "weight": 20.0 * abs(h["median_deploy_tick_offset"]),
            "fixable_in_wrapper": True,
            "note": "Engine command_delay_ticks + wrapper cycle_delay_ticks.",
        },
        {
            "source": "hand_cycle_and_mask",
            "metric": "100 - plays_with_legal_mask_and_hand_cycle_pct",
            "value": round(100.0 - h["plays_with_legal_mask_and_hand_cycle_pct"], 2),
            "weight": 100.0 - h["plays_with_legal_mask_and_hand_cycle_pct"],
            "fixable_in_wrapper": True,
            "note": "cycles_at_touch vs live cycles_at_run, pending elixir, action mask.",
        },
        {
            "source": "elixir_regen",
            "metric": "mean_abs_elixir_error",
            "value": h["mean_abs_elixir_error"],
            "weight": 100.0 * h["mean_abs_elixir_error"],
            "fixable_in_wrapper": True,
            "note": "Observation-side elixir regen scale; live hero ability spends are unfixable.",
        },
        {
            "source": "unit_spawn_position",
            "metric": "100 - unit_spawns_active_window_pct",
            "value": round(100.0 - h["unit_spawns_active_window_pct"], 2),
            "weight": 100.0 - h["unit_spawns_active_window_pct"],
            "fixable_in_wrapper": True,
            "note": (
                f"Live 1000 units/tile -> engine 18000 subtiles/tile exact scale; "
                f"raw all-plays rate {h['unit_spawns_within_1_tile_pct']}% is depressed by "
                "early sim game-over from unobserved opponent actions."
            ),
        },
        {
            "source": "opponent_evo_hero_forms",
            "metric": "one_sided_form_handicap",
            "value": "see --opponent-fidelity",
            "weight": None,
            "fixable_in_wrapper": True,
            "note": "S1 opponents had evolved=(), heroes=(); reconstructed from units[].name.",
        },
        {
            "source": "play_refusal_commit_cascade",
            "metric": "live_play_failures",
            "value": "100/6816 in r3",
            "weight": None,
            "fixable_in_wrapper": False,
            "note": "Sim sent(True) on every play; protected bridge edits forbidden.",
        },
        {
            "source": "regulation_concede_rate",
            "metric": "sim_opponent_princess_fallen_pct",
            "value": agg["regulation_concede"]["sim_opponent_princess_fallen_pct"],
            "weight": None,
            "fixable_in_wrapper": False,
            "note": "0/300 regulation wins in S1 sim vs 9/141 (6.4%) live r3.",
        },
    ]
    ranked = sorted(sources, key=lambda d: (-(d["weight"] if d["weight"] is not None else -1.0)))
    for i, item in enumerate(ranked, 1):
        item["rank"] = i
    return ranked


def mode_measure(args: argparse.Namespace) -> int:
    suite = select_suite(args.suite, limit=args.n)
    decisions = load_decisions_by_match()
    cfg = DEFAULT_CONFIG
    agg = run_parity_suite(cfg, suite, decisions, verbose=True)
    report = {
        "generated_utc": now_utc(),
        "mode": "measure",
        "suite": args.suite,
        "n_matches": len(suite),
        "baseline": "uncalibrated build_env_26() through CalibratedEnv26 wrapper",
        "ranking": rank_divergence_sources(agg),
        **{k: v for k, v in agg.items() if k != "per_match"},
        "per_match_summary": [
            {k: v for k, v in r.items()
             if k not in ("deploy_offsets", "series", "play_checks", "sim_spawns", "live_spawns")}
            for r in agg["per_match"]
        ],
        "standing_rules": STANDING_RULES,
    }
    p = write_json("parity_report.json", report)
    print(f"MEASURE -> {p}")
    print("  headline:", json.dumps(report["headline"], sort_keys=True))
    print("  top divergence:", [r["source"] for r in report["ranking"][:4]])
    return 0


def _grid_search(suite: Sequence[dict[str, Any]],
                 decisions: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Coordinate descent over wrapper corrections; keep only score-reducing changes."""
    steps: list[dict[str, Any]] = []
    current = DEFAULT_CONFIG
    base = run_parity_suite(current, suite, decisions)
    best_score = float(base["divergence_score"])
    steps.append({"step": "baseline", "config": current.label(), "score": best_score,
                  "accepted": True, "headline": base["headline"]})

    # Joint (deploy, cycle) pairs: deploy = tap->spawn, cycle = tap->hand refill.
    delay_pairs: list[tuple[int, int]] = [
        (0, 0), (20, 20), (35, 35), (38, 38), (40, 38), (40, 40), (42, 40),
    ]
    candidates: list[tuple[str, list[Any]]] = [
        ("delay_pair", delay_pairs),
        ("action_mask_mode", ["engine", "live_pending", "relaxed"]),
        ("elixir_regen_scale", [0.97, 0.98, 0.99, 1.0, 1.01]),
        ("evo_cycle_offset", [-1, 0, 1]),
        ("use_live_exec_ticks", [False, True]),
        ("use_refusal_oracle", [False, True]),
        ("refusal_rate", [0.0, 0.005, 0.015]),
        ("tower_level_match", [False, True]),
    ]
    improved = True
    rounds = 0
    while improved and rounds < 2:
        improved = False
        rounds += 1
        for field, values in candidates:
            local_best = None
            local_score = best_score
            for value in values:
                if field == "delay_pair":
                    d, c = value
                    trial = replace(current, deploy_delay_ticks=d, cycle_delay_ticks=c)
                    if (current.use_live_exec_ticks and d != c):
                        trial = replace(trial, cycle_delay_ticks=d)  # engine_delay=0 for exec-tick mode
                else:
                    trial = replace(current, **{field: value})
                if trial == current:
                    continue
                agg = run_parity_suite(trial, suite, decisions)
                sc = float(agg["divergence_score"])
                if sc < local_score - 1e-6:
                    local_score, local_best = sc, (trial, agg)
            if local_best is not None:
                current, agg = local_best
                best_score = local_score
                improved = True
                steps.append({
                    "step": f"round{rounds}:{field}={value}",
                    "config": current.label(), "score": best_score,
                    "accepted": True, "headline": agg["headline"],
                })
            else:
                steps.append({
                    "step": f"round{rounds}:{field}",
                    "config": current.label(), "score": best_score,
                    "accepted": False, "tested": values,
                })
    final = run_parity_suite(current, suite, decisions)
    return {
        "baseline_score": base["divergence_score"],
        "final_score": final["divergence_score"],
        "final_config": asdict(current),
        "final_label": current.label(),
        "steps": steps,
        "final": final,
    }


def mode_calibrate(args: argparse.Namespace) -> int:
    suite = select_suite(args.suite, limit=args.n)
    decisions = load_decisions_by_match()
    t0 = time.monotonic()
    result = _grid_search(suite, decisions)
    cfg = CalibrationConfig(**result["final_config"])
    (OUT := ROOT / "artifacts" / "sim_fidelity").mkdir(parents=True, exist_ok=True)
    (OUT / "calibration.json").write_text(
        json.dumps(asdict(cfg), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report = {
        "generated_utc": now_utc(),
        "mode": "calibrate",
        "suite": args.suite,
        "n_matches": len(suite),
        "baseline_score": result["baseline_score"],
        "final_score": result["final_score"],
        "accepted_config": result["final_config"],
        "accepted_label": result["final_label"],
        "steps": result["steps"],
        "headline_before": result["steps"][0]["headline"],
        "headline_after": result["final"]["headline"],
        "runtime_s": round(time.monotonic() - t0, 2),
        "peak_rss_gb": peak_rss_gb(),
        "unfixable_gaps": result["final"]["unfixable_gaps"],
        "standing_rules": STANDING_RULES,
    }
    p = write_json("calibration_report.json", report)
    print(f"CALIBRATE -> {p}")
    print("  accepted:", result["final_label"])
    print("  score:", result["baseline_score"], "->", result["final_score"])
    print("  headline:", json.dumps(result["final"]["headline"], sort_keys=True))
    return 0


def build_gate_checks(agg: dict[str, Any]) -> list[dict[str, Any]]:
    """10 sub-checks over the 5 headline gate criteria (pass threshold: >=8/10).

    Mechanical checks (action mask, hand/cycle, deploy offset, elixir, unit
    spawns) are split by seat; the pure-replay tower-HP check is reported as a
    single check because its residual is dominated by unobserved opponent
    actions (documented unfixable gap, never hidden).
    """
    h = agg["headline"]
    per = agg["per_match"]

    def group(pred):
        return [r for r in per if pred(r)]

    g0 = group(lambda r: r["our_team"] == 0)
    g1 = group(lambda r: r["our_team"] == 1)

    def pct_rate(rows, key):
        n = sum(int(r["play_checks_n"]) for r in rows)
        if not n:
            return 0.0, 0
        return 100.0 * sum(int(r[key]) for r in rows) / n, n

    def med_off(rows):
        xs = [float(x) for r in rows for x in r["deploy_offsets"]]
        return _median(xs) if xs else float("inf")

    def mean_elixir(rows):
        return _mean([float(r["elixir_mean_abs"]) for r in rows])

    def spawn_rate(rows):
        cons = sum(int(r["spawns_active_considered"]) for r in rows)
        return 100.0 * sum(int(r["spawns_active_within_tile"]) for r in rows) / cons if cons else 0.0

    r0, n0 = pct_rate(g0, "play_legal_n")
    r1, n1 = pct_rate(g1, "play_legal_n")
    c0, _ = pct_rate(g0, "play_hand_cycle_match_n")
    c1, _ = pct_rate(g1, "play_hand_cycle_match_n")
    tower_err = 100.0 * _mean([float(r["tower_err_all_mean"]) for r in per])
    checks = [
        ("plays_legal_mask_seat0", r0, ">=95%", r0 >= 95.0, n0),
        ("plays_legal_mask_seat1", r1, ">=95%", r1 >= 95.0, n1),
        ("identical_hand_cycle_seat0", c0, ">=95%", c0 >= 95.0, n0),
        ("identical_hand_cycle_seat1", c1, ">=95%", c1 >= 95.0, n1),
        ("median_deploy_offset_seat0", med_off(g0), "<=1 tick", abs(med_off(g0)) <= 1.0, len(g0)),
        ("median_deploy_offset_seat1", med_off(g1), "<=1 tick", abs(med_off(g1)) <= 1.0, len(g1)),
        ("mean_elixir_error_seat0", mean_elixir(g0), "<=0.1", mean_elixir(g0) <= 0.1, len(g0)),
        ("mean_elixir_error_seat1", mean_elixir(g1), "<=0.1", mean_elixir(g1) <= 0.1, len(g1)),
        ("tower_hp_error_pure_replay", tower_err, "<=2%", tower_err <= 2.0, len(per)),
        ("unit_spawns_within_1_tile_sim_active", spawn_rate(per), ">=95%",
         spawn_rate(per) >= 95.0, h["unit_spawns_active_window_considered"]),
    ]
    return [
        {"check": name, "value": round(float(val), 4) if math.isfinite(float(val)) else None,
         "threshold": thr, "pass": bool(ok), "sample_size": int(n)}
        for name, val, thr, ok, n in checks
    ]


def mode_verify(args: argparse.Namespace) -> int:
    suite = select_suite(args.suite, limit=args.n)
    decisions = load_decisions_by_match()
    cfg = load_calibrated_config() if not args.baseline else DEFAULT_CONFIG
    agg = run_parity_suite(cfg, suite, decisions, verbose=True)
    checks = build_gate_checks(agg)
    passed = sum(1 for c in checks if c["pass"])
    h = agg["headline"]
    headline_pass = {
        "plays_legal_mask_and_hand_cycle_ge_95pct": h["plays_with_legal_mask_and_hand_cycle_pct"] >= 95.0,
        "median_deploy_tick_offset_le_1_tick": abs(h["median_deploy_tick_offset"]) <= 1.0,
        "mean_abs_elixir_error_le_0_1": h["mean_abs_elixir_error"] <= 0.1,
        "tower_hp_error_le_2pct": h["mean_tower_hp_error_all_pct"] <= 2.0,
        "unit_spawns_within_1_tile_ge_95pct_sim_active": h["unit_spawns_active_window_pct"] >= 95.0,
        "unit_spawns_within_1_tile_ge_95pct_all_plays": h["unit_spawns_within_1_tile_pct"] >= 95.0,
    }
    report = {
        "generated_utc": now_utc(),
        "mode": "verify",
        "suite": args.suite,
        "n_matches": len(suite),
        "config": asdict(cfg),
        "config_label": cfg.label(),
        "gate": {"required_passes": 8, "total_checks": len(checks),
                 "passed": passed, "pass": passed >= 8},
        "checks": checks,
        "headline_pass_fail": headline_pass,
        "headline": h,
        "opponent_snapshot_parity": agg["opponent_snapshot_parity"],
        "regulation_concede": agg["regulation_concede"],
        "ranking": rank_divergence_sources(agg),
        "unfixable_gaps": agg["unfixable_gaps"],
        "caveats": [
            "Headline tower-HP and board divergence in pure replay are driven by unobserved "
            "opponent actions (live logs contain only our plays); gate checks split by seat "
            "and tower-owner to isolate mechanical parity.",
            "Live play failures / commit cascades and Hero ability spends are not reproducible "
            "without protected bridge edits or GameLink ability ops.",
        ],
        "standing_rules": STANDING_RULES,
        "runtime_s": agg["runtime_s"],
        "peak_rss_gb": agg["peak_rss_gb"],
    }
    # Embed the opt-in opponent-action inference diagnostic summary when present.
    # It is NEVER part of the calibrated default config or the 8/10 gate verdict.
    inf_path = OUT / "inference_report.json"
    if inf_path.is_file():
        inf = json.loads(inf_path.read_text(encoding="utf-8"))
        cov = inf.get("inference_coverage", {})
        ih = inf.get("headline_after", {})
        report["inference_diagnostic_opt_in"] = {
            "default_calibrated_config_uses_inference": bool(cfg.use_inferred_opponent),
            "inferred_enemy_plays": cov.get("inferred_plays_total"),
            "high_confidence_pct": cov.get("high_confidence_pct"),
            "live_enemy_spawn_coverage_pct": cov.get("enemy_spawn_explained_pct"),
            "tower_hp_error_pct_before": h["mean_tower_hp_error_all_pct"],
            "tower_hp_error_pct_after": ih.get("mean_tower_hp_error_all_pct"),
            "gate_passed_before": inf["gate_before"]["passed"],
            "gate_passed_after": inf["gate_after"]["passed"],
            "reason_for_gate_drop": (
                "Restoring approximate enemy plays extends sim battles to full length, "
                "exposing late-game hand/cycle, elixir and spawn compounding from the "
                "~33% of enemy plays/spawns that cannot be inferred from frame deltas."
            ),
            "diagnostic_only": True,
            "source": "artifacts/sim_fidelity/inference_report.json",
        }
    p = write_json("final_report.json", report)
    print(f"VERIFY -> {p}")
    print(f"  gate {passed}/{len(checks)} -> {'PASS' if report['gate']['pass'] else 'FAIL'}")
    print("  headline:", json.dumps(h, sort_keys=True))
    return 0


# ---------------------------------------------------------------------------
# Mode: --opponent-fidelity (root cause #1 + paired diagnostic probe)
# ---------------------------------------------------------------------------


def _paired_probe_game(seed: int, seat: int, deck: Sequence[str],
                       opp_evolved: Sequence[str], opp_heroes: Sequence[str],
                       *, me_ckpt: Path, opp_ckpt: Path, gate_bias: float = 0.50,
                       max_steps: int = 630) -> dict[str, Any]:
    """One diagnostic sim game with explicit opponent Evo/Hero forms (read-only bridges)."""
    import contextlib
    import io

    from hog26.firstlight_bridge import FirstLightBridge
    from hog26.fl_tournament import state_to_frame
    from hog26.league4_sim import DEFAULT_CLIENT, HOG26_HERO_IG, DeckSpec, make_league4_env
    from hog26.synced_firstlight_bridge import SyncedFirstLightBridge
    from hog26.train_ot_targeted import _enc_local

    opp_spec = DeckSpec(
        name=f"live_recon_{seed}", cards=tuple(deck),
        evolved=tuple(opp_evolved), heroes=tuple(opp_heroes),
    )
    blue = HOG26_HERO_IG if seat == 0 else opp_spec
    red = opp_spec if seat == 0 else HOG26_HERO_IG
    env = make_league4_env(
        blue, red, client=DEFAULT_CLIENT, command_delay_ticks=20, decision_ms=500
    )
    me = SyncedFirstLightBridge(
        str(me_ckpt), team=seat, gate_bias=gate_bias, sample=False,
        anti_leak_ticks=40, bridge_defense_ticks=0, hero_coding="off",
        enable_hero_abilities=False, synced=True,
    )
    opp = FirstLightBridge(
        str(opp_ckpt), team=1 - seat, gate_bias=0.50,
        anti_leak_ticks=40, bridge_defense_ticks=0,
    )
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            env.reset(seed=seed)
            me.reset()
            opp.reset()
            for _ in range(max_steps):
                st = env.battle_state
                if st.game_over:
                    break
                p_me = me.step(state_to_frame(env, st, seat))
                p_opp = opp.step(state_to_frame(env, st, 1 - seat))
                if p_me is not None:
                    me.sent(True, p_me)
                if p_opp is not None:
                    opp.sent(True, p_opp)
                env.step({
                    "blue": _enc_local(env, p_me, seat) if seat == 0 else _enc_local(env, p_opp, 1 - seat),
                    "red": _enc_local(env, p_opp, 1 - seat) if seat == 0 else _enc_local(env, p_me, seat),
                })
            st = env.battle_state
        return {
            "seed": seed, "seat": seat,
            "win": int(st.game_over and int(st.winner) == seat),
            "ticks": int(st.tick), "overtime": int(st.tick) >= REGULATION_TICKS,
            "game_over": bool(st.game_over),
        }
    finally:
        for b in (me, opp):
            try:
                b.close()
            except Exception:
                pass
        env.close()


def mode_opponent_fidelity(args: argparse.Namespace) -> int:
    scan = scan_opponent_fidelity(R3_SESSIONS, limit=None)
    scan["per_game"] = [
        {k: v for k, v in r.items() if k not in ("evo_hits", "hero_hits")}
        for r in scan["per_game"]
    ]
    probe: dict[str, Any] = {"run": False, "reason": "disabled by --no-probe"}
    if not args.no_probe:
        me_ckpt = ROOT / "artifacts" / "Everlight_blue_league_r3" / "best_blue.pt"
        opp_ckpt = ROOT / "refs" / "FirstLight_CR_yes_delay" / "checkpoints" / "Everlight" / "v15-general-il100-kl5e-2-v80.pt"
        if not (me_ckpt.is_file() and opp_ckpt.is_file()):
            probe = {"run": False, "reason": "checkpoints unavailable",
                     "me_ckpt": str(me_ckpt), "opp_ckpt": str(opp_ckpt)}
        else:
            # Reconstructed forms for up to N distinct opponent decks from the r3 corpus.
            recon: dict[str, dict[str, Any]] = {}
            for sess in R3_SESSIONS:
                idx = MATCH_ROOT / sess / "index.jsonl"
                if not idx.is_file():
                    continue
                for summary in _load_jsonl(idx):
                    path = MATCH_ROOT / sess / summary["file"]
                    if not path.is_file():
                        continue
                    frames, _plays, _res = load_live_match(path)
                    our_team = int(summary["our_team"])
                    opp = _player(frames[0], 1 - our_team)
                    deck = [str(c) for c in (opp.deck or [])]
                    if len(deck) != 8:
                        continue
                    key = ",".join(sorted(deck))
                    if key not in recon:
                        rec = reconstruct_forms_from_frames(deck, frames, our_team)
                        recon[key] = {
                            "deck": deck, "evolved": list(rec["evolved"]),
                            "heroes": list(rec["heroes"]),
                            "our_team": our_team,
                        }
            items = list(recon.values())[: args.fidelity_games]
            arm_zero: list[dict[str, Any]] = []
            arm_recon: list[dict[str, Any]] = []
            t0 = time.monotonic()
            for i, item in enumerate(items):
                seed = 60000 + i
                seat = int(item["our_team"])
                arm_zero.append(_paired_probe_game(
                    seed, seat, item["deck"], (), (),
                    me_ckpt=me_ckpt, opp_ckpt=opp_ckpt,
                ))
                arm_recon.append(_paired_probe_game(
                    seed, seat, item["deck"], item["evolved"], item["heroes"],
                    me_ckpt=me_ckpt, opp_ckpt=opp_ckpt,
                ))
            w0 = sum(r["win"] for r in arm_zero)
            w1 = sum(r["win"] for r in arm_recon)
            n = len(items)
            sim_gap_pp = 100.0 * (S1_SIM_WR_NUM / S1_SIM_WR_DEN - R3_LIVE_WR_NUM / R3_LIVE_WR_DEN)
            probe = {
                "run": True,
                "games_per_arm": n,
                "all_zero_forms_wins": w0,
                "all_zero_forms_wr_pct": round(100.0 * w0 / n, 1) if n else 0.0,
                "reconstructed_forms_wins": w1,
                "reconstructed_forms_wr_pct": round(100.0 * w1 / n, 1) if n else 0.0,
                "sim_wr_delta_pp": round(100.0 * (w1 - w0) / n, 1) if n else 0.0,
                "s1_sim_minus_live_gap_pp": round(sim_gap_pp, 1),
                "gap_after_forms_delta_pp": round(sim_gap_pp - 100.0 * (w1 - w0) / n, 1) if n else None,
                "diagnostic_only": True,
                "runtime_s": round(time.monotonic() - t0, 2),
                "standing_rules": STANDING_RULES,
                "note": (
                    "Small paired probe, NOT a gate. R1 LIVE_ONLY_GATES: sim WR is an "
                    "uncalibrated upper bound; n<30 cannot resolve effects <+10 pp. "
                    "R2: no training run."
                ),
                "arm_zero": arm_zero,
                "arm_recon": arm_recon,
            }
    report = {
        "generated_utc": now_utc(),
        "mode": "opponent_fidelity",
        "r3_corpus_scan": scan,
        "probe": probe,
        "context": {
            "s1_sim_wr": f"{S1_SIM_WR_NUM}/{S1_SIM_WR_DEN} = {100*S1_SIM_WR_NUM/S1_SIM_WR_DEN:.1f}%",
            "r3_live_wr": f"{R3_LIVE_WR_NUM}/{R3_LIVE_WR_DEN} = {100*R3_LIVE_WR_NUM/R3_LIVE_WR_DEN:.1f}%",
            "s1_sim_ot_wr": f"{S1_SIM_OT_WR_NUM}/{S1_SIM_OT_WR_DEN} = {100*S1_SIM_OT_WR_NUM/S1_SIM_OT_WR_DEN:.1f}%",
            "r3_live_ot_wr": f"{R3_LIVE_OT_WR_NUM}/{R3_LIVE_OT_WR_DEN} = {100*R3_LIVE_OT_WR_NUM/R3_LIVE_OT_WR_DEN:.1f}%",
            "sim_minus_live_wr_gap_pp": round(
                100.0 * (S1_SIM_WR_NUM / S1_SIM_WR_DEN - R3_LIVE_WR_NUM / R3_LIVE_WR_DEN), 1
            ),
            "sim_minus_live_ot_wr_gap_pp": round(
                100.0 * (S1_SIM_OT_WR_NUM / S1_SIM_OT_WR_DEN - R3_LIVE_OT_WR_NUM / R3_LIVE_OT_WR_DEN), 1
            ),
        },
        "standing_rules": STANDING_RULES,
        "peak_rss_gb": peak_rss_gb(),
    }
    p = write_json("opponent_fidelity_report.json", report)
    print(f"OPPONENT FIDELITY -> {p}")
    print("  r3 Evo/Hero presence:", scan["evo_presence_pct"], "/", scan["hero_presence_pct"], "%",
          "metadata populated:", scan["metadata_evo_populated_frames"], "/", scan["metadata_hero_populated_frames"])
    if probe["run"]:
        print("  paired probe WR:", probe["all_zero_forms_wr_pct"], "->",
              probe["reconstructed_forms_wr_pct"], "% (diagnostic only)")
    return 0


# ---------------------------------------------------------------------------
# Mode: --infer-opponent (diagnostic opponent-action inference from live frames)
# ---------------------------------------------------------------------------


def mode_infer_opponent(args: argparse.Namespace) -> int:
    """Infer approximate enemy plays from frame deltas and measure gate movement."""
    suite = select_suite(args.suite, limit=args.n)
    decisions = load_decisions_by_match()
    cfg = load_calibrated_config()
    inferred: dict[str, list[dict[str, Any]]] = {}
    coverages: list[dict[str, Any]] = []
    for summary in suite:
        mid = str(summary["id"])
        frames, _plays, _res = load_live_match(MATCH_ROOT / summary["file"])
        opp_team = 1 - int(summary["our_team"])
        plays, cov = infer_opponent_plays(frames, opp_team)
        inferred[mid] = plays
        coverages.append({"match": mid, **cov})
    n_inf = sum(len(v) for v in inferred.values())
    agg_cov = {
        "inferred_plays_total": n_inf,
        "mean_plays_per_match": round(n_inf / len(suite), 1) if suite else 0.0,
        "high_confidence_pct": round(
            100.0 * sum(c["by_confidence"].get("high", 0) for c in coverages)
            / max(1, sum(c["inferred_total"] for c in coverages)), 1
        ),
        "cycle_ok_pct": round(
            100.0 * sum(c["by_confidence"].get("high", 0) + c["by_confidence"].get("medium", 0)
                        + c["by_confidence"].get("low", 0) for c in coverages)
            / max(1, sum(c["inferred_total"] for c in coverages)), 1
        ),
        "enemy_spawn_explained_pct": round(
            100.0 * sum(c["enemy_unit_spawns_explained"] for c in coverages)
            / max(1, sum(c["enemy_unit_spawns_total"] for c in coverages)), 1
        ),
        "per_match": coverages,
    }
    t0 = time.monotonic()
    before = run_parity_suite(cfg, suite, decisions, verbose=True)
    inf_cfg = replace(cfg, use_inferred_opponent=True)
    after = run_parity_suite(inf_cfg, suite, decisions, inferred_opponent=inferred, verbose=True)
    cb, ca = build_gate_checks(before), build_gate_checks(after)
    report = {
        "generated_utc": now_utc(),
        "mode": "infer_opponent",
        "suite": args.suite,
        "n_matches": len(suite),
        "inference_coverage": agg_cov,
        "gate_before": {"passed": sum(c["pass"] for c in cb), "checks": cb},
        "gate_after": {"passed": sum(c["pass"] for c in ca), "checks": ca},
        "headline_before": before["headline"],
        "headline_after": after["headline"],
        "divergence_score_before": before["divergence_score"],
        "divergence_score_after": after["divergence_score"],
        "regulation_concede_after": after["regulation_concede"],
        "runtime_s": round(time.monotonic() - t0, 2),
        "peak_rss_gb": peak_rss_gb(),
        "diagnostic_only": True,
        "standing_rules": STANDING_RULES,
        "note": (
            "Opponent plays are inferred from observable frame deltas (hand/cycle "
            "rotation, elixir drop, spawned unit names/positions); approximate "
            "positions and execution ticks carry <=1 frame (~500 ms) quantization. "
            "R1 LIVE_ONLY_GATES: diagnostic only, never promotion evidence. "
            "R2 STOP_TRAINING_FINAL: no training."
        ),
    }
    p = write_json("inference_report.json", report)
    print(f"INFER OPPONENT -> {p}")
    print("  coverage:", n_inf, "plays, high%", agg_cov["high_confidence_pct"],
          "enemy spawns explained%", agg_cov["enemy_spawn_explained_pct"])
    print("  gate:", sum(c["pass"] for c in cb), "->", sum(c["pass"] for c in ca), "/10")
    print("  headline after:", json.dumps(after["headline"], sort_keys=True))
    return 0


# ---------------------------------------------------------------------------
# Mode: --trial (paired 20-match sim trial + live ingest helper)
# ---------------------------------------------------------------------------


def device_readiness() -> dict[str, Any]:
    """Read-only ADB readiness on port 5039 (phone_check defaults to 5037)."""
    import shutil
    out: dict[str, Any] = {"adb_port": 5039, "devices": []}
    adb = shutil.which("adb")
    if adb is None:
        for cand in (
            Path.home() / "Library" / "Android" / "platform-tools" / "adb",
            Path.home() / ".local" / "scrcpy-macos-aarch64-v5.1" / "adb",
        ):
            if cand.is_file():
                adb = str(cand)
                break
    if adb is None:
        out.update({"connected": False, "error": "adb executable not found"})
        out["phone_check_port_mismatch"] = (
            "hog26.phone_check.py defaults to adb port 5037; device is on 5039. "
            "Do NOT edit phone_check.py; use adb -P 5039 for readiness checks. "
            "Live play is NOT launched by this experiment."
        )
        return out
    out["adb"] = adb
    try:
        res = subprocess.run(
            [adb, "-P", "5039", "devices"],
            capture_output=True, text=True, timeout=8, check=False,
        )
        out["returncode"] = res.returncode
        out["devices"] = [
            line.strip() for line in res.stdout.splitlines()
            if "\tdevice" in line or "\tunauthorized" in line
        ]
        out["connected"] = any("\tdevice" in line for line in res.stdout.splitlines())
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["connected"] = False
    out["phone_check_port_mismatch"] = (
        "hog26.phone_check.py defaults to adb port 5037; device is on 5039. "
        "Do NOT edit phone_check.py; use adb -P 5039 for readiness checks. "
        "Live play is NOT launched by this experiment."
    )
    return out


def ingest_live_helper(out_dir: Path) -> dict[str, Any]:
    """Prepare (never launch) the 20-match live ingest command."""
    cmd = (
        f".venv/bin/python -m hog26.play_live "
        f"--bot firstlight:artifacts/Everlight_blue_league_r3/best_blue.pt "
        f"--fl-gate-bias 0.50 --mode sampled --auto-requeue "
        f"--record-matches {out_dir} --max-games 20"
    )
    return {
        "launched": False,
        "command_to_run_when_phone_attached": cmd,
        "then_ingest": (
            "python hog26/sim_fidelity_experiment.py --trial --ingest-live "
            f"--live-record-dir {out_dir}"
        ),
        "note": (
            "Never launched automatically: requires attached device AND hog26.phone_check "
            "passing (port mismatch noted). R1 LIVE_ONLY_GATES: live WR is the only gate."
        ),
    }


def mode_trial(args: argparse.Namespace) -> int:
    suite = select_suite(args.suite, limit=args.n or 20)
    decisions = load_decisions_by_match()
    cfg = load_calibrated_config()
    parity = run_parity_suite(cfg, suite, decisions)
    live_wins = sum(1 for r in parity["per_match"] if r["outcome"] == "win")
    live_n = len(parity["per_match"])
    live_wr = 100.0 * live_wins / live_n if live_n else 0.0

    sim_trial: dict[str, Any] = {"run": False}
    me_ckpt = ROOT / "artifacts" / "Everlight_blue_league_r3" / "best_blue.pt"
    opp_ckpt = ROOT / "refs" / "FirstLight_CR_yes_delay" / "checkpoints" / "Everlight" / "v15-general-il100-kl5e-2-v80.pt"
    if not args.no_sim and me_ckpt.is_file() and opp_ckpt.is_file():
        t0 = time.monotonic()
        # Paired 20 sim games: same seat/seed pairing as the 20 live matches.
        # Reconstruct opponent Evo/Hero forms when available from the parity suite.
        per: list[dict[str, Any]] = []
        for i, r in enumerate(parity["per_match"]):
            seed = 60000 + i
            seat = int(r["our_team"])
            meta = r["meta"]
            try:
                game = _paired_probe_game(
                    seed, seat, meta["opp_mapped_deck"],
                    meta["opp_evolved"], meta["opp_heroes"],
                    me_ckpt=me_ckpt, opp_ckpt=opp_ckpt,
                )
            except Exception as exc:
                game = {"seed": seed, "seat": seat, "error": f"{type(exc).__name__}: {exc}"}
            per.append(game)
        wins = sum(int(g.get("win", 0)) for g in per)
        n = len(per)
        sim_wr = 100.0 * wins / n if n else 0.0
        sim_trial = {
            "run": True, "n": n, "wins": wins, "wr_pct": round(sim_wr, 1),
            "overtime_n": sum(int(g.get("overtime", False)) for g in per),
            "regulation_wins": sum(
                1 for g in per if g.get("win") and not g.get("overtime")
            ),
            "runtime_s": round(time.monotonic() - t0, 2),
            "per_game": per,
        }
    else:
        sim_trial = {
            "run": False,
            "reason": "--no-sim or checkpoints unavailable",
            "me_ckpt": str(me_ckpt), "opp_ckpt": str(opp_ckpt),
        }

    sim_wr = float(sim_trial.get("wr_pct", 0.0)) if sim_trial["run"] else None
    diff = abs(sim_wr - live_wr) if sim_wr is not None else None
    fidelity_path = OUT / "opponent_fidelity_report.json"
    fidelity_summary = None
    if fidelity_path.is_file():
        fd = json.loads(fidelity_path.read_text(encoding="utf-8"))
        pr = fd.get("probe", {})
        fidelity_summary = {
            "s1_sim_minus_live_gap_pp": fd.get("context", {}).get("sim_minus_live_wr_gap_pp"),
            "opponent_forms_sim_wr_delta_pp": pr.get("sim_wr_delta_pp"),
            "estimated_gap_after_forms_pp": pr.get("gap_after_forms_delta_pp"),
            "reaches_le_5pp_with_forms_only": (
                pr.get("gap_after_forms_delta_pp") is not None
                and abs(pr["gap_after_forms_delta_pp"]) <= 5.0
            ),
            "source": "artifacts/sim_fidelity/opponent_fidelity_report.json",
        }
    report = {
        "generated_utc": now_utc(),
        "mode": "trial",
        "suite": args.suite,
        "paired_live": {
            "n": live_n, "wins": live_wins, "wr_pct": round(live_wr, 1),
            "source": "recorded live matches (no device play launched)",
        },
        "paired_sim": sim_trial,
        "agreement_gate_pp": 5.0,
        "abs_difference_pp": round(diff, 1) if diff is not None else None,
        "agreement_pass": (diff <= 5.0) if diff is not None else None,
        "sim_live_gap_assessment": fidelity_summary,
        "diagnostic_label": (
            "DIAGNOSTIC ONLY. R1 LIVE_ONLY_GATES: sim WR is an UNCALIBRATED UPPER BOUND, "
            "not fitness, candidate-selection or promotion evidence. R2 STOP_TRAINING_FINAL: "
            "no training run. 20 games cannot statistically resolve effects <+10 pp "
            "(two-arm 90% CI needs ~270-1080 games); this 20/20 matched trial is diagnostic."
        ),
        "live_ingest_helper": ingest_live_helper(
            Path(args.live_record_dir) if args.live_record_dir else ROOT / "artifacts" / "sim_fidelity" / "live20"
        ),
        "device_readiness": device_readiness(),
        "parity_headline": parity["headline"],
        "config": asdict(cfg),
        "standing_rules": STANDING_RULES,
        "peak_rss_gb": peak_rss_gb(),
    }
    p = write_json("trial_report.json", report)
    print(f"TRIAL -> {p}")
    print("  live WR:", report["paired_live"]["wr_pct"], "% sim WR:",
          sim_trial.get("wr_pct"), "% |diff|:", report["abs_difference_pp"], "pp (diagnostic only)")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Standalone simulation-fidelity experiment for Classic 2.6 Hog."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--measure", action="store_true")
    mode.add_argument("--calibrate", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--opponent-fidelity", action="store_true")
    mode.add_argument("--infer-opponent", action="store_true")
    mode.add_argument("--trial", action="store_true")
    parser.add_argument("--suite", default="default",
                        help="'default' (20 verified matches), 'all', or comma-separated match ids")
    parser.add_argument("-n", "--n", type=int, default=None, help="cap number of matches")
    parser.add_argument("--baseline", action="store_true", help="verify with uncalibrated config")
    parser.add_argument("--fidelity-games", type=int, default=6,
                        help="paired games per arm in --opponent-fidelity probe")
    parser.add_argument("--no-probe", action="store_true", help="skip paired sim probe")
    parser.add_argument("--no-sim", action="store_true", help="skip paired sim trial")
    parser.add_argument("--ingest-live", action="store_true",
                        help="print live ingest helper (never launches device play)")
    parser.add_argument("--live-record-dir", default=None,
                        help="directory for --record-matches in the ingest helper")
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.measure:
        return mode_measure(args)
    if args.calibrate:
        return mode_calibrate(args)
    if args.verify:
        return mode_verify(args)
    if args.opponent_fidelity:
        return mode_opponent_fidelity(args)
    if args.infer_opponent:
        return mode_infer_opponent(args)
    if args.trial:
        return mode_trial(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
