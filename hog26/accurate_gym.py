"""Opt-in accurate-gym add-on for the fixed 2.6 Hog simulator.

This file is ADD-ONLY. The original default simulator (``hog26.env26.build_env_26``
and ``hog26.league4_sim.make_league4_env``) is never edited and stays the default
for every existing training/eval entry point. Nothing here trains, plays live,
touches ``gate.json`` or claims promotion; outputs go only to
``artifacts/accurate_gym/``.

Calibration source: ``artifacts/sim_fidelity/calibration.json`` (20 recorded
matches, 9/10 parity checks on 10 held-out matches). Opponent source:
``artifacts/live_pool_v2/pool_v2.json`` (300 specs, seeds 60000..60299, real
observed opponent Evo/Hero forms).

CALIBRATED BEHAVIORS WIRED AT ENV LEVEL (present in rollouts built here)
-----------------------------------------------------------------------
* ``deploy_delay_ticks=40`` -> ``ClashParallelEnv(command_delay_ticks=40)``
  (the engine's native tap -> execution delay; original default is 20).
  Verified in ``--check`` by observing the queued deploy execute exactly 40
  ticks after submission.
* ``tower_level_match=true`` -> ``DefaultStateMutator(tower_levels=[16, 16])``.
  Level 16 is the tower level measured in 20/20 parity setups in
  ``artifacts/sim_fidelity/parity_report.json`` (max tower HP 7728/4858/4858).
* ``deck_order_match=true`` -> ``DefaultStateMutator(shuffle=ShuffleMode.NONE)``,
  i.e. the deterministic deck/deal order used by the calibration.
* ``client="16.635"`` via ``RustEngine(calibration_overrides=client_overrides(client))``,
  unchanged from the original simulator.
* Independent per-seat Evo/Hero forms via ``league4_sim.build_seat_forms``
  from the blue ``DeckSpec`` and the pool spec's ``evolved``/``heroes``, with
  ``TileActionParser(ability_buttons=True)`` whenever a seat has a Hero.
  Engine ``evo_cycle`` already gates Evo charge cycles; no engine patching.

CALIBRATED BEHAVIORS NOT WIRED AT ENV LEVEL (NOT part of training rollouts)
--------------------------------------------------------------------------
These require the ``CalibratedEnv26`` replay wrapper in
``hog26/sim_fidelity_experiment.py``, which needs recorded live plays/frames;
a ``ClashParallelEnv`` rollout has neither. They are deliberately NOT faked or
silently dropped -- ``env.accurate_gym_info["wrapper_only_calibration"]`` lists
every active one:

* ``cycle_delay_ticks=38``: separate tap -> hand/cycle refill delay. In the
  replay wrapper, engine delay is ``max(0, 40 - 38) = 2`` and a shadow queue
  holds plays for 38 ticks. Here the native engine delay is 40 with its
  ``cycles_at_touch`` behaviour (card cycles at tap, unit spawns at +40), so
  hand/cycle timing is NOT the calibrated ``cycles_at_run`` timing.
* ``action_mask_mode="relaxed"``: replay wrapper relaxes ``TOO_EARLY``,
  ``CARD_PENDING`` and ``NOT_ENOUGH_ELIXIR``; rollouts still use the stock
  ``TileActionParser.action_mask``.
* ``elixir_regen_scale=0.99``: observation-side regen projection in the replay
  wrapper. The engine's measured ``match.MANA_REGEN_MS_1X=28000`` ledger is
  NOT overridden (that would falsify the measured client calibration).
* ``use_live_exec_ticks=true``: schedules recorded live play ticks; replay-only.
* ``evo_cycle_offset=0``, ``refusal_rate=0.0``, ``use_refusal_oracle=false``,
  ``opp_evolved=[]``, ``opp_heroes=[]``, ``our_heroes=[]``: calibration no-ops
  / replay-only metadata. Current Evo/Hero forms come from blue + pool_v2.

R1 ``LIVE_ONLY_GATES``: sim win rate is an uncalibrated upper bound and
DIAGNOSTIC ONLY -- never fitness, candidate-selection or promotion evidence.

Usage::

    .venv/bin/python -m hog26.accurate_gym --check
    .venv/bin/python -m hog26.accurate_gym --smoke
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import hashlib
import io
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hog26 import live_pool as lp  # noqa: E402
from hog26.firstlight_bridge import FirstLightBridge  # noqa: E402
from hog26.fl_tournament import state_to_frame  # noqa: E402
from hog26.league4_sim import (  # noqa: E402
    DEFAULT_CLIENT,
    DEFAULT_DECISION_MS,
    HOG26_HERO_IG,
    LEAGUE4_BOSS_DECKS,
    DeckSpec,
    build_seat_forms,
    make_league4_env,
)
from hog26.live_pool_eval import (  # noqa: E402
    _agg,
    _build_task,
    _enc_local,
    _fmt,
    _tower_hp_sum_local,
    deck_name,
)
from hog26.synced_firstlight_bridge import SyncedFirstLightBridge  # noqa: E402
from royalegym.env import (  # noqa: E402
    ClashParallelEnv,
    DefaultStateMutator,
    TileActionParser,
    TowerHPReward,
)
from royalegym.protocol import ShuffleMode  # noqa: E402
from royalegym.rust_engine import RustEngine, client_overrides  # noqa: E402

OUT = ROOT / "artifacts" / "accurate_gym"
CALIBRATION_PATH = ROOT / "artifacts" / "sim_fidelity" / "calibration.json"
POOL_V2_PATH = ROOT / "artifacts" / "live_pool_v2" / "pool_v2.json"
POOL_V1_PATH = ROOT / "artifacts" / "live_pool" / "pool.json"

#: Tower level measured in all 20 frames of artifacts/sim_fidelity/parity_report.json.
CALIBRATED_TOWER_LEVEL = 16

#: Calibration keys that only the CalibratedEnv26 replay wrapper implements.
WRAPPER_ONLY_KEYS: tuple[str, ...] = (
    "cycle_delay_ticks",
    "elixir_regen_scale",
    "action_mask_mode",
    "use_live_exec_ticks",
)

STANDING_RULE_R1 = (
    "R1 LIVE_ONLY_GATES: sim win rate is an uncalibrated upper bound, diagnostic "
    "only; it is never fitness, candidate-selection or promotion evidence. "
    "No training, no live games and no promotion claim are made here."
)


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def peak_rss_gb(who: int = resource.RUSAGE_SELF) -> float:
    """Peak resident set size in GiB (macOS ru_maxrss is bytes)."""
    return round(resource.getrusage(who).ru_maxrss / (1024.0 ** 3), 3)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_calibration(path: str | Path | None = None) -> dict[str, Any]:
    """Load the verified calibration config from ``artifacts/sim_fidelity/calibration.json``."""
    p = Path(path) if path is not None else CALIBRATION_PATH
    if not p.is_file():
        raise FileNotFoundError(f"calibration not found: {p}")
    cfg = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or "deploy_delay_ticks" not in cfg:
        raise ValueError(f"invalid calibration config: {p}")
    return cfg


def accurate_specs(pool_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load the 300 live-matched opponent specs (default: ``pool_v2.json``)."""
    p = Path(pool_path) if pool_path is not None else POOL_V2_PATH
    if not p.is_file():
        raise FileNotFoundError(f"pool not found: {p}")
    specs = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(specs, list) or not specs or not isinstance(specs[0], dict):
        raise ValueError(f"invalid pool specs: {p}")
    return specs


def spec_to_deck(spec: Mapping[str, Any], name: str | None = None) -> DeckSpec:
    """Convert one pool spec into a ``league4_sim.DeckSpec`` with real Evo/Hero forms."""
    return DeckSpec(
        name=name or deck_name(spec["deck"]),
        cards=tuple(spec["deck"]),
        evolved=tuple(spec.get("evolved", ())),
        heroes=tuple(spec.get("heroes", ())),
    )


def calibration_wiring(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Return an explicit, honest map of calibrated knobs -> where they are applied."""
    wired = {
        "command_delay_ticks": int(cfg["deploy_delay_ticks"]),
        "tower_levels": [CALIBRATED_TOWER_LEVEL, CALIBRATED_TOWER_LEVEL]
        if bool(cfg.get("tower_level_match", True)) else None,
        "card_levels": [[CALIBRATED_TOWER_LEVEL] * 8, [CALIBRATED_TOWER_LEVEL] * 8]
        if bool(cfg.get("tower_level_match", True)) else None,
        "shuffle": ShuffleMode.NONE.name if bool(cfg.get("deck_order_match", True))
        else ShuffleMode.INDEPENDENT.name,
        "client": DEFAULT_CLIENT,
        "evo_cycle_gating": "engine CardInfo.evo_cycle (no patch)",
    }
    # Type-aware checks: `True == 1.0` in Python, so a plain `not in (0, 1.0, ...)`
    # would silently drop `use_live_exec_ticks: true`.
    wrapper_only: dict[str, Any] = {}
    if int(cfg.get("cycle_delay_ticks", 0)) != 0:
        wrapper_only["cycle_delay_ticks"] = cfg["cycle_delay_ticks"]
    if abs(float(cfg.get("elixir_regen_scale", 1.0)) - 1.0) > 1e-9:
        wrapper_only["elixir_regen_scale"] = cfg["elixir_regen_scale"]
    if str(cfg.get("action_mask_mode", "engine")) != "engine":
        wrapper_only["action_mask_mode"] = cfg["action_mask_mode"]
    if bool(cfg.get("use_live_exec_ticks", False)):
        wrapper_only["use_live_exec_ticks"] = cfg["use_live_exec_ticks"]
    return {
        "wired_at_env_level": wired,
        "wrapper_only_not_in_rollouts": wrapper_only,
        "source": str(CALIBRATION_PATH),
    }


def build_accurate_env(
    blue: DeckSpec = HOG26_HERO_IG,
    red: DeckSpec | str = "l4_bowler_gs_ram",
    *,
    client: str = DEFAULT_CLIENT,
    command_delay_ticks: int | tuple[int, int] | None = None,
    decision_ms: int = DEFAULT_DECISION_MS,
    calibration: Mapping[str, Any] | None = None,
    reward: Any = None,
    ability_buttons: bool | None = None,
    match_card_levels: bool = True,
    shuffle_mode: ShuffleMode | None = None,
    randomize_shuffle: bool = False,
    **env_kwargs: Any,
) -> ClashParallelEnv:
    """Build the opt-in calibrated ``ClashParallelEnv`` (never touches defaults).

    Reuses ``league4_sim.build_seat_forms`` and the same ``RustEngine`` setup as
    ``make_league4_env`` without editing ``league4_sim.py`` or ``env26.py``.
    Attaches ``env.accurate_gym_info`` describing exactly which calibrated
    parameters were applied and which remain wrapper-only.
    """
    cfg = load_calibration() if calibration is None else calibration
    raw_delay = cfg["deploy_delay_ticks"] if command_delay_ticks is None else command_delay_ticks
    if isinstance(raw_delay, (tuple, list)):
        if len(raw_delay) != 2:
            raise ValueError(f"command_delay_ticks pair must have length 2, got {raw_delay!r}")
        delay: int | tuple[int, int] = (int(raw_delay[0]), int(raw_delay[1]))
        if delay[0] < 0 or delay[1] < 0:
            raise ValueError(f"command_delay_ticks must be >= 0, got {delay!r}")
    else:
        delay = int(raw_delay)
        if delay < 0:
            raise ValueError(f"command_delay_ticks must be >= 0, got {delay}")

    if isinstance(red, str):
        if red not in LEAGUE4_BOSS_DECKS:
            raise KeyError(
                f"unknown boss deck {red!r}; choose from {sorted(LEAGUE4_BOSS_DECKS)}"
            )
        red_spec = LEAGUE4_BOSS_DECKS[red]
    else:
        red_spec = red

    engine = RustEngine(calibration_overrides=client_overrides(client))
    ids = {c.name: c.card_id for c in engine.cards()}
    unknown = sorted({c for d in (blue.cards, red_spec.cards) for c in d if c not in ids})
    if unknown:
        raise ValueError(f"unknown card(s) for client {client!r}: {', '.join(unknown)}")

    blue_forms = build_seat_forms(blue.cards, blue.evolved, blue.heroes)
    red_forms = build_seat_forms(red_spec.cards, red_spec.evolved, red_spec.heroes)
    if shuffle_mode is not None:
        shuffle = shuffle_mode
    elif randomize_shuffle:
        shuffle = ShuffleMode.INDEPENDENT
    else:
        shuffle = (
            ShuffleMode.NONE
            if bool(cfg.get("deck_order_match", True))
            else ShuffleMode.INDEPENDENT
        )
    tower_levels = (
        [CALIBRATED_TOWER_LEVEL, CALIBRATED_TOWER_LEVEL]
        if bool(cfg.get("tower_level_match", True)) else None
    )
    # Match card levels to tower levels so cards are not stuck at default L11 vs L16 towers.
    card_levels = (
        [[CALIBRATED_TOWER_LEVEL] * 8, [CALIBRATED_TOWER_LEVEL] * 8]
        if (match_card_levels and tower_levels is not None) else None
    )
    mutator = DefaultStateMutator(
        decks=[[ids[c] for c in blue.cards], [ids[c] for c in red_spec.cards]],
        forms=[blue_forms, red_forms],
        shuffle=shuffle,
        levels=card_levels,
        tower_levels=tower_levels,
    )

    want_abilities = (
        bool(blue.heroes or red_spec.heroes)
        if ability_buttons is None else bool(ability_buttons)
    )
    if want_abilities and "action_parser" not in env_kwargs:
        env_kwargs["action_parser"] = TileActionParser(ability_buttons=True)

    env = ClashParallelEnv(
        engine,
        reward_fn=reward if reward is not None else TowerHPReward(),
        state_mutator=mutator,
        command_delay_ticks=delay,
        decision_ms=decision_ms,
        **env_kwargs,
    )
    env.accurate_gym_info = {
        "calibration": calibration_wiring(cfg),
        "blue": {"name": blue.name, "evolved": list(blue.evolved), "heroes": list(blue.heroes)},
        "red": {"name": red_spec.name, "evolved": list(red_spec.evolved), "heroes": list(red_spec.heroes)},
        "command_delay_ticks": delay,
        "engine_command_delay_ticks": list(getattr(engine, "command_delay_ticks", ())),
        "obs_builder_command_delay": list(getattr(env.obs_builder, "command_delay", ())),
        "card_levels": card_levels,
        "shuffle_mode": shuffle.name,
        "state_mutator_config": env.state_mutator.config(),
    }
    return env


# ---------------------------------------------------------------------------
# --check: build, reset, step, verify calibrated parameters + delay behaviour
# ---------------------------------------------------------------------------


def run_check(pool_path: str | Path | None = None) -> dict[str, Any]:
    cfg = load_calibration()
    spec = accurate_specs(pool_path)[0]
    blue = HOG26_HERO_IG
    red = spec_to_deck(spec)
    expected_delay = int(cfg["deploy_delay_ticks"])

    env = build_accurate_env(
        blue, red, decision_ms=int(spec["decision_ms"]), calibration=cfg
    )
    checks: list[dict[str, Any]] = []
    try:
        env.reset(seed=int(spec["seed"]))
        info = env.accurate_gym_info
        eng = env.engine
        st = env.battle_state

        def record(name: str, ok: bool, detail: Any) -> None:
            checks.append({"check": name, "pass": bool(ok), "detail": detail})

        record("engine_command_delay",
               tuple(getattr(eng, "command_delay_ticks", ())) == (expected_delay, expected_delay),
               getattr(eng, "command_delay_ticks", None))
        record("obs_builder_command_delay",
               tuple(getattr(env.obs_builder, "command_delay", ())) == (expected_delay, expected_delay),
               getattr(env.obs_builder, "command_delay", None))
        record("tower_levels",
               env.state_mutator.config().get("tower_levels") == [CALIBRATED_TOWER_LEVEL] * 2,
               env.state_mutator.config().get("tower_levels"))
        record("tower_max_hp",
               list(st.players[0].tower_max_hp) == [7728, 4858, 4858],
               list(st.players[0].tower_max_hp))
        record("deterministic_deal_order",
               int(env.state_mutator.config().get("shuffle", -1)) == int(ShuffleMode.NONE),
               env.state_mutator.config().get("shuffle"))
        record("ability_buttons",
               bool(getattr(env.action_parser, "ability_buttons", False)) == bool(red.heroes or blue.heroes),
               bool(getattr(env.action_parser, "ability_buttons", False)))
        record("opponent_forms_from_pool",
               list(env.state_mutator.config()["forms"][1])
               == build_seat_forms(red.cards, red.evolved, red.heroes),
               env.state_mutator.config()["forms"][1])

        import numpy as np
        for _ in range(30):
            if int((env.action_masks("blue") > 0).sum()) > 1:
                break
            env.step({"blue": 0, "red": 0})
        mask = env.action_masks("blue")
        action = int(np.flatnonzero(mask)[1])
        submit_tick = int(env.battle_state.tick)
        _, _, _, _, step_info = env.step({"blue": action, "red": 0})
        record("deploy_accepted", int(step_info["blue"]["deploy_status"]) == 0,
               int(step_info["blue"]["deploy_status"]))

        run_tick = None
        for _ in range(12):
            env.step({"blue": 0, "red": 0})
            runs = getattr(env, "_step_runs", None)
            if runs:
                run_tick = int(runs[0][0])
                break
        record("calibrated_deploy_delay_executed",
               run_tick is not None and run_tick - submit_tick == expected_delay,
               {"submit_tick": submit_tick, "run_tick": run_tick,
                "expected_delay_ticks": expected_delay})
        record("zero_errors", all(c["pass"] for c in checks), len(checks))
    finally:
        env.close()

    result = {
        "generated_utc": now_utc(),
        "mode": "check",
        "calibration": info["calibration"],
        "env_info": info,
        "pool_spec": {"seed": spec["seed"], "seat": spec["seat"],
                      "evolved": spec.get("evolved", []), "heroes": spec.get("heroes", [])},
        "checks": checks,
        "passed": sum(1 for c in checks if c["pass"]),
        "total": len(checks),
        "peak_rss_gb": peak_rss_gb(),
        "standing_rule_r1": STANDING_RULE_R1,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "check_report.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


# ---------------------------------------------------------------------------
# --smoke: 20 paired games (original default vs accurate opt-in)
# ---------------------------------------------------------------------------


def _run_smoke_one(task: dict[str, Any]) -> dict[str, Any]:
    """Run one paired-arm game; always return a row (errors recorded, never raised)."""
    row: dict[str, Any] = {
        "arm": str(task["arm"]),
        "seed": int(task["seed"]),
        "seat": int(task["seat"]),
        "opp_archetype": str(task["opp_archetype"]),
        "deck": list(task["deck"]),
        "evolved": list(task.get("evolved", ())),
        "heroes": list(task.get("heroes", ())),
        "win": None,
        "ticks": 0,
        "overtime": False,
        "game_over": False,
        "seconds": 0.0,
        "error": None,
        "env_params": None,
        "peak_rss_gb": peak_rss_gb(),
    }
    t0 = time.monotonic()
    me = opp = env = None
    try:
        seat = int(task["seat"])
        opp_seat = 1 - seat
        opp_spec = DeckSpec(
            name=str(task["deck_name"]),
            cards=tuple(task["deck"]),
            evolved=tuple(task.get("evolved", ())),
            heroes=tuple(task.get("heroes", ())),
        )
        blue = HOG26_HERO_IG if seat == 0 else opp_spec
        red = opp_spec if seat == 0 else HOG26_HERO_IG
        decision_ms = int(task["decision_ms"])
        max_steps = int(task["max_steps"])
        if task["arm"] == "accurate":
            env = build_accurate_env(
                blue, red, client=DEFAULT_CLIENT,
                command_delay_ticks=int(task["command_delay_ticks"]),
                decision_ms=decision_ms,
            )
            info = getattr(env, "accurate_gym_info", {})
            row["env_params"] = {
                "command_delay_ticks": info.get("command_delay_ticks"),
                "tower_levels": info["state_mutator_config"].get("tower_levels"),
                "shuffle": info["state_mutator_config"].get("shuffle"),
                "wrapper_only_calibration": info["calibration"]["wrapper_only_not_in_rollouts"],
            }
        else:
            env = make_league4_env(
                blue, red, client=DEFAULT_CLIENT,
                command_delay_ticks=int(task["original_delay_ticks"]),
                decision_ms=decision_ms,
            )
            row["env_params"] = {
                "command_delay_ticks": int(task["original_delay_ticks"]),
                "tower_levels": None,
                "shuffle": int(ShuffleMode.INDEPENDENT),
                "wrapper_only_calibration": {},
            }
        env.reset(seed=int(task["seed"]))
        me = SyncedFirstLightBridge(
            str(task["me_ckpt"]), team=seat,
            gate_bias=float(task["gate_bias"]),
            ot_gate_bias=task.get("ot_gate_bias"),
            sample=False,
            anti_leak_ticks=int(task["anti_leak_ticks"]),
            bridge_defense_ticks=int(task["bridge_defense_ticks"]),
            hero_coding="off", enable_hero_abilities=False, synced=True,
        )
        opp = FirstLightBridge(
            str(task["opp_ckpt"]), team=opp_seat,
            gate_bias=float(task["opp_gate"]),
            anti_leak_ticks=int(task["anti_leak_ticks"]),
            bridge_defense_ticks=int(task["bridge_defense_ticks"]),
        )
        with contextlib.redirect_stdout(io.StringIO()):
            me.reset()
            opp.reset()
            for _ in range(max_steps):
                st = env.battle_state
                if st.game_over:
                    break
                fr_me = state_to_frame(env, st, seat)
                fr_opp = state_to_frame(env, st, opp_seat)
                p_me = me.step(fr_me)
                p_opp = opp.step(fr_opp)
                if p_me is not None:
                    me.sent(True, p_me)
                if p_opp is not None:
                    opp.sent(True, p_opp)
                a_me = _enc_local(env, p_me, seat)
                a_opp = _enc_local(env, p_opp, opp_seat)
                env.step({
                    "blue": a_me if seat == 0 else a_opp,
                    "red": a_opp if seat == 0 else a_me,
                })
            st = env.battle_state
            row["win"] = 1 if (st.game_over and int(st.winner) == seat) else 0
            row["ticks"] = int(st.tick)
            row["overtime"] = int(st.tick) >= 3600
            row["game_over"] = bool(st.game_over)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        for b in (me, opp):
            if b is not None:
                try:
                    b.close()
                except Exception:
                    pass
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        row["seconds"] = round(time.monotonic() - t0, 1)
        row["peak_rss_gb"] = peak_rss_gb()
    return row


def render_smoke_report(report: Mapping[str, Any]) -> str:
    c = report["comparison"]
    o, a = c["original"], c["accurate"]
    w = report["wiring"]
    wired = w["wired_at_env_level"]
    not_wired = w["wrapper_only_not_in_rollouts"]
    L: list[str] = []
    L.append("# Accurate-gym opt-in add-on — paired smoke report")
    L.append("")
    L.append(f"Generated {report['generated_utc']}; {report['paired_games']} paired games "
             f"({report['total_games']} total), workers={report['workers']}, "
             f"wall={report['wall_seconds']} s.")
    L.append("")
    L.append("## Plain-language summary")
    L.append("")
    L.append("This is an **opt-in** add-on. The original simulator is untouched and "
             "remains the default. This smoke run compares the two on the **same 20 seeds, "
             "seats and 8-card decks**, with the same blue checkpoint (`best_blue.pt`) "
             "against the same v80@0.50 opponent checkpoint.")
    L.append("")
    L.append("**What differs in the accurate arm:**")
    L.append(f"- Command delay (tap -> execution): **{report['original_delay_ticks']} -> "
             f"{wired['command_delay_ticks']} ticks** (calibrated on 20 recorded live matches).")
    L.append(f"- Crown/king tower levels: default -> **{wired['tower_levels']}** "
             "(level 16 measured in 20/20 parity frames).")
    L.append(f"- Deal order: independent shuffle -> **{wired['shuffle']}** "
             "(deterministic deck order).")
    L.append("- Opponent Evo/Hero forms: `pool.json` (none) -> `pool_v2.json` "
             "(real observed Evo/Hero slots from 141 recorded r3 games; engine Evo "
             "charge-cycle gating already enforces the Evo cadence).")
    L.append("")
    L.append("**Calibrated behaviors NOT yet in rollouts** (they require the "
             "`CalibratedEnv26` replay wrapper in `hog26/sim_fidelity_experiment.py`, "
             "which needs recorded live plays/frames; not faked here):")
    for k, v in sorted(not_wired.items()):
        L.append(f"- `{k}` = `{v}`")
    L.append("")
    L.append("**Results (diagnostic only):**")
    L.append("")
    L.append("| Arm | Completed | Wins | Sim WR | Overtime | Errors | Mean ticks | Mean seconds/game |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for label, d in (("Original (default)", o), ("Accurate (opt-in)", a)):
        L.append(f"| {label} | {d['n']} | {d['wins']} | {d['wr_pct']:.1f}% | "
                 f"{d['overtime_n']} ({d['overtime_pct']:.1f}%) | {d['errors']} | "
                 f"{d['mean_ticks']:.1f} | {d['mean_seconds']:.1f} |")
    L.append("")
    L.append(f"- **Errors / regressions:** {report['errors']} total errors, "
             f"{report['regressions']} flagged regressions; calibrated env parameters "
             "verified on every accurate-arm game "
             f"({'yes' if report['calibrated_params_verified'] else 'NO'}).")
    L.append(f"- **Peak RSS:** {report['peak_rss_gb']} GiB single-process peak "
             f"(conservative 4-worker total upper bound: "
             f"{report['peak_rss_approx_total_gb']} GiB; budget <= 20 GiB).")
    L.append("")
    L.append("## Governance note (important)")
    L.append("")
    L.append(f"**{STANDING_RULE_R1}**")
    L.append("")
    L.append("A higher or lower sim win rate here is **NOT** evidence of improvement, "
             "candidate selection, or promotion. Promotion gates remain live-only (R1). "
             "No training, live games, protected-file edits or gate changes occurred.")
    L.append("")
    if report["error_list"]:
        L.append("## Errors")
        L.append("")
        for e in report["error_list"]:
            L.append(f"- {e['arm']} seed={e['seed']} seat={e['seat']}: `{e['error']}`")
        L.append("")
    return "\n".join(L)


def run_smoke(
    *, limit: int = 20, workers: int = 4, out_dir: Path = OUT,
    pool_v1_path: Path = POOL_V1_PATH, pool_v2_path: Path = POOL_V2_PATH,
) -> dict[str, Any]:
    cfg = load_calibration()
    specs_v1 = accurate_specs(pool_v1_path)[:limit]
    specs_v2 = accurate_specs(pool_v2_path)[:limit]
    if len(specs_v1) != len(specs_v2) or len(specs_v1) != limit:
        raise ValueError(f"expected {limit} paired specs, got {len(specs_v1)}/{len(specs_v2)}")
    for s1, s2 in zip(specs_v1, specs_v2, strict=True):
        for key in ("seed", "seat", "deck", "opp_ckpt", "opp_gate", "decision_ms", "opp_archetype"):
            if s1[key] != s2[key]:
                raise ValueError(f"pool mismatch on {key}: {s1[key]} != {s2[key]}")

    out_dir.mkdir(parents=True, exist_ok=True)
    delay = int(cfg["deploy_delay_ticks"])
    orig_delay = 20  # league4_sim.DEFAULT_COMMAND_DELAY_TICKS (original default)
    tasks: list[dict[str, Any]] = []
    for arm, specs in (("original", specs_v1), ("accurate", specs_v2)):
        for spec in specs:
            max_steps = int(315_000 / int(spec["decision_ms"]))
            task = _build_task(spec, arm, lp.R3_BASE_CKPT)
            task["max_steps"] = max_steps
            task["original_delay_ticks"] = orig_delay
            task["command_delay_ticks"] = delay
            tasks.append(task)

    print(f"[accurate-gym --smoke] paired={len(specs_v1)} games={len(tasks)} "
          f"workers={workers} delay={orig_delay}->{delay}", flush=True)
    t0 = time.monotonic()
    rows: list[dict[str, Any]] = []
    if workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            for i, r in enumerate(ex.map(_run_smoke_one, tasks, chunksize=1), 1):
                rows.append(r)
                if i % 10 == 0 or i == len(tasks):
                    print(f"  [{i}/{len(tasks)}] ({time.monotonic() - t0:.0f}s) "
                          f"arm={r['arm']} seed={r['seed']} win={r['win']} "
                          f"err={r['error']}", flush=True)
    else:
        for i, task in enumerate(tasks, 1):
            r = _run_smoke_one(task)
            rows.append(r)
            print(f"  [{i}/{len(tasks)}] arm={r['arm']} seed={r['seed']} "
                  f"win={r['win']} err={r['error']}", flush=True)
    wall = round(time.monotonic() - t0, 1)

    (out_dir / "smoke_rows.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8"
    )

    def _arm_rows(arm: str) -> list[dict[str, Any]]:
        return [r for r in rows if r["arm"] == arm]

    def _arm_agg(arm: str) -> dict[str, Any]:
        done = [r for r in _arm_rows(arm) if r.get("error") is None and r.get("win") is not None]
        errs = len(_arm_rows(arm)) - len(done)
        s = _agg(done)
        s["errors"] = errs
        s["mean_ticks"] = round(sum(int(r["ticks"]) for r in done) / len(done), 1) if done else 0.0
        s["mean_seconds"] = round(sum(float(r["seconds"]) for r in done) / len(done), 1) if done else 0.0
        return s

    o, a = _arm_agg("original"), _arm_agg("accurate")
    error_list = [
        {"arm": r["arm"], "seed": r["seed"], "seat": r["seat"], "error": r["error"]}
        for r in rows if r.get("error")
    ]
    expected_wired = {
        "command_delay_ticks": delay,
        "tower_levels": [CALIBRATED_TOWER_LEVEL, CALIBRATED_TOWER_LEVEL],
        "shuffle": int(ShuffleMode.NONE),
    }
    cal_ok = all(
        r.get("env_params") is not None
        and all(r["env_params"].get(k) == v for k, v in expected_wired.items())
        for r in _arm_rows("accurate")
    )
    regressions: list[str] = []
    if error_list:
        regressions.append(f"{len(error_list)} game errors")
    if o["n"] != limit or a["n"] != limit:
        regressions.append("incomplete games")
    if not cal_ok:
        regressions.append("calibrated env parameters not applied on all accurate games")
    if any(not r["game_over"] for r in rows if r.get("error") is None):
        regressions.append("games hit step cap without game_over")

    by_seed: dict[int, dict[str, Any]] = {}
    for r in rows:
        by_seed.setdefault(int(r["seed"]), {})[r["arm"]] = {
            "seat": r["seat"], "archetype": r["opp_archetype"],
            "evolved": r["evolved"], "heroes": r["heroes"],
            "win": r["win"], "ticks": r["ticks"], "overtime": r["overtime"],
            "game_over": r["game_over"], "seconds": r["seconds"], "error": r["error"],
        }

    worker_peaks = sorted((float(r["peak_rss_gb"]) for r in rows), reverse=True)[:workers]
    parent_self = peak_rss_gb(resource.RUSAGE_SELF)
    child_peak = peak_rss_gb(resource.RUSAGE_CHILDREN)
    report = {
        "generated_utc": now_utc(),
        "mode": "smoke",
        "workers": workers,
        "paired_games": limit,
        "total_games": len(rows),
        "wall_seconds": wall,
        "seconds_per_game": round(wall / len(rows), 2) if rows else None,
        "original_delay_ticks": orig_delay,
        "accurate_delay_ticks": delay,
        "calibration_sha256": sha256_file(CALIBRATION_PATH),
        "pool_v1": {"path": str(pool_v1_path), "sha256": sha256_file(pool_v1_path)},
        "pool_v2": {"path": str(pool_v2_path), "sha256": sha256_file(pool_v2_path)},
        "blue_ckpt": lp.R3_BASE_CKPT,
        "opp_ckpt": str(specs_v2[0]["opp_ckpt"]),
        "opp_gate": float(specs_v2[0]["opp_gate"]),
        "wiring": calibration_wiring(cfg),
        "comparison": {"original": o, "accurate": a},
        "paired_rows": [{"seed": k, **v} for k, v in sorted(by_seed.items())],
        "errors": len(error_list),
        "error_list": error_list,
        "regressions": len(regressions),
        "regression_details": regressions,
        "calibrated_params_verified": cal_ok,
        "peak_rss_gb": max(parent_self, child_peak, max(worker_peaks, default=0.0)),
        "peak_rss_approx_total_gb": round(parent_self + sum(worker_peaks), 3),
        "budget_ram_gb": 20,
        "standing_rule_r1": STANDING_RULE_R1,
    }
    (out_dir / "smoke_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "report.md").write_text(render_smoke_report(report), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hog26.accurate_gym")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true",
                      help="build accurate env, reset, step, verify calibrated params")
    mode.add_argument("--smoke", action="store_true",
                      help="20 paired games: original default vs accurate opt-in")
    ap.add_argument("--pool", default=None,
                    help="optional pool JSON path (default: artifacts/live_pool_v2/pool_v2.json)")
    ap.add_argument("--pool-v1", default=None,
                    help="original pool JSON for --smoke (default: artifacts/live_pool/pool.json)")
    ap.add_argument("--limit", type=int, default=20, help="paired games for --smoke")
    ap.add_argument("--workers", type=int, default=4, help="processes for --smoke")
    ap.add_argument("--out", default=None, help="output directory (default: artifacts/accurate_gym)")
    args = ap.parse_args(argv)

    out_dir = Path(args.out) if args.out else OUT
    if args.check:
        res = run_check(args.pool)
        print(json.dumps({
            "passed": res["passed"], "total": res["total"],
            "all_pass": res["passed"] == res["total"],
            "command_delay_ticks": res["env_info"]["command_delay_ticks"],
            "tower_levels": res["env_info"]["state_mutator_config"].get("tower_levels"),
            "shuffle": res["env_info"]["state_mutator_config"].get("shuffle"),
            "peak_rss_gb": res["peak_rss_gb"],
            "checks": res["checks"],
        }, indent=2))
        return 0 if res["passed"] == res["total"] else 1
    if args.smoke:
        res = run_smoke(
            limit=args.limit, workers=args.workers, out_dir=out_dir,
            pool_v1_path=Path(args.pool_v1) if args.pool_v1 else POOL_V1_PATH,
            pool_v2_path=Path(args.pool) if args.pool else POOL_V2_PATH,
        )
        print(json.dumps({
            "paired_games": res["paired_games"], "errors": res["errors"],
            "regressions": res["regressions"],
            "original": res["comparison"]["original"],
            "accurate": res["comparison"]["accurate"],
            "peak_rss_gb": res["peak_rss_gb"],
            "peak_rss_approx_total_gb": res["peak_rss_approx_total_gb"],
            "wall_seconds": res["wall_seconds"],
            "calibrated_params_verified": res["calibrated_params_verified"],
            "standing_rule_r1": res["standing_rule_r1"],
        }, indent=2))
        return 3 if res["errors"] > 2 else 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
