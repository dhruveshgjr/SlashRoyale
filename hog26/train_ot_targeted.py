"""Task 22: OT-targeted training runner (NEW file; no protected edits).

Warm-start / KL-anchor: artifacts/Everlight_blue_league_r3/best_blue.pt.
Scenario mix (stratified per update, fractions validated in smoke):
  ot_sudden_death 0.40 | regulation_closing 0.15 |
  general_retention 0.35 | anti_forget_anchor 0.10
Archetype weights: Drill 3.0, Lava 3.0, Siege 2.5, Sparky 2.5,
BridgeSpam 2.0, Graveyard = audit-resolved (CLEAN 3.0 / SUSPECT 1.5 /
DETERMINISTIC_ARTIFACT 1.0 via gy_audit.json or --gy-weight), others 1.0.

OT-start primitive: royalegym MatchSetup.start_tick / tower_hp set by a
wrapper StateMutator (same pattern as hog26/diag_red_handicap.py); the
protected sim/bridge code is not edited or monkeypatched.

Live-matching disclosure: training rollouts use finetune_everlight's
lockstep BatchedPolicy (gate_bias 0.5 matched; actions stepped immediately,
commit-sync-equivalent). The bridge-level anti-leak guard is NOT present in
lockstep rollouts, so live_flag_mismatch=True for training and best_blue.pt
is never promoted from training evals alone. The Step-6 gate evaluation
(--eval-gate) uses SyncedFirstLightBridge with gate 0.5 / anti-leak 40 /
bridge-defense 0 / hero off (fully live-matched); promotion happens only
there, after a PASS against gate.json.

Modes:
  --smoke                 2 updates, 8 lanes, verifies scenario fractions
  --gy-audit              60 fresh-seed Graveyard bridge games (Amendment A)
  --eval-gate             paired n=300 bridge eval vs gate.json (Amendment B)
  (default)               full training (60 updates unless overridden)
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
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

import hog26.finetune_everlight as fe
from hog26.diag_matchup_profile import classify_archetype
from hog26.diag_red_handicap import _make_handicap_mutator
from hog26.eval_league4 import V80_CKPT
from hog26.league4_sim import (
    DEFAULT_CLIENT,
    HOG26_HERO_IG,
    LEAGUE4_BOSS_DECKS,
    DeckSpec,
    make_league4_env,
)
from hog26.stageC_league4 import adapt_kl, max_anchor_kl
from hog26.task20_screen import CUSTOM_DECKS, build_specs as task20_build_specs
from hog26.train_red_exploiters import DECK_MAP

ROOT = fe.ROOT
BASE_CKPT_DEFAULT = ROOT / "artifacts" / "Everlight_blue_league_r3" / "best_blue.pt"
OUT_DIR_DEFAULT = ROOT / "artifacts" / "Everlight_OT_task22_r1"

# Live-extracted Graveyard decks (Amendment A; decoded from live frames,
# forms unknown live -> all-zero forms, deck identity by cards).
GY_LIVE_DECKS: dict[str, DeckSpec] = {
    "gy_live_cage": DeckSpec(
        name="gy_live_cage",
        cards=("Wizard", "Knight", "GoblinCage", "Skeletons", "Poison",
               "MiniSparkys", "Graveyard", "BarbLog"),
    ),
    "gy_live_witch": DeckSpec(
        name="gy_live_witch",
        cards=("Witch", "Giant", "MiniPekka", "Tornado", "MiniSparkys",
               "BarbLog", "Graveyard", "Bowler"),
    ),
}

DECK_POOL: dict[str, DeckSpec] = {
    **LEAGUE4_BOSS_DECKS,
    **CUSTOM_DECKS,
    **GY_LIVE_DECKS,
}

SCENARIO_MIX: dict[str, float] = {
    "ot_sudden_death": 0.40,
    "regulation_closing": 0.15,
    "general_retention": 0.35,
    "anti_forget_anchor": 0.10,
}

ARCH_WEIGHT_BASE: dict[str, float] = {
    "Goblin Drill": 3.0,
    "Lava Hound": 3.0,
    "Siege (X-Bow/Mortar)": 2.5,
    "Sparky": 2.5,
    "Bridge Spam / Pekka": 2.0,
}

BASE_TOWER_HP = (4824, 3052, 3052)
TRAIN_SEED_BASE = 950000
EVAL_SEED_BASE = 880000
GATE_SEED_BASE = 50000
AUDIT_FAMILIES = (70000, 71000, 72000)

BS_DECKS = ("l4_ram_ewiz_hut", "l4_pekka_bridge")
RET_DECK_TO_ALIAS = {"l4_goblin_drill": "goblin_drill",
                     "l4_giant_sparky_rage": "sparky",
                     "l4_logbait_ghost_prince": "log_bait"}


def _deck_weight(name: str, gy_weight: float) -> float:
    arch = classify_archetype(DECK_POOL[name].cards)
    if arch == "Graveyard":
        return float(gy_weight)
    return float(ARCH_WEIGHT_BASE.get(arch, 1.0))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True,
                              text=True, timeout=60).stdout.strip()
    except Exception:
        return ""


def _tower_hp_sum_local(st: Any, team: int) -> int:
    pls = getattr(st, "players", None) or []
    if 0 <= team < len(pls):
        thp = getattr(pls[team], "tower_hp", None)
        if isinstance(thp, dict):
            return sum(max(0, int(v or 0)) for v in thp.values())
        if isinstance(thp, (list, tuple)):
            return sum(max(0, int(v or 0)) for v in thp)
    total = 0
    for tw in getattr(st, "towers", []) or []:
        if int(getattr(tw, "team", -1)) == team:
            total += max(0, int(getattr(tw, "hp", 0) or 0))
    return total


def _wilson90_pct(w: int, n: int, z: float = 1.6448536269514722) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = w / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(max(0.0, p * (1.0 - p) / n + z * z / (4.0 * n * n))) / d
    return [round(100.0 * (c - h), 1), round(100.0 * (c + h), 1)]


# --------------------------------------------------------------------------
# OT-start mutator (wrapper around the env's DefaultStateMutator)
# --------------------------------------------------------------------------

def _make_ot_mutator(base_mutator: Any, start_tick: int,
                     tower_hp: list[list[int]] | None) -> Any:
    from royalegym.env import StateMutator
    from royalegym.protocol import MatchSetup, ShuffleMode

    class _OTMutator(StateMutator):
        def __init__(self) -> None:
            self.shuffle = ShuffleMode.INDEPENDENT

        def config(self) -> dict[str, object]:
            out = dict(base_mutator.config())
            out["ot_task22"] = {"start_tick": int(start_tick), "tower_hp": tower_hp}
            return out

        def build(self, rng: Any, cards: Any) -> MatchSetup:
            base_mutator.shuffle = self.shuffle
            setup = base_mutator.build(rng, cards)
            return MatchSetup(
                decks=setup.decks,
                shuffle=int(setup.shuffle),
                start_tick=int(start_tick),
                elixir_milli=setup.elixir_milli,
                tower_hp=tower_hp,
                spawns=setup.spawns,
                crowns_from_destroyed_towers=setup.crowns_from_destroyed_towers,
                forms=setup.forms,
                levels=setup.levels,
                tower_levels=setup.tower_levels,
            )

    return _OTMutator()


def _scenario_params(kind: str, seat: int, rng: random.Random) -> dict[str, Any]:
    """Return start_tick / tower_hp for a scenario (agent `seat` perspective)."""
    if kind == "ot_sudden_death":
        return {"start_tick": 3600 + rng.randrange(0, 121, 20), "tower_hp": None,
                "opp_low_hp": None}
    if kind == "regulation_closing":
        opp_seat = 1 - seat
        slot = rng.choice([1, 2])
        low_hp = rng.randrange(500, 1501, 50)
        tower_hp = [list(BASE_TOWER_HP), list(BASE_TOWER_HP)]
        tower_hp[opp_seat][slot] = int(low_hp)
        return {"start_tick": rng.randrange(3300, 3600, 20), "tower_hp": tower_hp,
                "opp_low_hp": int(low_hp)}
    return {"start_tick": 0, "tower_hp": None, "opp_low_hp": None}


class _TelemetryEnv:
    def __init__(self, inner: Any, seat: int, bucket: dict[int, dict[str, Any]], key: int) -> None:
        self._inner = inner
        self._seat = int(seat)
        self._opp = 1 - int(seat)
        self._bucket = bucket
        self._key = int(key)
        self._rec: dict[str, Any] = {"el_sum": 0.0, "ticks": 0.0, "lt3": 0.0,
                                     "hp0_me": -1.0, "hp0_opp": -1.0, "net_dmg": 0.0,
                                     "init_tick": -1, "init_tower_hp": None}
        self._bucket[self._key] = self._rec

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        out = self._inner.reset(*args, **kwargs)
        st = self._inner.battle_state
        self._rec["hp0_me"] = float(_tower_hp_sum_local(st, self._seat))
        self._rec["hp0_opp"] = float(_tower_hp_sum_local(st, self._opp))
        self._rec["init_tick"] = int(st.tick)
        self._rec["init_tower_hp"] = [list(p.tower_hp) for p in st.players]
        return out

    def step(self, actions: Any) -> Any:
        st = self._inner.battle_state
        if st.tick >= 120:
            el = float(st.players[self._seat].elixir_milli) / 1000.0
            self._rec["el_sum"] += el
            self._rec["ticks"] += 1.0
            if el < 3.0:
                self._rec["lt3"] += 1.0
        out = self._inner.step(actions)
        st2 = self._inner.battle_state
        if self._rec["hp0_me"] >= 0:
            self._rec["net_dmg"] = (
                (self._rec["hp0_opp"] - float(_tower_hp_sum_local(st2, self._opp)))
                - (self._rec["hp0_me"] - float(_tower_hp_sum_local(st2, self._seat)))
            )
        return out


def _make_env(blue: DeckSpec, red: DeckSpec, opp_seat: int, client: str, dms: int,
              opp_elixir_delta: float, start_tick: int = 0,
              tower_hp: list[list[int]] | None = None,
              telemetry: dict[int, dict[str, Any]] | None = None,
              tkey: int = 0) -> Any:
    from royalegym.protocol import ShuffleMode

    env = make_league4_env(blue, red, client=client, command_delay_ticks=20, decision_ms=dms)
    if abs(float(opp_elixir_delta)) > 1e-9:
        env.state_mutator = _make_handicap_mutator(env.state_mutator, opp_seat,
                                                   "start_elixir", float(opp_elixir_delta))
        env.state_mutator.shuffle = ShuffleMode.INDEPENDENT
    elif int(start_tick) > 0 or tower_hp is not None:
        env.state_mutator = _make_ot_mutator(env.state_mutator, int(start_tick), tower_hp)
    elif hasattr(env, "state_mutator") and env.state_mutator is not None \
            and hasattr(env.state_mutator, "shuffle"):
        env.state_mutator.shuffle = ShuffleMode.INDEPENDENT
    if telemetry is not None:
        return _TelemetryEnv(env, 1 - opp_seat, telemetry, tkey)
    return env


def _stratified_scenarios(lanes: int, rng: random.Random) -> list[str]:
    counts: dict[str, int] = {}
    remainders = []
    for kind, frac in SCENARIO_MIX.items():
        exact = frac * lanes
        counts[kind] = int(math.floor(exact))
        remainders.append((exact - counts[kind], kind))
    leftover = lanes - sum(counts.values())
    for _, kind in sorted(remainders, reverse=True)[:leftover]:
        counts[kind] += 1
    out: list[str] = []
    for kind, c in counts.items():
        out.extend([kind] * c)
    rng.shuffle(out)
    return out


def _opp_policy_for(deck_name: str, rng: random.Random,
                    opp_models: dict[str, torch.nn.Module]) -> str:
    if deck_name in BS_DECKS:
        variant = "last" if rng.random() < 0.75 else "best"
        key = f"bs_{deck_name}_{variant}"
        if key in opp_models:
            return key
    alias = RET_DECK_TO_ALIAS.get(deck_name)
    if alias is not None:
        variant = "last" if rng.random() < 0.75 else "best"
        key = f"ret_{alias}_{variant}"
        if key in opp_models:
            return key
    return "v80"


def _build_rollout_specs(upd: int, lanes: int, client: str, rng: random.Random,
                         gy_weight: float, deck_counts: Counter,
                         scenario_counts: Counter, opp_models: dict[str, Any],
                         telemetry: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    names = list(DECK_POOL.keys())
    weights = [_deck_weight(n, gy_weight) for n in names]
    uniform_names = list(DECK_POOL.keys())
    scenarios = _stratified_scenarios(lanes, rng)
    specs: list[dict[str, Any]] = []
    for i in range(lanes):
        scenario = scenarios[i]
        seat = (i + upd) % 2
        opp_seat = 1 - seat
        if scenario == "anti_forget_anchor":
            deck_name = rng.choice(uniform_names)
        else:
            deck_name = rng.choices(names, weights=weights, k=1)[0]
        sp = _scenario_params(scenario, seat, rng)
        opp_delta = 1.0 if scenario == "general_retention" else 0.0
        policy_key = _opp_policy_for(deck_name, rng, opp_models) \
            if scenario != "anti_forget_anchor" else "v80"
        if scenario == "anti_forget_anchor":
            policy_key = "v80"
        boss_spec = DECK_POOL[deck_name]
        blue_deck = HOG26_HERO_IG if seat == 0 else boss_spec
        red_deck = boss_spec if seat == 0 else HOG26_HERO_IG
        arch = classify_archetype(boss_spec.cards)
        tkey = upd * 1000 + i

        def _factory(dms: int, _b: DeckSpec = blue_deck, _r: DeckSpec = red_deck,
                     _os: int = opp_seat, _cl: str = client, _ed: float = opp_delta,
                     _tk: int = tkey, _tel: dict = telemetry, _sp: dict = sp):
            return _make_env(_b, _r, _os, _cl, dms, _ed,
                             start_tick=int(_sp["start_tick"]), tower_hp=_sp["tower_hp"],
                             telemetry=_tel, tkey=_tk)

        deck_counts[deck_name] += 1
        deck_counts[f"arch:{arch}"] += 1
        scenario_counts[scenario] += 1
        specs.append({
            "policy_key": policy_key,
            "opp_kind": f"{policy_key}:{deck_name}",
            "dname": deck_name,
            "deck_pair": [list(blue_deck.cards), list(red_deck.cards)],
            "seat": seat,
            "decision_ms": 500,
            "seed": TRAIN_SEED_BASE + upd * 100 + i,
            "env_factory": _factory,
            "scenario": scenario,
            "archetype": arch,
            "start_tick_target": int(sp["start_tick"]),
            "opp_low_hp": sp["opp_low_hp"],
            "telemetry_key": tkey,
        })
    return specs


# --------------------------------------------------------------------------
# Lockstep eval suites (training-time eligibility only)
# --------------------------------------------------------------------------

def _run_suite_eval(blue_model: torch.nn.Module, opp_models: dict[str, torch.nn.Module],
                    specs: list[dict[str, Any]], telemetry: dict[int, dict[str, Any]],
                    device: str, max_sim_seconds: float,
                    gate_bias: float = 0.5) -> tuple[dict[str, Any], dict[str, float]]:
    blue_model.eval()
    lanes = fe._lockstep_games(
        blue_model, agent_mode="greedy", agent_gate_bias=float(gate_bias),
        opp_gate_bias=float(gate_bias), capture=False, opp_models=opp_models,
        specs=specs, device=device, decision_ms=500,
        max_sim_seconds=max_sim_seconds, anchor_model=None, anchor_shared=False,
        cache_encoded=False, trunk_dtype=None,
    )
    wins = sum(1 for l in lanes if l.get("won"))
    n = max(1, len(lanes))
    fb_sum = sum(int(l["plays"].get("Fireball", 0)) for l in lanes)
    el_sum = sum(telemetry[i]["el_sum"] for i in telemetry if i in telemetry)
    ticks_sum = sum(telemetry[i]["ticks"] for i in telemetry)
    lt3_sum = sum(telemetry[i]["lt3"] for i in telemetry)
    net_sum = sum(telemetry[i]["net_dmg"] for i in telemetry)
    by_deck: dict[str, list[int]] = defaultdict(list)
    for i, l in enumerate(lanes):
        by_deck[str(specs[i]["dname"])].append(1 if l.get("won") else 0)
    per_deck = {k: round(sum(ws) / max(1, len(ws)), 4) for k, ws in sorted(by_deck.items())}
    return ({
        "n_games": len(lanes), "wins": wins, "losses": len(lanes) - wins,
        "wr": round(wins / n, 4),
        "avg_el": round(el_sum / max(1.0, ticks_sum), 3),
        "under_3_el_rate": round(lt3_sum / max(1.0, ticks_sum), 4),
        "net_dmg": round(net_sum / n, 1),
        "fb_per_game": round(fb_sum / n, 2),
    }, per_deck)


def _eval_suites(blue_model: torch.nn.Module, opp_models: dict[str, torch.nn.Module],
                 client: str, device: str, max_sim_seconds: float,
                 general_per_deck: int = 2, disaster_per_deck: int = 4,
                 gate_bias: float = 0.5) -> dict[str, Any]:
    def _suite(deck_names: list[str], per_deck: int, delta: float, seed_off: int,
               key0: int):
        tel: dict[int, dict[str, Any]] = {}
        specs: list[dict[str, Any]] = []
        codec = Counter()
        idx = 0
        for dn in deck_names:
            boss_spec = DECK_POOL[dn]
            for j in range(per_deck):
                seat = j % 2
                opp_seat = 1 - seat
                b_d = HOG26_HERO_IG if seat == 0 else boss_spec
                r_d = boss_spec if seat == 0 else HOG26_HERO_IG
                k = key0 + idx

                def _f(dms: int, _b: DeckSpec = b_d, _r: DeckSpec = r_d,
                       _os: int = opp_seat, _k: int = k, _tel: dict = tel,
                       _delta: float = delta):
                    return _make_env(_b, _r, _os, client, dms, _delta,
                                     telemetry=_tel, tkey=_k)

                specs.append({
                    "policy_key": "v80", "opp_kind": f"v80:{dn}", "dname": dn,
                    "deck_pair": [list(b_d.cards), list(r_d.cards)],
                    "seat": seat, "decision_ms": 500,
                    "seed": EVAL_SEED_BASE + seed_off + idx, "env_factory": _f,
                })
                idx += 1
        s, pd = _run_suite_eval(blue_model, opp_models, specs, tel, device,
                                max_sim_seconds, gate_bias=gate_bias)
        s["per_deck"] = pd
        return s

    disaster_archs = {"Goblin Drill", "Lava Hound", "Siege (X-Bow/Mortar)",
                      "Sparky", "Graveyard", "Bridge Spam / Pekka"}
    disaster_decks = [n for n, d in DECK_POOL.items()
                      if classify_archetype(d.cards) in disaster_archs]
    gen = _suite(list(DECK_POOL.keys()), general_per_deck, 1.0, 0, 0)
    dis = _suite(disaster_decks, disaster_per_deck, 0.0, 5000, 100000)
    return {"suite_general": gen, "suite_disaster": dis}


def _load_opp_models(device: str) -> dict[str, torch.nn.Module]:
    opp_models: dict[str, torch.nn.Module] = {}
    bs_root = ROOT / "artifacts" / "Everlight_red_exploiters_bs"
    for dk in BS_DECKS:
        for variant in ("last", "best"):
            cp = bs_root / dk / f"{variant}_red.pt"
            if cp.is_file():
                d = torch.load(cp, map_location="cpu", weights_only=False)
                m = fe.load_model(device, d["model_state_dict"])
                m.eval()
                for p in m.parameters():
                    p.requires_grad_(False)
                opp_models[f"bs_{dk}_{variant}"] = m
    ret_root = ROOT / "artifacts" / "red_exploiters"
    for alias in sorted(set(RET_DECK_TO_ALIAS.values())):
        for variant in ("last", "best"):
            cp = ret_root / alias / f"{variant}_red.pt"
            if cp.is_file():
                d = torch.load(cp, map_location="cpu", weights_only=False)
                m = fe.load_model(device, d["model_state_dict"])
                m.eval()
                for p in m.parameters():
                    p.requires_grad_(False)
                opp_models[f"ret_{alias}_{variant}"] = m
    v80_d = torch.load(V80_CKPT, map_location="cpu", weights_only=False)
    v80_m = fe.load_model(device, v80_d["model_state_dict"] if "model_state_dict" in v80_d else v80_d)
    v80_m.eval()
    for p in v80_m.parameters():
        p.requires_grad_(False)
    opp_models["v80"] = v80_m
    return opp_models


def _save_ckpt(model: torch.nn.Module, tpl: dict[str, Any], path: Path,
               meta: dict[str, Any]) -> None:
    ckpt = dict(tpl)
    ckpt["model_state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    ckpt["ot_task22_meta"] = meta
    torch.save(ckpt, path)


def _load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return rows


def _resolve_gy(args: argparse.Namespace, out_dir: Path) -> tuple[float, bool, str]:
    if args.flag_gy_sim_artifact:
        return 1.0, True, "flagged --flag-gy-sim-artifact"
    if args.gy_weight is not None:
        return float(args.gy_weight), False, "--gy-weight"
    audit_path = out_dir / "gy_audit.json"
    if audit_path.is_file():
        try:
            a = json.loads(audit_path.read_text(encoding="utf-8"))
            return float(a["recommended_gy_weight"]), \
                bool(a.get("verdict") == "DETERMINISTIC_ARTIFACT"), "gy_audit.json"
        except Exception:
            pass
    return 1.5, False, "default SUSPECT-safe 1.5 (no audit file)"


# --------------------------------------------------------------------------
# Bridge-based game runner (GY audit + Step-6 gate eval; live-matched flags)
# --------------------------------------------------------------------------

def _bridge_run_one(task: dict[str, Any]) -> dict[str, Any]:
    from hog26.firstlight_bridge import FirstLightBridge
    from hog26.fl_tournament import state_to_frame
    from hog26.synced_firstlight_bridge import SyncedFirstLightBridge

    seat = int(task["seat"])
    opp_seat = 1 - seat
    boss_spec = DECK_POOL[str(task["deck"])]
    blue = HOG26_HERO_IG if seat == 0 else boss_spec
    red = boss_spec if seat == 0 else HOG26_HERO_IG
    decision_ms = int(task.get("decision_ms", 500))
    max_steps = int(math.ceil(315_000 / decision_ms))
    env = make_league4_env(blue, red, client=DEFAULT_CLIENT,
                           command_delay_ticks=20, decision_ms=decision_ms)
    env.reset(seed=int(task["seed"]))
    t0 = time.monotonic()
    latencies: list[float] = []
    card_usage: Counter = Counter()
    el_sum = 0.0
    el_ticks = 0
    lt3 = 0
    hp0_me = hp0_opp = None
    decisions = plays = 0
    me = opp = None
    win = 0
    st = env.battle_state
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            me = SyncedFirstLightBridge(
                str(task["me_ckpt"]), team=seat,
                gate_bias=float(task.get("gate_bias", 0.5)),
                anti_leak_ticks=int(task.get("anti_leak_ticks", 40)),
                bridge_defense_ticks=int(task.get("bridge_defense_ticks", 0)),
                hero_coding="off", enable_hero_abilities=False,
            )
            opp = FirstLightBridge(
                str(task["opp_ckpt"]), team=opp_seat,
                gate_bias=float(task.get("opp_gate", 0.5)),
                anti_leak_ticks=40, bridge_defense_ticks=0,
            )
            me.reset()
            opp.reset()
            for _ in range(max_steps):
                st = env.battle_state
                if hp0_me is None:
                    hp0_me = _tower_hp_sum_local(st, seat)
                    hp0_opp = _tower_hp_sum_local(st, opp_seat)
                if st.game_over:
                    break
                el = float(st.players[seat].elixir_milli) / 1000.0
                fr_me = state_to_frame(env, st, seat)
                fr_opp = state_to_frame(env, st, opp_seat)
                t_step = time.perf_counter()
                p_me = me.step(fr_me)
                latencies.append((time.perf_counter() - t_step) * 1000.0)
                p_opp = opp.step(fr_opp)
                decisions += 1
                if int(st.tick) >= 120:
                    el_sum += el
                    el_ticks += 1
                    if el < 3.0:
                        lt3 += 1
                if p_me is not None:
                    me.sent(True, p_me)
                    plays += 1
                    card_usage[str(p_me.card)] += 1
                if p_opp is not None:
                    opp.sent(True, p_opp)
                a_me = _enc_local(env, p_me, seat)
                a_opp = _enc_local(env, p_opp, opp_seat)
                env.step({"blue": a_me if seat == 0 else a_opp,
                          "red": a_opp if seat == 0 else a_me})
            st = env.battle_state
            hp1_me = _tower_hp_sum_local(st, seat)
            hp1_opp = _tower_hp_sum_local(st, opp_seat)
            win = 1 if (st.game_over and int(st.winner) == seat) else 0
    finally:
        for b in (me, opp):
            if b is not None:
                try:
                    b.close()
                except Exception:
                    pass
    latencies.sort()
    return {
        "arm": str(task.get("arm", "")), "seed": int(task["seed"]), "seat": seat,
        "opp_style": str(task.get("opp_style", "")), "deck": str(task["deck"]),
        "family": task.get("family"), "win": int(win),
        "ticks": int(st.tick),
        "crowns_ours": int(st.players[seat].crowns),
        "crowns_opp": int(st.players[opp_seat].crowns),
        "net_dmg": int(((hp0_opp or 0) - hp1_opp) - ((hp0_me or 0) - hp1_me)),
        "decisions": decisions, "plays": plays,
        "avg_el": round(el_sum / max(1, el_ticks), 3),
        "el_ticks": el_ticks, "lt3": lt3,
        "under_3_el_rate": round(lt3 / max(1, el_ticks), 4),
        "card_usage": dict(card_usage),
        "lat_p50": round(latencies[len(latencies) // 2], 2) if latencies else 0.0,
        "lat_p99": round(latencies[min(len(latencies) - 1, int(0.99 * len(latencies)))], 2) if latencies else 0.0,
        "latencies_ms": [round(x, 2) for x in latencies],
        "seconds": round(time.monotonic() - t0, 1),
    }


def _enc_local(env: Any, play: Any, team_idx: int) -> int:
    if play is None:
        return 0
    button = getattr(play, "button", None)
    if button is not None and bool(getattr(env.action_parser, "ability_buttons", False)):
        return int(env.action_parser.n_tile_actions) + int(button)
    gx, gy = int(play.x) // 1000, int(play.y) // 1000
    if team_idx == 1:
        gx, gy = 17 - gx, 31 - gy
    return int(env.action_parser.encode(int(play.hand_slot), gx, gy))


def _run_bridge_tasks(tasks: list[dict[str, Any]], workers: int,
                      on_row: Any, label: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    t0 = time.monotonic()
    if workers and workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=int(workers)) as ex:
            for i, r in enumerate(ex.map(_bridge_run_one, tasks, chunksize=1), 1):
                rows.append(r)
                on_row(r)
                if i % 25 == 0 or i == len(tasks):
                    print(f"  [{label}] {i}/{len(tasks)} ({time.monotonic() - t0:.0f}s) "
                          f"last seed={r['seed']} win={r['win']}", flush=True)
    else:
        for i, t in enumerate(tasks, 1):
            r = _bridge_run_one(t)
            rows.append(r)
            on_row(r)
            print(f"  [{label}] {i}/{len(tasks)} seed={r['seed']} win={r['win']}", flush=True)
    return rows


# --------------------------------------------------------------------------
# GY audit (Amendment A)
# --------------------------------------------------------------------------

def run_gy_audit(args: argparse.Namespace, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    base_ckpt = str(Path(args.base_ckpt).resolve())
    decks = ["l4_gy_huts_poison", "l4_giant_gy_bowler_witch",
             "gy_live_cage", "gy_live_witch"]
    tasks: list[dict[str, Any]] = []
    for di, dn in enumerate(decks):
        for fam in AUDIT_FAMILIES:
            for j in range(5):
                seed = fam + di * 100 + j
                tasks.append({
                    "arm": "gy_audit_r3", "me_ckpt": base_ckpt, "opp_ckpt": V80_CKPT,
                    "opp_gate": 0.5, "gate_bias": float(args.gate_bias),
                    "anti_leak_ticks": int(args.anti_leak_ticks),
                    "bridge_defense_ticks": int(args.bridge_defense_ticks),
                    "seat": (di + j + fam) % 2, "deck": dn,
                    "opp_style": "graveyard", "seed": seed, "family": int(fam),
                    "decision_ms": 500,
                })
    assert len(tasks) == 60, len(tasks)
    rows: list[dict[str, Any]] = []
    rows_path = out_dir / "gy_audit_rows.jsonl"

    def _record(r: dict[str, Any]) -> None:
        rows.append(r)
        with rows_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(r) + "\n")
            fh.flush()

    if rows_path.is_file():
        rows_path.unlink()
    print(f"[gy-audit] 60 games, decks={decks}, families={AUDIT_FAMILIES}", flush=True)
    _run_bridge_tasks(tasks, int(args.workers), _record, "gy-audit")

    def _wr(rs: list[dict[str, Any]]) -> dict[str, Any]:
        w = sum(int(r["win"]) for r in rs)
        return {"games": len(rs), "wins": w,
                "wr_pct": round(100.0 * w / max(1, len(rs)), 1),
                "ci90": _wilson90_pct(w, len(rs))}

    pooled = _wr(rows)
    sim_rows = [r for r in rows if r["deck"] in ("l4_gy_huts_poison", "l4_giant_gy_bowler_witch")]
    live_rows = [r for r in rows if r["deck"] in ("gy_live_cage", "gy_live_witch")]
    sim = _wr(sim_rows)
    live = _wr(live_rows)
    by_deck = {d: _wr([r for r in rows if r["deck"] == d]) for d in decks}
    by_family = {str(f): _wr([r for r in rows if r["family"] == f]) for f in AUDIT_FAMILIES}
    wins_total = pooled["wins"]
    if wins_total <= 1 and pooled["wr_pct"] <= 5.0:
        verdict = "DETERMINISTIC_ARTIFACT"
        weight = 1.0
    elif pooled["wr_pct"] < 20.0:
        verdict = "SUSPECT"
        weight = 1.5
    else:
        verdict = "CLEAN"
        weight = 3.0
    audit = {
        "task": "Task22 Amendment A GY audit",
        "base_checkpoint": args.base_ckpt,
        "n_games": len(rows),
        "seed_families": list(AUDIT_FAMILIES),
        "decks": decks,
        "pooled": pooled, "sim_spec_gy": sim, "live_extracted_gy": live,
        "by_deck": by_deck, "by_family": by_family,
        "mean_net_dmg": round(sum(r["net_dmg"] for r in rows) / max(1, len(rows)), 1),
        "verdict_thresholds": "DETERMINISTIC_ARTIFACT iff wins<=1 and WR<=5% over 60; "
                              "SUSPECT iff WR<20%; else CLEAN",
        "verdict": verdict,
        "recommended_gy_weight": weight,
        "flag_gy_sim_artifact": bool(verdict == "DETERMINISTIC_ARTIFACT"),
        "rows_file": "gy_audit_rows.jsonl",
    }
    p = out_dir / "gy_audit.json"
    p.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"[gy-audit] pooled WR={pooled['wr_pct']}% ({wins_total}/{len(rows)}) "
          f"sim={sim['wr_pct']}% live={live['wr_pct']}% verdict={verdict} "
          f"gy_weight={weight} -> {p}", flush=True)
    return 0


# --------------------------------------------------------------------------
# Step-6 paired gate eval (Amendment B / gate.json)
# --------------------------------------------------------------------------

def _paired_stats(base_rows: list[dict[str, Any]], cand_rows: list[dict[str, Any]],
                  keyfn: Any) -> dict[str, Any]:
    bmap = {keyfn(r): r for r in base_rows}
    cmap = {keyfn(r): r for r in cand_rows}
    keys = sorted(set(bmap) & set(cmap), key=lambda k: str(k))
    diffs = [int(cmap[k]["win"]) - int(bmap[k]["win"]) for k in keys]
    n = len(diffs)
    if n == 0:
        return {"n_paired": 0, "delta_pp": 0.0, "ci90": [0.0, 0.0]}
    mean = sum(diffs) / n
    if n > 1:
        var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
        se = math.sqrt(var / n)
    else:
        se = 0.0
    return {
        "n_paired": n,
        "delta_pp": round(100.0 * mean, 2),
        "ci90": [round(100.0 * (mean - 1.6448536269514722 * se), 2),
                 round(100.0 * (mean + 1.6448536269514722 * se), 2)],
        "wins_base": sum(int(bmap[k]["win"]) for k in keys),
        "wins_cand": sum(int(cmap[k]["win"]) for k in keys),
    }


def run_eval_gate(args: argparse.Namespace, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    gate_path = out_dir / "gate.json"
    if not gate_path.is_file():
        print(f"[eval-gate] BLOCKER: {gate_path} missing (pre-register first)", flush=True)
        return 2
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    crit = gate["pass_criteria"]
    cand_path = Path(args.candidate) if args.candidate else None
    if cand_path is None:
        if (out_dir / "best_blue.pt").is_file():
            cand_path = out_dir / "best_blue.pt"
        else:
            upds = sorted(out_dir.glob("upd_*.pt"))
            if not upds:
                print("[eval-gate] BLOCKER: no candidate checkpoint found", flush=True)
                return 2
            cand_path = upds[-1]
    base_ckpt = str(Path(args.base_ckpt).resolve())
    cand_abs = str(cand_path.resolve())
    specs = task20_build_specs(int(args.gate_n), seed_base=int(gate.get("eval_seed_base", GATE_SEED_BASE)))
    for s in specs:
        s["decision_ms"] = 500
    eval_dir = out_dir / "gate_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    fp = {"base": base_ckpt, "cand": cand_abs, "cand_sha": _sha256(Path(cand_abs)),
          "n": int(args.gate_n), "seed_base": int(gate.get("eval_seed_base", GATE_SEED_BASE)),
          "gate_bias": float(args.gate_bias), "anti_leak": int(args.anti_leak_ticks),
          "bridge_defense": int(args.bridge_defense_ticks)}
    fp_path = eval_dir / "fingerprint.json"
    rows_path = eval_dir / "rows.jsonl"
    rows = _load_rows(rows_path)
    if rows and fp_path.is_file():
        try:
            prev = json.loads(fp_path.read_text(encoding="utf-8"))
        except Exception:
            prev = None
        if prev != fp:
            stale = eval_dir / f"rows_stale_{int(time.time())}.jsonl"
            rows_path.replace(stale)
            rows = []
            print(f"[eval-gate] fingerprint mismatch; archived rows -> {stale}", flush=True)
    if rows or not rows_path.is_file():
        fp_path.write_text(json.dumps(fp, indent=2) + "\n", encoding="utf-8")

    def _key(arm: str, spec_or_row: dict[str, Any]) -> tuple:
        return (arm, int(spec_or_row["seed"]), int(spec_or_row["seat"]),
                str(spec_or_row["opp_style"]), str(spec_or_row["deck"]))

    done = {_key(str(r["arm"]), r) for r in rows}
    tasks: list[dict[str, Any]] = []
    for arm, ckpt in (("base_r3", base_ckpt), ("candidate", cand_abs)):
        for spec in specs:
            if _key(arm, spec) in done:
                continue
            tasks.append({
                "arm": arm, "me_ckpt": ckpt, "opp_ckpt": str(spec["opp_ckpt"]),
                "opp_gate": float(spec["opp_gate"]), "gate_bias": float(args.gate_bias),
                "anti_leak_ticks": int(args.anti_leak_ticks),
                "bridge_defense_ticks": int(args.bridge_defense_ticks),
                "seat": int(spec["seat"]), "deck": str(spec["deck"]),
                "opp_style": str(spec["opp_style"]), "seed": int(spec["seed"]),
                "decision_ms": 500,
            })

    def _record(r: dict[str, Any]) -> None:
        rows.append(r)
        with rows_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(r) + "\n")
            fh.flush()

    print(f"[eval-gate] candidate={cand_abs} base={base_ckpt} "
          f"paired specs={len(specs)} pending={len(tasks)} resumed={len(rows)}", flush=True)
    t0 = time.monotonic()
    if tasks:
        _run_bridge_tasks(tasks, int(args.workers), _record, "eval-gate")

    base_rows = [r for r in rows if r["arm"] == "base_r3"]
    cand_rows = [r for r in rows if r["arm"] == "candidate"]
    pair_key = lambda r: (int(r["seed"]), int(r["seat"]), str(r["opp_style"]), str(r["deck"]))
    pooled = _paired_stats(base_rows, cand_rows, pair_key)
    by_style: dict[str, Any] = {}
    for style in sorted({str(r["opp_style"]) for r in cand_rows}):
        by_style[style] = _paired_stats(
            [r for r in base_rows if r["opp_style"] == style],
            [r for r in cand_rows if r["opp_style"] == style], pair_key)
    disaster_styles = {"drill", "lava", "siege", "graveyard"}
    general_styles = {"v80_050", "v80_080"}

    def _pool(styles: set[str]) -> dict[str, Any]:
        return _paired_stats([r for r in base_rows if r["opp_style"] in styles],
                             [r for r in cand_rows if r["opp_style"] in styles], pair_key)

    disaster_pool = _pool(disaster_styles)
    general_pool = _pool(general_styles)

    def _elx(rs: list[dict[str, Any]]) -> dict[str, Any]:
        tk = sum(int(r.get("el_ticks", 0)) for r in rs)
        es = sum(float(r.get("avg_el", 0.0)) * int(r.get("el_ticks", 0)) for r in rs)
        lt3s = sum(int(r.get("lt3", 0)) for r in rs)
        return {"avg_el": round(es / max(1, tk), 3),
                "under_3_el_rate": round(lt3s / max(1, tk), 4),
                "el_ticks": tk}

    cand_elx = _elx(cand_rows)
    base_elx = _elx(base_rows)
    # per-card usage gate: candidate rate >= 50% of base rate for every card base uses
    def _usage(rs: list[dict[str, Any]]) -> Counter:
        c: Counter = Counter()
        for r in rs:
            c.update({k: int(v) for k, v in (r.get("card_usage") or {}).items()})
        return c

    ub, uc = _usage(base_rows), _usage(cand_rows)
    dec_b = max(1, sum(int(r["decisions"]) for r in base_rows))
    dec_c = max(1, sum(int(r["decisions"]) for r in cand_rows))
    usage_failures = []
    for card, cntb in ub.items():
        rate_b = cntb / dec_b
        rate_c = uc.get(card, 0) / dec_c
        if rate_b > 0 and rate_c < 0.5 * rate_b:
            usage_failures.append({"card": card, "base_rate": round(rate_b, 4),
                                   "cand_rate": round(rate_c, 4)})
    # NaN trips from training report
    train_report = out_dir / "report.json"
    nan_total = None
    if train_report.is_file():
        try:
            tr = json.loads(train_report.read_text(encoding="utf-8"))
            nan_total = int(tr.get("nan_trips_total", 0))
        except Exception:
            nan_total = None

    checks = {
        "paired_delta_pp>=" + str(crit["paired_delta_pp_min"]):
            bool(pooled["delta_pp"] >= float(crit["paired_delta_pp_min"])),
        "ci90_lower>=" + str(crit["ci90_lower_pp_min"]):
            bool(pooled["ci90"][0] >= float(crit["ci90_lower_pp_min"])),
        "general_retention_floor>=" + str(crit["general_retention_floor_pp"]):
            bool(general_pool["delta_pp"] >= float(crit["general_retention_floor_pp"])),
        "disaster_cells>=" + str(crit["disaster_cell_floor_pp"]):
            bool(disaster_pool["delta_pp"] >= float(crit["disaster_cell_floor_pp"]))
            and all(by_style[s]["delta_pp"] >= float(crit["disaster_cell_floor_pp"])
                    for s in disaster_styles if s in by_style),
        "elixir_avg>=" + str(crit["elixir_avg_min"]):
            bool(cand_elx["avg_el"] >= float(crit["elixir_avg_min"])),
        "under_3_el_rate<=" + str(crit["under_3_el_rate_max"]):
            bool(cand_elx["under_3_el_rate"] <= float(crit["under_3_el_rate_max"])),
        "usage_gate": bool(not usage_failures),
        "nan_trips<=" + str(crit["nan_trips_max"]):
            bool(nan_total is None or nan_total <= int(crit["nan_trips_max"])),
    }
    passed = bool(all(checks.values()))
    result = {
        "task": "Task22 Step6 paired gate eval",
        "gate_file": "gate.json", "candidate": cand_abs,
        "candidate_sha256": _sha256(Path(cand_abs)),
        "base_checkpoint": base_ckpt,
        "n_specs": len(specs), "rows_base": len(base_rows), "rows_cand": len(cand_rows),
        "start_failures": int(len(specs) * 2 - len(rows)),
        "pooled_paired": pooled,
        "by_style": by_style,
        "disaster_pool": disaster_pool, "general_pool": general_pool,
        "elixir_candidate": cand_elx, "elixir_base": base_elx,
        "usage_failures": usage_failures,
        "nan_trips_total_training": nan_total,
        "checks": checks,
        "pass": passed,
        "ready_for_live_exam": passed,
        "live_flag_mismatch": False,
        "note": "bridge eval fully live-matched (SyncedFirstLightBridge gate0.5 anti-leak40 bd0 hero off)",
        "elapsed_s": round(time.monotonic() - t0, 1),
        "git_head": _git("rev-parse", "HEAD"),
        "git_diff_sha16": hashlib.sha256(_git("diff").encode()).hexdigest()[:16],
    }
    out_path = out_dir / "gate_result.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if passed:
        shutil.copyfile(cand_abs, out_dir / "best_blue.pt")
        result["promoted_best_blue_pt"] = str(out_dir / "best_blue.pt")
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"[eval-gate] pooled Δ={pooled['delta_pp']}pp CI90={pooled['ci90']} "
          f"disaster Δ={disaster_pool['delta_pp']}pp general Δ={general_pool['delta_pp']}pp "
          f"el={cand_elx['avg_el']} <3={cand_elx['under_3_el_rate']} "
          f"PASS={passed} -> {out_path}", flush=True)
    return 0


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

def run_train(args: argparse.Namespace, out_dir: Path) -> int:
    t_all = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    smoke = bool(args.smoke)
    updates = 2 if smoke else int(args.updates)
    lanes = 8 if smoke else int(args.lanes)
    eval_every = 2 if smoke else int(args.eval_every)
    max_sim_seconds = 60.0 if smoke else float(args.max_sim_seconds)
    max_minutes = 15.0 if smoke else float(args.max_minutes)
    gen_pd, dis_pd = (1, 1) if smoke else (2, 4)
    device = args.device if (args.device != "mps" or torch.backends.mps.is_available()) else "cpu"
    gy_weight, gy_flag, gy_source = _resolve_gy(args, out_dir)
    if args.flag_gy_sim_artifact:
        gy_flag = True

    base_path = Path(args.base_ckpt)
    config: dict[str, Any] = {
        "task": "Task22 OT-targeted",
        "smoke": smoke,
        "base_checkpoint": str(base_path),
        "base_sha256": _sha256(base_path) if base_path.is_file() else None,
        "out_dir": str(out_dir),
        "updates": updates, "lanes": lanes, "eval_every": eval_every,
        "max_sim_seconds": max_sim_seconds, "max_minutes": max_minutes,
        "kl_coef": float(args.kl_coef), "kl_floor": float(args.kl_floor),
        "lr_heads": float(args.lr_heads), "lr_gate": float(args.lr_gate),
        "lr_lstm": 1.5e-6 if args.owner_unfreeze_lstm else 0.0,
        "owner_unfreeze_lstm": bool(args.owner_unfreeze_lstm),
        "scenario_mix": SCENARIO_MIX,
        "archetype_weights": {**ARCH_WEIGHT_BASE, "Graveyard": gy_weight},
        "gy_weight_source": gy_source, "flag_gy_sim_artifact": bool(gy_flag),
        "client": args.client, "device": device,
        "train_seed_base": TRAIN_SEED_BASE, "eval_seed_base": EVAL_SEED_BASE,
        "live_flags": {"gate_bias": float(args.gate_bias),
                       "anti_leak_ticks": int(args.anti_leak_ticks),
                       "bridge_defense_ticks": int(args.bridge_defense_ticks),
                       "commit_sync": "lockstep immediate step (rollouts); SyncedFirstLightBridge (gate eval)",
                       "hero": "off"},
        "live_flag_mismatch": True,
        "live_flag_mismatch_reason": "anti-leak/bridge-defense bridge guards absent in "
                                     "finetune lockstep rollouts; gate eval (--eval-gate) "
                                     "is fully live-matched. best_blue.pt NOT promoted "
                                     "from training evals.",
        "git_head": _git("rev-parse", "HEAD"),
        "git_diff_sha16": hashlib.sha256(_git("diff").encode()).hexdigest()[:16],
        "deck_pool": sorted(DECK_POOL.keys()),
    }
    fp = {k: config[k] for k in ("base_sha256", "updates", "lanes", "eval_every",
                                 "kl_coef", "kl_floor", "lr_heads", "lr_gate",
                                 "owner_unfreeze_lstm", "scenario_mix",
                                 "archetype_weights", "client")}
    fp_path = out_dir / ("smoke_fingerprint.json" if smoke else "train_fingerprint.json")
    rows_path = out_dir / ("smoke_rows.jsonl" if smoke else "train_rows.jsonl")
    (out_dir / ("smoke_train_config.json" if smoke else "train_config.json")).write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"[ot22] CONFIG smoke={smoke} updates={updates} lanes={lanes} "
          f"gy_weight={gy_weight} ({gy_source}) device={device} "
          f"lstm_unfreeze={args.owner_unfreeze_lstm}", flush=True)

    tpl = torch.load(base_path, map_location="cpu", weights_only=False)
    blue_sd = tpl["model_state_dict"]
    model = fe.load_model(device, blue_sd)
    anchor = fe.load_model(device, blue_sd)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)
    opp_models = _load_opp_models(device)
    print(f"[ot22] opp models: {sorted(opp_models.keys())}", flush=True)

    fe.freeze_trunk(model)
    gate_params = [p for n, p in model.named_parameters() if n.startswith("gate_head.")]
    other_actor_params = [p for n, p in model.named_parameters()
                          if fe.is_head_param(n) and not fe.is_value_param(n)
                          and not n.startswith("gate_head.")]
    value_params = [p for n, p in model.named_parameters() if fe.is_value_param(n)]
    lstm_params: list[Any] = []
    if args.owner_unfreeze_lstm:
        lstm_params = [p for n, p in model.named_parameters() if n.startswith("lstm_core")]
        for p in lstm_params:
            p.requires_grad_(True)
    for p in gate_params + other_actor_params + value_params:
        p.requires_grad_(True)
    actor_params = gate_params + other_actor_params + (lstm_params if lstm_params else [])
    opt_groups = [{"params": other_actor_params, "lr": float(args.lr_heads)},
                  {"params": gate_params, "lr": float(args.lr_gate)}]
    if lstm_params:
        opt_groups.append({"params": lstm_params, "lr": 1.5e-6})
    opt_actor = torch.optim.Adam(opt_groups)
    opt_critic = torch.optim.Adam(value_params, lr=5.0e-5)

    # Resume (per-update jsonl, fingerprint-guarded; weights from last eval ckpt)
    history = _load_rows(rows_path) if not smoke else []
    resume_from = 0
    if history and fp_path.is_file():
        try:
            prev_fp = json.loads(fp_path.read_text(encoding="utf-8"))["fingerprint"]
        except Exception:
            prev_fp = None
        if prev_fp != fp:
            stale = out_dir / f"train_rows_stale_{int(time.time())}.jsonl"
            rows_path.replace(stale)
            history = []
            print(f"[ot22] fingerprint mismatch; archived rows -> {stale}", flush=True)
    if history and not smoke:
        done_upds = [int(r["update"]) for r in history]
        resume_from = max(done_upds)
        ckpt_path = out_dir / f"upd_{resume_from:03d}.pt"
        if resume_from % eval_every != 0 or not ckpt_path.is_file():
            # fall back to latest eval-boundary checkpoint present
            cands = sorted(out_dir.glob("upd_*.pt"))
            if cands:
                resume_from = int(cands[-1].stem.split("_")[1])
                ckpt_path = cands[-1]
                history = [r for r in history if int(r["update"]) <= resume_from]
                rows_path.write_text("".join(json.dumps(r) + "\n" for r in history),
                                     encoding="utf-8")
            else:
                resume_from = 0
                history = []
        if resume_from > 0:
            d = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model.load_state_dict(d["model_state_dict"])
            print(f"[ot22] resumed weights from {ckpt_path} (update {resume_from}); "
                  f"optimizer re-initialized", flush=True)
    if not smoke:
        fp_path.write_text(json.dumps({"fingerprint": fp, "config": config}, indent=2) + "\n",
                           encoding="utf-8")

    def _record(rec: dict[str, Any]) -> None:
        history.append(rec)
        with rows_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()

    deck_counts: Counter = Counter()
    scenario_counts: Counter = Counter()
    for r in history:
        deck_counts.update({k: int(v) for k, v in (r.get("deck_counts") or {}).items()})
        scenario_counts.update({k: int(v) for k, v in (r.get("scenario_counts") or {}).items()})
    rng = random.Random(20261225)
    kl_coef = float(args.kl_coef)
    eval_rows: list[dict[str, Any]] = []
    for r in history:
        if "eval" in r:
            eval_rows.append(r["eval"])

    ev0 = _eval_suites(model, opp_models, args.client, device, max_sim_seconds,
                       general_per_deck=gen_pd, disaster_per_deck=dis_pd,
                       gate_bias=float(args.gate_bias))
    base_gen = float(ev0["suite_general"]["wr"])
    base_dis = float(ev0["suite_disaster"]["wr"])
    ev0_row = {"update": resume_from, "checkpoint": f"base@{resume_from}", "kl": 0.0, **ev0}
    if not any(e.get("update") == resume_from and "suite_general" in e for e in eval_rows):
        eval_rows.append(ev0_row)
    print(f"  [eval @{resume_from}] general={base_gen*100:.1f}% disaster={base_dis*100:.1f}% "
          f"el={ev0['suite_general']['avg_el']} <3={ev0['suite_general']['under_3_el_rate']*100:.1f}%",
          flush=True)

    best_eligible: dict[str, Any] | None = None
    collapse_streak = 0
    aborted = False
    abort_reason: str | None = None
    nan_trips_total = 0
    time_cap_s = float(max_minutes) * 60.0

    for upd in range(resume_from + 1, updates + 1):
        if time.monotonic() - t_all >= time_cap_s:
            print(f"  [time cap] {max_minutes}m at upd {upd-1}", flush=True)
            if not smoke:
                abort_reason = "time_cap"
                aborted = True
            break
        telemetry: dict[int, dict[str, Any]] = {}
        dc_before = Counter(deck_counts)
        sc_before = Counter(scenario_counts)
        specs = _build_rollout_specs(upd, lanes, args.client, rng, gy_weight,
                                     deck_counts, scenario_counts, opp_models, telemetry)
        t0 = time.perf_counter()
        rollout_lanes = fe._lockstep_games(
            model, agent_mode="sample", agent_gate_bias=float(args.gate_bias),
            opp_gate_bias=float(args.gate_bias), capture=True, opp_models=opp_models,
            specs=specs, device=device, decision_ms=500,
            max_sim_seconds=max_sim_seconds, anchor_model=anchor, anchor_shared=True,
            cache_encoded=True, trunk_dtype=None,
        )
        wins = sum(1 for l in rollout_lanes if l.get("won"))
        # scenario verification from telemetry
        init_min_ot = None
        reg_ok = 0
        reg_total = 0
        for s in specs:
            tk = int(s["telemetry_key"])
            rec_t = telemetry.get(tk) or {}
            it = rec_t.get("init_tick", -1)
            if s["scenario"] == "ot_sudden_death":
                init_min_ot = it if init_min_ot is None else min(init_min_ot, it)
            elif s["scenario"] == "regulation_closing":
                reg_total += 1
                thp = rec_t.get("init_tower_hp") or []
                seat = int(s["seat"])
                opp_thp = thp[1 - seat] if len(thp) == 2 else []
                low_ok = any(0 < int(v) <= 1500 for v in opp_thp[1:3]) if len(opp_thp) >= 3 else False
                if 3300 <= int(it) <= 3599 and low_ok:
                    reg_ok += 1
        episodes = fe.episodes_from_lanes(rollout_lanes)
        roll_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        anchor_cache = fe._anchor_cache_from_captures(episodes)
        if anchor_cache is None:
            anchor_cache = fe.replay_anchor_cache5(anchor, episodes, device, 128)
        met = fe.ppo_update4(
            model, episodes, opt_actor, opt_critic, anchor_cache,
            device=device, warmup=False, actor_params=actor_params,
            value_params=value_params, chunk=128, kl_coef=kl_coef, ent_coef=0.0,
            gamma=0.9997, lam=0.98, normalize_adv=False, max_epochs=2,
            anchor_gate_abort=0.14, anchor_cand_abort=0.12, anchor_target_abort=0.14,
            use_cached_trunk=True,
        )
        upd_s = time.perf_counter() - t1
        max_kl = max_anchor_kl(met)
        nan_trips = int(met.get("nan_trips", 0))
        nan_trips_total += nan_trips
        kl_coef = adapt_kl(kl_coef, max_kl, kl_floor=float(args.kl_floor))

        rec: dict[str, Any] = {
            "update": upd,
            "rollout_wr": round(wins / max(1, len(rollout_lanes)), 4),
            "kl": round(float(max_kl), 6),
            "nan_count": nan_trips,
            "time_sec": round(roll_s + upd_s, 1),
            "deck_counts": {k: deck_counts[k] - dc_before.get(k, 0) for k in deck_counts},
            "scenario_counts": {k: scenario_counts[k] - sc_before.get(k, 0)
                                for k in scenario_counts},
            "ot_init_tick_min": init_min_ot,
            "reg_verified": f"{reg_ok}/{reg_total}",
        }
        print(f"  upd {upd:2d}/{updates}: roll={wins}/{len(rollout_lanes)} "
              f"({rec['rollout_wr']*100:.1f}%) kl={max_kl:.5f} nan={nan_trips} "
              f"ot_min_tick={init_min_ot} reg={reg_ok}/{reg_total} ({rec['time_sec']:.1f}s)",
              flush=True)
        if nan_trips > 0:
            rec["eval"] = None
            _record(rec)
            aborted, abort_reason = True, f"nan_trips={nan_trips} at upd {upd}"
            print(f"  [abort] {abort_reason}", flush=True)
            break

        if upd % eval_every == 0 or upd == updates:
            cname = f"upd_{upd:03d}.pt"
            _save_ckpt(model, tpl, out_dir / cname, {"update": upd, "kl": float(max_kl)})
            ev = _eval_suites(model, opp_models, args.client, device, max_sim_seconds,
                              general_per_deck=gen_pd, disaster_per_deck=dis_pd,
                              gate_bias=float(args.gate_bias))
            ev_row = {"update": upd, "checkpoint": cname, "kl": round(float(max_kl), 6), **ev}
            gen, dis = ev["suite_general"], ev["suite_disaster"]
            eligible = bool(gen["avg_el"] >= 5.45 and gen["under_3_el_rate"] <= 0.145
                            and gen["wr"] >= base_gen - 0.035
                            and dis["wr"] >= base_dis - 0.05)
            ev_row["eligible_for_best"] = eligible
            ev_row["note"] = ("training-eval eligibility only; best_blue.pt promotion "
                              "requires Step-6 bridge gate PASS")
            eval_rows.append(ev_row)
            rec["eval"] = ev_row
            print(f"  >>> [eval @{upd}] general={gen['wr']*100:.1f}% disaster={dis['wr']*100:.1f}% "
                  f"el={gen['avg_el']} <3={gen['under_3_el_rate']*100:.1f}% elig={eligible}", flush=True)
            if eligible:
                key = (dis["wr"], gen["wr"], gen["net_dmg"])
                if best_eligible is None or key > (best_eligible["suite_disaster"]["wr"],
                                                   best_eligible["suite_general"]["wr"],
                                                   best_eligible["suite_general"]["net_dmg"]):
                    best_eligible = ev_row
            _record(rec)
            if not smoke and upd == 20 and max_kl < 0.003:
                aborted, abort_reason = True, f"frozen-policy KL={max_kl:.5f} at upd 20"
                print(f"  [abort] {abort_reason}", flush=True)
                break
            if gen["avg_el"] < 5.20 or gen["under_3_el_rate"] > 0.165:
                collapse_streak += 1
                if collapse_streak >= 2:
                    aborted, abort_reason = True, f"elixir collapse at upd {upd}"
                    print(f"  [abort] {abort_reason}", flush=True)
                    break
            else:
                collapse_streak = 0
        else:
            _record(rec)

    total_lanes = sum(scenario_counts.values())
    fractions = {k: round(scenario_counts.get(k, 0) / max(1, total_lanes), 4)
                 for k in SCENARIO_MIX}
    frac_ok = all(abs(fractions[k] - SCENARIO_MIX[k]) <= 0.10 for k in SCENARIO_MIX)
    ot_ticks = [r.get("ot_init_tick_min") for r in history if r.get("ot_init_tick_min") is not None]
    ot_ok = bool(ot_ticks) and min(ot_ticks) >= 3600
    reg_verifs = [r.get("reg_verified") for r in history if r.get("reg_verified")]
    report: dict[str, Any] = {
        "task": "Task22 OT-targeted" + (" smoke" if smoke else ""),
        "config": config,
        "evals": eval_rows,
        "deck_counts": dict(deck_counts),
        "scenario_counts": dict(scenario_counts),
        "scenario_fractions": fractions,
        "scenario_fractions_within_10pp": bool(frac_ok),
        "ot_init_tick_min_overall": (min(ot_ticks) if ot_ticks else None),
        "ot_verified": bool(ot_ok),
        "reg_verified": reg_verifs,
        "updates_completed": (max([int(r["update"]) for r in history]) if history else 0),
        "nan_trips_total": int(nan_trips_total),
        "aborted": bool(aborted),
        "abort_reason": abort_reason,
        "best_eligible_training_eval": best_eligible,
        "live_flag_mismatch": True,
        "best_blue_promoted": False,
        "best_blue_note": "promotion only via --eval-gate PASS (gate.json)",
        "history": history,
        "elapsed_seconds": round(time.monotonic() - t_all, 1),
        "git_head": _git("rev-parse", "HEAD"),
    }
    if smoke:
        passed = bool(frac_ok and ot_ok and nan_trips_total == 0 and not aborted
                      and all(r.split("/")[0] == r.split("/")[1]
                              for r in reg_verifs if "/" in str(r)))
        report["smoke_pass"] = passed
        out_json = out_dir / "smoke_report.json"
    else:
        out_json = out_dir / "report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_json} in {time.monotonic() - t_all:.1f}s "
          f"fractions={fractions} ot_ok={ot_ok} aborted={aborted}", flush=True)
    if smoke:
        return 0 if report.get("smoke_pass") else 2
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hog26.train_ot_targeted")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--gy-audit", action="store_true")
    ap.add_argument("--eval-gate", action="store_true")
    ap.add_argument("--base-ckpt", default=str(BASE_CKPT_DEFAULT))
    ap.add_argument("--out-dir", default=str(OUT_DIR_DEFAULT))
    ap.add_argument("--candidate", default=None,
                    help="eval-gate candidate ckpt (default: best_blue.pt or latest upd_*.pt)")
    ap.add_argument("--updates", type=int, default=60)
    ap.add_argument("--lanes", type=int, default=12)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--max-minutes", type=float, default=240.0)
    ap.add_argument("--max-sim-seconds", type=float, default=fe.DEFAULT_MAX_SIM_SECONDS)
    ap.add_argument("--kl-coef", type=float, default=0.03)
    ap.add_argument("--kl-floor", type=float, default=0.02)
    ap.add_argument("--lr-heads", type=float, default=2.5e-5)
    ap.add_argument("--lr-gate", type=float, default=6.0e-6)
    ap.add_argument("--gate-bias", type=float, default=0.5)
    ap.add_argument("--anti-leak-ticks", type=int, default=40)
    ap.add_argument("--bridge-defense-ticks", type=int, default=0)
    ap.add_argument("--gy-weight", type=float, default=None)
    ap.add_argument("--flag-gy-sim-artifact", action="store_true")
    ap.add_argument("--owner-unfreeze-lstm", action="store_true")
    ap.add_argument("--client", default=DEFAULT_CLIENT)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--gate-n", type=int, default=300)
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    if args.gy_audit:
        return run_gy_audit(args, out_dir)
    if args.eval_gate:
        return run_eval_gate(args, out_dir)
    return run_train(args, out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
