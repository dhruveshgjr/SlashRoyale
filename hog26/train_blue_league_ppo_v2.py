"""Task 16C: Unblocked Blue League PPO (AlphaStar f_var + 2-Step Curriculum + Fast-Fail Gate).

Fixes the 3 concrete blockers from Task 16B (KL=0.00095, 61% games wasted on 0%-WR
Graveyard/Log Bait, slow 275s/upd at lanes=24) in one decisive frozen-trunk League PPO
run starting from artifacts/Everlight_stageC3_tight/upd_012.pt:
  - Throughput: default --lanes 12 (vs 24 in 16B) to stay <= ~150s/upd on MPS.
  - Rollout opponent mix (ShuffleMode.INDEPENDENT, decision_ms=500):
      * 55% Targeted Exploiter League (75% last_red / 25% best_red; sample Red):
          - AlphaStar variance weighting: w_i * (1 - w_i) + 0.05
          - 2-step winnable curriculum:
              * graveyard & log_bait start 'easy' (Red [6000, 5000] elixir)
              * sparky & goblin_drill start 'normal' (Red [6000, 6000] elixir)
              * Auto-promote easy -> normal at EMA WR >= 0.45 (>=20 games), reset EMA=0.25
              * Auto-demote normal -> easy at EMA WR < 0.10 (>=30 games), reset EMA=0.25
      * 25% General Pressure (v80 + elixir_milli=[6000, 7000], other 12 boss decks)
      * 20% Anti-Forgetting Anchor (plain v80 [6000, 6000], all 16 boss decks)
  - Optimizer:
      * KL anchor to frozen stageC3_upd012: kl_coef=0.025, floor=0.015
      * Differential LRs: heads lr=3e-5, gate_head lr=8e-6; trunk/LSTM frozen
  - Mandatory Fast-Fail Kill Switches:
      * Frozen-policy kill switch at upd 20: abort if max_kl < 0.003
      * Elixir-collapse kill switch: abort on 2 consecutive evals with
        Suite B avg_el < 5.15 OR Suite B <3 el > 17.0%
  - Two-Suite Stochastic Eval (@0, @20, @40, @60, @80; ShuffleMode.INDEPENDENT, seed_base=16000):
      * Suite A (n=32): 8 games/deck vs last_red.pt exploiters at PLAIN [6000, 6000] elixir
      * Suite B (n=32): 2 games/deck vs v80 + elixir+1 across all 16 boss decks

Outputs:
  - artifacts/blue_league_r2/upd_020.pt, upd_040.pt, upd_060.pt, upd_080.pt
  - artifacts/blue_league_r2/best_blue.pt
  - artifacts/blue_league_r2/report.json

Usage:
    # Fast 2-update smoke test
    .venv/bin/python -m hog26.train_blue_league_ppo_v2 --smoke --device mps

    # Full run (80 updates, 180 min hard cap)
    caffeinate -i .venv/bin/python -m hog26.train_blue_league_ppo_v2 --device mps
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

import hog26.finetune_everlight as fe
from hog26.diag_red_handicap import _make_handicap_mutator
from hog26.eval_league4 import V80_CKPT, _tower_hp_sum
from hog26.league4_sim import DEFAULT_CLIENT, HOG26_HERO_IG, LEAGUE4_BOSS_DECKS, DeckSpec, make_league4_env
from hog26.stageC_league4 import adapt_kl, max_anchor_kl
from hog26.train_red_exploiters import DECK_MAP

ROOT = fe.ROOT
BLUE_INIT = ROOT / "artifacts" / "Everlight_stageC3_tight" / "upd_012.pt"
RED_ROOT = ROOT / "artifacts" / "red_exploiters"
OUT_DIR = ROOT / "artifacts" / "blue_league_r2"

EXPLOITER_ALIASES = ("goblin_drill", "graveyard", "log_bait", "sparky")
EXPLOITER_DECKS = {DECK_MAP[a]: a for a in EXPLOITER_ALIASES}
OTHER_12_DECKS = tuple(k for k in LEAGUE4_BOSS_DECKS if k not in EXPLOITER_DECKS)
ALL_16_DECKS = tuple(LEAGUE4_BOSS_DECKS.keys())

# Initial EMA Blue WR from Task 16B.
INIT_PFSP_WR = {
    "graveyard": 0.10,
    "log_bait": 0.12,
    "sparky": 0.25,
    "goblin_drill": 0.45,
}

# 2-step winnable curriculum initial stages.
INIT_CURRICULUM_STAGE = {
    "graveyard": "easy",
    "log_bait": "easy",
    "sparky": "normal",
    "goblin_drill": "normal",
}


class _TelemetryEnv:
    """Thin proxy around ClashParallelEnv recording exact Blue elixir & HP delta."""

    def __init__(self, inner: Any, seat: int, bucket: dict[int, dict[str, float]], key: int) -> None:
        self._inner = inner
        self._seat = int(seat)
        self._opp = 1 - int(seat)
        self._bucket = bucket
        self._key = int(key)
        self._rec = {"el_sum": 0.0, "ticks": 0.0, "lt3": 0.0, "hp0_me": -1.0, "hp0_opp": -1.0, "net_dmg": 0.0}
        self._bucket[self._key] = self._rec

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        out = self._inner.reset(*args, **kwargs)
        st = self._inner.battle_state
        self._rec["hp0_me"] = float(_tower_hp_sum(st, self._seat))
        self._rec["hp0_opp"] = float(_tower_hp_sum(st, self._opp))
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
                (self._rec["hp0_opp"] - float(_tower_hp_sum(st2, self._opp)))
                - (self._rec["hp0_me"] - float(_tower_hp_sum(st2, self._seat)))
            )
        return out


def _pfsp_weights_fvar(ema_wr: dict[str, float]) -> dict[str, float]:
    """AlphaStar variance weighting: w_i * (1 - w_i) + 0.05."""
    raw = {a: float(ema_wr[a]) * (1.0 - float(ema_wr[a])) + 0.05 for a in EXPLOITER_ALIASES}
    tot = sum(raw.values())
    return {a: raw[a] / tot for a in EXPLOITER_ALIASES}


def _make_env(
    blue: DeckSpec,
    red: DeckSpec,
    opp_seat: int,
    client: str,
    dms: int,
    opp_elixir_delta: float,
    telemetry: dict[int, dict[str, float]] | None = None,
    tkey: int = 0,
) -> Any:
    from royalegym.protocol import ShuffleMode

    env = make_league4_env(blue, red, client=client, command_delay_ticks=20, decision_ms=dms)
    if abs(float(opp_elixir_delta)) > 1e-9:
        env.state_mutator = _make_handicap_mutator(env.state_mutator, opp_seat, "start_elixir", float(opp_elixir_delta))
        env.state_mutator.shuffle = ShuffleMode.INDEPENDENT
    elif hasattr(env, "state_mutator") and env.state_mutator is not None and hasattr(env.state_mutator, "shuffle"):
        env.state_mutator.shuffle = ShuffleMode.INDEPENDENT
    if telemetry is not None:
        return _TelemetryEnv(env, 1 - opp_seat, telemetry, tkey)
    return env


def _build_rollout_specs(
    upd: int,
    lanes: int,
    client: str,
    ema_wr: dict[str, float],
    curriculum_stage: dict[str, str],
    rng: random.Random,
    deck_counts: Counter,
    stage_game_counts: Counter,
    seed_base: int = 800000,
) -> list[dict[str, Any]]:
    weights = _pfsp_weights_fvar(ema_wr)
    w_list = [weights[a] for a in EXPLOITER_ALIASES]
    specs: list[dict[str, Any]] = []
    for i in range(lanes):
        u = rng.random()
        seat = (i + upd) % 2
        opp_seat = 1 - seat
        if u < 0.55:
            alias = rng.choices(EXPLOITER_ALIASES, weights=w_list, k=1)[0]
            boss_name = DECK_MAP[alias]
            variant = "last" if rng.random() < 0.75 else "best"
            policy_key = f"{alias}_{variant}"
            stage = curriculum_stage[alias]
            opp_elixir_delta = -1.0 if stage == "easy" else 0.0
            deck_counts[alias] += 1
            stage_game_counts[(alias, stage)] += 1
        elif u < 0.80:
            boss_name = rng.choice(OTHER_12_DECKS)
            policy_key = "v80"
            opp_elixir_delta = 1.0
            stage = "pressure_e1"
        else:
            boss_name = rng.choice(ALL_16_DECKS)
            policy_key = "v80"
            opp_elixir_delta = 0.0
            stage = "anchor"

        boss_spec = LEAGUE4_BOSS_DECKS[boss_name]
        blue_deck = HOG26_HERO_IG if seat == 0 else boss_spec
        red_deck = boss_spec if seat == 0 else HOG26_HERO_IG

        def _factory(
            dms: int,
            _b: DeckSpec = blue_deck,
            _r: DeckSpec = red_deck,
            _os: int = opp_seat,
            _cl: str = client,
            _ed: float = opp_elixir_delta,
        ):
            return _make_env(_b, _r, _os, _cl, dms, _ed)

        specs.append({
            "policy_key": policy_key,
            "opp_kind": f"{policy_key}:{boss_name}:{stage}",
            "dname": boss_name,
            "deck_pair": [list(blue_deck.cards), list(red_deck.cards)],
            "seat": seat,
            "decision_ms": 500,
            "seed": seed_base + upd * 100 + i,
            "env_factory": _factory,
        })
    return specs


def _run_suite_eval(
    blue_model: torch.nn.Module,
    opp_models: dict[str, torch.nn.Module],
    specs: list[dict[str, Any]],
    telemetry: dict[int, dict[str, float]],
    device: str,
    max_sim_seconds: float,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    blue_model.eval()
    lanes = fe._lockstep_games(
        blue_model,
        agent_mode="greedy",
        agent_gate_bias=0.50,
        opp_gate_bias=0.50,
        capture=False,
        opp_models=opp_models,
        specs=specs,
        device=device,
        decision_ms=500,
        max_sim_seconds=max_sim_seconds,
        anchor_model=None,
        anchor_shared=False,
        cache_encoded=False,
        trunk_dtype=None,
    )
    wins = sum(1 for l in lanes if l.get("won"))
    n = max(1, len(lanes))
    fb_sum = sum(int(l["plays"].get("Fireball", 0)) for l in lanes)
    el_sum = sum(telemetry[i]["el_sum"] for i in range(len(lanes)) if i in telemetry)
    ticks_sum = sum(telemetry[i]["ticks"] for i in range(len(lanes)) if i in telemetry)
    lt3_sum = sum(telemetry[i]["lt3"] for i in range(len(lanes)) if i in telemetry)
    net_sum = sum(telemetry[i]["net_dmg"] for i in range(len(lanes)) if i in telemetry)

    by_deck: dict[str, list[int]] = defaultdict(list)
    for i, l in enumerate(lanes):
        by_deck[str(specs[i]["dname"])].append(1 if l.get("won") else 0)
    per_deck = {
        EXPLOITER_DECKS.get(d, d): {"n": len(ws), "wins": sum(ws), "wr": round(sum(ws) / max(1, len(ws)), 4)}
        for d, ws in sorted(by_deck.items())
    }
    return (
        {
            "n_games": len(lanes),
            "wins": wins,
            "losses": len(lanes) - wins,
            "wr": round(wins / n, 4),
            "avg_el": round(el_sum / max(1.0, ticks_sum), 3),
            "under_3_el_rate": round(lt3_sum / max(1.0, ticks_sum), 4),
            "net_dmg": round(net_sum / n, 1),
            "fb_per_game": round(fb_sum / n, 2),
        },
        per_deck,
    )


def _eval_dual_suite(
    blue_model: torch.nn.Module,
    opp_models: dict[str, torch.nn.Module],
    client: str,
    device: str,
    *,
    suite_a_per_deck: int = 8,
    suite_b_per_deck: int = 2,
    seed_base: int = 16000,
    max_sim_seconds: float = fe.DEFAULT_MAX_SIM_SECONDS,
) -> dict[str, Any]:
    # Suite A: Exploiter Suite (always PLAIN [6000, 6000] elixir, last_red.pt exploiters).
    tel_a: dict[int, dict[str, float]] = {}
    specs_a: list[dict[str, Any]] = []
    idx = 0
    for alias in EXPLOITER_ALIASES:
        boss_name = DECK_MAP[alias]
        boss_spec = LEAGUE4_BOSS_DECKS[boss_name]
        for j in range(suite_a_per_deck):
            seat = j % 2
            opp_seat = 1 - seat
            b_d = HOG26_HERO_IG if seat == 0 else boss_spec
            r_d = boss_spec if seat == 0 else HOG26_HERO_IG
            k = idx

            def _fa(dms: int, _b: DeckSpec = b_d, _r: DeckSpec = r_d, _os: int = opp_seat, _k: int = k):
                return _make_env(_b, _r, _os, client, dms, 0.0, telemetry=tel_a, tkey=_k)

            specs_a.append({
                "policy_key": f"{alias}_last",
                "opp_kind": f"{alias}_last:{boss_name}",
                "dname": boss_name,
                "deck_pair": [list(b_d.cards), list(r_d.cards)],
                "seat": seat,
                "decision_ms": 500,
                "seed": seed_base + k,
                "env_factory": _fa,
            })
            idx += 1

    # Suite B: 16-Deck General Anchor (v80 + elixir+1).
    tel_b: dict[int, dict[str, float]] = {}
    specs_b: list[dict[str, Any]] = []
    idx = 0
    for boss_name in ALL_16_DECKS:
        boss_spec = LEAGUE4_BOSS_DECKS[boss_name]
        for j in range(suite_b_per_deck):
            seat = j % 2
            opp_seat = 1 - seat
            b_d = HOG26_HERO_IG if seat == 0 else boss_spec
            r_d = boss_spec if seat == 0 else HOG26_HERO_IG
            k = idx

            def _fb(dms: int, _b: DeckSpec = b_d, _r: DeckSpec = r_d, _os: int = opp_seat, _k: int = k):
                return _make_env(_b, _r, _os, client, dms, 1.0, telemetry=tel_b, tkey=_k)

            specs_b.append({
                "policy_key": "v80",
                "opp_kind": f"v80_e1:{boss_name}",
                "dname": boss_name,
                "deck_pair": [list(b_d.cards), list(r_d.cards)],
                "seat": seat,
                "decision_ms": 500,
                "seed": seed_base + 500 + k,
                "env_factory": _fb,
            })
            idx += 1

    sa, sa_decks = _run_suite_eval(blue_model, opp_models, specs_a, tel_a, device, max_sim_seconds)
    sb, _sb_decks = _run_suite_eval(blue_model, opp_models, specs_b, tel_b, device, max_sim_seconds)
    sa["per_deck"] = {a: sa_decks[a]["wr"] for a in EXPLOITER_ALIASES if a in sa_decks}
    return {"suite_a": sa, "suite_b": sb}


def _save_blue(model: torch.nn.Module, template: dict[str, Any], path: Path, meta: dict[str, Any]) -> None:
    ckpt = dict(template)
    ckpt["model_state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    ckpt["blue_league_meta"] = meta
    torch.save(ckpt, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--updates", type=int, default=80)
    ap.add_argument("--lanes", type=int, default=12)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--max-minutes", type=float, default=180.0)
    ap.add_argument("--max-sim-seconds", type=float, default=fe.DEFAULT_MAX_SIM_SECONDS)
    ap.add_argument("--kl-coef", type=float, default=0.025)
    ap.add_argument("--kl-floor", type=float, default=0.015)
    ap.add_argument("--lr-heads", type=float, default=3.0e-5)
    ap.add_argument("--lr-gate", type=float, default=8.0e-6)
    ap.add_argument("--lr-critic", type=float, default=5.0e-5)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--skip-baseline-eval", action="store_true")
    ap.add_argument("--client", default=DEFAULT_CLIENT)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args(argv)

    t_all = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = args.device if (args.device != "mps" or torch.backends.mps.is_available()) else "cpu"

    if args.smoke:
        args.updates = 2
        args.lanes = 8
        args.eval_every = 2
        args.max_sim_seconds = 60.0
        sa_pd, sb_pd = 1, 1
    else:
        sa_pd, sb_pd = 8, 2

    print(
        f"[blue_league_v2] CONFIG updates={args.updates} lanes={args.lanes} chunk={args.chunk} "
        f"ppo_epochs={args.ppo_epochs} kl_coef={args.kl_coef} kl_floor={args.kl_floor} "
        f"lr_heads={args.lr_heads} lr_gate={args.lr_gate} max_minutes={args.max_minutes} "
        f"device={device} smoke={args.smoke}",
        flush=True,
    )

    # Load trainable Blue (from stageC3_upd012) + frozen KL anchor.
    blue_tpl = torch.load(BLUE_INIT, map_location="cpu", weights_only=False)
    blue_sd = blue_tpl["model_state_dict"]
    model = fe.load_model(device, blue_sd)
    anchor = fe.load_model(device, blue_sd)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    # Load frozen Red opponent pool (4 exploiters x last/best + v80).
    opp_models: dict[str, torch.nn.Module] = {}
    for alias in EXPLOITER_ALIASES:
        for variant in ("last", "best"):
            ckpt_p = RED_ROOT / alias / f"{variant}_red.pt"
            d = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            m = fe.load_model(device, d["model_state_dict"])
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            opp_models[f"{alias}_{variant}"] = m
    v80_d = torch.load(V80_CKPT, map_location="cpu", weights_only=False)
    v80_m = fe.load_model(device, v80_d["model_state_dict"] if "model_state_dict" in v80_d else v80_d)
    v80_m.eval()
    for p in v80_m.parameters():
        p.requires_grad_(False)
    opp_models["v80"] = v80_m

    # Freeze trunk/LSTM; differential LRs on heads (3e-5) vs gate_head (8e-6).
    fe.freeze_trunk(model)
    gate_params = [p for n, p in model.named_parameters() if n.startswith("gate_head.")]
    other_actor_params = [
        p for n, p in model.named_parameters()
        if fe.is_head_param(n) and not fe.is_value_param(n) and not n.startswith("gate_head.")
    ]
    value_params = [p for n, p in model.named_parameters() if fe.is_value_param(n)]
    for p in gate_params + other_actor_params + value_params:
        p.requires_grad_(True)
    actor_params = gate_params + other_actor_params
    opt_critic = torch.optim.Adam(value_params, lr=float(args.lr_critic))
    opt_actor = torch.optim.Adam([
        {"params": other_actor_params, "lr": float(args.lr_heads)},
        {"params": gate_params, "lr": float(args.lr_gate)},
    ])

    ema_wr = dict(INIT_PFSP_WR)
    curriculum_stage = dict(INIT_CURRICULUM_STAGE)
    games_in_stage: dict[str, int] = {a: 0 for a in EXPLOITER_ALIASES}
    stage_transitions: list[dict[str, Any]] = []
    deck_counts: Counter = Counter()
    stage_game_counts: Counter = Counter()
    rng = random.Random(20261223)
    kl_coef = float(args.kl_coef)
    kl_floor = float(args.kl_floor)
    eval_rows: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []

    print(f"[blue_league_v2] INIT ema={ema_wr} stages={curriculum_stage} f_var={ {k: round(v, 3) for k, v in _pfsp_weights_fvar(ema_wr).items()} }", flush=True)

    # Baseline @0 dual-suite eval.
    ev0 = _eval_dual_suite(
        model, opp_models, args.client, device,
        suite_a_per_deck=sa_pd, suite_b_per_deck=sb_pd, max_sim_seconds=args.max_sim_seconds,
    )
    ev0_row = {"update": 0, "checkpoint": "baseline@0", "kl": 0.0, **ev0}
    eval_rows.append(ev0_row)
    baseline_sb_wr = float(ev0["suite_b"]["wr"])
    print(
        f"  [eval @0] A={ev0['suite_a']['wr']*100:.1f}% {ev0['suite_a']['per_deck']} | "
        f"B={ev0['suite_b']['wr']*100:.1f}% el={ev0['suite_b']['avg_el']} "
        f"<3={ev0['suite_b']['under_3_el_rate']*100:.1f}% net={ev0['suite_b']['net_dmg']:+.1f} "
        f"fb={ev0['suite_b']['fb_per_game']}",
        flush=True,
    )

    best_eligible: dict[str, Any] | None = None
    collapse_streak = 0
    stopped_early_collapse = False
    stopped_early_kl_frozen = False
    time_cap_s = float(args.max_minutes) * 60.0

    for upd in range(1, int(args.updates) + 1):
        if time.monotonic() - t_all >= time_cap_s:
            print(f"  [time cap] reached {args.max_minutes}m at upd {upd-1}", flush=True)
            break
        specs = _build_rollout_specs(
            upd, int(args.lanes), args.client, ema_wr, curriculum_stage, rng, deck_counts, stage_game_counts
        )
        t0 = time.perf_counter()
        lanes = fe._lockstep_games(
            model,
            agent_mode="sample",
            agent_gate_bias=0.50,
            opp_gate_bias=0.50,
            capture=True,
            opp_models=opp_models,
            specs=specs,
            device=device,
            decision_ms=500,
            max_sim_seconds=float(args.max_sim_seconds),
            anchor_model=anchor,
            anchor_shared=True,
            cache_encoded=True,
            trunk_dtype=None,
        )
        # Update PFSP EMA win rates & curriculum stages per exploiter deck.
        by_alias: dict[str, list[int]] = defaultdict(list)
        for i, l in enumerate(lanes):
            dn = str(specs[i]["dname"])
            if dn in EXPLOITER_DECKS:
                by_alias[EXPLOITER_DECKS[dn]].append(1 if l.get("won") else 0)
        for a, ws in by_alias.items():
            obs_wr = sum(ws) / len(ws)
            ema_wr[a] = round(0.85 * ema_wr[a] + 0.15 * obs_wr, 4)
            games_in_stage[a] += len(ws)
            # Auto-graduation / demotion.
            if curriculum_stage[a] == "easy" and games_in_stage[a] >= 20 and ema_wr[a] >= 0.45:
                tr = {"update": upd, "deck": a, "from": "easy", "to": "normal", "ema_wr": ema_wr[a], "games_in_stage": games_in_stage[a]}
                stage_transitions.append(tr)
                curriculum_stage[a] = "normal"
                ema_wr[a] = 0.25
                games_in_stage[a] = 0
                print(f"  [curriculum] PROMOTE {a}: easy -> normal at upd {upd} (ema was {tr['ema_wr']:.3f} after {tr['games_in_stage']} games)", flush=True)
            elif curriculum_stage[a] == "normal" and games_in_stage[a] >= 30 and ema_wr[a] < 0.10:
                tr = {"update": upd, "deck": a, "from": "normal", "to": "easy", "ema_wr": ema_wr[a], "games_in_stage": games_in_stage[a]}
                stage_transitions.append(tr)
                curriculum_stage[a] = "easy"
                ema_wr[a] = 0.25
                games_in_stage[a] = 0
                print(f"  [curriculum] DEMOTE {a}: normal -> easy at upd {upd} (ema was {tr['ema_wr']:.3f} after {tr['games_in_stage']} games)", flush=True)

        episodes = fe.episodes_from_lanes(lanes)
        wins = sum(1 for l in lanes if l.get("won"))
        roll_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        anchor_cache = fe._anchor_cache_from_captures(episodes)
        if anchor_cache is None:
            anchor_cache = fe.replay_anchor_cache5(anchor, episodes, device, int(args.chunk))
        met = fe.ppo_update4(
            model,
            episodes,
            opt_actor,
            opt_critic,
            anchor_cache,
            device=device,
            warmup=False,
            actor_params=actor_params,
            value_params=value_params,
            chunk=int(args.chunk),
            kl_coef=kl_coef,
            ent_coef=0.0,
            gamma=0.9997,
            lam=0.98,
            normalize_adv=False,
            max_epochs=int(args.ppo_epochs),
            anchor_gate_abort=0.14,
            anchor_cand_abort=0.12,
            anchor_target_abort=0.14,
            use_cached_trunk=True,
        )
        upd_s = time.perf_counter() - t1
        max_kl = max_anchor_kl(met)
        nan_trips = int(met.get("nan_trips", 0))
        kl_coef = adapt_kl(kl_coef, max_kl, kl_floor=kl_floor)

        rec = {
            "update": upd,
            "rollout_wr": round(wins / max(1, len(lanes)), 4),
            "kl": round(max_kl, 6),
            "kl_coef": round(kl_coef, 5),
            "nan_count": nan_trips,
            "pfsp_ema_wr": dict(ema_wr),
            "curriculum_stage": dict(curriculum_stage),
            "roll_sec": round(roll_s, 1),
            "upd_sec": round(upd_s, 1),
            "time_sec": round(roll_s + upd_s, 1),
        }
        history.append(rec)
        print(
            f"  upd {upd:2d}/{args.updates}: roll={wins}/{len(lanes)} ({rec['rollout_wr']*100:.1f}%) "
            f"kl={max_kl:.5f} kl_c={kl_coef:.4f} nan={nan_trips} stg={curriculum_stage} "
            f"(roll={roll_s:.1f}s upd={upd_s:.1f}s tot={rec['time_sec']:.1f}s)",
            flush=True,
        )

        if nan_trips > 0:
            print(f"  [abort] nan_trips={nan_trips} at upd {upd}", flush=True)
            break

        if upd % int(args.eval_every) == 0 or upd == int(args.updates):
            cname = f"upd_{upd:03d}.pt"
            _save_blue(model, blue_tpl, OUT_DIR / cname, {"update": upd, "kl": max_kl, "stages": dict(curriculum_stage)})
            ev = _eval_dual_suite(
                model, opp_models, args.client, device,
                suite_a_per_deck=sa_pd, suite_b_per_deck=sb_pd, max_sim_seconds=args.max_sim_seconds,
            )
            ev_row = {"update": upd, "checkpoint": cname, "kl": round(max_kl, 6), **ev}
            eval_rows.append(ev_row)
            sa, sb = ev["suite_a"], ev["suite_b"]
            print(
                f"  >>> [eval @{upd}] A={sa['wr']*100:.1f}% {sa['per_deck']} | "
                f"B={sb['wr']*100:.1f}% el={sb['avg_el']} <3={sb['under_3_el_rate']*100:.1f}% "
                f"net={sb['net_dmg']:+.1f} fb={sb['fb_per_game']}",
                flush=True,
            )

            # Elixir health gate for best_blue.pt eligibility.
            eligible = bool(
                sb["avg_el"] >= 5.35
                and sb["under_3_el_rate"] <= 0.15
                and sb["wr"] >= (baseline_sb_wr - 0.04)
            )
            ev_row["eligible_for_best"] = eligible
            if eligible:
                if best_eligible is None or (sa["wr"], sb["wr"], sb["net_dmg"]) > (
                    best_eligible["suite_a"]["wr"],
                    best_eligible["suite_b"]["wr"],
                    best_eligible["suite_b"]["net_dmg"],
                ):
                    best_eligible = ev_row
                    _save_blue(model, blue_tpl, OUT_DIR / "best_blue.pt", ev_row)

            # Mandatory Fast-Fail Kill Switch 1: Frozen-policy at update 20.
            if not args.smoke and upd == 20 and max_kl < 0.003:
                stopped_early_kl_frozen = True
                print(f"  [abort] frozen-policy kill switch: KL={max_kl:.5f} < 0.003 at upd 20!", flush=True)
                break

            # Mandatory Fast-Fail Kill Switch 2: Elixir collapse (2 consecutive evals).
            if sb["avg_el"] < 5.15 or sb["under_3_el_rate"] > 0.17:
                collapse_streak += 1
                if collapse_streak >= 2:
                    stopped_early_collapse = True
                    print(f"  [abort] elixir collapse for 2 consecutive evals at upd {upd}!", flush=True)
                    break
            else:
                collapse_streak = 0

    if best_eligible is None:
        ready = "false"
        best_info = None
    else:
        gain_a = best_eligible["suite_a"]["wr"] - ev0["suite_a"]["wr"]
        drop_b = best_eligible["suite_b"]["wr"] - ev0["suite_b"]["wr"]
        # Task 16C criterion: true if eligible best_blue.pt gains >= +9.4pp (+3 games) on Suite A
        # without breaking Suite B elixir gates (already enforced by eligible=True).
        if gain_a >= 0.09375:
            ready = "true"
        else:
            ready = "false"
        best_info = {
            "update": best_eligible["update"],
            "checkpoint": best_eligible["checkpoint"],
            "suite_a_wr": best_eligible["suite_a"]["wr"],
            "suite_a_gain_pp": round(gain_a * 100.0, 2),
            "suite_b_wr": best_eligible["suite_b"]["wr"],
            "suite_b_delta_pp": round(drop_b * 100.0, 2),
            "suite_b_avg_el": best_eligible["suite_b"]["avg_el"],
            "suite_b_under_3_el_rate": best_eligible["suite_b"]["under_3_el_rate"],
        }

    report = {
        "config": {
            "updates_target": int(args.updates),
            "lanes": int(args.lanes),
            "chunk": int(args.chunk),
            "ppo_epochs": int(args.ppo_epochs),
            "kl_coef_init": float(args.kl_coef),
            "kl_floor": float(args.kl_floor),
            "lr_heads": float(args.lr_heads),
            "lr_gate": float(args.lr_gate),
            "lr_critic": float(args.lr_critic),
            "max_minutes": float(args.max_minutes),
            "device": device,
            "weighting": "alpha_star_f_var",
            "curriculum_init": dict(INIT_CURRICULUM_STAGE),
        },
        "evals": eval_rows,
        "pfsp_deck_sampling_counts": dict(deck_counts),
        "stage_game_counts": {f"{a}:{s}": c for (a, s), c in sorted(stage_game_counts.items())},
        "final_pfsp_ema_wr": ema_wr,
        "final_curriculum_stage": curriculum_stage,
        "stage_transitions": stage_transitions,
        "stopped_early_kl_frozen": stopped_early_kl_frozen,
        "stopped_early_elixir_collapse": stopped_early_collapse,
        "best_blue": best_info,
        "ready_for_live_40": ready,
        "history": history,
        "elapsed_seconds": round(time.monotonic() - t_all, 1),
    }
    out_json = OUT_DIR / ("smoke_report.json" if args.smoke else "report.json")
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_json} in {time.monotonic() - t_all:.1f}s | ready_for_live_40={ready}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
