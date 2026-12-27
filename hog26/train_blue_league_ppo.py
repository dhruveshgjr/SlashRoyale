"""Task 16B: Blue League PPO from stageC3_upd012 vs Task 16A Red Exploiters.

Phase 2 of AlphaStar-style League Training:
  - Init & KL anchor: artifacts/Everlight_stageC3_tight/upd_012.pt (read-only)
  - Rollout opponent mix (ShuffleMode.INDEPENDENT, decision_ms=500):
      * 55% Targeted Exploiter League (plain [6000, 6000], PFSP-weighted over
        goblin_drill / graveyard / log_bait / sparky; 75% last_red / 25% best_red)
      * 25% General Pressure (v80 + elixir_milli=[6000, 7000], other 12 boss decks)
      * 20% Anti-Forgetting Anchor (plain v80 [6000, 6000], all 16 boss decks)
  - Differential LRs: heads lr=8e-6, gate_head lr=2e-6; trunk/LSTM frozen.
  - KL anchor: kl_coef=0.08, floor=0.06.
  - Two-Suite Stochastic Eval (@0, @20, @40, @60, @80; ShuffleMode.INDEPENDENT):
      * Suite A (n=32): 8 games/deck vs last_red.pt exploiters (plain elixir)
      * Suite B (n=32): 2 games/deck vs v80 + elixir+1 across all 16 boss decks
    Tracks exact avg_el, under_3_el_rate, net_dmg, and fb_per_game via a thin
    read-only env telemetry wrapper (no edits to existing files).

Outputs:
  - artifacts/blue_league_r1/upd_020.pt, upd_040.pt, upd_060.pt, upd_080.pt
  - artifacts/blue_league_r1/best_blue.pt
  - artifacts/blue_league_r1/report.json

Usage:
    # Fast 2-update smoke test
    .venv/bin/python -m hog26.train_blue_league_ppo --smoke --device mps

    # Full run (80 updates, 210 min cap)
    caffeinate -i .venv/bin/python -m hog26.train_blue_league_ppo --device mps
"""

from __future__ import annotations

import argparse
import json
import math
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
OUT_DIR = ROOT / "artifacts" / "blue_league_r1"

EXPLOITER_ALIASES = ("goblin_drill", "graveyard", "log_bait", "sparky")
EXPLOITER_DECKS = {DECK_MAP[a]: a for a in EXPLOITER_ALIASES}
OTHER_12_DECKS = tuple(k for k in LEAGUE4_BOSS_DECKS if k not in EXPLOITER_DECKS)
ALL_16_DECKS = tuple(LEAGUE4_BOSS_DECKS.keys())

# Initial EMA Blue rollout WR from Task 16A (1 - Red rollout mean).
INIT_PFSP_WR = {
    "graveyard": 0.13,
    "log_bait": 0.49,
    "sparky": 0.55,
    "goblin_drill": 0.72,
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


def _pfsp_weights(ema_wr: dict[str, float]) -> dict[str, float]:
    raw = {a: (1.0 - float(ema_wr[a])) ** 2 + 0.15 for a in EXPLOITER_ALIASES}
    tot = sum(raw.values())
    return {a: raw[a] / tot for a in EXPLOITER_ALIASES}


def _make_env(blue: DeckSpec, red: DeckSpec, opp_seat: int, client: str, dms: int, elixir_plus1: bool, telemetry: dict[int, dict[str, float]] | None = None, tkey: int = 0) -> Any:
    from royalegym.protocol import ShuffleMode

    env = make_league4_env(blue, red, client=client, command_delay_ticks=20, decision_ms=dms)
    if elixir_plus1:
        env.state_mutator = _make_handicap_mutator(env.state_mutator, opp_seat, "start_elixir", 1.0)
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
    rng: random.Random,
    deck_counts: Counter,
    seed_base: int = 700000,
) -> list[dict[str, Any]]:
    weights = _pfsp_weights(ema_wr)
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
            elixir_plus1 = False
            deck_counts[alias] += 1
        elif u < 0.80:
            boss_name = rng.choice(OTHER_12_DECKS)
            policy_key = "v80"
            elixir_plus1 = True
        else:
            boss_name = rng.choice(ALL_16_DECKS)
            policy_key = "v80"
            elixir_plus1 = False

        boss_spec = LEAGUE4_BOSS_DECKS[boss_name]
        blue_deck = HOG26_HERO_IG if seat == 0 else boss_spec
        red_deck = boss_spec if seat == 0 else HOG26_HERO_IG

        def _factory(dms: int, _b: DeckSpec = blue_deck, _r: DeckSpec = red_deck, _os: int = opp_seat, _cl: str = client, _ep1: bool = elixir_plus1):
            return _make_env(_b, _r, _os, _cl, dms, _ep1)

        specs.append({
            "policy_key": policy_key,
            "opp_kind": f"{policy_key}:{boss_name}",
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
    # Suite A: Exploiter Suite (plain elixir, last_red.pt exploiters).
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
                return _make_env(_b, _r, _os, client, dms, False, telemetry=tel_a, tkey=_k)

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
                return _make_env(_b, _r, _os, client, dms, True, telemetry=tel_b, tkey=_k)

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
    ap.add_argument("--lanes", type=int, default=24)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--max-minutes", type=float, default=210.0)
    ap.add_argument("--max-sim-seconds", type=float, default=fe.DEFAULT_MAX_SIM_SECONDS)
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
        args.max_sim_seconds = 45.0
        sa_pd, sb_pd = 1, 1
    else:
        sa_pd, sb_pd = 8, 2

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

    # Freeze trunk/LSTM; differential LRs on heads (8e-6) vs gate_head (2e-6).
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
    opt_critic = torch.optim.Adam(value_params, lr=5.0e-5)
    opt_actor = torch.optim.Adam([
        {"params": other_actor_params, "lr": 8.0e-6},
        {"params": gate_params, "lr": 2.0e-6},
    ])

    ema_wr = dict(INIT_PFSP_WR)
    deck_counts: Counter = Counter()
    rng = random.Random(20261222)
    kl_coef = 0.08
    kl_floor = 0.06
    eval_rows: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []

    print(f"[blue_league] START updates={args.updates} lanes={args.lanes} device={device} smoke={args.smoke}", flush=True)

    # Baseline @0 dual-suite eval.
    ev0 = _eval_dual_suite(model, opp_models, args.client, device, suite_a_per_deck=sa_pd, suite_b_per_deck=sb_pd, max_sim_seconds=args.max_sim_seconds)
    ev0_row = {"update": 0, "checkpoint": "baseline@0", "kl": 0.0, **ev0}
    eval_rows.append(ev0_row)
    baseline_sb_wr = float(ev0["suite_b"]["wr"])
    print(f"  [eval @0] A={ev0['suite_a']['wr']*100:.1f}% {ev0['suite_a']['per_deck']} | B={ev0['suite_b']['wr']*100:.1f}% el={ev0['suite_b']['avg_el']} <3={ev0['suite_b']['under_3_el_rate']*100:.1f}% net={ev0['suite_b']['net_dmg']:+.1f} fb={ev0['suite_b']['fb_per_game']}", flush=True)

    best_eligible: dict[str, Any] | None = None
    collapse_streak = 0
    stopped_early_collapse = False
    time_cap_s = float(args.max_minutes) * 60.0

    for upd in range(1, int(args.updates) + 1):
        if time.monotonic() - t_all >= time_cap_s:
            print(f"  [time cap] reached {args.max_minutes}m at upd {upd-1}", flush=True)
            break
        specs = _build_rollout_specs(upd, int(args.lanes), args.client, ema_wr, rng, deck_counts)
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
        # Update PFSP EMA win rates per exploiter deck.
        by_alias: dict[str, list[int]] = defaultdict(list)
        for i, l in enumerate(lanes):
            dn = str(specs[i]["dname"])
            if dn in EXPLOITER_DECKS:
                by_alias[EXPLOITER_DECKS[dn]].append(1 if l.get("won") else 0)
        for a, ws in by_alias.items():
            obs_wr = sum(ws) / len(ws)
            ema_wr[a] = round(0.85 * ema_wr[a] + 0.15 * obs_wr, 4)

        episodes = fe.episodes_from_lanes(lanes)
        wins = sum(1 for l in lanes if l.get("won"))
        roll_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        anchor_cache = fe._anchor_cache_from_captures(episodes)
        if anchor_cache is None:
            anchor_cache = fe.replay_anchor_cache5(anchor, episodes, device, 128)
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
            chunk=128,
            kl_coef=kl_coef,
            ent_coef=0.0,
            gamma=0.9997,
            lam=0.98,
            normalize_adv=False,
            max_epochs=2,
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
            "nan_count": nan_trips,
            "pfsp_ema_wr": dict(ema_wr),
            "time_sec": round(roll_s + upd_s, 1),
        }
        history.append(rec)
        print(f"  upd {upd:2d}/{args.updates}: roll={wins}/{len(lanes)} ({rec['rollout_wr']*100:.1f}%) kl={max_kl:.5f} nan={nan_trips} ({rec['time_sec']:.1f}s)", flush=True)

        if nan_trips > 0:
            print(f"  [abort] nan_trips={nan_trips} at upd {upd}", flush=True)
            break

        if upd % int(args.eval_every) == 0 or upd == int(args.updates):
            cname = f"upd_{upd:03d}.pt"
            _save_blue(model, blue_tpl, OUT_DIR / cname, {"update": upd, "kl": max_kl})
            ev = _eval_dual_suite(model, opp_models, args.client, device, suite_a_per_deck=sa_pd, suite_b_per_deck=sb_pd, max_sim_seconds=args.max_sim_seconds)
            ev_row = {"update": upd, "checkpoint": cname, "kl": round(max_kl, 6), **ev}
            eval_rows.append(ev_row)
            sa, sb = ev["suite_a"], ev["suite_b"]
            print(f"  >>> [eval @{upd}] A={sa['wr']*100:.1f}% {sa['per_deck']} | B={sb['wr']*100:.1f}% el={sb['avg_el']} <3={sb['under_3_el_rate']*100:.1f}% net={sb['net_dmg']:+.1f} fb={sb['fb_per_game']}", flush=True)

            # Elixir health gate for best_blue.pt eligibility.
            eligible = bool(
                sb["avg_el"] >= 5.35
                and sb["under_3_el_rate"] <= 0.15
                and sb["wr"] >= (baseline_sb_wr - 0.04)
            )
            ev_row["eligible_for_best"] = eligible
            if eligible:
                if best_eligible is None or (sa["wr"], sb["wr"], sb["net_dmg"]) > (best_eligible["suite_a"]["wr"], best_eligible["suite_b"]["wr"], best_eligible["suite_b"]["net_dmg"]):
                    best_eligible = ev_row
                    _save_blue(model, blue_tpl, OUT_DIR / "best_blue.pt", ev_row)

            # Collapse kill switch (2 consecutive evals).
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
        if gain_a >= 0.10 and drop_b >= -0.03:
            ready = "true"
        elif gain_a >= 0.05 and drop_b >= -0.04:
            ready = "borderline"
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
        "evals": eval_rows,
        "pfsp_deck_sampling_counts": dict(deck_counts),
        "final_pfsp_ema_wr": ema_wr,
        "stopped_early_elixir_collapse": stopped_early_collapse,
        "best_blue": best_info,
        "ready_for_live_40": ready,
        "history": history,
        "elapsed_seconds": round(time.monotonic() - t_all, 1),
    }
    out_json = OUT_DIR / ("smoke_report.json" if args.smoke else "report.json")
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_json} in {time.monotonic() - t_all:.1f}s | ready_for_live_40={ready}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
