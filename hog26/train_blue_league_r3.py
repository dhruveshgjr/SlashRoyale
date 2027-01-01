"""Task 17B: Bridge Spam / PEKKA Recovery + Retention League PPO (blue_league_r3).

Warm-starts & KL-anchors from artifacts/Everlight_blue_league_r2/best_blue.pt
(NOT stageC3!) to recover Bridge Spam / PEKKA counterplay (0-6 live) WITHOUT
forgetting Giant, Sparky, Hog Cycle, Goblin Drill, Mega Knight, or elixir discipline.

Opponent pool (ShuffleMode.INDEPENDENT, decision_ms=500):
  - 35% Bridge Spam / PEKKA Exploiters (l4_ram_ewiz_hut, l4_pekka_bridge from Task 17A;
        75% last_red / 25% best_red; f_var weighting; curriculum safeguard)
  - 25% Retention Exploiters (goblin_drill, sparky, log_bait ONLY — excludes dead GY!)
  - 20% General Pressure (v80 + elixir+1, 13 non-Bridge-Spam boss decks)
  - 20% Anti-Forgetting Anchor (plain v80, all 16 boss decks)

3-Suite Stochastic Eval (@0, @20, @40, @60; ShuffleMode.INDEPENDENT, seed_base=17500):
  - Suite BS (n=16): 8/deck vs Task 17A BS last_red.pt exploiters (sample Red, plain elixir)
  - Suite A  (n=24): 8/deck vs Task 16A drill/sparky/log_bait last_red.pt (sample Red, plain)
  - Suite B  (n=32): 2/deck across all 16 boss decks vs v80 + elixir+1

Outputs:
  - artifacts/Everlight_blue_league_r3/upd_020.pt, upd_040.pt, upd_060.pt
  - artifacts/Everlight_blue_league_r3/best_blue.pt
  - artifacts/Everlight_blue_league_r3/report.json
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
BLUE_INIT = ROOT / "artifacts" / "Everlight_blue_league_r2" / "best_blue.pt"
BS_RED_ROOT = ROOT / "artifacts" / "Everlight_red_exploiters_bs"
RET_RED_ROOT = ROOT / "artifacts" / "red_exploiters"
OUT_DIR = ROOT / "artifacts" / "Everlight_blue_league_r3"

BS_DECKS: tuple[str, ...] = ("l4_ram_ewiz_hut", "l4_pekka_bridge")
ALL_BS_EXCLUDE = {"l4_ram_ewiz_hut", "l4_pekka_bridge", "l4_bowler_gs_ram"}
NON_BS_13_DECKS: tuple[str, ...] = tuple(k for k in LEAGUE4_BOSS_DECKS if k not in ALL_BS_EXCLUDE)
ALL_16_DECKS: tuple[str, ...] = tuple(LEAGUE4_BOSS_DECKS.keys())

RET_ALIASES: tuple[str, ...] = ("goblin_drill", "sparky", "log_bait")
RET_DECKS_TO_ALIAS = {DECK_MAP[a]: a for a in RET_ALIASES}


class _TelemetryEnv:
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


def _fvar_weights(keys: tuple[str, ...], ema: dict[str, float]) -> list[float]:
    raw = [float(ema[k]) * (1.0 - float(ema[k])) + 0.05 for k in keys]
    tot = sum(raw)
    return [r / tot for r in raw]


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
    bs_ema: dict[str, float],
    bs_stage: dict[str, str],
    ret_ema: dict[str, float],
    rng: random.Random,
    deck_counts: Counter,
    seed_base: int = 950000,
) -> list[dict[str, Any]]:
    w_bs = _fvar_weights(BS_DECKS, bs_ema)
    w_ret = _fvar_weights(RET_ALIASES, ret_ema)
    specs: list[dict[str, Any]] = []
    for i in range(lanes):
        u = rng.random()
        seat = (i + upd) % 2
        opp_seat = 1 - seat
        if u < 0.35:
            boss_name = rng.choices(BS_DECKS, weights=w_bs, k=1)[0]
            variant = "last" if rng.random() < 0.75 else "best"
            policy_key = f"bs_{boss_name}_{variant}"
            opp_elixir_delta = -1.0 if bs_stage[boss_name] == "easy" else 0.0
            deck_counts[f"bs:{boss_name}"] += 1
        elif u < 0.60:
            alias = rng.choices(RET_ALIASES, weights=w_ret, k=1)[0]
            boss_name = DECK_MAP[alias]
            variant = "last" if rng.random() < 0.75 else "best"
            policy_key = f"ret_{alias}_{variant}"
            opp_elixir_delta = -1.0 if (alias == "log_bait" and ret_ema[alias] < 0.45) else 0.0
            deck_counts[f"ret:{alias}"] += 1
        elif u < 0.80:
            boss_name = rng.choice(NON_BS_13_DECKS)
            policy_key = "v80"
            opp_elixir_delta = 1.0
            deck_counts["pressure_e1"] += 1
        else:
            boss_name = rng.choice(ALL_16_DECKS)
            policy_key = "v80"
            opp_elixir_delta = 0.0
            deck_counts["anchor_plain"] += 1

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
    *,
    name_map: dict[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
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
        dn = str(specs[i]["dname"])
        key = name_map.get(dn, dn) if name_map else dn
        by_deck[key].append(1 if l.get("won") else 0)
    per_deck = {k: round(sum(ws) / max(1, len(ws)), 4) for k, ws in sorted(by_deck.items())}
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


def _eval_tri_suite(
    blue_model: torch.nn.Module,
    opp_models: dict[str, torch.nn.Module],
    client: str,
    device: str,
    *,
    bs_per_deck: int = 8,
    ret_per_deck: int = 8,
    b_per_deck: int = 2,
    seed_base: int = 17500,
    max_sim_seconds: float = fe.DEFAULT_MAX_SIM_SECONDS,
) -> dict[str, Any]:
    # Suite BS: Bridge Spam Recovery (plain elixir, Task 17A last_red.pt exploiters).
    tel_bs: dict[int, dict[str, float]] = {}
    specs_bs: list[dict[str, Any]] = []
    idx = 0
    for dk in BS_DECKS:
        boss_spec = LEAGUE4_BOSS_DECKS[dk]
        for j in range(bs_per_deck):
            seat = j % 2
            opp_seat = 1 - seat
            b_d = HOG26_HERO_IG if seat == 0 else boss_spec
            r_d = boss_spec if seat == 0 else HOG26_HERO_IG
            k = idx

            def _fbs(dms: int, _b: DeckSpec = b_d, _r: DeckSpec = r_d, _os: int = opp_seat, _k: int = k):
                return _make_env(_b, _r, _os, client, dms, 0.0, telemetry=tel_bs, tkey=_k)

            specs_bs.append({
                "policy_key": f"bs_{dk}_last",
                "opp_kind": f"bs_{dk}_last",
                "dname": dk,
                "deck_pair": [list(b_d.cards), list(r_d.cards)],
                "seat": seat,
                "decision_ms": 500,
                "seed": seed_base + k,
                "env_factory": _fbs,
            })
            idx += 1

    # Suite A: Retention Suite (plain elixir, goblin_drill / sparky / log_bait).
    tel_a: dict[int, dict[str, float]] = {}
    specs_a: list[dict[str, Any]] = []
    idx = 0
    for alias in RET_ALIASES:
        dn = DECK_MAP[alias]
        boss_spec = LEAGUE4_BOSS_DECKS[dn]
        for j in range(ret_per_deck):
            seat = j % 2
            opp_seat = 1 - seat
            b_d = HOG26_HERO_IG if seat == 0 else boss_spec
            r_d = boss_spec if seat == 0 else HOG26_HERO_IG
            k = idx

            def _fa(dms: int, _b: DeckSpec = b_d, _r: DeckSpec = r_d, _os: int = opp_seat, _k: int = k):
                return _make_env(_b, _r, _os, client, dms, 0.0, telemetry=tel_a, tkey=_k)

            specs_a.append({
                "policy_key": f"ret_{alias}_last",
                "opp_kind": f"ret_{alias}_last:{dn}",
                "dname": dn,
                "deck_pair": [list(b_d.cards), list(r_d.cards)],
                "seat": seat,
                "decision_ms": 500,
                "seed": seed_base + 200 + k,
                "env_factory": _fa,
            })
            idx += 1

    # Suite B: 16-Deck General Anchor (v80 + elixir+1).
    tel_b: dict[int, dict[str, float]] = {}
    specs_b: list[dict[str, Any]] = []
    idx = 0
    for dn in ALL_16_DECKS:
        boss_spec = LEAGUE4_BOSS_DECKS[dn]
        for j in range(b_per_deck):
            seat = j % 2
            opp_seat = 1 - seat
            b_d = HOG26_HERO_IG if seat == 0 else boss_spec
            r_d = boss_spec if seat == 0 else HOG26_HERO_IG
            k = idx

            def _fb(dms: int, _b: DeckSpec = b_d, _r: DeckSpec = r_d, _os: int = opp_seat, _k: int = k):
                return _make_env(_b, _r, _os, client, dms, 1.0, telemetry=tel_b, tkey=_k)

            specs_b.append({
                "policy_key": "v80",
                "opp_kind": f"v80_e1:{dn}",
                "dname": dn,
                "deck_pair": [list(b_d.cards), list(r_d.cards)],
                "seat": seat,
                "decision_ms": 500,
                "seed": seed_base + 500 + k,
                "env_factory": _fb,
            })
            idx += 1

    sbs, sbs_pd = _run_suite_eval(blue_model, opp_models, specs_bs, tel_bs, device, max_sim_seconds)
    sbs["per_deck"] = sbs_pd
    sa, sa_pd = _run_suite_eval(blue_model, opp_models, specs_a, tel_a, device, max_sim_seconds, name_map=RET_DECKS_TO_ALIAS)
    sa["per_deck"] = sa_pd
    sb, _sb_pd = _run_suite_eval(blue_model, opp_models, specs_b, tel_b, device, max_sim_seconds)
    return {"suite_bs": sbs, "suite_a": sa, "suite_b": sb}


def _save_blue(model: torch.nn.Module, tpl: dict[str, Any], path: Path, meta: dict[str, Any]) -> None:
    ckpt = dict(tpl)
    ckpt["model_state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    ckpt["blue_league_r3_meta"] = meta
    torch.save(ckpt, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--updates", type=int, default=60)
    ap.add_argument("--lanes", type=int, default=12)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--max-minutes", type=float, default=165.0)
    ap.add_argument("--max-sim-seconds", type=float, default=fe.DEFAULT_MAX_SIM_SECONDS)
    ap.add_argument("--kl-coef", type=float, default=0.03)
    ap.add_argument("--kl-floor", type=float, default=0.02)
    ap.add_argument("--lr-heads", type=float, default=2.5e-5)
    ap.add_argument("--lr-gate", type=float, default=6.0e-6)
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
        bs_pd, ret_pd, b_pd = 1, 1, 1
    else:
        bs_pd, ret_pd, b_pd = 8, 8, 2

    print(
        f"[blue_league_r3] CONFIG updates={args.updates} lanes={args.lanes} "
        f"kl_coef={args.kl_coef} kl_floor={args.kl_floor} lr_heads={args.lr_heads} "
        f"lr_gate={args.lr_gate} max_minutes={args.max_minutes} device={device} smoke={args.smoke}",
        flush=True,
    )

    blue_tpl = torch.load(BLUE_INIT, map_location="cpu", weights_only=False)
    blue_sd = blue_tpl["model_state_dict"]
    model = fe.load_model(device, blue_sd)
    anchor = fe.load_model(device, blue_sd)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    opp_models: dict[str, torch.nn.Module] = {}
    for dk in BS_DECKS:
        for variant in ("last", "best"):
            cp = BS_RED_ROOT / dk / f"{variant}_red.pt"
            d = torch.load(cp, map_location="cpu", weights_only=False)
            m = fe.load_model(device, d["model_state_dict"])
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            opp_models[f"bs_{dk}_{variant}"] = m
    for alias in RET_ALIASES:
        for variant in ("last", "best"):
            cp = RET_RED_ROOT / alias / f"{variant}_red.pt"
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
        {"params": other_actor_params, "lr": float(args.lr_heads)},
        {"params": gate_params, "lr": float(args.lr_gate)},
    ])

    bs_ema = {dk: 0.25 for dk in BS_DECKS}
    bs_stage = {dk: "normal" for dk in BS_DECKS}
    bs_games = {dk: 0 for dk in BS_DECKS}
    ret_ema = {"goblin_drill": 0.45, "sparky": 0.40, "log_bait": 0.15}
    stage_transitions: list[dict[str, Any]] = []
    deck_counts: Counter = Counter()
    rng = random.Random(20261223)
    kl_coef = float(args.kl_coef)
    kl_floor = float(args.kl_floor)
    eval_rows: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []

    ev0 = _eval_tri_suite(
        model, opp_models, args.client, device,
        bs_per_deck=bs_pd, ret_per_deck=ret_pd, b_per_deck=b_pd, max_sim_seconds=args.max_sim_seconds,
    )
    ev0_row = {"update": 0, "checkpoint": "r2@0", "kl": 0.0, **ev0}
    eval_rows.append(ev0_row)
    base_sa = float(ev0["suite_a"]["wr"])
    base_sb = float(ev0["suite_b"]["wr"])
    base_bs = float(ev0["suite_bs"]["wr"])
    print(
        f"  [eval @0] BS={ev0['suite_bs']['wr']*100:.1f}% {ev0['suite_bs']['per_deck']} | "
        f"A={ev0['suite_a']['wr']*100:.1f}% {ev0['suite_a']['per_deck']} | "
        f"B={ev0['suite_b']['wr']*100:.1f}% el={ev0['suite_b']['avg_el']} "
        f"<3={ev0['suite_b']['under_3_el_rate']*100:.1f}% net={ev0['suite_b']['net_dmg']:+.1f}",
        flush=True,
    )

    best_eligible: dict[str, Any] | None = None
    collapse_streak = 0
    stopped_early_kl = False
    stopped_early_collapse = False
    time_cap_s = float(args.max_minutes) * 60.0

    for upd in range(1, int(args.updates) + 1):
        if time.monotonic() - t_all >= time_cap_s:
            print(f"  [time cap] reached {args.max_minutes}m at upd {upd-1}", flush=True)
            break
        specs = _build_rollout_specs(upd, int(args.lanes), args.client, bs_ema, bs_stage, ret_ema, rng, deck_counts)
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
        by_bs: dict[str, list[int]] = defaultdict(list)
        by_ret: dict[str, list[int]] = defaultdict(list)
        for i, l in enumerate(lanes):
            pk = str(specs[i]["policy_key"])
            dn = str(specs[i]["dname"])
            w = 1 if l.get("won") else 0
            if pk.startswith("bs_"):
                by_bs[dn].append(w)
            elif pk.startswith("ret_") and dn in RET_DECKS_TO_ALIAS:
                by_ret[RET_DECKS_TO_ALIAS[dn]].append(w)
        for dk, ws in by_bs.items():
            bs_ema[dk] = round(0.85 * bs_ema[dk] + 0.15 * (sum(ws) / len(ws)), 4)
            bs_games[dk] += len(ws)
            if bs_stage[dk] == "normal" and bs_games[dk] >= 20 and bs_ema[dk] < 0.10:
                stage_transitions.append({"update": upd, "deck": dk, "from": "normal", "to": "easy", "ema": bs_ema[dk]})
                bs_stage[dk] = "easy"
                bs_ema[dk] = 0.25
                bs_games[dk] = 0
                print(f"  [curriculum] DEMOTE BS {dk}: normal -> easy at upd {upd}", flush=True)
            elif bs_stage[dk] == "easy" and bs_games[dk] >= 20 and bs_ema[dk] >= 0.45:
                stage_transitions.append({"update": upd, "deck": dk, "from": "easy", "to": "normal", "ema": bs_ema[dk]})
                bs_stage[dk] = "normal"
                bs_ema[dk] = 0.25
                bs_games[dk] = 0
                print(f"  [curriculum] PROMOTE BS {dk}: easy -> normal at upd {upd}", flush=True)
        for al, ws in by_ret.items():
            ret_ema[al] = round(0.85 * ret_ema[al] + 0.15 * (sum(ws) / len(ws)), 4)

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
            "bs_ema": dict(bs_ema),
            "bs_stage": dict(bs_stage),
            "ret_ema": dict(ret_ema),
            "time_sec": round(roll_s + upd_s, 1),
        }
        history.append(rec)
        print(
            f"  upd {upd:2d}/{args.updates}: roll={wins}/{len(lanes)} ({rec['rollout_wr']*100:.1f}%) "
            f"kl={max_kl:.5f} nan={nan_trips} ({rec['time_sec']:.1f}s)",
            flush=True,
        )
        if nan_trips > 0:
            print(f"  [abort] nan_trips={nan_trips}", flush=True)
            break

        if upd % int(args.eval_every) == 0 or upd == int(args.updates):
            cname = f"upd_{upd:03d}.pt"
            _save_blue(model, blue_tpl, OUT_DIR / cname, {"update": upd, "kl": max_kl})
            ev = _eval_tri_suite(
                model, opp_models, args.client, device,
                bs_per_deck=bs_pd, ret_per_deck=ret_pd, b_per_deck=b_pd, max_sim_seconds=args.max_sim_seconds,
            )
            ev_row = {"update": upd, "checkpoint": cname, "kl": round(max_kl, 6), **ev}
            eval_rows.append(ev_row)
            sbs, sa, sb = ev["suite_bs"], ev["suite_a"], ev["suite_b"]
            eligible = bool(
                sb["avg_el"] >= 5.45
                and sb["under_3_el_rate"] <= 0.145
                and sb["wr"] >= (base_sb - 0.035)
                and sa["wr"] >= (base_sa - 0.045)
            )
            ev_row["eligible_for_best"] = eligible
            print(
                f"  >>> [eval @{upd}] BS={sbs['wr']*100:.1f}% {sbs['per_deck']} | "
                f"A={sa['wr']*100:.1f}% {sa['per_deck']} | "
                f"B={sb['wr']*100:.1f}% el={sb['avg_el']} <3={sb['under_3_el_rate']*100:.1f}% "
                f"net={sb['net_dmg']:+.1f} elig={eligible}",
                flush=True,
            )
            if eligible:
                key = (sbs["wr"], sa["wr"] + sb["wr"], sb["net_dmg"])
                if best_eligible is None or key > (
                    best_eligible["suite_bs"]["wr"],
                    best_eligible["suite_a"]["wr"] + best_eligible["suite_b"]["wr"],
                    best_eligible["suite_b"]["net_dmg"],
                ):
                    best_eligible = ev_row
                    _save_blue(model, blue_tpl, OUT_DIR / "best_blue.pt", ev_row)

            if not args.smoke and upd == 20 and max_kl < 0.003:
                stopped_early_kl = True
                print(f"  [abort] frozen-policy kill switch at upd 20 (KL={max_kl:.5f} < 0.003)", flush=True)
                break
            if sb["avg_el"] < 5.20 or sb["under_3_el_rate"] > 0.165:
                collapse_streak += 1
                if collapse_streak >= 2:
                    stopped_early_collapse = True
                    print(f"  [abort] elixir collapse kill switch at upd {upd}", flush=True)
                    break
            else:
                collapse_streak = 0

    if best_eligible is None:
        ready = "false"
        best_info = None
    else:
        gain_bs = best_eligible["suite_bs"]["wr"] - base_bs
        ready = "true" if gain_bs >= 0.125 else ("borderline" if gain_bs >= 0.0625 else "false")
        best_info = {
            "update": best_eligible["update"],
            "checkpoint": best_eligible["checkpoint"],
            "suite_bs_wr": best_eligible["suite_bs"]["wr"],
            "suite_bs_gain_pp": round(gain_bs * 100.0, 2),
            "suite_a_wr": best_eligible["suite_a"]["wr"],
            "suite_b_wr": best_eligible["suite_b"]["wr"],
            "suite_b_avg_el": best_eligible["suite_b"]["avg_el"],
            "suite_b_under_3_el_rate": best_eligible["suite_b"]["under_3_el_rate"],
        }

    report = {
        "evals": eval_rows,
        "deck_counts": dict(deck_counts),
        "stage_transitions": stage_transitions,
        "stopped_early_kl_frozen": stopped_early_kl,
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
