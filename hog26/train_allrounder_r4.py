"""All-rounder PPO trainer r4: accurate gym + forms/abilities both sides + representative league.

Warm-starts from the locked r3 baseline and fine-tunes heads (frozen trunk, KL anchor
to r3) with:
  - accurate gym v2 (live L15 profile, 40-tick deploy = 38 shadow + 2 engine)
  - V2 in-process bridges with hero/evo coding + native ability actions on BOTH seats
  - representative live-ladder opponent league (train_pool decks + forms) with a mixed
    ensemble: red_uc_bc@0.80, v80@0.80, v80@0.50, and qualified specialist bullies@0.50.

This is a new file; it does not edit protected modules. Usage:

  .venv/bin/python -m hog26.train_allrounder_r4 --smoke --out /tmp/ar_smoke
  .venv/bin/python -m hog26.train_allrounder_r4 --updates 24 --pairs 16 \
      --max-minutes 150 --out artifacts/path_a/allrounder/run1
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hog26 import finetune_everlight as fe
from hog26.league4_sim import DEFAULT_CLIENT, HOG26_HERO_IG, DeckSpec, make_league4_env
from hog26.stageC_league4 import adapt_kl, max_anchor_kl

R3_CKPT = ROOT / "artifacts" / "Everlight_blue_league_r3" / "best_blue.pt"
R3_SHA = "55a2c60f60ca3b426331beadf015d674eb1f2cd48012d11c92ab402aaccd3e30"
V80_CKPT = ROOT / "refs" / "FirstLight_CR_yes_delay" / "checkpoints" / "Everlight" / "v15-general-il100-kl5e-2-v80.pt"
RED_UC_BC_CKPT = ROOT / "artifacts" / "path_a" / "red_uc_bc" / "Everlight_red_uc_bc.pt"
BULLY_CKPTS = {
    b: ROOT / "artifacts" / "bullies" / "v1" / b / "Everlight_best_red.pt"
    for b in ("royal_hogs", "graveyard", "sparky")
}
BULLY_POOLS = {
    b: ROOT / "artifacts" / "bullies" / "v1" / b / "eval_pool_bully.json"
    for b in ("royal_hogs", "graveyard", "sparky")
}
DEFAULT_POOL = ROOT / "artifacts" / "path_a" / "allrounder" / "train_pool.json"
DEFAULT_DECISION_MS = 500
WEAK_NON_BULLY_ARCHES = ("Log Bait", "Elixir Golem", "Goblin Drill")

# Seed families we must not touch with episode seeds.
FORBIDDEN_SEED_INTERVALS: tuple[tuple[str, int, int], ...] = (
    ("gate_50000", 50_000, 51_000),
    ("pool_v3_60000", 60_000, 60_299),
    ("holdout_61000", 61_000, 61_299),
    ("pool_hard_62000", 62_000, 63_499),
    ("gy_70000", 70_000, 73_000),
    ("train_eval_880000", 880_000, 950_000),
    ("train_950000", 950_000, 1_100_000),
    ("stage3_r1_1200000", 1_200_000, 1_400_000),
    ("r4_1500000", 1_500_000, 1_510_000),
    ("pool_1800000", 1_800_000, 1_801_000),
)


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_seed_disjoint(lo: int, hi: int, label: str = "range") -> None:
    for name, flo, fhi in FORBIDDEN_SEED_INTERVALS:
        if not (hi < flo or lo > fhi):
            raise AssertionError(f"seed clash: {label} [{lo}, {hi}] overlaps {name} [{flo}, {fhi}]")


class _TelemetryEnv:
    """Lightweight wrapper capturing decision-cadence elixir telemetry only."""

    def __init__(self, inner: Any, seat: int, rec: dict[str, float]) -> None:
        self._inner = inner
        self._seat = int(seat)
        self._rec = rec
        self._last_tick = -999

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        self._last_tick = -999
        return self._inner.reset(*args, **kwargs)

    def step(self, actions: Any) -> Any:
        st = self._inner.battle_state
        tk = int(st.tick)
        if tk >= 120 and (tk - self._last_tick) >= 10:
            self._last_tick = tk
            el = float(st.players[self._seat].elixir_milli) / 1000.0
            self._rec["el_sum"] += el
            self._rec["el_ticks"] += 1.0
            if el < 3.0:
                self._rec["lt3_ticks"] += 1.0
        return self._inner.step(actions)


def _make_factory(
    entry: Mapping[str, Any],
    seat: int,
    rec: dict[str, float],
    gym_mode: str,
) -> Any:
    opp_spec = DeckSpec(
        name=str(entry.get("opp_archetype", "opp")),
        cards=tuple(entry["deck"]),
        evolved=tuple(entry.get("evolved", ()) or ()),
        heroes=tuple(entry.get("heroes", ()) or ()),
    )
    blue = HOG26_HERO_IG if seat == 0 else opp_spec
    red = opp_spec if seat == 0 else HOG26_HERO_IG

    def _build(lane_dms: int) -> Any:
        if gym_mode == "accurate":
            from hog26.accurate_gym_v2 import build_accurate_env_v2

            env = build_accurate_env_v2(
                blue,
                red,
                client=DEFAULT_CLIENT,
                decision_ms=int(lane_dms),
                ability_buttons=None,
                randomize_shuffle=True,
            )
        else:
            env = make_league4_env(
                blue,
                red,
                client=DEFAULT_CLIENT,
                command_delay_ticks=20,
                decision_ms=int(lane_dms),
                ability_buttons=None,
            )
        return _TelemetryEnv(env, seat, rec)

    return _build


def build_ensemble_entries(
    train_specs: Sequence[Mapping[str, Any]],
    *,
    include_bullies: bool = True,
) -> list[dict[str, Any]]:
    """Expand representative train specs into weighted opponent-ensemble entries."""
    if not train_specs:
        raise ValueError("train_specs is empty")
    entries: list[dict[str, Any]] = []
    n = len(train_specs)

    def _add(
        source: str,
        bucket: str,
        spec: Mapping[str, Any],
        opp_key: str,
        opp_ckpt: Path,
        opp_gate: float,
        weight: float,
    ) -> None:
        entries.append(
            {
                "source": source,
                "pool_bucket": bucket,
                "opp_key": opp_key,
                "opp_ckpt": str(Path(opp_ckpt).resolve()),
                "opp_gate": float(opp_gate),
                "opp_archetype": str(spec["opp_archetype"]),
                "deck": list(spec["deck"]),
                "evolved": list(spec.get("evolved", ()) or ()),
                "heroes": list(spec.get("heroes", ()) or ()),
                "decision_ms": int(spec.get("decision_ms", DEFAULT_DECISION_MS)),
                "ref_seed": int(spec["seed"]),
                "sample_weight": float(weight),
            }
        )

    # 35% red_uc_bc@0.80 over all representative train specs.
    for s in train_specs:
        _add("red_uc_bc_080_gen", "general", s, "red_uc_bc", RED_UC_BC_CKPT, 0.80, 0.35 / n)
    # 10% red_uc_bc@0.80 focused on weak non-bully archetypes.
    for arch in WEAK_NON_BULLY_ARCHES:
        sub = [s for s in train_specs if s["opp_archetype"] == arch]
        if not sub:
            continue
        arch_w = 0.10 / len(WEAK_NON_BULLY_ARCHES)
        for s in sub:
            _add("red_uc_bc_080_weak", "weak_focus", s, "red_uc_bc", RED_UC_BC_CKPT, 0.80, arch_w / len(sub))
    # 25% v80@0.80 over all representative train specs.
    for s in train_specs:
        _add("v80_080_gen", "general", s, "v80", V80_CKPT, 0.80, 0.25 / n)
    # 10% v80@0.50 over all representative train specs.
    for s in train_specs:
        _add("v80_050_gen", "general", s, "v80", V80_CKPT, 0.50, 0.10 / n)
    # 20% qualified specialist bullies@0.50 (their own observed-form decks).
    if include_bullies:
        bully_share = 0.20 / len(BULLY_CKPTS)
        for b, ckpt in BULLY_CKPTS.items():
            if not Path(ckpt).exists():
                raise FileNotFoundError(f"missing bully checkpoint: {ckpt}")
            pool_path = BULLY_POOLS[b]
            deck_entry: dict[str, Any] | None = None
            if pool_path.exists():
                raw = json.loads(pool_path.read_text(encoding="utf-8"))
                if raw:
                    m = dict(raw[0])
                    m.setdefault("opp_archetype", b)
                    m.setdefault("seed", 91000)
                    deck_entry = m
            if deck_entry is None:
                raise FileNotFoundError(f"missing bully pool: {pool_path}")
            _add(f"bully_{b}_050", "bully", deck_entry, f"bully_{b}", ckpt, 0.50, bully_share)

    total = sum(float(e["sample_weight"]) for e in entries)
    if abs(total - 1.0) > 1e-6:
        for e in entries:
            e["sample_weight"] = float(e["sample_weight"]) / total
    return entries


def build_paired_specs(
    entries: Sequence[Mapping[str, Any]],
    *,
    n_pairs: int,
    upd: int,
    seed_base: int,
    rng: random.Random,
    tel_records: list[dict[str, float]],
    gym_mode: str,
) -> dict[float, list[dict[str, Any]]]:
    """Sample n_pairs and duplicate each into exact seat=0 and seat=1 lanes."""
    weights = [float(e["sample_weight"]) for e in entries]
    chosen = rng.choices(list(entries), weights=weights, k=n_pairs)
    hog_ev = tuple(HOG26_HERO_IG.evolved)
    hog_he = tuple(HOG26_HERO_IG.heroes)
    by_gate: dict[float, list[dict[str, Any]]] = defaultdict(list)

    for pair_idx, entry in enumerate(chosen):
        ep_seed = int(seed_base) + int(upd) * 1000 + int(pair_idx)
        assert_seed_disjoint(ep_seed, ep_seed, f"upd{upd}_pair{pair_idx}")
        opp_gate = round(float(entry["opp_gate"]), 4)
        opp_cards = list(entry["deck"])
        opp_ev = tuple(entry.get("evolved", ()) or ())
        opp_he = tuple(entry.get("heroes", ()) or ())
        hog_cards = list(HOG26_HERO_IG.cards)
        dms = int(entry.get("decision_ms", DEFAULT_DECISION_MS))

        for seat in (0, 1):
            rec = {"el_sum": 0.0, "el_ticks": 0.0, "lt3_ticks": 0.0}
            tel_records.append(rec)
            if seat == 0:
                deck_pair = [hog_cards, opp_cards]
                seat_forms = [(hog_ev, hog_he), (opp_ev, opp_he)]
            else:
                deck_pair = [opp_cards, hog_cards]
                seat_forms = [(opp_ev, opp_he), (hog_ev, hog_he)]
            by_gate[opp_gate].append(
                {
                    "policy_key": str(entry["opp_key"]),
                    "opp_key": str(entry["opp_key"]),
                    "opp_ckpt": str(entry["opp_ckpt"]),
                    "opp_gate": opp_gate,
                    "opp_archetype": str(entry["opp_archetype"]),
                    "opp_kind": f"{entry['source']}:{entry['opp_archetype']}",
                    "dname": str(entry["opp_archetype"]),
                    "source": str(entry["source"]),
                    "pool_bucket": str(entry.get("pool_bucket", "general")),
                    "deck_pair": deck_pair,
                    "seat_forms": seat_forms,
                    "seat": seat,
                    "pair_idx": pair_idx,
                    "decision_ms": dms,
                    "seed": ep_seed,
                    "tel_rec": rec,
                    "env_factory": _make_factory(entry, seat, rec, gym_mode),
                }
            )
    return by_gate


def _load_opponent_models(device: str) -> dict[str, torch.nn.Module]:
    out: dict[str, torch.nn.Module] = {}

    def _load(key: str, path: Path) -> None:
        d = torch.load(path, map_location="cpu", weights_only=False)
        sd = d["model_state_dict"] if isinstance(d, dict) and "model_state_dict" in d else d
        m = fe.load_model(device, sd)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        out[key] = m

    _load("v80", V80_CKPT)
    _load("red_uc_bc", RED_UC_BC_CKPT)
    for b, ckpt in BULLY_CKPTS.items():
        _load(f"bully_{b}", ckpt)
    return out


def _save_ckpt(tpl: Mapping[str, Any], model: torch.nn.Module, path: Path, meta: Mapping[str, Any]) -> None:
    ckpt = dict(tpl)
    ckpt["model_state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    ckpt["allrounder_r4_meta"] = dict(meta)
    torch.save(ckpt, path)


def _lane_summary(lanes: Sequence[Mapping[str, Any]], rng_seed: int) -> dict[str, Any]:
    from hog26 import stageC_league4

    wins = sum(1 for l in lanes if int(l.get("won", -1)) == 1)
    n = max(1, len(lanes))
    by_src: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for l in lanes:
        sc = str(l.get("source", "?"))
        by_src[sc][0] += 1
        by_src[sc][1] += 1 if int(l.get("won", -1)) == 1 else 0

    def _sum_counter(key: str) -> dict[str, int]:
        tot: Counter = Counter()
        for l in lanes:
            c = l.get(key)
            if isinstance(c, Counter):
                tot.update(c)
            elif isinstance(c, Mapping):
                tot.update({str(k): int(v) for k, v in c.items()})
        return dict(sorted(tot.items()))

    agent_ab = _sum_counter("agent_ability_plays")
    opp_ab = _sum_counter("opp_ability_plays")
    el_sum = sum(float(l.get("tel_rec", {}).get("el_sum", 0.0)) for l in lanes)
    el_ticks = sum(float(l.get("tel_rec", {}).get("el_ticks", 0.0)) for l in lanes)
    lt3 = sum(float(l.get("tel_rec", {}).get("lt3_ticks", 0.0)) for l in lanes)
    agent_ability_n = sum(agent_ab.values())
    opp_ability_n = sum(opp_ab.values())
    return {
        "games": len(lanes),
        "wins": wins,
        "wr": round(wins / n, 4),
        "by_source": {
            k: {"n": v[0], "w": v[1], "wr": round(v[1] / max(1, v[0]), 3)}
            for k, v in sorted(by_src.items())
        },
        "avg_elixir": round(el_sum / max(1.0, el_ticks), 3),
        "under_3_el_rate": round(lt3 / max(1.0, el_ticks), 4),
        "agent_ability_total": int(agent_ability_n),
        "opp_ability_total": int(opp_ability_n),
        "agent_ability_plays": agent_ab,
        "opp_ability_plays": opp_ab,
        "games_with_agent_ability": sum(
            1 for l in lanes if sum((l.get("agent_ability_plays") or {}).values()) > 0
        ),
        "games_with_opp_ability": sum(
            1 for l in lanes if sum((l.get("opp_ability_plays") or {}).values()) > 0
        ),
        "agent_ability_state_ticks": sum(int(l.get("agent_ability_state_ticks", 0) or 0) for l in lanes),
        "opp_ability_state_ticks": sum(int(l.get("opp_ability_state_ticks", 0) or 0) for l in lanes),
        "games_with_agent_ability_state": sum(
            1 for l in lanes if int(l.get("agent_ability_state_ticks", 0) or 0) > 0
        ),
        "games_with_opp_ability_state": sum(
            1 for l in lanes if int(l.get("opp_ability_state_ticks", 0) or 0) > 0
        ),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hog26.train_allrounder_r4")
    ap.add_argument("--pool", default=str(DEFAULT_POOL))
    ap.add_argument("--init-ckpt", default=str(R3_CKPT))
    ap.add_argument("--arm", default="r1")
    ap.add_argument("--pairs", type=int, default=16)
    ap.add_argument("--updates", type=int, default=24)
    ap.add_argument("--max-minutes", type=float, default=150.0)
    ap.add_argument("--max-sim-seconds", type=float, default=fe.DEFAULT_MAX_SIM_SECONDS)
    ap.add_argument("--seed-base", type=int, default=2_000_000)
    ap.add_argument("--rng-seed", type=int, default=20270101)
    ap.add_argument("--save-every", type=int, default=4)
    ap.add_argument("--warmup-updates", type=int, default=1)
    ap.add_argument("--lr-heads", type=float, default=4.0e-5)
    ap.add_argument("--lr-gate", type=float, default=3.0e-5)
    ap.add_argument("--lr-critic", type=float, default=8.0e-5)
    ap.add_argument("--kl-coef", type=float, default=0.04)
    ap.add_argument("--kl-floor", type=float, default=0.02)
    ap.add_argument("--ent-coef", type=float, default=0.0)
    ap.add_argument("--max-epochs", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--gym", choices=("stock", "accurate"), default="accurate")
    ap.add_argument("--no-abilities", action="store_true", help="disable bridge_v2 / ability actions")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    t_all = time.monotonic()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device if (args.device != "mps" or torch.backends.mps.is_available()) else "cpu"

    if args.smoke:
        args.updates = 2
        args.pairs = 4
        args.max_sim_seconds = 60.0
        args.save_every = 1
        args.max_minutes = 20.0
        args.warmup_updates = 1

    init_ckpt = Path(args.init_ckpt)
    if init_ckpt.resolve() == R3_CKPT.resolve():
        sha = sha256_file(init_ckpt)
        if sha != R3_SHA:
            raise SystemExit(f"r3 checkpoint SHA mismatch: {sha} != {R3_SHA}")
    pool_path = Path(args.pool)
    train_specs = json.loads(pool_path.read_text(encoding="utf-8"))
    entries = build_ensemble_entries(train_specs)

    print(
        f"[allrounder_r4/{args.arm}] CONFIG updates={args.updates} pairs={args.pairs} "
        f"(lanes={2*args.pairs}) gym={args.gym} abilities={not args.no_abilities} "
        f"max_minutes={args.max_minutes} max_sim_seconds={args.max_sim_seconds} "
        f"device={device} smoke={args.smoke} pool={pool_path} entries={len(entries)}",
        flush=True,
    )

    tpl = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    model = fe.load_model(device, tpl["model_state_dict"])
    anchor = fe.load_model(device, tpl["model_state_dict"])
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    opp_models = _load_opponent_models(device)

    fe.freeze_trunk(model)
    gate_params = [p for n, p in model.named_parameters() if n.startswith("gate_head.")]
    other_actor_params = [
        p
        for n, p in model.named_parameters()
        if fe.is_head_param(n) and not fe.is_value_param(n) and not n.startswith("gate_head.")
    ]
    value_params = [p for n, p in model.named_parameters() if fe.is_value_param(n)]
    for p in gate_params + other_actor_params + value_params:
        p.requires_grad_(True)
    actor_params = gate_params + other_actor_params

    opt_critic = torch.optim.Adam(value_params, lr=float(args.lr_critic))
    opt_actor = torch.optim.Adam(
        [
            {"params": other_actor_params, "lr": float(args.lr_heads)},
            {"params": gate_params, "lr": float(args.lr_gate)},
        ]
    )

    rng = random.Random(int(args.rng_seed))
    kl_coef = float(args.kl_coef)
    kl_floor = float(args.kl_floor)
    cap_s = float(args.max_minutes) * 60.0
    history: list[dict[str, Any]] = []
    saved: list[dict[str, Any]] = []
    abort_reason: str | None = None

    for upd in range(1, int(args.updates) + 1):
        if time.monotonic() - t_all >= cap_s:
            abort_reason = "time_cap_reached"
            print(f"[allrounder_r4/{args.arm}] time cap reached before upd={upd}", flush=True)
            break
        t0 = time.monotonic()
        warmup = upd <= int(args.warmup_updates)
        for p in actor_params:
            p.requires_grad_(not warmup)

        tel_recs: list[dict[str, float]] = []
        by_gate = build_paired_specs(
            entries,
            n_pairs=int(args.pairs),
            upd=upd,
            seed_base=int(args.seed_base),
            rng=rng,
            tel_records=tel_recs,
            gym_mode=str(args.gym),
        )
        lanes: list[dict[str, Any]] = []
        for og in sorted(by_gate):
            grp = by_gate[og]
            call_kwargs: dict[str, Any] = dict(
                agent_mode="sample",
                agent_gate_bias=0.50,
                opp_gate_bias=float(og),
                capture=True,
                opp_models=opp_models,
                specs=grp,
                device=device,
                decision_ms=DEFAULT_DECISION_MS,
                max_sim_seconds=float(args.max_sim_seconds),
                anchor_model=anchor,
                anchor_shared=True,
                cache_encoded=True,
                trunk_dtype=None,
            )
            if not args.no_abilities:
                call_kwargs["bridge_v2"] = True
            with contextlib.redirect_stdout(io.StringIO()):
                part = fe._lockstep_games(model, **call_kwargs)
            # stitch telemetry records back to lanes (spec order preserved by _lockstep_games)
            lanes.extend(part)

        # Pair telemetry: _lockstep_games returns lanes in spec order; attach rec via pair_idx+seat.
        rec_by_seed_seat = {
            (int(s["seed"]), int(s["seat"])): s["tel_rec"] for grp in by_gate.values() for s in grp
        }
        for l in lanes:
            l["tel_rec"] = rec_by_seed_seat.get((int(l["seed"]), int(l["seat"])), {})

        s0 = sum(1 for l in lanes if int(l["seat"]) == 0)
        s1 = sum(1 for l in lanes if int(l["seat"]) == 1)

        episodes = fe.episodes_from_lanes(lanes)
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
            warmup=warmup,
            actor_params=actor_params,
            value_params=value_params,
            chunk=int(args.chunk),
            kl_coef=kl_coef,
            ent_coef=float(args.ent_coef),
            gamma=0.9997,
            lam=0.98,
            normalize_adv=True,
            max_epochs=int(args.max_epochs),
            anchor_gate_abort=0.14,
            anchor_cand_abort=0.12,
            anchor_target_abort=0.14,
            use_cached_trunk=True,
        )
        max_kl = max_anchor_kl(met)
        nan_trips = int(met.get("nan_trips", 0))
        kl_coef = adapt_kl(kl_coef, max_kl, kl_floor=kl_floor)

        beh = _lane_summary(lanes, int(args.rng_seed))
        rec: dict[str, Any] = {
            "update": upd,
            "warmup": warmup,
            "seat0_games": s0,
            "seat1_games": s1,
            "kl": round(max_kl, 6),
            "kl_coef_next": round(kl_coef, 5),
            "nan_count": nan_trips,
            "anchor_abort": int(met.get("anchor_abort", 0) or 0),
            "behavior": beh,
            "ppo_metrics": met,
            "time_sec": round(time.monotonic() - t0, 1),
        }
        history.append(rec)
        print(
            f"  upd {upd:2d}/{args.updates}: roll={beh['wins']}/{beh['games']} "
            f"({beh['wr']*100:.1f}%) s0={s0} s1={s1} "
            f"ab_me={beh['agent_ability_total']}({beh['games_with_agent_ability']}g) "
            f"ab_op={beh['opp_ability_total']}({beh['games_with_opp_ability']}g) "
            f"st_me={beh['agent_ability_state_ticks']}({beh['games_with_agent_ability_state']}g) "
            f"st_op={beh['opp_ability_state_ticks']}({beh['games_with_opp_ability_state']}g) "
            f"el={beh['avg_elixir']} <3={beh['under_3_el_rate']*100:.1f}% "
            f"kl={max_kl:.5f} nan={nan_trips} ({rec['time_sec']:.1f}s)",
            flush=True,
        )

        if met.get("error"):
            abort_reason = f"ppo_error:{met.get('error')}"
        elif met.get("anchor_abort"):
            abort_reason = "anchor_abort"
        elif nan_trips > 0:
            abort_reason = f"nan_trips:{nan_trips}"

        do_save = (upd % int(args.save_every) == 0) or (upd == int(args.updates)) or (abort_reason is not None)
        if do_save and nan_trips == 0 and not met.get("error"):
            ck_path = out_dir / f"Everlight_allrounder_{args.arm}_upd{upd:03d}.pt"
            _save_ckpt(tpl, model, ck_path, {"update": upd, "kl": max_kl, "history_index": len(history) - 1})
            saved.append({"update": upd, "path": str(ck_path), "sha256": sha256_file(ck_path), "wr": beh["wr"]})
            rec["saved_ckpt"] = str(ck_path)

        report = {
            "arm": args.arm,
            "config": vars(args),
            "anchor_r3_sha256": sha256_file(R3_CKPT),
            "init_ckpt": str(init_ckpt),
            "init_ckpt_sha256": sha256_file(init_ckpt),
            "pool": str(pool_path),
            "pool_sha256": sha256_file(pool_path),
            "updates_completed": len(history),
            "abort_reason": abort_reason,
            "saved_checkpoints": saved,
            "history": history,
            "elapsed_seconds": round(time.monotonic() - t_all, 1),
        }
        (out_dir / "train_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        if abort_reason is not None:
            print(f"[allrounder_r4/{args.arm}] ABORT: {abort_reason}", flush=True)
            break

    print(
        f"[allrounder_r4/{args.arm}] DONE updates={len(history)} saved={len(saved)} "
        f"abort={abort_reason} wall={round(time.monotonic()-t_all, 1)}s",
        flush=True,
    )
    return 0 if abort_reason is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
