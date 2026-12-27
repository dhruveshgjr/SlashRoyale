"""Task B3: Train first red-side "bullies" against frozen r3 on four weak live decks.

Adapts ``hog26/train_red_exploiters.py`` mechanics (read-only prior art) to the
pool_v3 modal live decks + reconstructed evolved/heroes. Blue is frozen r3;
Red is a trainable FirstLight/PPO policy initialised from v80 with a frozen v80
KL anchor. Qualification uses the exact ``hog26.live_pool_eval`` bridge harness
(SyncedFirstLightBridge for r3, FirstLightBridge for the red policy).

NEW FILES ONLY: writes exclusively inside ``artifacts/bullies/v1/``. No blue
training, no live games, no gate change, no promotion, no commit.

Usage::

    .venv/bin/python -m hog26.train_bullies --stage decks
    .venv/bin/python -m hog26.train_bullies --stage qualify-baseline --deck "Royal Hogs" --workers 12
    .venv/bin/python -m hog26.train_bullies --stage train --deck "Royal Hogs" --workers 12
    .venv/bin/python -m hog26.train_bullies --stage qualify-bully --deck "Royal Hogs" --workers 12
    .venv/bin/python -m hog26.train_bullies --stage report
    .venv/bin/python -m hog26.train_bullies --stage all --workers 12
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

import torch

from hog26 import finetune_everlight as fe
from hog26 import live_pool as lp
from hog26 import live_pool_eval as lpe
from hog26.league4_sim import DEFAULT_CLIENT, HOG26_HERO_IG, DeckSpec, build_seat_forms, make_league4_env
from hog26.stageC_league4 import adapt_kl, max_anchor_kl

ROOT = fe.ROOT
R3_CKPT = ROOT / "artifacts" / "Everlight_blue_league_r3" / "best_blue.pt"
R3_SHA = "55a2c60f60ca3b426331beadf015d674eb1f2cd48012d11c92ab402aaccd3e30"
V80_CKPT = Path(lp.V80_CKPT)
POOL_V3 = ROOT / "artifacts" / "live_pool_v3" / "pool_v3.json"
OUT_ROOT = ROOT / "artifacts" / "bullies" / "v1"

ARCHETYPES: tuple[str, ...] = (
    "Royal Hogs",
    "Graveyard",
    "Sparky",
    "Elixir Golem",
    "Log Bait",
    "Bridge Spam / Pekka",
    "Goblin Drill",
)
VALID_GYMS: tuple[str, ...] = ("stock", "accurate")
DEFAULT_GYM = "accurate"
EVAL_SEED_BASE = 91000
HOLDOUT_N = 16
QUAL_SEED_BASE = 92000
EVAL_N = 40
TRAIN_SEED_BASE = 700000
TRAIN_DECK_STRIDE = 10000
TRAIN_UPD_STRIDE = 100
TRAIN_LANES = 16
MAX_UPDATES = 30
EVAL_EVERY = 5
MAX_MINUTES_PER_DECK = 30.0
MAX_TOTAL_MINUTES = 180.0
EARLY_STOP_WR = 0.75

# Seed blocks that must never be crossed (includes pool_v3 + ghost pilot ranges).
EXTRA_RESERVED: tuple[tuple[str, int, int], ...] = (
    ("pool_v3 60000..60300", 60000, 60300),
    ("ghost pilot 80000..80300", 80000, 80300),
)
START_MONOTONIC = time.monotonic()
TASK_START_FILE = ROOT / "artifacts" / "bullies" / "v1" / "task_start.json"
TASK_WINDOWS_FILE = ROOT / "artifacts" / "bullies" / "v1" / "task_windows.json"
B3_ORIGINAL_WALL_DEFAULT = 10851.3


def _load_windows() -> list[dict[str, Any]]:
    if not TASK_WINDOWS_FILE.is_file():
        return []
    raw = json.loads(TASK_WINDOWS_FILE.read_text(encoding="utf-8"))
    return raw if isinstance(raw, list) else []


def _get_or_create_window(window: str, budget_minutes: float = MAX_TOTAL_MINUTES) -> dict[str, Any]:
    """Return existing named window record or append a new one on first use."""
    windows = _load_windows()
    for w in windows:
        if w.get("window") == window:
            return w
    rec = {
        "window": str(window),
        "start_epoch": time.time(),
        "budget_minutes": int(budget_minutes) if float(budget_minutes).is_integer() else float(budget_minutes),
    }
    windows.append(rec)
    TASK_WINDOWS_FILE.parent.mkdir(parents=True, exist_ok=True)
    TASK_WINDOWS_FILE.write_text(json.dumps(windows, indent=2) + "\n", encoding="utf-8")
    return rec


def _task_elapsed(window: str | None = None, budget_minutes: float = MAX_TOTAL_MINUTES) -> float:
    """Cumulative wall seconds for the active window (or legacy task_start.json)."""
    if window:
        w = _get_or_create_window(window, budget_minutes=budget_minutes)
        return max(0.0, time.time() - float(w["start_epoch"]))
    if TASK_START_FILE.is_file():
        start = float(json.loads(TASK_START_FILE.read_text(encoding="utf-8"))["start_epoch"])
    else:
        # First B3 artifact directory creation time (stage decks / baseline launch).
        start = (ROOT / "artifacts" / "bullies").stat().st_mtime
        TASK_START_FILE.parent.mkdir(parents=True, exist_ok=True)
        TASK_START_FILE.write_text(json.dumps({"start_epoch": start}, indent=2) + "\n", encoding="utf-8")
    return max(0.0, time.time() - start)


def _read_b3_original() -> dict[str, Any]:
    """Read preserved original B3 accounting without mutating task_start.json."""
    sp = OUT_ROOT / "stats.json"
    if sp.is_file():
        try:
            old = json.loads(sp.read_text(encoding="utf-8"))
            if isinstance(old.get("b3_original"), dict):
                return dict(old["b3_original"])
            if "wall_seconds_b3_original" in old:
                return {
                    "budget_exceeded": True,
                    "wall_seconds": float(old["wall_seconds_b3_original"]),
                }
            if "wall_seconds" in old:
                return {
                    "budget_exceeded": bool((old.get("stop_conditions") or {}).get("budget_exceeded", True)),
                    "wall_seconds": float(old["wall_seconds"]),
                }
        except Exception:
            pass
    return {"budget_exceeded": True, "wall_seconds": B3_ORIGINAL_WALL_DEFAULT}


def slug(archetype: str) -> str:
    return "_".join(archetype.lower().replace("/", " ").split())


def deck_dir(archetype: str, out_root: Path | None = None) -> Path:
    return (OUT_ROOT if out_root is None else Path(out_root)) / slug(archetype)


def parse_delay_arg(raw: str | int | tuple[int, int] | None) -> int | tuple[int, int] | None:
    """Parse CLI delay spec: ``None``, ``'40'``, or asymmetric ``'38,40'``."""
    if raw is None:
        return None
    if isinstance(raw, int):
        if raw < 0:
            raise ValueError(f"delay must be >= 0, got {raw}")
        return raw
    if isinstance(raw, tuple):
        if len(raw) != 2 or raw[0] < 0 or raw[1] < 0:
            raise ValueError(f"delay pair must be two non-negative ints, got {raw!r}")
        return (int(raw[0]), int(raw[1]))
    s = str(raw).strip()
    if not s:
        return None
    if "," in s:
        parts = [p.strip() for p in s.split(",")]
        if len(parts) != 2:
            raise ValueError(f"delay pair must be 'blue,red', got {raw!r}")
        pair = (int(parts[0]), int(parts[1]))
        if pair[0] < 0 or pair[1] < 0:
            raise ValueError(f"delay pair must be >= 0, got {pair!r}")
        return pair
    val = int(s)
    if val < 0:
        raise ValueError(f"delay must be >= 0, got {val}")
    return val


def seat_for_game(idx: int, upd: int = 0) -> int:
    """Balanced seat alternation across lanes and updates (0=Blue, 1=Red)."""
    return (int(idx) + int(upd)) % 2


def build_bully_env(
    blue: DeckSpec,
    red: DeckSpec,
    *,
    client: str = DEFAULT_CLIENT,
    decision_ms: int = 500,
    gym: str = DEFAULT_GYM,
    deploy_delay_ticks: int | tuple[int, int] | None = None,
    cycle_delay_ticks: int | tuple[int, int] | None = None,
) -> Any:
    """Construct training/validation env for ``gym`` in ``{'stock', 'accurate'}``."""
    if gym == "accurate":
        from hog26.accurate_gym_v2 import build_accurate_env_v2

        kw: dict[str, Any] = {
            "client": client,
            "decision_ms": decision_ms,
            "randomize_shuffle": True,
            "match_card_levels": True,
            "ability_buttons": None,
        }
        if deploy_delay_ticks is not None:
            kw["deploy_delay_ticks"] = deploy_delay_ticks
        if cycle_delay_ticks is not None:
            kw["cycle_delay_ticks"] = cycle_delay_ticks
        return build_accurate_env_v2(blue, red, **kw)
    if gym == "stock":
        return make_league4_env(
            blue, red, client=client, command_delay_ticks=20, decision_ms=decision_ms
        )
    raise ValueError(f"unknown gym {gym!r}; expected one of {VALID_GYMS}")


def _extract_best_update(deck_entry: Mapping[str, Any]) -> int | None:
    best_upd = deck_entry.get("best_update")
    if best_upd is None:
        best_upd = (deck_entry.get("train") or {}).get("best_update")
    if best_upd is None:
        best_upd = (deck_entry.get("eval") or {}).get("update")
    return None if best_upd is None else int(best_upd)


def is_strictly_qualified(deck_entry: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Strict bully qualification gate: trained, error-free, deterministic, > baseline."""
    reasons: list[str] = []
    b = deck_entry.get("qual_baseline")
    x = deck_entry.get("qual_bully")
    det = deck_entry.get("determinism") or {}
    if not b or not x:
        return False, ["missing_qualification"]
    b_err = b.get("errors")
    x_err = x.get("errors")
    if b_err != 0 or x_err != 0:
        reasons.append(f"errors(base={b_err},bully={x_err})")
    if det.get("passed") is not True:
        reasons.append("determinism_not_passed")
    best_upd = _extract_best_update(deck_entry)
    if best_upd is None or best_upd <= 0:
        reasons.append(f"untrained_best_update({best_upd})")
    b_wr = b.get("red_wr_pct")
    x_wr = x.get("red_wr_pct")
    if b_wr is None or x_wr is None:
        reasons.append("missing_red_wr_pct")
    else:
        if float(x_wr) <= float(b_wr):
            reasons.append(f"red_wr_not_above_baseline(bully={x_wr},base={b_wr})")
        if float(x_wr) < 50.0:
            reasons.append(f"red_wr_below_50(bully={x_wr})")
    return (not reasons), reasons


def assert_seeds(
    *,
    qual_seed_base: int = QUAL_SEED_BASE,
    qual_n: int = EVAL_N,
    holdout_seed_base: int = EVAL_SEED_BASE,
    holdout_n: int = HOLDOUT_N,
) -> dict[str, Any]:
    """Verify disjointness of all bully seed blocks from reserved ranges and each other."""
    train_lo = TRAIN_SEED_BASE
    train_hi = (
        TRAIN_SEED_BASE
        + len(ARCHETYPES) * TRAIN_DECK_STRIDE
        + (MAX_UPDATES + 1) * TRAIN_UPD_STRIDE
        + TRAIN_LANES
    )
    hold_lo, hold_hi = int(holdout_seed_base), int(holdout_seed_base) + int(holdout_n)
    qual_lo, qual_hi = int(qual_seed_base), int(qual_seed_base) + int(qual_n)
    blocks = [
        ("training", train_lo, train_hi),
        ("heldout_eval", hold_lo, hold_hi),
        ("qualification", qual_lo, qual_hi),
    ]
    for label, lo, hi in blocks:
        lp.assert_seed_range_disjoint(lo, hi - lo)
        for rlabel, rlo, rhi in EXTRA_RESERVED:
            if lo < rhi and hi > rlo:
                raise AssertionError(f"B3 {label} [{lo},{hi}) overlaps {rlabel} [{rlo},{rhi})")
    for i in range(len(blocks)):
        for j in range(i + 1, len(blocks)):
            l1, a1, b1 = blocks[i]
            l2, a2, b2 = blocks[j]
            if a1 < b2 and b1 > a2:
                raise AssertionError(f"B3 {l1} [{a1},{b1}) overlaps {l2} [{a2},{b2})")
    return {
        "training": f"{TRAIN_SEED_BASE}+deck_idx*{TRAIN_DECK_STRIDE}+upd*{TRAIN_UPD_STRIDE}+lane ({TRAIN_LANES} lanes)",
        "training_span": [train_lo, train_hi],
        "heldout_eval": f"{hold_lo}..{hold_hi - 1}",
        "heldout_eval_span": [hold_lo, hold_hi],
        "qualification": f"{qual_lo}..{qual_hi - 1}",
        "qualification_span": [qual_lo, qual_hi],
        "determinism_recheck": f"{qual_lo}..{qual_lo + 1}",
        "asserted_disjoint_from": [
            *(f"{lbl} [{lo},{hi})" for lbl, lo, hi in lp.RESERVED_SEED_RANGES),
            *(f"{lbl} [{lo},{hi})" for lbl, lo, hi in EXTRA_RESERVED),
        ],
    }


def verify_precondition() -> dict[str, Any]:
    raw = R3_CKPT.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != R3_SHA:
        raise AssertionError(f"r3 sha256 mismatch: {sha} != {R3_SHA}")
    return {"r3_ckpt": str(R3_CKPT.resolve()), "r3_sha256": sha,
            "v80_ckpt": str(V80_CKPT.resolve()), "pool_v3": str(POOL_V3.resolve())}


def choose_decks(
    archetypes: tuple[str, ...] | list[str] | None = None,
    *,
    gym: str = DEFAULT_GYM,
    client: str = DEFAULT_CLIENT,
    deploy_delay_ticks: int | tuple[int, int] | None = None,
    cycle_delay_ticks: int | tuple[int, int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Modal (cards, evolved, heroes) tuple per archetype, tie lexicographic."""
    specs = json.loads(POOL_V3.read_text(encoding="utf-8"))
    if len(specs) != 300:
        raise AssertionError(f"pool_v3 has {len(specs)} specs, expected 300")
    target_archs = tuple(ARCHETYPES if archetypes is None else archetypes)
    chosen: dict[str, dict[str, Any]] = {}
    for arch in target_archs:
        rows = [s for s in specs if s["opp_archetype"] == arch]
        if not rows:
            raise AssertionError(f"no pool_v3 specs for {arch}")
        counts = Counter(
            (tuple(s["deck"]), tuple(s.get("evolved", ())), tuple(s.get("heroes", ())))
            for s in rows
        )
        # Most frequent; lexicographic tie-break on the full (cards, evolved, heroes) key.
        key, support = min(counts.items(), key=lambda kv: (-kv[1], repr(kv[0])))
        deck, evolved, heroes = key
        if len(deck) != 8 or len(set(deck)) != 8:
            raise AssertionError(f"invalid modal deck for {arch}: {deck}")
        if not set(evolved).issubset(deck) or not set(heroes).issubset(deck):
            raise AssertionError(f"forms not subset of deck for {arch}")
        forms = build_seat_forms(deck, evolved, heroes)
        # Engine validation: build the exact seat pair used in training + eval.
        red_spec = DeckSpec(f"bully_{slug(arch)}", deck, evolved, heroes)
        env = build_bully_env(
            HOG26_HERO_IG, red_spec, client=client, decision_ms=500,
            gym=gym, deploy_delay_ticks=deploy_delay_ticks,
            cycle_delay_ticks=cycle_delay_ticks,
        )
        env.reset(seed=EVAL_SEED_BASE)
        env.close()
        chosen[arch] = {
            "archetype": arch, "slug": slug(arch), "deck": list(deck),
            "evolved": list(evolved), "heroes": list(heroes), "seat_forms": forms,
            "support_count": support, "archetype_pool_count": len(rows),
            "distinct_variants": len(counts),
            "deck_spec": {"name": red_spec.name, "cards": list(red_spec.cards),
                          "evolved": list(red_spec.evolved), "heroes": list(red_spec.heroes)},
        }
    return chosen


# ---------------------------------------------------------------------------
# Training (frozen model-driven r3 via fe._lockstep_games, balanced seats)
# ---------------------------------------------------------------------------

def _train_specs(
    deck_choice: dict[str, Any],
    deck_idx: int,
    upd: int,
    n_games: int,
    seed_base: int,
    client: str,
    *,
    gym: str = DEFAULT_GYM,
    deploy_delay_ticks: int | tuple[int, int] | None = None,
    cycle_delay_ticks: int | tuple[int, int] | None = None,
) -> list[dict[str, Any]]:
    bully = deck_choice["deck_spec"]
    bully_deck = DeckSpec(
        bully["name"], tuple(bully["cards"]), tuple(bully["evolved"]), tuple(bully["heroes"])
    )
    out: list[dict[str, Any]] = []
    for i in range(n_games):
        # Trainable bully alternates seats across lanes and updates: 0=BLUE, 1=RED.
        seat = seat_for_game(i, upd)
        blue_deck = bully_deck if seat == 0 else HOG26_HERO_IG
        red_deck_ = HOG26_HERO_IG if seat == 0 else bully_deck

        def _factory(
            dms: int,
            _b: DeckSpec = blue_deck,
            _r: DeckSpec = red_deck_,
            _cl: str = client,
            _gym: str = gym,
            _dd: int | tuple[int, int] | None = deploy_delay_ticks,
            _cd: int | tuple[int, int] | None = cycle_delay_ticks,
        ):
            return build_bully_env(
                _b, _r, client=_cl, decision_ms=dms, gym=_gym,
                deploy_delay_ticks=_dd, cycle_delay_ticks=_cd,
            )

        out.append({
            "policy_key": "r3",
            "opp_kind": "r3",
            "dname": deck_choice["slug"],
            "deck_pair": [list(blue_deck.cards), list(red_deck_.cards)],
            "seat": seat,
            "decision_ms": 500,
            "seed": int(seed_base) + i,
            "env_factory": _factory,
        })
    return out


def _eval_red_v80(
    model: torch.nn.Module,
    blue_opp: torch.nn.Module,
    deck_choice: dict[str, Any],
    client: str,
    device: str,
    n_games: int = HOLDOUT_N,
    seed_base: int = EVAL_SEED_BASE,
    *,
    gym: str = DEFAULT_GYM,
    deploy_delay_ticks: int | tuple[int, int] | None = None,
    cycle_delay_ticks: int | tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Greedy bully WR on fixed held-out seeds, balanced seats, frozen r3."""
    specs = _train_specs(
        deck_choice, 0, 0, n_games, seed_base, client,
        gym=gym, deploy_delay_ticks=deploy_delay_ticks,
        cycle_delay_ticks=cycle_delay_ticks,
    )
    model.eval()
    lanes = fe._lockstep_games(
        model, agent_mode="greedy", agent_gate_bias=0.50, opp_gate_bias=0.50,
        capture=False, opp_models={"r3": blue_opp}, specs=specs, device=device,
        decision_ms=500, max_sim_seconds=fe.DEFAULT_MAX_SIM_SECONDS,
        anchor_model=None, anchor_shared=False, cache_encoded=False, trunk_dtype=None,
    )
    wins = sum(1 for l in lanes if l.get("won"))
    steps = [int(l.get("steps", 0)) for l in lanes]
    seat0 = sum(1 for l in lanes if int(l.get("seat", 1)) == 0)
    seat1 = sum(1 for l in lanes if int(l.get("seat", 1)) == 1)
    return {
        "n_games": len(lanes), "wins_red": wins, "wr_red": round(wins / max(1, len(lanes)), 4),
        "mean_steps": round(sum(steps) / max(1, len(steps)), 1),
        "seat_counts": {"0": seat0, "1": seat1},
        "gym": gym,
    }


def _save_red(model: torch.nn.Module, template: dict[str, Any], path: Path,
              meta: dict[str, Any]) -> None:
    ckpt = dict(template)
    ckpt["model_state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    ckpt["bully_meta"] = meta
    torch.save(ckpt, path)


def train_one_deck(deck_choice: dict[str, Any], deck_idx: int, args: argparse.Namespace,
                   device: str, r3_opp: torch.nn.Module, v80_template: dict[str, Any],
                   v80_sd: dict[str, Any]) -> dict[str, Any]:
    arch = deck_choice["archetype"]
    out_root = getattr(args, "out_root", OUT_ROOT)
    gym = getattr(args, "gym", DEFAULT_GYM)
    deploy_delay = parse_delay_arg(getattr(args, "deploy_delay_ticks", None))
    cycle_delay = parse_delay_arg(getattr(args, "cycle_delay_ticks", None))
    out = deck_dir(arch, out_root)
    out.mkdir(parents=True, exist_ok=True)
    t_deck = time.monotonic()
    print(f"\n=== BULLY TRAIN: {arch} {deck_choice['deck']} evo={deck_choice['evolved']} "
          f"hero={deck_choice['heroes']} support={deck_choice['support_count']} gym={gym} ===", flush=True)

    model = fe.load_model(device, v80_sd)
    anchor = fe.load_model(device, v80_sd)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    baseline = _eval_red_v80(
        model, r3_opp, deck_choice, args.client, device,
        gym=gym, deploy_delay_ticks=deploy_delay, cycle_delay_ticks=cycle_delay,
    )
    print(f"  [baseline v80 vs r3] bully WR={baseline['wr_red']*100:.1f}% "
          f"({baseline['wins_red']}/{baseline['n_games']}) seats={baseline['seat_counts']}", flush=True)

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
        {"params": other_actor_params, "lr": 1.5e-5},
        {"params": gate_params, "lr": 5.0e-6},
    ])

    kl_coef, kl_floor = 0.02, 0.01
    best_eval = dict(baseline)
    best_upd = 0
    _save_red(model, v80_template, out / "best_red.pt",
              {"archetype": arch, "update": 0, "eval": baseline})
    history: list[dict[str, Any]] = []
    early_streak = 0
    early_stopped = False
    time_capped = False
    cap_s = float(args.max_minutes_per_deck) * 60.0

    for upd in range(1, int(args.updates) + 1):
        elapsed = time.monotonic() - t_deck
        if elapsed >= cap_s:
            time_capped = True
            print(f"  [deck time cap] {elapsed/60:.1f}m >= {args.max_minutes_per_deck}m at upd {upd-1}", flush=True)
            break
        if _task_elapsed(getattr(args, "window", None), args.max_total_minutes) >= float(args.max_total_minutes) * 60.0:
            print("  [total budget cap] reached", flush=True)
            break

        seed_base = TRAIN_SEED_BASE + deck_idx * TRAIN_DECK_STRIDE + upd * TRAIN_UPD_STRIDE
        specs = _train_specs(
            deck_choice, deck_idx, upd, int(args.lanes), seed_base, args.client,
            gym=gym, deploy_delay_ticks=deploy_delay, cycle_delay_ticks=cycle_delay,
        )
        t0 = time.perf_counter()
        lanes = fe._lockstep_games(
            model, agent_mode="sample", agent_gate_bias=0.50, opp_gate_bias=0.50,
            capture=True, opp_models={"r3": r3_opp}, specs=specs, device=device,
            decision_ms=500, max_sim_seconds=fe.DEFAULT_MAX_SIM_SECONDS,
            anchor_model=anchor, anchor_shared=True, cache_encoded=True, trunk_dtype=None,
        )
        episodes = fe.episodes_from_lanes(lanes)
        wins = sum(1 for l in lanes if l.get("won"))
        roll_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        anchor_cache = fe._anchor_cache_from_captures(episodes)
        if anchor_cache is None:
            anchor_cache = fe.replay_anchor_cache5(anchor, episodes, device, 128)
        met = fe.ppo_update4(
            model, episodes, opt_actor, opt_critic, anchor_cache, device=device,
            warmup=False, actor_params=actor_params, value_params=value_params,
            chunk=128, kl_coef=kl_coef, ent_coef=0.0, gamma=0.9997, lam=0.98,
            normalize_adv=False, max_epochs=2, anchor_gate_abort=0.25,
            anchor_cand_abort=0.25, anchor_target_abort=0.25, use_cached_trunk=True,
        )
        upd_s = time.perf_counter() - t1
        max_kl = max_anchor_kl(met)
        nan_trips = int(met.get("nan_trips", 0))
        kl_coef = adapt_kl(kl_coef, max_kl, kl_floor=kl_floor)
        rec: dict[str, Any] = {
            "update": upd, "seed_base": seed_base,
            "rollout_wins": wins, "rollout_games": len(lanes),
            "rollout_wr": round(wins / max(1, len(lanes)), 4),
            "kl_coef": round(kl_coef, 5), "max_kl": round(max_kl, 6),
            "nan_count": nan_trips,
            "rollout_sec": round(roll_s, 1), "update_sec": round(upd_s, 1),
            "wall_sec": round(time.monotonic() - t_deck, 1),
        }
        history.append(rec)
        print(f"  upd {upd:2d}/{args.updates}: roll={wins}/{len(lanes)} kl={max_kl:.5f} "
              f"nan={nan_trips} ({rec['rollout_sec']+rec['update_sec']:.1f}s, "
              f"elapsed {rec['wall_sec']/60:.1f}m)", flush=True)
        (out / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

        if nan_trips > 0:
            print(f"  [abort] nan_trips={nan_trips} at upd {upd}", flush=True)
            break

        if upd % int(args.eval_every) == 0 or upd == int(args.updates):
            if time.monotonic() - t_deck >= cap_s:
                time_capped = True
                print("  [deck time cap] reached during eval window", flush=True)
                break
            ev = _eval_red_v80(
                model, r3_opp, deck_choice, args.client, device,
                gym=gym, deploy_delay_ticks=deploy_delay, cycle_delay_ticks=cycle_delay,
            )
            rec["eval"] = ev
            (out / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
            print(f"  >>> [eval upd {upd}] red WR={ev['wr_red']*100:.1f}% "
                  f"({ev['wins_red']}/{ev['n_games']})", flush=True)
            if ev["wr_red"] > best_eval["wr_red"] or (
                ev["wr_red"] == best_eval["wr_red"] and ev["mean_steps"] < best_eval.get("mean_steps", 1e9)
            ):
                best_eval = dict(ev)
                best_upd = upd
                _save_red(model, v80_template, out / "best_red.pt",
                          {"archetype": arch, "update": upd, "eval": ev})
            if ev["wr_red"] >= EARLY_STOP_WR:
                early_streak += 1
                if early_streak >= 2:
                    early_stopped = True
                    print(f"  [early_stop] red WR >= {EARLY_STOP_WR} twice at upd {upd}", flush=True)
                    break
            else:
                early_streak = 0

    _save_red(model, v80_template, out / "last_red.pt",
              {"archetype": arch, "update": len(history), "best_update": best_upd})
    wall_s = round(time.monotonic() - t_deck, 1)
    result = {
        "archetype": arch, "gym": gym,
        "deploy_delay_ticks": list(deploy_delay) if isinstance(deploy_delay, tuple) else deploy_delay,
        "cycle_delay_ticks": list(cycle_delay) if isinstance(cycle_delay, tuple) else cycle_delay,
        "seat_symmetry": "alternating (lane+upd)%2",
        "baseline_v80_inprocess": baseline,
        "best_eval_inprocess": best_eval, "best_update": best_upd,
        "updates_run": len(history), "wall_seconds": wall_s,
        "early_stopped": early_stopped, "time_capped": time_capped,
        "best_red_path": str((out / "best_red.pt").resolve()),
        "last_red_path": str((out / "last_red.pt").resolve()),
        "history": history,
    }
    (out / "train_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# Qualification (exact pool_v3 / live_pool_eval bridge harness)
# ---------------------------------------------------------------------------

def _write_eval_pool(
    deck_choice: dict[str, Any],
    opp_ckpt: Path,
    path: Path,
    *,
    qual_seed_base: int = QUAL_SEED_BASE,
    n_games: int = EVAL_N,
) -> list[dict[str, Any]]:
    specs = []
    for i in range(n_games):
        specs.append({
            "seed": int(qual_seed_base) + i,
            "seat": i % 2,  # balanced 20/20 across seats (r3=seat, bully=1-seat)
            "opp_style": "v80_050",
            "opp_ckpt": str(opp_ckpt.absolute()),
            "opp_gate": 0.50,
            "deck": list(deck_choice["deck"]),
            "evolved": list(deck_choice["evolved"]),
            "heroes": list(deck_choice["heroes"]),
            "opp_archetype": deck_choice["archetype"],
            "decision_ms": 500,
        })
    path.write_text(json.dumps(specs, indent=2) + "\n", encoding="utf-8")
    return specs


def bridge_ckpt_alias(archetype: str, out_root: Path | None = None) -> Path:
    """Symlink alias containing 'Everlight' so FirstLightBridge selects YES_TREE.

    ``hog26/firstlight_bridge.resolve_checkpoint`` infers the FirstLight tree
    from the path substring ``'Everlight'`` / ``'FirstLight_CR_yes_delay'``;
    without it, any checkpoint under ``artifacts/bullies/v1/`` is loaded with
    the incompatible MAIN_TREE and ``load_policy_v4`` raises a contract error.
    The symlink resolves to the exact ``best_red.pt`` bytes (identical sha256).
    """
    out = deck_dir(archetype, out_root)
    alias = out / "Everlight_best_red.pt"
    target = out / "best_red.pt"
    if not alias.is_symlink():
        alias.symlink_to("best_red.pt")
    if alias.resolve() != target.resolve():
        raise AssertionError(f"bridge alias {alias} does not resolve to {target}")
    return alias


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_eval_arm(
    deck_choice: dict[str, Any],
    opp_ckpt: Path,
    arm: str,
    workers: int,
    seeds: list[int] | None = None,
    *,
    qual_seed_base: int = QUAL_SEED_BASE,
    gym: str = DEFAULT_GYM,
    out_root: Path | None = None,
) -> tuple[list[dict[str, Any]], Path, float]:
    out = deck_dir(deck_choice["archetype"], out_root)
    pool_path = out / f"eval_pool_{arm}.json"
    specs = _write_eval_pool(deck_choice, opp_ckpt, pool_path, qual_seed_base=qual_seed_base)
    if seeds is not None:
        specs = [s for s in specs if int(s["seed"]) in set(seeds)]
    tasks = []
    for s in specs:
        t = lpe._build_task(s, arm, str(R3_CKPT.resolve()))
        t["gym"] = gym
        tasks.append(t)
    t0 = time.monotonic()
    if workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(lpe._run_one, tasks, chunksize=1))
    else:
        rows = [lpe._run_one(t) for t in tasks]
    wall = round(time.monotonic() - t0, 1)
    rows_path = out / f"eval_rows_{arm}.jsonl"
    with rows_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"  [{arm}] {len(rows)} games ({gym}) in {wall}s | errors={sum(1 for r in rows if r.get('error'))} "
          f"| r3_wins={sum(1 for r in rows if r.get('win') == 1)}", flush=True)
    return rows, pool_path, wall


def _arm_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    done = [r for r in rows if r.get("error") is None and r.get("win") is not None]
    errors = [r for r in rows if r.get("error")]
    n = len(done)
    r3_w = sum(int(r["win"]) for r in done)
    red_w = n - r3_w
    r3_ci = lp.wilson90(r3_w, n)
    red_ci = [round(100.0 - r3_ci[1], 1), round(100.0 - r3_ci[0], 1)]
    ticks = sorted(int(r["ticks"]) for r in done)
    med_ticks = (ticks[n // 2] if n % 2 else 0.5 * (ticks[n // 2 - 1] + ticks[n // 2])) if n else None
    return {
        "n": n, "errors": len(errors), "error_samples": errors[:5],
        "r3_wins": r3_w, "r3_wr_pct": round(100.0 * r3_w / n, 1) if n else None,
        "r3_wilson90": r3_ci,
        "red_wins": red_w, "red_wr_pct": round(100.0 * red_w / n, 1) if n else None,
        "red_wilson90": red_ci,
        "overtime_n": sum(1 for r in done if r.get("overtime")),
        "median_ticks": med_ticks,
        "mean_min_opp_tower_hp": round(
            sum(float(r["min_opp_tower_hp"]) for r in done if r.get("min_opp_tower_hp") is not None)
            / max(1, sum(1 for r in done if r.get("min_opp_tower_hp") is not None)), 1
        ),
    }


def qualify_one_deck(deck_choice: dict[str, Any], arm_kind: str,
                     args: argparse.Namespace) -> dict[str, Any]:
    arch = deck_choice["archetype"]
    out_root = getattr(args, "out_root", OUT_ROOT)
    qual_seed_base = int(getattr(args, "qual_seed_base", QUAL_SEED_BASE))
    gym = getattr(args, "gym", DEFAULT_GYM)
    out = deck_dir(arch, out_root)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = V80_CKPT if arm_kind == "baseline" else bridge_ckpt_alias(arch, out_root)
    real = V80_CKPT if arm_kind == "baseline" else out / "best_red.pt"
    if not real.is_file():
        raise FileNotFoundError(f"missing {real}")
    print(f"\n=== QUALIFICATION {arm_kind.upper()}: {arch} | {ckpt.name} | gym={gym} "
          f"seeds={qual_seed_base}..{qual_seed_base + EVAL_N - 1} ===", flush=True)
    rows, pool_path, wall = _run_eval_arm(
        deck_choice, ckpt, arm_kind, args.workers,
        qual_seed_base=qual_seed_base, gym=gym, out_root=out_root,
    )
    summary = _arm_summary(rows)
    seat0 = sum(1 for r in rows if int(r.get("seat", 0)) == 0)
    seat1 = sum(1 for r in rows if int(r.get("seat", 0)) == 1)
    summary.update({"arm": arm_kind, "gym": gym, "opp_ckpt": str(ckpt.absolute()),
                    "real_ckpt": str(real.resolve()), "real_ckpt_sha256": _sha256(real),
                    "pool_path": str(pool_path.resolve()), "wall_seconds": wall,
                    "seat_counts": {"0": seat0, "1": seat1},
                    "seeds": [qual_seed_base, qual_seed_base + EVAL_N - 1]})
    (out / f"qual_{arm_kind}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def determinism_check(deck_choice: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    arch = deck_choice["archetype"]
    out_root = getattr(args, "out_root", OUT_ROOT)
    qual_seed_base = int(getattr(args, "qual_seed_base", QUAL_SEED_BASE))
    gym = getattr(args, "gym", DEFAULT_GYM)
    out = deck_dir(arch, out_root)
    ckpt = bridge_ckpt_alias(arch, out_root)
    orig = [json.loads(l) for l in (out / "eval_rows_bully.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by_seed = {int(r["seed"]): r for r in orig}
    seeds = [qual_seed_base, qual_seed_base + 1]
    re_rows, _, _ = _run_eval_arm(
        deck_choice, ckpt, "det", args.workers, seeds=seeds,
        qual_seed_base=qual_seed_base, gym=gym, out_root=out_root,
    )
    a, b = [], []
    for r in re_rows:
        o = by_seed[int(r["seed"])]
        a.append([int(o["win"]), int(o["ticks"])])
        b.append([int(r["win"]), int(r["ticks"])])
    passed = bool(a) and a == b
    res = {"passed": passed, "n_tasks": len(re_rows), "gym": gym,
           "det_a": [{"seed": s, "win": x[0], "ticks": x[1]} for s, x in zip(seeds, a)],
           "det_b": [{"seed": s, "win": x[0], "ticks": x[1]} for s, x in zip(seeds, b)]}
    (out / "determinism_check.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"  [determinism] passed={passed} a={a} b={b}", flush=True)
    return res


def _weakness_read(arch: str, base: dict[str, Any], bully: dict[str, Any],
                   deck_choice: dict[str, Any]) -> str:
    d = round(bully["red_wr_pct"] - base["red_wr_pct"], 1)
    dt = (bully["median_ticks"] or 0) - (base["median_ticks"] or 0)
    dmg = round(bully["mean_min_opp_tower_hp"] - base["mean_min_opp_tower_hp"], 1)
    cards = ", ".join(deck_choice["deck"])
    forms = (f"evo={','.join(deck_choice['evolved']) or 'none'}; "
             f"hero={','.join(deck_choice['heroes']) or 'none'}")
    return (
        f"Modal {arch} deck [{cards}] ({forms}). Red WR {base['red_wr_pct']:.1f}% -> "
        f"{bully['red_wr_pct']:.1f}% ({d:+.1f} pp; +{bully['red_wins'] - base['red_wins']} wins / {EVAL_N}); "
        f"median ticks {base['median_ticks']} -> {bully['median_ticks']} ({dt:+.0f}); "
        f"mean min r3 tower HP {base['mean_min_opp_tower_hp']} -> {bully['mean_min_opp_tower_hp']} ({dmg:+.1f}). "
        f"OT {base['overtime_n']} -> {bully['overtime_n']}. "
        "Read is descriptive of the exact r3-vs-modal-deck matchup under the pool_v3 bridge; "
        "no live-game or ladder claim."
    )


def render_report(stats: dict[str, Any]) -> str:
    L = [
        "# Task B3 — First red bullies vs frozen r3 on four weak live decks",
        "",
        f"Generated {stats['generated_utc']}. Training-only + eval-only; no blue training, "
        "no live games, no gate change, no promotion, no commit.",
        "",
        f"**QUALIFIED ({len(stats['qualified'])}/{len(stats['decks'])}): {', '.join(stats['qualified']) or 'none'}**",
        "",
        "## Setup",
        "",
        f"- Blue: frozen r3 `{stats['precondition']['r3_ckpt']}` (sha256 `{stats['precondition']['r3_sha256']}`).",
        f"- Red init + KL anchor: `{stats['precondition']['v80_ckpt']}`; PPO lanes={stats['config']['lanes']}, "
        "gate_bias=0.50 both seats, kl_coef start 0.02 / floor 0.01, same differential LRs as Task 16A.",
        "- Training Blue driver: frozen model-driven r3 via `fe._lockstep_games` (`opp_gate_bias=0.50`, "
        "in-process `InProcessBridge`); no SyncedFirstLightBridge inside training. "
        "**Qualification uses the exact pool_v3 harness** (`live_pool_eval._run_one`: "
        "r3 blue via SyncedFirstLightBridge live flags, red exploiter via FirstLightBridge gate 0.50).",
        f"- Per deck cap: {stats['config']['max_minutes_per_deck']} min / {stats['config']['updates']} updates; "
        f"eval every {stats['config']['eval_every']} updates on seeds {stats['seeds']['heldout_eval']} (n=16); "
        f"early stop if red eval WR >= {stats['config']['early_stop_wr']} twice in a row.",
        f"- Total wall budget: {stats['config']['max_total_minutes']} min; actual **{stats['wall_seconds']} s**.",
        *(
            [
                f"- Window accounting (`{stats['window']}`): budget={stats['window_budget_minutes']} min, "
                f"window_wall={stats['wall_seconds']} s, window_budget_exceeded={stats['window_budget_exceeded']}, "
                f"b3_original={stats['b3_original']['wall_seconds']} s (budget_exceeded={stats['b3_original']['budget_exceeded']}), "
                f"total_compute_seconds={stats['total_compute_seconds']} s."
            ]
            if stats.get("window")
            else []
        ),
        f"- Seeds: {json.dumps(stats['seeds'])}.",
        "",
        "## Chosen modal decks (pool_v3)",
        "",
        "| Archetype | support | variants | deck | evolved | heroes |",
        "|---|---:|---:|---|---|---|",
    ]
    for arch, d in stats["decks"].items():
        L.append(f"| {arch} | {d['support_count']}/{d['archetype_pool_count']} | {d['distinct_variants']} | "
                 f"{', '.join(d['deck'])} | {', '.join(d['evolved']) or '-'} | {', '.join(d['heroes']) or '-'} |")
    L += [
        "",
        f"## Qualification ({stats['config']['qualification_seeds']} fresh seeds {stats['seeds']['qualification']}, balanced seats, gym={stats['config'].get('gym', 'stock')})",
        "",
        "| Archetype | baseline v80 red WR (Wilson90) | exploiter red WR (Wilson90) | Δ pp | r3 WR (Wilson90) | errors | det | QUALIFIED |",
        "|---|---|---|---:|---|---:|---|---|",
    ]
    for arch, r in stats["decks"].items():
        b, x, det = r.get("qual_baseline"), r.get("qual_bully"), r["determinism"]
        if b is None or x is None:
            L.append(f"| {arch} | {'pending' if b is None else f'{b['red_wins']}/{b['n']} = {b['red_wr_pct']:.1f}% {_fmt(b['red_wilson90'])}'} | pending | - | pending | - | pending | no |")
            continue
        delta = round(x["red_wr_pct"] - b["red_wr_pct"], 1)
        L.append(
            f"| {arch} | {b['red_wins']}/{b['n']} = {b['red_wr_pct']:.1f}% {_fmt(b['red_wilson90'])} | "
            f"{x['red_wins']}/{x['n']} = {x['red_wr_pct']:.1f}% {_fmt(x['red_wilson90'])} | {delta:+.1f} | "
            f"{x['r3_wins']}/{x['n']} = {x['r3_wr_pct']:.1f}% {_fmt(x['r3_wilson90'])} | "
            f"{b['errors'] + x['errors']} | "
            f"{'pending' if det['passed'] is None else ('pass' if det['passed'] else 'FAIL')} | "
            f"{'**YES**' if r['qualified'] else 'no'} |"
        )
    L += ["", "## Training trajectory (in-process holdout, 16 seeds)", ""]
    for arch, r in stats["decks"].items():
        if "train" not in r:
            L.append(f"- **{arch}**: pending")
            continue
        t = r["train"]
        evs = [f"u{h['update']}={h['eval']['wr_red']*100:.1f}%" for h in t["history"] if "eval" in h]
        L.append(f"- **{arch}**: baseline {t['baseline_v80_inprocess']['wr_red']*100:.1f}% -> "
                 f"best {t['best_eval_inprocess']['wr_red']*100:.1f}% (upd {t['best_update']}); "
                 f"{t['updates_run']} updates, {t['wall_seconds']} s, early_stop={t['early_stopped']}, "
                 f"time_capped={t['time_capped']}; evals: {', '.join(evs) or 'none'}.")
    L += ["", "## Wall times", ""]
    for arch, r in stats["decks"].items():
        tr = r.get("train", {}).get("wall_seconds")
        qb = r.get("qual_baseline", {}).get("wall_seconds")
        qx = r.get("qual_bully", {}).get("wall_seconds")
        L.append(f"- {arch}: train {tr if tr is not None else '-'} s; "
                 f"qual baseline {qb if qb is not None else '-'} s; "
                 f"qual bully {qx if qx is not None else '-'} s; det {r['determinism_wall_seconds']} s.")
    L += ["", "## Short read of exploited weaknesses", ""]
    for arch, r in stats["decks"].items():
        L.append(f"- **{arch}**: {r['weakness_read']}")
    L += ["", "## STOP conditions", ""]
    for k, v in stats["stop_conditions"].items():
        L.append(f"- {k}: {v}")
    L.append(f"- **Any STOP fired: {stats['any_stop_fired']}**")
    L += ["", "## Limitations", "",
          "- r3 sim remains uncalibrated vs live v80 (pool_v3 55.0% vs live 46.81%, +8.2 pp); "
          "these bully numbers are sim-vs-sim and carry no live-win claim.",
          "- Training used in-process frozen-model Blue rather than SyncedFirstLightBridge; "
          "qualification closes that gap with the exact pool_v3 bridge harness.",
          "- Modal deck+forms come from pool_v3 reconstruction, not authoritative live decks.",
          ""]
    return "\n".join(L)


def _fmt(ci: list[float]) -> str:
    return f"[{ci[0]:.1f}, {ci[1]:.1f}]"


def write_report() -> dict[str, Any]:
    stats = json.loads((OUT_ROOT / "stats.json").read_text(encoding="utf-8"))
    (OUT_ROOT / "BULLIES_REPORT.md").write_text(render_report(stats), encoding="utf-8")
    return stats


def assemble_stats(args: argparse.Namespace) -> dict[str, Any]:
    out_root = Path(getattr(args, "out_root", OUT_ROOT))
    out_root.mkdir(parents=True, exist_ok=True)
    gym = getattr(args, "gym", DEFAULT_GYM)
    qual_seed_base = int(getattr(args, "qual_seed_base", QUAL_SEED_BASE))
    deploy_delay = parse_delay_arg(getattr(args, "deploy_delay_ticks", None))
    cycle_delay = parse_delay_arg(getattr(args, "cycle_delay_ticks", None))
    choices = choose_decks(
        gym=gym, client=getattr(args, "client", DEFAULT_CLIENT),
        deploy_delay_ticks=deploy_delay, cycle_delay_ticks=cycle_delay,
    )
    decks: dict[str, Any] = {}
    stop: dict[str, Any] = {}
    total_err = 0
    det_failed = []
    for arch in ARCHETYPES:
        d = dict(choices[arch])
        out = deck_dir(arch, out_root)
        tp, bp, xp, dp = (out / "train_result.json", out / "qual_baseline.json",
                          out / "qual_bully.json", out / "determinism_check.json")
        if tp.is_file():
            d["train"] = json.loads(tp.read_text(encoding="utf-8"))
        if bp.is_file():
            d["qual_baseline"] = json.loads(bp.read_text(encoding="utf-8"))
        if xp.is_file():
            d["qual_bully"] = json.loads(xp.read_text(encoding="utf-8"))
        det_run = dp.is_file()
        if det_run:
            d["determinism"] = json.loads(dp.read_text(encoding="utf-8"))
        else:
            d["determinism"] = {"passed": None, "status": "pending"}
        dwp = out / "determinism_wall.json"
        d["determinism_wall_seconds"] = (
            json.loads(dwp.read_text(encoding="utf-8"))["wall_seconds"] if dwp.is_file() else 0.0
        )
        if "qual_baseline" in d and "qual_bully" in d:
            det = d["determinism"]
            e = int(d["qual_baseline"]["errors"]) + int(d["qual_bully"]["errors"])
            total_err += e
            if det_run and not det["passed"]:
                det_failed.append(arch)
            qual_ok, qual_reasons = is_strictly_qualified(d)
            d["qualified"] = bool(qual_ok)
            d["qualification_reasons"] = qual_reasons
            d["pending_determinism"] = not det_run
            d["weakness_read"] = _weakness_read(arch, d["qual_baseline"], d["qual_bully"], d)
        else:
            d["qualified"] = False
            d["qualification_reasons"] = ["pending"]
            d["weakness_read"] = "pending"
        decks[arch] = d
    window = getattr(args, "window", None)
    b3_orig = _read_b3_original() if window else None
    win_wall = round(_task_elapsed(window, args.max_total_minutes), 1)
    win_budget_min = float(args.max_total_minutes)
    if window:
        wrec = _get_or_create_window(window, budget_minutes=args.max_total_minutes)
        win_budget_min = float(wrec.get("budget_minutes", args.max_total_minutes))
    win_exceeded = win_wall >= win_budget_min * 60.0
    stop = {
        "errors_above_2": total_err > 2,
        "determinism_failed": bool(det_failed),
        "seed_clash": False,
        "chosen_deck_engine_validation_failed": False,
        "budget_exceeded": bool(win_exceeded),
    }
    stats = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_seconds": win_wall,
        "precondition": verify_precondition(),
        "config": {
            "lanes": args.lanes, "updates": args.updates, "eval_every": args.eval_every,
            "eval_games": HOLDOUT_N, "max_minutes_per_deck": args.max_minutes_per_deck,
            "max_total_minutes": args.max_total_minutes,
            "early_stop_wr": EARLY_STOP_WR, "gate_bias": 0.50,
            "opp_gate": 0.50, "qualification_seeds": EVAL_N, "workers": args.workers,
            "gym": gym,
            "deploy_delay_ticks": list(deploy_delay) if isinstance(deploy_delay, tuple) else deploy_delay,
            "cycle_delay_ticks": list(cycle_delay) if isinstance(cycle_delay, tuple) else cycle_delay,
            "seat_symmetry": "training=(lane+upd)%2, qualification=i%2",
            "strict_qualification": "best_update>0 AND bully_wr>base_wr AND bully_wr>=50.0 AND errors==0 AND det_pass",
            "training_blue_driver": "in-process frozen r3 model via fe._lockstep_games (opp_gate_bias=0.50)",
            "qualification_harness": "live_pool_eval._run_one (SyncedFirstLightBridge r3 blue vs FirstLightBridge red)",
        },
        "seeds": assert_seeds(qual_seed_base=qual_seed_base),
        "decks": decks,
        "qualified": [a for a in ARCHETYPES if decks[a]["qualified"]],
        "stop_conditions": stop,
        "any_stop_fired": any(stop.values()),
    }
    if window and b3_orig is not None:
        orig_wall = round(float(b3_orig["wall_seconds"]), 1)
        stats["window"] = str(window)
        stats["window_budget_minutes"] = int(win_budget_min) if win_budget_min.is_integer() else win_budget_min
        stats["window_budget_exceeded"] = bool(win_exceeded)
        stats["wall_seconds_b3_original"] = orig_wall
        stats[f"wall_seconds_{window}"] = win_wall
        stats["total_compute_seconds"] = round(orig_wall + win_wall, 1)
        stats["b3_original"] = {
            "budget_exceeded": bool(b3_orig["budget_exceeded"]),
            "wall_seconds": orig_wall,
        }
    (out_root / "stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out_root / "BULLIES_REPORT.md").write_text(render_report(stats), encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hog26.train_bullies")
    ap.add_argument("--stage", required=True,
                    choices=["decks", "train", "qualify-baseline", "qualify-bully", "determinism", "report", "all"])
    ap.add_argument("--deck", default=None, choices=list(ARCHETYPES))
    ap.add_argument("--gym", default=DEFAULT_GYM, choices=list(VALID_GYMS),
                    help="env backend: 'accurate' (build_accurate_env_v2, L16, shuffle=INDEPENDENT) or 'stock'")
    ap.add_argument("--deploy-delay-ticks", default=None,
                    help="optional deploy delay override ('40' or asymmetric 'blue,red')")
    ap.add_argument("--cycle-delay-ticks", default=None,
                    help="optional cycle delay override ('38' or asymmetric 'blue,red')")
    ap.add_argument("--qual-seed-base", type=int, default=QUAL_SEED_BASE,
                    help="base seed for qualification (must be disjoint from heldout_eval 91000..91015)")
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT,
                    help="output directory for checkpoints/stats (use v2 path to keep v1 untouched)")
    ap.add_argument("--lanes", type=int, default=TRAIN_LANES)
    ap.add_argument("--updates", type=int, default=MAX_UPDATES)
    ap.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    ap.add_argument("--max-minutes-per-deck", type=float, default=MAX_MINUTES_PER_DECK)
    ap.add_argument("--max-total-minutes", type=float, default=MAX_TOTAL_MINUTES)
    ap.add_argument("--window", default=None,
                    help="optional named budget window persisted in task_windows.json (e.g. b3b)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip arms/checkpoints whose result file already exists")
    ap.add_argument("--client", default=DEFAULT_CLIENT)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args(argv)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    deploy_delay = parse_delay_arg(args.deploy_delay_ticks)
    cycle_delay = parse_delay_arg(args.cycle_delay_ticks)
    verify_precondition()
    assert_seeds(qual_seed_base=args.qual_seed_base)
    if args.window:
        wrec = _get_or_create_window(args.window, budget_minutes=args.max_total_minutes)
        effective_budget = float(wrec.get("budget_minutes", args.max_total_minutes))
    else:
        effective_budget = float(args.max_total_minutes)
    if args.stage != "report" and _task_elapsed(args.window, args.max_total_minutes) >= effective_budget * 60.0:
        print(f"STOP: total budget reached ({effective_budget} min); no further games started.", flush=True)
        assemble_stats(args)
        return 3

    if args.stage == "decks":
        print(json.dumps(choose_decks(
            gym=args.gym, client=args.client,
            deploy_delay_ticks=deploy_delay, cycle_delay_ticks=cycle_delay,
        ), indent=2))
        return 0
    if args.stage == "report":
        stats = assemble_stats(args)
        print(json.dumps({"qualified": stats["qualified"], "any_stop_fired": stats["any_stop_fired"],
                          "wall_seconds": stats["wall_seconds"]}, indent=2))
        return 3 if stats["any_stop_fired"] else 0

    choices = choose_decks(
        gym=args.gym, client=args.client,
        deploy_delay_ticks=deploy_delay, cycle_delay_ticks=cycle_delay,
    )
    targets = [args.deck] if args.deck else list(ARCHETYPES)
    device = args.device if (args.device != "mps" or torch.backends.mps.is_available()) else "cpu"
    r3_ckpt = torch.load(R3_CKPT, map_location="cpu", weights_only=False)
    r3_opp = fe.load_model(device, r3_ckpt["model_state_dict"])
    r3_opp.eval()
    for p in r3_opp.parameters():
        p.requires_grad_(False)
    v80_template = torch.load(V80_CKPT, map_location="cpu", weights_only=False)
    v80_sd = v80_template["model_state_dict"] if "model_state_dict" in v80_template else v80_template

    for arch in targets:
        if _task_elapsed(args.window, args.max_total_minutes) >= effective_budget * 60.0:
            print("STOP: total wall budget reached before", arch, flush=True)
            break
        dc = choices[arch]
        deck_idx = ARCHETYPES.index(arch)
        out = deck_dir(arch, out_root)
        if args.stage in ("train", "all"):
            if not (args.skip_existing and (out / "train_result.json").is_file()):
                train_one_deck(dc, deck_idx, args, device, r3_opp, v80_template, v80_sd)
        if args.stage in ("qualify-baseline", "all"):
            if not (args.skip_existing and (out / "qual_baseline.json").is_file()):
                qualify_one_deck(dc, "baseline", args)
        if args.stage in ("qualify-bully", "all"):
            if not (args.skip_existing and (out / "qual_bully.json").is_file()):
                qualify_one_deck(dc, "bully", args)
        if args.stage in ("determinism", "all"):
            if not (args.skip_existing and (out / "determinism_check.json").is_file()):
                t0 = time.monotonic()
                determinism_check(dc, args)
                (out / "determinism_wall.json").write_text(
                    json.dumps({"wall_seconds": round(time.monotonic() - t0, 1)}) + "\n", encoding="utf-8"
                )
        if args.stage == "all":
            assemble_stats(args)
    if args.stage != "all":
        assemble_stats(args)
    stats = json.loads((out_root / "stats.json").read_text(encoding="utf-8"))
    print(json.dumps({"stage": args.stage, "qualified": stats["qualified"],
                      "any_stop_fired": stats["any_stop_fired"],
                      "wall_seconds": stats["wall_seconds"]}, indent=2))
    return 3 if stats["any_stop_fired"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
