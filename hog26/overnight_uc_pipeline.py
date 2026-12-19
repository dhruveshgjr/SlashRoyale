"""Autonomous, self-gating overnight UC pipeline: Stage A -> Gate -> Stage B -> report.

Run under ``caffeinate -i`` in the background (see the launcher at the bottom).
Every phase is check-pointed in ``artifacts/overnight_uc_state.json`` so an
interrupted run resumes at the last completed phase.  All logs go to
``/Users/dhruveshgujar/Desktop/Slash_royale/artifacts/overnight_uc.log``.

Nothing here writes to the protected checkpoints/artifacts (v80.pt, bc_v3,
live_bot/bc_v3, the .apk, or p2r3 upd_050.pt); those are read-only.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path

# 20 GB MPS budget: ~20.8 GB hard cap / ~16 GB recycle on 32 GB unified memory.
# Must precede torch's MPS backend initialisation.
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.65"
os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = "0.50"

import torch

ROOT = Path(__file__).resolve().parent.parent
MAIN_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "refs" / "FirstLight_CR_yes_delay"))

import hog26.distill_10t as d  # noqa: E402
import hog26.finetune_everlight as fe  # noqa: E402
from hog26.league2_decks import (  # noqa: E402
    ANTI_DECKS, CURRICULUM_DECKS, CURRICULUM_NAMES,
    HOG_MIRROR, LEAGUE2_LOSING_DECKS,
)
from royalegym import make_env  # noqa: E402
from royalegym.env import AGENTS  # noqa: E402

LOG = MAIN_ROOT / "artifacts" / "overnight_uc.log"
STATE = MAIN_ROOT / "artifacts" / "overnight_uc_state.json"
REPORT = MAIN_ROOT / "artifacts" / "OVERNIGHT_UC_REPORT.md"
STAGEA_REAL = MAIN_ROOT / "artifacts" / "Everlight_stageA_distill10t"
STAGEA_LINK = MAIN_ROOT / "artifacts" / "stageA_distill10t"
STAGEB_REAL = Path(os.environ.get(
    "UC_STAGEB_DIR", str(MAIN_ROOT / "artifacts" / "Everlight_stageB_league2")))
STAGEB_LINK = MAIN_ROOT / "artifacts" / (
    "stageB_" + os.environ.get("UC_STAGEB_SUFFIX", "league2"))

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
META_DECKS = {
    "meta_anti_spam": list(fe.META_DECKS["anti_spam_push"]),
    "meta_log_bait": list(fe.META_DECKS["log_bait_rocket"]),
    "meta_mortar": list(fe.META_DECKS["mortar_bats"]),
    "meta_beatdown": list(fe.META_DECKS["beatdown"]),
    "meta_hog_mirror": list(HOG_MIRROR),
}
ALL_DECKS = {**LEAGUE2_LOSING_DECKS, **ANTI_DECKS, **META_DECKS, **CURRICULUM_DECKS}
# Fraction of Stage B league lanes spent on live-ladder losing decks. Eval
# suites are untouched, so all recorded win rates stay comparable.
STAGEB_CURRICULUM_FRACTION = 0.25
HARD_DECK_NAMES = list(LEAGUE2_LOSING_DECKS) + list(ANTI_DECKS)

U50_CKPT = MAIN_ROOT / "artifacts" / "Everlight_phase2_run3" / "upd_050.pt"
STAGEB_REPORT = MAIN_ROOT / "artifacts" / "STAGEB_LEAGUE2_REPORT.md"
BASELINE_OVERRIDE_MODE = "baseline_upd_050_override"

STAGEB_TOTAL_UPDATES = 50
STAGEB_LANE_COUNT = 40
STAGEB_LEAGUE_LANES = 32
STAGEB_SELFPLAY_LANES = 8
STAGEB_EVAL_UPDATES = (8, 20, 35, 50)
STAGEB_EVAL_BIAS = 0.50
STAGEB_EVAL_ALT_BIAS = 0.35
STAGEB_OPP_BIAS = 0.35
STAGEB_UPD8_DROP = 0.08
STAGEB_BASELINE_EXPECTED = {
    "win_rate": 0.387, "league2_wr": 0.409, "anti_wr": 0.25, "meta_wr": 0.5,
}
STAGEB_BASELINE_EXPECTED_BIAS = 0.50
STAGEB_KL_START = 0.015
STAGEB_KL_TARGET_LO = 0.012
STAGEB_KL_TARGET_HI = 0.040
STAGEB_KL_UP = 1.35
STAGEB_KL_DOWN = 1.20
STAGEB_KL_CAP = 0.50
STAGEB_KL_FLOOR = 0.002
STAGEB_LR_CRITIC = 5e-5
STAGEB_LR_ACTOR_WARM0 = 1.5e-5
STAGEB_LR_ACTOR_PEAK = 3.0e-5
STAGEB_LR_ACTOR_END = 8e-6
STAGEB_GAMMA = 0.9997
STAGEB_LAM = 0.98
STAGEB_CHUNK = 64
STAGEB_GKL_ABORT = 0.14
STAGEB_CKL_ABORT = 0.12
STAGEB_TKL_ABORT = 0.14
STAGEB_CARD_MIN = {"Fireball": 1.5, "Cannon": 3.0, "HogRider": 4.5}
STAGEB_SNAP_CAP = 4
STAGEB_SNAP_SEED_LABEL = "seed_upd050"
STAGEB_EXPECTED_CENSUS = {
    "total": 16_792_621,
    "frozen_trunk": 12_785_315,
    "trainable_heads": 4_007_306,
    "actor_heads": 3_314_057,
    "value_heads": 693_249,
}

PROTECTED_PATHS = {
    "v80.pt": (ROOT / "refs" / "FirstLight_CR_yes_delay" / "checkpoints" / "Everlight"
               / "v15-general-il100-kl5e-2-v80.pt"),
    "artifacts/bc_v3": MAIN_ROOT / "artifacts" / "bc_v3",
    "artifacts/live_bot/bc_v3": MAIN_ROOT / "artifacts" / "live_bot" / "bc_v3",
    "artifacts/nulls-royalebot-noreviewcrash.apk":
        MAIN_ROOT / "artifacts" / "nulls-royalebot-noreviewcrash.apk",
    "artifacts/Everlight_phase2_run3/upd_050.pt": U50_CKPT,
}
PROTECTED_SHA256 = {
    "v80.pt": "39e3a6e9929227aea0ad9841c5aa050ac10fa0061b8aa969708331a0f73adf12",
    "artifacts/bc_v3": "616bbb1e0f35507529b5ea70f7fbcce3d6445264d080cef885b45bf6b0dcc7f1",
    "artifacts/live_bot/bc_v3": "0de341e44125bc4f400527d05ec99d15c382c754249a2a2f06225df875adf630",
    "artifacts/nulls-royalebot-noreviewcrash.apk":
        "d7a3f22ba9264e44a1fc654354c14ae3a79ecefe6e748479087e6d75356451f2",
    "artifacts/Everlight_phase2_run3/upd_050.pt":
        "920a6640c73d9c52e6702fab972acb9b909bf3f58a912a6e0d90e22aa91ba90b",
}
assert len(HARD_DECK_NAMES) == 16, HARD_DECK_NAMES


def log(msg: str) -> None:
    line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_state() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"phase": "stage_a", "stage_a": [], "gate_done": False,
            "stage_b": [], "started": datetime.now().isoformat()}


def save_state(s: dict) -> None:
    STATE.write_text(json.dumps(s, indent=2) + "\n")


def ensure_dirs() -> None:
    for real, link in ((STAGEA_REAL, STAGEA_LINK), (STAGEB_REAL, STAGEB_LINK)):
        real.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() and link.resolve() != real:
            raise RuntimeError(f"unexpected symlink {link}")
        elif not link.exists():
            link.symlink_to(real.name, target_is_directory=True)


def cosine(a: float, b: float, i: int, n: int) -> float:
    if n <= 1:
        return a
    return b + 0.5 * (a - b) * (1.0 + math.cos(math.pi * (i - 1) / (n - 1)))


# ---------------------------------------------------------------------------
# Pure helpers for Stage B (baseline override, PFSP plan, KL/LR, selection)
# ---------------------------------------------------------------------------

def actor_lr_at(upd: int) -> float:
    """Critic warmup upd1-2 (0), actor warmup upd3-5 linear, cosine upd6-50."""
    upd = int(upd)
    if upd <= 2:
        return 0.0
    if upd <= 5:
        return float(STAGEB_LR_ACTOR_WARM0
                     + (STAGEB_LR_ACTOR_PEAK - STAGEB_LR_ACTOR_WARM0) * (upd - 3) / 2.0)
    prog = min(1.0, max(0.0, (upd - 6) / float(STAGEB_TOTAL_UPDATES - 6)))
    return float(STAGEB_LR_ACTOR_END + 0.5 * (STAGEB_LR_ACTOR_PEAK - STAGEB_LR_ACTOR_END)
                 * (1.0 + math.cos(math.pi * prog)))


def adapt_kl_coef(kl_coef: float, max_kl: float) -> float:
    """Target max(gKL,cKL,tKL) in [0.012, 0.040]."""
    kl_coef = float(kl_coef)
    if float(max_kl) > STAGEB_KL_TARGET_HI:
        return float(min(STAGEB_KL_CAP, kl_coef * STAGEB_KL_UP))
    if float(max_kl) < STAGEB_KL_TARGET_LO:
        return float(max(STAGEB_KL_FLOOR, kl_coef / STAGEB_KL_DOWN))
    return kl_coef


def composite_score(res: dict) -> float:
    return round(0.50 * float(res["league2_wr"])
                 + 0.30 * float(res["anti_wr"])
                 + 0.20 * float(res["meta_wr"]), 6)


def pick_best_update(evals: dict, healthy_updates: set[int] | None = None) -> int | None:
    """Highest composite score; `>=` means later update wins exact ties."""
    items: list[tuple[int, float]] = []
    for key, res in evals.items():
        upd = int(key)
        if healthy_updates is not None and upd not in healthy_updates:
            continue
        if not isinstance(res, dict) or "league2_wr" not in res:
            continue
        items.append((upd, float(composite_score(res))))
    if not items:
        return None
    items.sort(key=lambda t: t[0])
    best_upd, best_score = items[0]
    for upd, score in items[1:]:
        if score >= best_score:
            best_upd, best_score = upd, score
    return best_upd


def pfsp_probs(w_d: dict[str, float], names: list[str] | None = None) -> dict[str, float]:
    order = list(names) if names is not None else list(w_d)
    raw = {nm: (1.0 - float(w_d[nm])) ** 2 + 0.10 for nm in order}
    total = sum(raw.values())
    if total <= 0.0:
        raise ValueError("pfsp weights must sum to a positive value")
    return {nm: raw[nm] / total for nm in order}


def plan_lanes(upd: int, w_d: dict[str, float], snapshot_labels: list[str],
               rng: random.Random) -> list[dict]:
    """40-lane PFSP plan: 32 hard-deck league lanes + 8 self-play snapshot lanes.

    League lanes balance seats and pilots: lane%2 gives seat, (lane%4)<2 pilots
    v80 @ 0.35 argmax, else u50 @ 0.50 argmax (16 lanes each, 8 per seat/pilot).
    Self-play lanes use HOG_MIRROR vs a uniformly sampled snapshot pool label.
    """
    if len(HARD_DECK_NAMES) != 16:
        raise RuntimeError(f"expected 16 hard decks, got {len(HARD_DECK_NAMES)}")
    if not snapshot_labels:
        raise ValueError("snapshot_labels must be non-empty")
    probs = pfsp_probs(w_d, HARD_DECK_NAMES)
    names = list(HARD_DECK_NAMES)
    weights = [probs[nm] for nm in names]
    labels = list(snapshot_labels)
    specs: list[dict] = []
    for lane in range(STAGEB_LANE_COUNT):
        seat = lane % 2
        seed = 800000 + int(upd) * 100000 + lane * 977
        if lane < STAGEB_LEAGUE_LANES:
            if rng.random() < STAGEB_CURRICULUM_FRACTION:
                deck_name = CURRICULUM_NAMES[rng.randrange(len(CURRICULUM_NAMES))]
            else:
                deck_name = rng.choices(names, weights=weights, k=1)[0]
            pilot = "v80" if (lane % 4) < 2 else "u50"
            pair = [list(HOG_MIRROR), list(ALL_DECKS[deck_name])]
            if seat == 1:
                pair = pair[::-1]
            specs.append({
                "lane": lane, "kind": "league", "policy_key": pilot, "pilot": pilot,
                "deck_name": deck_name, "opp_kind": pilot, "dname": deck_name,
                "seat": seat, "seed": seed, "decision_ms": 500,
                "deck_pair": pair, "snap_label": None,
            })
        else:
            snap_label = labels[rng.randrange(len(labels))]
            specs.append({
                "lane": lane, "kind": "self_play",
                "policy_key": f"snap:{snap_label}", "pilot": None,
                "deck_name": "hog_mirror", "opp_kind": "self_play",
                "dname": "hog_mirror", "seat": seat, "seed": seed,
                "decision_ms": 500,
                "deck_pair": [list(HOG_MIRROR), list(HOG_MIRROR)],
                "snap_label": snap_label,
            })
    assert len(specs) == STAGEB_LANE_COUNT, len(specs)
    return specs


def card_health_from_plays(lanes: list[dict]) -> tuple[dict[str, float], bool]:
    n = max(1, len(lanes))
    counts: Counter = Counter()
    for lane in lanes:
        counts.update(lane.get("plays") or {})
    card = {c: round(float(counts.get(c, 0)) / n, 3)
            for c in ("Fireball", "Cannon", "HogRider")}
    ok = all(card[c] >= STAGEB_CARD_MIN[c] for c in STAGEB_CARD_MIN)
    return card, bool(ok)


def lane_summary(lanes: list[dict]) -> dict[str, dict]:
    groups: dict[str, dict] = {}
    for lane in lanes:
        key = "self_play" if lane.get("kind") == "self_play" else f"league_{lane.get('pilot')}"
        g = groups.setdefault(key, {"games": 0, "wins": 0, "losses": 0, "draws": 0,
                                    "deadlocks": 0})
        g["games"] += 1
        won = lane.get("won", -1)
        g["wins"] += int(won == 1)
        g["losses"] += int(won == 0)
        g["draws"] += int(won not in (0, 1))
        g["deadlocks"] += int(sum((lane.get("plays") or {}).values()) == 0)
    for g in groups.values():
        g["win_rate"] = round(g["wins"] / max(1, g["games"]), 3)
    return groups


def build_snapshot_pool(records: list[dict], real_dir: Path, *,
                        seed_label: str = STAGEB_SNAP_SEED_LABEL,
                        seed_ckpt: Path = U50_CKPT,
                        cap: int = STAGEB_SNAP_CAP) -> list[tuple[str, str]]:
    """Seed + latest (cap-1) healthy completed Stage B checkpoints."""
    by_u: dict[int, Path] = {}
    for rec in records:
        if not rec.get("ok", False) or not rec.get("health_ok", True):
            continue
        u = int(rec["update"])
        p = Path(rec.get("checkpoint") or (real_dir / f"upd_{u:03d}.pt"))
        if p.exists():
            by_u[u] = p
    latest = sorted(by_u.items())[-(max(0, int(cap) - 1)):] if cap > 1 else []
    pool = [(seed_label, str(seed_ckpt))]
    for u, p in latest:
        pool.append((f"upd_{u:03d}", str(p)))
    return pool[:max(1, int(cap))]


def min_upd8_win_rate(state: dict) -> float:
    baseline = (state.get("gate") or {}).get("baseline") or {}
    if "win_rate" not in baseline:
        raise RuntimeError("recorded Stage A gate baseline missing win_rate")
    return round(float(baseline["win_rate"]) - STAGEB_UPD8_DROP, 3)


def apply_baseline_override(state: dict, *, u50_ckpt: Path | str = U50_CKPT) -> dict:
    """Return a deep copy configured to run Stage B from baseline upd_050.

    The recorded failed Stage A gate (and stage_a history) is preserved
    verbatim.  Idempotent: applying twice yields the same state.
    """
    s = copy.deepcopy(state)
    gate = s.get("gate")
    if not isinstance(gate, dict):
        raise RuntimeError("start-from-baseline requires a recorded Stage A gate")
    baseline = gate.get("baseline")
    if not isinstance(baseline, dict) or "win_rate" not in baseline:
        raise RuntimeError("start-from-baseline requires gate.baseline win_rate")
    mode = s.get("stage_b_seed_mode")
    if mode not in (None, BASELINE_OVERRIDE_MODE):
        raise RuntimeError(f"state already has different stage_b_seed_mode={mode!r}")
    if (s.get("stage_b") or s.get("stage_b_evals")) and mode != BASELINE_OVERRIDE_MODE:
        raise RuntimeError("refusing to override state with existing non-override Stage B history")
    s["stage_b_seed_mode"] = BASELINE_OVERRIDE_MODE
    s["stage_b_seed_ckpt"] = str(u50_ckpt)
    s.setdefault("stage_b_eval_bias", STAGEB_EVAL_BIAS)
    s.setdefault("baseline_override", {
        "mode": BASELINE_OVERRIDE_MODE,
        "seed_ckpt": str(u50_ckpt),
        "anchor_ckpt": str(u50_ckpt),
        "stage_a_gate_pass_preserved": bool(gate.get("pass")),
        "stage_a_gate_recorded": True,
        "baseline_student_bias": baseline.get("student_bias"),
        "baseline_win_rate": baseline.get("win_rate"),
        "eval_bias": STAGEB_EVAL_BIAS,
    })
    phase = s.get("phase")
    if phase in ("stage_a", "gate"):
        s["phase"] = "stage_b"
    elif phase not in ("stage_b", "report", "done"):
        raise RuntimeError(f"unexpected pipeline phase {phase!r}")
    return s


def sha256_path(path: Path) -> str:
    path = Path(path)
    h = hashlib.sha256()
    if path.is_symlink():
        h.update(b"symlink\0" + os.readlink(path).encode())
        return h.hexdigest()
    if path.is_file():
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    if path.is_dir():
        h.update(b"dir\0")
        for root, dirs, files in os.walk(path, followlinks=False):
            dirs.sort()
            files.sort()
            rel_root = os.path.relpath(root, path)
            h.update(b"D\0" + rel_root.encode() + b"\0")
            for fn in files:
                p = Path(root) / fn
                rel = os.path.relpath(p, path)
                h.update(b"F\0" + rel.encode() + b"\0")
                if p.is_symlink():
                    h.update(b"L\0" + os.readlink(p).encode() + b"\0")
                else:
                    with p.open("rb") as f:
                        for chunk in iter(lambda: f.read(1 << 20), b""):
                            h.update(chunk)
        return h.hexdigest()
    raise FileNotFoundError(str(path))


def protected_fingerprints() -> dict[str, str]:
    return {key: sha256_path(path) for key, path in PROTECTED_PATHS.items()}


def protected_mismatches(current: dict[str, str],
                        expected: dict[str, str] | None = None) -> dict[str, dict]:
    expected = PROTECTED_SHA256 if expected is None else expected
    out: dict[str, dict] = {}
    for key, exp in expected.items():
        got = current.get(key)
        if got != exp:
            out[key] = {"expected": exp, "got": got}
    return out


def mps_cleanup() -> None:
    gc.collect()
    if DEVICE == "mps":
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def _to_cpu_state_dict(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _to_cpu_state_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu_state_dict(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu_state_dict(v) for v in obj)
    return obj


def save_stage_b_checkpoint(path: Path, model, upd: int, template: dict, *,
                            opt_actor, opt_critic, kl_coef_used: float,
                            kl_coef_next: float, lr_actor: float, census: dict,
                            seed_mode: str, seed_ckpt: Path | str,
                            anchor_ckpt: Path | str, extra: dict | None = None) -> Path:
    """Save a v4-schema, play_live-loadable Stage B checkpoint (Stage B metadata)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(template)
    payload.pop("run3_opt_actor_state_dict", None)
    payload.pop("run3_opt_critic_state_dict", None)
    payload["model_state_dict"] = {k: v.detach().cpu()
                                   for k, v in model.state_dict().items()}
    payload["checkpoint_id"] = f"stageB_league2_upd{int(upd):03d}"
    payload["update_step"] = int(upd)
    payload["training_stage"] = "stageB_league2"
    actor_sd = _to_cpu_state_dict(opt_actor.state_dict()) if opt_actor is not None else None
    critic_sd = _to_cpu_state_dict(opt_critic.state_dict())
    payload["optimizer_state_dict"] = actor_sd
    payload["stageb_opt_actor_state_dict"] = actor_sd
    payload["stageb_opt_critic_state_dict"] = critic_sd
    payload["kl_coef_next"] = float(kl_coef_next)
    base_extra = dict(template.get("extra") or {})
    base_extra.update({
        "stageB_league2_update": int(upd),
        "stage_b_seed_mode": seed_mode,
        "stage_b_seed_ckpt": str(seed_ckpt),
        "anchor": str(anchor_ckpt),
        "kl_coef_used": float(kl_coef_used),
        "kl_coef_next": float(kl_coef_next),
        "lr_actor": float(lr_actor),
        "trunk_param_counts": census,
        "ent_coef": 0.0, "gamma": STAGEB_GAMMA, "gae_lambda": STAGEB_LAM,
        "normalize_adv": False, "trunk_dtype": None, "anchor_shared": True,
        "use_cached_trunk": True, "cache_encoded": True,
    })
    if extra:
        base_extra.update(extra)
    payload["extra"] = base_extra
    torch.save(payload, path)
    return path


# ---------------------------------------------------------------------------
# Stage A — full 5t -> 10t DAgger distillation
# ---------------------------------------------------------------------------

def stage_a_names() -> list[str]:
    """40 games: 22 League-2 (2 seats each), 10 Anti (2 each), 8 meta/mirror."""
    names: list[str] = []
    for _ in range(2):
        for nm in LEAGUE2_LOSING_DECKS:
            names.append(nm)
    for _ in range(2):
        for nm in ANTI_DECKS:
            names.append(nm)
    meta = list(META_DECKS)
    names.extend(meta[i % len(meta)] for i in range(8))
    assert len(names) == 40, len(names)
    return names


def stage_a_run(state: dict) -> None:
    names = stage_a_names()
    for it in range(1, 13):
        if any(x["iteration"] == it and x.get("ok") for x in state["stage_a"]):
            log(f"[stageA] iteration {it} already complete; skipping")
            continue
        drive = 0.0 if it <= 2 else (0.35 if it <= 6 else 0.60)
        prev = STAGEA_REAL / f"iter_{it-1:03d}.pt" if it > 1 else d.U50_CKPT
        if it > 1 and not prev.exists():
            prev = d.U50_CKPT
        lr_lstm = cosine(3e-5, 1e-5, it, 12)
        lr_heads = cosine(1e-4, 3e-5, it, 12)
        log(f"[stageA] iter {it}/12 drive={drive} lr_lstm={lr_lstm:.2e} lr_heads={lr_heads:.2e}")
        t0 = time.perf_counter()
        games, cinfo = d.collect_iteration_batched(
            type("A", (), {"games": 40})(), student_drive_prob=drive,
            seed=7000 + it * 977, device=DEVICE, student_ckpt=prev,
            opponent_names=names, opponent_decks=ALL_DECKS)
        student = d.load_policy(prev, DEVICE)
        census = d.freeze_for_distill(student)
        ref = d.frozen_snapshot(student)
        opt = d.make_optimizer(student, lr_lstm, lr_heads)
        hook = d.ContinueHook(student)
        epochs = d.train_epochs_cached(student, games, ref,
                                       type("E", (), {"epochs": 2, "chunk": 64})(), opt, hook, DEVICE)
        hook.close()
        drift = d.frozen_drift(student, ref)
        nan = sum(int(e["nan"]) for e in epochs)
        if drift > 0.0 or nan > 0:
            raise RuntimeError(f"[stageA] abort iter {it}: drift={drift} nan={nan}")
        ckpt = STAGEA_REAL / f"iter_{it:03d}.pt"
        d.save_checkpoint(ckpt, student, d.U50_CKPT, it, census)
        del student, opt, games, ref
        gc.collect()
        if DEVICE == "mps":
            torch.mps.empty_cache()
        rec = {"iteration": it, "drive": drive, "lr_lstm": lr_lstm, "lr_heads": lr_heads,
               "epochs": epochs, "drift": drift, "nan": nan, "checkpoint": str(ckpt),
               "seconds": round(time.perf_counter() - t0, 1), "ok": True}
        state["stage_a"] = [x for x in state["stage_a"] if x["iteration"] != it] + [rec]
        save_state(state)
        log(f"[stageA] iter {it} done in {rec['seconds']}s drift={drift} nan={nan} ckpt={ckpt}")


# ---------------------------------------------------------------------------
# 62-game paired UC eval suite
# ---------------------------------------------------------------------------

def suite_specs() -> list[dict]:
    specs: list[dict] = []
    for name in LEAGUE2_LOSING_DECKS:
        for seat in (0, 1):
            specs.append({"name": name, "deck": LEAGUE2_LOSING_DECKS[name],
                          "seat": seat, "kind": "league2"})
    for rep in range(4):
        for name in ANTI_DECKS:
            specs.append({"name": name, "deck": ANTI_DECKS[name],
                          "seat": rep % 2, "kind": "anti"})
    for i in range(20):
        name = list(META_DECKS)[i % len(META_DECKS)]
        specs.append({"name": name, "deck": META_DECKS[name],
                      "seat": i % 2, "kind": "meta"})
    assert len(specs) == 62, len(specs)
    for i, s in enumerate(specs):
        s["seed"] = 620000 + i * 977
    return specs


def eval_suite(ckpt: Path, *, student_bias: float, opp_bias: float = 0.35,
               anti_leak: int = 40, n: int | None = None) -> dict:
    from native_runner.training.v4.policy_session import load_policy_v4

    specs = suite_specs()
    if n is not None:
        specs = specs[:n]
    student = load_policy_v4(str(ckpt), device=DEVICE).model
    opponent = load_policy_v4(str(d.V80_CKPT), device=DEVICE).model
    for m in (student, opponent):
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
    if student_bias >= 0.50:
        # Baseline u50 @0.50: plain argmax, no guard override.
        agent = fe.InProcessBridge(student, mode="argmax", gate_bias=student_bias,
                                   device=DEVICE)
    else:
        agent = d.AntiLeakEvalBridge(student, device=DEVICE,
                                     anti_leak_ticks=anti_leak, base_bias=student_bias)
    opp_bridge = fe.InProcessBridge(opponent, mode="argmax", gate_bias=opp_bias,
                                    device=DEVICE)
    wins = losses = draws = deadlocks = 0
    plays: Counter = Counter()
    by_kind: dict[str, list[int]] = {"league2": [], "anti": [], "meta": []}
    tower_diff = 0.0
    t0 = time.perf_counter()
    try:
        for spec in specs:
            seat = int(spec["seat"])
            pair = [list(HOG_MIRROR), list(spec["deck"])]
            if seat == 1:
                pair = pair[::-1]
            env = make_env(deck=pair, evolved=(), command_delay_ticks=20,
                           decision_ms=500)
            opp = fe.Opponent("v80", bridge=opp_bridge)
            try:
                ep = fe.run_episode(env, agent, opp, seat, int(spec["seed"]), capture=False)
            finally:
                env.close()
            won = int(ep["won"] == 1)
            wins += won
            losses += int(ep["won"] == 0)
            draws += int(ep["won"] not in (0, 1))
            deadlocks += int(sum(ep["plays"].values()) == 0)
            plays.update(ep["plays"])
            by_kind[spec["kind"]].append(won)
            tower_diff += float(ep["crowns"][0]) - float(ep["crowns"][1])
    finally:
        agent.close()
        opp_bridge.close()

    def wr(xs: list[int]) -> float:
        return round(sum(xs) / max(1, len(xs)), 3)

    return {
        "checkpoint": str(ckpt), "student_bias": student_bias,
        "opponent": f"v80 @ {opp_bias} argmax", "games": len(specs),
        "wins": wins, "losses": losses, "draws": draws,
        "win_rate": round(wins / max(1, len(specs)), 3),
        "league2_wr": wr(by_kind["league2"]), "anti_wr": wr(by_kind["anti"]),
        "meta_wr": wr(by_kind["meta"]), "deadlocks": deadlocks,
        "tower_diff": round(tower_diff / max(1, len(specs)), 2),
        "per_game": {c: round(float(plays.get(c, 0)) / max(1, len(specs)), 2)
                     for c in ("Fireball", "Cannon", "HogRider", "Log", "Musketeer", "Skeletons")},
        "seconds": round(time.perf_counter() - t0, 1),
    }


def stage_a_gate(state: dict) -> dict:
    if state.get("gate_done"):
        log("[gate] already complete; skipping")
        return state["gate"]
    log("[gate] benchmarking baseline p2r3_u50 @0.50 on 62 paired seeds")
    baseline = eval_suite(d.U50_CKPT, student_bias=0.50)
    log(f"[gate] baseline wr={baseline['win_rate']} l2={baseline['league2_wr']}")
    candidates = []
    for it in (8, 12):
        ckpt = STAGEA_REAL / f"iter_{it:03d}.pt"
        if not ckpt.exists():
            raise RuntimeError(f"[gate] missing {ckpt}")
        for bias in (0.0, 0.25):
            res = eval_suite(ckpt, student_bias=bias)
            candidates.append(res)
            log(f"[gate] iter{it} bias={bias} wr={res['win_rate']} l2={res['league2_wr']}")
    def healthy(r: dict) -> bool:
        return (r["deadlocks"] == 0
                and r["per_game"]["Fireball"] >= 2.0
                and r["per_game"]["Cannon"] >= 3.5
                and r["per_game"]["HogRider"] >= 5.0)
    ok_cands = [c for c in candidates if healthy(c)]
    if not ok_cands:
        gate = {"pass": False, "reason": "no healthy candidate", "baseline": baseline,
                "candidates": candidates}
    else:
        # Highest overall WR among healthy candidates; tie-break on league2 WR.
        best = max(ok_cands, key=lambda r: (r["win_rate"], r["league2_wr"]))
        cond_wr = best["win_rate"] >= baseline["win_rate"] - 0.03
        cond_l2 = best["league2_wr"] >= baseline["league2_wr"] + 0.05
        passed = bool(cond_wr or cond_l2)
        if passed:
            shutil.copy2(best["checkpoint"], STAGEA_REAL / "best_stageA.pt")
        gate = {"pass": passed, "baseline": baseline, "candidates": candidates,
                "best": best, "best_bias": best["student_bias"],
                "cond_overall": cond_wr, "cond_league2": cond_l2}
    state["gate"] = gate
    state["gate_done"] = True
    save_state(state)
    log(f"[gate] PASS={gate['pass']}")
    return gate


# ---------------------------------------------------------------------------
# Stage B — PFSP League-2 specialist RL (hardened Phase 0.6 PPO)
# ---------------------------------------------------------------------------

def abort_stage_b(state: dict, message: str, *, update: int | None = None) -> None:
    state["stage_b_abort"] = {
        "message": str(message),
        "update": int(update) if update is not None else None,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    save_state(state)
    log(f"[stageB] ABORT: {message}")
    raise RuntimeError(f"[stageB] {message}")


def _verify_stage_b_protected(state: dict, *, stage: str) -> dict[str, str]:
    current = protected_fingerprints()
    mism = protected_mismatches(current, PROTECTED_SHA256)
    if mism:
        raise RuntimeError(f"[stageB] protected artifacts mismatch ({stage}): {mism}")
    recorded = state.get("protected_fingerprints")
    if recorded is not None and recorded != current:
        raise RuntimeError(f"[stageB] protected artifacts changed since recorded ({stage})")
    if recorded is None:
        state["protected_fingerprints"] = current
        state["protected_fingerprints_expected"] = dict(PROTECTED_SHA256)
        save_state(state)
    return current


def _run_stage_b_eval(state: dict, upd: int, ckpt: Path, *, eval_bias: float,
                      min_upd8_wr: float) -> dict:
    """Run (or reuse) the 62-game UC Eval Suite at eval_bias; gate Update 8."""
    evals = state.setdefault("stage_b_evals", {})
    key = str(int(upd))
    if key not in evals:
        mps_cleanup()
        log(f"[stageB] eval upd {upd} @ gate_bias={eval_bias:.2f} on 62-game UC suite ({ckpt})")
        res = eval_suite(ckpt, student_bias=eval_bias)
        evals[key] = res
        save_state(state)
        log(f"[stageB] eval upd {upd}: wr={res['win_rate']} l2={res['league2_wr']} "
            f"anti={res['anti_wr']} meta={res['meta_wr']} deadlocks={res['deadlocks']}")
        mps_cleanup()
    res = evals[key]
    if int(upd) == 8:
        passed = float(res["win_rate"]) >= float(min_upd8_wr)
        gate_rec = {
            "update": 8, "student_bias": float(eval_bias),
            "min_win_rate": float(min_upd8_wr), "win_rate": float(res["win_rate"]),
            "league2_wr": float(res["league2_wr"]), "anti_wr": float(res["anti_wr"]),
            "meta_wr": float(res["meta_wr"]), "pass": bool(passed),
        }
        if state.get("stage_b_gate") != gate_rec:
            state["stage_b_gate"] = gate_rec
            save_state(state)
        if not passed:
            raise RuntimeError(
                f"[stageB] Update 8 gate failed: wr={res['win_rate']} < {min_upd8_wr}")
    return res


def stage_b_run(state: dict) -> None:
    if state.get("stage_b_abort"):
        raise RuntimeError(f"[stageB] previous abort recorded: {state['stage_b_abort']}")
    override = state.get("stage_b_seed_mode") == BASELINE_OVERRIDE_MODE
    if override:
        seed_ckpt = Path(str(state.get("stage_b_seed_ckpt") or U50_CKPT))
        if bool(state.get("allow_custom_seed")):
            if not seed_ckpt.is_file():
                raise RuntimeError(f"[stageB] custom seed checkpoint missing: {seed_ckpt}")
            anchor_ckpt = Path(str(state.get("stage_b_anchor_ckpt") or seed_ckpt))
        else:
            if seed_ckpt.resolve() != U50_CKPT.resolve():
                raise RuntimeError(
                    f"[stageB] override seed mismatch: {seed_ckpt} != {U50_CKPT}")
            anchor_ckpt = U50_CKPT
        eval_bias = float(state.get("stage_b_eval_bias", STAGEB_EVAL_BIAS))
        if abs(eval_bias - STAGEB_EVAL_BIAS) > 1e-12:
            raise RuntimeError(f"[stageB] override eval_bias must be 0.50, got {eval_bias}")
        min_upd8_wr = min_upd8_win_rate(state)
    else:
        seed_ckpt = STAGEA_REAL / "best_stageA.pt"
        if not seed_ckpt.exists():
            raise RuntimeError("[stageB] no best_stageA.pt (use --start-from-baseline)")
        anchor_ckpt = seed_ckpt
        eval_bias = float((state.get("gate") or {}).get("best_bias", 0.0))
        gate_best = (state.get("gate") or {}).get("best") or {}
        if "win_rate" not in gate_best:
            raise RuntimeError("[stageB] missing gate.best.win_rate for Update 8 gate")
        min_upd8_wr = round(float(gate_best["win_rate"]) - STAGEB_UPD8_DROP, 3)

    if state.get("stage_b_seed_mode") == BASELINE_OVERRIDE_MODE:
        if state.get("stage_b_seed_ckpt") != str(seed_ckpt):
            raise RuntimeError(
                f"[stageB] state seed ckpt mismatch: {state.get('stage_b_seed_ckpt')}")

    from native_runner.training.v4.policy_session import load_policy_v4

    _verify_stage_b_protected(state, stage="pre-run")
    if not state.get("stage_b_seed_mode"):
        state["stage_b_seed_mode"] = "stageA_best"
        state["stage_b_seed_ckpt"] = str(seed_ckpt)
    state.setdefault("stage_b_eval_bias", eval_bias)
    save_state(state)
    log(f"[stageB] start seed_mode={state.get('stage_b_seed_mode')} seed={seed_ckpt} "
        f"anchor={anchor_ckpt} eval_bias={eval_bias} min_upd8_wr={min_upd8_wr}")

    template = torch.load(str(U50_CKPT), map_location="cpu", weights_only=False)

    learner = load_policy_v4(str(seed_ckpt), device=DEVICE).model
    anchor = load_policy_v4(str(anchor_ckpt), device=DEVICE).model
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    census = fe.freeze_trunk(learner)
    for k, exp in STAGEB_EXPECTED_CENSUS.items():
        if int(census.get(k, -1)) != int(exp):
            raise RuntimeError(
                f"[stageB] param census mismatch {k}: got {census.get(k)} "
                f"expected {exp} ({census})")
    fe.attach_detached_value(learner)
    learner.train()
    actor_params = [p for n, p in learner.named_parameters()
                    if fe.is_head_param(n) and not fe.is_value_param(n)]
    value_params = [p for n, p in learner.named_parameters() if fe.is_value_param(n)]
    if sum(p.numel() for p in actor_params) != STAGEB_EXPECTED_CENSUS["actor_heads"]:
        raise RuntimeError("[stageB] actor param count mismatch")
    if sum(p.numel() for p in value_params) != STAGEB_EXPECTED_CENSUS["value_heads"]:
        raise RuntimeError("[stageB] value param count mismatch")
    if sum(p.numel() for p in actor_params + value_params) != STAGEB_EXPECTED_CENSUS["trainable_heads"]:
        raise RuntimeError("[stageB] trainable head count mismatch")
    ref_trunk = {n: p.detach().cpu().clone() for n, p in learner.named_parameters()
                 if not fe.is_head_param(n)}
    if fe.trunk_drift_vs(learner, ref_trunk) != 0.0:
        raise RuntimeError("[stageB] initial frozen trunk drift != 0.0")

    v80_model = load_policy_v4(str(d.V80_CKPT), device=DEVICE).model
    v80_model.eval()
    for p in v80_model.parameters():
        p.requires_grad_(False)

    opt_critic = torch.optim.Adam(value_params, lr=STAGEB_LR_CRITIC)
    opt_actor: torch.optim.Optimizer | None = None

    # Restore from the latest completed healthy update checkpoint on resume.
    records_by_upd: dict[int, dict] = {}
    for rec in state.get("stage_b", []):
        if rec.get("ok"):
            records_by_upd[int(rec["update"])] = rec
    kl_coef = STAGEB_KL_START
    # Curriculum decks are sampled directly, but still need a PFSP weight
    # slot so the per-deck update after each rollout cannot KeyError.
    w_d = {nm: 0.5 for nm in list(HARD_DECK_NAMES) + list(CURRICULUM_NAMES)}
    bad_health = 0
    if records_by_upd:
        latest = max(records_by_upd)
        last_rec = records_by_upd[latest]
        ck_path = Path(last_rec.get("checkpoint") or (STAGEB_REAL / f"upd_{latest:03d}.pt"))
        if not ck_path.exists():
            raise RuntimeError(f"[stageB] resume checkpoint missing: {ck_path}")
        ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
        learner.load_state_dict(ck["model_state_dict"], strict=True)
        if fe.trunk_drift_vs(learner, ref_trunk) != 0.0:
            raise RuntimeError("[stageB] resumed trunk drift != 0.0")
        crit_sd = ck.get("stageb_opt_critic_state_dict")
        if crit_sd:
            opt_critic.load_state_dict(crit_sd)
        if latest >= 3:
            opt_actor = torch.optim.Adam(actor_params, lr=actor_lr_at(latest))
            act_sd = ck.get("stageb_opt_actor_state_dict") or ck.get("optimizer_state_dict")
            if act_sd:
                opt_actor.load_state_dict(act_sd)
        kl_coef = float(last_rec.get("kl_coef_next", ck.get("kl_coef_next", STAGEB_KL_START)))
        if isinstance(last_rec.get("w_d_after"), dict):
            w_d.update({k: float(v) for k, v in last_rec["w_d_after"].items() if k in w_d})
        elif isinstance(state.get("stage_b_wd"), dict):
            w_d.update({k: float(v) for k, v in state["stage_b_wd"].items() if k in w_d})
        if last_rec.get("health_ok") is False:
            bad_health = int(last_rec.get("bad_health_streak", 1))
        log(f"[stageB] resumed from upd {latest} ckpt={ck_path} kl_coef={kl_coef:.6f} "
            f"bad_health={bad_health}")
    elif isinstance(state.get("stage_b_wd"), dict):
        w_d.update({k: float(v) for k, v in state["stage_b_wd"].items() if k in w_d})
    state["stage_b_wd"] = dict(w_d)
    snap_model_cache: dict[str, object] = {}

    def snapshot_model(label: str, path: str):
        if label == STAGEB_SNAP_SEED_LABEL:
            return anchor
        if path not in snap_model_cache:
            m = load_policy_v4(str(path), device=DEVICE).model
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            snap_model_cache[path] = m
        return snap_model_cache[path]

    try:
        for upd in range(1, STAGEB_TOTAL_UPDATES + 1):
            if upd in records_by_upd:
                continue
            warmup = upd <= 2
            lr_actor = actor_lr_at(upd)
            if warmup:
                for p in actor_params:
                    p.requires_grad_(False)
            else:
                for p in actor_params:
                    p.requires_grad_(True)
                if opt_actor is None:
                    opt_actor = torch.optim.Adam(actor_params, lr=lr_actor)
                for g in opt_actor.param_groups:
                    g["lr"] = float(lr_actor)
            for g in opt_critic.param_groups:
                g["lr"] = STAGEB_LR_CRITIC

            pool = build_snapshot_pool(
                [records_by_upd[u] for u in sorted(records_by_upd)],
                STAGEB_REAL, seed_label=STAGEB_SNAP_SEED_LABEL,
                seed_ckpt=seed_ckpt, cap=STAGEB_SNAP_CAP)
            pool_labels = [lab for lab, _p in pool]
            keep_paths = {p for lab, p in pool if lab != STAGEB_SNAP_SEED_LABEL}
            for cached_path in list(snap_model_cache):
                if cached_path not in keep_paths:
                    snap_model_cache.pop(cached_path, None)
            lane_rng = random.Random(910000 + upd * 7919)
            specs = plan_lanes(upd, w_d, pool_labels, lane_rng)
            needed_keys = {s["policy_key"] for s in specs}
            opp_models: dict[str, object] = {}
            opp_gate_bias: dict[str, float] = {}
            if "v80" in needed_keys:
                opp_models["v80"] = v80_model
                opp_gate_bias["v80"] = STAGEB_OPP_BIAS
            if "u50" in needed_keys:
                opp_models["u50"] = anchor
                opp_gate_bias["u50"] = STAGEB_EVAL_BIAS
            for lab, pth in pool:
                key = f"snap:{lab}"
                if key in needed_keys:
                    opp_models[key] = snapshot_model(lab, pth)
                    opp_gate_bias[key] = STAGEB_EVAL_BIAS

            profile: dict[str, float] = {}
            t_upd0 = time.perf_counter()
            lanes = fe._lockstep_games(
                learner, agent_mode="sample", agent_gate_bias=eval_bias,
                capture=True, opp_models=opp_models, specs=specs, device=DEVICE,
                decision_ms=500, max_steps=None,
                max_sim_seconds=fe.DEFAULT_MAX_SIM_SECONDS,
                anchor_model=anchor, anchor_shared=True, cache_encoded=True,
                profile=profile, trunk_dtype=None, opp_bf16=False,
                opp_gate_bias=opp_gate_bias)
            rollout_s = time.perf_counter() - t_upd0
            if len(lanes) != STAGEB_LANE_COUNT:
                raise RuntimeError(
                    f"[stageB] upd {upd}: expected 40 lanes, got {len(lanes)}")
            episodes = fe.episodes_from_lanes(lanes)
            groups = lane_summary(lanes)
            card, health_ok = card_health_from_plays(lanes)
            pilot_counts = Counter(s["pilot"] for s in specs if s["kind"] == "league")
            self_play_counts = Counter(s["snap_label"] for s in specs
                                       if s["kind"] == "self_play")
            w_d_after = dict(w_d)
            for lane in lanes:
                if lane.get("kind") == "league":
                    dn = lane["deck_name"]
                    won = lane.get("won", -1)
                    won_f = 1.0 if won == 1 else (0.0 if won == 0 else 0.5)
                    w_d_after[dn] = 0.75 * w_d_after[dn] + 0.25 * won_f
            del lanes
            log(f"[stageB] upd {upd} rollout_s={rollout_s:.1f} lanes={len(episodes)} "
                f"pilots={dict(pilot_counts)} snap={dict(self_play_counts)} "
                f"cards={card} groups={groups}")

            if not health_ok:
                bad_health += 1
            else:
                bad_health = 0
            if bad_health >= 2:
                del episodes
                mps_cleanup()
                abort_stage_b(state, f"upd {upd}: 2 consecutive card-health failures "
                                     f"{card} (limits {STAGEB_CARD_MIN})", update=upd)

            t_cache0 = time.perf_counter()
            anchor_cache = fe._anchor_cache_from_captures(episodes)
            anchor_source = "folded_anchor_shared"
            if anchor_cache is None:
                anchor_cache = fe.replay_anchor_cache5(anchor, episodes, DEVICE, STAGEB_CHUNK)
                anchor_source = "replay_fallback"
            anchor_s = time.perf_counter() - t_cache0
            if len(anchor_cache) != len(episodes):
                raise RuntimeError("[stageB] anchor cache length mismatch")

            t_opt0 = time.perf_counter()
            met = fe.ppo_update4(
                learner, episodes,
                opt_actor if opt_actor is not None else opt_critic,
                opt_critic, anchor_cache, device=DEVICE, warmup=warmup,
                actor_params=actor_params, value_params=value_params,
                chunk=STAGEB_CHUNK, ent_coef=0.0, kl_coef=float(kl_coef),
                normalize_adv=False, max_epochs=2,
                use_cached_trunk=True, trunk_dtype=None,
                gamma=STAGEB_GAMMA, lam=STAGEB_LAM,
                anchor_gate_abort=STAGEB_GKL_ABORT,
                anchor_cand_abort=STAGEB_CKL_ABORT,
                anchor_target_abort=STAGEB_TKL_ABORT,
                profile_out=profile)
            update_s = time.perf_counter() - t_opt0

            drift = fe.trunk_drift_vs(learner, ref_trunk)
            gkl = float(met.get("anchor_gate_kl", 0.0) or 0.0)
            ckl = float(met.get("anchor_cand_kl", 0.0) or 0.0)
            tkl = float(met.get("anchor_target_kl", 0.0) or 0.0)
            contkl = float(met.get("anchor_continue_kl", 0.0) or 0.0)
            max_kl = max(gkl, ckl, tkl)
            kl_used = float(kl_coef)
            kl_next = adapt_kl_coef(kl_used, max_kl)
            nan = int(met.get("nan_trips", 0) or 0)
            nf_grad = int(met.get("non_finite_grad_events", 0) or 0)
            failed_opt = int(met.get("failed_optimizer_steps", 0) or 0)
            anchor_abort = int(met.get("anchor_abort", 0) or 0)

            abort_msg = None
            if nan > 0 or nf_grad > 0 or failed_opt > 0:
                abort_msg = (f"upd {upd}: NaN/non-finite (nan_trips={nan}, "
                             f"nf_grad={nf_grad}, failed_opt={failed_opt})")
            elif drift != 0.0:
                abort_msg = f"upd {upd}: frozen trunk drift={drift} != 0.0"
            elif (gkl > STAGEB_GKL_ABORT or ckl > STAGEB_CKL_ABORT
                  or tkl > STAGEB_TKL_ABORT or anchor_abort):
                abort_msg = (f"upd {upd}: anchor KL abort gKL={gkl:.4f} cKL={ckl:.4f} "
                             f"tKL={tkl:.4f} (limits {STAGEB_GKL_ABORT}/"
                             f"{STAGEB_CKL_ABORT}/{STAGEB_TKL_ABORT})")
            if abort_msg:
                del episodes, anchor_cache
                mps_cleanup()
                abort_stage_b(state, abort_msg, update=upd)

            rss_mb = round(fe.rss_mb(), 0)
            if rss_mb > 20480:
                log(f"[stageB] WARNING upd {upd}: peak RSS {rss_mb:.0f} MB > 20 GiB budget")
            mps_mb = None
            if DEVICE == "mps":
                try:
                    mps_mb = round(torch.mps.current_allocated_memory() / 1e6, 0)
                except Exception:
                    mps_mb = None
            ckpt = STAGEB_REAL / f"upd_{upd:03d}.pt"
            total_s = rollout_s + anchor_s + update_s
            rec = {
                "update": upd, "ok": True,
                "phase": "critic_warmup" if warmup else "full_ppo",
                "warmup": bool(warmup), "lr_actor": float(lr_actor),
                "lr_critic": float(STAGEB_LR_CRITIC),
                "kl_coef_used": kl_used, "kl_coef_next": kl_next,
                "max_kl": round(max_kl, 6),
                "anchor_gate_kl": round(gkl, 6), "anchor_cand_kl": round(ckl, 6),
                "anchor_target_kl": round(tkl, 6),
                "anchor_continue_kl": round(contkl, 6),
                "anchor_source": anchor_source, "nan": nan,
                "non_finite_grad_events": nf_grad,
                "failed_optimizer_steps": failed_opt,
                "rollback_events": int(met.get("rollback_events", 0) or 0),
                "epochs_taken": int(met.get("epochs_taken", 0) or 0),
                "trunk_drift": drift, "card": card, "health_ok": bool(health_ok),
                "bad_health_streak": int(bad_health), "w_d_after": dict(w_d_after),
                "lane_groups": groups, "pilot_counts": dict(pilot_counts),
                "self_play_snapshot_counts": dict(self_play_counts),
                "snapshot_pool": list(pool_labels),
                "decision_ms_counts": dict(Counter(e.get("decision_ms", 500)
                                                   for e in episodes)),
                "opp_mix_counts": dict(Counter(e.get("opp_kind") for e in episodes)),
                "explained_variance": met.get("explained_variance"),
                "explained_variance_pooled": met.get("explained_variance_pooled"),
                "actor_grad_norm": met.get("actor_grad_norm"),
                "critic_grad_norm": met.get("critic_grad_norm"),
                "lstm_grad_norm": met.get("lstm_grad_norm"),
                "step_gate_kl": met.get("step_gate_kl"),
                "step_cand_kl": met.get("step_cand_kl"),
                "step_target_kl": met.get("step_target_kl"),
                "rollout_seconds": round(rollout_s, 1),
                "anchor_replay_seconds": round(anchor_s, 1),
                "update_seconds": round(update_s, 1),
                "total_seconds": round(total_s, 1),
                "sim_step_s": round(float(profile.get("sim_step_s", 0.0)), 1),
                "bridge_obs_s": round(float(profile.get("bridge_obs_s", 0.0)), 1),
                "mps_fwd_s": round(float(profile.get("mps_fwd_s", 0.0)), 1),
                "ppo_heads_s": round(float(profile.get("ppo_heads_s", 0.0)), 1),
                "rss_mb": rss_mb, "mps_mb": mps_mb,
                "checkpoint": str(ckpt),
            }
            save_stage_b_checkpoint(
                ckpt, learner, upd, template, opt_actor=opt_actor, opt_critic=opt_critic,
                kl_coef_used=kl_used, kl_coef_next=kl_next, lr_actor=lr_actor,
                census=census, seed_mode=str(state.get("stage_b_seed_mode")),
                seed_ckpt=seed_ckpt, anchor_ckpt=anchor_ckpt,
                extra={"anchor_source": anchor_source,
                       "card_per_game": card, "health_ok": bool(health_ok),
                       "anchor_gate_kl": round(gkl, 6),
                       "anchor_cand_kl": round(ckl, 6),
                       "anchor_target_kl": round(tkl, 6),
                       "anchor_continue_kl": round(contkl, 6),
                       "nan_trips": nan, "trunk_drift": drift,
                       "rss_mb": rss_mb, "total_seconds": round(total_s, 1)})
            records_by_upd[upd] = rec
            state["stage_b"] = sorted(
                [r for r in state.get("stage_b", []) if int(r.get("update", -1)) != upd]
                + [rec], key=lambda r: int(r["update"]))
            state["stage_b_wd"] = dict(w_d_after)
            state["kl_coef_next"] = kl_next
            state["stage_b_peak_rss_mb"] = max(
                float(state.get("stage_b_peak_rss_mb", 0.0)), float(rss_mb))
            save_state(state)
            w_d = w_d_after
            kl_coef = kl_next
            log(f"[stageB] upd {upd}/{STAGEB_TOTAL_UPDATES} "
                f"{'warmup' if warmup else 'ppo'} kl={kl_used:.4f}->{kl_next:.4f} "
                f"gKL={gkl:.4f} cKL={ckl:.4f} tKL={tkl:.4f} nan={nan} drift={drift} "
                f"cards={card} lr={lr_actor:.2e} total_s={total_s:.0f} "
                f"RSS={rss_mb:.0f}MB ckpt={ckpt.name}")

            del episodes, anchor_cache, met
            del opp_models, specs
            snap_model_cache.clear()
            mps_cleanup()

            if upd in STAGEB_EVAL_UPDATES:
                mps_cleanup()
                try:
                    _run_stage_b_eval(state, upd, ckpt, eval_bias=eval_bias,
                                      min_upd8_wr=min_upd8_wr)
                except RuntimeError as exc:
                    if "Update 8 gate failed" in str(exc):
                        abort_stage_b(state, str(exc), update=upd)
                    raise
                mps_cleanup()

        # Ensure all scheduled evals exist (e.g. resumed between save and eval).
        for ev_upd in STAGEB_EVAL_UPDATES:
            ev_ckpt = STAGEB_REAL / f"upd_{ev_upd:03d}.pt"
            if not ev_ckpt.exists():
                raise RuntimeError(f"[stageB] missing eval checkpoint {ev_ckpt}")
            snap_model_cache.clear()
            try:
                _run_stage_b_eval(state, ev_upd, ev_ckpt, eval_bias=eval_bias,
                                  min_upd8_wr=min_upd8_wr)
            except RuntimeError as exc:
                if "Update 8 gate failed" in str(exc):
                    abort_stage_b(state, str(exc), update=ev_upd)
                raise
        if state.get("stage_b_gate") and not state["stage_b_gate"].get("pass"):
            abort_stage_b(state, f"Update 8 gate failed: {state['stage_b_gate']}", update=8)

        if len(records_by_upd) != STAGEB_TOTAL_UPDATES:
            raise RuntimeError(
                f"[stageB] completed {len(records_by_upd)}/{STAGEB_TOTAL_UPDATES} updates")

        evals = state.get("stage_b_evals", {})
        if not evals:
            raise RuntimeError("[stageB] no Stage B evals available for best selection")
        healthy_updates = {int(r["update"]) for r in state.get("stage_b", [])
                           if r.get("ok") and r.get("health_ok", True)}
        best_upd = pick_best_update(evals, healthy_updates=healthy_updates)
        if best_upd is None:
            best_upd = pick_best_update(evals, healthy_updates=None)
        if best_upd is None:
            raise RuntimeError("[stageB] unable to pick best update")
        best_ckpt = STAGEB_REAL / f"upd_{best_upd:03d}.pt"
        if not best_ckpt.exists():
            raise RuntimeError(f"[stageB] best checkpoint missing: {best_ckpt}")
        shutil.copy2(best_ckpt, STAGEB_REAL / "best_league2.pt")
        score = composite_score(evals[str(best_upd)])
        state["best_stage_b"] = {
            "update": int(best_upd), "checkpoint": str(best_ckpt),
            "best_path": str(STAGEB_REAL / "best_league2.pt"),
            "score": score, "healthy": bool(int(best_upd) in healthy_updates),
            "source": "62-game UC eval @ gate_bias=0.50",
            "student_bias": float(eval_bias),
        }
        save_state(state)
        log(f"[stageB] promoted upd {best_upd} -> best_league2.pt "
            f"(score={score}, healthy={state['best_stage_b']['healthy']})")
    finally:
        mps_cleanup()



# ---------------------------------------------------------------------------
# Morning showdown + report
# ---------------------------------------------------------------------------

def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = wins / n
    den = 1 + z * z / n
    ctr = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return round(ctr - half, 3), round(ctr + half, 3)


def _protected_status(state: dict | None = None) -> tuple[bool, str, dict]:
    try:
        current = protected_fingerprints()
    except Exception as exc:  # pragma: no cover - defensive
        return False, f"ERROR computing fingerprints: {exc}", {}
    mism = protected_mismatches(current, PROTECTED_SHA256)
    ok = not mism
    msgs: list[str] = []
    if mism:
        msgs.append(f"pinned mismatch: {mism}")
    if state is not None:
        recorded = state.get("protected_fingerprints")
        if recorded is not None and recorded != current:
            ok = False
            diff = [k for k in current if recorded.get(k) != current.get(k)]
            msgs.append(f"changed since recorded at launch: {diff}")
    if ok:
        return True, "OK (all 5 protected artifacts match pinned SHA-256)", current
    return False, "; ".join(msgs), current


def _eval_table_lines(rows: list[tuple[str, dict, float | None]]) -> list[str]:
    lines = [
        "| model | gate_bias | WR | 95% CI | ΔWR vs base | L2 | Anti | Meta | "
        "FB/g | Cannon/g | Hog/g | deadlocks | seconds |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, r, base_wr in rows:
        lo, hi = r.get("ci95") or wilson(int(r.get("wins", 0)), int(r.get("games", 0)))
        pg = r.get("per_game") or {}
        d_wr = "" if base_wr is None else f"{float(r['win_rate']) - float(base_wr):+.3f}"
        lines.append(
            f"| {label} | {r.get('student_bias')} | {r['win_rate']} | [{lo}, {hi}] | {d_wr} | "
            f"{r['league2_wr']} | {r['anti_wr']} | {r['meta_wr']} | "
            f"{pg.get('Fireball', '-')} | {pg.get('Cannon', '-')} | {pg.get('HogRider', '-')} | "
            f"{r.get('deadlocks', '-')} | {r.get('seconds', '-')} |")
    return lines


def _state_compact_summary(state: dict) -> dict:
    gate = state.get("gate") or {}
    evals = state.get("stage_b_evals") or {}
    return {
        "phase": state.get("phase"),
        "stage_b_seed_mode": state.get("stage_b_seed_mode"),
        "stage_b_seed_ckpt": state.get("stage_b_seed_ckpt"),
        "stage_b_eval_bias": state.get("stage_b_eval_bias"),
        "baseline_override": state.get("baseline_override"),
        "stage_a_gate_recorded": {
            "pass": gate.get("pass"),
            "reason": gate.get("reason"),
            "best_win_rate": (gate.get("best") or {}).get("win_rate"),
            "best_bias": gate.get("best_bias"),
            "baseline_win_rate": (gate.get("baseline") or {}).get("win_rate"),
            "baseline_league2_wr": (gate.get("baseline") or {}).get("league2_wr"),
            "baseline_anti_wr": (gate.get("baseline") or {}).get("anti_wr"),
            "baseline_meta_wr": (gate.get("baseline") or {}).get("meta_wr"),
        },
        "stage_b_gate": state.get("stage_b_gate"),
        "best_stage_b": state.get("best_stage_b"),
        "stage_b_updates_completed": len(state.get("stage_b") or []),
        "stage_b_eval_updates": sorted(evals.keys(), key=lambda k: int(k)),
        "stage_b_eval_035": ({k: (state.get("stage_b_eval_035") or {}).get(k)
                              for k in ("checkpoint", "student_bias", "win_rate",
                                        "league2_wr", "anti_wr", "meta_wr")}
                             if state.get("stage_b_eval_035") else None),
        "stage_b_live_check": state.get("stage_b_live_check"),
        "stage_b_peak_rss_mb": state.get("stage_b_peak_rss_mb"),
        "stage_b_abort": state.get("stage_b_abort"),
        "protected_fingerprints": {
            k: (v[:16] + "…") for k, v in (state.get("protected_fingerprints") or {}).items()
        },
    }


def morning_report(state: dict) -> Path:
    gate = state.get("gate", {})
    winning = STAGEB_REAL / "best_league2.pt"
    if not winning.exists():
        winning = STAGEA_REAL / "best_stageA.pt"
    bias = gate.get("best_bias", 0.0)
    log(f"[report] final showdown: {winning} @ bias {bias}")
    table = []
    for label, ckpt, b in (
        ("p2r3_u50", d.U50_CKPT, 0.50),
        ("best_stageA", STAGEA_REAL / "best_stageA.pt", bias),
        ("best_league2", winning, bias),
    ):
        if not Path(ckpt).exists():
            continue
        r = eval_suite(Path(ckpt), student_bias=b)
        lo, hi = wilson(r["wins"], r["games"])
        r["ci95"] = [lo, hi]
        table.append((label, r))
        log(f"[report] {label}: wr={r['win_rate']} CI=[{lo},{hi}] l2={r['league2_wr']}")
    # 40-game direct H2H vs u50 @0.50
    h2h = None
    try:
        specs = suite_specs()[:40]
        student = d.load_policy(winning, DEVICE).model
        opp_m = d.load_policy(d.U50_CKPT, DEVICE).model
        agent = d.AntiLeakEvalBridge(student, device=DEVICE, anti_leak_ticks=40,
                                     base_bias=bias)
        opp_bridge = fe.InProcessBridge(opp_m, mode="argmax", gate_bias=0.50, device=DEVICE)
        won = 0
        for i, spec in enumerate(specs):
            seat = i % 2
            pair = [list(HOG_MIRROR), list(spec["deck"])]
            if seat:
                pair = pair[::-1]
            env = make_env(deck=pair, evolved=(), command_delay_ticks=20, decision_ms=500)
            try:
                ep = fe.run_episode(env, agent, fe.Opponent("u50", bridge=opp_bridge),
                                    seat, 990000 + i * 977, capture=False)
            finally:
                env.close()
            won += int(ep["won"] == 1)
        h2h = {"games": 40, "wins": won, "win_rate": round(won / 40, 3)}
        agent.close(); opp_bridge.close()
    except Exception as exc:
        h2h = {"error": str(exc)}
    check = d.live_check(winning)
    cmd = (f".venv/bin/python -m hog26.play_live --bot firstlight:{winning} "
           f"--fl-gate-bias {bias} --check")
    live_cmd = (f".venv/bin/python -m hog26.play_live --bot firstlight:{winning} "
                f"--fl-gate-bias {bias} --hero-abilities --auto-requeue "
                f"--record-matches --anti-leak-ticks 40")
    lines = [
        "# Overnight UC Report", "",
        "## Morning summary", "",
        f"- Winning checkpoint: `{winning}` @ `gate_bias={bias}`",
        f"- Stage A gate: {'PASS' if gate.get('pass') else 'FAIL'}",
        f"- Stage B updates completed: {len(state.get('stage_b', []))}/50",
        f"- `play_live --check` rc: {check['rc']}",
        f"- Direct 40-game H2H vs p2r3_u50 @0.50: {h2h}", "",
        "### Run when waking up", "",
        "```bash", live_cmd, "```", "",
        "### 62-game UC Eval Suite", "",
        "| model | WR | 95% CI | L2 | Anti | Meta | FB/g | Cannon/g | Hog/g | deadlocks |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, r in table:
        pg = r["per_game"]
        lines.append(f"| {label} | {r['win_rate']} | {r['ci95']} | {r['league2_wr']} | "
                     f"{r['anti_wr']} | {r['meta_wr']} | {pg['Fireball']} | {pg['Cannon']} | "
                     f"{pg['HogRider']} | {r['deadlocks']} |")
    lines += ["", f"Verification command run: `{cmd}`", "",
              "## Full state", "", "```json",
              json.dumps({k: v for k, v in state.items()
                          if k not in ("stage_a", "stage_b")}, indent=2)[:8000],
              "```", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    log(f"[report] written {REPORT}")
    return REPORT


def write_stageb_abort_report(state: dict, message: str) -> Path:
    """Write STAGEB_LEAGUE2_REPORT.md for an aborted Stage B (override) run."""
    gate = state.get("gate") or {}
    abort = state.get("stage_b_abort") or {}
    recs = sorted(state.get("stage_b", []), key=lambda r: int(r.get("update", 0)))
    evals = state.get("stage_b_evals") or {}
    prot_ok, prot_msg, _prot_current = _protected_status(state)
    lines = [
        "# Stage B League-2 Report (baseline upd_050 override)", "",
        "## ABORTED", "",
        f"- Abort message: `{abort.get('message') or message}`",
        f"- Abort update: {abort.get('update')}",
        f"- Abort timestamp: {abort.get('timestamp')}",
        f"- Stage A gate record preserved: {'PASS' if gate.get('pass') else 'FAIL'} "
        "(not modified by override)",
        f"- Stage B updates completed: {len(recs)}/{STAGEB_TOTAL_UPDATES}",
        f"- Seed mode: `{state.get('stage_b_seed_mode')}`",
        f"- Seed/anchor checkpoint: `{state.get('stage_b_seed_ckpt')}`",
        f"- Protected artifacts: {prot_msg}",
        f"- Log: `{LOG}`", "",
    ]
    if evals:
        base_wr = (gate.get("baseline") or {}).get("win_rate")
        rows = []
        for k in sorted(evals, key=lambda x: int(x)):
            r = dict(evals[k])
            rows.append((f"upd_{int(k):03d} @0.50", r, base_wr))
        lines += ["### Recorded 62-game UC Eval Suite", ""]
        lines += _eval_table_lines(rows)
        lines.append("")
    if recs:
        last = recs[-1]
        lines += [
            "### Last completed update", "",
            f"- update: {last.get('update')} phase={last.get('phase')} "
            f"kl={last.get('kl_coef_used')}->{last.get('kl_coef_next')} "
            f"nan={last.get('nan')} drift={last.get('trunk_drift')} "
            f"cards={last.get('card')} RSS={last.get('rss_mb')} MB", "",
        ]
    lines += ["## State summary", "", "```json",
              json.dumps(_state_compact_summary(state), indent=2)[:12000], "```", ""]
    STAGEB_REPORT.write_text("\n".join(lines), encoding="utf-8")
    log(f"[stageB] abort report written {STAGEB_REPORT}")
    return STAGEB_REPORT


def morning_report_stage_b(state: dict) -> Path:
    """Final Stage B (baseline override) report at artifacts/STAGEB_LEAGUE2_REPORT.md.

    Reuses the recorded baseline @0.50 eval (never modified) and the recorded
    Update 8/20/35/50 @0.50 evals (all on the exact same 62-game suite); runs
    one fresh 62-game AntiLeak check at gate_bias=0.35 for the final best
    checkpoint. Protected artifacts are re-verified before writing.
    """
    gate = state.get("gate") or {}
    override = state.get("baseline_override") or {}
    evals = state.setdefault("stage_b_evals", {})
    eval_bias = float(state.get("stage_b_eval_bias", STAGEB_EVAL_BIAS))
    min_upd8 = min_upd8_win_rate(state)
    recs = sorted(state.get("stage_b", []), key=lambda r: int(r.get("update", 0)))

    # Baseline @0.50: reuse the recorded gate.baseline (do not re-run/modify).
    baseline = dict(gate.get("baseline") or {})
    baseline_source = "recorded gate.baseline (not re-run)"
    if "win_rate" not in baseline:
        baseline = dict(eval_suite(U50_CKPT, student_bias=STAGEB_EVAL_BIAS))
        baseline_source = "fresh fallback (gate.baseline missing)"
    baseline.setdefault("student_bias", STAGEB_EVAL_BIAS)
    baseline.setdefault("games", 62)
    baseline.setdefault("wins", int(round(float(baseline["win_rate"]) * baseline["games"])))

    # All four Stage B eval checkpoints on the identical 62-game suite @0.50.
    eval_rows: list[tuple[str, dict, float | None]] = [
        (f"baseline p2r3_u50 ({baseline_source})", baseline, None)
    ]
    for ev_upd in STAGEB_EVAL_UPDATES:
        ev_ckpt = STAGEB_REAL / f"upd_{ev_upd:03d}.pt"
        if not ev_ckpt.exists():
            raise RuntimeError(f"[report] missing eval checkpoint {ev_ckpt}")
        res = _run_stage_b_eval(state, ev_upd, ev_ckpt, eval_bias=eval_bias,
                                min_upd8_wr=min_upd8)
        eval_rows.append((f"upd_{ev_upd:03d} @0.50", res, baseline["win_rate"]))

    best_info = state.get("best_stage_b") or {}
    best_path = Path(best_info.get("best_path") or (STAGEB_REAL / "best_league2.pt"))
    if not best_path.exists():
        raise RuntimeError(f"[report] best checkpoint missing: {best_path}")
    best_upd = int(best_info.get("update", -1))
    best_ckpt_path = STAGEB_REAL / f"upd_{best_upd:03d}.pt"
    if not best_ckpt_path.exists():
        raise RuntimeError(f"[report] best update checkpoint missing: {best_ckpt_path}")
    if sha256_path(best_ckpt_path) != sha256_path(best_path):
        raise RuntimeError(
            f"[report] best_league2.pt is not byte-identical to {best_ckpt_path.name}")

    # Final showdown @0.50: reuse the best update's recorded identical eval.
    res050 = evals.get(str(best_upd))
    reused_050 = res050 is not None
    if res050 is None:
        res050 = eval_suite(best_path, student_bias=eval_bias)
        reused_050 = False
    eval_rows.append((f"best_league2 = upd_{best_upd:03d} @0.50 "
                      f"({'reused' if reused_050 else 'fresh'})", res050, baseline["win_rate"]))

    # Final showdown @0.35: fresh 62-game check with AntiLeakEvalBridge (40 ticks).
    alt_bias = STAGEB_EVAL_ALT_BIAS
    stored_035 = state.get("stage_b_eval_035")
    if (isinstance(stored_035, dict)
            and str(stored_035.get("checkpoint")) == str(best_path)
            and abs(float(stored_035.get("student_bias", -1)) - alt_bias) < 1e-12):
        res035 = stored_035
        reused_035 = True
    else:
        mps_cleanup()
        log(f"[report] final showdown @{alt_bias:.2f} (fresh 62-game AntiLeak check): {best_path}")
        res035 = eval_suite(best_path, student_bias=alt_bias)
        state["stage_b_eval_035"] = res035
        save_state(state)
        reused_035 = False
        mps_cleanup()
    alt_rows = [(f"best_league2 = upd_{best_upd:03d} @0.35 "
                 f"({'reused' if reused_035 else 'fresh, AntiLeak 40 ticks'})",
                 res035, baseline["win_rate"])]

    live = None
    try:
        live = d.live_check(best_path)
    except Exception as exc:
        live = {"rc": -1, "tail": [f"error: {exc}"]}
    state["stage_b_live_check"] = live
    save_state(state)

    prot_ok, prot_msg, prot_current = _protected_status(state)
    state["protected_fingerprints_report"] = prot_current
    save_state(state)

    live_cmd = (f".venv/bin/python -m hog26.play_live --bot firstlight:{best_path} "
                f"--fl-gate-bias {eval_bias:.2f} --hero-abilities --auto-requeue "
                f"--record-matches --anti-leak-ticks 40")
    verify_cmd = (f".venv/bin/python -m hog26.play_live --bot firstlight:{best_path} --check")
    score = best_info.get("score")
    if score is None:
        score = composite_score(evals[str(best_upd)]) if str(best_upd) in evals else None
    gate_rec = state.get("stage_b_gate") or {}

    lines = [
        "# Stage B League-2 Report (baseline upd_050 override)", "",
        "## Summary", "",
        f"- Seed mode: `{state.get('stage_b_seed_mode')}` "
        f"(`seed = {state.get('stage_b_seed_ckpt')}`, `anchor = {override.get('anchor_ckpt', U50_CKPT)}`)",
        "- Recipe: 40 lanes/update = 32 PFSP hard-deck league lanes (16 `v80 @0.35` argmax / "
        "16 `upd_050 @0.50` argmax, balanced seats) + 8 self-play lanes vs healthy Stage B "
        "snapshot pool (seeded with `upd_050`); 100% live decision_ms=500 (10 ticks); frozen "
        "trunk+LSTM, heads-only 4,007,306 trainable params; `ent_coef=0.0`, raw mean-centered "
        "advantages, `gamma=0.9997`, `lam=0.98`, 2 epochs, `trunk_dtype=None` (fp32), "
        "`use_cached_trunk=True`, `kl_coef` start 0.015 adapting on max(gKL,cKL,tKL) "
        "target [0.012, 0.040]; LR critic 5e-5, actor 0 (upd1-2) → 1.5e-5→3.0e-5 (upd3-5) → "
        "cosine 3.0e-5→8e-6 (upd6-50).",
        f"- Stage A gate record (preserved, unmodified): "
        f"**{'PASS' if gate.get('pass') else 'FAIL'}** — "
        f"best `{((gate.get('best') or {}).get('win_rate'))}` @ bias "
        f"`{gate.get('best_bias')}`; baseline `{(gate.get('baseline') or {}).get('win_rate')}` @0.50",
        f"- Stage B updates completed: **{len(recs)}/{STAGEB_TOTAL_UPDATES}**",
        f"- Update 8 gate @0.50: **{'PASS' if gate_rec.get('pass') else ('FAIL' if gate_rec else 'n/a')}** "
        f"(WR {gate_rec.get('win_rate')} vs min {gate_rec.get('min_win_rate', min_upd8)}; "
        f"baseline {baseline['win_rate']} − 0.08 = {min_upd8})",
        f"- Best healthy checkpoint: `{best_path}` (update {best_upd}, composite "
        f"`0.50*L2 + 0.30*Anti + 0.20*Meta = {score}`, healthy={best_info.get('healthy')})",
        f"- Final showdown @0.50 (reused upd_{best_upd:03d} eval): "
        f"WR `{res050['win_rate']}` (L2 {res050['league2_wr']}, Anti {res050['anti_wr']}, "
        f"Meta {res050['meta_wr']})",
        f"- Final showdown @0.35 (fresh AntiLeak check): WR `{res035['win_rate']}` "
        f"(L2 {res035['league2_wr']}, Anti {res035['anti_wr']}, Meta {res035['meta_wr']}, "
        f"deadlocks {res035['deadlocks']})",
        f"- `play_live --check` rc: **{live.get('rc')}** "
        f"(tail: {live.get('tail')})",
        f"- Protected artifacts (re-verified at report): {prot_msg}",
        f"- Stage B peak RSS: {state.get('stage_b_peak_rss_mb')} MB (budget ≤ 20480 MB); "
        f"abort record: {state.get('stage_b_abort')}", "",
        "### Run when waking up", "",
        "```bash",
        live_cmd,
        "```", "",
        "Verification command:",
        "```bash",
        verify_cmd,
        "```", "",
        "## Final showdown — 62-game UC Eval Suite",
        "",
        f"All rows use the identical 62 paired-seed UC suite vs `v80 @0.35` argmax; "
        f"baseline @0.50 is the recorded gate baseline (not re-run). Final-showdown rows are "
        f"the best `best_league2.pt` checkpoint. ΔWR vs baseline is overall win-rate delta.",
        "",
        *_eval_table_lines(eval_rows),
        "",
        f"Final-showdown `gate_bias={alt_bias:.2f}` check (fresh, AntiLeakEvalBridge 40 ticks):",
        "",
        *_eval_table_lines(alt_rows),
        "",
        "## Stage A gate record (preserved truthfully)",
        "",
        f"- `gate.pass = {gate.get('pass')}`",
        f"- `gate.reason = {gate.get('reason')}`",
        f"- `gate.best = {(gate.get('best') or {}).get('checkpoint')} @ "
        f"bias {(gate.get('best') or {}).get('student_bias')}: "
        f"WR {(gate.get('best') or {}).get('win_rate')}, "
        f"L2 {(gate.get('best') or {}).get('league2_wr')}",
        f"- `gate.cond_overall = {gate.get('cond_overall')}`, "
        f"`gate.cond_league2 = {gate.get('cond_league2')}`",
        f"- `baseline_override` metadata: `{json.dumps(override, default=str)}`", "",
        "## Stage B per-update log (all 50 updates)",
        "",
        "| upd | phase | lr_actor | kl used→next | gKL | cKL | tKL | maxKL | nan | drift | "
        "health | FB/g | Cannon/g | Hog/g | epochs | total_s | RSS MB |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in recs:
        card = r.get("card") or {}
        lines.append(
            f"| {r.get('update')} | {r.get('phase')} | "
            f"{float(r.get('lr_actor', 0.0) or 0.0):.2e} | "
            f"{float(r.get('kl_coef_used', 0.0) or 0.0):.4f}→"
            f"{float(r.get('kl_coef_next', 0.0) or 0.0):.4f} | "
            f"{float(r.get('anchor_gate_kl', 0.0) or 0.0):.4f} | "
            f"{float(r.get('anchor_cand_kl', 0.0) or 0.0):.4f} | "
            f"{float(r.get('anchor_target_kl', 0.0) or 0.0):.4f} | "
            f"{float(r.get('max_kl', 0.0) or 0.0):.4f} | {r.get('nan', 0)} | "
            f"{r.get('trunk_drift')} | {'OK' if r.get('health_ok', True) else 'BAD'} | "
            f"{card.get('Fireball', '-')} | {card.get('Cannon', '-')} | "
            f"{card.get('HogRider', '-')} | {r.get('epochs_taken', '-')} | "
            f"{r.get('total_seconds', '-')} | {r.get('rss_mb', '-')} |")
    lines += [
        "", "## State summary", "", "```json",
        json.dumps(_state_compact_summary(state), indent=2)[:16000], "```", "",
    ]
    STAGEB_REPORT.write_text("\n".join(lines), encoding="utf-8")
    log(f"[report] written {STAGEB_REPORT}")
    return STAGEB_REPORT


# ---------------------------------------------------------------------------
# Preflight dry checks (no state / checkpoint / log writes)
# ---------------------------------------------------------------------------

def check_preflight(rollout: bool = False) -> int:
    fails: list[str] = []

    def chk(cond: bool, msg: str) -> None:
        print(("  OK   " if cond else "  FAIL ") + msg, flush=True)
        if not cond:
            fails.append(msg)

    print(f"[check] device={DEVICE} rollout={rollout} torch={torch.__version__}", flush=True)
    chk(DEVICE == "mps", "MPS device available")
    chk(os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO") == "0.65",
        "PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.65")
    chk(os.environ.get("PYTORCH_MPS_LOW_WATERMARK_RATIO") == "0.50",
        "PYTORCH_MPS_LOW_WATERMARK_RATIO=0.50")

    # Config / schedule / constants.
    chk(STAGEB_LANE_COUNT == 40 and STAGEB_LEAGUE_LANES == 32 and STAGEB_SELFPLAY_LANES == 8,
        "lane plan constants: 40 = 32 league + 8 self-play")
    chk(actor_lr_at(1) == 0.0 and actor_lr_at(2) == 0.0, "LR upd1-2 actor=0.0 (critic warmup)")
    chk(abs(actor_lr_at(3) - 1.5e-5) < 1e-12 and abs(actor_lr_at(4) - 2.25e-5) < 1e-12
        and abs(actor_lr_at(5) - 3.0e-5) < 1e-12, "LR upd3-5 linear 1.5e-5 -> 3.0e-5")
    chk(abs(actor_lr_at(50) - 8e-6) < 1e-12 and actor_lr_at(6) > actor_lr_at(50),
        "LR upd6-50 cosine 3.0e-5 -> 8e-6")
    chk(abs(adapt_kl_coef(0.015, 0.041) - 0.015 * 1.35) < 1e-12
        and abs(adapt_kl_coef(0.015, 0.011) - 0.015 / 1.20) < 1e-12
        and adapt_kl_coef(0.015, 0.020) == 0.015, "KL adaptation bounds/constants")
    chk(len(HARD_DECK_NAMES) == len(set(HARD_DECK_NAMES)) == 16
        and set(HARD_DECK_NAMES) == set(LEAGUE2_LOSING_DECKS) | set(ANTI_DECKS)
        and all(nm in ALL_DECKS for nm in HARD_DECK_NAMES),
        "hard decks = 11 League-2 losing + 5 Anti (16 distinct)")
    chk(STAGEB_CARD_MIN == {"Fireball": 1.5, "Cannon": 3.0, "HogRider": 4.5},
        "card-health limits FB>=1.5 Cannon>=3.0 Hog>=4.5")
    chk(int(fe.max_steps_for_cadence(500)) == 630 and float(fe.DEFAULT_MAX_SIM_SECONDS) == 315.0,
        "decision_ms=500 -> max 630 steps (630 s sim cap)")

    # State + baseline override preservation (in memory only, no writes).
    state = load_state()
    print(f"[check] state phase={state.get('phase')} keys={sorted(state.keys())}", flush=True)
    gate = state.get("gate") or {}
    base = gate.get("baseline") or {}
    chk(bool(state.get("gate_done")) and bool(gate), "recorded Stage A gate present")
    chk(gate.get("pass") is False, "Stage A gate record truthfully FAIL (pass=false)")
    for k, exp in STAGEB_BASELINE_EXPECTED.items():
        got = base.get(k)
        chk(got is not None and abs(float(got) - float(exp)) < 1e-9,
            f"gate.baseline.{k}={got} matches baseline {exp}")
    chk(base.get("student_bias") == STAGEB_BASELINE_EXPECTED_BIAS,
        "gate.baseline.student_bias=0.50 (eval parity)")
    chk(int(base.get("games", -1)) == 62, "gate.baseline.games=62")
    chk(str(base.get("checkpoint")) == str(U50_CKPT), "gate.baseline.checkpoint = upd_050.pt")
    chk(len(state.get("stage_a", [])) == 12, "Stage A history preserved (12 iterations)")
    try:
        ov = apply_baseline_override(state)
        ov2 = apply_baseline_override(ov)
        chk(ov["gate"] == state["gate"] and ov["stage_a"] == state["stage_a"],
            "override preserves gate and stage_a byte-for-byte (dict equality)")
        chk(ov["stage_b_seed_mode"] == BASELINE_OVERRIDE_MODE
            and ov["stage_b_seed_ckpt"] == str(U50_CKPT),
            "override records stage_b_seed_mode=baseline_upd_050_override + seed ckpt")
        chk(ov.get("phase") == "stage_b" or state.get("phase") in ("stage_b", "report", "done"),
            f"override phase -> stage_b (now {ov.get('phase')})")
        chk(ov == ov2, "apply_baseline_override is idempotent")
        chk(abs(min_upd8_win_rate(ov) - 0.307) < 1e-12,
            "Update 8 gate min WR = 0.307 (0.387 - 0.08)")
        chk(not state.get("stage_b_abort"), "no recorded stage_b_abort")
    except Exception as exc:
        chk(False, f"apply_baseline_override failed: {exc}")

    # PFSP plan / lane balance.
    w_d0 = {nm: 0.5 for nm in HARD_DECK_NAMES}
    probs = pfsp_probs(w_d0, HARD_DECK_NAMES)
    pvals = [((1.0 - 0.5) ** 2 + 0.10) for _ in HARD_DECK_NAMES]
    chk(abs(sum(probs.values()) - 1.0) < 1e-12
        and abs(probs[HARD_DECK_NAMES[0]] - 0.35 / sum(pvals)) < 1e-12
        and all(probs[nm] > 0 for nm in HARD_DECK_NAMES),
        "PFSP weights (1-w_d)^2 + 0.10 normalized, all 16 decks > 0")
    specs = plan_lanes(1, w_d0, [STAGEB_SNAP_SEED_LABEL], random.Random(910000 + 7919))
    league = [s for s in specs if s["kind"] == "league"]
    selfp = [s for s in specs if s["kind"] == "self_play"]
    pilots = Counter(s["pilot"] for s in league)
    pair_counts = Counter((s["pilot"], s["seat"]) for s in league)
    chk(len(specs) == 40 and len(league) == 32 and len(selfp) == 8,
        "lane plan: 40 total = 32 league + 8 self-play")
    chk(pilots["v80"] == 16 and pilots["u50"] == 16,
        f"league pilots balanced 16/16 (got {dict(pilots)})")
    chk(all(pair_counts[(p, st)] == 8 for p in ("v80", "u50") for st in (0, 1)),
        "pilot x seat balanced 8 each (4 combos x 8 = 32)")
    chk(all(s["opp_kind"] == s["policy_key"] for s in league)
        and all(s["dname"] in HARD_DECK_NAMES for s in league)
        and all(s["deck_pair"][s["seat"]] == list(HOG_MIRROR) for s in league),
        "league lanes: policy_key in {v80,u50}, hard deck, agent seat=HOG_MIRROR")
    chk(all(s["policy_key"] == f"snap:{STAGEB_SNAP_SEED_LABEL}" for s in selfp)
        and sum(1 for s in selfp if s["seat"] == 0) == 4
        and all(s["deck_pair"] == [list(HOG_MIRROR), list(HOG_MIRROR)] for s in selfp),
        "self-play lanes: HOG_MIRROR mirror vs snapshot, seats 4/4")
    chk(all(s["decision_ms"] == 500 for s in specs), "all 40 lanes decision_ms=500")

    # Filesystem / protected artifacts / disk.
    chk(STAGEB_REAL.is_dir(), f"Stage B output dir exists: {STAGEB_REAL}")
    chk(STAGEB_LINK.is_symlink() and STAGEB_LINK.resolve() == STAGEB_REAL.resolve(),
        f"symlink {STAGEB_LINK} -> {STAGEB_REAL.name}")
    chk(STAGEB_REPORT.parent.is_dir(), f"report dir exists: {STAGEB_REPORT.parent}")
    chk(U50_CKPT.exists(), f"seed/anchor checkpoint exists: {U50_CKPT}")
    chk(Path(d.V80_CKPT).exists(), f"v80 opponent checkpoint exists: {d.V80_CKPT}")
    free_gb = shutil.disk_usage(MAIN_ROOT).free / (1024 ** 3)
    chk(free_gb > 8.0, f"free disk {free_gb:.1f} GiB > 8 GiB")
    prot_ok, prot_msg, current_fp = _protected_status(state)
    chk(prot_ok, f"protected fingerprints: {prot_msg}")
    for k, v in current_fp.items():
        print(f"         {k}: {v}", flush=True)

    # Checkpoint loading as learner + anchor (fp32 on MPS), census, drift, schema.
    from native_runner.training.v4.policy_session import load_policy_v4

    learner = anchor = template = None
    try:
        t0 = time.perf_counter()
        template = torch.load(str(U50_CKPT), map_location="cpu", weights_only=False)
        chk(isinstance(template, dict) and "model_state_dict" in template
            and "contract" in template and template.get("schema") == "universal-card-actor-critic-checkpoint.v4",
            f"upd_050.pt v4 payload (schema={template.get('schema')}, "
            f"id={template.get('checkpoint_id')})")
        learner = load_policy_v4(str(U50_CKPT), device=DEVICE).model
        anchor = load_policy_v4(str(U50_CKPT), device=DEVICE).model
        anchor.eval()
        for p in anchor.parameters():
            p.requires_grad_(False)
        lsd, asd = learner.state_dict(), anchor.state_dict()
        diff = 0.0
        for k in lsd:
            if lsd[k].is_floating_point():
                diff = max(diff, float((lsd[k].float() - asd[k].float()).abs().max()))
            else:
                diff = max(diff, 0.0 if torch.equal(lsd[k], asd[k]) else 1.0)
        chk(lsd.keys() == asd.keys() and diff == 0.0,
            f"upd_050.pt loads cleanly as both learner and anchor (max diff={diff}, "
            f"{time.perf_counter() - t0:.1f}s)")
        chk(all(not p.requires_grad for p in anchor.parameters()),
            "anchor parameters frozen (requires_grad=False)")

        census = fe.freeze_trunk(learner)
        learner.train()
        for k, exp in STAGEB_EXPECTED_CENSUS.items():
            chk(int(census.get(k, -1)) == int(exp),
                f"param census {k}={census.get(k)} == {exp}")
        fe.attach_detached_value(learner)
        actor_params = [p for n, p in learner.named_parameters()
                        if fe.is_head_param(n) and not fe.is_value_param(n)]
        value_params = [p for n, p in learner.named_parameters()
                        if fe.is_value_param(n)]
        chk(sum(p.numel() for p in actor_params) == STAGEB_EXPECTED_CENSUS["actor_heads"]
            and sum(p.numel() for p in value_params) == STAGEB_EXPECTED_CENSUS["value_heads"]
            and sum(p.numel() for p in actor_params + value_params)
            == STAGEB_EXPECTED_CENSUS["trainable_heads"],
            "actor/value/trainable head param counts match 3,314,057 / 693,249 / 4,007,306")
        ref_trunk = {n: p.detach().cpu().clone() for n, p in learner.named_parameters()
                     if not fe.is_head_param(n)}
        chk(fe.trunk_drift_vs(learner, ref_trunk) == 0.0,
            "frozen trunk+LSTM drift vs U50 snapshot == 0.0")
        chk(all(not p.requires_grad for n, p in learner.named_parameters()
                if not fe.is_head_param(n)),
            "all non-head (encoder/LSTM/embedding) params frozen")

        opt_a = torch.optim.Adam(actor_params, lr=STAGEB_LR_ACTOR_PEAK)
        opt_c = torch.optim.Adam(value_params, lr=STAGEB_LR_CRITIC)
        chk(opt_a is not None and opt_c is not None,
            "Adam optimizers construct (actor 3.0e-5, critic 5.0e-5)")

        # Round-trip save/load of the v4 Stage B checkpoint schema in a temp dir.
        tmp_dir = Path(tempfile.mkdtemp(prefix="stageb_check_"))
        try:
            tmp_ck = save_stage_b_checkpoint(
                tmp_dir / "upd_001.pt", learner, 1, template, opt_actor=opt_a,
                opt_critic=opt_c, kl_coef_used=STAGEB_KL_START,
                kl_coef_next=STAGEB_KL_START, lr_actor=0.0, census=census,
                seed_mode=BASELINE_OVERRIDE_MODE, seed_ckpt=U50_CKPT,
                anchor_ckpt=U50_CKPT)
            loaded = load_policy_v4(str(tmp_ck), device="cpu")
            raw = torch.load(str(tmp_ck), map_location="cpu", weights_only=False)
            chk(loaded.update_step == 1 and loaded.checkpoint_id == "stageB_league2_upd001"
                and loaded.training_stage == "stageB_league2",
                "Stage B checkpoint schema round-trips through load_policy_v4")
            chk("stageb_opt_actor_state_dict" in raw
                and "stageb_opt_critic_state_dict" in raw
                and raw.get("kl_coef_next") == STAGEB_KL_START
                and raw.get("extra", {}).get("stage_b_seed_mode") == BASELINE_OVERRIDE_MODE,
                "Stage B checkpoint embeds optimizer states + override metadata")
            sdiff = max(float((raw["model_state_dict"][k].float()
                               - loaded.model.state_dict()[k].float()).abs().max())
                        for k in raw["model_state_dict"])
            chk(sdiff == 0.0, f"Stage B checkpoint model weights load exactly (diff={sdiff})")
            del loaded, raw
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        if rollout:
            print("[check-rollout] one live 10-tick lane (decision_ms=500) + anchor cache + "
                  "1-epoch PPO update ...", flush=True)
            dname = HARD_DECK_NAMES[0]
            pair = [list(HOG_MIRROR), list(ALL_DECKS[dname])]
            spec = {
                "lane": 0, "kind": "league", "policy_key": "u50", "pilot": "u50",
                "deck_name": dname, "opp_kind": "u50", "dname": dname,
                "seat": 0, "seed": 1234567, "decision_ms": 500,
                "deck_pair": pair, "snap_label": None,
            }
            profile: dict[str, float] = {}
            t_ro = time.perf_counter()
            lanes = fe._lockstep_games(
                learner, agent_mode="sample", agent_gate_bias=STAGEB_EVAL_BIAS,
                capture=True, opp_models={"u50": anchor}, specs=[spec], device=DEVICE,
                decision_ms=500, max_steps=None,
                max_sim_seconds=fe.DEFAULT_MAX_SIM_SECONDS,
                anchor_model=anchor, anchor_shared=True, cache_encoded=True,
                profile=profile, trunk_dtype=None, opp_bf16=False,
                opp_gate_bias={"u50": STAGEB_EVAL_BIAS})
            rollout_s = time.perf_counter() - t_ro
            chk(len(lanes) == 1 and len(lanes[0].get("captures", [])) > 0
                and lanes[0].get("decision_ms") == 500 and lanes[0].get("steps", 0) >= 1,
                f"rollout: 1 lane, steps={lanes[0].get('steps') if lanes else '-'}, "
                f"captures={len(lanes[0].get('captures', [])) if lanes else 0}, "
                f"decision_ms={lanes[0].get('decision_ms') if lanes else '-'} "
                f"({rollout_s:.1f}s, won={lanes[0].get('won') if lanes else '-'})")
            episodes = fe.episodes_from_lanes(lanes)
            anchor_cache = fe._anchor_cache_from_captures(episodes)
            anchor_src = "folded_anchor_shared"
            if anchor_cache is None:
                anchor_cache = fe.replay_anchor_cache5(anchor, episodes, DEVICE, STAGEB_CHUNK)
                anchor_src = "replay_fallback"
            chk(anchor_cache is not None and len(anchor_cache) == 1,
                f"anchor cache built ({anchor_src})")
            t_op = time.perf_counter()
            met = fe.ppo_update4(
                learner, episodes, opt_a, opt_c, anchor_cache, device=DEVICE,
                warmup=False, actor_params=actor_params, value_params=value_params,
                chunk=STAGEB_CHUNK, ent_coef=0.0, kl_coef=STAGEB_KL_START,
                normalize_adv=False, max_epochs=1, use_cached_trunk=True,
                trunk_dtype=None, gamma=STAGEB_GAMMA, lam=STAGEB_LAM,
                anchor_gate_abort=STAGEB_GKL_ABORT,
                anchor_cand_abort=STAGEB_CKL_ABORT,
                anchor_target_abort=STAGEB_TKL_ABORT,
                profile_out=profile)
            opt_s = time.perf_counter() - t_op
            drift_after = fe.trunk_drift_vs(learner, ref_trunk)
            gkl = float(met.get("anchor_gate_kl", 0.0) or 0.0)
            ckl = float(met.get("anchor_cand_kl", 0.0) or 0.0)
            tkl = float(met.get("anchor_target_kl", 0.0) or 0.0)
            nan = int(met.get("nan_trips", 0) or 0)
            nf_grad = int(met.get("non_finite_grad_events", 0) or 0)
            failed = int(met.get("failed_optimizer_steps", 0) or 0)
            chk(nan == 0 and nf_grad == 0 and failed == 0,
                f"PPO update finite (nan_trips={nan}, nf_grad={nf_grad}, failed_opt={failed})")
            chk(int(met.get("epochs_taken", 0) or 0) == 1,
                f"PPO update took 1 epoch (epochs_taken={met.get('epochs_taken')}, "
                f"chunks={met.get('chunks')}, steps={met.get('steps')}, {opt_s:.1f}s)")
            chk(drift_after == 0.0, f"post-update frozen trunk drift == {drift_after}")
            chk(gkl <= STAGEB_GKL_ABORT and ckl <= STAGEB_CKL_ABORT
                and tkl <= STAGEB_TKL_ABORT and not int(met.get("anchor_abort", 0) or 0),
                f"anchor KL within limits: gKL={gkl:.4f} cKL={ckl:.4f} tKL={tkl:.4f} "
                f"(max {STAGEB_GKL_ABORT}/{STAGEB_CKL_ABORT}/{STAGEB_TKL_ABORT})")
            print(f"         profile: sim={profile.get('sim_step_s', 0):.1f}s "
                  f"bridge={profile.get('bridge_obs_s', 0):.1f}s "
                  f"fwd={profile.get('mps_fwd_s', 0):.1f}s "
                  f"heads={profile.get('ppo_heads_s', 0):.1f}s "
                  f"rss={fe.rss_mb():.0f}MB", flush=True)
            del lanes, episodes, anchor_cache, met
            mps_cleanup()
    except Exception as exc:
        import traceback as _tb
        chk(False, f"load/rollout check raised: {exc}")
        print(_tb.format_exc(), flush=True)
    finally:
        try:
            del learner, anchor, template
        except Exception:
            pass
        mps_cleanup()

    if fails:
        print(f"[check] FAILED ({len(fails)}): " + "; ".join(fails), flush=True)
        return 1
    print("[check] PASS — all preflight checks OK", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Autonomous overnight UC pipeline")
    ap.add_argument("--start-from-baseline", action="store_true",
                    help="preserve the recorded failed Stage A gate and run Stage B "
                         "from baseline upd_050.pt (learner + KL anchor)")
    ap.add_argument("--check", action="store_true",
                    help="fast dry config/load/state verification (no state or "
                         "checkpoint writes)")
    ap.add_argument("--check-rollout", action="store_true",
                    help="like --check plus one live lane rollout + 1-epoch PPO update "
                         "(in memory only)")
    args = ap.parse_args(argv)
    if args.check or args.check_rollout:
        return check_preflight(rollout=bool(args.check_rollout))

    ensure_dirs()
    state = load_state()
    try:
        if args.start_from_baseline:
            before_gate = json.loads(json.dumps(state.get("gate")))
            before_stage_a = json.loads(json.dumps(state.get("stage_a")))
            state = apply_baseline_override(state)
            if state.get("gate") != before_gate or state.get("stage_a") != before_stage_a:
                raise RuntimeError("override unexpectedly modified gate/stage_a history")
            state["stage_b_launch"] = {
                "module": "hog26.overnight_uc_pipeline",
                "pid": os.getpid(),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "argv": sys.argv,
            }
            save_state(state)
        log(f"=== overnight UC pipeline start phase={state['phase']} device={DEVICE} "
            f"seed_mode={state.get('stage_b_seed_mode')} ===")
        if state["phase"] == "stage_a":
            stage_a_run(state)
            state["phase"] = "gate"
            save_state(state)
        if state["phase"] == "gate":
            gate = stage_a_gate(state)
            if not gate.get("pass"):
                raise RuntimeError(f"Stage A gate FAILED: {gate.get('reason', 'WR condition')}")
            state["phase"] = "stage_b"
            save_state(state)
        if state["phase"] == "stage_b":
            stage_b_run(state)
            state["phase"] = "report"
            save_state(state)
        if state["phase"] == "report":
            if state.get("stage_b_seed_mode") == BASELINE_OVERRIDE_MODE:
                morning_report_stage_b(state)
            else:
                morning_report(state)
            state["phase"] = "done"
            save_state(state)
        log("=== overnight UC pipeline DONE ===")
        return 0
    except Exception as exc:
        log(f"=== ABORT: {exc} ===")
        log(traceback.format_exc())
        try:
            if (state.get("stage_b_seed_mode") == BASELINE_OVERRIDE_MODE
                    or state.get("phase") in ("stage_b", "report")):
                write_stageb_abort_report(state, str(exc))
            else:
                REPORT.write_text("# Overnight UC Report\n\n## ABORTED\n\n"
                                  f"`{exc}`\n\nSee `{LOG}`.\n", encoding="utf-8")
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
