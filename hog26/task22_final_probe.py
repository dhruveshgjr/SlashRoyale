"""Task-22 final probe (H2 mirror) — inference-only, NEW file (no protected edits).

Owner binding decision (Task-22 handoff):
  Do NOT train. Do NOT play live. Run ONE final probe to complete H2 via the
  feasible mirror direction, then bind to the result.

Primary arm (pre-registered before any game):
  Bridge eval with the OPPONENT mode forced to ARGMAX (mirrors lockstep:
  FirstLightBridge(..., sample=False) -> fl_debug_server decode_plan(gate_bias,
  sample=False) = "biased_argmax"), agent + all other live flags unchanged
  (SyncedFirstLightBridge, gate_bias 0.5, anti-leak 40, bridge-defense 0,
  hero off, commit-sync ON).  Disaster pool n=120 paired (exact D1 arm-1
  seeds/opponents from diagnosis/antileak_ablation.json: gate seeds 50000+,
  30 seeds per style sorted by seed for drill/lava/siege/graveyard).
  Base = artifacts/Everlight_blue_league_r3/best_blue.pt,
  Candidate = artifacts/Everlight_OT_task22_r1/upd_060.pt.

Pre-registered interpretation (written by --preregister BEFORE running):
  H2 CONFIRMED: candidate disaster WR under bridge-argmax exceeds candidate
    under bridge-live (D1 arm 1) by >= +10pp, AND base swings <= +4pp
    (|base swing| <= 4pp: candidate-specific overfit, not harness-wide).
  H2 REFUTED: candidate swing < +10pp, or base swings equally (> 4pp).
  BLOCKER: bridge cannot force opponent argmax without protected edits.
  Lava reported separately; never gated on Lava alone (n=30).
  Partial n honestly disclosed if the 75-min stop-launch mark truncates.

Optional arm (only if >= 30 min remain after primary):
  Lockstep-argmax eval (default mode, no protected edits), base + candidate,
  SAME 120 seeds, disaster n=120 -> harness_2x2.json deconfounding seed-family
  vs harness in the 31.9pp D0 disaster gap.

No training, no live games, no checkpoint promotion, gate.json untouched.
Imports shared/protected modules read-only; only this file is new code.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "artifacts" / "Everlight_OT_task22_r1" / "diagnosis" / "final_probe"
DIAG_DIR = ROOT / "artifacts" / "Everlight_OT_task22_r1" / "diagnosis"
BASE_CKPT = ROOT / "artifacts" / "Everlight_blue_league_r3" / "best_blue.pt"
CAND_CKPT = ROOT / "artifacts" / "Everlight_OT_task22_r1" / "upd_060.pt"
GATE_ROWS = ROOT / "artifacts" / "Everlight_OT_task22_r1" / "gate_eval" / "rows.jsonl"
GATE_JSON = ROOT / "artifacts" / "Everlight_OT_task22_r1" / "gate.json"
D1_ABLATION = DIAG_DIR / "antileak_ablation.json"
HARNESS_GAP = DIAG_DIR / "harness_gap.json"

DISASTER_STYLES = ("drill", "lava", "siege", "graveyard")
PER_STYLE = 30
EXPECTED_N = PER_STYLE * len(DISASTER_STYLES)
GATE_SEED_BASE = 50000
GATE_N = 300

# Wall-clock caps for this session (started 2026-12-25 23:33:12 IST):
#   hard cap 90 min -> 01:03:12 IST; stop launching new games at 75 min -> 00:48:12 IST.
SESSION_START_EPOCH = 1798221794
STOP_LAUNCH_EPOCH = 1798226294
WALL_CAP_EPOCH = 1798227194

STAT_KEYS = ["anti_leak_forced", "bridge_defense_forced", "refused_rollback",
             "hand_substituted", "pending_timeouts", "spell_event_pos_fallback",
             "building_blocked_dropped", "building_tile_nudged",
             "elixir_sanity_dropped", "refusal_commit_missed", "commit_failed",
             "commit_refused", "commit_slot_fallback", "commit_tile_approx",
             "start_failures", "act_failures"]

DETERMINISTIC_COMPARE_KEYS = ("win", "ticks", "crowns_ours", "crowns_opp",
                              "net_dmg", "decisions", "plays", "avg_el",
                              "el_ticks", "lt3", "under_3_el_rate", "card_usage")


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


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


def _git_status_lines() -> list[str]:
    out = _git("status", "--porcelain")
    return [l for l in out.splitlines() if l.strip()]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break  # tolerate truncated final line
    return rows


def _append_jsonl(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
        fh.flush()


def _key(r: dict[str, Any]) -> tuple[int, int, str, str]:
    return (int(r["seed"]), int(r["seat"]), str(r["opp_style"]), str(r["deck"]))


def _paired_stats(base_rows: list[dict[str, Any]], cand_rows: list[dict[str, Any]],
                  keyfn: Any = _key) -> dict[str, Any]:
    bmap = {keyfn(r): r for r in base_rows}
    cmap = {keyfn(r): r for r in cand_rows}
    keys = sorted(set(bmap) & set(cmap), key=lambda k: str(k))
    diffs = [int(cmap[k]["win"]) - int(bmap[k]["win"]) for k in keys]
    n = len(diffs)
    if n == 0:
        return {"n_paired": 0, "delta_pp": 0.0, "ci90": [0.0, 0.0],
                "wins_base": 0, "wins_cand": 0}
    mean = sum(diffs) / n
    if n > 1:
        var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
        se = math.sqrt(var / n)
    else:
        se = 0.0
    z = 1.6448536269514722
    return {"n_paired": n, "delta_pp": round(100.0 * mean, 2),
            "ci90": [round(100.0 * (mean - z * se), 2),
                     round(100.0 * (mean + z * se), 2)],
            "wins_base": sum(int(bmap[k]["win"]) for k in keys),
            "wins_cand": sum(int(cmap[k]["win"]) for k in keys)}


def _wilson90_pct(w: int, n: int, z: float = 1.6448536269514722) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = w / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(max(0.0, p * (1.0 - p) / n + z * z / (4.0 * n * n))) / d
    return [round(100.0 * (c - h), 1), round(100.0 * (c + h), 1)]


def _wr(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    w = sum(int(r["win"]) for r in rows)
    return {"n": n, "wins": w, "wr_pct": round(100.0 * w / max(1, n), 1),
            "wilson90": _wilson90_pct(w, n)}


def _stats_totals(rows: list[dict[str, Any]], field: str = "bridge_stats") -> dict[str, int]:
    tot = Counter()
    for r in rows:
        st = r.get(field) or {}
        for k in STAT_KEYS:
            tot[k] += int(st.get(k, 0) or 0)
    return {k: int(tot.get(k, 0)) for k in STAT_KEYS}


# --------------------------------------------------------------------------
# Specs (exact D1 arm-1 specs, reconstructed the same way task22_diagnose did)
# --------------------------------------------------------------------------

def disaster_specs_by_style() -> dict[str, list[dict[str, Any]]]:
    from hog26.task20_screen import build_specs

    specs = build_specs(GATE_N, seed_base=GATE_SEED_BASE)
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in specs:
        if str(s["opp_style"]) in DISASTER_STYLES:
            by[str(s["opp_style"])].append(s)
    out: dict[str, list[dict[str, Any]]] = {}
    for style in DISASTER_STYLES:
        out[style] = sorted(by[style], key=lambda x: int(x["seed"]))[:PER_STYLE]
    return out


def ordered_specs() -> list[dict[str, Any]]:
    """Round-robin across styles so partial coverage stays balanced per style."""
    by = disaster_specs_by_style()
    out: list[dict[str, Any]] = []
    for i in range(PER_STYLE):
        for style in DISASTER_STYLES:
            out.append(by[style][i])
    return out


def _spec_keys(specs: list[dict[str, Any]]) -> set[tuple[int, int, str, str]]:
    return {(int(s["seed"]), int(s["seat"]), str(s["opp_style"]), str(s["deck"]))
            for s in specs}


# --------------------------------------------------------------------------
# Step 1 / Step 2: capability verification + pre-registration
# --------------------------------------------------------------------------

def _preregister(_args: argparse.Namespace) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg_path = OUT_DIR / "final_probe_config.json"
    rows_path = OUT_DIR / "h2_mirror_rows.jsonl"
    if rows_path.is_file() and _load_jsonl(rows_path):
        print("[preregister] REFUSE: h2_mirror_rows.jsonl already has rows; "
              "pre-registration must precede the run", flush=True)
        return 2
    if cfg_path.is_file():
        print(f"[preregister] config already exists (not overwritten): {cfg_path}", flush=True)
        return 0

    specs = ordered_specs()
    keys = sorted(_spec_keys(specs))
    base_sha = _sha256(BASE_CKPT)
    cand_sha = _sha256(CAND_CKPT)
    gate_sha = _sha256(GATE_JSON)
    status_lines = _git_status_lines()
    d1 = json.loads(D1_ABLATION.read_text(encoding="utf-8")) if D1_ABLATION.is_file() else {}
    a1 = (d1.get("arms") or {}).get("arm1_live_matched_synced_al40", {})

    cfg: dict[str, Any] = {
        "task": "Task-22 final probe (H2 mirror, inference-only)",
        "pre_registered_utc": _now_iso(),
        "pre_registered_note": "Written BEFORE any primary-arm game is launched.",
        "owner_binding": "Do NOT train. Do NOT play live. ONE final probe to complete H2 "
                         "via the feasible mirror direction, then bind to the result.",
        "checkpoints": {
            "base": str(BASE_CKPT), "base_sha256": base_sha,
            "candidate": str(CAND_CKPT), "candidate_sha256": cand_sha,
        },
        "gate_json": {"path": str(GATE_JSON), "sha256": gate_sha, "untouched": True},
        "seed_design": {
            "source": "exact D1 arm-1 specs (task22_diagnose._gate_specs(30)): "
                      "task20_screen.build_specs(300, seed_base=50000), disaster styles "
                      "drill/lava/siege/graveyard, first 30 seeds per style sorted by seed",
            "n_per_style": PER_STYLE, "styles": list(DISASTER_STYLES),
            "n_total": len(specs), "n_unique_keys": len(keys),
            "seed_min": min(k[0] for k in keys), "seed_max": max(k[0] for k in keys),
            "spec_keys": [list(k) for k in keys],
            "disjoint_from": ["training 950000+", "training-eval 880000+", "GY audit 70000+"],
            "pairing_note": "specs are identical for base_r3 and candidate; D1 arm 1 and "
                            "gate base rows on these same specs are the bridge-live reference",
        },
        "primary_arm": {
            "name": "bridge_argmax",
            "agent": {"class": "SyncedFirstLightBridge (commit-sync ON)",
                      "gate_bias": 0.5, "anti_leak_ticks": 40,
                      "bridge_defense_ticks": 0, "hero_coding": "off",
                      "enable_hero_abilities": False, "sample": False},
            "opponent": {"class": "FirstLightBridge (live bridge opponent)",
                         "sample": False,
                         "decode_plan": "biased_argmax (gate_bias=opp_gate per spec; "
                                        "0.5 for all four disaster styles)",
                         "anti_leak_ticks": 40, "bridge_defense_ticks": 0},
            "how_argmax_is_forced": "Explicit FirstLightBridge(..., sample=False) kwarg in "
                                    "this new file -> _request sends no sample flag -> "
                                    "fl_debug_server decode_plan(gate_bias, sample=False) "
                                    "= biased_argmax. No protected edits. Runtime evidence: "
                                    "opponent act payloads and server debug echoes record "
                                    "sample=False and gate_bias=0.5.",
            "arms": ["base_r3", "candidate"],
            "n_paired_target": EXPECTED_N,
        },
        "reference_arms_bridge_live": {
            "candidate_d1_arm1": {
                "file": "artifacts/Everlight_OT_task22_r1/gate_eval/rows.jsonl "
                        "(candidate rows on the exact 120 specs; identical to "
                        "diagnosis/antileak_ablation.json arm1_live_matched_synced_al40)",
                "recorded_overall_disaster": a1.get("overall_disaster"),
                "recorded_lava": a1.get("lava"),
            },
            "base_bridge_live": {
                "file": "artifacts/Everlight_OT_task22_r1/gate_eval/rows.jsonl "
                        "(base_r3 rows on the exact 120 specs; same live-matched flags)",
            },
        },
        "pre_registered_interpretation": {
            "swing_definitions": {
                "candidate_swing_pp": "candidate disaster WR(bridge_argmax) - candidate "
                                      "disaster WR(D1 arm1 bridge_live), paired subset",
                "base_swing_pp": "base disaster WR(bridge_argmax) - base disaster WR "
                                 "(bridge_live gate base rows), paired subset",
            },
            "H2_CONFIRMED": "candidate_swing_pp >= +10.0 AND base_swing_pp <= +4.0 "
                            "(candidate-specific overfit; base does not swing up equally)",
            "H2_REFUTED": "candidate_swing_pp < +10.0 OR base_swing_pp > +4.0 "
                          "(base swings equally / harness-wide)",
            "BLOCKER": "bridge cannot force opponent argmax without protected edits "
                       "-> STOP_TRAINING_FINAL (not expected: sample=False is supported)",
            "lava": "reported separately; not gated on Lava alone (n=30)",
            "ci_method": "paired per-spec win differences, normal approx z=1.6448536",
            "partial_n_rule": "at the 75-min stop-launch mark no new games are launched; "
                              "achieved paired n reported honestly and marked partial if <120",
        },
        "optional_arm": {
            "name": "lockstep_argmax_same_seeds",
            "condition": "only if >= 30 min remain after primary completes",
            "design": "finetune_everlight._lockstep_games(agent_mode='greedy', "
                      "agent_gate_bias=0.5, opp_gate_bias=0.5) base+candidate on exact "
                      "same 120 specs; deconfounds seed-family vs harness in the 31.9pp "
                      "D0 disaster gap (D0 used fresh 910000+ seeds)",
            "output": "harness_2x2.json",
        },
        "caps": {
            "wall_cap_min": 90, "stop_launch_min": 75,
            "session_start_epoch": SESSION_START_EPOCH,
            "stop_launch_epoch": STOP_LAUNCH_EPOCH,
            "wall_cap_epoch": WALL_CAP_EPOCH,
            "session_start_local": "2026-12-25 23:33:14 IST",
            "stop_launch_local": "2026-12-26 00:48:14 IST",
            "wall_cap_local": "2026-12-26 01:03:14 IST",
        },
        "git": {
            "head": _git("rev-parse", "HEAD"),
            "status_porcelain_baseline": status_lines,
            "modified_tracked_baseline": [l[3:].strip() for l in status_lines
                                          if l[:2].strip() == "M"],
            "expected_owner_modified": [
                "hog26/auto_requeue.py", "hog26/finetune_everlight.py",
                "hog26/firstlight_bridge.py", "hog26/fl_tournament.py",
                "hog26/hero_ability.py", "hog26/play_live.py"],
        },
        "constraints": {"no_training": True, "no_live_games": True,
                        "no_promotion": True, "no_protected_edits": True},
    }
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"[preregister] wrote {cfg_path} (n_specs={len(specs)}, cand_sha={cand_sha[:12]})",
          flush=True)
    return 0


# --------------------------------------------------------------------------
# Bridge runner (gate-equivalent, explicit opponent argmax flag + runtime probe)
# --------------------------------------------------------------------------

def _bridge_run_one(task: dict[str, Any]) -> dict[str, Any]:
    import hog26.train_ot_targeted as t22
    from hog26.firstlight_bridge import FirstLightBridge
    from hog26.fl_tournament import state_to_frame
    from hog26.league4_sim import (DEFAULT_CLIENT, HOG26_HERO_IG,
                                   make_league4_env)
    from hog26.synced_firstlight_bridge import SyncedFirstLightBridge

    class _ProbeOppBridge(FirstLightBridge):
        """FirstLightBridge opponent that records what the server echoed."""

        def __init__(self, *a: Any, **kw: Any) -> None:
            self.p_acts = 0
            self.p_payload_sample_true = 0
            self.p_echo_sample_true = 0
            self.p_gate_bias_min = 10 ** 9
            self.p_gate_bias_max = -10 ** 9
            super().__init__(*a, **kw)

        def _request(self, payload: dict[str, Any]) -> dict[str, Any] | None:
            resp = super()._request(payload)
            if payload.get("op") == "act" and resp and resp.get("ok"):
                dbg = resp.get("debug") or {}
                self.p_acts += 1
                if bool(payload.get("sample", False)):
                    self.p_payload_sample_true += 1
                if bool(dbg.get("sample", False)):
                    self.p_echo_sample_true += 1
                gb = float(dbg.get("gate_bias", 0.0))
                self.p_gate_bias_min = min(self.p_gate_bias_min, gb)
                self.p_gate_bias_max = max(self.p_gate_bias_max, gb)
            return resp

    seat = int(task["seat"])
    opp_seat = 1 - seat
    boss_spec = t22.DECK_POOL[str(task["deck"])]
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
                sample=False,
            )
            opp = _ProbeOppBridge(
                str(task["opp_ckpt"]), team=opp_seat,
                gate_bias=float(task.get("opp_gate", 0.5)),
                anti_leak_ticks=int(task.get("opp_anti_leak", 40)),
                bridge_defense_ticks=0,
                sample=bool(task.get("opp_sample", False)),
            )
            me.reset()
            opp.reset()
            for _ in range(max_steps):
                st = env.battle_state
                if hp0_me is None:
                    hp0_me = t22._tower_hp_sum_local(st, seat)
                    hp0_opp = t22._tower_hp_sum_local(st, opp_seat)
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
                a_me = t22._enc_local(env, p_me, seat)
                a_opp = t22._enc_local(env, p_opp, opp_seat)
                env.step({"blue": a_me if seat == 0 else a_opp,
                          "red": a_opp if seat == 0 else a_me})
            st = env.battle_state
            hp1_me = t22._tower_hp_sum_local(st, seat)
            hp1_opp = t22._tower_hp_sum_local(st, opp_seat)
            win = 1 if (st.game_over and int(st.winner) == seat) else 0
            stats_me = {k: int(v) for k, v in (getattr(me, "stats", {}) or {}).items()}
            stats_opp = {k: int(v) for k, v in (getattr(opp, "stats", {}) or {}).items()}
            probe = {
                "opp_acts": int(getattr(opp, "p_acts", 0)),
                "payload_sample_true": int(getattr(opp, "p_payload_sample_true", 0)),
                "echo_debug_sample_true": int(getattr(opp, "p_echo_sample_true", 0)),
                "gate_bias_min": (None if getattr(opp, "p_acts", 0) == 0
                                  else round(float(opp.p_gate_bias_min), 4)),
                "gate_bias_max": (None if getattr(opp, "p_acts", 0) == 0
                                  else round(float(opp.p_gate_bias_max), 4)),
                "expected_decode_plan": "biased_argmax",
            }
    finally:
        for b in (me, opp):
            if b is not None:
                try:
                    b.close()
                except Exception:
                    pass
    latencies.sort()
    return {
        "arm": str(task.get("arm", "")), "mode": str(task.get("mode", "")),
        "seed": int(task["seed"]), "seat": seat,
        "opp_style": str(task.get("opp_style", "")), "deck": str(task["deck"]),
        "opp_gate": float(task.get("opp_gate", 0.5)),
        "opp_sample": bool(task.get("opp_sample", False)),
        "win": int(win), "ticks": int(st.tick),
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
        "bridge_stats": stats_me,
        "opp_bridge_stats": stats_opp,
        "opp_probe": probe,
        "seconds": round(time.monotonic() - t0, 1),
    }


def _bridge_tasks(ckpt_by_arm: dict[str, str], specs: list[dict[str, Any]],
                  arm_order: list[str], blocked: set[tuple[str, int, int, str, str]] | None = None
                  ) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for spec in specs:
        for arm in arm_order:
            k = (arm, int(spec["seed"]), int(spec["seat"]),
                 str(spec["opp_style"]), str(spec["deck"]))
            if blocked and k in blocked:
                continue
            tasks.append({
                "arm": arm, "mode": "bridge_argmax",
                "me_ckpt": ckpt_by_arm[arm],
                "opp_ckpt": str(spec["opp_ckpt"]),
                "opp_gate": float(spec["opp_gate"]),
                "gate_bias": 0.5, "anti_leak_ticks": 40, "bridge_defense_ticks": 0,
                "opp_sample": False, "opp_anti_leak": 40,
                "seat": int(spec["seat"]), "deck": str(spec["deck"]),
                "opp_style": str(spec["opp_style"]), "seed": int(spec["seed"]),
                "decision_ms": 500,
            })
    return tasks


def _row_arm_key(r: dict[str, Any]) -> tuple[str, int, int, str, str]:
    return (str(r.get("arm", "")), int(r["seed"]), int(r["seat"]),
            str(r["opp_style"]), str(r["deck"]))


def _run_bridge_tasks(tasks: list[dict[str, Any]], workers: int, rows_path: Path,
                      errors_path: Path, label: str,
                      stop_launch_epoch: int | None = None) -> list[dict[str, Any]]:
    """Run tasks with an in-flight cap of `workers`; stop submitting at deadline."""
    done_rows = _load_jsonl(rows_path)
    done = {_row_arm_key(r) for r in done_rows}
    todo = [t for t in tasks if _row_arm_key(t) not in done]
    print(f"[{label}] total={len(tasks)} done={len(done_rows)} todo={len(todo)} "
          f"workers={workers}", flush=True)
    ran: list[dict[str, Any]] = []
    if not todo:
        return ran
    t0 = time.monotonic()
    errors: list[dict[str, Any]] = []
    if workers <= 1:
        for t in todo:
            if stop_launch_epoch is not None and time.time() >= stop_launch_epoch:
                print(f"[{label}] stop-launch deadline reached; stopping", flush=True)
                break
            try:
                r = _bridge_run_one(t)
            except Exception as exc:
                errors.append({"task": {k: t.get(k) for k in ("arm", "seed", "seat", "opp_style", "deck")},
                               "error": f"{type(exc).__name__}: {exc}"})
                continue
            ran.append(r)
            _append_jsonl(rows_path, r)
            print(f"  [{label}] {len(ran)}/{len(todo)} {r['arm']} seed={r['seed']} win={r['win']} t={r['ticks']}", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=int(workers)) as ex:
            pending: dict[concurrent.futures.Future, dict[str, Any]] = {}
            idx = 0
            stopped = False

            def _submit_more() -> None:
                nonlocal idx, stopped
                while len(pending) < int(workers):
                    if idx >= len(todo):
                        return
                    if not stopped and stop_launch_epoch is not None and time.time() >= stop_launch_epoch:
                        stopped = True
                        print(f"[{label}] stop-launch deadline reached; draining in-flight, "
                              f"not launching remaining {len(todo) - idx} tasks", flush=True)
                    if stopped:
                        return
                    t = todo[idx]
                    idx += 1
                    pending[ex.submit(_bridge_run_one, t)] = t

            _submit_more()
            while pending:
                done, _ = concurrent.futures.wait(
                    pending, return_when=concurrent.futures.FIRST_COMPLETED)
                for fut in done:
                    t = pending.pop(fut)
                    try:
                        r = fut.result()
                    except Exception as exc:
                        errors.append({"task": {k: t.get(k) for k in ("arm", "seed", "seat", "opp_style", "deck")},
                                       "error": f"{type(exc).__name__}: {exc}"})
                        continue
                    ran.append(r)
                    _append_jsonl(rows_path, r)
                    if len(ran) % 8 == 0 or len(ran) == len(todo):
                        el = time.monotonic() - t0
                        rate = len(ran) / max(1e-6, el)
                        remain = len(todo) - len(ran)
                        eta = remain / max(1e-6, rate)
                        print(f"  [{label}] {len(ran)}/{len(todo)} ({el:.0f}s, {rate*60:.1f}/min, "
                              f"eta {eta/60:.1f}m) last {r['arm']} seed={r['seed']} win={r['win']} "
                              f"t={r['ticks']}", flush=True)
                _submit_more()
            if errors:
                for e in errors:
                    _append_jsonl(errors_path, e)
                print(f"[{label}] {len(errors)} task errors -> {errors_path}", flush=True)
    return ran


# --------------------------------------------------------------------------
# Replay check (Step 1 evidence: forced argmax + gate-row reproducibility)
# --------------------------------------------------------------------------

def run_replay_check(args: argparse.Namespace) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = _load_jsonl(GATE_ROWS)
    gate_map = {(r["arm"], *_key(r)): r for r in rows}
    by = disaster_specs_by_style()
    picks = [("candidate", "siege", 50006), ("candidate", "lava", 50013),
             ("base_r3", "lava", 50045), ("base_r3", "graveyard", 50007)]
    specs = ordered_specs()
    by_key = _key
    chosen_specs = []
    for arm, style, seed in picks:
        cand = [s for s in specs if int(s["seed"]) == int(seed) and str(s["opp_style"]) == style]
        if not cand:
            continue
        chosen_specs.append((arm, cand[0]))
    ckpt_by_arm = {"base_r3": str(BASE_CKPT), "candidate": str(CAND_CKPT)}
    tasks = []
    for arm, s in chosen_specs:
        tasks.append({
            "arm": arm, "mode": "replay_check",
            "me_ckpt": ckpt_by_arm[arm], "opp_ckpt": str(s["opp_ckpt"]),
            "opp_gate": float(s["opp_gate"]), "gate_bias": 0.5,
            "anti_leak_ticks": 40, "bridge_defense_ticks": 0,
            "opp_sample": False, "opp_anti_leak": 40,
            "seat": int(s["seat"]), "deck": str(s["deck"]),
            "opp_style": str(s["opp_style"]), "seed": int(s["seed"]),
            "decision_ms": 500,
        })
    rows_path = OUT_DIR / "replay_check_rows.jsonl"
    errors_path = OUT_DIR / "replay_check_errors.jsonl"
    if rows_path.is_file() and not args.resume_replay:
        rows_path.unlink()
    print(f"[replay-check] {len(tasks)} games, workers={args.workers}", flush=True)
    _run_bridge_tasks(tasks, min(int(args.workers), len(tasks)), rows_path, errors_path,
                      "replay-check")
    new_rows = _load_jsonl(rows_path)
    comparisons = []
    for r in new_rows:
        ref = gate_map.get((str(r["arm"]), *_key(r)))
        if ref is None:
            comparisons.append({"arm": r["arm"], "seed": r["seed"],
                                "seat": r["seat"], "opp_style": r["opp_style"],
                                "deck": r["deck"], "ref_found": False})
            continue
        diffs = {}
        for k in DETERMINISTIC_COMPARE_KEYS:
            if k in ref:
                if r.get(k) != ref.get(k):
                    diffs[k] = {"gate": ref.get(k), "replay": r.get(k)}
        comparisons.append({
            "arm": r["arm"], "seed": r["seed"], "seat": r["seat"],
            "opp_style": r["opp_style"], "deck": r["deck"], "ref_found": True,
            "match_all_deterministic": len(diffs) == 0,
            "diffs": diffs,
            "gate_win": ref.get("win"), "replay_win": r.get("win"),
            "gate_ticks": ref.get("ticks"), "replay_ticks": r.get("ticks"),
            "opp_probe": r.get("opp_probe"),
            "opp_bridge_stats": r.get("opp_bridge_stats"),
        })
    all_match = bool(comparisons) and all(c.get("match_all_deterministic") for c in comparisons)
    probe_ok = bool(new_rows) and all(
        (r.get("opp_probe") or {}).get("opp_acts", 0) > 0
        and int((r.get("opp_probe") or {}).get("payload_sample_true", 1)) == 0
        and int((r.get("opp_probe") or {}).get("echo_debug_sample_true", 1)) == 0
        for r in new_rows)
    out = {
        "task": "Task-22 final probe Step-1 capability + reproducibility check",
        "timestamp_utc": _now_iso(),
        "config": "primary bridge_argmax config: SyncedFirstLightBridge gate0.5 anti-leak40 "
                  "bd0 hero off + FirstLightBridge(opp, sample=False) gate_bias=opp_gate "
                  "(0.5) anti-leak40 bd0",
        "n_games": len(new_rows),
        "opponent_argmax_runtime_verified": probe_ok,
        "probe_rule": "every opponent act: payload sample flag false AND server debug "
                      "echo sample=false, gate_bias in [0.5,0.5]",
        "gate_rows_replay_all_deterministic_fields_match": all_match,
        "comparisons": comparisons,
    }
    (OUT_DIR / "replay_check.json").write_text(json.dumps(out, indent=2) + "\n",
                                               encoding="utf-8")
    print(f"[replay-check] argmax_runtime_verified={probe_ok} "
          f"gate_rows_match_all={all_match} -> replay_check.json", flush=True)
    return 0


# --------------------------------------------------------------------------
# Primary arm: h2_mirror
# --------------------------------------------------------------------------

def run_primary(args: argparse.Namespace) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg_path = OUT_DIR / "final_probe_config.json"
    if not cfg_path.is_file():
        print("[primary] BLOCKER: final_probe_config.json missing (pre-register first)",
              flush=True)
        return 2
    specs = ordered_specs()
    ckpt_by_arm = {"base_r3": str(BASE_CKPT), "candidate": str(CAND_CKPT)}
    tasks = _bridge_tasks(ckpt_by_arm, specs, ["base_r3", "candidate"])
    rows_path = OUT_DIR / "h2_mirror_rows.jsonl"
    errors_path = OUT_DIR / "h2_mirror_errors.jsonl"
    stop_epoch = int(args.stop_launch_epoch) if args.stop_launch_epoch else STOP_LAUNCH_EPOCH
    print(f"[primary] bridge_argmax paired disaster n={len(specs)} "
          f"(tasks={len(tasks)}) workers={args.workers} "
          f"stop_launch_in={max(0, stop_epoch - int(time.time()))}s", flush=True)
    _run_bridge_tasks(tasks, int(args.workers), rows_path, errors_path, "primary",
                      stop_launch_epoch=stop_epoch)
    return summarize_h2_mirror()


def summarize_h2_mirror() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = _load_jsonl(OUT_DIR / "h2_mirror_rows.jsonl")
    gate_rows = _load_jsonl(GATE_ROWS)
    specs = ordered_specs()
    spec_keys = _spec_keys(specs)
    spec_by_style = disaster_specs_by_style()
    style_keys = {st: _spec_keys(spec_by_style[st]) for st in DISASTER_STYLES}

    new_by_arm = {a: [r for r in rows if str(r["arm"]) == a and _key(r) in spec_keys]
                  for a in ("base_r3", "candidate")}
    ref_by_arm = {a: [r for r in gate_rows if str(r["arm"]) == a and _key(r) in spec_keys]
                  for a in ("base_r3", "candidate")}

    def subset(rs: list[dict[str, Any]], keys: set[tuple[int, int, str, str]] | None = None,
               style: str | None = None) -> list[dict[str, Any]]:
        out = rs
        if keys is not None:
            out = [r for r in out if _key(r) in keys]
        if style is not None:
            out = [r for r in out if str(r["opp_style"]) == style]
        return out

    def cell(rs_new_all: list[dict[str, Any]], rs_ref_all: list[dict[str, Any]]) -> dict[str, Any]:
        # Report the achieved paired subset cells consistently (new and ref on
        # the SAME specs); keep full-120 ref counts separately for context.
        paired_keys = {_key(r) for r in rs_new_all} & {_key(r) for r in rs_ref_all}
        rs_new = subset(rs_new_all, paired_keys)
        rs_ref = subset(rs_ref_all, paired_keys)
        return {
            "argmax": _wr(rs_new),
            "bridge_live_ref": _wr(rs_ref),
            "bridge_live_ref_full_120": _wr(rs_ref_all),
            "by_style": {
                st: {"argmax": _wr(subset(rs_new, style=st)),
                     "bridge_live_ref": _wr(subset(rs_ref, style=st)),
                     "swing_paired": _paired_stats(subset(rs_ref, style=st),
                                                   subset(rs_new, style=st))}
                for st in DISASTER_STYLES
            },
            "lava": {"argmax": _wr(subset(rs_new, style="lava")),
                     "bridge_live_ref": _wr(subset(rs_ref, style="lava"))},
            "swing_vs_bridge_live_paired": _paired_stats(rs_ref, rs_new),
            "swing_vs_bridge_live_lava_paired": _paired_stats(
                subset(rs_ref, style="lava"), subset(rs_new, style="lava")),
        }

    cand_cell = cell(new_by_arm["candidate"], ref_by_arm["candidate"])
    base_cell = cell(new_by_arm["base_r3"], ref_by_arm["base_r3"])

    # identity / determinism check against gate rows for shared specs
    def identity(rs_new, rs_ref):
        ref_map = {_key(r): r for r in rs_ref}
        shared = 0
        identical = 0
        for r in rs_new:
            ref = ref_map.get(_key(r))
            if ref is None:
                continue
            shared += 1
            if all(r.get(k) == ref.get(k) for k in DETERMINISTIC_COMPARE_KEYS if k in ref):
                identical += 1
        return {"shared_specs": shared, "identical_deterministic_fields": identical}

    # paired cand vs base under the same argmax arm
    cand_vs_base_argmax = _paired_stats(new_by_arm["base_r3"], new_by_arm["candidate"])
    cand_vs_base_ref = _paired_stats(ref_by_arm["base_r3"], ref_by_arm["candidate"])

    # swings on paired subsets
    c_sw = cand_cell["swing_vs_bridge_live_paired"]
    b_sw = base_cell["swing_vs_bridge_live_paired"]
    cand_swing_pp = c_sw["delta_pp"]
    base_swing_pp = b_sw["delta_pp"]

    if c_sw["n_paired"] == 0 or b_sw["n_paired"] == 0:
        verdict = "H2_PENDING_NO_DATA"
    elif cand_swing_pp >= 10.0 and base_swing_pp <= 4.0:
        verdict = "H2_CONFIRMED"
    else:
        verdict = "H2_REFUTED"
    partial = bool(c_sw["n_paired"] < EXPECTED_N or b_sw["n_paired"] < EXPECTED_N)

    probe_tot = {"opp_acts": 0, "payload_sample_true": 0, "echo_debug_sample_true": 0}
    gb_vals: list[float] = []
    for r in rows:
        p = r.get("opp_probe") or {}
        for k in probe_tot:
            probe_tot[k] += int(p.get(k, 0) or 0)
        if p.get("gate_bias_min") is not None:
            gb_vals.append(float(p["gate_bias_min"]))
            gb_vals.append(float(p["gate_bias_max"]))
    probe_ok = (probe_tot["opp_acts"] > 0 and probe_tot["payload_sample_true"] == 0
                and probe_tot["echo_debug_sample_true"] == 0)

    out = {
        "task": "Task-22 final probe H2 mirror (bridge-argmax)",
        "timestamp_utc": _now_iso(),
        "base_checkpoint": str(BASE_CKPT),
        "candidate_checkpoint": str(CAND_CKPT),
        "n_specs_target": EXPECTED_N,
        "n_rows_total": len(rows),
        "n_rows_by_arm": {a: len(new_by_arm[a]) for a in new_by_arm},
        "partial": partial,
        "partial_note": ("achieved paired n < 120 (stop-launch cap); verdict computed on "
                         "achieved paired rows and marked partial" if partial else ""),
        "arm_config": {
            "name": "bridge_argmax",
            "agent": "SyncedFirstLightBridge gate_bias=0.5 anti_leak=40 bridge_defense=0 "
                     "hero=off commit_sync=ON sample=False",
            "opponent": "FirstLightBridge sample=False (explicit) gate_bias=opp_gate(0.5) "
                        "anti_leak=40 bridge_defense=0 -> fl_debug_server biased_argmax",
        },
        "opponent_argmax_runtime_verified": probe_ok,
        "opponent_probe_totals": {
            **probe_tot,
            "gate_bias_min": (min(gb_vals) if gb_vals else None),
            "gate_bias_max": (max(gb_vals) if gb_vals else None),
        },
        "candidate": cand_cell,
        "base": base_cell,
        "swings": {
            "candidate_swing_pp": cand_swing_pp,
            "candidate_swing_ci90": c_sw["ci90"],
            "base_swing_pp": base_swing_pp,
            "base_swing_ci90": b_sw["ci90"],
            "candidate_lava_swing_pp": cand_cell["swing_vs_bridge_live_lava_paired"]["delta_pp"],
            "base_lava_swing_pp": base_cell["swing_vs_bridge_live_lava_paired"]["delta_pp"],
        },
        "candidate_vs_base_argmax_paired": cand_vs_base_argmax,
        "candidate_vs_base_bridge_live_ref_paired": cand_vs_base_ref,
        "gate_row_identity": {
            "candidate": identity(new_by_arm["candidate"], ref_by_arm["candidate"]),
            "base_r3": identity(new_by_arm["base_r3"], ref_by_arm["base_r3"]),
        },
        "agent_bridge_stats_totals": _stats_totals(rows, "bridge_stats"),
        "opponent_bridge_stats_totals": _stats_totals(rows, "opp_bridge_stats"),
        "pre_registered_rule": {
            "H2_CONFIRMED": "candidate_swing_pp >= +10.0 AND base_swing_pp <= +4.0",
            "H2_REFUTED": "otherwise",
        },
        "verdict": verdict,
        "verdict_note": ("H2 CONFIRMED: candidate-specific opponent-mode overfit -> "
                         "propose TASK22B_BRIDGE_IN_LOOP (owner approval required)"
                         if verdict == "H2_CONFIRMED" else
                         ("H2 REFUTED: forcing bridge opponent to argmax does not recover "
                          "candidate disaster WR beyond the pre-registered +10pp threshold -> "
                          "STOP_TRAINING_FINAL; r3 remains live default")),
    }
    (OUT_DIR / "h2_mirror.json").write_text(json.dumps(out, indent=2) + "\n",
                                            encoding="utf-8")
    print(f"[primary] verdict={verdict} partial={partial} "
          f"cand_argmax={cand_cell['argmax']['wr_pct']}% "
          f"cand_ref={cand_cell['bridge_live_ref']['wr_pct']}% "
          f"cand_swing={cand_swing_pp}pp "
          f"base_argmax={base_cell['argmax']['wr_pct']}% "
          f"base_ref={base_cell['bridge_live_ref']['wr_pct']}% "
          f"base_swing={base_swing_pp}pp -> h2_mirror.json", flush=True)
    return 0


# --------------------------------------------------------------------------
# Optional arm: lockstep-argmax on the SAME 120 specs (harness 2x2)
# --------------------------------------------------------------------------

def _lockstep_specs(arm: str, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    import hog26.train_ot_targeted as t22
    from hog26.fl_tournament import state_to_frame  # noqa: F401
    from hog26.league4_sim import DEFAULT_CLIENT, HOG26_HERO_IG

    out: list[dict[str, Any]] = []
    for li, cs in enumerate(specs):
        boss = t22.DECK_POOL[str(cs["deck"])]
        seat = int(cs["seat"])
        opp_seat = 1 - seat
        b_d = HOG26_HERO_IG if seat == 0 else boss
        r_d = boss if seat == 0 else HOG26_HERO_IG

        def _f(dms: int, _b=b_d, _r=r_d, _os=opp_seat) -> Any:
            return t22._make_env(_b, _r, _os, DEFAULT_CLIENT, dms, 0.0,
                                 telemetry=None, tkey=0)

        out.append({
            "arm": arm,
            "policy_key": "v80", "opp_kind": f"v80:{cs['deck']}",
            "dname": str(cs["deck"]),
            "deck_pair": [list(b_d.cards), list(r_d.cards)],
            "seat": seat, "decision_ms": 500,
            "seed": int(cs["seed"]),
            "opp_style": str(cs["opp_style"]), "deck": str(cs["deck"]),
            "env_factory": _f,
        })
    return out


def _load_policy_model(ckpt: Path, device: str) -> Any:
    import torch
    import hog26.finetune_everlight as fe

    tpl = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    sd = tpl["model_state_dict"] if isinstance(tpl, dict) and "model_state_dict" in tpl else tpl
    model = fe.load_model(device, sd)
    model.eval()
    return model


def _load_v80_model(device: str) -> Any:
    import torch
    import hog26.finetune_everlight as fe
    from hog26.eval_league4 import V80_CKPT

    d = torch.load(str(V80_CKPT), map_location="cpu", weights_only=False)
    m = fe.load_model(device, d["model_state_dict"] if "model_state_dict" in d else d)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _lockstep_batch(model: Any, opp_models: dict[str, Any],
                    specs: list[dict[str, Any]], device: str) -> list[dict[str, Any]]:
    import hog26.finetune_everlight as fe

    lanes = fe._lockstep_games(
        model, agent_mode="greedy", agent_gate_bias=0.5, opp_gate_bias=0.5,
        capture=False, opp_models=opp_models, specs=specs, device=device,
        decision_ms=500, max_sim_seconds=315.0, anchor_model=None,
        anchor_shared=False, cache_encoded=False, trunk_dtype=None,
    )
    out: list[dict[str, Any]] = []
    for spec, lane in zip(specs, lanes):
        won_raw = int(lane.get("won", 0) if lane.get("won") is not None else 0)
        out.append({
            "arm": str(spec["arm"]), "mode": "lockstep_argmax",
            "seed": int(spec["seed"]), "seat": int(spec["seat"]),
            "opp_style": str(spec["opp_style"]), "deck": str(spec["deck"]),
            "win": 1 if won_raw == 1 else 0,
            "won_raw": won_raw,
            "truncated": bool(won_raw == -1),
            "crowns": list(lane.get("crowns") or [0, 0]),
            "steps": int(lane.get("steps", 0)),
            "plays_total": int(sum((lane.get("plays") or Counter()).values())),
            "opp_plays_total": int(sum((lane.get("oplays") or Counter()).values())),
        })
    return out


def run_lockstep(args: argparse.Namespace) -> int:
    import torch

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows_path = OUT_DIR / "lockstep_rows.jsonl"
    errors_path = OUT_DIR / "lockstep_errors.jsonl"
    specs = ordered_specs()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    stop_epoch = int(args.stop_launch_epoch) if args.stop_launch_epoch else STOP_LAUNCH_EPOCH
    rows_done = _load_jsonl(rows_path)
    done = {_row_arm_key(r) for r in rows_done}
    print(f"[lockstep] device={device} specs={len(specs)} done_rows={len(rows_done)} "
          f"stop_launch_in={max(0, stop_epoch - int(time.time()))}s", flush=True)
    opp_models = {"v80": _load_v80_model(device)}
    t0 = time.monotonic()
    ran = 0
    B = int(args.lockstep_batch)
    for arm, ckpt in (("base_r3", BASE_CKPT), ("candidate", CAND_CKPT)):
        todo = [s for s in specs
                if (arm, int(s["seed"]), int(s["seat"]), str(s["opp_style"]), str(s["deck"]))
                not in done]
        if not todo:
            continue
        model = _load_policy_model(ckpt, device)
        for start in range(0, len(todo), B):
            if time.time() >= stop_epoch:
                print(f"[lockstep] stop-launch deadline reached at {arm} "
                      f"{len(todo) - start} specs left; stopping", flush=True)
                (OUT_DIR / "harness_2x2.json").write_text(
                    json.dumps(_summarize_lockstep(partial_reason="stop_launch_deadline"),
                               indent=2) + "\n", encoding="utf-8")
                return 0
            chunk = todo[start:start + B]
            ls_specs = _lockstep_specs(arm, chunk)
            tb = time.monotonic()
            try:
                out_rows = _lockstep_batch(model, opp_models, ls_specs, device)
            except Exception as exc:
                _append_jsonl(errors_path, {
                    "arm": arm, "seeds": [int(c["seed"]) for c in chunk],
                    "error": f"{type(exc).__name__}: {exc}",
                    "trace": traceback.format_exc()[-1500:]})
                print(f"[lockstep] batch error: {exc}", flush=True)
                continue
            for r in out_rows:
                _append_jsonl(rows_path, r)
                ran += 1
            dt = time.monotonic() - tb
            done_arm = sum(1 for s in todo[:start + len(chunk)])
            print(f"  [lockstep-{arm}] {start + len(chunk)}/{len(todo)} batch={len(chunk)} "
                  f"{dt:.0f}s ({(time.monotonic() - t0):.0f}s total)", flush=True)
        del model
        if device == "mps":
            try:
                torch.mps.empty_cache()
            except Exception:
                pass
    out = _summarize_lockstep(partial_reason="")
    (OUT_DIR / "harness_2x2.json").write_text(json.dumps(out, indent=2) + "\n",
                                              encoding="utf-8")
    print(f"[lockstep] done rows_new={ran} -> harness_2x2.json", flush=True)
    return 0


def _summarize_lockstep(partial_reason: str = "") -> dict[str, Any]:
    rows = _load_jsonl(OUT_DIR / "lockstep_rows.jsonl")
    specs = ordered_specs()
    spec_keys = _spec_keys(specs)
    by_arm = {a: [r for r in rows if str(r["arm"]) == a and _key(r) in spec_keys]
              for a in ("base_r3", "candidate")}
    paired = _paired_stats(by_arm["base_r3"], by_arm["candidate"])
    # D0 training-eval compatibility: finetune_everlight._eval_suites counts
    # lane.get("won") truthily, so truncated lanes (won=-1) count as wins there.
    # Report BOTH strict (win==1, comparable to bridge gate) and D0-truthy.
    def _d0_rows(rs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for r in rs:
            won_raw = int(r.get("won_raw", 1 if int(r.get("win", 0)) == 1 else 0))
            out.append({**r, "win": 1 if won_raw in (1, -1) else 0})
        return out
    d0_base = _d0_rows(by_arm["base_r3"])
    d0_cand = _d0_rows(by_arm["candidate"])
    paired_d0 = _paired_stats(d0_base, d0_cand)
    trunc = {a: int(sum(1 for r in by_arm[a] if int(r.get("won_raw", 1)) == -1))
             for a in ("base_r3", "candidate")}
    partial = bool(paired["n_paired"] < EXPECTED_N)
    gap_path = HARNESS_GAP if HARNESS_GAP.is_file() else None
    gap = json.loads(gap_path.read_text(encoding="utf-8")) if gap_path else {}
    d0 = (gap.get("lockstep_training_eval") or {}).get("disaster", {})
    bridge_ref = {
        "label": "bridge_live same-120-specs subset (gate rows / D1 arm1; "
                 "50k seeds drill/lava/siege/gy 30/style)",
        "delta_pp": -5.0,
        "base_wr_pct": 49.2, "cand_wr_pct": 44.2,
        "base_wins": 59, "cand_wins": 53, "n": 120,
    }
    gate_full_disaster = {
        "label": "bridge_live full gate disaster cell (all 148 disaster specs in "
                 "gate seeds 50000+, includes other disaster styles)",
        "delta_pp": -8.78,
        "base_wr_pct": 52.0, "cand_wr_pct": 43.2,
        "base_wins": 77, "cand_wins": 64, "n": 148,
    }
    ls_delta = paired["delta_pp"]
    out = {
        "task": "Task-22 final probe optional arm: lockstep-argmax on SAME gate disaster seeds",
        "timestamp_utc": _now_iso(),
        "partial": partial,
        "partial_reason": partial_reason or ("n_paired < 120" if partial else ""),
        "design": "finetune_everlight._lockstep_games agent_mode='greedy' agent_gate_bias=0.5 "
                  "opp_gate_bias=0.5, base+candidate, exact same 120 disaster specs as "
                  "primary/bridge eval; default lockstep-argmax decode, no protected edits",
        "lockstep_argmax_same_seeds": {
            "base_r3": _wr(by_arm["base_r3"]),
            "candidate": _wr(by_arm["candidate"]),
            "paired": paired,
            "strict_convention": "win==1 only (game_over + winner==seat); same as bridge gate rows",
            "d0_truthy_convention": {
                "base_r3": _wr(d0_base), "candidate": _wr(d0_cand),
                "paired": paired_d0,
                "note": "replicates finetune_everlight._eval_suites counting "
                        "lane.get('won') truthily (truncated won=-1 counted as a win); "
                        "use this for apples-to-apples with D0 +23.1pp",
            },
            "truncated_games": trunc,
            "truncated_note": "truncated = max_sim_seconds/time limit reached with won=-1 "
                              "(counted as loss under strict, win under D0-truthy)",
        },
        "bridge_argmax_same_seeds": {
            "base_r3_wr_pct": None, "candidate_wr_pct": None, "paired_delta_pp": None,
            "source": "h2_mirror.json (pre-registered primary arm; filled by --report)",
        },
        "bridge_live_same_specs_ref": bridge_ref,
        "bridge_live_gate_full_disaster_ref": gate_full_disaster,
        "d0_lockstep_training_eval_fresh_seeds": {
            "seed_family": "880000+ (different from gate 50000+)",
            "base_wr_pct": d0.get("base_wr_pct"), "cand_wr_pct": d0.get("cand_wr_pct"),
            "delta_pp": d0.get("delta_pp"),
        },
        "deconfounding": {
            "harness_gap_pp_fresh_seed_D0_cross_seed_cross_subset": gap.get(
                "gap_summary", {}).get("disaster", {}).get("harness_gap_pp"),
            "d0_note": "D0 disaster cell used training-eval seeds 880000+ and a broader disaster "
                       "deck suite (incl. Sparky/BridgeSpam); gate seeds 50000+ and only "
                       "drill/lava/siege/graveyard -> cross-seed AND cross-subset comparison",
            "same_seed_lockstep_minus_bridge_live_same120_delta_pp": (
                round(ls_delta - float(bridge_ref["delta_pp"]), 2)
                if paired["n_paired"] else None),
            "same_seed_lockstep_minus_bridge_argmax_delta_pp": None,
            "lockstep_same_seed_minus_d0_delta_pp": (
                round(ls_delta - float(d0.get("delta_pp", 0.0)), 2)
                if paired["n_paired"] and d0.get("delta_pp") is not None else None),
            "interpretation_rule": "Clean harness comparison = lockstep-same-seed vs "
                                   "bridge-argmax on IDENTICAL 120 specs (same seeds/opponent "
                                   "checkpoint/decks; only harness + opponent/agent wrapper "
                                   "differ). If lockstep-same-seed delta stays near D0's +23.1pp "
                                   "while bridge delta is ~-5pp -> harness effect, not seed-family. "
                                   "If lockstep-same-seed delta collapses toward bridge delta -> "
                                   "D0 gap was seed-family and/or deck-subset artifact. The "
                                   "lockstep-same-seed vs D0 difference additionally confounds "
                                   "seed family with deck-subset (D0 included Sparky/BridgeSpam).",
        },
        "note": "informational only; binding H2 verdict is from h2_mirror.json",
    }
    # fill bridge_argmax from h2_mirror if present
    h2_path = OUT_DIR / "h2_mirror.json"
    if h2_path.is_file():
        h2 = json.loads(h2_path.read_text(encoding="utf-8"))
        cvb = h2.get("candidate_vs_base_argmax_paired") or {}
        out["bridge_argmax_same_seeds"] = {
            "base_r3_wr_pct": (h2.get("base") or {}).get("argmax", {}).get("wr_pct"),
            "candidate_wr_pct": (h2.get("candidate") or {}).get("argmax", {}).get("wr_pct"),
            "paired_delta_pp": cvb.get("delta_pp"),
            "n_paired": cvb.get("n_paired"),
            "ci90": cvb.get("ci90"),
            "source": "h2_mirror.json",
        }
        if paired["n_paired"] and cvb.get("delta_pp") is not None:
            out["deconfounding"]["same_seed_lockstep_minus_bridge_argmax_delta_pp"] = round(
                ls_delta - float(cvb["delta_pp"]), 2)
    out["deconfounding"]["lockstep_vs_bridge_harness_only_same_seeds"] = out[
        "deconfounding"].get("same_seed_lockstep_minus_bridge_argmax_delta_pp")
    return out


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def run_report(_args: argparse.Namespace) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg_p = OUT_DIR / "final_probe_config.json"
    h2_p = OUT_DIR / "h2_mirror.json"
    rc_p = OUT_DIR / "replay_check.json"
    x2_p = OUT_DIR / "harness_2x2.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
    h2 = json.loads(h2_p.read_text(encoding="utf-8")) if h2_p.is_file() else {}
    rc = json.loads(rc_p.read_text(encoding="utf-8")) if rc_p.is_file() else {}
    x2 = json.loads(x2_p.read_text(encoding="utf-8")) if x2_p.is_file() else None

    now = int(time.time())
    elapsed_min = round((now - SESSION_START_EPOCH) / 60.0, 1)
    status_now = _git_status_lines()
    baseline = cfg.get("git", {}).get("status_porcelain_baseline", [])
    # Robust to the first line's lost leading space from _git(...).strip():
    # XY occupy the first two columns, path starts at index 2 (strip removes
    # the separator space).
    def _mod_paths(lines: list[str]) -> list[str]:
        return [l[2:].strip() for l in lines if l[:2].strip() == "M"]
    mod_now = _mod_paths(status_now)
    mod_base = _mod_paths(baseline)
    gate_sha_now = _sha256(GATE_JSON) if GATE_JSON.is_file() else ""
    gate_sha_cfg = cfg.get("gate_json", {}).get("sha256", "")

    L: list[str] = []
    L.append("# Task-22 Final Probe (H2 mirror) — Report\n")
    L.append(f"Generated {_now_iso()} · inference-only · no training · no live games · "
             f"no promotion · gate.json untouched.\n")
    L.append("## 1. Pre-registration & capability\n")
    if cfg:
        L.append(f"- Pre-registered: `{cfg.get('pre_registered_utc')}` (before any primary game).")
        L.append(f"- Base: `{BASE_CKPT}` sha256 `{cfg.get('checkpoints', {}).get('base_sha256', '')[:16]}`")
        L.append(f"- Candidate: `{CAND_CKPT}` sha256 `{cfg.get('checkpoints', {}).get('candidate_sha256', '')[:16]}`")
        L.append(f"- Seeds: exact D1 arm-1 disaster specs (gate seeds 50000+, 30/style sorted by seed; "
                 f"drill/lava/siege/graveyard; n=120 paired).")
        L.append("- Forced opponent argmax: explicit `FirstLightBridge(..., sample=False)` in new "
                 "`hog26/task22_final_probe.py` → `fl_debug_server` `decode_plan(gate_bias, False)` "
                 "= `biased_argmax`; no protected edits. Agent unchanged: SyncedFirstLightBridge, "
                 "gate_bias 0.5, anti-leak 40, bridge-defense 0, hero off, commit-sync ON.")
    if rc:
        L.append(f"- Replay/capability check: opponent argmax runtime verified = "
                 f"**{rc.get('opponent_argmax_runtime_verified')}**; gate-row deterministic replay "
                 f"all-match = **{rc.get('gate_rows_replay_all_deterministic_fields_match')}** "
                 f"(n={rc.get('n_games')}).")
    L.append("")

    L.append("## 2. H2 mirror — bridge-argmax vs bridge-live (D1 arm 1)\n")
    if h2:
        c = h2["candidate"]
        b = h2["base"]
        L.append(f"Partial: **{h2.get('partial')}** {h2.get('partial_note', '')}")
        L.append(f"Opponent argmax runtime verified: **{h2.get('opponent_argmax_runtime_verified')}** "
                 f"(probe totals {h2.get('opponent_probe_totals')})")
        L.append("")
        L.append("| Pool | Candidate argmax | Candidate bridge-live (D1 arm1) | Δ paired [CI90] | "
                 "Base argmax | Base bridge-live | Base Δ paired [CI90] |")
        L.append("|---|---|---|---|---|---|---|")
        for label, key in (("Disaster pooled", None), ("Lava", "lava"),
                           ("Drill", "drill"), ("Siege", "siege"), ("Graveyard", "graveyard")):
            if key is None:
                ca, cr = c["argmax"], c["bridge_live_ref"]
                cd = c["swing_vs_bridge_live_paired"]
                ba, br = b["argmax"], b["bridge_live_ref"]
                bd = b["swing_vs_bridge_live_paired"]
            else:
                ca = c["by_style"][key]["argmax"]
                cr = c["by_style"][key]["bridge_live_ref"]
                cd = c["by_style"][key]["swing_paired"]
                ba = b["by_style"][key]["argmax"]
                br = b["by_style"][key]["bridge_live_ref"]
                bd = b["by_style"][key]["swing_paired"]
            def _fmt_cell(x):
                return f"{x['wins']}/{x['n']} ({x['wr_pct']}%)" if x else "n/a"
            def _fmt_d(d):
                return f"{d['delta_pp']:+.2f}pp [{d['ci90'][0]:+.2f}, {d['ci90'][1]:+.2f}]" if d else "—"
            L.append(f"| {label} | {_fmt_cell(ca)} | {_fmt_cell(cr)} | {_fmt_d(cd)} | "
                     f"{_fmt_cell(ba)} | {_fmt_cell(br)} | {_fmt_d(bd)} |")
        sw = h2["swings"]
        L.append("")
        L.append(f"- **Candidate swing** = {sw['candidate_swing_pp']:+.2f}pp "
                 f"(CI90 {sw['candidate_swing_ci90']}); **Base swing** = {sw['base_swing_pp']:+.2f}pp "
                 f"(CI90 {sw['base_swing_ci90']}).")
        L.append(f"- Lava swings: candidate {sw['candidate_lava_swing_pp']:+.2f}pp, base "
                 f"{sw['base_lava_swing_pp']:+.2f}pp (reported separately; not gated alone).")
        cvb = h2.get("candidate_vs_base_argmax_paired", {})
        cvr = h2.get("candidate_vs_base_bridge_live_ref_paired", {})
        L.append(f"- Candidate vs base paired under bridge-argmax: {cvb.get('delta_pp'):+.2f}pp "
                 f"CI90 {cvb.get('ci90')} (n={cvb.get('n_paired')}); under bridge-live ref: "
                 f"{cvr.get('delta_pp'):+.2f}pp CI90 {cvr.get('ci90')}.")
        gi = h2.get("gate_row_identity", {})
        L.append(f"- Deterministic identity vs gate rows (same config): candidate "
                 f"{gi.get('candidate')}, base {gi.get('base_r3')}.")
        L.append(f"- Agent bridge stats totals: {h2.get('agent_bridge_stats_totals')}")
        L.append(f"- Opponent bridge stats totals: {h2.get('opponent_bridge_stats_totals')}")
        L.append(f"- **Pre-registered H2 verdict: `{h2.get('verdict')}`** — {h2.get('verdict_note')}")
    else:
        L.append("_h2_mirror.json missing (primary arm not summarized)._")
    L.append("")

    if x2:
        L.append("## 3. Optional arm — harness 2×2 (same-seed lockstep-argmax)\n")
        ls = x2.get("lockstep_argmax_same_seeds", {})
        br = x2.get("bridge_argmax_same_seeds", {})
        bl = x2.get("bridge_live_same_specs_ref", {})
        d0 = x2.get("d0_lockstep_training_eval_fresh_seeds", {})
        L.append(f"Partial: **{x2.get('partial')}** {x2.get('partial_reason', '')}")
        L.append("| Arm | Seeds | Base WR | Cand WR | Cand−Base Δ [CI90] |")
        L.append("|---|---|---|---|---|")
        lp = ls.get("paired", {})
        d0c = ls.get("d0_truthy_convention", {})
        L.append(f"| lockstep-argmax (strict win==1) | same gate 50000+ (n={lp.get('n_paired')}) | "
                 f"{ls.get('base_r3', {}).get('wr_pct')}% | {ls.get('candidate', {}).get('wr_pct')}% | "
                 f"{lp.get('delta_pp')}pp {lp.get('ci90')} |")
        L.append(f"| lockstep-argmax (D0 truthy: won=-1 counted win; trunc base/cand={ls.get('truncated_games')}) | same gate 50000+ | "
                 f"{d0c.get('base_r3', {}).get('wr_pct')}% | {d0c.get('candidate', {}).get('wr_pct')}% | "
                 f"{d0c.get('paired', {}).get('delta_pp')}pp {d0c.get('paired', {}).get('ci90')} |")
        L.append(f"| bridge-argmax (primary) | same gate 50000+ (n={br.get('n_paired')}) | "
                 f"{br.get('base_r3_wr_pct')}% | {br.get('candidate_wr_pct')}% | "
                 f"{br.get('paired_delta_pp')}pp {br.get('ci90')} |")
        L.append(f"| bridge-live (D1/gate subset) | same gate 50000+ (n=120) | {bl.get('base_wr_pct')}% | "
                 f"{bl.get('cand_wr_pct')}% | {bl.get('delta_pp')}pp |")
        gf = x2.get("bridge_live_gate_full_disaster_ref", {})
        L.append(f"| bridge-live full gate disaster | gate 50000+ broader disaster (n={gf.get('n')}) | "
                 f"{gf.get('base_wr_pct')}% | {gf.get('cand_wr_pct')}% | {gf.get('delta_pp')}pp |")
        L.append(f"| lockstep training-eval (D0) | fresh 880000+, broader disaster | {d0.get('base_wr_pct')}% | "
                 f"{d0.get('cand_wr_pct')}% | {d0.get('delta_pp')}pp |")
        dc = x2.get("deconfounding", {})
        L.append("")
        L.append(f"- Harness-only same-seed contrast: lockstep same-seed Δ − bridge-argmax Δ = "
                 f"{dc.get('same_seed_lockstep_minus_bridge_argmax_delta_pp')}pp.")
        L.append(f"- Lockstep same-seed Δ − D0 Δ = {dc.get('lockstep_same_seed_minus_d0_delta_pp')}pp "
                 f"(confounds seed family + deck-subset difference: D0 broader disaster suite).")
        L.append(f"- {dc.get('interpretation_rule')}.")
        L.append("- Informational only; binding H2 verdict is from h2_mirror.json.")
        L.append("")
    else:
        L.append("## 3. Optional arm — NOT RUN\n")
        L.append("Skipped per owner rule (only if ≥30 min remain after primary) and/or "
                 "75-min stop-launch cap. D0 harness gap remains seed-confounded; disclosed.")
        L.append("")

    L.append("## 4. Binding recommendation\n")
    verdict = h2.get("verdict", "UNKNOWN")
    if verdict == "H2_CONFIRMED":
        L.append("**TASK22B_BRIDGE_IN_LOOP (conditional on owner sign-off; do NOT launch training yet).**")
        L.append("")
        L.append("Task-22B spec (bridge-in-the-loop / real-decode rollouts):")
        L.append("- Fix the harness, not the curriculum: rollouts must use real bridge "
                 "decode / live-matched opponent behavior (bridge-in-the-loop or equivalent) "
                 "so training matches gate eval. If that requires protected edits → BLOCKER, stop.")
        L.append("- Keep Task-22 curriculum: OT sudden-death 40% / regulation-closing 15% / "
                 "general retention 35% / anchor 10%; weights Drill 3, Lava 3, GY 3 (audit CLEAN), "
                 "Siege 2.5, Sparky 2.5, BS 2.")
        L.append("- KL 0.03 (floor 0.02), lr heads 2.5e-5 / gate 6e-6, trunk frozen, 240-min cap, "
                 "resume checkpointing (jsonl, fingerprint-guarded).")
        L.append("- Address D3 signature: candidate Cannon over-placement (5.5/g vs 4.1/g) — "
                 "include building-usage telemetry and a usage floor in eligibility.")
        L.append("- New gate pre-registered before training: fresh seeds disjoint from training, "
                 "n=300 paired vs r3 on bridge live-matched, pooled Δ ≥ +5.0pp with CI90 lower > 0; "
                 "general retention floor −3.5pp; disaster cell floor −5.0pp; elixir avg ≥ 5.45, "
                 "under-3 ≤ 0.145; NaN 0; start failures 0. Fail → r3 remains default, no cherry-picking.")
        L.append("- Cost guard: rollout cost ≤ 2× current lockstep; if bridge-in-loop is slower, "
                 "reduce updates/lanes to stay inside 4h.")
    else:
        L.append("**STOP_TRAINING_FINAL.** H2 is refuted (or blocker): forcing the bridge opponent "
                 "to argmax does not recover candidate disaster WR. r3 stays the live default. "
                 "No third training attempt without a genuinely new hypothesis + owner approval.")
        L.append("")
        L.append("### Plateau summary & cheapest non-training options\n")
        L.append("The r3 fixed build is the settled live default (champion n=100 46.0%); Task-22 "
                 "OT-targeted training improved lockstep training-eval disaster WR (28.8→51.9%) "
                 "but failed the live-matched bridge gate (pooled −4.0pp, disaster −8.8pp, "
                 "Lava −21.6pp) with no best_blue promotion. Diagnosis cleared the agent wrappers "
                 "(H1 refuted), showed GY is clean, and supported a policy-level closing/OT "
                 "failure (H3: candidate reaches <1000 HP but converts less; Cannon spam 5.5/g "
                 "vs 4.1/g). This probe closes H2 by forcing the bridge opponent to argmax "
                 "(explicit sample=False, runtime-verified) on the exact D1 arm-1 specs. "
                 "Cheapest non-training options for owner consideration: (1) accept r3 as-is "
                 "and focus on live exploit/deck-specific mulligan/opening-line adjustments "
                 "outside training; (2) pure inference-time guardrails on r3 (e.g., building "
                 "usage cap / Cannon-spam guard) gated on fresh bridge seeds before any live "
                 "trial; (3) stricter pre-death conversion heuristic at enemy <1000 HP — all "
                 "inference-only, no training; any live trial needs explicit owner approval.")
    L.append("")

    L.append("## 5. Cap compliance\n")
    L.append(f"- Session start epoch {SESSION_START_EPOCH} (23:33:14 IST); stop-launch epoch "
             f"{STOP_LAUNCH_EPOCH} (00:48:14 IST); hard cap epoch {WALL_CAP_EPOCH} (01:03:14 IST).")
    L.append(f"- Report generated at epoch {now} ({_now_iso()}); elapsed {elapsed_min} min.")
    L.append(f"- Primary arm: n_rows={h2.get('n_rows_by_arm')} partial={h2.get('partial')}.")
    if x2:
        L.append(f"- Optional lockstep arm: partial={x2.get('partial')} "
                 f"({x2.get('partial_reason')}).")
    else:
        L.append("- Optional lockstep arm: NOT RUN (time).")
    L.append("- Disclosures: any partial n is reported honestly above; no training; no live "
             "games launched by this probe; no checkpoint promotion; gate.json untouched.")
    L.append("")

    L.append("## 6. Git proof\n")
    L.append(f"- HEAD at pre-registration: `{cfg.get('git', {}).get('head', '')}`")
    L.append(f"- Modified tracked files at baseline (expected 6 owner-modified): `{mod_base}`")
    L.append(f"- Modified tracked files now: `{mod_now}`")
    L.append(f"- Identical modified-tracked set: **{mod_base == mod_now}**")
    L.append(f"- gate.json sha256 unchanged: **{gate_sha_now == gate_sha_cfg}** "
             f"(`{gate_sha_now[:16]}`)")
    L.append("- New files allowed: `hog26/task22_final_probe.py`; "
             "`artifacts/Everlight_OT_task22_r1/diagnosis/final_probe/*`.")
    L.append("")
    (OUT_DIR / "FINAL_PROBE.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0



# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hog26.task22_final_probe")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--preregister", action="store_true")
    g.add_argument("--replay-check", action="store_true")
    g.add_argument("--primary", action="store_true")
    g.add_argument("--lockstep", action="store_true")
    g.add_argument("--report", action="store_true")
    g.add_argument("--summarize-primary", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stop-launch-epoch", type=int, default=0)
    ap.add_argument("--resume-replay", action="store_true")
    ap.add_argument("--lockstep-batch", type=int, default=12)
    args = ap.parse_args(argv)
    if args.preregister:
        return _preregister(args)
    if args.replay_check:
        return run_replay_check(args)
    if args.primary:
        return run_primary(args)
    if args.summarize_primary:
        return summarize_h2_mirror()
    if args.lockstep:
        return run_lockstep(args)
    if args.report:
        return run_report(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
