"""Phase 2 run3: self-gating warm-started run on the verified fast path.

Warm-starts actor+critic from run2's upd_075 checkpoint, keeps frozen v80 as
the KL anchor, and trains heads only (frozen trunk) with:
  fast path ON / bf16 OFF (trunk_dtype=None fp32, anchor_shared=True,
  use_cached_trunk=True, cache_encoded=True), ent=0, gamma=0.9997 with the
  per-episode gamma**(decision_ms/250) discount in ppo_update4, lam=0.98,
  raw mean-centered advantages, 2 PPO epochs/update, MPS.

Rollouts: 40 lanes in one wave per update (20 @500ms + 20 @250ms, balanced
by group/seat/cadence): 16 v80+Anti-Decks, 12 v80+general meta, 8 self-play
snapshot (seeded upd_075, then rolling healthy run3 checkpoints), 4
counter_snapshot (6 counter decks). 75 updates = 3000 games.

KL: start 0.012, adapt on max(g,c,t anchor KL) toward [0.015, 0.045]
(x1.35 cap 0.50 / /1.20 floor 0.002). Safety aborts: gKL>0.14 / cKL>0.12 /
tKL>0.14, 2 consecutive card-health failures (FB<1.2/Cannon<2.5/Hog<4.0),
any NaN, or trunk drift != 0.0.
LR: upd1-2 critic warmup only (actor lr 0, critic 5e-5); upd3-5 linear
1.5e-5->3.0e-5; upd6-75 cosine 3.0e-5->1.0e-5 (critic 5e-5 detached).

Auto-gate at update 8: 40g @10-tick vs frozen v80 + 20g Anti-Deck
(bias 1.5). PASS requires 0 NaNs/aborts + 0.0 trunk drift,
0.008<=maxKL<=0.060, card health FB>=1.8/Cannon>=3.5/Hog>=5.0,
>=47.5% vs v80, antideck_wr>=0.15. FAIL -> PHASE2_RUN3_REPORT.md + stop.
PASS -> run to 75 (checkpoints upd_010..070, upd_075; mid-evals 25/50/75;
best_10t by composite 0.6*vs_v80_wr+0.4*antideck_wr, >= wins ties),
then the final showdown on best_10t (+ upd_075 if different).

Artifacts: artifacts/Everlight_phase2_run3/ behind symlink
artifacts/phase2_run3 (play_live resolves the yes-delay tree).
run2 / v80 / bc_v3 / the live APK are read-only inputs.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import torch

import hog26.finetune_everlight as fe

ROOT = fe.ROOT
REAL_DIR = ROOT / "artifacts" / "Everlight_phase2_run3"
LINK_DIR = ROOT / "artifacts" / "phase2_run3"
REPORT_PATH = ROOT / "artifacts" / "PHASE2_RUN3_REPORT.md"
HISTORY_PATH = REAL_DIR / "history.json"
WARM_START = ROOT / "artifacts" / "phase2_run2" / "upd_075.pt"

ANTI_LADDER_NAMES = ("log_bait_rocket", "evo_mk_fc", "pekka_bridge",
                     "lava_loon", "mortar_bats", "beatdown")
META_NAMES_ORDER = tuple(fe.META_DECKS.keys())
MID_EVAL_UPDATES = (25, 50, 75)
SAVE_EVERY = 10
CADENCE_SEAT_COMBOS = ((0, 500), (0, 250), (1, 500), (1, 250))

# Groups: (label, count, policy_key into opp_models)
OPP_GROUPS = (
    ("anti_deck", 16, "v80"),
    ("meta", 12, "v80"),
    ("snapshot", 8, "snapshot"),
    ("counter_snapshot", 4, "snapshot"),
)
LANES_PER_UPDATE = sum(c for _l, c, _p in OPP_GROUPS)  # 40


def ensure_dirs() -> Path:
    REAL_DIR.mkdir(parents=True, exist_ok=True)
    if LINK_DIR.is_symlink():
        target = LINK_DIR.resolve()
        if target != REAL_DIR:
            raise RuntimeError(f"{LINK_DIR} symlinks to {target}, expected {REAL_DIR}")
    elif LINK_DIR.exists():
        raise RuntimeError(f"{LINK_DIR} exists and is not our symlink; refusing to clobber")
    else:
        LINK_DIR.symlink_to(REAL_DIR.name, target_is_directory=True)
    return LINK_DIR


def actor_lr_at(upd: int) -> float:
    """0 (upd1-2), linear 1.5e-5->3e-5 (upd3-5), cosine 3e-5->1e-5 (upd6-75)."""
    if upd <= 2:
        return 0.0
    if upd <= 5:
        return float(1.5e-5 + (3.0e-5 - 1.5e-5) * (upd - 3) / 2.0)
    prog = min(1.0, max(0.0, (upd - 6) / (75 - 6)))
    return float(1.0e-5 + 0.5 * (3.0e-5 - 1.0e-5) * (1.0 + math.cos(math.pi * prog)))


def adapt_kl(kl_coef: float, max_kl: float) -> float:
    if max_kl > 0.045:
        return min(0.50, kl_coef * 1.35)
    if max_kl < 0.015:
        return max(0.002, kl_coef / 1.20)
    return float(kl_coef)


def card_bad(fb: float, cn: float, hg: float) -> bool:
    return fb < 1.2 or cn < 2.5 or hg < 4.0


def eval_card_healthy(ev: dict) -> bool:
    pc = ev.get("per_card_per_game") or {}
    return (float(pc.get("Fireball", 0)) >= 1.8 and float(pc.get("Cannon", 0)) >= 3.5
            and float(pc.get("HogRider", 0)) >= 5.0)


def max_anchor_kl(met: dict) -> float:
    return max(float(met.get("anchor_gate_kl", 0) or 0),
               float(met.get("anchor_cand_kl", 0) or 0),
               float(met.get("anchor_target_kl", 0) or 0))


def build_specs(upd: int, decks: dict, meta_names: list[str],
                ladder: list[list[str]], ladder_names: list[str],
                anti_deck: list[str] | None = None) -> list[dict]:
    """40 specs: per group seat x cadence cycled over CADENCE_SEAT_COMBOS so
    every (group, seat, cadence) cell is balanced (16->4/cell, 12->3, 8->2,
    4->1); overall 20 seats-side per cadence and 20 lanes per cadence."""
    hog = list(fe.HOG_DECK_NAMES)
    specs: list[dict] = []
    overall = 0
    for label, count, policy_key in OPP_GROUPS:
        for i in range(count):
            seat, decision_ms = CADENCE_SEAT_COMBOS[i % len(CADENCE_SEAT_COMBOS)]
            if label == "anti_deck":
                k = ((upd - 1) * 16 + i) % len(ladder)
                opp_deck = list(ladder[k])
                dname = ladder_names[k]
            elif label == "meta":
                # +7/update rotates the offset (7 mod 8 = 7, coprime to 8) so a
                # given (seat, cadence) cell cycles decks across updates.
                dname = meta_names[((upd - 1) * 7 + i) % len(meta_names)]
                opp_deck = list(decks[dname])
            elif label == "snapshot":
                dname = "hog_mirror"
                opp_deck = list(decks["hog_mirror"])
            else:  # counter_snapshot: snapshot policy playing counter decks
                k = ((upd - 1) * 4 + i) % len(ladder)
                opp_deck = list(ladder[k])
                dname = ladder_names[k]
            pair = [list(hog), list(opp_deck)]
            if seat == 1:
                pair = pair[::-1]
            specs.append({"policy_key": policy_key, "deck_pair": pair, "seat": seat,
                          "decision_ms": int(decision_ms),
                          "seed": 700000 + upd * 10000 + overall * 977,
                          "opp_kind": label, "dname": dname})
            overall += 1
    assert len(specs) == LANES_PER_UPDATE == 40, len(specs)
    cad = Counter(s["decision_ms"] for s in specs)
    seats = Counter(s["seat"] for s in specs)
    assert cad[500] == 20 and cad[250] == 20, cad
    assert seats[0] == 20 and seats[1] == 20, seats
    for label, count, _pk in OPP_GROUPS:
        grp = [s for s in specs if s["opp_kind"] == label]
        assert len(grp) == count
        assert Counter(s["decision_ms"] for s in grp)[500] == count // 2
        assert Counter(s["seat"] for s in grp)[0] == count // 2
    return specs


def save_run3_checkpoint(path: Path, model, upd: int, template: dict,
                         opt_actor, opt_critic, kl_coef_used: float,
                         kl_coef_next: float, lr_actor_now: float,
                         trunk_counts: dict) -> Path:
    """Full v80-format checkpoint (play_live-loadable)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(template)
    payload["model_state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload["checkpoint_id"] = f"phase2_run3_upd{upd:03d}"
    payload["update_step"] = int(upd)
    extra = dict(template.get("extra") or {})
    extra.update({"phase2_run3_update": int(upd), "kl_coef_used": float(kl_coef_used),
                  "kl_coef_next": float(kl_coef_next), "lr_actor": float(lr_actor_now),
                  "trunk_param_counts": trunk_counts, "ent_coef": 0.0,
                  "gamma": 0.9997, "gae_lambda": 0.98, "normalize_adv": False,
                  "warm_start": str(WARM_START), "anchor": str(fe.V80_CKPT),
                  "trunk_dtype": None, "anchor_shared": True, "use_cached_trunk": True})
    payload["extra"] = extra
    payload["optimizer_state_dict"] = opt_actor.state_dict() if opt_actor is not None else None
    payload["run3_opt_actor_state_dict"] = (
        opt_actor.state_dict() if opt_actor is not None else None)
    payload["run3_opt_critic_state_dict"] = (
        opt_critic.state_dict() if opt_critic is not None else None)
    payload["kl_coef_next"] = float(kl_coef_next)
    torch.save(payload, path)
    return path


def load_candidate(path: Path, device: str):
    cand = fe.load_model(device, torch.load(path, map_location=device,
                                             weights_only=False)["model_state_dict"])
    cand.eval()
    return cand


def ckpt_update_of(path: Path) -> int | None:
    try:
        return int(path.stem.split("_")[1])
    except Exception:
        return None


def dump_history(state: dict) -> None:
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.write_text(json.dumps(state, indent=2) + "\n")


def write_report(*, state: dict, verdict: str, failure: str | None) -> Path:
    hist = state.get("history") or []
    total_nans = sum(int(h.get("nan_trips", 0)) for h in hist)
    peak_rss = max([float(h.get("rss_mb", 0)) for h in hist], default=0.0)
    max_trunk = max([float(h.get("trunk_param_max_diff_vs_v80", 0)) for h in hist], default=0.0)
    lines = [
        "# PHASE 2 RUN3 REPORT — self-gating run (warm upd_075 -> gate@8 -> 75)",
        "",
        f"Verdict: **{verdict}**" + (f" — {failure}" if failure else ""),
        f"Abort: `{state.get('abort')}` | updates done: {len(hist)} | "
        f"total NaNs: {total_nans} | peak RSS: {peak_rss:.0f} MB | max trunk drift: {max_trunk}",
        "",
        "Config: warm-start learner (actor+critic) `artifacts/phase2_run2/upd_075.pt`; "
        "KL anchor frozen v80 (`refs/FirstLight_CR_yes_delay/.../Everlight/"
        "v15-general-il100-kl5e-2-v80.pt`); frozen trunk 12,785,315 / heads "
        "4,007,306 trainable; fast path ON bf16 OFF (trunk_dtype=None fp32, "
        "anchor_shared=True, use_cached_trunk=True, cache_encoded=True); ent=0.0, "
        "gamma=0.9997 per-episode gamma**(decision_ms/250), lam=0.98, raw "
        "mean-centered advantages, 2 PPO epochs/update, MPS. Rollouts 40 lanes/"
        "update (20@500ms + 20@250ms; 16 v80 Anti-Decks, 12 v80 meta, 8 snapshot, "
        "4 counter_snapshot (6 counter decks); seat x cadence balanced per group). KL start 0.012 "
        "adaptive to [0.015,0.045] (x1.35 cap 0.50 / /1.20 floor 0.002); safety "
        "aborts gKL>0.14/cKL>0.12/tKL>0.14, 2x card-health (FB<1.2/Cannon<2.5/"
        "Hog<4.0), NaN, trunk drift != 0.0. LR: upd1-2 critic-only (actor 0, "
        "critic 5e-5), upd3-5 1.5e-5->3e-5, upd6-75 cosine 3e-5->1e-5.",
        f"Trunk census: {state.get('trunk_counts')}",
        "",
        "## Auto-gate at update 8 (40g vs v80 + 20g Anti-Deck, 10-tick, bias1.5)",
        "",
    ]
    gate = state.get("gate") or {}
    if gate:
        for k, v in (gate.get("checks") or {}).items():
            lines.append(f"- {'PASS' if v else 'FAIL'}: {k}")
        lines.append(f"- upd8 max anchor KL: {gate.get('upd8_max_kl')}")
        lines.append(f"- 40g vs frozen v80 @10-tick bias1.5: {fe._fmt_eval(gate.get('ship'))}")
        lines.append(f"- 20g Anti-Deck @10-tick bias1.5: {fe._fmt_eval(gate.get('anti'))}")
    else:
        lines.append("- not reached")
    lines += ["", "## Per-update table", "",
              "| upd | phase | gKL | cKL | tKL | contKL | sgKL | scKL | stKL | scontKL | kl_coef | lr_actor | "
              "gn_act | gn_crit | gn_lstm | nf_grad | fail_opt | rb | EV_ep | EV_pool | FB/g | Cannon/g | Hog/g | "
              "sim_s | bridge_s | fwd_s | heads_s | total_s | RSS MB | NaNs |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for h in hist:
        lines.append(
            f"| {h.get('update')} | {h.get('phase')} | {h.get('anchor_gate_kl')} | "
            f"{h.get('anchor_cand_kl')} | {h.get('anchor_target_kl')} | {h.get('anchor_continue_kl')} | "
            f"{h.get('step_gate_kl')} | {h.get('step_cand_kl')} | {h.get('step_target_kl')} | "
            f"{h.get('step_continue_kl')} | {h.get('kl_coef_used')} | {h.get('lr_actor')} | "
            f"{h.get('actor_grad_norm')} | {h.get('critic_grad_norm')} | {h.get('lstm_grad_norm')} | "
            f"{h.get('non_finite_grad_events')} | {h.get('failed_optimizer_steps')} | {h.get('rollback_events')} | "
            f"{h.get('explained_variance')} | {h.get('explained_variance_pooled')} | "
            f"{h.get('fb_per_game')} | {h.get('cannon_per_game')} | {h.get('hog_per_game')} | "
            f"{h.get('sim_step_s')} | {h.get('bridge_obs_s')} | {h.get('mps_fwd_s')} | "
            f"{h.get('ppo_heads_s')} | {h.get('total_seconds')} | {h.get('rss_mb')} | "
            f"{h.get('nan_trips')} |")
    lines += ["", "## Mid evals + gate-candidate best pool "
              "(composite=0.6*vs_v80_40g_wr+0.4*antideck_20g_wr, >= wins ties)", ""]
    for ev in state.get("mid_evals") or []:
        vs = ev.get("vs_v80") or {}
        an = ev.get("antideck") or {}
        lines.append(f"- upd{ev.get('update')} [{ev.get('source')}]: composite={ev.get('composite')} "
                     f"healthy={ev.get('healthy')} best={ev.get('is_best')} "
                     f"vs40={fe._fmt_eval(vs)} anti20={fe._fmt_eval(an)}")
    if state.get("best"):
        lines.append(f"- best_10t.pt <- {state.get('best')}")
    lines += ["", "## Final showdown", ""]
    finals = state.get("final_evals") or {}
    for name, evs in finals.items():
        lines.append(f"### {name}")
        for k, v in evs.items():
            if isinstance(v, dict) and "win_rate" in v:
                lines.append(f"- {k}: {fe._fmt_eval(v)}")
        lines.append("")
    plc = state.get("playlive_check")
    if plc:
        lines.append(f"- play_live --check (best_10t.pt): rc={plc.get('returncode')} "
                     f"tail={plc.get('tail')!r}")
    lines.append("")
    REPORT_PATH.write_text("\n".join(lines))
    return REPORT_PATH


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--max-steps", type=int, default=0,
                    help="explicit step cap (<=0 uses cadence-scaled limit from --max-sim-seconds)")
    ap.add_argument("--max-sim-seconds", type=float, default=fe.DEFAULT_MAX_SIM_SECONDS)
    ap.add_argument("--kl-coef", type=float, default=0.012)
    ap.add_argument("--lr-critic", type=float, default=5e-5)
    ap.add_argument("--total-updates", type=int, default=75)
    ap.add_argument("--gate-update", type=int, default=8)
    ap.add_argument("--warm-start", default=str(WARM_START))
    args = ap.parse_args()

    device = args.device
    total_updates = int(args.total_updates)
    gate_update = int(args.gate_update)
    warm_start = Path(args.warm_start)
    link = ensure_dirs()
    print(f"[run3] dir={link} real={REAL_DIR} device={device} chunk={args.chunk} "
          f"kl_coef_start={args.kl_coef} total_updates={total_updates} "
          f"gate_update={gate_update} warm_start={warm_start} anchor={fe.V80_CKPT} "
          f"fast_path trunk_dtype=None(fp32) anchor_shared=True use_cached_trunk=True "
          f"cache_encoded=True bf16=OFF ent=0 gamma=0.9997 lam=0.98 "
          f"normalize_adv=False lanes=40(20x500ms+20x250ms) trunk=frozen", flush=True)
    if not warm_start.exists():
        raise RuntimeError(f"warm-start checkpoint missing: {warm_start} (refusing to start)")

    torch.manual_seed(20261214)
    t_begin = time.perf_counter()
    warm_sd = torch.load(warm_start, map_location=device, weights_only=False)["model_state_dict"]
    model = fe.load_model(device, warm_sd)
    fe.attach_detached_value(model)
    model.train()
    anchor = fe.load_model(device)  # frozen v80 (fe.V80_CKPT)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)
    anchor_sd = {k: v.detach().cpu().clone() for k, v in anchor.state_dict().items()}
    trunk_counts = fe.freeze_trunk(model)
    actor_params = [p for n, p in model.named_parameters()
                    if fe.is_head_param(n) and not fe.is_value_param(n)]
    value_params = [p for n, p in model.named_parameters() if fe.is_value_param(n)]
    print(f"[run3] param census: {trunk_counts}", flush=True)
    if trunk_counts.get("frozen_trunk") != 12785315 or trunk_counts.get("trainable_heads") != 4007306:
        print(f"[run3] ABORT trunk census mismatch vs spec {trunk_counts}", flush=True)
        state0: dict = {"device": device, "chunk": int(args.chunk),
                        "kl_coef_start": float(args.kl_coef),
                        "total_updates": total_updates, "gate_update": gate_update,
                        "trunk_counts": trunk_counts, "history": [], "mid_evals": [],
                        "abort": "trunk_census_mismatch",
                        "warm_start": str(warm_start), "anchor": str(fe.V80_CKPT)}
        dump_history(state0)
        report = write_report(state=state0, verdict="STOP",
                               failure=f"trunk census mismatch: {trunk_counts}")
        print(f"[run3] wrote {report}", flush=True)
        return 1

    probe = fe.InProcessBridge(model, mode="argmax", device=device)
    decks = fe.covered_decks(probe, strict=True)
    probe.close()
    meta_names = [n for n in META_NAMES_ORDER if n in decks]
    ladder_names = [n for n in ANTI_LADDER_NAMES if n in decks]
    ladder = [decks[n] for n in ladder_names]
    if len(ladder) != len(ANTI_LADDER_NAMES):
        raise RuntimeError(f"Ladder decks missing: have {ladder_names}, expected {ANTI_LADDER_NAMES}")
    template = torch.load(fe.V80_CKPT, map_location="cpu", weights_only=False)

    state: dict = {
        "device": device, "chunk": int(args.chunk),
        "kl_coef_start": float(args.kl_coef), "total_updates": total_updates,
        "gate_update": gate_update, "trunk_counts": trunk_counts,
        "decks": sorted(decks), "history": [], "mid_evals": [],
        "abort": None, "warm_start": str(warm_start), "anchor": str(fe.V80_CKPT),
        "fast_path": {"trunk_dtype": None, "anchor_shared": True,
                      "use_cached_trunk": True, "cache_encoded": True, "bf16": False},
        "opp_groups": {l: c for l, c, _p in OPP_GROUPS},
    }
    dump_history(state)

    opt_critic = torch.optim.Adam(value_params, lr=args.lr_critic)
    opt_actor: torch.optim.Adam | None = None
    kl_coef = float(args.kl_coef)
    bad_streak = 0
    best_info = None
    best_score = -1.0
    abort = None
    gate_passed = False

    # Self-play snapshot pool: seeded with the run2 champion (upd_075).
    snap_model = fe.load_model(device, warm_sd)
    snap_model.eval()
    snap_current: Path = warm_start
    healthy_saved_updates: set[int] = set()

    def maybe_update_best(upd: int, vs_ev: dict, anti_ev: dict, ckpt: Path,
                          source: str) -> None:
        nonlocal best_score, best_info
        healthy = eval_card_healthy(vs_ev)
        composite = round(0.6 * float(vs_ev.get("win_rate", 0) or 0)
                          + 0.4 * float(anti_ev.get("win_rate", 0) or 0), 6)
        rec = {"update": upd, "source": source, "healthy": healthy, "is_best": False,
               "composite": composite, "vs_v80": vs_ev, "antideck": anti_ev,
               "win_rate": vs_ev.get("win_rate"), "games": vs_ev.get("games"),
               "per_card_per_game": vs_ev.get("per_card_per_game")}
        state["mid_evals"].append(rec)
        print(f"[run3] eval upd{upd} [{source}] composite={composite} "
              f"vs40={fe._fmt_eval(vs_ev)} anti20={fe._fmt_eval(anti_ev)} "
              f"healthy={healthy}", flush=True)
        if healthy and composite >= best_score and ckpt.exists():
            shutil.copyfile(ckpt, REAL_DIR / "best_10t.pt")
            best_score = composite
            best_info = {"update": upd, "source": source, "composite": composite,
                         "vs_v80_win_rate": vs_ev.get("win_rate"),
                         "antideck_win_rate": anti_ev.get("win_rate"), "healthy": healthy}
            rec["is_best"] = True
            state["best"] = best_info
            print(f"[run3] best_10t.pt <- upd{upd} [{source}] (composite={composite})", flush=True)

    for upd in range(1, total_updates + 1):
        warmup = upd <= 2
        if warmup:
            lr_actor_now = 0.0
            for p in actor_params:
                p.requires_grad_(False)
        else:
            for p in actor_params:
                p.requires_grad_(True)
            lr_actor_now = actor_lr_at(upd)
            if opt_actor is None:
                opt_actor = torch.optim.Adam(actor_params, lr=lr_actor_now)
            for g in opt_actor.param_groups:
                g["lr"] = lr_actor_now

        # Self-play snapshot: latest healthy saved run3 ckpt (else upd_075 seed).
        if healthy_saved_updates:
            cands = [p for p in sorted(REAL_DIR.glob("upd_*.pt"))
                     if ckpt_update_of(p) in healthy_saved_updates]
            if cands and cands[-1] != snap_current:
                sd = torch.load(cands[-1], map_location=device,
                                weights_only=False)["model_state_dict"]
                snap_model.load_state_dict(sd, strict=True)
                snap_model.eval()
                snap_current = cands[-1]
                print(f"[run3] snapshot pool <- {snap_current.name} "
                      f"(seed was {warm_start.name})", flush=True)

        specs = build_specs(upd, decks, meta_names, ladder, ladder_names)
        profile: dict[str, float] = {}
        print(f"[run3] upd{upd} START phase={'critic_warmup' if warmup else 'full_ppo'} "
              f"lanes=40 cadence=20x500ms+20x250ms trunk_dtype=None anchor_shared=True "
              f"use_cached_trunk=True cache_encoded=True kl={kl_coef:.6f} "
              f"lr_actor={lr_actor_now:.3e} lr_critic={args.lr_critic:.1e} "
              f"snapshot={snap_current.name}", flush=True)

        t_upd = time.perf_counter()
        _max_steps = int(args.max_steps) if int(args.max_steps) > 0 else None
        lanes = fe._lockstep_games(model, agent_mode="sample", agent_gate_bias=1.5,
                                   capture=True,
                                   opp_models={"v80": anchor, "snapshot": snap_model},
                                   specs=specs, device=device, decision_ms=250,
                                   max_steps=_max_steps,
                                   max_sim_seconds=float(args.max_sim_seconds),
                                   anchor_model=anchor, anchor_shared=True,
                                   cache_encoded=True, profile=profile,
                                   trunk_dtype=None)
        rollout_s = time.perf_counter() - t_upd
        episodes = fe.episodes_from_lanes(lanes)
        rates: Counter = Counter()
        for l in lanes:
            rates.update(l["plays"])
        n_eps = max(1, len(episodes))
        t_opt = time.perf_counter()
        anchor_cache = fe._anchor_cache_from_captures(episodes)
        anchor_source = "folded_anchor_shared"
        if anchor_cache is None:
            print("[run3] WARNING anchor_shared captures incomplete; "
                  "falling back to replay_anchor_cache5", flush=True)
            anchor_cache = fe.replay_anchor_cache5(anchor, episodes, device, args.chunk)
            anchor_source = "replay_fallback"
        anchor_s = time.perf_counter() - t_opt
        met = fe.ppo_update4(
            model, episodes, opt_actor if opt_actor is not None else opt_critic, opt_critic,
            anchor_cache, device=device, warmup=warmup, actor_params=actor_params,
            value_params=value_params, chunk=args.chunk, kl_coef=kl_coef,
            ent_coef=0.0, gamma=0.9997, lam=0.98, normalize_adv=False, max_epochs=2,
            anchor_gate_abort=0.14, anchor_cand_abort=0.12, anchor_target_abort=0.14,
            use_cached_trunk=True, profile_out=profile, trunk_dtype=None)
        update_s = time.perf_counter() - t_opt
        msd = model.state_dict()
        actor_drift = 0.0
        for n, p in model.named_parameters():
            if fe.is_head_param(n) and not fe.is_value_param(n):
                actor_drift = max(actor_drift, float(
                    (msd[n].detach().cpu().float() - anchor_sd[n].float()).abs().max()))
        t_drift = fe.trunk_drift_vs(model, anchor_sd)
        max_kl = max_anchor_kl(met)
        kl_next = adapt_kl(kl_coef, max_kl) if not warmup else kl_coef
        met.update({
            "phase": "critic_warmup" if warmup else "full_ppo",
            "kl_coef_used": kl_coef, "kl_coef_next": kl_next, "max_anchor_kl": round(max_kl, 6),
            "lr_actor": lr_actor_now, "lr_critic": float(args.lr_critic),
            "rollout_seconds": round(rollout_s, 1),
            "anchor_replay_seconds": round(anchor_s, 1),
            "anchor_source": anchor_source,
            "update_seconds": round(update_s, 1),
            "total_seconds": round(rollout_s + update_s, 1),
            "sim_step_s": round(float(profile.get("sim_step_s", 0.0)), 1),
            "bridge_obs_s": round(float(profile.get("bridge_obs_s", 0.0)), 1),
            "mps_fwd_s": round(float(profile.get("mps_fwd_s", 0.0)), 1),
            "ppo_heads_s": round(float(profile.get("ppo_heads_s", 0.0)), 1),
            "games": n_eps,
            "decision_ms_counts": dict(Counter(e["decision_ms"] for e in episodes)),
            "opp_mix_counts": dict(Counter(e["opp_kind"] for e in episodes)),
            "fb_per_game": round(rates.get("Fireball", 0) / n_eps, 2),
            "cannon_per_game": round(rates.get("Cannon", 0) / n_eps, 2),
            "hog_per_game": round(rates.get("HogRider", 0) / n_eps, 2),
            "actor_param_max_diff_vs_v80": actor_drift,
            "trunk_param_max_diff_vs_v80": t_drift,
            "rss_mb": round(fe.rss_mb(), 0),
            "nan_trips": int(met.get("nan_trips", 0)),
        })
        if device == "mps" and torch.backends.mps.is_available():
            try:
                met["mps_mb"] = round(torch.mps.current_allocated_memory() / 1e6, 0)
            except Exception:
                pass

        # Save BEFORE any eval that loads this checkpoint (run1 crash fix).
        save_this = (upd == gate_update or upd % SAVE_EVERY == 0
                     or upd == total_updates or upd in MID_EVAL_UPDATES)
        ckpt_path = REAL_DIR / f"upd_{upd:03d}.pt"
        if save_this:
            save_run3_checkpoint(ckpt_path, model, upd, template, opt_actor, opt_critic,
                                 kl_coef, kl_next, lr_actor_now, trunk_counts)
            if not card_bad(float(met["fb_per_game"]), float(met["cannon_per_game"]),
                            float(met["hog_per_game"])):
                healthy_saved_updates.add(upd)

        state["history"].append({"update": upd, **met})
        print(f"[run3] upd{upd} {met['phase']} rollout={rollout_s:.0f}s update={update_s:.0f}s "
              f"sim={met['sim_step_s']}s bridge={met['bridge_obs_s']}s fwd={met['mps_fwd_s']}s "
              f"heads={met['ppo_heads_s']}s anchor_g={met.get('anchor_gate_kl')} "
              f"anchor_c={met.get('anchor_cand_kl')} anchor_t={met.get('anchor_target_kl')} "
              f"anchor_cont={met.get('anchor_continue_kl')} "
              f"step_g={met.get('step_gate_kl')} step_c={met.get('step_cand_kl')} "
              f"step_t={met.get('step_target_kl')} step_cont={met.get('step_continue_kl')} "
              f"max_kl={max_kl:.6f} kl={kl_coef:.4f}->next={kl_next:.4f} "
              f"lr_actor={lr_actor_now:.2e} gn_act={met.get('actor_grad_norm')} "
              f"gn_crit={met.get('critic_grad_norm')} gn_lstm={met.get('lstm_grad_norm')} "
              f"nf_grad={met.get('non_finite_grad_events')} fail_opt={met.get('failed_optimizer_steps')} "
              f"rb={met.get('rollback_events')} EV_ep={met.get('explained_variance')} "
              f"EV_pool={met.get('explained_variance_pooled')} "
              f"epochs={met.get('epochs_taken')} actor_drift={actor_drift:.2e} "
              f"trunk_drift={t_drift:.2e} FB={met['fb_per_game']} "
              f"Cannon={met['cannon_per_game']} Hog={met['hog_per_game']} "
              f"RSS={met['rss_mb']}MB saved={save_this}", flush=True)
        kl_coef = kl_next

        # --- safety aborts (any phase) ---
        upd_abort = None
        total_nans = sum(int(h.get("nan_trips", 0)) for h in state["history"])
        gkl = float(met.get("anchor_gate_kl", 0) or 0)
        ckl = float(met.get("anchor_cand_kl", 0) or 0)
        tkl = float(met.get("anchor_target_kl", 0) or 0)
        if met.get("anchor_abort") or gkl > 0.14 or ckl > 0.12 or tkl > 0.14:
            upd_abort = (f"anchor safety abort at update {upd} "
                         f"(gKL={gkl} cKL={ckl} tKL={tkl}; limits 0.14/0.12/0.14)")
        elif int(met.get("nan_trips", 0)) > 0:
            upd_abort = f"NaN trips at update {upd}: {met.get('nan_trips')}"
        elif t_drift != 0.0:
            upd_abort = f"trunk drift nonzero at update {upd}: {t_drift}"
        else:
            fb = float(met["fb_per_game"]); cn = float(met["cannon_per_game"])
            hg = float(met["hog_per_game"])
            bad_streak = bad_streak + 1 if card_bad(fb, cn, hg) else 0
            state["card_bad_streak"] = bad_streak
            if bad_streak >= 2:
                upd_abort = (f"card-health abort at update {upd} (2 consecutive): "
                             f"FB={fb} Cannon={cn} Hog={hg} (limits 1.2/2.5/4.0)")
            print(f"[run3] upd{upd} health_bad_streak={bad_streak}", flush=True)
        dump_history(state)
        if upd_abort:
            abort = upd_abort
            print(f"[run3] ABORT {abort}", flush=True)
            break

        # --- auto-gate at gate_update (40g vs v80 + 20g Anti-Deck) ---
        if upd == gate_update:
            gate_ckpt = REAL_DIR / f"upd_{gate_update:03d}.pt"
            cand = load_candidate(gate_ckpt, device)
            ship = fe._batched_eval5(cand, anchor, 40, 500, device, seed0=777000)
            anti = fe._batched_eval5(cand, anchor, 20, 500, device,
                                     opp_decks=ladder, seed0=888000)
            del cand
            h8 = state["history"][-1]
            max8 = max_anchor_kl(h8)
            trunk_max = max(float(h.get("trunk_param_max_diff_vs_v80", 0))
                            for h in state["history"])
            checks = {
                f"0 NaNs, 0 aborts, 0.0 trunk drift (nans={total_nans}, "
                f"trunk_max={trunk_max})":
                    total_nans == 0 and abort is None and trunk_max == 0.0,
                f"0.008 <= max(anchor KL) <= 0.060 (got {max8:.6f})":
                    0.008 <= max8 <= 0.060,
                "card health FB>=1.8 Cannon>=3.5 Hog>=5.0 (vs-v80 eval)":
                    eval_card_healthy(ship),
                f">=47.5% (19+/40) vs v80 (got {ship.get('win_rate')} "
                f"[{ship.get('wins')}/40])":
                    float(ship.get("win_rate", 0)) >= 0.475,
                f"antideck_wr >= 0.15 (got {anti.get('win_rate')} "
                f"[{anti.get('wins')}/20])":
                    float(anti.get("win_rate", 0)) >= 0.15,
            }
            state["gate"] = {"checks": checks, "upd8_max_kl": max8, "ship": ship,
                             "anti": anti}
            maybe_update_best(upd, ship, anti, gate_ckpt, "gate")
            dump_history(state)
            print(f"[run3] GATE@{gate_update} checks={checks}", flush=True)
            failed = [k for k, v in checks.items() if not v]
            if failed:
                state["abort"] = f"gate8 FAIL: {failed}"
                dump_history(state)
                report = write_report(state=state, verdict="STOP",
                                      failure=f"update-{gate_update} gate failed: {failed}")
                print(f"[run3] GATE FAILED {failed} — STOPPED, wrote {report}", flush=True)
                return 1
            gate_passed = True
            print(f"[run3] GATE PASSED — continuing straight to update {total_updates}",
                  flush=True)

        # --- mid evals after gate (40g vs v80 + 20g Anti-Deck) ---
        if gate_passed and upd in MID_EVAL_UPDATES and upd != gate_update:
            ckpt = REAL_DIR / f"upd_{upd:03d}.pt"
            cand = load_candidate(ckpt, device)
            vs_ev = fe._batched_eval5(cand, anchor, 40, 500, device, seed0=777000)
            anti_ev = fe._batched_eval5(cand, anchor, 20, 500, device,
                                        opp_decks=ladder, seed0=888000)
            del cand
            maybe_update_best(upd, vs_ev, anti_ev, ckpt, "mid_eval")
            dump_history(state)

    state["abort"] = abort
    dump_history(state)
    if abort is not None:
        report = write_report(state=state, verdict="STOP", failure=abort)
        print(f"[run3] ABORTED — wrote {report}", flush=True)
        return 1
    if not gate_passed:
        report = write_report(state=state, verdict="STOP",
                              failure="training ended before gate passed")
        print(f"[run3] STOP (no gate pass) — wrote {report}", flush=True)
        return 1

    # ---- Final showdown on best_10t.pt (+ upd_075 if different) ----
    print("[run3] FINAL SHOWDOWN", flush=True)
    best_path = REAL_DIR / "best_10t.pt"
    final_ckpt = REAL_DIR / f"upd_{total_updates:03d}.pt"
    if not best_path.exists() and final_ckpt.exists():
        shutil.copyfile(final_ckpt, best_path)
        state["best_fallback"] = "no healthy best; copied upd_075 to best_10t.pt"
        print("[run3] WARNING no healthy best_10t; copied upd_075 fallback", flush=True)
    targets: list[tuple[str, Path]] = []
    if best_path.exists():
        targets.append(("best_10t", best_path))
    if final_ckpt.exists() and not (best_info and best_info.get("update") == total_updates):
        targets.append(("upd_final", final_ckpt))
    if not targets and final_ckpt.exists():
        targets.append(("upd_final", final_ckpt))

    run2_champion = load_candidate(warm_start, device)
    final_evals: dict[str, dict] = {}
    for name, path in targets:
        cand = load_candidate(path, device)
        evs = {
            "vs_v80_40g_10tick_b15": fe._batched_eval5(
                cand, anchor, 40, 500, device, seed0=777000),
            "vs_run2_upd075_40g_10tick_b15": fe._batched_eval5(
                cand, run2_champion, 40, 500, device, seed0=777000),
            "antideck_20g_10tick_b15": fe._batched_eval5(
                cand, anchor, 20, 500, device, opp_decks=ladder, seed0=888000),
            "vs_v80_20g_5tick_sampled_b0": fe.eval_games(
                cand, 20, 250, device, gate_bias=0.0, agent_mode="sample"),
        }
        del cand
        final_evals[str(path)] = evs
        print(f"[run3] final[{name}]: " +
              " | ".join(f"{k}={v.get('wins')}/{v.get('games')} wr={v.get('win_rate')}"
                         for k, v in evs.items()), flush=True)
        state["final_evals"] = final_evals
        dump_history(state)
    del run2_champion

    playlive_check = None
    if best_path.exists():
        rel = (ROOT / "artifacts" / "phase2_run3" / "best_10t.pt").relative_to(ROOT).as_posix()
        py = ROOT / ".venv" / "bin" / "python"
        exe = str(py) if py.exists() else sys.executable
        try:
            cp = subprocess.run(
                [exe, "-m", "hog26.play_live", "--bot",
                 f"firstlight:{rel}", "--fl-gate-bias", "1.5", "--check"],
                cwd=ROOT, capture_output=True, text=True, timeout=600)
            playlive_check = {"returncode": cp.returncode, "command_bot": f"firstlight:{rel}",
                              "tail": (cp.stdout + cp.stderr).strip().splitlines()[-5:]}
        except Exception as exc:  # noqa: BLE001
            playlive_check = {"returncode": -1, "tail": [repr(exc)]}
        state["playlive_check"] = playlive_check
        print(f"[run3] play_live --check: {playlive_check}", flush=True)

    state["final_evals"] = final_evals
    state["elapsed_seconds"] = round(time.perf_counter() - t_begin, 1)
    dump_history(state)
    report = write_report(state=state, verdict="COMPLETE (gate passed, ran to update "
                                                f"{total_updates})", failure=None)
    print(f"[run3] DONE elapsed={state['elapsed_seconds']}s wrote {report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
