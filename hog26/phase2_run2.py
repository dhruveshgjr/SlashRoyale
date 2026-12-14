"""Phase 2 run2: self-gating launch on top of the proven smoke5 machinery.

Sequence (all in-process, MPS, head-only training, trunk frozen):
  1. Frozen-v80 baseline on the 20-game Anti-Deck suite (logged first).
  2. Preflight KL proof (smoke5), then updates 1-6: 2 critic warmups (10g)
     + 4 full PPO updates (20g), ent=0, gamma=0.9997, lam=0.98, raw
     mean-centered advantages, 2 epochs, analytic KL anchor alive on
     gate/candidate/target/continue. kl_coef starts 0.04 and adapts after
     each full update toward max(anchor_gkl, anchor_ckl, anchor_tkl) in
     [0.005, 0.025] (x1.35 cap 0.50 / /1.25 floor 0.005). Head LR warms
     1e-5 -> 2e-5 over updates 3-5, then cosine 2e-5 -> 6e-6 over 6-75.
  3. Automatic GO/STOP gate at update 6 (NaNs/aborts, real movement,
     card health, >=45% vs v80 AND anti-deck within 0.10 of baseline).
     FAIL -> artifacts/PHASE2_RUN2_REPORT.md and stop. PASS -> continue
     straight to update 75 (checkpoints every 10 updates + 6 + 75,
     fast 20g evals at 25/50/75, best healthy -> best_10t.pt).
  4. Final showdown on best_10t.pt (+ upd_075.pt if different): 40g vs
     v80 @10-tick bias1.5, 20g Anti-Deck @10-tick bias1.5, 20g @5-tick
     sampled bias0.0, play_live --check on best_10t.pt.

Artifacts live in artifacts/Everlight_phase2_run2/ behind the symlink
artifacts/phase2_run2 (so play_live resolves the yes-delay tree).
v80 / bc_v3 / the noreviewcrash APK are read-only inputs, never written.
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
REAL_DIR = ROOT / "artifacts" / "Everlight_phase2_run2"
LINK_DIR = ROOT / "artifacts" / "phase2_run2"
REPORT_PATH = ROOT / "artifacts" / "PHASE2_RUN2_REPORT.md"
HISTORY_PATH = REAL_DIR / "history.json"

ANTI_LADDER_NAMES = ("log_bait_rocket", "evo_mk_fc", "lava_loon",
                     "mortar_bats", "beatdown")
MID_EVAL_UPDATES = (25, 50, 75)
SAVE_EVERY = 10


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
    """Warmup 1e-5 -> 2e-5 across updates 3-5, cosine 2e-5 -> 6e-6 over 6-75."""
    if upd <= 2:
        return 0.0
    if upd <= 5:
        return float(1e-5 + (2e-5 - 1e-5) * (upd - 3) / 2.0)
    prog = min(1.0, max(0.0, (upd - 6) / (75 - 6)))
    return float(6e-6 + 0.5 * (2e-5 - 6e-6) * (1.0 + math.cos(math.pi * prog)))


def adapt_kl(kl_coef: float, max_kl: float) -> float:
    if max_kl > 0.025:
        return min(0.50, kl_coef * 1.35)
    if max_kl < 0.005:
        return max(0.005, kl_coef / 1.25)
    return float(kl_coef)


def card_bad(fb: float, cn: float, hg: float) -> bool:
    return fb < 1.2 or cn < 2.5 or hg < 4.0


def eval_card_healthy(ev: dict) -> bool:
    pc = ev.get("per_card_per_game") or {}
    return (float(pc.get("Fireball", 0)) >= 1.8 and float(pc.get("Cannon", 0)) >= 3.5
            and float(pc.get("HogRider", 0)) >= 5.0)


def save_run2_checkpoint(path: Path, model, upd: int, template: dict,
                         opt_actor, opt_critic, kl_coef_used: float,
                         kl_coef_next: float, lr_actor_now: float,
                         trunk_counts: dict) -> Path:
    """Full v80-format checkpoint (play_live-loadable)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(template)
    payload["model_state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload["checkpoint_id"] = f"phase2_run2_upd{upd:03d}"
    payload["update_step"] = int(upd)
    extra = dict(template.get("extra") or {})
    extra.update({"phase2_run2_update": int(upd), "kl_coef_used": float(kl_coef_used),
                  "kl_coef_next": float(kl_coef_next), "lr_actor": float(lr_actor_now),
                  "trunk_param_counts": trunk_counts, "ent_coef": 0.0,
                  "gamma": 0.9997, "gae_lambda": 0.98, "normalize_adv": False})
    payload["extra"] = extra
    payload["optimizer_state_dict"] = opt_actor.state_dict() if opt_actor is not None else None
    payload["run2_opt_actor_state_dict"] = (
        opt_actor.state_dict() if opt_actor is not None else None)
    payload["run2_opt_critic_state_dict"] = (
        opt_critic.state_dict() if opt_critic is not None else None)
    payload["kl_coef_next"] = float(kl_coef_next)
    torch.save(payload, path)
    return path


def load_candidate(path: Path, device: str):
    cand = fe.load_model(device, torch.load(path, map_location=device,
                                             weights_only=False)["model_state_dict"])
    cand.eval()
    return cand


def latest_saved_snapshot() -> Path | None:
    files = sorted(REAL_DIR.glob("upd_*.pt"))
    return files[-1] if files else None


def dump_history(state: dict) -> None:
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.write_text(json.dumps(state, indent=2) + "\n")


def write_report(*, state: dict, verdict: str, failure: str | None) -> Path:
    hist = state.get("history") or []
    total_nans = sum(int(h.get("nan_trips", 0)) for h in hist)
    peak_rss = max([float(h.get("rss_mb", 0)) for h in hist], default=0.0)
    lines = [
        "# PHASE 2 RUN2 REPORT — self-gating run (baseline -> gate@6 -> 75)",
        "",
        f"Verdict: **{verdict}**" + (f" — {failure}" if failure else ""),
        f"Abort: `{state.get('abort')}` | updates done: {len(hist)} | "
        f"total NaNs: {total_nans} | peak RSS: {peak_rss:.0f} MB",
        "",
        "Config: smoke5 fixes kept (analytic KL alive on gate/cand/target/continue, "
        "ent=0.0, gamma=0.9997, lam=0.98, raw mean-centered advantages, frozen trunk "
        "12.8M / heads 4.0M trainable, 20g/full update, 2 epochs, MPS, chunk=128). "
        "Only changes vs smoke5: kl_coef start 0.04 + adaptive "
        "(/1.25 floor 0.005, x1.35 cap 0.50, band [0.005, 0.025] on max g/c/t anchor KL) "
        "and head LR warmup 1e-5->2e-5 (upd 3-5) then cosine 2e-5->6e-6 (upd 6-75), "
        "critic 5e-5. Wide abort gKL>0.12 / cKL>0.10 / tKL>0.12; card-health abort "
        "FB<1.2 / Cannon<2.5 / Hog<4.0 on 2 consecutive updates.",
        f"Trunk census: {state.get('trunk_counts')}",
        f"Resumed from: {state.get('resumed_from')}",
        "Fix in resumed code: mid-eval updates (25/50/75) now save their "
        "checkpoint before the eval loads it (run1 crashed with "
        "FileNotFoundError on upd_025.pt).",
        "",
        "## Step 1 — frozen v80 Anti-Deck baseline (20g, 10-tick, bias1.5)",
        "",
        f"- v80_antideck_wr = {state.get('v80_antideck_wr')} "
          f"({fe._fmt_eval(state.get('baseline_anti'))})",
        f"- baseline warning: {state.get('baseline_warning')}",
        "",
        "## Preflight KL proof",
        "",
        f"- {state.get('preflight')}",
        "",
        "## Per-update table",
        "",
        "| upd | phase | anchor_gkl | anchor_ckl | anchor_tkl | kl_coef | lr_actor | EV | FB/g | Cannon/g | Hog/g | sec/upd | NaNs |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for h in hist:
        lines.append(
            f"| {h.get('update')} | {h.get('phase')} | {h.get('anchor_gate_kl')} | "
            f"{h.get('anchor_cand_kl')} | {h.get('anchor_target_kl')} | "
            f"{h.get('kl_coef_used')} | {h.get('lr_actor')} | {h.get('explained_variance')} | "
            f"{h.get('fb_per_game')} | {h.get('cannon_per_game')} | {h.get('hog_per_game')} | "
            f"{h.get('total_seconds')} | {h.get('nan_trips')} |")
    lines += ["", "## Gate eval at update 6", ""]
    gate = state.get("gate") or {}
    for k, v in (gate.get("checks") or {}).items():
        lines.append(f"- {'PASS' if v else 'FAIL'}: {k}")
    lines.append(f"- upd6 max anchor KL: {gate.get('upd6_max_kl')}")
    lines.append(f"- 20g vs frozen v80 @10-tick bias1.5: {fe._fmt_eval(gate.get('ship'))}")
    lines.append(f"- 20g Anti-Deck @10-tick bias1.5: {fe._fmt_eval(gate.get('anti'))} "
                 f"(baseline v80_antideck_wr={state.get('v80_antideck_wr')}, "
                 f"floor={gate.get('anti_floor')})")
    lines += ["", "## Mid evals (20g vs v80 @10-tick bias1.5)", ""]
    for ev in state.get("mid_evals") or []:
        lines.append(f"- upd{ev.get('update')}: {fe._fmt_eval(ev)} healthy={ev.get('healthy')} "
                     f"best={ev.get('is_best')}")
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
    ap.add_argument("--max-steps", type=int, default=900)
    ap.add_argument("--kl-coef", type=float, default=0.04)
    ap.add_argument("--lr-critic", type=float, default=5e-5)
    ap.add_argument("--total-updates", type=int, default=75)
    ap.add_argument("--gate-update", type=int, default=6)
    ap.add_argument("--resume-from", default=None,
                    help="run2 checkpoint (with optimizer states) to resume from")
    ap.add_argument("--resume-update", type=int, default=0,
                    help="update number of --resume-from checkpoint")
    args = ap.parse_args()

    device = args.device
    total_updates = int(args.total_updates)
    gate_update = int(args.gate_update)
    link = ensure_dirs()
    print(f"[run2] dir={link} real={REAL_DIR} device={device} chunk={args.chunk} "
          f"kl_coef_start={args.kl_coef} total_updates={total_updates} "
          f"gate_update={gate_update} ent=0 gamma=0.9997 lam=0.98 "
          f"normalize_adv=False trunk=frozen", flush=True)

    torch.manual_seed(20261212)
    t_begin = time.perf_counter()
    model = fe.load_model(device)
    fe.attach_detached_value(model)
    model.train()
    anchor = fe.load_model(device)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)
    anchor_sd = {k: v.detach().cpu().clone() for k, v in anchor.state_dict().items()}
    trunk_counts = fe.freeze_trunk(model)
    actor_params = [p for n, p in model.named_parameters()
                    if fe.is_head_param(n) and not fe.is_value_param(n)]
    value_params = [p for n, p in model.named_parameters() if fe.is_value_param(n)]
    print(f"[run2] param census: {trunk_counts}", flush=True)

    probe = fe.InProcessBridge(model, mode="argmax", device=device)
    decks = fe.covered_decks(probe)
    probe.close()
    meta_names = [n for n in ("hog_mirror", "log_bait_rocket", "evo_mk_fc",
                              "lava_loon", "mortar_bats", "beatdown") if n in decks]
    anti_deck = decks.get("anti_spam_push", list(fe.HOG_DECK_NAMES))
    ladder = [decks[n] for n in ANTI_LADDER_NAMES if n in decks]
    if len(ladder) != len(ANTI_LADDER_NAMES):
        print(f"[run2] WARNING ladder decks missing: have {[n for n in ANTI_LADDER_NAMES if n in decks]}",
              flush=True)
    template = torch.load(fe.V80_CKPT, map_location="cpu", weights_only=False)

    state: dict = {
        "device": device, "chunk": int(args.chunk),
        "kl_coef_start": float(args.kl_coef), "total_updates": total_updates,
        "gate_update": gate_update, "trunk_counts": trunk_counts,
        "decks": sorted(decks), "history": [], "mid_evals": [],
        "abort": None, "v80_antideck_wr": None,
    }

    # ---- resume support (after run1 crashed at the upd25 mid-eval) ----
    resume_path = Path(args.resume_from) if args.resume_from else None
    resume_payload = None
    if resume_path is not None:
        resume_payload = torch.load(resume_path, map_location="cpu", weights_only=False)
        prior = json.loads(HISTORY_PATH.read_text())
        for k in ("baseline_anti", "v80_antideck_wr", "baseline_warning",
                  "preflight", "gate", "best", "card_bad_streak"):
            if k in prior:
                state[k] = prior[k]
        state["history"] = [h for h in prior.get("history", [])
                            if int(h.get("update", 0)) <= int(args.resume_update)]
        state["mid_evals"] = [e for e in prior.get("mid_evals", [])
                              if int(e.get("update", 0)) <= int(args.resume_update)]
        state["abort"] = None
        state["resumed_from"] = {"checkpoint": resume_path.name,
                                  "update": int(args.resume_update),
                                  "note": "run1 crashed at upd25 mid-eval (upd_025.pt "
                                          "never saved); resumed from last saved "
                                          "checkpoint, upd21-25 redone"}
        print(f"[run2] RESUME from {resume_path.name} at upd{args.resume_update}: "
              f"kept {len(state['history'])} history rows, gate={'yes' if state.get('gate') else 'no'}, "
              f"kl_next={resume_payload.get('kl_coef_next')}", flush=True)

    # ---- Step 1: frozen v80 Anti-Deck baseline (exact gate suite/seeds) ----
    print("[run2] STEP1 baseline: frozen v80 vs v80, 20g Anti-Deck, 10-tick "
          "decision_ms=500 argmax bias1.5, mirrored seats, seed0=888000", flush=True)
    baseline_cand = fe.load_model(device, anchor_sd)
    baseline_cand.eval()
    baseline = fe._batched_eval5(baseline_cand, anchor, 20, 500, device,
                                 opp_decks=ladder, seed0=888000)
    del baseline_cand
    v80_wr = float(baseline.get("win_rate", 0) or 0)
    warning = None
    if v80_wr < 0.20 or v80_wr > 0.80:
        warning = (f"v80_antideck_wr={v80_wr} outside [0.20, 0.80] under symmetric "
                   f"self-play — suspect harness/deck bug; gate remains relative "
                   f"(>= baseline-0.10). Investigate before trusting absolute WRs.")
    state["baseline_anti"] = baseline
    state["v80_antideck_wr"] = v80_wr
    state["baseline_warning"] = warning
    print(f"[run2] STEP1 v80_antideck_wr={v80_wr} ({baseline.get('wins')}/20) "
          f"crowns={baseline.get('crown_diff')} cards={fe._fmt_eval(baseline)}", flush=True)
    if warning:
        print(f"[run2] STEP1 WARNING: {warning}", flush=True)
    dump_history(state)

    # ---- Preflight KL proof (smoke5; actor heads restored exactly) ----
    opt_critic = torch.optim.Adam(value_params, lr=args.lr_critic)
    opt_actor: torch.optim.Adam | None = None
    if resume_path is not None:
        # Preflight already passed in run1; its drift-vs-v80 check is invalid
        # for a resumed (drifted) model, so skip it and keep run1's proof.
        print("[run2] RESUME: skipping preflight (passed in run1; "
              "restore-vs-v80 check invalid after resume)", flush=True)
    else:
        preflight = fe.smoke5_preflight(model, anchor, device, actor_params,
                                        noise_std=0.5, eps=0.03,
                                        chunk=max(int(args.chunk), 256))
        restore_drift = 0.0
        msd = model.state_dict()
        for n, p in model.named_parameters():
            if fe.is_head_param(n) and not fe.is_value_param(n):
                restore_drift = max(restore_drift, float(
                    (msd[n].detach().cpu().float() - anchor_sd[n].float()).abs().max()))
        preflight["restore_actor_drift_vs_v80"] = restore_drift
        if not preflight["passed"] or restore_drift != 0.0:
            preflight["passed"] = False
            state["preflight"] = preflight
            state["abort"] = "preflight_failed"
            dump_history(state)
            report = write_report(state=state, verdict="STOP",
                                  failure="preflight KL proof failed / inexact restore")
            print(f"[run2] PREFLIGHT FAILED drift={restore_drift} — wrote {report}", flush=True)
            return 1
        state["preflight"] = preflight
        print(f"[run2] PREFLIGHT passed ratio={preflight['grad_ratio_kl1_over_pg']} "
              f"init={preflight['kl_initial']} after3={preflight['kl_after_3_steps']}", flush=True)
    dump_history(state)

    if resume_path is not None:
        model.load_state_dict(resume_payload["model_state_dict"], strict=True)
        model.train()
        opt_actor = torch.optim.Adam(actor_params, lr=actor_lr_at(int(args.resume_update) + 1))
        if resume_payload.get("run2_opt_actor_state_dict"):
            opt_actor.load_state_dict(resume_payload["run2_opt_actor_state_dict"])
        if resume_payload.get("run2_opt_critic_state_dict"):
            opt_critic.load_state_dict(resume_payload["run2_opt_critic_state_dict"])
        print(f"[run2] RESUME weights+optimizers restored from {resume_path.name}", flush=True)

    kl_coef = float(resume_payload.get("kl_coef_next")) if resume_payload else float(args.kl_coef)
    bad_streak = int(state.get("card_bad_streak", 0) or 0)
    best_info = state.get("best")
    best_score = float(best_info.get("win_rate", -1.0)) if best_info else -1.0
    abort = None
    snap_model = fe.load_model(device)
    snap_model.eval()

    def maybe_update_best(upd: int, ev: dict, ckpt: Path) -> None:
        nonlocal best_score, best_info
        healthy = eval_card_healthy(ev)
        rec = {"update": upd, "healthy": healthy, "is_best": False, **ev}
        state["mid_evals"].append(rec)
        print(f"[run2] eval upd{upd}: {fe._fmt_eval(ev)} healthy={healthy}", flush=True)
        if healthy and float(ev.get("win_rate", 0)) > best_score and ckpt.exists():
            shutil.copyfile(ckpt, REAL_DIR / "best_10t.pt")
            best_score = float(ev.get("win_rate", 0))
            best_info = {"update": upd, "win_rate": best_score, "healthy": healthy}
            rec["is_best"] = True
            state["best"] = best_info
            print(f"[run2] best_10t.pt <- upd{upd} (wr={best_score})", flush=True)

    gate_passed = bool(state.get("gate")) if resume_path is not None else False
    start_upd = int(args.resume_update) + 1 if resume_path is not None else 1
    for upd in range(start_upd, total_updates + 1):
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
        # self-play snapshot opponent: latest saved run2 checkpoint (v80 till then)
        snap_path = latest_saved_snapshot()
        if snap_path is not None:
            sd = torch.load(snap_path, map_location=device, weights_only=False)["model_state_dict"]
            snap_model.load_state_dict(sd, strict=True)
            snap_model.eval()

        if warmup:
            mix = [(5, "v80", "meta"), (3, "snapshot", "hog_mirror"), (2, "v80", "anti_spam")]
        else:
            mix = [(10, "v80", "meta"), (6, "snapshot", "hog_mirror"), (4, "v80", "anti_spam")]
        specs: list[dict] = []
        idx = 0
        for count, policy_key, kind in mix:
            for _i in range(count):
                seat = idx % 2
                if kind == "meta":
                    dname = meta_names[((upd - 1) * 3 + idx) % len(meta_names)]
                    opp_deck = decks[dname]
                elif kind == "anti_spam":
                    dname = "anti_spam_push"
                    opp_deck = anti_deck
                else:
                    dname = "hog_mirror"
                    opp_deck = decks.get("hog_mirror", list(fe.HOG_DECK_NAMES))
                pair = [list(fe.HOG_DECK_NAMES), list(opp_deck)]
                if seat == 1:
                    pair = pair[::-1]
                specs.append({"policy_key": policy_key, "deck_pair": pair, "seat": seat,
                              "seed": 600000 + upd * 10000 + idx * 977,
                              "opp_kind": policy_key if kind != "anti_spam" else "anti_spam",
                              "dname": dname})
                idx += 1

        t_upd = time.perf_counter()
        lanes = fe._lockstep_games(model, agent_mode="sample", agent_gate_bias=1.5,
                                   capture=True,
                                   opp_models={"v80": anchor, "snapshot": snap_model},
                                   specs=specs, device=device, decision_ms=250,
                                   max_steps=int(args.max_steps))
        rollout_s = time.perf_counter() - t_upd
        episodes = []
        rates: Counter = Counter()
        for l in lanes:
            rates.update(l["plays"])
            episodes.append({"trajectory": l["captures"], "rewards": l["rewards"],
                             "term": l["term"], "trunc": l["trunc"], "plays": dict(l["plays"]),
                             "won": l["won"], "crowns": l["crowns"],
                             "opp_kind": l["opp_kind"], "dname": l["dname"],
                             "steps": l["steps"], "seat": l["seat"]})
        n_eps = max(1, len(episodes))
        t_opt = time.perf_counter()
        anchor_cache = fe.replay_anchor_cache5(anchor, episodes, device, args.chunk)
        anchor_s = time.perf_counter() - t_opt
        met = fe.ppo_update4(
            model, episodes, opt_actor if opt_actor is not None else opt_critic, opt_critic,
            anchor_cache, device=device, warmup=warmup, actor_params=actor_params,
            value_params=value_params, chunk=args.chunk, kl_coef=kl_coef,
            ent_coef=0.0, gamma=0.9997, lam=0.98, normalize_adv=False, max_epochs=2,
            anchor_gate_abort=0.12, anchor_cand_abort=0.10, anchor_target_abort=0.12)
        update_s = time.perf_counter() - t_opt
        msd = model.state_dict()
        actor_drift = 0.0
        for n, p in model.named_parameters():
            if fe.is_head_param(n) and not fe.is_value_param(n):
                actor_drift = max(actor_drift, float(
                    (msd[n].detach().cpu().float() - anchor_sd[n].float()).abs().max()))
        t_drift = fe.trunk_drift_vs(model, anchor_sd)
        max_kl = max(float(met.get("anchor_gate_kl", 0) or 0),
                     float(met.get("anchor_cand_kl", 0) or 0),
                     float(met.get("anchor_target_kl", 0) or 0))
        kl_next = adapt_kl(kl_coef, max_kl) if not warmup else kl_coef
        met.update({
            "phase": "critic_warmup" if warmup else "full_ppo",
            "kl_coef_used": kl_coef, "kl_coef_next": kl_next, "max_anchor_kl": round(max_kl, 6),
            "lr_actor": lr_actor_now, "lr_critic": float(args.lr_critic),
            "rollout_seconds": round(rollout_s, 1),
            "anchor_replay_seconds": round(anchor_s, 1),
            "update_seconds": round(update_s, 1),
            "total_seconds": round(rollout_s + update_s, 1),
            "games": n_eps,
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

        # FIX (crash at upd25 in run1): mid-eval updates must save BEFORE eval loads them
        save_this = (upd == gate_update or upd % SAVE_EVERY == 0
                     or upd == total_updates or upd in MID_EVAL_UPDATES)
        ckpt_path = REAL_DIR / f"upd_{upd:03d}.pt"
        if save_this:
            save_run2_checkpoint(ckpt_path, model, upd, template, opt_actor, opt_critic,
                                 kl_coef, kl_next, lr_actor_now, trunk_counts)

        state["history"].append({"update": upd, **met})
        print(f"[run2] upd{upd} {met['phase']} rollout={rollout_s:.0f}s update={update_s:.0f}s "
              f"anchor_g={met.get('anchor_gate_kl')} anchor_c={met.get('anchor_cand_kl')} "
              f"anchor_t={met.get('anchor_target_kl')} max_kl={max_kl:.6f} "
              f"kl={kl_coef:.4f}->next={kl_next:.4f} lr_actor={lr_actor_now:.2e} "
              f"EV={met.get('explained_variance')} epochs={met.get('epochs_taken')} "
              f"actor_drift={actor_drift:.2e} trunk_drift={t_drift:.2e} "
              f"FB={met['fb_per_game']} Cannon={met['cannon_per_game']} Hog={met['hog_per_game']} "
              f"RSS={met['rss_mb']}MB saved={save_this}", flush=True)
        kl_coef = kl_next

        # --- safety aborts (any phase) ---
        upd_abort = None
        total_nans = sum(int(h.get("nan_trips", 0)) for h in state["history"])
        if met.get("anchor_abort"):
            upd_abort = (f"anchor safety abort at update {upd} "
                         f"(gKL={met.get('anchor_gate_kl')} cKL={met.get('anchor_cand_kl')} "
                         f"tKL={met.get('anchor_target_kl')}; limits 0.12/0.10/0.12)")
        elif int(met.get("nan_trips", 0)) > 0:
            upd_abort = f"NaN trips at update {upd}: {met.get('nan_trips')}"
        elif t_drift != 0.0:
            upd_abort = f"trunk drift nonzero at update {upd}: {t_drift}"
        else:
            fb = float(met["fb_per_game"]); cn = float(met["cannon_per_game"]); hg = float(met["hog_per_game"])
            bad_streak = bad_streak + 1 if card_bad(fb, cn, hg) else 0
            state["card_bad_streak"] = bad_streak
            if bad_streak >= 2:
                upd_abort = (f"card-health abort at update {upd} (2 consecutive): "
                             f"FB={fb} Cannon={cn} Hog={hg} (limits 1.2/2.5/4.0)")
            print(f"[run2] upd{upd} health_bad_streak={bad_streak}", flush=True)
        dump_history(state)
        if upd_abort:
            abort = upd_abort
            print(f"[run2] ABORT {abort}", flush=True)
            break

        # --- gate at gate_update ---
        if upd == gate_update:
            gate_ckpt = REAL_DIR / f"upd_{gate_update:03d}.pt"
            cand = load_candidate(gate_ckpt, device)
            ship = fe._batched_eval5(cand, anchor, 20, 500, device, seed0=777000)
            anti = fe._batched_eval5(cand, anchor, 20, 500, device,
                                     opp_decks=ladder, seed0=888000)
            del cand
            h6 = state["history"][-1]
            max6 = max(float(h6.get("anchor_gate_kl", 0) or 0),
                       float(h6.get("anchor_cand_kl", 0) or 0),
                       float(h6.get("anchor_target_kl", 0) or 0))
            pc = ship.get("per_card_per_game") or {}
            checks = {
                "0 NaNs and 0 aborts": total_nans == 0 and abort is None,
                f"movement 0.0015 <= maxKL <= 0.040 (got {max6:.6f})":
                    0.0015 <= max6 <= 0.040,
                "card health FB>=1.8 Cannon>=3.5 Hog>=5.0 (ship eval)": eval_card_healthy(ship),
                f">=45% (9+/20) vs v80 (got {ship.get('win_rate')})":
                    float(ship.get("win_rate", 0)) >= 0.45,
                f"antideck_wr >= v80_antideck_wr-0.10 (got {anti.get('win_rate')} vs "
                f"floor {round(v80_wr - 0.10, 3)})":
                    float(anti.get("win_rate", 0)) >= v80_wr - 0.10,
            }
            state["gate"] = {"checks": checks, "upd6_max_kl": max6, "ship": ship,
                             "anti": anti, "anti_floor": round(v80_wr - 0.10, 3)}
            maybe_update_best(upd, ship, gate_ckpt)
            dump_history(state)
            print(f"[run2] GATE@{gate_update} checks={checks}", flush=True)
            failed = [k for k, v in checks.items() if not v]
            if failed:
                state["abort"] = f"gate6 FAIL: {failed}"
                dump_history(state)
                report = write_report(state=state, verdict="STOP",
                                      failure=f"update-{gate_update} gate failed: {failed}")
                print(f"[run2] GATE FAILED {failed} — STOPPED, wrote {report}", flush=True)
                return 1
            gate_passed = True
            print("[run2] GATE PASSED — continuing straight to update "
                  f"{total_updates}", flush=True)

        # --- mid evals after gate ---
        if gate_passed and upd in MID_EVAL_UPDATES and upd != gate_update:
            ckpt = REAL_DIR / f"upd_{upd:03d}.pt"
            cand = load_candidate(ckpt, device)
            ev = fe._batched_eval5(cand, anchor, 20, 500, device, seed0=777000)
            del cand
            maybe_update_best(upd, ev, ckpt)
            dump_history(state)

    state["abort"] = abort
    dump_history(state)
    if abort is not None:
        report = write_report(state=state, verdict="STOP", failure=abort)
        print(f"[run2] ABORTED — wrote {report}", flush=True)
        return 1
    if not gate_passed:
        report = write_report(state=state, verdict="STOP",
                              failure="training ended before gate passed")
        print(f"[run2] STOP (no gate pass) — wrote {report}", flush=True)
        return 1

    # ---- Step 4: final showdown ----
    print("[run2] FINAL SHOWDOWN", flush=True)
    targets: list[tuple[str, Path]] = []
    best_path = REAL_DIR / "best_10t.pt"
    final_ckpt = REAL_DIR / f"upd_{total_updates:03d}.pt"
    if best_path.exists():
        targets.append(("best_10t", best_path))
    if final_ckpt.exists() and (not targets or final_ckpt.resolve() != targets[0][1].resolve()
                                and not (best_info and best_info.get("update") == total_updates)):
        targets.append(("upd_final", final_ckpt))
    if not targets and final_ckpt.exists():
        targets.append(("upd_final", final_ckpt))
    final_evals: dict[str, dict] = {}
    for name, path in targets:
        cand = load_candidate(path, device)
        evs = {
            "vs_v80_40g_10tick": fe._batched_eval5(cand, anchor, 40, 500, device, seed0=777000),
            "antideck_20g_10tick": fe._batched_eval5(cand, anchor, 20, 500, device,
                                                    opp_decks=ladder, seed0=888000),
            "vs_v80_20g_5tick_sampled_b0": fe.eval_games(
                cand, 20, 250, device, gate_bias=0.0, agent_mode="sample"),
        }
        del cand
        final_evals[str(path)] = evs
        print(f"[run2] final[{name}]: " +
              " | ".join(f"{k}={v.get('wins')}/{v.get('games')} wr={v.get('win_rate')}"
                         for k, v in evs.items()), flush=True)
        state["final_evals"] = final_evals
        dump_history(state)

    playlive_check = None
    if best_path.exists():
        rel = best_path.relative_to(ROOT).as_posix()
        try:
            cp = subprocess.run(
                [sys.executable, "-m", "hog26.play_live", "--bot",
                 f"firstlight:{rel}", "--fl-gate-bias", "1.5", "--check"],
                cwd=ROOT, capture_output=True, text=True, timeout=600)
            playlive_check = {"returncode": cp.returncode,
                              "tail": (cp.stdout + cp.stderr).strip().splitlines()[-5:]}
        except Exception as exc:  # noqa: BLE001
            playlive_check = {"returncode": -1, "tail": [repr(exc)]}
        state["playlive_check"] = playlive_check
        print(f"[run2] play_live --check: {playlive_check}", flush=True)

    state["final_evals"] = final_evals
    state["elapsed_seconds"] = round(time.perf_counter() - t_begin, 1)
    dump_history(state)
    report = write_report(state=state, verdict="COMPLETE (gate passed, ran to update "
                                                f"{total_updates})", failure=None)
    print(f"[run2] DONE elapsed={state['elapsed_seconds']}s wrote {report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
