"""Unit tests for Stage B baseline-override helpers in overnight_uc_pipeline."""

from __future__ import annotations

import copy
import json
import random
from collections import Counter
from pathlib import Path

import pytest
import torch

import hog26.overnight_uc_pipeline as pipe


# ---------------------------------------------------------------------------
# LR / KL schedules
# ---------------------------------------------------------------------------

def test_actor_lr_schedule():
    assert pipe.actor_lr_at(1) == 0.0
    assert pipe.actor_lr_at(2) == 0.0
    assert pipe.actor_lr_at(3) == pytest.approx(1.5e-5)
    assert pipe.actor_lr_at(4) == pytest.approx(2.25e-5)
    assert pipe.actor_lr_at(5) == pytest.approx(3.0e-5)
    assert pipe.actor_lr_at(6) == pytest.approx(3.0e-5, abs=1e-12)
    assert pipe.actor_lr_at(50) == pytest.approx(8e-6, abs=1e-12)
    vals = [pipe.actor_lr_at(u) for u in range(6, 51)]
    assert all(b <= a + 1e-15 for a, b in zip(vals, vals[1:]))
    assert pipe.STAGEB_LR_CRITIC == 5e-5


def test_adapt_kl_coef_bounds():
    k = pipe.STAGEB_KL_START
    assert k == 0.015
    assert pipe.adapt_kl_coef(k, 0.041) == pytest.approx(k * 1.35)
    assert pipe.adapt_kl_coef(k, 5.0) == pytest.approx(k * 1.35)
    assert pipe.adapt_kl_coef(k, 0.011) == pytest.approx(k / 1.20)
    assert pipe.adapt_kl_coef(k, 0.040) == k
    assert pipe.adapt_kl_coef(k, 0.012) == k
    assert pipe.adapt_kl_coef(k, 0.020) == k
    # Cap and floor.
    assert pipe.adapt_kl_coef(0.40, 0.05) == pipe.STAGEB_KL_CAP
    assert pipe.adapt_kl_coef(0.0021, 0.001) == pipe.STAGEB_KL_FLOOR


# ---------------------------------------------------------------------------
# Composite score + best selection
# ---------------------------------------------------------------------------

def _ev(l2, anti, meta):
    return {"league2_wr": l2, "anti_wr": anti, "meta_wr": meta}


def test_composite_score_weights():
    r = _ev(0.5, 0.25, 1.0)
    assert pipe.composite_score(r) == pytest.approx(0.5 * 0.5 + 0.3 * 0.25 + 0.2 * 1.0)


def test_pick_best_update_tie_break_later_wins():
    a = _ev(0.5, 0.5, 0.5)
    b = _ev(0.5, 0.5, 0.5)
    evals = {"8": a, "20": b, "35": _ev(0.1, 0.1, 0.1)}
    assert pipe.pick_best_update(evals) == 20
    # A strictly better later update with same weighted score wins via >=.
    evals2 = {"8": _ev(0.6, 0.0, 0.0), "20": _ev(0.0, 1.0, 0.0), "35": _ev(0.0, 0.0, 0.5)}
    scores = {k: pipe.composite_score(v) for k, v in evals2.items()}
    best = max(scores.values())
    expected = max(int(k) for k, s in scores.items() if s == best)
    assert pipe.pick_best_update(evals2) == expected


def test_pick_best_update_filters_unhealthy():
    evals = {"8": _ev(0.9, 0.9, 0.9), "20": _ev(0.4, 0.4, 0.4), "35": _ev(0.5, 0.5, 0.5)}
    assert pipe.pick_best_update(evals, healthy_updates={20, 35}) == 35
    assert pipe.pick_best_update(evals, healthy_updates={20}) == 20
    assert pipe.pick_best_update(evals, healthy_updates=set()) is None
    assert pipe.pick_best_update({}) is None


# ---------------------------------------------------------------------------
# PFSP deck probabilities + 40-lane planner
# ---------------------------------------------------------------------------

def test_pfsp_probs_formula_and_normalization():
    w_d = {nm: 0.5 for nm in pipe.HARD_DECK_NAMES}
    probs = pipe.pfsp_probs(w_d)
    raw = (1.0 - 0.5) ** 2 + 0.10
    assert sum(probs.values()) == pytest.approx(1.0)
    assert all(p == pytest.approx(raw / (16 * raw)) for p in probs.values())
    # Lower w_d => higher sampling weight.
    w2 = dict(w_d)
    w2[pipe.HARD_DECK_NAMES[0]] = 0.0
    w2[pipe.HARD_DECK_NAMES[1]] = 1.0
    p2 = pipe.pfsp_probs(w2)
    assert p2[pipe.HARD_DECK_NAMES[0]] > p2[pipe.HARD_DECK_NAMES[1]]
    assert pipe.pfsp_probs(w_d, list(w_d)[:3]).keys() == set(list(w_d)[:3])


def test_plan_lanes_balance_and_contract():
    assert len(pipe.HARD_DECK_NAMES) == 16
    assert set(pipe.HARD_DECK_NAMES) == set(pipe.LEAGUE2_LOSING_DECKS) | set(pipe.ANTI_DECKS)
    assert not (set(pipe.LEAGUE2_LOSING_DECKS) & set(pipe.ANTI_DECKS))
    w_d = {nm: 0.5 for nm in pipe.HARD_DECK_NAMES}
    before = dict(w_d)
    rng = random.Random(910000 + 7919)
    specs = pipe.plan_lanes(1, w_d, ["seed_upd050", "upd_003"], rng)
    assert w_d == before  # planner must not mutate w_d
    assert len(specs) == 40
    league = [s for s in specs if s["kind"] == "league"]
    selfp = [s for s in specs if s["kind"] == "self_play"]
    assert len(league) == 32 and len(selfp) == 8
    assert Counter(s["pilot"] for s in league) == {"v80": 16, "u50": 16}
    pair = Counter((s["pilot"], s["seat"]) for s in league)
    assert all(pair[(p, st)] == 8 for p in ("v80", "u50") for st in (0, 1))
    assert all(s["policy_key"] == s["pilot"] == s["opp_kind"] for s in league)
    assert all(s["dname"] == s["deck_name"] in pipe.HARD_DECK_NAMES for s in league)
    assert all(s["deck_pair"][s["seat"]] == list(pipe.HOG_MIRROR) for s in league)
    assert all(s["decision_ms"] == 500 for s in specs)
    assert all(s["lane"] == i for i, s in enumerate(specs))
    assert all(s["seat"] == s["lane"] % 2 for s in specs)
    assert all(s["policy_key"] in ("snap:seed_upd050", "snap:upd_003") for s in selfp)
    assert all(s["deck_pair"] == [list(pipe.HOG_MIRROR), list(pipe.HOG_MIRROR)]
               for s in selfp)
    assert sum(1 for s in selfp if s["seat"] == 0) == 4
    # Deterministic for a fixed seed.
    specs2 = pipe.plan_lanes(1, w_d, ["seed_upd050", "upd_003"],
                             random.Random(910000 + 7919))
    assert [s["seed"] for s in specs] == [s["seed"] for s in specs2]
    assert [s["deck_name"] for s in specs] == [s["deck_name"] for s in specs2]
    # Seeds differ across updates.
    specs3 = pipe.plan_lanes(2, w_d, ["seed_upd050"], random.Random(910000 + 2 * 7919))
    assert all(a["seed"] != b["seed"] for a, b in zip(specs, specs3))
    with pytest.raises(ValueError):
        pipe.plan_lanes(1, w_d, [], random.Random(1))


# ---------------------------------------------------------------------------
# Card health / lane summary / snapshot pool
# ---------------------------------------------------------------------------

def _lane(kind="league", pilot="v80", won=1, plays=None, **extra):
    base = {"kind": kind, "pilot": pilot, "won": won,
            "plays": Counter(plays or {})}
    base.update(extra)
    return base


def test_card_health_from_plays():
    ok_lane = _lane(plays={"Fireball": 2, "Cannon": 3, "HogRider": 5})
    bad_fb = _lane(plays={"Fireball": 1, "Cannon": 3, "HogRider": 5})
    bad_cannon = _lane(plays={"Fireball": 2, "Cannon": 2, "HogRider": 5})
    bad_hog = _lane(plays={"Fireball": 2, "Cannon": 3, "HogRider": 4})
    card, ok = pipe.card_health_from_plays([ok_lane, bad_fb, bad_cannon, bad_hog])
    assert ok is False
    assert card == {"Fireball": 1.75, "Cannon": 2.75, "HogRider": 4.75}
    card2, ok2 = pipe.card_health_from_plays([ok_lane])
    assert ok2 is True
    assert card2 == {"Fireball": 2.0, "Cannon": 3.0, "HogRider": 5.0}


def test_lane_summary_groups():
    lanes = [
        _lane("league", "v80", 1, {"Fireball": 2}),
        _lane("league", "v80", 0, {"Fireball": 2}),
        _lane("league", "u50", -1, {"Fireball": 2}),
        _lane("self_play", None, 1, {}),
    ]
    g = pipe.lane_summary(lanes)
    assert g["league_v80"] == {"games": 2, "wins": 1, "losses": 1, "draws": 0,
                               "deadlocks": 0, "win_rate": 0.5}
    assert g["league_u50"] == {"games": 1, "wins": 0, "losses": 0, "draws": 1,
                               "deadlocks": 0, "win_rate": 0.0}
    assert g["self_play"]["wins"] == 1 and g["self_play"]["deadlocks"] == 1


def test_build_snapshot_pool(tmp_path):
    seed = tmp_path / "seed.pt"
    seed.write_bytes(b"seed")
    recs = []
    for u in range(1, 9):
        p = tmp_path / f"upd_{u:03d}.pt"
        p.write_bytes(b"x")
        recs.append({"update": u, "ok": True, "health_ok": (u != 7),
                     "checkpoint": str(p)})
    recs.append({"update": 9, "ok": False, "health_ok": True,
                 "checkpoint": str(tmp_path / "upd_009.pt")})
    # Missing final checkpoint file is skipped.
    recs.append({"update": 10, "ok": True, "health_ok": True,
                 "checkpoint": str(tmp_path / "nope.pt")})
    pool = pipe.build_snapshot_pool(recs, tmp_path, seed_ckpt=seed)
    assert pool[0] == ("seed_upd050", str(seed))
    # Healthy updates in order 1..6, 8 -> latest 3 = 5,6,8 (7 unhealthy, 9 not ok).
    assert [lab for lab, _ in pool] == ["seed_upd050", "upd_005", "upd_006", "upd_008"]
    assert pool[1][1] == str(tmp_path / "upd_005.pt")
    # Seed-only pool before any update completes.
    assert pipe.build_snapshot_pool([], tmp_path, seed_ckpt=seed) == [("seed_upd050", str(seed))]
    # Cap 2 => seed + latest healthy only.
    pool2 = pipe.build_snapshot_pool(recs, tmp_path, seed_ckpt=seed, cap=2)
    assert [lab for lab, _ in pool2] == ["seed_upd050", "upd_008"]


# ---------------------------------------------------------------------------
# Update 8 threshold + override state
# ---------------------------------------------------------------------------

def test_min_upd8_win_rate():
    st = {"gate": {"baseline": {"win_rate": 0.387}}}
    assert pipe.min_upd8_win_rate(st) == pytest.approx(0.307)
    with pytest.raises(RuntimeError):
        pipe.min_upd8_win_rate({"gate": {"baseline": {}}})
    with pytest.raises(RuntimeError):
        pipe.min_upd8_win_rate({})


def _state_fixture():
    return {
        "phase": "gate",
        "gate_done": True,
        "started": "2026-12-16T00:00:00",
        "stage_a": [{"iter": i, "ok": True} for i in range(1, 13)],
        "gate": {
            "pass": False,
            "reason": "WR condition",
            "baseline": {
                "checkpoint": str(pipe.U50_CKPT), "student_bias": 0.5,
                "opponent": "v80 @ 0.35 argmax", "games": 62,
                "wins": 24, "losses": 38, "draws": 0, "win_rate": 0.387,
                "league2_wr": 0.409, "anti_wr": 0.25, "meta_wr": 0.5,
                "deadlocks": 0, "tower_diff": -0.24,
                "per_game": {"Fireball": 3.31}, "seconds": 1917.1,
            },
            "candidates": [{"win_rate": 0.274}],
            "best": {"win_rate": 0.274, "student_bias": 0.25,
                     "checkpoint": "/x/iter_008.pt"},
            "best_bias": 0.25, "cond_overall": False, "cond_league2": False,
        },
        "stage_b": [],
    }


def test_apply_baseline_override_preserves_history():
    st = _state_fixture()
    snap = copy.deepcopy(st)
    ov = pipe.apply_baseline_override(st)
    # Input not mutated.
    assert st == snap
    # Gate + Stage A records preserved exactly.
    assert ov["gate"] == snap["gate"]
    assert ov["stage_a"] == snap["stage_a"]
    assert ov["gate"]["pass"] is False
    assert ov["gate_done"] is True
    assert ov["phase"] == "stage_b"
    assert ov["stage_b_seed_mode"] == pipe.BASELINE_OVERRIDE_MODE
    assert ov["stage_b_seed_ckpt"] == str(pipe.U50_CKPT)
    assert ov["stage_b_eval_bias"] == 0.50
    assert ov["baseline_override"]["stage_a_gate_pass_preserved"] is False
    assert ov["baseline_override"]["baseline_win_rate"] == 0.387
    assert ov["baseline_override"]["eval_bias"] == 0.50
    # Idempotent.
    assert pipe.apply_baseline_override(ov) == ov
    # JSON round-trip equality.
    assert json.loads(json.dumps(ov)) == ov


def test_apply_baseline_override_errors_and_resume():
    st = _state_fixture()
    del st["gate"]
    with pytest.raises(RuntimeError):
        pipe.apply_baseline_override(st)
    st2 = _state_fixture()
    del st2["gate"]["baseline"]["win_rate"]
    with pytest.raises(RuntimeError):
        pipe.apply_baseline_override(st2)
    # Existing non-override Stage B history is refused.
    st3 = _state_fixture()
    st3["phase"] = "stage_b"
    st3["stage_b"] = [{"update": 1, "ok": True}]
    with pytest.raises(RuntimeError):
        pipe.apply_baseline_override(st3)
    # Already-override state with Stage B history resumes cleanly.
    ov = pipe.apply_baseline_override(_state_fixture())
    ov["stage_b"] = [{"update": 1, "ok": True}]
    ov["stage_b_evals"] = {"8": {"win_rate": 0.4}}
    ov2 = pipe.apply_baseline_override(ov)
    assert ov2["stage_b"] == ov["stage_b"]
    assert ov2["stage_b_evals"] == ov["stage_b_evals"]
    # A different seed mode is refused.
    ov3 = copy.deepcopy(ov)
    ov3["stage_b_seed_mode"] = "stageA_best"
    with pytest.raises(RuntimeError):
        pipe.apply_baseline_override(ov3)
    # Phase gate->stage_b; already later phases preserved.
    st4 = _state_fixture()
    st4["phase"] = "report"
    assert pipe.apply_baseline_override(st4)["phase"] == "report"


# ---------------------------------------------------------------------------
# Protected fingerprints
# ---------------------------------------------------------------------------

def test_sha256_path_file_dir_and_mismatch(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"hello")
    h1 = pipe.sha256_path(f)
    assert h1 == pipe.sha256_path(f) and len(h1) == 64
    f.write_bytes(b"hello2")
    assert pipe.sha256_path(f) != h1

    d = tmp_path / "d"
    (d / "sub").mkdir(parents=True)
    (d / "a.txt").write_text("a")
    (d / "sub" / "b.txt").write_text("b")
    dh = pipe.sha256_path(d)
    assert dh == pipe.sha256_path(d)
    (d / "sub" / "b.txt").write_text("changed")
    assert pipe.sha256_path(d) != dh

    link = tmp_path / "link"
    link.symlink_to(f)
    assert pipe.sha256_path(link).startswith("") and len(pipe.sha256_path(link)) == 64
    with pytest.raises(FileNotFoundError):
        pipe.sha256_path(tmp_path / "missing")

    cur = {"a": "1", "b": "2"}
    assert pipe.protected_mismatches(cur, {"a": "1", "b": "2"}) == {}
    mism = pipe.protected_mismatches(cur, {"a": "1", "b": "3", "c": "4"})
    assert set(mism) == {"b", "c"}
    assert mism["b"] == {"expected": "3", "got": "2"}
    assert mism["c"] == {"expected": "4", "got": None}


def test_real_state_gate_preserved_readonly():
    if not pipe.STATE.exists():
        pytest.skip("no real state file")
    st = json.loads(pipe.STATE.read_text())
    if not (st.get("gate") and st.get("gate", {}).get("baseline")):
        pytest.skip("real state has no recorded gate baseline")
    ov = pipe.apply_baseline_override(st)
    assert ov["gate"] == st["gate"]
    assert ov.get("stage_a") == st.get("stage_a")
    base = st["gate"]["baseline"]
    for k, v in pipe.STAGEB_BASELINE_EXPECTED.items():
        assert base[k] == pytest.approx(v)
    assert base["student_bias"] == 0.50
    assert base["games"] == 62


# ---------------------------------------------------------------------------
# Stage B checkpoint schema (tiny dummy model, temp path only)
# ---------------------------------------------------------------------------

def test_save_stage_b_checkpoint_schema(tmp_path):
    model = torch.nn.Linear(4, 2)
    opt_a = torch.optim.Adam(model.parameters(), lr=1e-3)
    opt_c = torch.optim.Adam(model.parameters(), lr=1e-3)
    template = {
        "schema": "universal-card-actor-critic-checkpoint.v4",
        "contract": {"x": 1},
        "checkpoint_id": "old", "update_step": 50, "training_stage": "old",
        "run3_opt_actor_state_dict": {"stale": True},
        "run3_opt_critic_state_dict": {"stale": True},
        "extra": {"anchor": "old"},
    }
    p = pipe.save_stage_b_checkpoint(
        tmp_path / "upd_007.pt", model, 7, template, opt_actor=opt_a,
        opt_critic=opt_c, kl_coef_used=0.015, kl_coef_next=0.02, lr_actor=2e-5,
        census={"total": 1}, seed_mode=pipe.BASELINE_OVERRIDE_MODE,
        seed_ckpt=pipe.U50_CKPT, anchor_ckpt=pipe.U50_CKPT,
        extra={"rss_mb": 123})
    raw = torch.load(str(p), map_location="cpu", weights_only=False)
    assert raw["checkpoint_id"] == "stageB_league2_upd007"
    assert raw["update_step"] == 7
    assert raw["training_stage"] == "stageB_league2"
    assert raw["kl_coef_next"] == 0.02
    assert "run3_opt_actor_state_dict" not in raw
    assert "run3_opt_critic_state_dict" not in raw
    assert raw["stageb_opt_actor_state_dict"] is not None
    assert raw["stageb_opt_critic_state_dict"] is not None
    assert raw["optimizer_state_dict"] is not None
    ex = raw["extra"]
    assert ex["stage_b_seed_mode"] == pipe.BASELINE_OVERRIDE_MODE
    assert ex["stage_b_seed_ckpt"] == str(pipe.U50_CKPT)
    assert ex["anchor"] == str(pipe.U50_CKPT)
    assert ex["kl_coef_used"] == 0.015 and ex["kl_coef_next"] == 0.02
    assert ex["lr_actor"] == 2e-5
    assert ex["ent_coef"] == 0.0 and ex["normalize_adv"] is False
    assert ex["trunk_dtype"] is None and ex["anchor_shared"] is True
    assert ex["rss_mb"] == 123
    assert raw["model_state_dict"]["weight"].shape == (2, 4)


# ---------------------------------------------------------------------------
# _run_stage_b_eval Update 8 gate logic (mocked eval, no state writes)
# ---------------------------------------------------------------------------

def test_upd8_gate_threshold(monkeypatch):
    calls = []

    def fake_eval(ckpt, *, student_bias, **kwargs):
        calls.append((str(ckpt), student_bias))
        return {"checkpoint": str(ckpt), "student_bias": student_bias, "games": 62,
                "wins": 19, "losses": 43, "draws": 0, "win_rate": 0.306,
                "league2_wr": 0.3, "anti_wr": 0.2, "meta_wr": 0.4, "deadlocks": 0,
                "per_game": {}, "seconds": 1.0}

    monkeypatch.setattr(pipe, "eval_suite", fake_eval)
    monkeypatch.setattr(pipe, "save_state", lambda s: None)
    monkeypatch.setattr(pipe, "log", lambda msg: None)
    monkeypatch.setattr(pipe, "mps_cleanup", lambda: None)
    st = {"stage_b_evals": {}}
    with pytest.raises(RuntimeError, match="Update 8 gate failed"):
        pipe._run_stage_b_eval(st, 8, Path("/tmp/x/upd_008.pt"), eval_bias=0.50,
                               min_upd8_wr=0.307)
    assert calls == [("/tmp/x/upd_008.pt", 0.50)]
    assert st["stage_b_gate"]["pass"] is False
    assert st["stage_b_gate"]["min_win_rate"] == 0.307
    assert st["stage_b_evals"]["8"]["win_rate"] == 0.306

    def fake_eval_pass(ckpt, *, student_bias, **kwargs):
        calls.append((str(ckpt), student_bias))
        return {"checkpoint": str(ckpt), "student_bias": student_bias, "games": 62,
                "wins": 20, "losses": 42, "draws": 0, "win_rate": 0.323,
                "league2_wr": 0.3, "anti_wr": 0.2, "meta_wr": 0.4, "deadlocks": 0,
                "per_game": {}, "seconds": 1.0}

    monkeypatch.setattr(pipe, "eval_suite", fake_eval_pass)
    st2 = {"stage_b_evals": {}}
    res = pipe._run_stage_b_eval(st2, 8, Path("/tmp/x/upd_008.pt"), eval_bias=0.50,
                                 min_upd8_wr=0.307)
    assert res["win_rate"] == 0.323
    assert st2["stage_b_gate"]["pass"] is True
    # Re-running reuses the recorded eval without a second eval_suite call.
    n_before = len(calls)
    pipe._run_stage_b_eval(st2, 8, Path("/tmp/x/upd_008.pt"), eval_bias=0.50,
                           min_upd8_wr=0.307)
    assert len(calls) == n_before
    # Exact threshold 0.307 passes (strict "<" abort).
    st3 = {"stage_b_evals": {"8": {**res, "win_rate": 0.307}}}
    assert pipe._run_stage_b_eval(st3, 8, Path("/tmp/x/upd_008.pt"), eval_bias=0.50,
                                  min_upd8_wr=0.307)["win_rate"] == 0.307
    assert st3["stage_b_gate"]["pass"] is True


def test_upd8_gate_requires_override_bias_docs():
    # Update 8 threshold computed from recorded baseline 0.387 - 0.08 = 0.307.
    st = {"gate": {"baseline": {"win_rate": 0.387}}}
    assert pipe.min_upd8_win_rate(st) == 0.307
    assert pipe.STAGEB_EVAL_UPDATES == (8, 20, 35, 50)
    assert pipe.STAGEB_EVAL_BIAS == 0.50 and pipe.STAGEB_EVAL_ALT_BIAS == 0.35
    assert pipe.STAGEB_OPP_BIAS == 0.35
    assert pipe.STAGEB_SNAP_CAP == 4
    assert pipe.STAGEB_EXPECTED_CENSUS["trainable_heads"] == 4_007_306
