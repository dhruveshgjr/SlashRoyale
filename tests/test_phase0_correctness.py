"""Phase 0 correctness tests for hog26.finetune_everlight and hog26.phase2_run3."""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import pytest
import torch

import hog26.finetune_everlight as fe
import hog26.phase2_run3 as run3


@pytest.fixture(scope="module")
def v80_model_cpu():
    model = fe.load_model("cpu")
    model.eval()
    return model


def _capture_short_episode(model, *, max_steps: int = 8, decision_ms: int = 250, seed: int = 4242):
    specs = [{
        "policy_key": "v80",
        "deck_pair": [list(fe.HOG_DECK_NAMES), list(fe.META_DECKS["pekka_bridge"])],
        "seat": 0,
        "seed": seed,
        "opp_kind": "v80",
        "dname": "pekka_bridge",
        "decision_ms": decision_ms,
        "max_steps": max_steps,
    }]
    lanes = fe._lockstep_games(
        model,
        agent_mode="sample",
        agent_gate_bias=1.5,
        capture=True,
        opp_models={"v80": model},
        specs=specs,
        device="cpu",
        decision_ms=decision_ms,
        max_steps=max_steps,
        anchor_model=model,
        anchor_shared=True,
        cache_encoded=True,
    )
    return lanes[0]


def test_terminal_victory_and_defeat_separation(monkeypatch, v80_model_cpu):
    """1 & 2: True terminal victory and defeat award signed terminal outcomes and GAE terminal=True."""
    from royalegym import make_env as real_make_env

    def make_forced_terminal_env(winner_team: int):
        class _TerminalEnvProxy:
            def __init__(self, inner):
                self._inner = inner
                self._steps = 0
                self._override_state = None

            def __getattr__(self, name):
                return getattr(self._inner, name)

            @property
            def battle_state(self):
                return self._override_state if self._override_state is not None else self._inner.battle_state

            def step(self, actions):
                obs, rew, td, trd, info = self._inner.step(actions)
                self._steps += 1
                if self._steps >= 4:
                    st = self._inner.battle_state
                    p0 = SimpleNamespace(
                        team=0, elixir_milli=st.players[0].elixir_milli,
                        hand=st.players[0].hand, next_card=st.players[0].next_card,
                        deck=st.players[0].deck,
                        crowns=1 if winner_team == 0 else 0,
                        tower_hp=[4824, 3052, 3052] if winner_team == 0 else [4824, 0, 3052],
                        tower_max_hp=st.players[0].tower_max_hp,
                        king_active=st.players[0].king_active,
                    )
                    p1 = SimpleNamespace(
                        team=1, elixir_milli=st.players[1].elixir_milli,
                        hand=st.players[1].hand, next_card=st.players[1].next_card,
                        deck=st.players[1].deck,
                        crowns=1 if winner_team == 1 else 0,
                        tower_hp=[4824, 3052, 3052] if winner_team == 1 else [4824, 0, 3052],
                        tower_max_hp=st.players[1].tower_max_hp,
                        king_active=st.players[1].king_active,
                    )
                    self._override_state = SimpleNamespace(
                        tick=st.tick,
                        overtime=st.overtime,
                        game_over=True,
                        winner=winner_team,
                        players=[p0, p1],
                        entities=st.entities,
                    )
                    td = {"blue": True, "red": True}
                    trd = {"blue": False, "red": False}
                return obs, rew, td, trd, info

        def _factory(**kwargs):
            return _TerminalEnvProxy(real_make_env(**kwargs))

        return _factory

    # 1. True terminal victory (seat 0 wins)
    monkeypatch.setattr("royalegym.make_env", make_forced_terminal_env(winner_team=0))
    win_lane = fe._lockstep_games(
        v80_model_cpu,
        agent_mode="sample",
        agent_gate_bias=1.5,
        capture=True,
        opp_models={"v80": v80_model_cpu},
        specs=[{
            "policy_key": "v80",
            "deck_pair": [list(fe.HOG_DECK_NAMES), list(fe.HOG_DECK_NAMES)],
            "seat": 0,
            "seed": 101,
            "opp_kind": "v80",
            "dname": "hog_mirror",
        }],
        device="cpu",
        decision_ms=250,
        max_steps=20,
    )[0]
    assert win_lane["term"] is True
    assert win_lane["trunc"] is False
    assert win_lane["interrupted"] is False
    assert win_lane["end_reason"] == "terminated"
    assert win_lane["won"] == 1
    assert win_lane["crowns"] == [1, 0]
    assert win_lane["rewards"][-1] > 1.0  # +1.0 win + 0.3 crown diff (+ step_r)

    win_ep = fe.episodes_from_lanes([win_lane])[0]
    win_gae = fe.prepare_episode_gae(win_ep, model=v80_model_cpu, device="cpu")
    assert win_gae["status"] == "terminated"
    assert win_gae["bootstrap_value"] is None
    assert math.isclose(float(win_gae["ret"][-1]), win_ep["rewards"][-1], rel_tol=1e-6, abs_tol=1e-6)

    # 2. True terminal defeat (seat 0 loses)
    monkeypatch.setattr("royalegym.make_env", make_forced_terminal_env(winner_team=1))
    loss_lane = fe._lockstep_games(
        v80_model_cpu,
        agent_mode="sample",
        agent_gate_bias=1.5,
        capture=True,
        opp_models={"v80": v80_model_cpu},
        specs=[{
            "policy_key": "v80",
            "deck_pair": [list(fe.HOG_DECK_NAMES), list(fe.HOG_DECK_NAMES)],
            "seat": 0,
            "seed": 102,
            "opp_kind": "v80",
            "dname": "hog_mirror",
        }],
        device="cpu",
        decision_ms=250,
        max_steps=20,
    )[0]
    assert loss_lane["term"] is True
    assert loss_lane["trunc"] is False
    assert loss_lane["end_reason"] == "terminated"
    assert loss_lane["won"] == 0
    assert loss_lane["crowns"] == [0, 1]
    assert loss_lane["rewards"][-1] < -1.0  # -1.0 loss - 0.3 crown diff (+ step_r)

    loss_ep = fe.episodes_from_lanes([loss_lane])[0]
    loss_gae = fe.prepare_episode_gae(loss_ep, model=v80_model_cpu, device="cpu")
    assert loss_gae["status"] == "terminated"
    assert math.isclose(float(loss_gae["ret"][-1]), loss_ep["rewards"][-1], rel_tol=1e-6, abs_tol=1e-6)


def test_truncation_no_terminal_reward_and_bootstrap(v80_model_cpu):
    """3 & 4: Time-limit truncation adds NO terminal outcome reward and bootstraps V(s_T)."""
    lane = _capture_short_episode(v80_model_cpu, max_steps=8, decision_ms=250, seed=555)
    assert lane["term"] is False
    assert lane["trunc"] is True
    assert lane["interrupted"] is False
    assert lane["end_reason"] == "truncated"
    assert lane["won"] == -1
    assert lane["steps"] == 8
    # No terminal +/-1.0 or +/-0.3*(cm-co) reward added; step reward is clamped in [-0.1, 0.1].
    assert -0.1 - 1e-6 <= lane["rewards"][-1] <= 0.1 + 1e-6
    assert lane["final_batch"] is not None
    assert lane["final_state"] is not None
    assert lane["bootstrap_value"] is not None and math.isfinite(lane["bootstrap_value"])

    ep = fe.episodes_from_lanes([lane])[0]
    expected_v = fe.compute_bootstrap_value(v80_model_cpu, ep, "cpu")
    assert math.isclose(expected_v, lane["bootstrap_value"], rel_tol=1e-5, abs_tol=1e-5)

    gae_res = fe.prepare_episode_gae(ep, model=v80_model_cpu, device="cpu", gamma=0.9997, lam=0.98)
    assert gae_res["status"] == "truncated"
    assert math.isclose(gae_res["bootstrap_value"], expected_v, rel_tol=1e-6, abs_tol=1e-6)
    # Last return must equal r_{T-1} + gamma * V(s_T) (NOT r_{T-1} + 0).
    expected_last_ret = ep["rewards"][-1] + 0.9997 * expected_v
    assert math.isclose(float(gae_res["ret"][-1]), expected_last_ret, rel_tol=1e-5, abs_tol=1e-5)


def test_process_interruption_is_separated_from_truncation_and_termination(v80_model_cpu):
    """Interrupted episodes must never be treated as terminal or zero-bootstrap truncated."""
    lane = _capture_short_episode(v80_model_cpu, max_steps=6, decision_ms=250, seed=777)
    ep_int = fe.episodes_from_lanes([lane])[0]
    ep_int["term"] = False
    ep_int["trunc"] = False
    ep_int["interrupted"] = True
    ep_int["end_reason"] = "interrupted"

    gae_res = fe.prepare_episode_gae(ep_int, model=v80_model_cpu, device="cpu")
    assert gae_res["status"] == "interrupted"
    assert gae_res["adv"] is None

    # Also ensure missing both term and trunc defaults to interrupted (never silent zero bootstrap).
    ep_ambig = dict(ep_int)
    ep_ambig["interrupted"] = False
    ep_ambig["end_reason"] = None
    assert fe.prepare_episode_gae(ep_ambig, model=v80_model_cpu, device="cpu")["status"] == "interrupted"


def test_cadence_max_steps_explicit_and_sufficient():
    """Cadence step limits account for 180s reg + 120s OT + tiebreaker headroom."""
    # 1220 @ 250ms is 305s (6100 ticks), which falls short of royalesim tiebreaker (~307.4s / 6148 ticks).
    assert 1220 * 0.25 == 305.0
    s250 = fe.max_steps_for_cadence(250)
    s500 = fe.max_steps_for_cadence(500)
    assert s250 == 1260  # 315s -> 6300 ticks, clears 6148 tiebreaker ticks
    assert s500 == 630   # 315s -> exact same physical time budget at 500ms
    assert s250 * 250 == s500 * 500


def test_gae_scaling_250ms_and_500ms():
    """5 & 6: Numerical verification of time-scaled gamma_dt and lambda_dt at 250ms and 500ms."""
    gamma_base, lam_base = 0.9997, 0.98
    rewards = [0.1, -0.2, 0.3]
    values = [0.4, 0.5, 0.6]
    bootstrap = 0.8

    def _manual_gae_truncated(r, v, v_boot, g, l):
        T = len(r)
        nv = v[1:] + [v_boot]
        deltas = [r[t] + g * nv[t] - v[t] for t in range(T)]
        adv = [0.0] * T
        running = 0.0
        for t in range(T - 1, -1, -1):
            # trace_continues is 0 at T-1 (truncated) and 1 before that
            cont = 0.0 if t == T - 1 else 1.0
            running = deltas[t] + g * l * cont * running
            adv[t] = running
        ret = [adv[t] + v[t] for t in range(T)]
        return adv, ret

    # 250 ms
    g250, l250 = fe.scale_gae_params(gamma_base, lam_base, 250)
    assert math.isclose(g250, 0.9997, rel_tol=1e-12)
    assert math.isclose(l250, 0.98, rel_tol=1e-12)
    ep250 = {
        "trajectory": [{"value": v} for v in values],
        "rewards": rewards,
        "term": False,
        "trunc": True,
        "bootstrap_value": bootstrap,
        "decision_ms": 250,
    }
    res250 = fe.prepare_episode_gae(ep250, gamma=gamma_base, lam=lam_base)
    exp_adv250, exp_ret250 = _manual_gae_truncated(rewards, values, bootstrap, g250, l250)
    assert torch.allclose(res250["adv"], torch.tensor(exp_adv250, dtype=torch.float32), atol=1e-6)
    assert torch.allclose(res250["ret"], torch.tensor(exp_ret250, dtype=torch.float32), atol=1e-6)

    # 500 ms
    g500, l500 = fe.scale_gae_params(gamma_base, lam_base, 500)
    assert math.isclose(g500, 0.9997 ** 2, rel_tol=1e-12)
    assert math.isclose(l500, 0.98 ** 2, rel_tol=1e-12)
    ep500 = dict(ep250, decision_ms=500)
    res500 = fe.prepare_episode_gae(ep500, gamma=gamma_base, lam=lam_base)
    exp_adv500, exp_ret500 = _manual_gae_truncated(rewards, values, bootstrap, g500, l500)
    assert torch.allclose(res500["adv"], torch.tensor(exp_adv500, dtype=torch.float32), atol=1e-6)
    assert torch.allclose(res500["ret"], torch.tensor(exp_ret500, dtype=torch.float32), atol=1e-6)
    assert not torch.allclose(res250["adv"], res500["adv"], atol=1e-4)


def test_optimizer_state_preserving_rollback():
    """7: Rollback restores weights AND Adam moments (step, exp_avg, exp_avg_sq) without clearing."""
    model = fe.load_model("cpu")
    fe.attach_detached_value(model)
    fe.freeze_trunk(model)
    actor_params = [p for n, p in model.named_parameters() if fe.is_head_param(n) and not fe.is_value_param(n)]
    value_params = [p for n, p in model.named_parameters() if fe.is_value_param(n)]
    opt_a = torch.optim.Adam(actor_params, lr=1e-4)
    opt_c = torch.optim.Adam(value_params, lr=1e-4)

    # Populate Adam moments with 2 real steps
    for step_idx in range(2):
        opt_a.zero_grad(set_to_none=True)
        opt_c.zero_grad(set_to_none=True)
        loss = sum((p * (step_idx + 1.0)).pow(2).sum() for p in actor_params[:2] + value_params[:2])
        loss.backward()
        opt_a.step()
        opt_c.step()

    snap = fe._snapshot_params_and_opts(model, [opt_a, opt_c])
    snap_a_sd = copy.deepcopy(opt_a.state_dict())
    snap_c_sd = copy.deepcopy(opt_c.state_dict())
    snap_w = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # Bogus large step that will be rolled back
    opt_a.zero_grad(set_to_none=True)
    opt_c.zero_grad(set_to_none=True)
    bad_loss = sum((p * 50.0).sum() for p in actor_params[:2] + value_params[:2])
    bad_loss.backward()
    opt_a.step()
    opt_c.step()
    assert not torch.equal(actor_params[0].detach(), snap_w[next(n for n, p in model.named_parameters() if p is actor_params[0])])

    fe._restore_params_and_opts(model, [opt_a, opt_c], snap)

    # Weights match snapshot
    for k, v in model.state_dict().items():
        assert torch.equal(v, snap_w[k])
    # Adam state was NOT cleared and matches snapshot exactly
    assert len(opt_a.state) > 0 and len(opt_c.state) > 0
    for opt, expected_sd in ((opt_a, snap_a_sd), (opt_c, snap_c_sd)):
        restored_sd = opt.state_dict()
        assert set(restored_sd["state"].keys()) == set(expected_sd["state"].keys())
        for pid, st in expected_sd["state"].items():
            for sk, sv in st.items():
                rv = restored_sd["state"][pid][sk]
                if torch.is_tensor(sv):
                    assert torch.equal(rv, sv)
                else:
                    assert rv == sv

    # End-to-end ppo_update4 rollback path preserves Adam state too
    lane = _capture_short_episode(model, max_steps=6, decision_ms=250, seed=909)
    ep = fe.episodes_from_lanes([lane])[0]
    anchor_cache = fe._anchor_cache_from_captures([ep])
    met = fe.ppo_update4(
        model, [ep], opt_a, opt_c, anchor_cache,
        device="cpu", warmup=False, actor_params=actor_params, value_params=value_params,
        chunk=16, kl_coef=0.1, max_epochs=2, step_hard_limit=-1.0,  # force epoch-2 KL rollback
        use_cached_trunk=True,
    )
    assert met["step_kl_rollback"] == 1
    assert met["epochs_taken"] == 0
    assert len(opt_a.state) > 0
    for pid, st in snap_a_sd["state"].items():
        assert torch.equal(opt_a.state_dict()["state"][pid]["step"], st["step"])
        assert torch.equal(opt_a.state_dict()["state"][pid]["exp_avg"], st["exp_avg"])


def test_all_eight_meta_decks_load_and_run3_diversity(v80_model_cpu):
    """8: All 8 META_DECKS (incl. pekka_bridge Assassin/Ghost) resolve & reset in royalesim."""
    from royalegym import make_env

    assert len(fe.META_DECKS) == 8
    assert "Assassin" in fe.META_DECKS["pekka_bridge"]
    assert "Ghost" in fe.META_DECKS["pekka_bridge"]
    assert "Bandit" not in fe.META_DECKS["pekka_bridge"]
    assert "RoyalGhost" not in fe.META_DECKS["pekka_bridge"]

    probe = fe.InProcessBridge(v80_model_cpu, mode="argmax", device="cpu")
    try:
        decks = fe.covered_decks(probe, strict=True)
        assert set(decks.keys()) == set(fe.META_DECKS.keys())
        assert len(decks) == 8
        # Verify strict mode refuses missing cards instead of silent replacement
        orig = fe.META_DECKS["pekka_bridge"]
        fe.META_DECKS["pekka_bridge"] = ["Bandit" if c == "Assassin" else c for c in orig]
        try:
            with pytest.raises(RuntimeError, match="pekka_bridge"):
                fe.covered_decks(probe, strict=True)
        finally:
            fe.META_DECKS["pekka_bridge"] = orig
    finally:
        probe.close()

    for name, deck in decks.items():
        env = make_env(deck=[list(fe.HOG_DECK_NAMES), list(deck)], command_delay_ticks=20, decision_ms=250)
        obs, _ = env.reset(seed=123)
        assert obs is not None, f"Failed reset for {name}"
        env.close()

    # Check phase2_run3 deck diversity (no duplicate anti_spam bucket; includes pekka_bridge)
    meta_names = [n for n in run3.META_NAMES_ORDER if n in decks]
    ladder_names = [n for n in run3.ANTI_LADDER_NAMES if n in decks]
    ladder = [decks[n] for n in ladder_names]
    assert "pekka_bridge" in ladder_names
    assert len(meta_names) == 8
    specs = run3.build_specs(1, decks, meta_names, ladder, ladder_names)
    opp_kinds = {s["opp_kind"] for s in specs}
    assert "anti_spam" not in opp_kinds
    dnames = {s["dname"] for s in specs}
    assert "pekka_bridge" in dnames
    assert len(dnames) == 8


def test_frozen_trunk_unchanged_after_ppo_update(v80_model_cpu):
    """9: Frozen trunk census (12,785,315 frozen / 4,007,306 trainable) and 0.0 trunk drift."""
    model = fe.load_model("cpu")
    fe.attach_detached_value(model)
    model.train()
    counts = fe.freeze_trunk(model)
    assert counts["frozen_trunk"] == 12785315
    assert counts["trainable_heads"] == 4007306
    assert counts["actor_heads"] == 3314057
    assert counts["value_heads"] == 693249

    anchor_sd = {k: v.detach().cpu().clone() for k, v in v80_model_cpu.state_dict().items()}
    actor_params = [p for n, p in model.named_parameters() if fe.is_head_param(n) and not fe.is_value_param(n)]
    value_params = [p for n, p in model.named_parameters() if fe.is_value_param(n)]
    opt_a = torch.optim.Adam(actor_params, lr=1e-5)
    opt_c = torch.optim.Adam(value_params, lr=5e-5)

    lane = _capture_short_episode(model, max_steps=6, decision_ms=250, seed=314)
    ep = fe.episodes_from_lanes([lane])[0]
    anchor_cache = fe._anchor_cache_from_captures([ep])
    met = fe.ppo_update4(
        model, [ep], opt_a, opt_c, anchor_cache,
        device="cpu", warmup=False, actor_params=actor_params, value_params=value_params,
        chunk=16, kl_coef=0.1, max_epochs=1, use_cached_trunk=True,
    )
    assert met["nan_trips"] == 0
    assert fe.trunk_drift_vs(model, anchor_sd) == 0.0


def test_checkpoint_loads_strictly_and_matches_reference(v80_model_cpu):
    """10: Existing v80 checkpoint loads strictly and matches fresh reference load_policy_v4 outputs."""
    from native_runner.contracts import ObservationV1
    from native_runner.training.v4.policy_session import load_policy_v4
    from royalegym import make_env

    ref_loaded = load_policy_v4(fe.V80_CKPT, device="cpu")
    ref_model = ref_loaded.model
    ref_model.eval()
    ckpt_payload = torch.load(fe.V80_CKPT, map_location="cpu", weights_only=False)
    v80_model_cpu.load_state_dict(ckpt_payload["model_state_dict"], strict=True)
    v80_model_cpu.eval()

    # Build one real observation batch via InProcessBridge
    env = make_env(deck=[list(fe.HOG_DECK_NAMES), list(fe.HOG_DECK_NAMES)],
                   command_delay_ticks=20, decision_ms=250)
    env.reset(seed=42)
    bridge = fe.InProcessBridge(v80_model_cpu, mode="argmax", device="cpu")
    try:
        frame = fe.state_to_frame(env, env.battle_state, 0)
        obs_dict = fe.bridge_prepare_obs(bridge, frame, 0)
        assert obs_dict is not None
        assert fe.bridge_start(bridge, frame, 0, obs_dict)
        batch = bridge._tensorizer.tensorize(ObservationV1.from_mapping(obs_dict), validate=False)
        st = v80_model_cpu.initial_state(1, device="cpu")
        ep_start = torch.tensor([True], dtype=torch.bool)
        with torch.no_grad():
            ctx_m = v80_model_cpu.forward(batch, st, episode_start=ep_start, validate=False)
            ctx_r = ref_model.forward(batch, st, episode_start=ep_start, validate=False)
            g_m, c_m = fe.policy_head_logits(v80_model_cpu, ctx_m)
            g_r, c_r = fe.policy_head_logits(ref_model, ctx_r)
        assert torch.allclose(ctx_m.value, ctx_r.value, atol=1e-6, rtol=1e-6)
        assert torch.allclose(g_m, g_r, atol=1e-6, rtol=1e-6)
        assert torch.allclose(c_m, c_r, atol=1e-6, rtol=1e-6)
        assert torch.allclose(ctx_m.next_state.hidden, ctx_r.next_state.hidden, atol=1e-6, rtol=1e-6)
    finally:
        bridge.close()
        env.close()
