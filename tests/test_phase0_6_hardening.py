"""Phase 0.6 training integrity hardening tests (temporal GAE, draws, bootstrap, entrypoints, diagnostics)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

import hog26.finetune_everlight as fe


def _expanded_base_step_return(
    base_rewards: list[float],
    gamma_base: float,
    *,
    term: bool,
    bootstrap_v: float = 0.0,
    base_dt_ms: float = 250.0,
) -> list[float]:
    """Explicitly expand the discounted return G_t at every base time step."""
    g = float(gamma_base) ** (base_dt_ms / 250.0)
    N = len(base_rewards)
    G = [0.0] * N
    running = 0.0 if term else float(bootstrap_v)
    for j in range(N - 1, -1, -1):
        running = float(base_rewards[j]) + g * running
        G[j] = running
    return G


def _expanded_base_step_gae(
    base_rewards: list[float],
    base_values: list[float],
    gamma_base: float,
    lam_base: float,
    *,
    term: bool,
    trunc: bool,
    bootstrap_v: float = 0.0,
    base_dt_ms: float = 250.0,
) -> tuple[list[float], list[float]]:
    """Explicitly expand GAE over every uniform base time step."""
    g = float(gamma_base) ** (base_dt_ms / 250.0)
    l = float(lam_base) ** (base_dt_ms / 250.0)
    N = len(base_rewards)
    adv = [0.0] * N
    running = 0.0
    for j in range(N - 1, -1, -1):
        if j == N - 1:
            nv = 0.0 if term else float(bootstrap_v)
            nt = 0.0 if term else 1.0
            tc = 0.0 if (term or trunc) else 1.0
        else:
            nv = float(base_values[j + 1])
            nt = 1.0
            tc = 1.0
        delta = float(base_rewards[j]) + g * nt * nv - float(base_values[j])
        running = delta + g * l * tc * running
        adv[j] = running
    ret = [adv[j] + float(base_values[j]) for j in range(N)]
    return adv, ret


def test_variable_duration_single_250ms_and_500ms_transitions():
    """Single 250 ms and single 500 ms transitions use exact dt/250 scaling."""
    gamma_b, lam_b = 0.96, 0.90
    ep250 = {
        "trajectory": [{"value": 0.4}],
        "rewards": [0.25],
        "elapsed_ms": [250.0],
        "term": False,
        "trunc": True,
        "bootstrap_value": 0.8,
    }
    res250 = fe.prepare_episode_gae(ep250, gamma=gamma_b, lam=lam_b)
    assert math.isclose(float(res250["gamma_t"][0]), gamma_b, rel_tol=1e-7)
    assert math.isclose(float(res250["lambda_t"][0]), lam_b, rel_tol=1e-7)
    exp_ret250 = 0.25 + gamma_b * 0.8
    assert math.isclose(float(res250["ret"][0]), exp_ret250, rel_tol=1e-6)

    ep500 = dict(ep250, elapsed_ms=[500.0])
    res500 = fe.prepare_episode_gae(ep500, gamma=gamma_b, lam=lam_b)
    assert math.isclose(float(res500["gamma_t"][0]), gamma_b ** 2, rel_tol=1e-7)
    assert math.isclose(float(res500["lambda_t"][0]), lam_b ** 2, rel_tol=1e-7)
    exp_ret500 = 0.25 + (gamma_b ** 2) * 0.8
    assert math.isclose(float(res500["ret"][0]), exp_ret500, rel_tol=1e-6)


def test_variable_duration_consecutive_250ms_matches_expanded_gae():
    """Multiple consecutive 250 ms transitions match expanded base-step GAE exactly."""
    gamma_b, lam_b = 0.95, 0.90
    rewards = [0.1, -0.2, 0.3, 0.4]
    values = [0.2, 0.35, -0.1, 0.5]
    ep = {
        "trajectory": [{"value": v} for v in values],
        "rewards": rewards,
        "elapsed_ticks": [5, 5, 5, 5],
        "term": False,
        "trunc": True,
        "bootstrap_value": 0.6,
    }
    res = fe.prepare_episode_gae(ep, gamma=gamma_b, lam=lam_b)
    exp_adv, exp_ret = _expanded_base_step_gae(
        rewards, values, gamma_b, lam_b, term=False, trunc=True, bootstrap_v=0.6
    )
    assert torch.allclose(res["adv"], torch.tensor(exp_adv, dtype=torch.float32), atol=1e-6)
    assert torch.allclose(res["ret"], torch.tensor(exp_ret, dtype=torch.float32), atol=1e-6)


def test_500ms_transition_with_intermediate_rewards_equivalence():
    """500 ms macro-step with two 250 ms sub-rewards matches expanded 250 ms reference return & GAE."""
    gamma_b, lam_b = 0.90, 0.85
    # Underlying 250ms base steps:
    # macro 0 (500ms): base steps j=0 (r=0.2, V=0.5) and j=1 (r=0.4, Bellman-consistent V_1)
    # macro 1 (250ms): base step j=2 (r=-0.1, V=0.3), truncated -> bootstrap V_3 = 0.7
    r0, r1, r2 = 0.2, 0.4, -0.1
    v0, v2, v3 = 0.5, 0.3, 0.7
    v1_bellman = r1 + gamma_b * v2  # unrecorded intermediate state satisfies delta_1 == 0

    ep_macro = {
        "trajectory": [{"value": v0}, {"value": v2}],
        "transition_substeps": [[(0.0, r0), (250.0, r1)], [(0.0, r2)]],
        "elapsed_ms": [500.0, 250.0],
        "term": False,
        "trunc": True,
        "bootstrap_value": v3,
    }
    res_macro = fe.prepare_episode_gae(ep_macro, gamma=gamma_b, lam=lam_b)
    # Check discounted intermediate reward aggregation R_0 = r0 + gamma_b * r1
    assert math.isclose(float(res_macro["rewards"][0]), r0 + gamma_b * r1, rel_tol=1e-6)

    # Compare against expanded 3-step 250 ms GAE
    exp_adv, exp_ret = _expanded_base_step_gae(
        [r0, r1, r2], [v0, v1_bellman, v2], gamma_b, lam_b,
        term=False, trunc=True, bootstrap_v=v3,
    )
    assert math.isclose(float(res_macro["adv"][0]), exp_adv[0], rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(float(res_macro["adv"][1]), exp_adv[2], rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(float(res_macro["ret"][0]), exp_ret[0], rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(float(res_macro["ret"][1]), exp_ret[2], rel_tol=1e-6, abs_tol=1e-6)

    # For lambda=1.0 (Monte Carlo), return equivalence holds for ANY intermediate values
    res_mc = fe.prepare_episode_gae(ep_macro, gamma=gamma_b, lam=1.0)
    G = _expanded_base_step_return([r0, r1, r2], gamma_b, term=False, bootstrap_v=v3)
    assert math.isclose(float(res_mc["ret"][0]), G[0], rel_tol=1e-6)
    assert math.isclose(float(res_mc["ret"][1]), G[2], rel_tol=1e-6)


def test_irregular_intervals_queued_actions_terminal_and_truncated(monkeypatch):
    """Irregular queued intervals (e.g. 750ms, 250ms, 500ms) match expanded base-step GAE
    for both terminated and truncated episodes, and _lockstep_games records queued durations."""
    gamma_b, lam_b = 0.92, 0.88
    # Base 250 ms steps:
    # macro 0 (750 ms = 3x250 ms, e.g. 2 queued sub-steps): r=(0.1, 0.2, 0.3)
    # macro 1 (250 ms): r=(0.4,)
    # macro 2 (500 ms = 2x250 ms): r=(-0.2, 1.5 terminal or 0.5 truncated)
    for term_mode in (True, False):
        r_base = [0.1, 0.2, 0.3, 0.4, -0.2, 1.5 if term_mode else 0.5]
        v_macro = [0.3, 0.6, 0.2]
        v_boot = 0.0 if term_mode else 0.9
        # Bellman-consistent intermediate values for the expanded 6-step reference
        v5 = r_base[5] + (0.0 if term_mode else gamma_b * v_boot)
        v2 = r_base[2] + gamma_b * v_macro[1]
        v1 = r_base[1] + gamma_b * v2
        v_base = [v_macro[0], v1, v2, v_macro[1], v_macro[2], v5]

        ep = {
            "trajectory": [{"value": v} for v in v_macro],
            "transition_substeps": [
                [(0.0, r_base[0]), (250.0, r_base[1]), (500.0, r_base[2])],
                [(0.0, r_base[3])],
                [(0.0, r_base[4]), (250.0, r_base[5])],
            ],
            "elapsed_ms": [750.0, 250.0, 500.0],
            "term": term_mode,
            "trunc": not term_mode,
            "bootstrap_value": None if term_mode else v_boot,
        }
        res = fe.prepare_episode_gae(ep, gamma=gamma_b, lam=lam_b)
        exp_adv, exp_ret = _expanded_base_step_gae(
            r_base, v_base, gamma_b, lam_b,
            term=term_mode, trunc=not term_mode, bootstrap_v=v_boot,
        )
        assert math.isclose(float(res["adv"][0]), exp_adv[0], rel_tol=1e-6, abs_tol=1e-6)
        assert math.isclose(float(res["adv"][1]), exp_adv[3], rel_tol=1e-6, abs_tol=1e-6)
        assert math.isclose(float(res["adv"][2]), exp_adv[4], rel_tol=1e-6, abs_tol=1e-6)

        # Lambda=1.0 exact return equivalence
        res_mc = fe.prepare_episode_gae(ep, gamma=gamma_b, lam=1.0)
        G = _expanded_base_step_return(r_base, gamma_b, term=term_mode, bootstrap_v=v_boot)
        assert math.isclose(float(res_mc["ret"][0]), G[0], rel_tol=1e-6)
        assert math.isclose(float(res_mc["ret"][1]), G[3], rel_tol=1e-6)
        assert math.isclose(float(res_mc["ret"][2]), G[4], rel_tol=1e-6)

    # Also verify _lockstep_games records elapsed_ticks/elapsed_ms when a queued action skips capture
    from royalegym import make_env as real_make_env

    class _QueuedOncePolicy:
        def __init__(self, real_policy):
            self._real = real_policy
            self._step = 0

        def register(self, lane, bridge):
            self._real.register(lane, bridge)

        def unregister(self, lane):
            self._real.unregister(lane)

        def evaluate_value(self, batch_t, state_t, *, episode_start=False):
            return self._real.evaluate_value(batch_t, state_t, episode_start=episode_start)

        def decide(self, items):
            out = self._real.decide(items)
            if self._step == 0 and items:
                lane_id, _frame, _team, _obs = items[0]
                bridge = self._real.bridges[lane_id]
                # Inject a queued second action so step 1 pops without calling decide()
                bridge._queued.append({
                    "hand_slot": 0, "grid": (8, 20),
                    "card_id": 26000021, "card_name": "HogRider",
                })
            self._step += 1
            return out

    model = fe.load_model("cpu")
    model.eval()
    orig_bp = fe.BatchedPolicy

    def _patched_bp(*args, **kwargs):
        bp = orig_bp(*args, **kwargs)
        if kwargs.get("capture"):
            return _QueuedOncePolicy(bp)
        return bp

    monkeypatch.setattr(fe, "BatchedPolicy", _patched_bp)
    lanes = fe._lockstep_games(
        model, agent_mode="sample", agent_gate_bias=1.5, capture=True,
        opp_models={"v80": model},
        specs=[{
            "policy_key": "v80",
            "deck_pair": [list(fe.HOG_DECK_NAMES), list(fe.HOG_DECK_NAMES)],
            "seat": 0, "seed": 2026, "opp_kind": "v80", "dname": "hog_mirror",
            "decision_ms": 250, "max_steps": 4,
        }],
        device="cpu", decision_ms=250, max_steps=4,
    )
    ep_real = fe.episodes_from_lanes(lanes)[0]
    assert ep_real["steps"] == 4
    assert len(ep_real["trajectory"]) == 3  # step 1 popped from _queued -> skipped capture
    assert ep_real["elapsed_ticks"] == [10, 5, 5]  # 500 ms first macro-transition, then 250 ms, 250 ms
    assert ep_real["elapsed_ms"] == [500.0, 250.0, 250.0]
    assert len(ep_real["transition_substeps"][0]) == 2
    assert ep_real["transition_substeps"][0][0][0] == 0.0
    assert ep_real["transition_substeps"][0][1][0] == 250.0


def test_three_way_terminal_outcomes_win_loss_and_draw(monkeypatch):
    """Winner 0, Winner 1, and simultaneous draw (winner 2) produce exact 3-way outcomes."""
    from royalegym import make_env as real_make_env

    model = fe.load_model("cpu")
    model.eval()

    def run_forced(winner_val: int, seat: int = 0):
        class _Proxy:
            def __init__(self, inner):
                self._inner = inner
                self._steps = 0
                self._ov = None

            def __getattr__(self, name):
                return getattr(self._inner, name)

            @property
            def battle_state(self):
                return self._ov if self._ov is not None else self._inner.battle_state

            def step(self, actions):
                obs, rew, td, trd, info = self._inner.step(actions)
                self._steps += 1
                if self._steps >= 3:
                    st = self._inner.battle_state
                    hp0 = [4824, 3052, 3052] if winner_val == 0 else ([4824, 0, 3052] if winner_val == 1 else [4824, 0, 3052])
                    hp1 = [4824, 3052, 3052] if winner_val == 1 else ([4824, 0, 3052] if winner_val == 0 else [4824, 0, 3052])
                    c0 = 1 if winner_val in (0, 2) else 0
                    c1 = 1 if winner_val in (1, 2) else 0
                    p0 = SimpleNamespace(
                        team=0, elixir_milli=st.players[0].elixir_milli,
                        hand=st.players[0].hand, next_card=st.players[0].next_card,
                        deck=st.players[0].deck, crowns=c0, tower_hp=hp0,
                        tower_max_hp=st.players[0].tower_max_hp,
                        king_active=st.players[0].king_active,
                    )
                    p1 = SimpleNamespace(
                        team=1, elixir_milli=st.players[1].elixir_milli,
                        hand=st.players[1].hand, next_card=st.players[1].next_card,
                        deck=st.players[1].deck, crowns=c1, tower_hp=hp1,
                        tower_max_hp=st.players[1].tower_max_hp,
                        king_active=st.players[1].king_active,
                    )
                    self._ov = SimpleNamespace(
                        tick=st.tick, overtime=st.overtime, game_over=True,
                        winner=winner_val, players=[p0, p1], entities=st.entities,
                    )
                    td = {"blue": True, "red": True}
                    trd = {"blue": False, "red": False}
                return obs, rew, td, trd, info

        monkeypatch.setattr("royalegym.make_env", lambda **kw: _Proxy(real_make_env(**kw)))
        return fe._lockstep_games(
            model, agent_mode="sample", agent_gate_bias=1.5, capture=True,
            opp_models={"v80": model},
            specs=[{
                "policy_key": "v80",
                "deck_pair": [list(fe.HOG_DECK_NAMES), list(fe.HOG_DECK_NAMES)],
                "seat": seat, "seed": 400 + winner_val, "opp_kind": "v80", "dname": "hog_mirror",
            }],
            device="cpu", decision_ms=250, max_steps=10,
        )[0]

    # 1. Winner 0 (agent seat 0 wins)
    w0 = run_forced(0, seat=0)
    assert type(w0["won"]) is int and w0["won"] == 1
    assert w0["outcome"] == "win"
    assert w0["rewards"][-1] > 1.0

    # 2. Winner 1 (agent seat 0 loses)
    w1 = run_forced(1, seat=0)
    assert type(w1["won"]) is int and w1["won"] == 0
    assert w1["outcome"] == "loss"
    assert w1["rewards"][-1] < -1.0

    # 3. Simultaneous draw (winner == 2): equal towers & crowns -> base 0.0, NEVER -1.0
    w2 = run_forced(2, seat=0)
    assert type(w2["won"]) is int and w2["won"] == -1
    assert w2["outcome"] == "draw"
    assert w2["end_reason"] == "terminated"
    # With equal tower HP and crowns, terminal reward is 0.0 (only bounded step_r in [-0.1, 0.1])
    assert -0.25 <= w2["rewards"][-1] <= 0.25
    assert w2["rewards"][-1] > -0.5

    # Also verify seat=1 symmetry and run_episode agreement on winner == 2
    w0_s1 = run_forced(0, seat=1)
    assert w0_s1["won"] == 0 and w0_s1["outcome"] == "loss" and w0_s1["rewards"][-1] < -1.0
    w2_s1 = run_forced(2, seat=1)
    assert w2_s1["won"] == -1 and w2_s1["outcome"] == "draw"
    assert -0.25 <= w2_s1["rewards"][-1] <= 0.25

    import royalegym
    env = royalegym.make_env(
        deck=[list(fe.HOG_DECK_NAMES), list(fe.HOG_DECK_NAMES)],
        command_delay_ticks=20, decision_ms=250,
    )
    try:
        ab = fe.InProcessBridge(model, mode="sample", capture=False, device="cpu")
        ob = fe.InProcessBridge(model, mode="argmax", gate_bias=1.5, device="cpu")
        ep_draw = fe.run_episode(env, ab, fe.Opponent("v80", bridge=ob), 0, 402, capture=False)
        assert ep_draw["won"] == -1 and ep_draw["outcome"] == "draw"
        assert -0.25 <= ep_draw["rewards"][-1] <= 0.25
        ab.close(); ob.close()
    finally:
        env.close()

    # Verify compute_terminal_outcome preserves tower/crown tiebreak on draw
    draw_state = SimpleNamespace(
        winner=2,
        players=[
            SimpleNamespace(crowns=2, tower_hp=[4000, 1000, 0]),
            SimpleNamespace(crowns=1, tower_hp=[4000, 0, 0]),
        ],
    )
    out_draw = fe.compute_terminal_outcome(draw_state, seat=0)
    assert out_draw["won"] == -1 and out_draw["outcome"] == "draw"
    assert out_draw["base_reward"] == 0.0
    expected_tb = (5000 - 4000) / 20000.0 + 0.3 * (2 - 1)
    assert math.isclose(out_draw["terminal_reward"], expected_tb, rel_tol=1e-7)
