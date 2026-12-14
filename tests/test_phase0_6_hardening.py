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



def test_recurrent_bootstrap_alignment_deterministic_double_and_real_model():
    """Controlled deterministic recurrent double + real v80 model prove 1-step state lag
    and reset state produce wrong bootstrap values, while synchronized state matches (T+1) replay."""

    class _DetRecurrentModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor([1.0]))

        def initial_state(self, batch_size: int, device: torch.device | str = "cpu"):
            return fe.RecurrentPolicyStateV4(
                hidden=torch.zeros((batch_size, 1), dtype=torch.float32, device=device),
                cell=torch.zeros((batch_size, 1), dtype=torch.float32, device=device),
            )

        def forward(self, batch, state, *, episode_start=None, validate=True):
            keep = (~episode_start).unsqueeze(-1).float() if episode_start is not None else 1.0
            h_in = state.hidden.float() * keep
            # Deterministic recurrence: h_next = 2.0 * h_in + batch.x
            h_next = 2.0 * h_in + batch.x.float()
            c_next = state.cell.float() * keep + 1.0
            val = h_next.sum(dim=-1)
            return SimpleNamespace(
                value=val,
                next_state=fe.RecurrentPolicyStateV4(hidden=h_next, cell=c_next),
                encoded=None,
            )

    class _FakeBatch:
        def __init__(self, x_val: float):
            self.x = torch.tensor([[x_val]], dtype=torch.float32)

        def to(self, device):
            return self

    det_model = _DetRecurrentModel()
    xs = [1.0, 2.0, 3.0]
    x_T = 5.0
    st = det_model.initial_state(1)
    traj = []
    for idx, x in enumerate(xs):
        ep_start = idx == 0
        ctx = det_model.forward(_FakeBatch(x), st, episode_start=torch.tensor([ep_start]))
        traj.append({
            "value": float(ctx.value[0]),
            "state_pre": st,
            "hidden_next": ctx.next_state.hidden.clone(),
            "cell_next": ctx.next_state.cell.clone(),
            "episode_start": ep_start,
        })
        st = ctx.next_state
    # Expected states: h_0 = 1, h_1 = 2*1+2 = 4, h_2 = 2*4+3 = 11, h_3 = 2*11+5 = 27
    expected_v_T = 27.0
    ep_det = {
        "trajectory": traj,
        "rewards": [0.0, 0.0, 0.0],
        "term": False,
        "trunc": True,
        "final_batch": _FakeBatch(x_T),
        "final_state": st,  # h_2 = 11
        "final_first": False,
    }
    assert math.isclose(fe.compute_bootstrap_value(det_model, ep_det, "cpu"), expected_v_T, rel_tol=1e-7)

    # Lagged state (state_pre of last step = h_1 = 4 -> V = 2*4 + 5 = 13 != 27)
    ep_lag = dict(ep_det, final_state=traj[-1]["state_pre"])
    assert math.isclose(fe.compute_bootstrap_value(det_model, ep_lag, "cpu"), 13.0, rel_tol=1e-7)

    # Reset state (final_first=True -> V = 2*0 + 5 = 5 != 27)
    ep_rst = dict(ep_det, final_first=True)
    assert math.isclose(fe.compute_bootstrap_value(det_model, ep_rst, "cpu"), 5.0, rel_tol=1e-7)

    # Now verify real v80 model on a truncated _lockstep_games episode vs explicit (T+1) replay
    v80 = fe.load_model("cpu")
    v80.eval()
    lanes = fe._lockstep_games(
        v80, agent_mode="sample", agent_gate_bias=1.5, capture=True,
        opp_models={"v80": v80},
        specs=[{
            "policy_key": "v80",
            "deck_pair": [list(fe.HOG_DECK_NAMES), list(fe.HOG_DECK_NAMES)],
            "seat": 0, "seed": 1337, "opp_kind": "v80", "dname": "hog_mirror",
            "decision_ms": 250, "max_steps": 6,
        }],
        device="cpu", decision_ms=250, max_steps=6,
    )
    ep_real = fe.episodes_from_lanes(lanes)[0]
    assert ep_real["trunc"] is True and ep_real["final_first"] is False
    st_r = v80.initial_state(1, device="cpu")
    with torch.no_grad():
        for step_rec in ep_real["trajectory"]:
            ctx_r = v80.forward(
                step_rec["batch"], st_r,
                episode_start=torch.tensor([bool(step_rec["episode_start"])], dtype=torch.bool),
                validate=False,
            )
            assert math.isclose(float(ctx_r.value[0]), step_rec["value"], rel_tol=1e-5, abs_tol=1e-5)
            st_r = ctx_r.next_state
        ctx_final = v80.forward(
            ep_real["final_batch"], st_r,
            episode_start=torch.tensor([False], dtype=torch.bool), validate=False,
        )
        v_true_real = float(ctx_final.value[0])
    assert math.isclose(fe.compute_bootstrap_value(v80, ep_real, "cpu"), v_true_real, rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(ep_real["bootstrap_value"], v_true_real, rel_tol=1e-5, abs_tol=1e-5)
    assert torch.allclose(ep_real["final_state"].hidden, st_r.hidden, atol=1e-6)
    assert torch.allclose(ep_real["final_state"].cell, st_r.cell, atol=1e-6)


def test_missing_recurrent_state_raises_value_error():
    """Truncated episode with final_batch lacking final_state and hidden_next must raise ValueError."""
    v80 = fe.load_model("cpu")
    v80.eval()
    ep_missing = {
        "trajectory": [{"value": 0.1}],  # no hidden_next / cell_next
        "rewards": [0.0],
        "term": False,
        "trunc": True,
        "final_batch": object(),
        "final_state": None,
        "final_first": False,
    }
    with pytest.raises(ValueError, match="refusing silent zero recurrent initialization"):
        fe.compute_bootstrap_value(v80, ep_missing, "cpu")

    bp = fe.BatchedPolicy(v80, device="cpu", mode="argmax")
    with pytest.raises(ValueError, match="refusing silent zero state"):
        bp.evaluate_value(SimpleNamespace(to=lambda _d: None), None)


def test_deprecated_entrypoints_refuse_before_checkpoint_or_env(monkeypatch):
    """Every deprecated CLI and PPO function fails loudly before loading checkpoints or envs."""
    import subprocess
    import sys
    import hog26.phase2_run2 as run2

    def _forbid(*_args, **_kwargs):
        raise AssertionError("Deprecated entrypoint must fail before loading models/checkpoints/envs")

    monkeypatch.setattr(fe, "load_model", _forbid)
    monkeypatch.setattr(torch, "load", _forbid)
    monkeypatch.setattr("royalegym.make_env", _forbid)

    for fn_call in (
        lambda: fe.ppo_update(None, None, [], None, device="cpu"),
        lambda: fe.ppo_update2(None, None, [], None, device="cpu"),
        lambda: fe.ppo_update3(None, [], None, None, None, device="cpu", warmup=True, actor_params=[], value_params=[]),
        lambda: fe.smoke(SimpleNamespace(device="cpu")),
        lambda: fe.smoke2(SimpleNamespace(device="cpu")),
        lambda: fe.smoke3(SimpleNamespace(device="cpu")),
        lambda: fe.smoke4(SimpleNamespace(device="cpu", overnight=False)),
        lambda: fe.smoke4(SimpleNamespace(device="cpu", overnight=True)),
    ):
        with pytest.raises(RuntimeError, match="Deprecated"):
            fn_call()

    with pytest.raises(SystemExit) as exc_r2:
        run2.main()
    assert "Deprecated" in str(exc_r2.value)

    for cmd in ("smoke", "smoke2", "smoke3", "smoke4", "overnight"):
        monkeypatch.setattr(sys, "argv", ["hog26.finetune_everlight", cmd])
        with pytest.raises(SystemExit) as exc_cli:
            fe.main()
        assert "Deprecated" in str(exc_cli.value)

    # Also verify CLI subprocess refusal for phase2_run2 and smoke4 (fast, no checkpoint/env)
    cp = subprocess.run(
        [sys.executable, "-m", "hog26.phase2_run2"],
        cwd=str(fe.ROOT), capture_output=True, text=True, timeout=30,
    )
    assert cp.returncode != 0 and "Deprecated" in (cp.stdout + cp.stderr)


def test_bootstrap_fp32_and_fp16_precision_consistency():
    """Captured and recomputed bootstrap values agree identically under both FP32 and FP16 trunk autocast."""
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")

    for dev in devices:
        model = fe.load_model(dev)
        model.eval()
        for t_dtype in (None, "fp16"):
            lanes = fe._lockstep_games(
                model, agent_mode="sample", agent_gate_bias=1.5, capture=True,
                opp_models={"v80": model},
                specs=[{
                    "policy_key": "v80",
                    "deck_pair": [list(fe.HOG_DECK_NAMES), list(fe.HOG_DECK_NAMES)],
                    "seat": 0, "seed": 2222, "opp_kind": "v80", "dname": "hog_mirror",
                    "decision_ms": 250, "max_steps": 6,
                }],
                device=dev, decision_ms=250, max_steps=6, trunk_dtype=t_dtype,
            )
            ep = fe.episodes_from_lanes(lanes)[0]
            assert ep["trunk_dtype"] == t_dtype
            recomputed = fe.compute_bootstrap_value(model, ep, dev)
            assert math.isclose(recomputed, ep["bootstrap_value"], rel_tol=1e-5, abs_tol=1e-5)
            gae_res = fe.prepare_episode_gae(ep, model=model, device=dev)
            assert math.isclose(gae_res["bootstrap_value"], ep["bootstrap_value"], rel_tol=1e-5, abs_tol=1e-5)


def test_diagnostics_grad_norms_failed_steps_and_pooled_ev():
    """Verify separated actor/critic/LSTM grad norms, non-finite accounting, KL fields, and pooled EV."""
    model = fe.load_model("cpu")
    fe.attach_detached_value(model)
    fe.freeze_trunk(model)
    model.train()
    actor_params = [p for n, p in model.named_parameters() if fe.is_head_param(n) and not fe.is_value_param(n)]
    value_params = [p for n, p in model.named_parameters() if fe.is_value_param(n)]
    opt_a = torch.optim.Adam(actor_params, lr=1e-5)
    opt_c = torch.optim.Adam(value_params, lr=5e-5)

    lanes = fe._lockstep_games(
        model, agent_mode="sample", agent_gate_bias=1.5, capture=True,
        opp_models={"v80": model},
        specs=[{
            "policy_key": "v80",
            "deck_pair": [list(fe.HOG_DECK_NAMES), list(fe.HOG_DECK_NAMES)],
            "seat": 0, "seed": 888, "opp_kind": "v80", "dname": "hog_mirror",
            "decision_ms": 250, "max_steps": 60,
        }],
        device="cpu", decision_ms=250, max_steps=60,
        anchor_model=model, anchor_shared=True, cache_encoded=True,
    )
    ep = fe.episodes_from_lanes(lanes)[0]
    assert any(t["act"] for t in ep["trajectory"])
    anchor_cache = fe._anchor_cache_from_captures([ep])

    met = fe.ppo_update4(
        model, [ep], opt_a, opt_c, anchor_cache,
        device="cpu", warmup=False, actor_params=actor_params, value_params=value_params,
        chunk=128, kl_coef=0.1, max_epochs=2, use_cached_trunk=True,
    )
    assert met["actor_grad_norm"] > 0.0
    assert met["critic_grad_norm"] >= 0.0
    assert met["lstm_grad_norm"] == 0.0  # trunk frozen
    assert met["non_finite_grad_events"] == 0
    assert met["failed_optimizer_steps"] == 0
    assert met["rollback_events"] == 0
    for key in (
        "epoch1_step_gate_kl", "epoch1_step_cand_kl", "epoch1_step_target_kl", "epoch1_step_continue_kl",
        "epoch2_step_gate_kl", "epoch2_step_cand_kl", "epoch2_step_target_kl", "epoch2_step_continue_kl",
        "step_gate_kl", "step_cand_kl", "step_target_kl", "step_continue_kl",
        "anchor_gate_kl", "anchor_cand_kl", "anchor_target_kl", "anchor_continue_kl",
        "explained_variance_per_ep_mean", "explained_variance_pooled",
    ):
        assert key in met

    # Force a non-finite gradient on Epoch 1 via hook on a trainable actor head param -> verify rollback & accounting
    gate_param = next(p for n, p in model.named_parameters() if n.startswith("gate_head.") and p.requires_grad)
    bad_handle = gate_param.register_hook(lambda g: torch.full_like(g, float("nan")))
    try:
        met_nan = fe.ppo_update4(
            model, [ep], opt_a, opt_c, anchor_cache,
            device="cpu", warmup=False, actor_params=actor_params, value_params=value_params,
            chunk=128, kl_coef=0.1, max_epochs=2, use_cached_trunk=True,
        )
    finally:
        bad_handle.remove()
    assert met_nan["non_finite_grad_events"] == 1
    assert met_nan["failed_optimizer_steps"] >= 1
    assert met_nan["nan_rollback"] == 1
    assert met_nan["rollback_events"] == 1
    assert met_nan["epochs_taken"] == 0

    # Negative EV must stay negative in ppo_update4 (not clamped)
    ep_neg = dict(ep)
    ep_neg["trajectory"] = [dict(t, value=-5.0 * (i % 2) + 5.0) for i, t in enumerate(ep["trajectory"])]
    met_neg = fe.ppo_update4(
        model, [ep_neg], opt_a, opt_c, anchor_cache,
        device="cpu", warmup=True, actor_params=actor_params, value_params=value_params,
        chunk=16, kl_coef=0.1,
    )
    assert met_neg["explained_variance"] < 0.0
    assert met_neg["explained_variance_pooled"] is not None and met_neg["explained_variance_pooled"] < 0.0


def test_pooled_ev_near_zero_variance_epoch2_failure_and_lstm_grad_norm():
    """Verify pooled EV numerical formula, near-zero variance guard, epoch-2 grad failure, and LSTM grad norm."""
    model = fe.load_model("cpu")
    fe.attach_detached_value(model)
    fe.freeze_trunk(model)
    model.train()
    actor_params = [p for n, p in model.named_parameters() if fe.is_head_param(n) and not fe.is_value_param(n)]
    value_params = [p for n, p in model.named_parameters() if fe.is_value_param(n)]
    opt_a = torch.optim.Adam(actor_params, lr=1e-5)
    opt_c = torch.optim.Adam(value_params, lr=5e-5)

    lanes = fe._lockstep_games(
        model, agent_mode="sample", agent_gate_bias=1.5, capture=True,
        opp_models={"v80": model},
        specs=[{
            "policy_key": "v80",
            "deck_pair": [list(fe.HOG_DECK_NAMES), list(fe.HOG_DECK_NAMES)],
            "seat": 0, "seed": 888, "opp_kind": "v80", "dname": "hog_mirror",
            "decision_ms": 250, "max_steps": 40,
        }],
        device="cpu", decision_ms=250, max_steps=40,
        anchor_model=model, anchor_shared=True, cache_encoded=True,
    )
    ep = fe.episodes_from_lanes(lanes)[0]
    assert any(t["act"] for t in ep["trajectory"])
    anchor_cache = fe._anchor_cache_from_captures([ep])

    # 1. Near-zero target variance across rollout -> pooled_ret_var_near_zero=True, explained_variance_pooled=None
    ep_zero = {
        "trajectory": [dict(t, value=0.0) for t in ep["trajectory"]],
        "rewards": [0.0] * len(ep["trajectory"]),
        "term": True, "trunc": False, "decision_ms": 250,
    }
    met_zero = fe.ppo_update4(
        model, [ep_zero], opt_a, opt_c, anchor_cache,
        device="cpu", warmup=True, actor_params=actor_params, value_params=value_params,
        chunk=16,
    )
    assert met_zero["pooled_ret_var_near_zero"] is True
    assert met_zero["explained_variance_pooled"] is None

    # 2. Pooled EV differs from unweighted per-ep EV on unequal-length episodes and matches exact formula
    ep_a = {
        "trajectory": [dict(ep["trajectory"][i], value=float(i)) for i in range(2)],
        "rewards": [0.0, 0.5],
        "term": True, "trunc": False, "decision_ms": 250,
    }
    ep_b = {
        "trajectory": [dict(ep["trajectory"][i % len(ep["trajectory"])], value=float(i) * 0.5) for i in range(6)],
        "rewards": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        "term": True, "trunc": False, "decision_ms": 250,
    }
    ga = fe.prepare_episode_gae(ep_a, gamma=0.9997, lam=0.98)
    gb = fe.prepare_episode_gae(ep_b, gamma=0.9997, lam=0.98)
    all_v = torch.tensor([t["value"] for t in ep_a["trajectory"]] + [t["value"] for t in ep_b["trajectory"]], dtype=torch.float32)
    all_r = torch.cat([ga["ret"], gb["ret"]])
    expected_pooled = round(1.0 - float((all_r - all_v).var(unbiased=False)) / float(all_r.var(unbiased=False)), 4)
    met_pool = fe.ppo_update4(
        model, [ep_a, ep_b], opt_a, opt_c, [anchor_cache[0], anchor_cache[0]],
        device="cpu", warmup=True, actor_params=actor_params, value_params=value_params,
        chunk=16,
    )
    assert math.isclose(met_pool["explained_variance_pooled"], expected_pooled, abs_tol=1e-4)

    # 3. Epoch-2 non-finite gradient failure increments failed_optimizer_steps & keeps Epoch 1
    call_count = {"n": 0}

    def _fail_on_epoch2(g):
        call_count["n"] += 1
        if call_count["n"] >= 2:
            return torch.full_like(g, float("nan"))
        return g

    gate_param2 = next(p for n, p in model.named_parameters() if n.startswith("gate_head.") and p.requires_grad)
    h2 = gate_param2.register_hook(_fail_on_epoch2)
    try:
        met_e2 = fe.ppo_update4(
            model, [ep], opt_a, opt_c, anchor_cache,
            device="cpu", warmup=False, actor_params=actor_params, value_params=value_params,
            chunk=128, kl_coef=0.1, max_epochs=2, use_cached_trunk=True,
        )
    finally:
        h2.remove()
    assert met_e2["epochs_taken"] == 1
    assert met_e2["non_finite_grad_events"] == 1
    assert met_e2["failed_optimizer_steps"] == 1
    assert met_e2["nan_trips"] == 1

    # 4. Unfrozen LSTM gradient norm is logged when use_cached_trunk=False and lstm_core requires_grad=True
    for p in model.lstm_core.parameters():
        p.requires_grad_(True)
    lstm_params = list(model.lstm_core.parameters())
    opt_a_lstm = torch.optim.Adam(actor_params + lstm_params, lr=1e-5)
    met_lstm = fe.ppo_update4(
        model, [ep], opt_a_lstm, opt_c, anchor_cache,
        device="cpu", warmup=False, actor_params=actor_params + lstm_params, value_params=value_params,
        chunk=128, kl_coef=0.1, max_epochs=1, use_cached_trunk=False,
    )
    assert met_lstm["lstm_grad_norm"] > 0.0
