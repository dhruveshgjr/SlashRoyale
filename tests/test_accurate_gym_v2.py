"""Unit tests for hog26.accurate_gym_v2 (shadow cycle delay, regen scale, masks)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hog26 import accurate_gym_v2 as ag2


class _FakeInnerEnv:
    def __init__(self, tick_step: int = 10) -> None:
        self.tick_step = tick_step
        self.tick = 0
        self.delivered: list[tuple[int, dict]] = []
        self.arena = SimpleNamespace(tiles_x=18, tiles_y=32)
        self.battle_state = self._make_state(0, 6000, 6000, False)

    @staticmethod
    def _make_state(tick: int, e0: int, e1: int, over: bool):
        import msgspec

        class _P(msgspec.Struct):
            elixir_milli: int

        class _S(msgspec.Struct):
            tick: int
            players: list[_P]
            game_over: bool

        return _S(tick=tick, players=[_P(elixir_milli=e0), _P(elixir_milli=e1)], game_over=over)

    def reset(self, seed=None):
        self.tick = 0
        self.delivered = []
        self.battle_state = self._make_state(0, 6000, 6000, False)
        return {"blue": {}, "red": {}}, {}

    def step(self, actions):
        self.delivered.append((self.tick, dict(actions)))
        self.tick += self.tick_step
        e = min(10000, 6000 + self.tick * 10)
        self.battle_state = self._make_state(self.tick, e, e, self.tick >= 200)
        return {"blue": {}, "red": {}}, {}, {}, {}, {}

    def close(self):
        return None


def test_shadow_cycle_delay_holds_until_due_tick_and_staggers() -> None:
    inner = _FakeInnerEnv(tick_step=10)
    env = ag2.AccurateGymV2Env(
        inner, deploy_delay_ticks=40, cycle_delay_ticks=38, elixir_regen_scale=0.99, action_mask_mode="relaxed"
    )
    assert env.engine_delay_ticks == 2
    env.reset()

    # Submit action at tick 0 -> due_tick = 38 -> delivered at first step with tick >= 38 (tick 40).
    env.step({"blue": 50, "red": 0})
    assert env.pending_count(0) == 1
    assert inner.delivered[0][1]["blue"] == 0

    # Duplicate slot blocked in relaxed mode.
    ok, reason = env.check_relaxed_action(0, 0)
    assert ok is False and reason == "pending_slot"
    assert env.check_relaxed_action(0, 1) == (True, "OK")

    # Advance ticks 10, 20, 30 -> still queued.
    for _ in range(3):
        env.step({"blue": 0, "red": 0})
    assert all(a["blue"] == 0 for _, a in inner.delivered)

    # Tick 40 -> action 50 released!
    env.step({"blue": 0, "red": 0})
    assert inner.delivered[-1] == (40, {"blue": 50, "red": 0})
    assert env.shadow_stats["delivered_actions"] == 1
    assert env.pending_count(0) == 0


def test_elixir_regen_scale_projection_is_non_mutating() -> None:
    inner = _FakeInnerEnv(tick_step=100)
    env = ag2.AccurateGymV2Env(inner, deploy_delay_ticks=40, cycle_delay_ticks=0, elixir_regen_scale=0.90)
    env.reset()
    env.step({"blue": 0, "red": 0})
    raw_el = inner.battle_state.players[0].elixir_milli  # 7000
    proj_el = env.corrected_battle_state().players[0].elixir_milli
    # base=6000, delta=1000 * 0.90 = 900 => 6900; raw untouched at 7000!
    assert raw_el == 7000
    assert proj_el == 6900


def test_invalid_mask_mode_rejected() -> None:
    with pytest.raises(ValueError, match="action_mask_mode"):
        ag2.AccurateGymV2Env(_FakeInnerEnv(), action_mask_mode="bogus")


def test_real_accurate_gym_v2_builds_and_resets() -> None:
    from hog26.league4_sim import HOG26_HERO_IG

    env = ag2.build_accurate_env_v2(HOG26_HERO_IG, "l4_bowler_gs_ram")
    try:
        obs, _ = env.reset(seed=999010)
        assert env.deploy_delay_ticks == 40
        assert env.cycle_delay_ticks == 38
        assert env.engine_delay_ticks == 2
        assert env.action_mask_mode == "relaxed"
        assert abs(env.elixir_regen_scale - 1.0) < 1e-9
        assert "blue" in obs and "red" in obs
        assert env.corrected_battle_state().players[0].elixir_milli == 6000
        info = env.accurate_gym_v2_info
        assert info["replay_only_not_applicable_to_rollouts"] == ["use_live_exec_ticks"]
    finally:
        env.close()


def test_tower_levels_16_matches_card_levels_hog_hp() -> None:
    import numpy as np

    from hog26 import accurate_gym as ag
    from hog26.league4_sim import HOG26_HERO_IG

    env = ag.build_accurate_env(HOG26_HERO_IG, HOG26_HERO_IG, command_delay_ticks=0)
    try:
        env.reset(seed=1)
        assert env.accurate_gym_info["card_levels"] == [[16] * 8, [16] * 8]
        assert list(env.battle_state.players[0].tower_max_hp) == [7728, 4858, 4858]
        hog_id = next(c.card_id for c in env.engine.cards() if c.name == "HogRider")
        for _ in range(30):
            if int((env.action_masks("blue") > 0).sum()) > 1:
                break
            env.step({"blue": 0, "red": 0})
        # Slot 0 in ShuffleMode.NONE for HOG26_HERO_IG is HogRider.
        assert env.battle_state.players[0].hand[0] == hog_id
        act = int(np.flatnonzero(env.action_masks("blue"))[1])
        env.step({"blue": act, "red": 0})
        env.step({"blue": 0, "red": 0})
        env.step({"blue": 0, "red": 0})
        hogs = [
            e.max_hp
            for e in env.battle_state.entities
            if e.team == 0 and e.card_id == hog_id
        ]
        assert hogs == [2711]
    finally:
        env.close()


def test_shuffle_mode_independent_vs_none() -> None:
    from royalegym.protocol import ShuffleMode

    from hog26 import accurate_gym as ag
    from hog26.league4_sim import HOG26_HERO_IG

    hands_none = set()
    hands_ind = set()
    env_none = ag.build_accurate_env(
        HOG26_HERO_IG, HOG26_HERO_IG, command_delay_ticks=0, shuffle_mode=ShuffleMode.NONE
    )
    env_ind = ag.build_accurate_env(
        HOG26_HERO_IG, HOG26_HERO_IG, command_delay_ticks=0, randomize_shuffle=True
    )
    try:
        assert env_none.accurate_gym_info["shuffle_mode"] == "NONE"
        assert env_ind.accurate_gym_info["shuffle_mode"] == "INDEPENDENT"
        for seed in range(1, 8):
            env_none.reset(seed=seed)
            hands_none.add(tuple(env_none.battle_state.players[0].hand))
            env_ind.reset(seed=seed)
            hands_ind.add(tuple(env_ind.battle_state.players[0].hand))
        assert len(hands_none) == 1
        assert len(hands_ind) > 1
    finally:
        env_none.close()
        env_ind.close()


def test_default_elixir_regen_scale_preserves_full_10000() -> None:
    inner = _FakeInnerEnv(tick_step=400)
    env = ag2.AccurateGymV2Env(inner, deploy_delay_ticks=40, cycle_delay_ticks=0)
    assert env.elixir_regen_scale == 1.0
    env.reset()
    env.step({"blue": 0, "red": 0})
    assert inner.battle_state.players[0].elixir_milli == 10_000
    assert env.corrected_battle_state().players[0].elixir_milli == 10_000


def test_ability_action_bypasses_shadow_queue_and_last_refusals() -> None:
    inner = _FakeInnerEnv(tick_step=10)
    inner.last_results = [SimpleNamespace(team=0, hand_slot=0, status=4)]
    env = ag2.AccurateGymV2Env(inner, deploy_delay_ticks=40, cycle_delay_ticks=38)
    env.reset()
    ability_idx = 1 + 4 * 18 * 32
    assert ag2.is_ability_action(ability_idx, tiles_per_slot=18 * 32) is True
    assert ag2.is_ability_action({"kind": "activate_ability", "slot": 0}) is True
    assert ag2.is_ability_action(50, tiles_per_slot=18 * 32) is False

    env.step({"blue": ability_idx, "red": 0})
    assert inner.delivered[-1] == (0, {"blue": ability_idx, "red": 0})
    assert env.pending_count(0) == 0
    assert env.shadow_stats["ability_direct_actions"] == 1
    assert env.last_delivered_actions()[0] is None
    assert len(env.last_refusals()) == 1


def test_flush_pending_clears_queue() -> None:
    inner = _FakeInnerEnv(tick_step=10)
    env = ag2.AccurateGymV2Env(inner, deploy_delay_ticks=40, cycle_delay_ticks=38)
    env.reset()
    env.step({"blue": 50, "red": 60})
    assert env.pending_count() == 2
    flushed = env.flush_pending()
    assert flushed == 2
    assert env.pending_count() == 0
    assert env.shadow_stats["flushed_on_terminal"] == 2


def test_asymmetric_deploy_delay_ticks() -> None:
    from hog26.league4_sim import HOG26_HERO_IG

    inner = _FakeInnerEnv(tick_step=10)
    env_fake = ag2.AccurateGymV2Env(
        inner, deploy_delay_ticks=(40, 20), cycle_delay_ticks=(30, 10)
    )
    assert env_fake.deploy_delay_ticks == (40, 20)
    assert env_fake.cycle_delay_ticks == (30, 10)
    assert env_fake.engine_delay_ticks == 10
    env_asym_eng = ag2.AccurateGymV2Env(
        inner, deploy_delay_ticks=(40, 20), cycle_delay_ticks=(30, 5)
    )
    assert env_asym_eng.engine_delay_ticks == (10, 15)
    env_fake.reset()
    env_fake.step({"blue": 50, "red": 60})
    env_fake.step({"blue": 0, "red": 0})
    # Tick 10: red (cycle=10) pops, blue (cycle=30) stays queued.
    assert inner.delivered[-1] == (10, {"blue": 0, "red": 60})
    assert env_fake.last_delivered_actions()[1] is not None
    assert env_fake.last_delivered_actions()[0] is None

    env_real = ag2.build_accurate_env_v2(
        HOG26_HERO_IG,
        HOG26_HERO_IG,
        deploy_delay_ticks=(40, 20),
        cycle_delay_ticks=(0, 0),
    )
    try:
        assert tuple(env_real.engine.command_delay_ticks) == (40, 20)
    finally:
        env_real.close()


def test_sim_fidelity_pending_reservation_uses_elixir_cost() -> None:
    from hog26 import sim_fidelity_experiment as sfe

    env = object.__new__(sfe.CalibratedEnv26)
    cards = [
        SimpleNamespace(card_id=21, elixir=4),   # HogRider
        SimpleNamespace(card_id=108, elixir=1),  # Skeletons-like high id
    ]

    class _MockEngine:
        def cards(self):
            return cards

    class _MockParser:
        def action_mask(self, state, team):
            return [True] * 2000

    env.engine = _MockEngine()
    env.arena = SimpleNamespace(subtile=500, tiles_x=18, tiles_y=32)
    env.env = SimpleNamespace(action_parser=_MockParser())
    env.cfg = SimpleNamespace(action_mask_mode="live_pending")
    env.pending = [
        (50, 0, 1, 1000, 1000, 21, 1),   # cost 4 (NOT 21)
        (51, 0, 2, 1000, 1000, -1, 0),   # staggered marker (cost 0)
    ]
    state = SimpleNamespace(
        players=[SimpleNamespace(hand=[108, 21, 21, 21], elixir_milli=5000)]
    )
    # 5000 - 4000 reserved = 1000 >= 1000 cost for card_id=108 => OK.
    assert env.legal_action_index(state, 0, 0, 1000, 1000) == (True, "OK")
    # With 4999 elixir, 4999 - 4000 < 1000 => pending_elixir.
    state_low = SimpleNamespace(
        players=[SimpleNamespace(hand=[108, 21, 21, 21], elixir_milli=4999)]
    )
    assert env.legal_action_index(state_low, 0, 0, 1000, 1000) == (False, "pending_elixir")
