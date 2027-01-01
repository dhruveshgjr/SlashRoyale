"""Unit tests for hog26.train_stage3_hard scaffold (fast, CPU-only, no sim)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from hog26 import hero_coding_v2 as hc
from hog26 import train_stage3_hard as s3


def test_defaults_are_accurate_gym_and_snowstorm_off() -> None:
    cfg = s3.Stage3Config()
    assert cfg.gym == "accurate"
    assert cfg.snowstorm == "off"
    assert cfg.hero_coding == "off"
    assert cfg.ability_buttons_enabled is False
    assert cfg.critic_warmup_updates == 1
    assert cfg.base_weight == 0.75
    assert cfg.bully_weight == 0.25


def test_snowstorm_on_forces_hero_coding_on_and_ability_buttons() -> None:
    cfg = s3.Stage3Config(snowstorm="on", hero_coding="off")
    assert cfg.snowstorm == "on"
    assert cfg.hero_coding == "on"
    assert cfg.ability_buttons_enabled is True


def test_seed_clash_raises_assertion() -> None:
    with pytest.raises(AssertionError, match="pool_v3_heldout_gate"):
        s3.Stage3Config(train_seed_base=60000)
    with pytest.raises(AssertionError, match="b3_training"):
        s3.Stage3Config(train_seed_base=705000)
    with pytest.raises(AssertionError, match="b3_eval_qual"):
        s3.Stage3Config(train_seed_base=91000)


def test_out_dir_requires_everlight_substring() -> None:
    with pytest.raises(ValueError, match="Everlight"):
        s3.Stage3Config(out_dir="artifacts/stage3_bad_name")


def test_load_hard_pool_validates_weights_and_disjoint_seeds(tmp_path: Path) -> None:
    def _spec(seed: int, source: str, weight: float) -> dict:
        return {
            "seed": seed,
            "seat": seed % 2,
            "deck": list(hc.HOG26_HERO_IG_CARDS),
            "evolved": ["Skeletons", "Cannon"],
            "heroes": ["IceGolemite"],
            "opp_archetype": "Royal Hogs",
            "opp_ckpt": str(s3.V80_CKPT),
            "opp_gate": 0.8 if source == "base_v3_rebased" else 0.5,
            "decision_ms": 500,
            "source": source,
            "sample_weight": weight,
        }

    pool = (
        [_spec(62000 + i, "base_v3_rebased", 0.5 / 10) for i in range(10)]
        + [_spec(63000 + i, "bully", 0.5 / 4) for i in range(4)]
    )
    p = tmp_path / "pool_hard.json"
    p.write_text(json.dumps(pool), encoding="utf-8")
    base, bullies = s3.load_hard_pool(p)
    assert len(base) == 10
    assert len(bullies) == 4

    # Corrupt seed into held-out pool_v3 gate block => AssertionError.
    pool_bad = list(pool)
    pool_bad[0] = {**pool_bad[0], "seed": 60005}
    p_bad = tmp_path / "pool_bad.json"
    p_bad.write_text(json.dumps(pool_bad), encoding="utf-8")
    with pytest.raises(AssertionError, match="pool_v3_heldout_gate"):
        s3.load_hard_pool(p_bad)

    # Also accept 0.75/0.25 split.
    pool_75 = (
        [_spec(62000 + i, "base_v3_rebased", 0.75 / 10) for i in range(10)]
        + [_spec(63000 + i, "bully", 0.25 / 4) for i in range(4)]
    )
    p_75 = tmp_path / "pool_75.json"
    p_75.write_text(json.dumps(pool_75), encoding="utf-8")
    b75, x75 = s3.load_hard_pool(p_75)
    assert len(b75) == 10 and len(x75) == 4


def test_sampler_hits_50_50_mixture_empirically() -> None:
    base = [{"seed": 62000 + i, "source": "base_v3_rebased", "opp_archetype": "B",
             "opp_ckpt": "v80", "opp_gate": 0.8, "deck": list(hc.HOG26_HERO_IG_CARDS)}
            for i in range(20)]
    bullies = [{"seed": 63000 + i, "source": "bully", "opp_archetype": "R",
                "opp_ckpt": "bully", "opp_gate": 0.5, "deck": list(hc.HOG26_HERO_IG_CARDS)}
               for i in range(4)]
    rng = random.Random(42)
    draws = []
    for u in range(200):
        draws.extend(
            s3.sample_rollout_specs(base, bullies, lanes=16, upd=u, seed_base=1_200_000, rng=rng)
        )
    base_frac = sum(1 for d in draws if d["source"] == "base_v3_rebased") / len(draws)
    assert 0.47 <= base_frac <= 0.53


def test_behavior_bands_catch_snowstorm_leak_when_off() -> None:
    cfg_off = s3.Stage3Config(snowstorm="off")
    res = s3.check_behavior_bands(
        {
            "n_games": 10,
            "avg_elixir": 4.5,
            "under_3_el_rate": 0.25,
            "building_per_game": 4.0,
            "fireball_per_game": 3.0,
            "proof_counters": {"total_evo_plays": 10, "total_ability_presses": 1},
        },
        cfg_off,
    )
    assert res["passed"] is False
    assert any("snowstorm=off" in v for v in res["violations"])


def test_dry_run_passes_for_both_snowstorm_modes() -> None:
    for mode in ("off", "on"):
        cfg = s3.Stage3Config(gym="accurate", snowstorm=mode)
        out = s3.run_dry_run(cfg)
        assert out["config"]["gym"] == "accurate"
        assert out["config"]["snowstorm"] == mode
        assert out["parity_passed"] is True
        assert out["behavior_check"]["passed"] is True
        if mode == "on":
            assert out["config"]["hero_coding"] == "on"
            assert out["ability_buttons_enabled"] is True
            assert out["proof_counters"]["total_ability_presses"] == 2
        else:
            assert out["ability_buttons_enabled"] is False
            assert out["proof_counters"]["total_ability_presses"] == 0


def test_summarize_lanes_merges_proof_counters_and_telemetry() -> None:
    lanes = [
        {
            "won": 1,
            "el_sum": 45.0,
            "el_ticks": 10.0,
            "lt3_ticks": 2.0,
            "plays": {"Cannon": 3, "Fireball": 2},
            "proof_counters": {
                "total_card_plays": 10,
                "evo_plays_by_card": {"Skeletons": 1},
                "hero_plays_by_card": {"IceGolemite": 2},
                "ability_presses_by_card": {"IceGolemite": 1},
                "ability_elixir_debited": 2.0,
                "ability_inter_press_ticks": [],
            },
        },
        {
            "won": 0,
            "el_sum": 35.0,
            "el_ticks": 10.0,
            "lt3_ticks": 3.0,
            "plays": {"Cannon": 5, "Fireball": 4},
            "proof_counters": {
                "total_card_plays": 12,
                "evo_plays_by_card": {"Cannon": 1},
                "hero_plays_by_card": {"IceGolemite": 1},
                "ability_presses_by_card": {},
                "ability_elixir_debited": 0.0,
                "ability_inter_press_ticks": [],
            },
        },
    ]
    s = s3.summarize_lanes(lanes)
    assert s["n_games"] == 2
    assert s["wins"] == 1
    assert s["avg_elixir"] == 4.0
    assert s["under_3_el_rate"] == 0.25
    assert s["building_per_game"] == 4.0
    assert s["fireball_per_game"] == 3.0
    assert s["proof_counters"]["total_evo_plays"] == 2
    assert s["proof_counters"]["evo_plays_by_card"] == {"Cannon": 1, "Skeletons": 1}
    assert s["proof_counters"]["total_ability_presses"] == 1
    assert s["proof_counters"]["ability_elixir_debited"] == 2.0


def test_pool_v2_weight_sampling_and_cli_validation(capsys) -> None:
    pool_v2 = Path("artifacts/bullies_pool/v2/pool_hard.json")
    if not pool_v2.is_file():
        pytest.skip("pool_hard v2 not present")
    base, bullies = s3.load_hard_pool(pool_v2)
    bw, xw = s3.pool_weight_split(base, bullies)
    assert abs(bw - 0.85) < 1e-6 and abs(xw - 0.15) < 1e-6

    rng = random.Random(123)
    draws = [
        d
        for u in range(250)
        for d in s3.sample_rollout_specs(
            base, bullies, lanes=16, upd=u, seed_base=1_400_000, base_weight=bw, rng=rng
        )
    ]
    emp_base = sum(1 for d in draws if d["source"] in s3.BASE_POOL_SOURCES) / len(draws)
    assert 0.83 <= emp_base <= 0.87, emp_base

    # Mismatched weights rejected
    with pytest.raises(ValueError, match="do not match pool"):
        s3.validate_weights_match_pool(0.75, 0.25, base, bullies)
    with pytest.raises(ValueError, match="must equal 1.0"):
        s3.validate_weights_match_pool(0.80, 0.15, base, bullies)

    # CLI defaults to pool's declared weights (0.85 / 0.15)
    rc = s3.main([
        "--dry-run", "--gym", "accurate", "--snowstorm", "off", "--hero-coding", "off",
        "--pool", str(pool_v2), "--out", "artifacts/Everlight_stage3_r2",
        "--train-seed-base", "1400000",
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert abs(out["config"]["base_weight"] - 0.85) < 1e-6
    assert abs(out["config"]["bully_weight"] - 0.15) < 1e-6

    # CLI rejects explicit mismatch
    with pytest.raises(ValueError, match="do not match pool"):
        s3.main([
            "--dry-run", "--pool", str(pool_v2), "--out", "artifacts/Everlight_stage3_r2",
            "--base-weight", "0.75", "--bully-weight", "0.25", "--train-seed-base", "1400000",
        ])


def test_prior_used_seed_intervals_registered() -> None:
    expected = {
        (62_000, 63_500),
        (1_200_000, 1_203_200),
        (1_250_000, 1_250_016),
        (1_300_000, 1_300_100),
        (1_400_000, 1_406_100),
        (1_450_000, 1_450_100),
        (1_460_000, 1_460_016),
    }
    got = {(lo, hi) for _lbl, lo, hi in s3.PRIOR_USED_SEED_INTERVALS}
    assert expected == got
    with pytest.raises(AssertionError, match="stage3_r2_train"):
        s3.assert_seed_range_disjoint(1_401_000, 1_401_010, include_prior_used=True)
    with pytest.raises(AssertionError, match="pool_hard_ref_seeds"):
        s3.assert_seed_range_disjoint(62_010, 62_020, include_prior_used=True)



def test_should_sample_elixir_decision_cadence() -> None:
    # Before tick 120: never sample
    assert not s3.should_sample_elixir_decision(
        110, last_sample_tick=None, decision_ms=500, has_obs=True, queued=False
    )
    # Missing obs or queued second micro-action: never sample
    assert not s3.should_sample_elixir_decision(
        120, last_sample_tick=None, decision_ms=500, has_obs=False, queued=False
    )
    assert not s3.should_sample_elixir_decision(
        120, last_sample_tick=None, decision_ms=500, has_obs=True, queued=True
    )
    # Simulate 50 ms tick stream (ticks 120..140): only decision cadence (10 ticks = 500 ms) samples
    last = None
    sampled = []
    for tick in range(100, 145):
        if s3.should_sample_elixir_decision(
            tick, last_sample_tick=last, decision_ms=500, has_obs=True, queued=False
        ):
            sampled.append(tick)
            last = tick
    assert sampled == [120, 130, 140]


def test_policy_key_preserves_opp_gate_and_helpers() -> None:
    base = [{"seed": 62000, "source": "base_v3_rebased", "opp_archetype": "B",
             "opp_ckpt": "v80.pt", "opp_gate": 0.80, "deck": list(hc.HOG26_HERO_IG_CARDS)}]
    bullies = [{"seed": 63000, "source": "bully", "opp_archetype": "R",
                "opp_ckpt": "v80.pt", "opp_gate": 0.50, "deck": list(hc.HOG26_HERO_IG_CARDS)}]
    draws = s3.sample_rollout_specs(base, bullies, lanes=20, upd=1, seed_base=1_200_000, base_weight=0.5)
    keys = {d["policy_key"] for d in draws}
    assert ("v80.pt", 0.8) in keys
    assert ("v80.pt", 0.5) in keys

    # Tower HP scale: L11 (10928) -> 1.0, L16 (7728+4858+4858=17444) -> 1.596...
    from types import SimpleNamespace
    st11 = SimpleNamespace(players=[SimpleNamespace(tower_max_hp=[4824, 3052, 3052]) for _ in range(2)])
    st16 = SimpleNamespace(players=[SimpleNamespace(tower_max_hp=[7728, 4858, 4858]) for _ in range(2)])
    assert s3._initial_tower_hp_scale(st11, 0) == pytest.approx(1.0)
    assert s3._initial_tower_hp_scale(st16, 0) == pytest.approx(17444.0 / 10928.0)

    # Pending reserved elixir subtraction
    br = SimpleNamespace(_pending=[SimpleNamespace(card_id=101), SimpleNamespace(card_id=102)],
                         specs={101: {"cost": 4}, 102: {"cost": 2}})
    assert s3._reserved_pending_elixir(br) == pytest.approx(6.0)

    # Ability Play counter key handles button plays with empty/None card
    btn_play = SimpleNamespace(button=0, card=None)
    assert s3._play_counter_key(btn_play) == "button_0"
    card_play = SimpleNamespace(button=None, card="HogRider")
    assert s3._play_counter_key(card_play) == "HogRider"

    # Full PPO metrics extraction preserves diagnostics & abort keys
    met = {
        "error": "no prepared episodes",
        "anchor_abort": "gate",
        "step_kl_rollback": 1,
        "epochs_taken": 0,
        "grad_norm": 0.5,
        "clip_frac": 0.1,
        "entropy": 0.2,
        "explained_variance": 0.3,
        "terminated_episodes": 12,
        "truncated_episodes": 4,
        "interrupted_skipped": 0,
        "ignored_extra": 999,
    }
    ext = s3._extract_ppo_metrics(met)
    for k in (
        "error", "anchor_abort", "step_kl_rollback", "epochs_taken", "grad_norm",
        "clip_frac", "entropy", "explained_variance", "terminated_episodes",
        "truncated_episodes", "interrupted_skipped",
    ):
        assert ext[k] == met[k]
    assert "ignored_extra" not in ext


def test_lockstep_rollout_v2_gate_bias_symmetric_obs_draw_refusal_flush(monkeypatch) -> None:
    """Fake-env rollout test verifying all Fixer C contracts without real sim."""
    from types import SimpleNamespace

    from hog26 import finetune_everlight as fe
    from hog26 import firstlight_bridge_v2 as fb2
    from hog26 import fl_tournament as flt

    recorded_bp_gates: list[float] = []
    recorded_opp_br_gates: list[float] = []
    recorded_obs_states: list[tuple[int, str]] = []
    refusal_rollbacks: list[tuple[bool, object]] = []
    flushed: list[bool] = []

    class FakeBridge:
        def __init__(self, _model, *, gate_bias=0.0, is_opp=False, **_kw):
            if is_opp:
                recorded_opp_br_gates.append(float(gate_bias))
            self._queued = []
            self._pending = [SimpleNamespace(card_id=1)]
            self.specs = {1: {"cost": 2.0}}
            self._fl_state = None
            self._fl_first = False
            self.proof_counters = hc.Stage3ProofCounters()

        def _pop_queued(self, _f, _s):
            return None

        def sent(self, ok, play=None):
            if not ok:
                refusal_rollbacks.append((ok, play))

        def close(self):
            pass

    class FakePolicy:
        def __init__(self, _model, *, gate_bias=0.0, mode="argmax", **_kw):
            if mode == "argmax":
                recorded_bp_gates.append(float(gate_bias))

        def register(self, _li, _b):
            pass

        def unregister(self, _li):
            pass

        def decide(self, items):
            return {li: (SimpleNamespace(card="IceGolemite", button=0), {"cap": 1}) for li, *_ in items}

    def _mk_state(tick: int, elixir: int, winner: int = -1):
        ps = [
            SimpleNamespace(elixir_milli=elixir, crowns=0, tower_hp=[3000, 2000, 2000], tower_max_hp=[4824, 3052, 3052]),
            SimpleNamespace(elixir_milli=elixir, crowns=0, tower_hp=[3000, 2000, 2000], tower_max_hp=[4824, 3052, 3052]),
        ]
        return SimpleNamespace(tick=tick, players=ps, winner=winner, tag="raw")

    class FakeEnv:
        def __init__(self, idx: int, term_on_step: bool):
            self.idx = idx
            self.term_on_step = term_on_step
            self.battle_state = _mk_state(120, 6000)
            self.shadow_stats = {}

        def reset(self, seed=0):
            self.battle_state = _mk_state(120, 6000)

        def corrected_battle_state(self):
            st = _mk_state(self.battle_state.tick, 5000, self.battle_state.winner)
            st.tag = "corrected"
            return st

        def step(self, _acts):
            if self.term_on_step:
                self.battle_state = _mk_state(130, 6000, winner=-1)  # draw!
                return None, 0.0, {"blue": True, "red": True}, {"blue": False, "red": False}, {}
            self.battle_state = _mk_state(130, 6000, winner=-1)
            return None, 0.0, {"blue": False, "red": False}, {"blue": True, "red": True}, {}

        def last_refusals(self):
            return [{"seat": 0, "play": SimpleNamespace(card="IceGolemite", button=None)}] if self.idx == 0 else []

        def flush_pending(self):
            flushed.append(True)

        def close(self):
            pass

    envs = [FakeEnv(0, True), FakeEnv(1, False)]
    env_iter = iter(envs)
    monkeypatch.setattr(s3, "make_env_factory", lambda _cfg: lambda *_a, **_kw: next(env_iter))
    monkeypatch.setattr(fe, "BatchedPolicy", FakePolicy)
    monkeypatch.setattr(fe, "InProcessBridge", lambda m, **kw: FakeBridge(m, is_opp=True, **kw))
    monkeypatch.setattr(fb2, "make_inprocess_bridge_v2", lambda m, **kw: FakeBridge(m, is_opp=False, **kw))
    monkeypatch.setattr(fe, "bridge_prepare_obs", lambda _b, _f, _s: {"ok": True})
    monkeypatch.setattr(fe, "bridge_start", lambda *_a: None)
    monkeypatch.setattr(fe, "encode_play", lambda _e, _p, _s: 0)
    monkeypatch.setattr(flt, "state_to_frame", lambda _e, st, seat: (recorded_obs_states.append((seat, st.tag)), st)[1])

    cfg = s3.Stage3Config(gym="accurate", snowstorm="on", hero_coding="on")
    specs = [
        {"seed": 1200100, "seat": 0, "opp_archetype": "Base", "opp_ckpt": "v80.pt", "opp_gate": 0.80,
         "policy_key": ("v80.pt", 0.80), "deck": list(hc.HOG26_HERO_IG_CARDS), "decision_ms": 500},
        {"seed": 1200101, "seat": 0, "opp_archetype": "Bully", "opp_ckpt": "v80.pt", "opp_gate": 0.50,
         "policy_key": ("v80.pt", 0.50), "deck": list(hc.HOG26_HERO_IG_CARDS), "decision_ms": 500},
    ]
    lanes = s3.lockstep_rollout_v2(object(), {"v80.pt": object()}, specs, cfg, capture=False)

    # Both BatchedPolicy and InProcessBridge receive exact per-spec opp_gate!
    assert sorted(recorded_bp_gates) == [0.5, 0.8]
    assert sorted(recorded_opp_br_gates) == [0.5, 0.8]
    # Both seats received corrected_battle_state symmetrically!
    assert all(tag == "corrected" for _seat, tag in recorded_obs_states)
    # Draw gives honest 0.0 outcome (not -1.0)
    assert lanes[0]["draw"] is True
    assert lanes[0]["outcome"] == 0.0
    # Refusal triggered rollback & counter
    assert lanes[0]["engine_refusals"] == 1
    assert len(refusal_rollbacks) == 1
    # Truncation called flush_pending()
    assert flushed == [True]
    # Elixir telemetry subtracted reserved pending cost (5.0 - 2.0 = 3.0)
    assert lanes[0]["el_sum"] == pytest.approx(3.0)
    summ = s3.summarize_lanes(lanes)
    assert summ["draws"] == 1
    assert summ["engine_refusals"] == 1


def test_make_env_factory_enables_shuffle_for_accurate(monkeypatch) -> None:
    from hog26 import accurate_gym, accurate_gym_v2

    seen: dict = {}

    def fake_build_v2(_blue, _red, **kw):
        seen.update(kw)
        return object()

    monkeypatch.setattr(accurate_gym_v2, "build_accurate_env_v2", fake_build_v2)
    monkeypatch.setattr(accurate_gym, "load_calibration", lambda: {"deck_order_match": True})
    cfg = s3.Stage3Config(gym="accurate")
    factory = s3.make_env_factory(cfg)
    factory(object(), object())
    assert seen.get("randomize_shuffle") is True or (
        isinstance(seen.get("calibration"), dict)
        and seen["calibration"].get("deck_order_match") is False
    )


def test_delayed_refusal_matches_exact_delivered_play_via_seq(monkeypatch) -> None:
    """Step T submits Play_A, T+1..T+3 submit WAIT, T+4 submits Play_B.
    Engine delivers & refuses Play_A at T+4 -> sent(False, Play_A), NOT Play_B or None!
    """
    from types import SimpleNamespace

    from hog26 import accurate_gym_v2 as ag2
    from hog26 import finetune_everlight as fe
    from hog26 import firstlight_bridge_v2 as fb2
    from hog26 import fl_tournament as flt

    play_a = SimpleNamespace(card="HogRider", hand_slot=0, tick=120, button=None)
    play_b = SimpleNamespace(card="Cannon", hand_slot=2, tick=160, button=None)
    play_c = SimpleNamespace(card="Fireball", hand_slot=1, tick=170, button=None)
    step_plan = {0: play_a, 1: None, 2: None, 3: None, 4: play_b, 5: play_c}
    refusal_calls: list[tuple[bool, object]] = []
    sent_ok_calls: list[object] = []

    class FakeBridge:
        def __init__(self, *_a, **_kw):
            self._queued = []
            self._pending = []
            self.specs = {}
            self._fl_state = None
            self._fl_first = False
            self.proof_counters = hc.Stage3ProofCounters()

        def _pop_queued(self, _f, _s):
            return None

        def sent(self, ok, play=None):
            if ok:
                sent_ok_calls.append(play)
            else:
                refusal_calls.append((ok, play))

        def close(self):
            pass

    class FakePolicy:
        def __init__(self, *_a, mode="argmax", **_kw):
            self.mode = mode
            self.turn = 0

        def register(self, _li, _b):
            pass

        def unregister(self, _li):
            pass

        def decide(self, items):
            if self.mode != "sample":
                return {li: (None, None) for li, *_ in items}
            p = step_plan.get(self.turn)
            self.turn += 1
            return {li: (p, None) for li, *_ in items}

    class FakeShadowEnv:
        def __init__(self):
            self._cycle_delay_pair = (38, 13)
            self._seq = 0
            self.step_idx = 0
            self._last_deliv = {0: None, 1: None}
            self._last_refs = []
            self.shadow_stats = {}
            self.battle_state = self._state(120)

        @staticmethod
        def _state(tick: int):
            ps = [
                SimpleNamespace(elixir_milli=6000, crowns=0, tower_hp=[3000, 2000, 2000], tower_max_hp=[7728, 4858, 4858]),
                SimpleNamespace(elixir_milli=6000, crowns=0, tower_hp=[3000, 2000, 2000], tower_max_hp=[7728, 4858, 4858]),
            ]
            return SimpleNamespace(tick=tick, players=ps, winner=-1)

        def reset(self, seed=0):
            self.battle_state = self._state(120)

        def step(self, acts):
            cur = self.step_idx
            self.step_idx += 1
            tick = int(self.battle_state.tick)
            if acts.get("blue", 0) != 0:
                self._seq += 1
            self._last_deliv = {0: None, 1: None}
            self._last_refs = []
            if cur == 4:
                # Play_A (seq=1, submit_tick=120) enters engine and is refused with NO play field.
                self._last_deliv[0] = ag2.ShadowQueuedAction(
                    due_tick=158, submit_tick=120, seat=0, action=10, hand_slot=0, seq=1
                )
                self._last_refs = [{"seat": 0, "status": 1}]
            elif cur == 5:
                # Unexpected refusal with NO delivered action while Play_C is queued -> must NOT blame Play_C!
                self._last_deliv[0] = None
                self._last_refs = [{"seat": 0, "status": 2}]
            self.battle_state = self._state(tick + 10)
            term = cur >= 5
            return None, 0.0, {"blue": term, "red": term}, {"blue": False, "red": False}, {}

        def last_delivered_actions(self):
            return dict(self._last_deliv)

        def last_refusals(self):
            return list(self._last_refs)

        def close(self):
            pass

    monkeypatch.setattr(s3, "make_env_factory", lambda _cfg: lambda *_a, **_kw: FakeShadowEnv())
    monkeypatch.setattr(fe, "BatchedPolicy", FakePolicy)
    monkeypatch.setattr(fe, "InProcessBridge", FakeBridge)
    monkeypatch.setattr(fb2, "make_inprocess_bridge_v2", FakeBridge)
    monkeypatch.setattr(fe, "bridge_prepare_obs", lambda _b, _f, _s: {"ok": True})
    monkeypatch.setattr(fe, "bridge_start", lambda *_a: None)
    monkeypatch.setattr(fe, "encode_play", lambda _e, p, _s: 0 if p is None else 10 + int(p.hand_slot))
    monkeypatch.setattr(flt, "state_to_frame", lambda _e, st, _seat: st)

    cfg = s3.Stage3Config(gym="accurate", snowstorm="off", hero_coding="off")
    specs = [
        {"seed": 1200200, "seat": 0, "opp_archetype": "Base", "opp_ckpt": "v80.pt", "opp_gate": 0.80,
         "policy_key": ("v80.pt", 0.80), "deck": list(hc.HOG26_HERO_IG_CARDS), "decision_ms": 500},
    ]
    lanes = s3.lockstep_rollout_v2(object(), {"v80.pt": object()}, specs, cfg, capture=False)

    assert lanes[0]["engine_refusals"] == 2
    assert len(refusal_calls) == 2
    assert refusal_calls[0] == (False, play_a)
    assert refusal_calls[0][1] is play_a
    assert refusal_calls[1] == (False, None)


def test_max_anchor_kl_includes_anchor_continue_kl() -> None:
    from hog26 import stageC_league4 as sc

    met = {
        "anchor_gate_kl": 0.01,
        "anchor_cand_kl": 0.02,
        "anchor_target_kl": 0.015,
        "anchor_continue_kl": 0.055,
    }
    assert sc.max_anchor_kl(met) == pytest.approx(0.055)
    assert sc.max_anchor_kl({"anchor_gate_kl": 0.03}) == pytest.approx(0.03)
    assert sc.max_anchor_kl({"anchor_continue_kl": None}) == pytest.approx(0.0)


def test_trunk_drift_stats_zero_at_init_and_positive_after_step() -> None:
    import torch
    import torch.nn as nn

    class TinyPolicy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = nn.Linear(4, 4, bias=False)
            self.gate_head = nn.Linear(4, 2, bias=False)

    model = TinyPolicy()
    ref_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    d0 = s3.trunk_drift_stats(model, ref_sd)
    assert d0["max_abs"] == 0.0
    assert d0["l2"] == 0.0

    # Updating only head param must keep trunk drift strictly 0.0.
    with torch.no_grad():
        model.gate_head.weight.add_(1.0)
    d_head = s3.trunk_drift_stats(model, ref_sd)
    assert d_head["max_abs"] == 0.0
    assert d_head["l2"] == 0.0

    # Perturbing trunk param must report positive max_abs and L2 drift.
    with torch.no_grad():
        model.trunk.weight[0, 0].add_(0.25)
    d1 = s3.trunk_drift_stats(model, ref_sd)
    assert d1["max_abs"] == pytest.approx(0.25)
    assert d1["l2"] == pytest.approx(0.25)


def test_dry_run_effective_config_banner_and_gym_notes() -> None:
    cfg_acc = s3.Stage3Config(gym="accurate", snowstorm="on", hero_coding="off")
    out_acc = s3.run_dry_run(cfg_acc)
    eff = out_acc["effective_config"]
    assert eff["tower_levels"] == [16, 16]
    assert eff["card_levels"] == [[16] * 8, [16] * 8]
    assert eff["shuffle_mode"] == "INDEPENDENT"
    assert eff["agent_deploy_delay_ticks"] == 40
    assert eff["opp_deploy_delay_ticks"] == 15
    assert eff["agent_cycle_delay_ticks"] == 38
    assert eff["opp_cycle_delay_ticks"] == 13
    assert eff["elixir_regen_scale"] == 1.0
    assert isinstance(eff["opp_gates"], dict) and len(eff["opp_gates"]) > 0
    assert "configured_mixture" in eff["source_weights"]
    assert "pool_by_source" in eff["source_weights"]
    assert eff["snowstorm"] == "on"
    assert eff["hero_coding"] == "on"
    assert eff["critic_warmup_updates"] == 1
    assert "L16" in out_acc["behavior_check"]["gym_note"]
    assert "reserved-elixir" in out_acc["behavior_check"]["gym_note"]

    cfg_stock = s3.Stage3Config(gym="stock", snowstorm="off")
    out_stock = s3.run_dry_run(cfg_stock)
    assert out_stock["effective_config"]["tower_levels"] == [11, 11]
    assert out_stock["effective_config"]["agent_cycle_delay_ticks"] == 0
    assert "stock" in out_stock["behavior_check"]["gym_note"]


def test_load_hard_pool_accepts_bc_b0_and_pool_b0_format(tmp_path: Path) -> None:
    red_ckpt = str(s3.ROOT / "artifacts" / "live_opponent_bc" / "red_bc_partial.pt")
    mixed = [
        {
            "seed": 62000 + i,
            "seat": i % 2,
            "deck": list(hc.HOG26_HERO_IG_CARDS),
            "evolved": ["Skeletons"],
            "heroes": [],
            "opp_archetype": "B0",
            "opp_ckpt": red_ckpt,
            "opp_gate": 0.50,
            "decision_ms": 500,
            "source": "bc_b0",
            "sample_weight": 0.75 / 4,
        }
        for i in range(4)
    ] + [
        {
            "seed": 63000 + i,
            "seat": i % 2,
            "deck": list(hc.HOG26_HERO_IG_CARDS),
            "evolved": ["Cannon"],
            "heroes": ["IceGolemite"],
            "opp_archetype": "Bully",
            "opp_ckpt": str(s3.V80_CKPT),
            "opp_gate": 0.50,
            "decision_ms": 500,
            "source": "bully",
            "sample_weight": 0.25 / 2,
        }
        for i in range(2)
    ]
    p_mix = tmp_path / "pool_mixed.json"
    p_mix.write_text(json.dumps(mixed), encoding="utf-8")
    base, bullies = s3.load_hard_pool(p_mix)
    assert len(base) == 4 and len(bullies) == 2

    pure_b0 = [
        {
            "seed": 62000 + i,
            "seat": i % 2,
            "deck": list(hc.HOG26_HERO_IG_CARDS),
            "evolved": [],
            "heroes": [],
            "opp_archetype": "B0",
            "opp_ckpt": red_ckpt,
            "opp_gate": 0.50,
            "decision_ms": 500,
            "pool_version": "b0_full_corpus_v1",
        }
        for i in range(4)
    ]
    p_b0 = tmp_path / "pool_b0.json"
    p_b0.write_text(json.dumps(pure_b0), encoding="utf-8")
    b0_base, b0_bullies = s3.load_hard_pool(p_b0)
    assert len(b0_base) == 4 and len(b0_bullies) == 0
    draws = s3.sample_rollout_specs(b0_base, b0_bullies, lanes=8, upd=1, seed_base=1_200_000)
    assert len(draws) == 8
    assert all(d["source"] == "bc_b0" for d in draws)


def test_snowstorm_ability_play_flows_without_double_count_or_queue_pollution(monkeypatch) -> None:
    """AbilityPlay bypasses shadow queue, is counted once, and does not corrupt FIFO."""
    from types import SimpleNamespace

    from hog26 import accurate_gym_v2 as ag2
    from hog26 import finetune_everlight as fe
    from hog26 import firstlight_bridge_v2 as fb2
    from hog26 import fl_tournament as flt

    ab_play = fb2.AbilityPlay(
        hand_slot=0, card="IceGolemite", x=0, y=0, tick=120, button=0, ability_id="ice_golem_snowstorm"
    )
    card_play = SimpleNamespace(card="HogRider", hand_slot=0, tick=130, button=None)
    step_plan = {0: ab_play, 1: card_play, 2: None}
    refusal_calls: list[tuple[bool, object]] = []

    class FakeBridge:
        def __init__(self, *_a, **_kw):
            self._queued = []
            self._pending = []
            self.specs = {}
            self._fl_state = None
            self._fl_first = False
            self.proof_counters = hc.Stage3ProofCounters()

        def _pop_queued(self, _f, _s):
            return None

        def sent(self, ok, play=None):
            if ok and play is ab_play:
                self.proof_counters.record_ability_press("IceGolemite", tick=120, elixir_cost=2.0)
            elif not ok:
                refusal_calls.append((ok, play))

        def close(self):
            pass

    class FakePolicy:
        def __init__(self, *_a, mode="argmax", **_kw):
            self.mode = mode
            self.turn = 0

        def register(self, _li, _b):
            pass

        def unregister(self, _li):
            pass

        def decide(self, items):
            if self.mode != "sample":
                return {li: (None, None) for li, *_ in items}
            p = step_plan.get(self.turn)
            self.turn += 1
            return {li: (p, None) for li, *_ in items}

    class FakeEnv:
        def __init__(self):
            self._cycle_delay_pair = (38, 13)
            self._seq = 0
            self.step_idx = 0
            self._last_deliv = {0: None, 1: None}
            self._last_refs = []
            self.shadow_stats = {}
            self.battle_state = self._state(120)

        @staticmethod
        def _state(tick: int):
            ps = [
                SimpleNamespace(elixir_milli=6000, crowns=0, tower_hp=[3000, 2000, 2000], tower_max_hp=[7728, 4858, 4858]),
                SimpleNamespace(elixir_milli=6000, crowns=0, tower_hp=[3000, 2000, 2000], tower_max_hp=[7728, 4858, 4858]),
            ]
            return SimpleNamespace(tick=tick, players=ps, winner=-1)

        def reset(self, seed=0):
            self.battle_state = self._state(120)

        def step(self, _acts):
            cur = self.step_idx
            self.step_idx += 1
            tick = int(self.battle_state.tick)
            self._last_deliv = {0: None, 1: None}
            self._last_refs = []
            if cur == 1:
                # Only the card play increments _seq; AbilityPlay on step 0 bypassed queue!
                self._seq += 1
            elif cur == 2:
                # Deliver & refuse card_play (seq=1) -> must match card_play, NOT ab_play!
                self._last_deliv[0] = ag2.ShadowQueuedAction(
                    due_tick=140, submit_tick=130, seat=0, action=10, hand_slot=0, seq=1
                )
                self._last_refs = [{"seat": 0, "status": 1}]
            self.battle_state = self._state(tick + 10)
            term = cur >= 2
            return None, 0.0, {"blue": term, "red": term}, {"blue": False, "red": False}, {}

        def last_delivered_actions(self):
            return dict(self._last_deliv)

        def last_refusals(self):
            return list(self._last_refs)

        def close(self):
            pass

    monkeypatch.setattr(s3, "make_env_factory", lambda _cfg: lambda *_a, **_kw: FakeEnv())
    monkeypatch.setattr(fe, "BatchedPolicy", FakePolicy)
    monkeypatch.setattr(fe, "InProcessBridge", FakeBridge)
    monkeypatch.setattr(fb2, "make_inprocess_bridge_v2", FakeBridge)
    monkeypatch.setattr(fe, "bridge_prepare_obs", lambda _b, _f, _s: {"ok": True})
    monkeypatch.setattr(fe, "bridge_start", lambda *_a: None)
    monkeypatch.setattr(fe, "encode_play", lambda _e, p, _s: 0 if p is None else (100 if getattr(p, "button", None) is not None else 10))
    monkeypatch.setattr(flt, "state_to_frame", lambda _e, st, _seat: st)

    cfg = s3.Stage3Config(gym="accurate", snowstorm="on", hero_coding="on")
    specs = [
        {"seed": 1200300, "seat": 0, "opp_archetype": "Base", "opp_ckpt": "v80.pt", "opp_gate": 0.80,
         "policy_key": ("v80.pt", 0.80), "deck": list(hc.HOG26_HERO_IG_CARDS), "decision_ms": 500},
    ]
    lanes = s3.lockstep_rollout_v2(object(), {"v80.pt": object()}, specs, cfg, capture=False)

    assert lanes[0]["plays"]["IceGolemite"] == 1
    assert lanes[0]["plays"]["HogRider"] == 1
    assert lanes[0]["proof_counters"]["total_ability_presses"] == 1
    assert lanes[0]["proof_counters"]["ability_elixir_debited"] == pytest.approx(2.0)
    assert refusal_calls == [(False, card_play)]
    assert refusal_calls[0][1] is card_play


