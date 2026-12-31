"""End-to-end training rollout coverage for bridge_v2 hero/ability support.

Covers:
* ``_lockstep_games(bridge_v2=True)`` wiring of per-seat
  ``seat_forms=[(evolved0, heroes0), (evolved1, heroes1)]`` into
  ``make_inprocess_bridge_v2`` for both agent and opponent, and separate
  card-play vs ability-play telemetry counters.
* default ``bridge_v2=False`` path remains unchanged.
* ``encode_play`` ability offsets and ``AccurateGymV2Env`` direct ability
  routing (bypassing the 38-tick shadow card queue).
* a real short r3 rollout on ``build_accurate_env_v2`` and a direct real-frame
  test that V2 observes hero IceGolemite/Bowler and emits native ability
  candidates + AbilityPlay actions through the V4 tensorizer.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from collections import Counter

import pytest
import torch

from hog26 import accurate_gym_v2 as ag2
from hog26 import finetune_everlight as fe
from hog26.firstlight_bridge_v2 import AbilityPlay, make_inprocess_bridge_v2
from hog26.league4_sim import HOG26_HERO_IG, LEAGUE4_BOSS_DECKS

ROOT = Path(__file__).resolve().parent.parent
R3_CKPT = ROOT / "artifacts" / "Everlight_blue_league_r3" / "best_blue.pt"
OPP_DECK = LEAGUE4_BOSS_DECKS["l4_bowler_gs_ram"]
SEAT_FORMS = [
    (HOG26_HERO_IG.evolved, HOG26_HERO_IG.heroes),
    (OPP_DECK.evolved, OPP_DECK.heroes),
]


@pytest.fixture(scope="module")
def r3_model():
    if not R3_CKPT.is_file():
        pytest.skip(f"missing r3 checkpoint: {R3_CKPT}")
    state = torch.load(R3_CKPT, map_location="cpu", weights_only=False)
    sd = state.get("model_state_dict", state)
    return fe.load_model("cpu", sd)


# ---------------------------------------------------------------------------
# AccurateGymV2 ability routing + encode_play


def test_encode_play_ability_offset_and_accurate_gym_v2_direct_routing() -> None:
    env = ag2.build_accurate_env_v2(HOG26_HERO_IG, OPP_DECK, decision_ms=500)
    try:
        env.reset(seed=9)
        assert env.action_parser.ability_buttons is True
        assert env._tiles_per_slot == 18 * 32  # real parser grid inferred
        play = AbilityPlay(
            hand_slot=-1, card="IceGolemite", x=0, y=0, tick=100,
            button=0, ability_id="IceGolemiteHero_Ability",
        )
        encoded = fe.encode_play(env, play, team=0)
        assert encoded == env.action_parser.n_tile_actions
        assert ag2.is_ability_action(encoded, tiles_per_slot=18 * 32) is True

        env.step({"blue": encoded, "red": 0})
        # Ability bypasses the 38-tick shadow card queue and reaches the engine.
        assert env.shadow_stats["ability_direct_actions"] == 1
        assert env.shadow_stats["submitted_actions"] == 0
        assert env.pending_count(0) == 0
    finally:
        env.close()

    bad_env = SimpleNamespace(action_parser=SimpleNamespace(
        ability_buttons=False, n_tile_actions=2305,
    ))
    with pytest.raises(ValueError, match="ability_buttons"):
        fe.encode_play(bad_env, play, team=0)


# ---------------------------------------------------------------------------
# Fast mock tests: bridge_v2 wiring, seat_forms validation, counters, default


class _FakeParser:
    ability_buttons = True
    n_tile_actions = 10

    @staticmethod
    def encode(slot: int, x: int, y: int) -> int:
        return 1 + int(slot) * 576 + 18 * int(y) + int(x)


class _FakeEnv:
    def __init__(self) -> None:
        self.action_parser = _FakeParser()
        self.tick = 0
        self.step_idx = 0
        self.received: list[dict] = []
        self.closed = False

    @staticmethod
    def _state(tick: int):
        players = [
            SimpleNamespace(elixir_milli=6000, crowns=0, tower_hp=[3000, 2000, 2000]),
            SimpleNamespace(elixir_milli=6000, crowns=0, tower_hp=[3000, 2000, 2000]),
        ]
        return SimpleNamespace(tick=tick, players=players, winner=-1)

    def reset(self, seed=None):
        self.tick = 0
        self.step_idx = 0
        self.received = []
        self._state_obj = self._state(0)
        return {"blue": {}, "red": {}}, {}

    @property
    def battle_state(self):
        return self._state_obj

    def step(self, actions):
        self.received.append(dict(actions))
        self.step_idx += 1
        self.tick += 5
        self._state_obj = self._state(self.tick)
        term = self.step_idx >= 2
        return {"blue": {}, "red": {}}, 0.0, {"blue": term, "red": term}, {"blue": False, "red": False}, {}

    def close(self):
        self.closed = True


class _FakeV2Bridge:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self._queued = []
        self._fl_state = None
        self.sent_calls: list[tuple[bool, object]] = []
        self.closed = False

    def sent(self, ok, play=None):
        self.sent_calls.append((ok, play))

    def close(self):
        self.closed = True


class _FakeBaseBridge(_FakeV2Bridge):
    pass


class _FakePolicy:
    def __init__(self, model, *, mode="argmax", **kwargs) -> None:
        self.model = model
        self.mode = mode
        self.kwargs = kwargs
        self.mode_calls = 0
        self.bridges = {}

    def register(self, lane, bridge):
        self.bridges[lane] = bridge

    def unregister(self, lane):
        self.bridges.pop(lane, None)

    def decide(self, items):
        call = self.mode_calls
        self.mode_calls += 1
        out = {}
        for lane, *_rest in items:
            if self.mode == "sample":
                if call == 0:
                    play = AbilityPlay(
                        hand_slot=-1, card="IceGolemite", x=0, y=0, tick=100,
                        button=0, ability_id="IceGolemiteHero_Ability",
                    )
                elif call == 1:
                    play = SimpleNamespace(card="HogRider", hand_slot=0, x=0, y=0, tick=105)
                else:
                    play = None
            else:
                play = (
                    AbilityPlay(
                        hand_slot=-1, card="Bowler", x=0, y=0, tick=100,
                        button=0, ability_id="BowlerHeroAbility",
                    )
                    if call == 0 else None
                )
            out[lane] = (play, None)
        return out


def _obs_with_no_ability():
    return {"players": [{"ability_state": {}}, {"ability_state": {}}]}


def test_lockstep_v2_requires_seat_forms_and_validates_shape() -> None:
    spec = {"policy_key": "v80", "deck_pair": [[], []], "seat": 0, "seed": 1}
    with pytest.raises(ValueError, match="seat_forms"):
        fe._normalize_seat_forms(spec, 0)
    with pytest.raises(ValueError, match="exactly 2 seat entries"):
        fe._normalize_seat_forms({**spec, "seat_forms": [((), ())]}, 0)
    with pytest.raises(ValueError, match="pair"):
        fe._normalize_seat_forms({**spec, "seat_forms": [((), ()), "bad"]}, 0)
    with pytest.raises(ValueError, match="not bare strings"):
        fe._normalize_seat_forms({**spec, "seat_forms": [("Skeletons", ()), ((), ())]}, 0)
    assert fe._normalize_seat_forms(
        {**spec, "seat_forms": [(["Skeletons"], ["IceGolemite"]), ((), ())]}, 0
    ) == [(("Skeletons",), ("IceGolemite",)), ((), ())]

    # _lockstep_games(bridge_v2=True) rejects a spec missing seat_forms before env use.
    with pytest.raises(ValueError, match="seat_forms"):
        fe._lockstep_games(
            object(), agent_mode="sample", agent_gate_bias=1.5, capture=False,
            opp_models={"v80": object()},
            specs=[{**spec, "env_factory": lambda _d: _FakeEnv()}],
            device="cpu", decision_ms=250, max_steps=2, bridge_v2=True,
        )


def test_lockstep_v2_mock_wiring_counters_and_ability_actions(monkeypatch) -> None:
    bridges: list[_FakeV2Bridge] = []

    def fake_make_v2(model, *, stage3_hero_coding="off", snowstorm="off",
                     equipped_evo=(), equipped_hero=(), **kwargs):
        bridge = _FakeV2Bridge(
            model=model, stage3_hero_coding=stage3_hero_coding, snowstorm=snowstorm,
            equipped_evo=equipped_evo, equipped_hero=equipped_hero, **kwargs,
        )
        bridges.append(bridge)
        return bridge

    monkeypatch.setattr(
        "hog26.firstlight_bridge_v2.make_inprocess_bridge_v2", fake_make_v2
    )
    monkeypatch.setattr(fe, "BatchedPolicy", _FakePolicy)
    monkeypatch.setattr(fe, "bridge_prepare_obs", lambda _b, _f, _s: _obs_with_no_ability())
    monkeypatch.setattr(fe, "bridge_start", lambda *_a: True)
    monkeypatch.setattr(fe, "state_to_frame", lambda _e, _st, _seat: SimpleNamespace(tick=0))

    env = _FakeEnv()
    spec = {
        "policy_key": "v80",
        "deck_pair": [list(HOG26_HERO_IG.cards), list(OPP_DECK.cards)],
        "seat": 0,
        "seed": 7,
        "opp_kind": "v80",
        "dname": "l4_bowler_gs_ram",
        "seat_forms": SEAT_FORMS,
        "env_factory": lambda _dms: env,
    }
    lanes = fe._lockstep_games(
        object(), agent_mode="sample", agent_gate_bias=1.5, capture=False,
        opp_models={"v80": object()}, specs=[spec], device="cpu",
        decision_ms=250, max_steps=2, bridge_v2=True,
    )
    assert len(lanes) == 1
    lane = lanes[0]
    assert lane["end_reason"] == "terminated"
    assert lane["interrupted"] is False

    # Agent and opponent bridges got their own absolute seat forms.
    assert len(bridges) == 2
    ab, ob = bridges
    assert ab.kwargs["stage3_hero_coding"] == "on"
    assert ab.kwargs["snowstorm"] == "on"
    assert ab.kwargs["equipped_evo"] == HOG26_HERO_IG.evolved
    assert ab.kwargs["equipped_hero"] == HOG26_HERO_IG.heroes
    assert ab.kwargs["mode"] == "sample"
    assert ab.kwargs["capture"] is False
    assert ob.kwargs["equipped_evo"] == OPP_DECK.evolved
    assert ob.kwargs["equipped_hero"] == OPP_DECK.heroes
    assert ob.kwargs["mode"] == "argmax"
    assert ob.kwargs["gate_bias"] == 1.5
    assert ob.kwargs["device"] == "cpu"

    # Ability presses are tracked separately from card plays for both seats.
    assert lane["plays"] == Counter({"HogRider": 1})
    assert "IceGolemite" not in lane["plays"]
    assert lane["oplays"] == Counter()
    assert lane["agent_ability_plays"] == Counter({"IceGolemite": 1})
    assert lane["opp_ability_plays"] == Counter({"Bowler": 1})
    assert lane["ability_plays"] == Counter({"IceGolemite": 1, "Bowler": 1})
    assert lane["agent_ability_state_ticks"] == 0
    assert lane["opp_ability_state_ticks"] == 0

    # Encoded env actions: ability button -> n_tile_actions + button (10),
    # card play -> ordinary tile action (1); both seats' abilities were sent.
    assert env.received[0] == {"blue": 10, "red": 10}
    assert env.received[1] == {"blue": 1, "red": 0}
    assert ab.sent_calls[0][0] is True and isinstance(ab.sent_calls[0][1], AbilityPlay)
    assert ob.sent_calls[0][0] is True and isinstance(ob.sent_calls[0][1], AbilityPlay)
    assert env.closed and ab.closed and ob.closed


def test_lockstep_v2_requires_ability_buttons_when_hero_configured(monkeypatch) -> None:
    class _NoButtonEnv(_FakeEnv):
        def __init__(self) -> None:
            super().__init__()
            self.action_parser = SimpleNamespace(ability_buttons=False, n_tile_actions=10)

    monkeypatch.setattr(fe, "BatchedPolicy", _FakePolicy)
    monkeypatch.setattr(fe, "bridge_prepare_obs", lambda _b, _f, _s: _obs_with_no_ability())
    monkeypatch.setattr(fe, "bridge_start", lambda *_a: True)
    monkeypatch.setattr(fe, "state_to_frame", lambda _e, _st, _seat: SimpleNamespace(tick=0))
    env = _NoButtonEnv()
    spec = {
        "policy_key": "v80", "deck_pair": [list(HOG26_HERO_IG.cards), list(OPP_DECK.cards)],
        "seat": 0, "seed": 7, "opp_kind": "v80", "dname": "d",
        "seat_forms": SEAT_FORMS, "env_factory": lambda _dms: env,
    }
    with pytest.raises(ValueError, match="ability_buttons"):
        fe._lockstep_games(
            object(), agent_mode="sample", agent_gate_bias=1.5, capture=False,
            opp_models={"v80": object()}, specs=[spec], device="cpu",
            decision_ms=250, max_steps=2, bridge_v2=True,
        )
    assert env.closed


def test_lockstep_default_path_unchanged(monkeypatch) -> None:
    created: list[_FakeBaseBridge] = []

    def fake_base(model, **kwargs):
        bridge = _FakeBaseBridge(model=model, **kwargs)
        created.append(bridge)
        return bridge

    def fail_v2(*_a, **_kw):
        raise AssertionError("bridge_v2 factory must not be called when bridge_v2=False")

    class _CardOnlyPolicy(_FakePolicy):
        def decide(self, items):
            return {
                lane: (SimpleNamespace(card="HogRider", hand_slot=0, x=0, y=0, tick=100), None)
                for lane, *_ in items
            }

    monkeypatch.setattr(fe, "InProcessBridge", fake_base)
    monkeypatch.setattr("hog26.firstlight_bridge_v2.make_inprocess_bridge_v2", fail_v2)
    monkeypatch.setattr(fe, "BatchedPolicy", _CardOnlyPolicy)
    monkeypatch.setattr(fe, "bridge_prepare_obs", lambda _b, _f, _s: _obs_with_no_ability())
    monkeypatch.setattr(fe, "bridge_start", lambda *_a: True)
    monkeypatch.setattr(fe, "state_to_frame", lambda _e, _st, _seat: SimpleNamespace(tick=0))

    env = _FakeEnv()
    spec = {
        "policy_key": "v80",
        "deck_pair": [list(HOG26_HERO_IG.cards), list(OPP_DECK.cards)],
        "seat": 1,
        "seed": 7,
        "opp_kind": "v80",
        "dname": "d",
        "env_factory": lambda _dms: env,
    }
    lanes = fe._lockstep_games(
        object(), agent_mode="sample", agent_gate_bias=1.5, capture=False,
        opp_models={"v80": object()}, specs=[spec], device="cpu",
        decision_ms=250, max_steps=1,
    )
    lane = lanes[0]
    assert lane["plays"] == Counter({"HogRider": 1})
    assert lane["oplays"] == Counter({"HogRider": 1})
    assert "bridge_v2" not in lane
    assert "ability_plays" not in lane
    assert len(created) == 2
    # seat=1 agent action (blue) and seat=0 opponent (red, mirrored frame).
    assert env.received[0] == {"blue": 1, "red": 576}


# ---------------------------------------------------------------------------
# Real accurate_gym_v2 env: V2 bridge hero detection, candidate + ability play


def _play_card_action(env, seat_name: str, seat: int, card_id: int):
    st = env.battle_state
    hand = list(st.players[seat].hand)
    # state_to_frame lists card names via env.engine.cards() index; card_id here
    # is the engine cards()-list index.
    if card_id not in hand:
        return None
    slot = hand.index(card_id)
    parser = env.action_parser
    per = parser.nx * parser.ny
    mask = env.action_masks(seat_name)
    import numpy as np

    idxs = [int(a) for a in np.flatnonzero(mask)
            if 1 + slot * per <= a < 1 + (slot + 1) * per]
    return idxs[len(idxs) // 2] if idxs else None


def test_v2_bridge_real_env_both_seats_hero_obs_candidates_and_ability_play(r3_model) -> None:
    from native_runner.training.v4.tensors import CANDIDATE_ABILITY

    env = ag2.build_accurate_env_v2(HOG26_HERO_IG, OPP_DECK, decision_ms=250)
    try:
        env.reset(seed=5)
        agent_evo, agent_hero = SEAT_FORMS[0]
        opp_evo, opp_hero = SEAT_FORMS[1]
        ab = make_inprocess_bridge_v2(
            r3_model, stage3_hero_coding="on", snowstorm="on",
            equipped_evo=agent_evo, equipped_hero=agent_hero,
            mode="argmax", capture=False, device="cpu",
        )
        ob = make_inprocess_bridge_v2(
            r3_model, stage3_hero_coding="on", snowstorm="on",
            equipped_evo=opp_evo, equipped_hero=opp_hero,
            mode="argmax", gate_bias=1.5, device="cpu",
        )
        af = fe.state_to_frame(env, env.battle_state, 0)
        of = fe.state_to_frame(env, env.battle_state, 1)
        aobs = fe.bridge_prepare_obs(ab, af, 0)
        oobs = fe.bridge_prepare_obs(ob, of, 1)
        assert aobs is not None and oobs is not None
        assert fe.bridge_start(ab, af, 0, aobs) is True
        assert fe.bridge_start(ob, of, 1, oobs) is True

        # Per-seat episode tags: agent deck has IceGolemite hero + Hog evos;
        # opponent deck has Bowler hero + its own evos (seat ownership fixed).
        assert ab._episode_dict(0)["tags"]["deck0_form_availability"] == [
            0, 0, 2, 1, 0, 0, 1, 0,
        ]
        assert ob._episode_dict(1)["tags"]["deck1_form_availability"] == [
            0, 0, 1, 2, 0, 0, 1, 0,
        ]

        cards_list = env.engine.cards()
        id_by_name = {c.name: i for i, c in enumerate(cards_list)}
        ice_idx = id_by_name["IceGolemite"]
        bowler_idx = id_by_name["Bowler"]
        ice_card_id = cards_list[ice_idx].card_id
        bowler_card_id = cards_list[bowler_idx].card_id

        played = {0: False, 1: False}
        ability_seen = {0: False, 1: False}
        candidate_seen = {0: False, 1: False}
        cast = {0: False, 1: False}
        before_direct = int(env.shadow_stats["ability_direct_actions"])
        for _ in range(300):
            af = fe.state_to_frame(env, env.battle_state, 0)
            of = fe.state_to_frame(env, env.battle_state, 1)
            aobs = fe.bridge_prepare_obs(ab, af, 0)
            oobs = fe.bridge_prepare_obs(ob, of, 1)
            assert aobs is not None and oobs is not None
            blue_act = red_act = 0
            tick = int(env.battle_state.tick)

            # Deploy each hero once after opening lockout + elixir.
            if not played[0] and tick > 110:
                act = _play_card_action(env, "blue", 0, ice_idx)
                if act is not None and env.battle_state.players[0].elixir_milli >= 3000:
                    blue_act = act
                    played[0] = True
            if not played[1] and tick > 110:
                act = _play_card_action(env, "red", 1, bowler_idx)
                if act is not None and env.battle_state.players[1].elixir_milli >= 4000:
                    red_act = act
                    played[1] = True

            for seat, frame, obs, bridge, cast_flag in (
                (0, af, aobs, ab, "blue"),
                (1, of, oobs, ob, "red"),
            ):
                if not obs["players"][seat].get("ability_state"):
                    continue
                ability_seen[seat] = True
                state = next(iter(obs["players"][seat]["ability_state"].values()))
                if seat == 0:
                    assert state["ability_id"] == "IceGolemiteHero_Ability"
                    assert state["elixir_cost"] == 2.0
                else:
                    assert state["ability_id"] == "BowlerHeroAbility"
                    assert state["elixir_cost"] == 2.0
                assert bridge._v2_hero_uid is not None
                assert obs["action_mask"]["kinds"]["activate_ability"] is True
                assert obs["action_mask"]["ability_sources"] == [state["source_entity"]]

                # Candidate availability in the V4 tensorizer batch.
                if not candidate_seen[seat]:
                    observation = fe.ObservationV1.from_mapping(obs)
                    batch = bridge._tensorizer.tensorize(observation, validate=False)
                    variants = batch.candidates.variant[batch.candidates.mask]
                    candidate_seen[seat] = bool((variants == CANDIDATE_ABILITY).any())

                # Forced activate_ability -> AbilityPlay -> parser ability int.
                if not cast[seat]:
                    play = bridge._actions_to_play(
                        frame, seat,
                        [{"kind": "activate_ability",
                          "ability_id": state["ability_id"], "button": 0}],
                    )
                    assert isinstance(play, AbilityPlay)
                    assert play.card == ("IceGolemite" if seat == 0 else "Bowler")
                    assert play.button == 0
                    encoded = fe.encode_play(env, play, seat)
                    assert encoded == env.action_parser.n_tile_actions
                    if seat == 0:
                        blue_act = encoded
                    else:
                        red_act = encoded
                    bridge.sent(True, play)
                    cast[seat] = True

            env.step({"blue": blue_act, "red": red_act})
            if cast[0] and cast[1] and candidate_seen[0] and candidate_seen[1]:
                break

        assert all(played.values()), f"heroes not deployed: {played}"
        assert all(ability_seen.values()), f"ability_state not observed: {ability_seen}"
        assert all(candidate_seen.values()), f"ability candidate missing: {candidate_seen}"
        assert all(cast.values()), f"ability not emitted: {cast}"
        assert ab.proof_counters.ability_presses_by_card == {"IceGolemite": 1}
        assert ob.proof_counters.ability_presses_by_card == {"Bowler": 1}
        # Both ability actions bypassed the 38-tick shadow queue in the real env.
        assert env.shadow_stats["ability_direct_actions"] - before_direct == 2
    finally:
        env.close()


def test_lockstep_games_v2_real_short_rollout(r3_model) -> None:
    def factory(dms):
        return ag2.build_accurate_env_v2(HOG26_HERO_IG, OPP_DECK, decision_ms=dms)

    spec = {
        "policy_key": "v80",
        "deck_pair": [list(HOG26_HERO_IG.cards), list(OPP_DECK.cards)],
        "seat": 0,
        "seed": 1234,
        "opp_kind": "v80",
        "dname": "l4_bowler_gs_ram",
        "seat_forms": SEAT_FORMS,
        "env_factory": factory,
    }
    lanes = fe._lockstep_games(
        r3_model, agent_mode="argmax", agent_gate_bias=1.5, capture=False,
        opp_models={"v80": r3_model}, specs=[spec], device="cpu",
        decision_ms=250, max_sim_seconds=30, bridge_v2=True,
    )
    assert len(lanes) == 1
    lane = lanes[0]
    assert lane["bridge_v2"] is True
    assert lane["interrupted"] is False
    assert lane["end_reason"] in ("terminated", "truncated")
    assert lane["steps"] > 0
    assert lane["plays"], "agent should have played cards"
    # Both seat counters exist and abilities are never double-counted as cards.
    for key in ("ability_plays", "agent_ability_plays", "opp_ability_plays"):
        assert isinstance(lane[key], Counter)
    assert lane["ability_plays"] == lane["agent_ability_plays"] + lane["opp_ability_plays"]
    assert sum(lane["plays"].values()) == lane["ab"].proof_counters.total_card_plays
    assert sum(lane["agent_ability_plays"].values()) == lane["ab"].proof_counters.total_ability_presses
    assert sum(lane["opp_ability_plays"].values()) == lane["ob"].proof_counters.total_ability_presses
    assert lane["ab"].proof_counters.total_hero_plays >= 1
    assert lane["ob"].proof_counters.total_hero_plays >= 1
    # At least one seat's hero produced a live ability_state candidate.
    assert lane["agent_ability_state_ticks"] > 0 or lane["opp_ability_state_ticks"] > 0
    # Any ability action that was actually selected routed directly in env.
    env = lane["env"]
    assert getattr(env, "shadow_stats", {}).get("ability_direct_actions", 0) == sum(
        lane["ability_plays"].values()
    )
