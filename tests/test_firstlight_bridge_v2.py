"""Unit tests for hog26.firstlight_bridge_v2 (verifies all 3 bridge bug fixes)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hog26 import firstlight_bridge_v2 as bv2
from hog26 import hero_coding_v2 as hc
from hog26.firstlight_bridge import Play


class _FakeParentBridge:
    """Minimal stand-in for FirstLightBridge to unit-test HeroCodingV2Mixin fast."""

    def __init__(self, *, team: int = 0) -> None:
        self.team = team
        self._decks = (
            tuple(hc.HOG26_LIVE_CARD_IDS[c] for c in hc.HOG26_HERO_IG_CARDS),
            tuple(hc.HOG26_LIVE_CARD_IDS[c] for c in hc.HOG26_HERO_IG_CARDS),
        )
        self._own_play_counts: dict[str, int] = {}
        self.specs = {
            hc.HOG26_LIVE_CARD_IDS["Skeletons"]: {"name": "Skeletons", "evo_form": "Skeletons_EV1"},
            hc.HOG26_LIVE_CARD_IDS["Cannon"]: {"name": "Cannon", "evo_form": "Cannon_EV1"},
            hc.HOG26_LIVE_CARD_IDS["Musketeer"]: {"name": "Musketeer", "ability_ids": ["Musketeer_hero_Ability"]},
            hc.HOG26_LIVE_CARD_IDS["IceGolemite"]: {"name": "Ice Golemite", "ability_ids": ["IceGolemiteHero_Ability"]},
        }
        self._entity_ids = {77: 707}
        self.hero_coding = "off"
        self.enable_hero_abilities = False

    def _fl_card_id(self, name: str) -> int | None:
        return hc.HOG26_LIVE_CARD_IDS.get(hc.normalize_card_name(name))

    def reset(self) -> None:
        return None

    def _build_observation(self, frame, team: int) -> dict:
        return {
            "players": [
                {"ability_state": {}},
                {"ability_state": {}},
            ],
            "action_mask": {
                "kinds": {"wait": True, "play_card": True},
                "ability_sources": [],
            },
        }

    def _actions_to_play(self, frame, team: int, actions, *args, **kwargs):
        return None

    def sent(self, ok: bool, play=None, *args, **kwargs):
        return None


class _TestBridgeV2(bv2.HeroCodingV2Mixin, _FakeParentBridge):
    def __init__(self, *, stage3_hero_coding: str = "off", snowstorm: str = "off") -> None:
        self._init_v2_state(stage3_hero_coding=stage3_hero_coding, snowstorm=snowstorm)
        super().__init__(team=0)


def _frame(
    tick: int,
    elixir_milli: int,
    *,
    unit_name: str = "IceGolemiteHero",
    hp: int = 900,
    uid: int = 77,
    extra: dict | None = None,
) -> SimpleNamespace:
    unit = SimpleNamespace(uid=uid, team=0, name=unit_name, hp=hp, max_hp=1000, extra=extra or {})
    p0 = SimpleNamespace(elixir_milli=elixir_milli, evo=[])
    p1 = SimpleNamespace(elixir_milli=5000, evo=[])
    return SimpleNamespace(tick=tick, players=(p0, p1), units=(unit,))


def test_bug1_fix_form_tags_only_marks_equipped_hero() -> None:
    b_on = _TestBridgeV2(stage3_hero_coding="on", snowstorm="off")
    tags = b_on._form_tags_for(SimpleNamespace(evo=[]), b_on._decks[0])
    # HogRider, Musketeer(0!), IceGolemite(2!), Cannon(1!), Fireball, Log, Skeletons(1!), IceSpirits
    assert tags == (0, 0, 2, 1, 0, 0, 1, 0)
    # Must NOT mark Musketeer (index 1).
    assert tags[1] == 0
    # Opp deck should never get our hero slot.
    opp_tags = b_on._form_tags_for(SimpleNamespace(evo=[]), (26000021, 26000014, 26000038, 27000000, 28000000, 28000011, 26000010, 26000031))
    assert all((t & 2) == 0 for t in opp_tags)


def test_bug2_and_bug3_fix_snowstorm_cost_single_use_and_real_play() -> None:
    b = _TestBridgeV2(stage3_hero_coding="off", snowstorm="on")
    # Snowstorm ON auto-upgrades stage3_hero_coding to ON.
    assert b.stage3_hero_coding == "on"

    # First sight records spawn tick = 100; IceGolemite needs min_alive_ticks=20.
    obs0 = b._build_observation(_frame(100, 2500), 0)
    assert obs0["action_mask"]["ability_sources"] == []

    # At tick 120 with 2.0 elixir -> MUST offer IceGolemiteHero_Ability at cost 2.0 (NOT 3.0!).
    obs1 = b._build_observation(_frame(120, 2000), 0)
    st = obs1["players"][0]["ability_runtime_states"][0]
    assert st["ability_id"] == "IceGolemiteHero_Ability"
    assert st["elixir_cost"] == 2.0
    assert st["charges"] == 1
    assert st["attributes"]["single_use"] is True
    assert st["attributes"]["charges"] == 1
    assert st["attributes"]["cooldown_ticks"] == 0
    # Must use valid SemanticEvidenceLevel enum values from FirstLight contracts.
    prov = obs1["players"][0]["runtime_provenance"]["field_evidence"]
    valid_levels = {"native_authoritative", "native_derived", "static_declared", "not_applicable", "unknown"}
    assert prov["ability_runtime_states"] in valid_levels
    assert prov["evolution_runtime_states"] in valid_levels
    assert obs1["action_mask"]["kinds"]["activate_ability"] is True
    assert obs1["action_mask"]["ability_sources"] == [707]

    # Emit ability at tick 120 => returns real AbilityPlay with .button and populates ability_emits.
    play = b._actions_to_play(_frame(120, 2000), 0, [{"kind": "activate_ability"}])
    assert isinstance(play, Play)
    assert play.button == 0
    assert play.card == "IceGolemite"
    assert play.tick == 120
    assert len(b.ability_emits) == 1
    assert b.ability_emits[0]["ability_id"] == "IceGolemiteHero_Ability"
    assert b.proof_counters.total_ability_presses == 1
    assert b.proof_counters.ability_elixir_debited == 2.0

    # Confirming the ability Play must NOT double-count it as a hero card play.
    b.sent(True, play)
    assert b.proof_counters.total_card_plays == 0
    assert b.proof_counters.total_hero_plays == 0

    # Single-use: even 1000 ticks later on the same uid, ability stays spent.
    obs_spent = b._build_observation(_frame(1112, 10000), 0)
    assert obs_spent["action_mask"]["ability_sources"] == []
    dropped = b._actions_to_play(_frame(1112, 10000), 0, [{"kind": "activate_ability"}])
    assert dropped is None
    assert b.proof_counters.total_ability_presses == 1

    # New deployed hero uid resets single-use charge cleanly.
    b._entity_ids[88] = 808
    b._build_observation(_frame(1200, 5000, uid=88), 0)
    assert b._v2_last_ability_tick is None
    obs_new = b._build_observation(_frame(1220, 5000, uid=88), 0)
    assert obs_new["action_mask"]["ability_sources"] == [808]


def test_plain_ice_golemite_not_matched_as_hero_source() -> None:
    b = _TestBridgeV2(stage3_hero_coding="on", snowstorm="on")
    # Plain IceGolemite (no Hero suffix, no STATUS_HERO bit) must NOT match.
    b._build_observation(_frame(100, 10000, unit_name="IceGolemite", extra={"status_flags": 0}), 0)
    obs = b._build_observation(_frame(150, 10000, unit_name="IceGolemite", extra={"status_flags": -1}), 0)
    assert obs["action_mask"]["ability_sources"] == []
    assert b._v2_hero_uid is None
    assert b._actions_to_play(_frame(150, 10000, unit_name="IceGolemite"), 0, [{"kind": "activate_ability"}]) is None
    assert b.proof_counters.total_ability_presses == 0
    assert b.ability_emits == []

    # STATUS_HERO bit (16) safely qualifies even if runtime name omits suffix.
    b._build_observation(_frame(200, 10000, unit_name="IceGolemite", extra={"status_flags": 16}), 0)
    obs_flag = b._build_observation(_frame(220, 10000, unit_name="IceGolemite", extra={"status_flags": 16}), 0)
    assert obs_flag["action_mask"]["ability_sources"] == [707]


def test_dropped_ability_does_not_burn_charge_or_increment_counters() -> None:
    b = _TestBridgeV2(stage3_hero_coding="on", snowstorm="on")
    b._build_observation(_frame(100, 1000), 0)
    b._build_observation(_frame(120, 1000), 0)
    # Insufficient elixir (1.0 < 2.0): dropped cleanly.
    p = b._actions_to_play(_frame(120, 1000), 0, [{"kind": "activate_ability"}])
    assert p is None
    assert b._v2_last_ability_tick is None
    assert b.proof_counters.ability_presses_by_card == {}
    assert b.proof_counters.ability_elixir_debited == 0.0
    assert b.ability_emits == []


def test_sent_false_rolls_back_ability_press_and_single_use() -> None:
    b = _TestBridgeV2(stage3_hero_coding="on", snowstorm="on")
    b._build_observation(_frame(100, 5000), 0)
    b._build_observation(_frame(120, 5000), 0)
    p = b._actions_to_play(_frame(120, 5000), 0, [{"kind": "activate_ability"}])
    assert p is not None and p.button == 0
    assert b._v2_last_ability_tick == 120
    assert b.proof_counters.ability_presses_by_card == {"IceGolemite": 1}

    # Refused tap rolls back single-use charge AND proof counters.
    b.sent(False, p)
    assert b._v2_last_ability_tick is None
    assert b.proof_counters.ability_presses_by_card == {}
    assert b.proof_counters.ability_elixir_debited == 0.0

    # Retrying succeeds cleanly on the same hero uid.
    p2 = b._actions_to_play(_frame(125, 5000), 0, [{"kind": "activate_ability"}])
    assert p2 is not None and p2.button == 0 and p2.tick == 125
    assert b.proof_counters.total_ability_presses == 1
    assert b.proof_counters.ability_elixir_debited == 2.0


def test_snowstorm_off_never_emits_ability() -> None:
    b = _TestBridgeV2(stage3_hero_coding="on", snowstorm="off")
    b._build_observation(_frame(100, 10000), 0)
    obs = b._build_observation(_frame(200, 10000), 0)
    assert obs["action_mask"]["ability_sources"] == []
    assert "activate_ability" not in obs["action_mask"]["kinds"]


def test_hand_form_code_uses_engine_evo_truth_when_present() -> None:
    b = _TestBridgeV2(stage3_hero_coding="on", snowstorm="off")
    # Engine reports Skeletons (26000010) next play IS evolved despite own_play_counts=0.
    p_evo = SimpleNamespace(evo=[[26000010, 2, 1, 2], [27000000, 0, 0, 2]])
    assert b._hand_form_code(p_evo, "Skeletons") == 1
    assert b._hand_form_code(p_evo, "Cannon") == 0
    assert b._hand_form_code(p_evo, "IceGolemite") == 2
    assert b._hand_form_code(p_evo, "Musketeer") == 0


def test_proof_counters_track_sent_evo_and_hero_plays() -> None:
    b = _TestBridgeV2(stage3_hero_coding="on", snowstorm="on")
    b._own_play_counts = {"Skeletons": 2, "Cannon": 0}
    b.sent(True, SimpleNamespace(card="Skeletons"))
    b.sent(True, SimpleNamespace(card="Cannon"))
    b.sent(True, SimpleNamespace(card="IceGolemite"))
    d = b.proof_counters.to_dict()
    assert d["total_card_plays"] == 3
    assert d["evo_plays_by_card"] == {"Skeletons": 1}
    assert d["hero_plays_by_card"] == {"IceGolemite": 1}


def test_record_ability_spend_records_external_tap() -> None:
    b = _TestBridgeV2(stage3_hero_coding="on", snowstorm="on")
    b._v2_last_tick = 321
    b.record_ability_spend(2.0)
    assert b._v2_external_ability_spend == 2.0
    assert b._v2_last_ability_tick == 321
    assert b._v2_last_ability_cost == 2.0


def test_v2_reset_clears_episode_state_and_proof_counters() -> None:
    b = _TestBridgeV2(stage3_hero_coding="on", snowstorm="on")
    b._build_observation(_frame(100, 5000, uid=77), 0)
    b._build_observation(_frame(120, 5000, uid=77), 0)
    play = b._actions_to_play(_frame(120, 5000, uid=77), 0, [{"kind": "activate_ability"}])
    assert play is not None
    assert b._v2_hero_uid == 77
    assert b._v2_last_ability_tick == 120
    assert len(b.ability_emits) == 1
    assert b.proof_counters.total_ability_presses == 1

    b.reset()
    assert b._v2_hero_uid is None
    assert b._v2_hero_spawn_tick is None
    assert b._v2_last_ability_tick is None
    assert b._v2_last_ability_card is None
    assert b._v2_last_ability_cost == 0.0
    assert b._v2_external_ability_spend == 0.0
    assert b._v2_last_tick == 0
    assert b.ability_emits == []
    assert b.proof_counters.total_ability_presses == 0
    assert b.proof_counters.total_card_plays == 0
    assert b.proof_counters.ability_elixir_debited == 0.0


def test_v2_dying_hero_then_new_uid_restores_single_use_charge() -> None:
    b = _TestBridgeV2(stage3_hero_coding="on", snowstorm="on")
    b._entity_ids = {1: 101, 2: 202}

    # Deploy uid=1, spend single-use charge.
    b._build_observation(_frame(100, 5000, uid=1), 0)
    b._build_observation(_frame(120, 5000, uid=1), 0)
    p1 = b._actions_to_play(_frame(120, 5000, uid=1), 0, [{"kind": "activate_ability"}])
    assert p1 is not None
    assert b._v2_last_ability_tick == 120

    # uid=1 dies (hp=0 / absent): clears hero uid and last ability tick.
    empty_frame = SimpleNamespace(
        tick=150,
        players=(SimpleNamespace(elixir_milli=5000, evo=[]), SimpleNamespace(elixir_milli=5000, evo=[])),
        units=(SimpleNamespace(uid=1, team=0, name="IceGolemiteHero", hp=0, max_hp=1000, extra={}),),
    )
    obs_dead = b._build_observation(empty_frame, 0)
    assert obs_dead["action_mask"]["ability_sources"] == []
    assert b._v2_hero_uid is None
    assert b._v2_last_ability_tick is None

    # Deploy uid=2 later -> single-use charge is restored cleanly.
    b._build_observation(_frame(200, 5000, uid=2), 0)
    obs_ready = b._build_observation(_frame(220, 5000, uid=2), 0)
    assert obs_ready["action_mask"]["ability_sources"] == [202]
    p2 = b._actions_to_play(_frame(220, 5000, uid=2), 0, [{"kind": "activate_ability"}])
    assert p2 is not None and p2.tick == 220
    assert b.proof_counters.total_ability_presses == 2


def test_firstlight_bridge_v2_mro_calls_mixin_reset() -> None:
    assert bv2.FirstLightBridgeV2.reset is bv2.HeroCodingV2Mixin.reset
    assert bv2.SyncedFirstLightBridgeV2.reset is bv2.HeroCodingV2Mixin.reset
