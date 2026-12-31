"""Generic-hero tests for hog26.firstlight_bridge_v2 ability synthesis.

Verifies that HeroCodingV2Mixin no longer assumes IceGolemite-only Snowstorm
gating / Musketeer-only pricing when emitting ``ability_state`` and
``action_mask`` for any hero with a verified ``HERO_ABILITY_SPECS`` entry,
while preserving IceGolemite's snowstorm="off" suppression and never
fabricating state for ``UNSUPPORTED_HERO_ABILITIES`` (GoldenKnight).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hog26 import firstlight_bridge_v2 as bv2
from hog26 import hero_coding_v2 as hc
from hog26.firstlight_bridge import Play


class _GenericParentBridge:
    def __init__(
        self,
        *,
        team: int = 0,
        card_ids: dict[str, int] | None = None,
        entity_ids: dict[int, int] | None = None,
    ) -> None:
        self.team = team
        self._card_ids = dict(card_ids or {})
        self.specs = {
            int(cid): {"name": name} for name, cid in self._card_ids.items()
        }
        self._decks = ((), ())
        self._own_play_counts: dict[str, int] = {}
        self._entity_ids = dict(entity_ids or {77: 707})
        self.hero_coding = "off"
        self.enable_hero_abilities = False

    def _fl_card_id(self, name: str) -> int | None:
        return self._card_ids.get(hc.normalize_card_name(name))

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


class _GenericBridgeV2(bv2.HeroCodingV2Mixin, _GenericParentBridge):
    def __init__(
        self,
        *,
        hero: str,
        card_id: int,
        stage3_hero_coding: str = "on",
        snowstorm: str = "off",
        entity_ids: dict[int, int] | None = None,
    ) -> None:
        self._init_v2_state(
            stage3_hero_coding=stage3_hero_coding,
            snowstorm=snowstorm,
            equipped_evo=(),
            equipped_hero=(hero,),
        )
        super().__init__(
            card_ids={hc.normalize_card_name(hero): card_id},
            entity_ids=entity_ids,
        )


def _frame(
    tick: int,
    elixir_milli: int,
    *,
    hero_name: str,
    uid: int = 77,
    hp: int = 1000,
    max_hp: int = 1000,
    hero_flag: bool = False,
    team: int = 0,
) -> SimpleNamespace:
    unit = SimpleNamespace(
        uid=uid,
        team=team,
        name=hero_name,
        hp=hp,
        max_hp=max_hp,
        hero=hero_flag,
        extra={},
    )
    own = SimpleNamespace(elixir_milli=elixir_milli, evo=[])
    other = SimpleNamespace(elixir_milli=5000, evo=[])
    players = (own, other) if team == 0 else (other, own)
    return SimpleNamespace(tick=tick, players=players, units=(unit,))


def test_bowler_generic_ability_ignores_snowstorm_off_gate_but_coding_gates() -> None:
    b = _GenericBridgeV2(hero="Bowler", card_id=26000099, stage3_hero_coding="on", snowstorm="off")

    # First sight at tick 100 records spawn tick; Bowler needs min_alive_ticks=20.
    obs0 = b._build_observation(_frame(100, 5000, hero_name="BowlerHero"), 0)
    assert obs0["action_mask"]["ability_sources"] == []

    # At tick 120 with 2.0 elixir -> Bowler ability ready (snowstorm="off" must NOT block).
    obs1 = b._build_observation(_frame(120, 2000, hero_name="BowlerHero"), 0)
    states = obs1["players"][0]["ability_runtime_states"]
    assert len(states) == 1
    st = states[0]
    assert st["ability_id"] == "BowlerHeroAbility"
    assert st["elixir_cost"] == 2.0
    assert st["charges"] == 1
    assert st["source_entity"] == 707
    assert st["attributes"]["single_use"] is True
    assert st["attributes"]["cooldown_ticks"] == 0
    assert st["attributes"]["radius_tiles"] == 2.0
    assert set(obs1["players"][0]["ability_state"]) == {"BowlerHeroAbility"}
    assert obs1["action_mask"]["kinds"]["activate_ability"] is True
    assert obs1["action_mask"]["ability_sources"] == [707]
    prov = obs1["players"][0]["runtime_provenance"]["field_evidence"]
    assert prov["ability_runtime_states"] in {
        "native_authoritative",
        "native_derived",
        "static_declared",
        "not_applicable",
        "unknown",
    }
    assert prov["evolution_runtime_states"] in {
        "native_authoritative",
        "native_derived",
        "static_declared",
        "not_applicable",
        "unknown",
    }

    # 1.999 elixir is insufficient for Bowler's 2.0 cost.
    obs_low = b._build_observation(_frame(120, 1999, hero_name="BowlerHero"), 0)
    assert obs_low["action_mask"]["ability_sources"] == []
    assert obs_low["players"][0]["ability_state"] == {}

    # Emit real ability play with Bowler card/id/button.
    play = b._actions_to_play(
        _frame(120, 2000, hero_name="BowlerHero"), 0, [{"kind": "activate_ability"}]
    )
    assert isinstance(play, Play)
    assert play.card == "Bowler"
    assert play.button == 0
    assert play.tick == 120
    assert play.ability_id == "BowlerHeroAbility"
    assert len(b.ability_emits) == 1
    assert b.ability_emits[0]["ability_id"] == "BowlerHeroAbility"
    assert b.proof_counters.ability_presses_by_card == {"Bowler": 1}
    assert b.proof_counters.ability_elixir_debited == 2.0

    # Single-use spent for this deployment even with plenty of elixir later.
    b.sent(True, play)
    assert b.proof_counters.total_card_plays == 0
    assert b.proof_counters.total_hero_plays == 0
    obs_spent = b._build_observation(_frame(1112, 10000, hero_name="BowlerHero"), 0)
    assert obs_spent["action_mask"]["ability_sources"] == []
    dropped = b._actions_to_play(
        _frame(1112, 10000, hero_name="BowlerHero"), 0, [{"kind": "activate_ability"}]
    )
    assert dropped is None

    # Fresh deployment (new uid) restores the single-use charge.
    b._entity_ids[88] = 808
    b._build_observation(_frame(1200, 5000, hero_name="BowlerHero", uid=88), 0)
    obs_new = b._build_observation(_frame(1220, 5000, hero_name="BowlerHero", uid=88), 0)
    assert obs_new["action_mask"]["ability_sources"] == [808]

    # Default coding-off mode still suppresses generic hero abilities.
    b_off = _GenericBridgeV2(hero="Bowler", card_id=26000099, stage3_hero_coding="off", snowstorm="off")
    b_off._build_observation(_frame(100, 10000, hero_name="BowlerHero"), 0)
    obs_off = b_off._build_observation(_frame(200, 10000, hero_name="BowlerHero"), 0)
    assert obs_off["action_mask"]["ability_sources"] == []
    assert "activate_ability" not in obs_off["action_mask"]["kinds"]


def test_generic_hero_activated_via_snowstorm_ability_mode_flag() -> None:
    # snowstorm="on" is still a valid way to turn on hero ability mode for any hero.
    b = _GenericBridgeV2(hero="Bowler", card_id=26000099, stage3_hero_coding="off", snowstorm="on")
    assert b.stage3_hero_coding == "on"
    b._build_observation(_frame(100, 5000, hero_name="BowlerHero"), 0)
    obs = b._build_observation(_frame(120, 2000, hero_name="BowlerHero"), 0)
    assert obs["action_mask"]["ability_sources"] == [707]
    st = obs["players"][0]["ability_runtime_states"][0]
    assert st["ability_id"] == "BowlerHeroAbility"
    assert st["elixir_cost"] == 2.0


def test_archer_queen_normalized_name_and_cost_one_elixir() -> None:
    # Space-containing equipped name must normalize to ArcherQueen.
    b = _GenericBridgeV2(hero="Archer Queen", card_id=26000100, stage3_hero_coding="on", snowstorm="off")
    assert b.stage3_equipped_hero == ("ArcherQueen",)

    b._build_observation(
        _frame(100, 5000, hero_name="ArcherQueen", hero_flag=True), 0
    )
    # Below 1.0 elixir -> unavailable.
    obs_low = b._build_observation(
        _frame(120, 999, hero_name="ArcherQueen", hero_flag=True), 0
    )
    assert obs_low["action_mask"]["ability_sources"] == []

    obs = b._build_observation(
        _frame(120, 1000, hero_name="ArcherQueen", hero_flag=True), 0
    )
    st = obs["players"][0]["ability_runtime_states"][0]
    assert st["ability_id"] == "ArcherQueenRapid"
    assert st["elixir_cost"] == 1.0
    assert st["attributes"]["single_use"] is True
    assert st["attributes"]["radius_tiles"] == 0.0
    assert obs["action_mask"]["kinds"]["activate_ability"] is True
    assert obs["action_mask"]["ability_sources"] == [707]

    play = b._actions_to_play(
        _frame(120, 1000, hero_name="ArcherQueen", hero_flag=True),
        0,
        [{"kind": "activate_ability"}],
    )
    assert play is not None
    assert play.card == "ArcherQueen"
    assert play.ability_id == "ArcherQueenRapid"
    assert b.proof_counters.ability_presses_by_card == {"ArcherQueen": 1}
    assert b.proof_counters.ability_elixir_debited == 1.0


def test_little_prince_generic_ability_cost_three_elixir() -> None:
    b = _GenericBridgeV2(hero="LittlePrince", card_id=26000150, stage3_hero_coding="on", snowstorm="off")
    b._build_observation(
        _frame(100, 5000, hero_name="LittlePrince", hero_flag=True), 0
    )
    obs_low = b._build_observation(
        _frame(120, 2999, hero_name="LittlePrince", hero_flag=True), 0
    )
    assert obs_low["action_mask"]["ability_sources"] == []

    obs = b._build_observation(
        _frame(120, 3000, hero_name="LittlePrince", hero_flag=True), 0
    )
    st = obs["players"][0]["ability_runtime_states"][0]
    assert st["ability_id"] == "ChampGuardianAbility"
    assert st["elixir_cost"] == 3.0
    assert st["attributes"]["single_use"] is True
    assert st["attributes"]["radius_tiles"] == 4.0
    assert obs["action_mask"]["ability_sources"] == [707]


def test_boss_bandit_two_charges_cooldown_60_ticks() -> None:
    b = _GenericBridgeV2(hero="BossBandit", card_id=26000160, stage3_hero_coding="on", snowstorm="off")
    b._build_observation(_frame(100, 5000, hero_name="BossBanditHero"), 0)
    obs = b._build_observation(_frame(120, 5000, hero_name="BossBanditHero"), 0)
    st = obs["players"][0]["ability_runtime_states"][0]
    assert st["ability_id"] == "BossBandit_ability"
    assert st["elixir_cost"] == 1.0
    assert st["charges"] == 2
    assert st["attributes"]["single_use"] is False
    assert st["attributes"]["cooldown_ticks"] == 60

    play1 = b._actions_to_play(
        _frame(120, 5000, hero_name="BossBanditHero"), 0, [{"kind": "activate_ability"}]
    )
    assert play1 is not None and play1.card == "BossBandit"
    assert b.proof_counters.ability_presses_by_card == {"BossBandit": 1}

    # 50 ticks elapsed (< 60 tick cooldown): still unavailable.
    b._build_observation(_frame(170, 5000, hero_name="BossBanditHero"), 0)
    obs_cd = b._build_observation(_frame(170, 5000, hero_name="BossBanditHero"), 0)
    assert obs_cd["action_mask"]["ability_sources"] == []
    assert b._actions_to_play(
        _frame(170, 5000, hero_name="BossBanditHero"), 0, [{"kind": "activate_ability"}]
    ) is None

    # 60 ticks elapsed: cooldown satisfied again (not single-use).
    obs_ready = b._build_observation(_frame(180, 5000, hero_name="BossBanditHero"), 0)
    assert obs_ready["action_mask"]["ability_sources"] == [707]
    play2 = b._actions_to_play(
        _frame(180, 5000, hero_name="BossBanditHero"), 0, [{"kind": "activate_ability"}]
    )
    assert play2 is not None and play2.tick == 180
    assert b.proof_counters.ability_presses_by_card == {"BossBandit": 2}
    assert b.proof_counters.ability_elixir_debited == 2.0


def test_ice_golemite_snowstorm_off_still_suppresses_unchanged() -> None:
    b = _GenericBridgeV2(
        hero="IceGolemite",
        card_id=hc.HOG26_LIVE_CARD_IDS["IceGolemite"],
        stage3_hero_coding="on",
        snowstorm="off",
    )
    b._build_observation(_frame(100, 10000, hero_name="IceGolemiteHero"), 0)
    obs = b._build_observation(_frame(200, 10000, hero_name="IceGolemiteHero"), 0)
    assert obs["action_mask"]["ability_sources"] == []
    assert "activate_ability" not in obs["action_mask"]["kinds"]
    assert obs["players"][0]["ability_state"] == {}
    assert b._actions_to_play(
        _frame(200, 10000, hero_name="IceGolemiteHero"), 0, [{"kind": "activate_ability"}]
    ) is None
    assert b.ability_emits == []
    assert b.proof_counters.total_ability_presses == 0


def test_golden_knight_unsupported_never_fabricates_ability_state() -> None:
    assert "GoldenKnight" in hc.UNSUPPORTED_HERO_ABILITIES
    assert "GoldenKnight" not in hc.HERO_ABILITY_SPECS
    assert hc.ability_spec_for_card("Golden Knight") is None

    b = _GenericBridgeV2(
        hero="Golden Knight",
        card_id=26000170,
        stage3_hero_coding="on",
        snowstorm="on",
    )
    assert b.stage3_equipped_hero == ("GoldenKnight",)
    b._build_observation(_frame(100, 10000, hero_name="GoldenKnightHero"), 0)
    obs = b._build_observation(_frame(200, 10000, hero_name="GoldenKnightHero"), 0)
    assert obs["players"][0]["ability_state"] == {}
    assert "ability_runtime_states" not in obs["players"][0]
    assert obs["action_mask"]["ability_sources"] == []
    assert "activate_ability" not in obs["action_mask"]["kinds"]
    assert b._v2_hero_uid is None

    dropped = b._actions_to_play(
        _frame(200, 10000, hero_name="GoldenKnightHero"), 0, [{"kind": "activate_ability"}]
    )
    assert dropped is None
    assert b.ability_emits == []
    assert b.proof_counters.total_ability_presses == 0
    assert b.proof_counters.ability_presses_by_card == {}
    assert b.proof_counters.ability_elixir_debited == 0.0


def test_v4_catalog_missing_contract_hero_is_not_ability_coded() -> None:
    # IceWizard/ElectroWizard have HERO_ABILITY_SPECS entries (engine data)
    # but no ability contract in the pinned FirstLight V4 ability catalog; the
    # bridge must not mark them as V4 hero roles nor expose ability state
    # (otherwise episode start fails with "needs exactly one ability contract").
    b = _GenericBridgeV2(
        hero="IceWizard",
        card_id=26000023,
        stage3_hero_coding="on",
        snowstorm="on",
    )
    b.specs[26000023]["ability_ids"] = []
    assert b._v4_ability_contract_ok("IceWizard") is False
    assert b._v4_supported_equipped_heroes() == ()
    assert b._ability_enabled_for("IceWizard") is False

    b._build_observation(_frame(100, 10000, hero_name="IceWizardHero"), 0)
    obs = b._build_observation(_frame(200, 10000, hero_name="IceWizardHero"), 0)
    assert obs["players"][0]["ability_state"] == {}
    assert obs["action_mask"]["ability_sources"] == []
    assert "activate_ability" not in obs["action_mask"]["kinds"]
    # Hand form code must not claim hero form role for a catalog-unsupported hero.
    hand_player = SimpleNamespace(evo=[])
    assert b._hand_form_code(hand_player, "IceWizard") == 0

    # A supported hero with a real ability contract still works.
    ok = _GenericBridgeV2(
        hero="Bowler",
        card_id=26000034,
        stage3_hero_coding="on",
        snowstorm="on",
    )
    ok.specs[26000034]["ability_ids"] = ["BowlerHeroAbility"]
    assert ok._v4_ability_contract_ok("Bowler") is True
    ok._build_observation(_frame(100, 10000, hero_name="BowlerHero"), 0)
    obs_ok = ok._build_observation(_frame(200, 10000, hero_name="BowlerHero"), 0)
    assert obs_ok["action_mask"]["ability_sources"] == [707]
    assert "BowlerHeroAbility" in obs_ok["players"][0]["ability_state"]
