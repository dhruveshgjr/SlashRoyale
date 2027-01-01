"""End-to-end pre-training readiness gate tests (fast, <10s, no training/evals).

Verifies all 6 critical fixes plus projectile parity and live_pool_eval reporting:
1. L16 cards == L16 towers (HogRider max_hp == 2711, Musketeer == 1153, Princess == 4858).
2. randomize_shuffle=True varies opening hands across seeds; ShuffleMode.NONE is deterministic.
3. Asymmetric delay (40, 15) / (38, 13) flips cleanly with seat=0 vs seat=1.
4. elixir_regen_scale=1.0 default preserves exact 10_000 full elixir.
5. Hero IceGolemite Snowstorm is single-use (max_charges=1), bypasses the 38-tick shadow
   queue, emits AbilityPlay(Play) (encode_play == 2304), refuses plain non-Hero
   IceGolemite, refuses second cast on same uid, and rolls back on sent(False).
6. New-card aliases: MinionGiant -> LavaHound, WarmSpell -> Heal,
   MergeMaiden_Normal -> MergeMaiden, RoyalDelivery native, counter_efficiency agrees.
7. Real royalesim Fireball cast & Musketeer projectile flow through
   fl_tournament.state_to_frame into valid in-bounds Projectile objects (0..18000, 0..32000)
   with per-tick speeds inside firstlight_bridge's 80.0..1500.0 band.
8. live_pool_eval.summarize / render_report emit actual pool path, gym, opp_gate
   distribution (no hardcoded 0.50), delay_mode, overtime_strict, and tie_at_3600_count.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
from royalegym.protocol import ShuffleMode

from hog26 import accurate_gym_v2 as ag2
from hog26 import counter_efficiency as ce
from hog26 import hero_coding_v2 as hc
from hog26 import live_pool as lp
from hog26 import live_pool_eval as lpe
from hog26.finetune_everlight import encode_play
from hog26.firstlight_bridge import CARD_ALIASES, FORM_ALIASES, FirstLightBridge, Play
from hog26.firstlight_bridge_v2 import AbilityPlay, HeroCodingV2Mixin
from hog26.fl_tournament import state_to_frame
from hog26.league4_sim import DEFAULT_CLIENT, HOG26_HERO_IG, DeckSpec


def _find_slot(cards, player, name: str) -> int | None:
    for slot, cid in enumerate(player.hand):
        if cards[int(cid)].name == name:
            return slot
    return None


def test_1_l16_cards_match_l16_towers() -> None:
    red = DeckSpec(
        name="l16_probe",
        cards=("Fireball", "Musketeer", "HogRider", "Cannon", "IceGolemite", "Log", "Skeletons", "IceSpirits"),
    )
    env = ag2.build_accurate_env_v2(
        HOG26_HERO_IG,
        red,
        client=DEFAULT_CLIENT,
        decision_ms=50,
        randomize_shuffle=False,
        deploy_delay_ticks=0,
        cycle_delay_ticks=0,
    )
    try:
        env.reset(seed=42)
        cards = env.engine.cards()
        st0 = env.battle_state
        # Princess towers are indices 1 and 2 (index 0 = King tower 7728).
        assert list(st0.players[0].tower_max_hp) == [7728, 4858, 4858]
        assert list(st0.players[1].tower_max_hp) == [7728, 4858, 4858]
        for _ in range(120):
            env.step({"blue": 0, "red": 0})
        st = env.battle_state
        a0 = int(env.action_parser.encode(_find_slot(cards, st.players[0], "Musketeer"), 3, 12))
        env.step({"blue": a0, "red": 0})
        st = env.battle_state
        a0 = int(env.action_parser.encode(_find_slot(cards, st.players[0], "HogRider"), 3, 14))
        env.step({"blue": a0, "red": 0})
        hp_by_card: dict[str, int] = {}
        for e in env.battle_state.entities:
            if 0 <= int(e.card_id) < len(cards):
                hp_by_card[cards[int(e.card_id)].name] = int(e.max_hp)
        assert hp_by_card["HogRider"] == 2711
        assert hp_by_card["Musketeer"] == 1153
    finally:
        env.close()


def test_2_randomize_shuffle_vs_shuffle_none() -> None:
    hands_det: list[tuple[int, ...]] = []
    hands_rand: set[tuple[int, ...]] = set()

    env_det = ag2.build_accurate_env_v2(
        HOG26_HERO_IG,
        "l4_bowler_gs_ram",
        shuffle_mode=ShuffleMode.NONE,
        decision_ms=500,
    )
    try:
        for seed in (101, 202, 303, 404, 505):
            env_det.reset(seed=seed)
            hands_det.append(tuple(int(c) for c in env_det.battle_state.players[0].hand))
    finally:
        env_det.close()
    assert len(set(hands_det)) == 1

    env_rand = ag2.build_accurate_env_v2(
        HOG26_HERO_IG,
        "l4_bowler_gs_ram",
        randomize_shuffle=True,
        decision_ms=500,
    )
    try:
        for seed in (101, 202, 303, 404, 505, 606, 707, 808):
            env_rand.reset(seed=seed)
            hands_rand.add(tuple(int(c) for c in env_rand.battle_state.players[0].hand))
    finally:
        env_rand.close()
    assert len(hands_rand) > 1


@pytest.mark.parametrize("seat", [0, 1])
def test_3_asymmetric_delay_flips_with_seat(seat: int) -> None:
    deploy = (40, 15) if seat == 0 else (15, 40)
    cycle = (38, 13) if seat == 0 else (13, 38)
    expected_engine = 2  # (2, 2) collapses to scalar 2 via _collapse_pair
    env = ag2.build_accurate_env_v2(
        HOG26_HERO_IG,
        "l4_bowler_gs_ram",
        deploy_delay_ticks=deploy,
        cycle_delay_ticks=cycle,
        decision_ms=500,
    )
    try:
        env.reset(seed=77)
        assert env.deploy_delay_ticks == deploy
        assert env.cycle_delay_ticks == cycle
        assert env.engine_delay_ticks == expected_engine
        # Fast-seat vs slow-seat timing matches seat=0/seat=1 flip.
        info = env.accurate_gym_v2_info["wired_at_env_or_wrapper_level"]
        assert info["deploy_delay_ticks"] == deploy
        assert info["cycle_delay_ticks"] == cycle
        assert info["engine_command_delay_ticks"] == expected_engine
        # Submit a dummy non-zero card play on both seats and confirm shadow release ticks.
        env.step({"blue": 100, "red": 100})
        assert env._queues[0][0].due_tick == cycle[0]
        assert env._queues[1][0].due_tick == cycle[1]
    finally:
        env.close()


def test_4_elixir_regen_scale_default_preserves_10000() -> None:
    env = ag2.build_accurate_env_v2(
        HOG26_HERO_IG,
        "l4_bowler_gs_ram",
        decision_ms=500,
    )
    try:
        env.reset(seed=123)
        assert abs(env.elixir_regen_scale - 1.0) < 1e-9
        # Idle until elixir caps out (starting 6000, ~2.8s/elixir -> ~12s = 24 steps).
        for _ in range(30):
            env.step({"blue": 0, "red": 0})
        raw = int(env.battle_state.players[0].elixir_milli)
        proj = int(env.corrected_battle_state().players[0].elixir_milli)
        assert raw == 10_000
        assert proj == 10_000
    finally:
        env.close()


def test_5_hero_ice_golem_snowstorm_single_use_bypass_and_rollback() -> None:
    spec = hc.ability_spec_for_card("IceGolemite")
    assert spec is not None
    assert spec.single_use is True
    assert spec.max_charges == 1
    assert spec.elixir_cost == 2.0

    # 1. Ability action bypasses 38-tick shadow queue in AccurateGymV2Env.
    inner_delivered: list[dict] = []

    class _FakeInner:
        def __init__(self) -> None:
            self.arena = SimpleNamespace(tiles_x=18, tiles_y=32)
            self.battle_state = SimpleNamespace(
                tick=100,
                players=[SimpleNamespace(elixir_milli=6000), SimpleNamespace(elixir_milli=6000)],
                game_over=False,
            )

        def reset(self, *a, **kw):
            return {}, {}

        def step(self, actions):
            inner_delivered.append(dict(actions))
            self.battle_state.tick += 10
            return {}, {}, {}, {}, {}

        def close(self):
            return None

    env_w = ag2.AccurateGymV2Env(_FakeInner(), deploy_delay_ticks=40, cycle_delay_ticks=38)
    env_w.reset()
    ability_act = 1 + 4 * 18 * 32  # button 0
    env_w.step({"blue": ability_act, "red": 0})
    assert inner_delivered[0]["blue"] == ability_act
    assert env_w.pending_count(0) == 0
    assert env_w.shadow_stats["ability_direct_actions"] == 1

    # 2. encode_play emits 2305 (n_tile_actions = 1 + 4*18*32) for AbilityPlay(button=0).
    real_env = ag2.build_accurate_env_v2(HOG26_HERO_IG, "l4_bowler_gs_ram", decision_ms=500)
    try:
        real_env.reset(seed=9)
        ab_play = AbilityPlay(hand_slot=-1, card="IceGolemite", x=0, y=0, tick=100, button=0, ability_id=spec.ability_id)
        assert isinstance(ab_play, AbilityPlay)
        encoded = encode_play(real_env, ab_play, team=0)
        assert encoded == 2305  # 2304 is last tile action; button 0 is 2305
        assert real_env.action_parser.button_of(encoded) == 0
        assert real_env.action_parser.button_of(2304) is None
        assert ag2.is_ability_action(encoded, tiles_per_slot=18 * 32) is True
    finally:
        real_env.close()

    # 3. Bridge v2 refuses plain non-Hero IceGolemite, emits once for Hero, refuses 2nd cast, rolls back on sent(False).
    class _StubBase:
        def _build_observation(self, _frame, _team):
            return {
                "players": [{}, {}],
                "action_mask": {"kinds": {"activate_ability": False}, "ability_sources": []},
            }

        def _actions_to_play(self, *_a, **_kw):
            return None

        def sent(self, _ok, _play=None, *_a, **_kw):
            return None

    class _StubBridge(HeroCodingV2Mixin, _StubBase):
        pass

    b = _StubBridge()
    b._init_v2_state(stage3_hero_coding="on", snowstorm="on")
    b.team = 0
    b._entity_ids = {"ig_plain": 10, "ig_hero": 20}
    b._fl_card_id = lambda _name: 26000038  # IceGolemite

    # Plain non-Hero IceGolemite must be refused.
    plain_unit = SimpleNamespace(uid="ig_plain", team=0, name="IceGolemite", hp=1000, max_hp=1000, extra={})
    plain_frame = SimpleNamespace(
        tick=150,
        players=[SimpleNamespace(elixir_milli=6000), SimpleNamespace(elixir_milli=6000)],
        units=[plain_unit],
    )
    obs_plain = b._build_observation(plain_frame, 0)
    assert obs_plain["action_mask"]["kinds"]["activate_ability"] is False
    assert b._v2_hero_uid is None
    assert b._try_make_ability_play_v2(
        plain_frame, 0, 150, {"kind": "activate_ability", "button": 0}
    ) is None

    # Real Hero IceGolemite exposes ready ability once alive >= min_alive_ticks,
    # emits once, refuses second cast on same uid, and rolls back on sent(False).
    hero_unit = SimpleNamespace(uid="ig_hero", team=0, name="IceGolemiteHero", hp=1000, max_hp=1000, extra={})
    spawn_frame = SimpleNamespace(
        tick=200,
        players=[SimpleNamespace(elixir_milli=6000), SimpleNamespace(elixir_milli=6000)],
        units=[hero_unit],
    )
    b._build_observation(spawn_frame, 0)
    ready_tick = 200 + int(spec.min_alive_ticks)
    hero_frame = SimpleNamespace(
        tick=ready_tick,
        players=[SimpleNamespace(elixir_milli=6000), SimpleNamespace(elixir_milli=6000)],
        units=[hero_unit],
    )
    obs_hero = b._build_observation(hero_frame, 0)
    assert obs_hero["action_mask"]["kinds"]["activate_ability"] is True
    assert b._v2_hero_uid == "ig_hero"
    emitted = b._try_make_ability_play_v2(
        hero_frame, 0, ready_tick, {"kind": "activate_ability", "button": 0, "ability_id": spec.ability_id}
    )
    assert isinstance(emitted, Play)
    assert isinstance(emitted, AbilityPlay)
    assert emitted.button == 0
    assert emitted.card == "IceGolemite"
    assert b.proof_counters.total_ability_presses == 1

    # Second cast on same uid must be refused (single-use).
    assert b._try_make_ability_play_v2(
        hero_frame, 0, ready_tick + 100, {"kind": "activate_ability", "button": 0, "ability_id": spec.ability_id}
    ) is None

    # Rollback on sent(False, emitted) clears last_ability_tick and counter cleanly.
    b.sent(False, emitted)
    assert b._v2_last_ability_tick is None
    assert b.proof_counters.total_ability_presses == 0
    # After rollback, re-emission is allowed once.
    re_emitted = b._try_make_ability_play_v2(
        hero_frame, 0, ready_tick + 10, {"kind": "activate_ability", "button": 0, "ability_id": spec.ability_id}
    )
    assert isinstance(re_emitted, AbilityPlay)
    assert b.proof_counters.total_ability_presses == 1


def test_6_new_card_aliases_and_counter_efficiency() -> None:
    assert FORM_ALIASES["MinionGiant"] == "LavaHound"
    assert FORM_ALIASES["MinionGiant"] != "Balloon"
    assert CARD_ALIASES["MinionGiant"] == "LavaHound"
    assert CARD_ALIASES["WarmSpell"] == "Heal"
    assert CARD_ALIASES["WarmSpell"] != "Fireball"
    assert CARD_ALIASES["MergeMaiden_Normal"] == "MergeMaiden"
    assert CARD_ALIASES["MergeMaiden_Normal"] != "Witch"
    assert "RoyalDelivery" not in FORM_ALIASES
    assert "RoyalDelivery" not in CARD_ALIASES
    # counter_efficiency agrees on MinionGiant -> LavaHound.
    assert ce.THREAT_ALIASES.get("MinionGiant") == "LavaHound"
    assert ce.canonical_threat_name("MinionGiant") == "LavaHound"
    # RoyalDelivery resolves natively (not Cannon).
    b = FirstLightBridge.__new__(FirstLightBridge)
    b.forms = {"RoyalDelivery": 28000018, "Cannon": 27000000}
    b.specs = {28000018: {"name": "RoyalDelivery", "kind": "spell", "summoned": []}}
    b._form_to_cards = {"RoyalDelivery": [28000018]}
    b._hp_scale_cache = {}
    assert b._fl_card_id("RoyalDelivery") == 28000018


def test_7_real_fireball_and_musketeer_projectile_scaling() -> None:
    red = DeckSpec(
        name="proj_probe",
        cards=("Fireball", "Musketeer", "HogRider", "Cannon", "IceGolemite", "Log", "Skeletons", "IceSpirits"),
    )
    env = ag2.build_accurate_env_v2(
        HOG26_HERO_IG,
        red,
        client=DEFAULT_CLIENT,
        decision_ms=50,
        randomize_shuffle=False,
        deploy_delay_ticks=0,
        cycle_delay_ticks=0,
    )
    try:
        env.reset(seed=42)
        cards = env.engine.cards()
        for _ in range(120):
            env.step({"blue": 0, "red": 0})
        st = env.battle_state
        a0 = int(env.action_parser.encode(_find_slot(cards, st.players[0], "Musketeer"), 3, 12))
        a1 = int(env.action_parser.encode(_find_slot(cards, st.players[1], "Fireball"), 17 - 3, 31 - 6))
        env.step({"blue": a0, "red": a1})
        st = env.battle_state
        a1 = int(env.action_parser.encode(_find_slot(cards, st.players[1], "Musketeer"), 17 - 3, 31 - 19))
        env.step({"blue": 0, "red": a1})

        fb_positions: list[tuple[int, int, int]] = []
        musk_by_track: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
        for _ in range(60):
            env.step({"blue": 0, "red": 0})
            st = env.battle_state
            fr = state_to_frame(env, st, 0)
            for p in fr.projectiles:
                assert 0 <= p.x <= 18000 and 0 <= p.y <= 32000
                assert 0 <= p.aim_x <= 18000 and 0 <= p.aim_y <= 32000
                if p.name == "FireballSpell":
                    fb_positions.append((int(fr.tick), int(p.x), int(p.y)))
                elif p.name == "Musketeer":
                    musk_by_track.setdefault((int(p.team), int(p.aim_x), int(p.aim_y)), []).append(
                        (int(fr.tick), int(p.x), int(p.y))
                    )
        assert len(fb_positions) >= 2
        dt_fb = fb_positions[1][0] - fb_positions[0][0]
        spd_fb = math.hypot(fb_positions[1][1] - fb_positions[0][1], fb_positions[1][2] - fb_positions[0][2]) / dt_fb
        assert 80.0 <= spd_fb <= 1500.0, f"Fireball speed {spd_fb} outside [80, 1500]"
        musk_tracks = [pts for pts in musk_by_track.values() if len(pts) >= 2]
        assert musk_tracks, "expected at least one Musketeer projectile track with >= 2 samples"
        pts = musk_tracks[0]
        dt_m = pts[1][0] - pts[0][0]
        spd_m = math.hypot(pts[1][1] - pts[0][1], pts[1][2] - pts[0][2]) / dt_m
        assert 80.0 <= spd_m <= 1500.0, f"Musketeer speed {spd_m} outside [80, 1500]"
    finally:
        env.close()


def test_8_live_pool_eval_report_metadata_and_overtime_split() -> None:
    specs = lp.build_live_specs(6, seed_base=60000)
    # Mix opp_gate values to ensure report does NOT hardcode 0.50.
    for i, s in enumerate(specs):
        s["opp_gate"] = 0.25 if i < 2 else (0.75 if i < 4 else 0.50)
    rows = [
        {
            "seed": specs[0]["seed"], "seat": 0, "arm": "base",
            "opp_archetype": specs[0]["opp_archetype"], "opp_gate": specs[0]["opp_gate"],
            "win": 1, "ticks": 3000, "overtime": False, "overtime_strict": False, "tie_at_3600": False,
            "error": None,
        },
        {
            "seed": specs[1]["seed"], "seat": 1, "arm": "base",
            "opp_archetype": specs[1]["opp_archetype"], "opp_gate": specs[1]["opp_gate"],
            "win": 0, "ticks": 3600, "overtime": True, "overtime_strict": False, "tie_at_3600": True,
            "error": None,
        },
        {
            "seed": specs[2]["seed"], "seat": 0, "arm": "base",
            "opp_archetype": specs[2]["opp_archetype"], "opp_gate": specs[2]["opp_gate"],
            "win": 1, "ticks": 4200, "overtime": True, "overtime_strict": True, "tie_at_3600": False,
            "error": None,
        },
    ]
    meta = {
        "ckpt": "/tmp/fake_ckpt.pt",
        "cand": None,
        "n": 6,
        "seed_base": 60000,
        "workers": 2,
        "resumed_count": 0,
        "wall_seconds": 1.2,
        "seconds_per_game": 0.4,
        "pool": "/tmp/custom_pool_v2.json",
        "pool_sha256": "deadbeef" * 8,
        "gym": "accurate",
        "delay_mode": "symmetric_deploy40_cycle38_engine2",
        "hero_coding": "on",
        "snowstorm": "on",
    }
    summary = lpe.summarize(rows, specs, meta)
    assert summary["overtime_strict"]["n"] == 1
    assert summary["tie_at_3600_count"] == 1
    assert summary["overtime_pooled"]["sim"]["overtime_n"] == 2
    assert summary["opp_gate_distribution"] == {"0.25": 2, "0.50": 2, "0.75": 2}

    report = lpe.render_report(summary)
    assert "/tmp/custom_pool_v2.json" in report
    assert "deadbeef" * 8 in report
    assert "gym=accurate" in report
    assert "hero_coding=on" in report
    assert "snowstorm=on" in report
    assert "delay_mode=symmetric_deploy40_cycle38_engine2" in report
    assert "0.25:2, 0.50:2, 0.75:2" in report
    assert "opp_gate=0.50" not in report
    assert "overtime_strict" in report
    assert "tie_at_3600_count" in report
    assert "build_live_specs" not in report
