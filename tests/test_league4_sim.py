from __future__ import annotations

import pytest

from hog26.league4_sim import (
    DEFAULT_CLIENT,
    HOG26_BASE,
    HOG26_HERO_IG,
    LEAGUE4_BOSS_DECKS,
    DeckSpec,
    build_seat_forms,
    make_league4_env,
)


def test_build_seat_forms_validates_and_encodes() -> None:
    cards = ("HogRider", "Musketeer", "IceGolemite", "Cannon",
             "Fireball", "Log", "Skeletons", "IceSpirits")
    forms = build_seat_forms(cards, evolved=("Skeletons", "Cannon"), heroes=("IceGolemite",))
    assert forms == [0, 0, 2, 1, 0, 0, 1, 0]

    with pytest.raises(ValueError):
        build_seat_forms(cards, evolved=("Graveyard",))


def test_all_boss_decks_reset_with_per_seat_forms() -> None:
    assert DEFAULT_CLIENT == "16.635"
    for name, boss in LEAGUE4_BOSS_DECKS.items():
        assert len(boss.cards) == 8, name
        env = make_league4_env(HOG26_HERO_IG, boss, client="16.635")
        obs, _ = env.reset(seed=1)
        assert "blue" in obs and "red" in obs, name
        # Action space includes hero ability buttons when either seat has a hero.
        if HOG26_HERO_IG.heroes or boss.heroes:
            assert env.action_space("blue").n > 2305, name


def test_non_mirror_evos_and_heroes_stay_independent() -> None:
    env = make_league4_env(HOG26_BASE, "l4_gy_huts_poison", client="16.635")
    env.reset(seed=7)
    forms = env.state_mutator.forms
    # Blue: Skeletons(6)=1, Cannon(3)=1, no Hero.
    assert forms[0] == [0, 0, 0, 1, 0, 0, 1, 0]
    # Red: BarbLog(0), FirespiritHut(1), GoblinHut(2), Graveyard(3),
    #      IceWizard(4)=2(Hero), Knight(5)=1(Evo), Poison(6), Skeletons(7)=1(Evo)
    assert forms[1] == [0, 0, 0, 0, 2, 1, 0, 1]


def test_rejects_unknown_boss_deck_or_card() -> None:
    with pytest.raises(KeyError):
        make_league4_env(HOG26_HERO_IG, "nonexistent_deck")
    bad = DeckSpec("bad", ("NotACard",) * 8)
    with pytest.raises(ValueError):
        make_league4_env(HOG26_HERO_IG, bad)


def test_state_to_frame_forwards_evo_heroes_and_abilities() -> None:
    from types import SimpleNamespace
    from hog26.fl_tournament import state_to_frame as ft_stf
    from hog26.finetune_everlight import encode_play, state_to_frame as fe_stf

    assert len(LEAGUE4_BOSS_DECKS) >= 16
    env = make_league4_env(HOG26_HERO_IG, "l4_bowler_gs_ram", client="16.635")
    env.reset(seed=3)
    for fn in (ft_stf, fe_stf):
        fr = fn(env, env.battle_state, 0)
        assert fr.players[0].evo, "seat0 evo should not be wiped"
        assert fr.players[0].abilities, "seat0 abilities should not be wiped"
        assert fr.players[0].heroes, "seat0 heroes should not be wiped"
        assert fr.players[1].evo, "seat1 evo should not be wiped"
        assert fr.players[1].abilities, "seat1 abilities should not be wiped"
        assert fr.players[1].heroes, "seat1 heroes should not be wiped"
    # Native ability button encodes to n_tile_actions + button_idx (2305).
    assert encode_play(env, SimpleNamespace(button=0), 0) == env.action_parser.n_tile_actions
