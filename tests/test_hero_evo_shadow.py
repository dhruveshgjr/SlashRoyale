"""Phase 2A P0-D: shadow hero/evo detection (not wired into inference)."""

from hog26.hero_evo_shadow import (
    ability_shadow_state,
    corrected_deck_tags,
    corrected_hand_form_code,
    detect_form_kind,
)


def test_hero_names_from_r3_recordings():
    for name, base in [("IceGolemiteHero", "IceGolemite"), ("GiantHero", "Giant"),
                       ("MiniPekkaHero", "MiniPekka"), ("DarkPrinceHero_Walking", "DarkPrince")]:
        k = detect_form_kind(name)
        assert k.is_hero and not k.is_evo and k.base_name == base, name


def test_evo_names():
    for name in ["Skeleton_EV1", "Cannon_EV1", "Tesla_EV1"]:
        k = detect_form_kind(name)
        assert k.is_evo and not k.is_hero, name


def test_plain_and_spawn_subforms():
    assert detect_form_kind("HogRider") == detect_form_kind("HogRider")
    k = detect_form_kind("Witch_EV1_Healing_Skeleton")
    assert k.is_spawn_subform
    k2 = detect_form_kind("TombstoneHeroSkeleton")
    assert not k2.is_hero  # spawned skeleton of a hero spawner, not itself a hero


def test_corrected_hand_form_codes():
    assert corrected_hand_form_code("IceGolemite", hero_cards={"IceGolemite"},
                                    own_play_count=0, has_evo_form=False) == 2
    assert corrected_hand_form_code("Cannon", hero_cards=set(),
                                    own_play_count=2, has_evo_form=True) == 1
    assert corrected_hand_form_code("Cannon", hero_cards=set(),
                                    own_play_count=3, has_evo_form=True) == 0
    assert corrected_hand_form_code("HogRider", hero_cards=set(),
                                    own_play_count=5, has_evo_form=False) == 0


def test_corrected_deck_tags_evo_cap_and_hero_bit():
    deck = ["HogRider", "Musketeer", "IceGolemite", "Cannon", "Fireball", "Log", "Skeletons", "IceSpirits"]
    tags = corrected_deck_tags(
        deck, hero_cards={"IceGolemite"}, equipped_evo={"Cannon", "Skeletons"},
        has_evo_form_by_name={"Cannon": True, "Skeletons": True},
    )
    assert tags[2] == 2 and tags[3] == 1 and tags[6] == 1  # hero, evo, evo
    # Third equipped evo must not set the bit (contract cap of 2)
    tags3 = corrected_deck_tags(
        deck + ["Knight"], hero_cards=set(), equipped_evo={"Cannon", "Skeletons", "Knight"},
        has_evo_form_by_name={"Cannon": True, "Skeletons": True, "Knight": True},
    )
    assert tags3[-1] == 0


def test_ability_shadow_state():
    ok = ability_shadow_state(hero_card="IceGolemite", alive_hero_units=1,
                              ticks_since_last_use=None, elixir=5.0)
    assert ok["available"] is True
    cd = ability_shadow_state(hero_card="IceGolemite", alive_hero_units=1,
                              ticks_since_last_use=100, elixir=9.0)
    assert cd["available"] is False and cd["cooldown_ok"] is False
    poor = ability_shadow_state(hero_card="Musketeer", alive_hero_units=1,
                                ticks_since_last_use=None, elixir=2.0)
    assert poor["available"] is False and poor["elixir_ok"] is False
