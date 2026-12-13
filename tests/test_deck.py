"""Deck-contract tests: fast, no simulator or torch required.

`hog26.deck` keeps engine spellings (`Log`, `IceSpirits`, `IceGolemite`) and
replay-dataset slugs in one place; these tests pin that contract so the
scanner, the environment, and the trainers cannot silently drift apart.
"""

from hog26.deck import DECK, EVO_CARDS, EVOLVABLE_REPLAY_KEYS, REPLAY_KEYS


def test_deck_has_eight_unique_cards():
    assert len(DECK) == 8
    assert len(set(DECK)) == 8


def test_classic_26_lineup():
    assert set(DECK) == {
        "HogRider",
        "Musketeer",
        "IceGolemite",
        "Cannon",
        "Fireball",
        "Log",
        "Skeletons",
        "IceSpirits",
    }


def test_replay_keys_match_deck_size():
    assert len(REPLAY_KEYS) == 8


def test_evo_cards_are_in_deck():
    assert set(EVO_CARDS) <= set(DECK)
    assert len(EVOLVABLE_REPLAY_KEYS) == len(EVO_CARDS)
