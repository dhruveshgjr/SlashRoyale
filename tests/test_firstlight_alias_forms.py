"""League-1 alias fixes: TombstoneHero / Voodoo / dummy live forms.

Recorded matches ``M20261215T1*_92873_*`` produced 615 ``alias_fallbacks``
(``unknown_cards`` non-empty) from five live forms whose ``extra.card_id``
names no FirstLight card spec.  Every one of those forms *is* a native
FirstLight archetype, so the fix is alias-only: supply the owning card and let
``_form_candidates`` keep the exact native gid.  The 3.7M-HP TombstoneHero
``*_visual_dummy`` sprites are render-only props and must be dropped before any
entity/alias accounting happens.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hog26.firstlight_bridge import (
    FirstLightBridge,
    FORM_ALIASES,
    MAIN_TREE,
    YES_TREE,
    _is_visual_dummy,
    extract_catalog,
)

# Exact FirstLight 16.635 native ids for the League-1 forms (both trees share
# the same 122 specs / 222 forms).
LEAGUE1_FORMS = {
    "TombstoneHeroSkeleton": 1545925260,
    "TombstoneHero_Monster_Passive": 2709822912,
    "TombstoneHero_visual_dummy": 2573438603,
    "TombstoneHero_broken_visual_dummy": 3587309677,
    "VoodooHog": 34000081,
    "Goblin_dummy": 1215270468,
    "Skeleton": 34000008,
    "Tombstone": 35000011,
    "HogRider": 34000021,
    "Goblin": 34000002,
    "Goblin_Stab": 3565953160,
}
LEAGUE1_SPECS = {
    26000010: {"name": "Skeletons", "kind": "troop", "summoned": ["Skeleton"]},
    27000009: {"name": "Tombstone", "kind": "building", "summoned": ["Tombstone"]},
    26000021: {"name": "HogRider", "kind": "troop", "summoned": ["HogRider"]},
    26000002: {"name": "Goblins", "kind": "troop", "summoned": ["Goblin_Stab"]},
}


def _bridge(forms=None, specs=None) -> FirstLightBridge:
    b = FirstLightBridge.__new__(FirstLightBridge)
    b.catalog = {"forms": dict(forms or LEAGUE1_FORMS),
                 "specs": {str(k): v for k, v in (specs or LEAGUE1_SPECS).items()}}
    b.forms = {str(k): int(v) for k, v in b.catalog["forms"].items()}
    b.specs = {int(c): s for c, s in b.catalog["specs"].items()}
    b._form_to_cards = {}
    for cid, s in b.specs.items():
        for f in s.get("summoned") or []:
            b._form_to_cards.setdefault(str(f), []).append(cid)
        b._form_to_cards.setdefault(str(s.get("name") or ""), []).append(cid)
        if s.get("evo_form"):
            b._form_to_cards.setdefault(str(s["evo_form"]), []).append(cid)
    b._hp_scale_cache = {}
    return b


def _unit(name, card_id=-1, kind=0, hp=100, max_hp=100, team=1):
    return SimpleNamespace(
        uid=1, name=name, team=team, kind=kind, x=8500, y=8500,
        hp=hp, max_hp=max_hp, extra={"card_id": card_id},
    )


# The live card ids that name no card spec (League-1 evidence).
LIVE_CARD_IDS = {
    "TombstoneHeroSkeleton": 203000088,
    "TombstoneHero_Monster_Passive": 203000088,
    "TombstoneHero_visual_dummy": 203000088,
    "TombstoneHero_broken_visual_dummy": 203000088,
    "Goblin_dummy": 203000002,
    "VoodooHog": -1,
}


@pytest.mark.parametrize(
    "name, card, gid, direct",
    [
        # native TombstoneHero skeleton: Skeletons card, exact native form
        ("TombstoneHeroSkeleton", 26000010, 1545925260, False),
        # stationary 770-HP Tombstone monster: Tombstone building archetype
        ("TombstoneHero_Monster_Passive", 27000009, 2709822912, False),
        # cursed hog: Hog Rider card, exact native VoodooHog form
        ("VoodooHog", 26000021, 34000081, False),
        # training-camp dummy that moves/attacks: Goblins card, native form
        ("Goblin_dummy", 26000002, 1215270468, False),
    ],
)
def test_league1_forms_resolve_to_native_archetypes(name, card, gid, direct):
    b = _bridge()
    fl, resolved_gid, event_card, is_direct = b._entity_resolution(
        _unit(name, LIVE_CARD_IDS[name])
    )
    assert fl == card, (name, fl)
    assert resolved_gid == gid, (name, resolved_gid)
    assert is_direct is direct
    # Death/spawn forms must never synthesize an opponent "play" event.
    assert event_card is None


def test_alias_table_documents_the_league1_forms():
    assert FORM_ALIASES["TombstoneHeroSkeleton"] == "Skeleton"
    assert FORM_ALIASES["TombstoneHero_Monster_Passive"] == "Tombstone"
    assert FORM_ALIASES["VoodooHog"] == "HogRider"
    assert FORM_ALIASES["Goblin_dummy"] == "Goblin"


def test_alias_table_documents_the_other_run_forms():
    assert FORM_ALIASES["Furnace_EV1"] == "FirespiritHut"
    assert FORM_ALIASES["electro_dragon_ev1"] == "ElectroDragon"
    assert FORM_ALIASES["SpearGoblinGiant_EV1"] == "SpearGoblins"
    assert FORM_ALIASES["SkeletonTrooper"] == "RoyalRecruits"
    assert FORM_ALIASES["WizardHero_air"] == "Wizard"
    assert FORM_ALIASES["BerserkerHero_BearForm"] == "Berserker"
    assert FORM_ALIASES["Wallbreaker_mini"] == "Wallbreaker"


def test_alias_target_resolves_through_form_stems():
    """``Goblin`` is a form, not a card: the plural stem finds Goblins."""
    b = _bridge()
    assert b._card_for_form("Goblin_dummy") == 26000002
    assert b._card_for_form("TombstoneHeroSkeleton") == 26000010
    assert b._card_for_form("VoodooHog") == 26000021
    assert b._card_for_form("TombstoneHero_Monster_Passive") == 27000009


# 16.635 ability/subform units in the other recorded runs (same root cause:
# unnamed live ``extra.card_id``; every name is a native FirstLight form).
OTHER_RUN_FORMS = {
    "Furnace_EV1": 3493463885,
    "electro_dragon_ev1": 500335147,
    "SpearGoblinGiant_EV1": 1717212458,
    "SkeletonTrooper": 751554542,
    "WizardHero_air": 964110016,
    "BerserkerHero_BearForm": 3427624018,
    "Wallbreaker_mini": 302764578,
}
OTHER_RUN_SPECS = {
    27000010: {"name": "FirespiritHut", "kind": "building",
               "summoned": ["Furnace_rework"], "evo_form": "FirespiritHut_EV1"},
    26000063: {"name": "ElectroDragon", "kind": "troop",
               "summoned": ["ElectroDragon"], "evo_form": "ElectroDragon_EV1"},
    26000019: {"name": "SpearGoblins", "kind": "troop", "summoned": ["SpearGoblin"]},
    26000047: {"name": "RoyalRecruits", "kind": "troop", "summoned": ["RoyalRecruits"]},
    26000017: {"name": "Wizard", "kind": "troop", "summoned": ["Wizard"]},
    26000102: {"name": "Berserker", "kind": "troop", "summoned": ["Berserker"]},
    26000058: {"name": "Wallbreakers", "kind": "troop",
               "summoned": ["Wallbreaker"], "evo_form": "Wallbreakers_EV1"},
}


@pytest.mark.parametrize(
    "name, card, gid",
    [
        ("Furnace_EV1", 27000010, 3493463885),
        ("electro_dragon_ev1", 26000063, 500335147),
        ("SpearGoblinGiant_EV1", 26000019, 1717212458),
        ("SkeletonTrooper", 26000047, 751554542),
        ("WizardHero_air", 26000017, 964110016),
        ("BerserkerHero_BearForm", 26000102, 3427624018),
        ("Wallbreaker_mini", 26000058, 302764578),
    ],
)
def test_other_run_ability_forms_resolve_to_native_archetypes(name, card, gid):
    forms = {**LEAGUE1_FORMS, **OTHER_RUN_FORMS}
    b = _bridge(forms=forms, specs={**LEAGUE1_SPECS, **OTHER_RUN_SPECS})
    fl, resolved_gid, event_card, is_direct = b._entity_resolution(
        _unit(name, 203000006, hp=756, max_hp=756)
    )
    assert fl == card, (name, fl)
    assert resolved_gid == gid, (name, resolved_gid)
    # Ability/death spawns and subforms are entities, never opponent plays.
    assert is_direct is False and event_card is None, (name, is_direct, event_card)


def test_other_run_ability_forms_do_not_inflate_hp():
    forms = {**LEAGUE1_FORMS, **OTHER_RUN_FORMS}
    b = _bridge(forms=forms, specs={**LEAGUE1_SPECS, **OTHER_RUN_SPECS})
    # Level-11/16 global ratio is 256/409; every proxy must stay within a
    # factor of two of it (no GoblinGiant-style 3110-HP clamp at 4.0).
    for name, live_hp in (("SkeletonTrooper", 756), ("SpearGoblinGiant_EV1", 212),
                          ("BerserkerHero_BearForm", 1431)):
        scale = b._hp_scale(name, live_hp)
        assert 0.35 <= scale <= 1.25, (name, scale)


def test_visual_dummies_are_recognized():
    for name in ("TombstoneHero_visual_dummy", "TombstoneHero_broken_visual_dummy"):
        assert _is_visual_dummy(name) is True, name
    for name in ("TombstoneHero", "TombstoneHeroSkeleton", "Goblin_dummy", "", None):
        assert _is_visual_dummy(name) is False, name


def test_visual_dummy_never_enters_the_event_tracker():
    b = _bridge()
    b._first_seen = {}
    b._decks = None
    b._revealed_opp = []
    b._opp_played_tick = {}
    b._opp_play_counts = {}
    b._pending_events = []
    b._play_history = []
    b.stats = {}
    b.team = 0

    from collections import Counter

    b.stats = Counter()
    b._opp_play_counts = Counter()
    b._entity_id = lambda uid: int(uid) if isinstance(uid, int) else 1
    frame = SimpleNamespace(tick=100, players=[])
    frame.units = [_unit("TombstoneHero_visual_dummy", 203000088, hp=3_719_996,
                         max_hp=3_719_996, team=1)]
    b._track_entities_and_events(frame, 0)
    assert b._first_seen == {}
    assert b._pending_events == []
    assert b.stats["alias_fallbacks"] == 0


@pytest.mark.skipif(
    not (MAIN_TREE / "native_runner").is_dir() or not (YES_TREE / "native_runner").is_dir(),
    reason="FirstLight reference trees are not checked out",
)
def test_real_catalog_keeps_the_native_form_gids():
    for tree in (MAIN_TREE, YES_TREE):
        cat = extract_catalog(tree)
        forms = {str(k): int(v) for k, v in cat["forms"].items()}
        b = _bridge(forms=forms, specs=cat["specs"])
        for name, gid in {**LEAGUE1_FORMS, **OTHER_RUN_FORMS}.items():
            assert forms.get(name) == gid, (tree.name, name)
            fl, resolved, _ev, _direct = b._entity_resolution(_unit(name, LIVE_CARD_IDS.get(name, -1)))
            if "visual_dummy" in name:
                continue  # dropped before resolution
            assert fl is not None and resolved == gid, (tree.name, name, fl, resolved)
