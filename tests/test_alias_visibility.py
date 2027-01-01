"""Alias-resolution visibility: silent Form/Card approximations are counted.

Native catalog resolutions must leave ``stats['alias_resolutions']`` and
``alias_counts`` untouched; names that only resolve through
FORM_ALIASES / CARD_ALIASES / ENTITY_CARD_ALIASES must bump both.
"""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

from hog26.firstlight_bridge import (
    CARD_ALIASES,
    ENTITY_CARD_ALIASES,
    FORM_ALIASES,
    FirstLightBridge,
)

FORMS = {
    "HogRider": 34000021,
    "Skeleton": 34000008,
    "Goblin_Stab": 3565953160,
    "LavaHound": 34000028,
    "VoodooHog": 34000081,
}
SPECS = {
    26000021: {"name": "HogRider", "kind": "troop", "summoned": ["HogRider"]},
    26000010: {"name": "Skeletons", "kind": "troop", "summoned": ["Skeleton"]},
    26000002: {"name": "Goblins", "kind": "troop", "summoned": ["Goblin_Stab"]},
    26000029: {"name": "LavaHound", "kind": "troop", "summoned": ["LavaHound"]},
    28000004: {"name": "GoblinBarrel", "kind": "spell", "summoned": ["BarrelGoblin"]},
}


def _bridge(*, bare: bool = False) -> FirstLightBridge:
    b = FirstLightBridge.__new__(FirstLightBridge)
    b.catalog = {
        "forms": dict(FORMS),
        "specs": {str(k): v for k, v in SPECS.items()},
    }
    b.forms = {str(k): int(v) for k, v in FORMS.items()}
    b.specs = {int(c): s for c, s in SPECS.items()}
    b._form_to_cards = {}
    for cid, spec in b.specs.items():
        for form in spec.get("summoned") or []:
            b._form_to_cards.setdefault(str(form), []).append(cid)
        b._form_to_cards.setdefault(str(spec.get("name") or ""), []).append(cid)
    b._hp_scale_cache = {}
    if not bare:
        b.stats = Counter()
        b.stats["alias_resolutions"] = 0
        b.alias_counts = Counter()
    return b


def _unit(name: str, card_id: int = -1):
    return SimpleNamespace(
        uid=1, name=name, team=1, kind=0, x=8500, y=8500,
        hp=100, max_hp=100, extra={"card_id": card_id},
    )


def test_alias_tables_still_contain_the_reference_forms():
    assert CARD_ALIASES["MinionGiant"] == "LavaHound"
    assert ENTITY_CARD_ALIASES["BarrelGoblin"] == "Goblins"
    assert FORM_ALIASES["VoodooHog"] == "HogRider"
    assert FORM_ALIASES["TombstoneHeroSkeleton"] == "Skeleton"


def test_native_resolution_does_not_increment_alias_counters():
    b = _bridge()
    assert b._fl_card_id("HogRider") == 26000021
    assert b._card_for_form("HogRider") == 26000021
    fl, gid, _event, _direct = b._entity_resolution(_unit("HogRider", 26000021))
    assert fl == 26000021 and gid == 34000021
    assert b._fl_card_id_direct("HogRider") == 26000021
    assert b.stats["alias_resolutions"] == 0
    assert dict(b.alias_counts) == {}


def test_card_alias_resolution_is_counted_by_raw_name():
    b = _bridge()
    assert b._fl_card_id("MinionGiant") == 26000029
    assert b.stats["alias_resolutions"] == 1
    assert b.alias_counts["MinionGiant"] == 1
    # Repeated looks increment the total and per-name count.
    assert b._fl_card_id("MinionGiant") == 26000029
    assert b.stats["alias_resolutions"] == 2
    assert b.alias_counts["MinionGiant"] == 2
    # A native lookup in between adds nothing.
    assert b._fl_card_id("HogRider") == 26000021
    assert b.stats["alias_resolutions"] == 2
    assert b.alias_counts["MinionGiant"] == 2


def test_direct_lookup_card_alias_is_counted():
    b = _bridge()
    assert b._fl_card_id_direct("MinionGiant") == 26000029
    assert b.stats["alias_resolutions"] == 1
    assert b.alias_counts["MinionGiant"] == 1
    assert b._fl_card_id_direct("HogRider") == 26000021
    assert b.stats["alias_resolutions"] == 1


def test_form_alias_only_card_and_gid_are_counted():
    b = _bridge()
    assert b._card_for_form("VoodooHog") == 26000021
    # VoodooHog is a native *form* but its card comes from FORM_ALIASES.
    assert b.stats["alias_resolutions"] == 1
    assert b.alias_counts["VoodooHog"] == 1

    # TombstoneHeroSkeleton is absent from the fixture catalog entirely:
    # both its card (FORM_ALIASES) and its gid (FORM_ALIASES candidate)
    # resolve through the alias table.
    b2 = _bridge()
    fl, gid, _event, _direct = b2._entity_resolution(
        _unit("TombstoneHeroSkeleton", -1)
    )
    assert fl == 26000010 and gid == 34000008
    assert b2.stats["alias_resolutions"] == 2
    assert b2.alias_counts["TombstoneHeroSkeleton"] == 2


def test_entity_card_alias_is_counted():
    b = _bridge()
    fl, gid, _event, _direct = b._entity_resolution(_unit("BarrelGoblin", 28000004))
    assert fl == 26000002 and gid == 3565953160
    assert b.stats["alias_resolutions"] >= 1
    assert b.alias_counts["BarrelGoblin"] >= 1


def test_alias_counters_lazy_init_without_constructor():
    b = _bridge(bare=True)
    assert not hasattr(b, "stats")
    assert not hasattr(b, "alias_counts")
    assert b._fl_card_id("MinionGiant") == 26000029
    assert b.stats["alias_resolutions"] == 1
    assert b.alias_counts["MinionGiant"] == 1
