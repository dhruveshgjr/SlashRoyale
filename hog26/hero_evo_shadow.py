"""Shadow-only hero/evolution form detection (Phase 2A, P0-D).

Diagnostics and proposed-correct logic for the live hero/evo coding gaps
found in Phase 1 §4.  Nothing here is wired into inference: the protected
bridge keeps ``enable_hero_abilities=False`` behaviour untouched, and the
model still receives the historical (broken) coding in live play.  These
pure helpers exist so the corrected coding can be shadow-logged and tested
before any gate-flipped adoption.

Facts these helpers encode (verified against r3 recordings + bridge code):
- Live unit *names* carry the form: ``IceGolemiteHero``, ``Skeleton_EV1``,
  ``Cannon_EV1``, ``GiantHero``, ``Tesla_EV1``, ``DarkPrinceHero_Walking``…
- Live ``status_bits`` is always None (no ``status_flags`` in extra), so
  the bridge's hero/evo *flags* are always False; gid resolution via exact
  form names mostly compensates at the entity level.
- Hand form codes: hero (2) iff card in player.heroes — always [] live.
- Deck form tags: bit1 = equipped evo (max 2, contract comment at
  firstlight_bridge.py:1715-1719), bit2 = hero; sim feeds int card ids
  where the bridge compares names, so the hero bit is never set anywhere.
- Ability synthesis in the bridge covers Musketeer only; Ice Golem hero
  ability (``IceGolemiteHero_Ability`` in the FL spec) is never offered.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_HERO_RE = re.compile(r"Hero(_|$)")
_SUBFORM_MARKERS = ("_Healing_", "_Interval", "EvoGhost", "_Bomb", "_Small")


@dataclass(frozen=True)
class FormKind:
    base_name: str
    is_hero: bool
    is_evo: bool
    is_spawn_subform: bool


def detect_form_kind(unit_name: str | None) -> FormKind:
    """Classify a runtime unit name into base card + hero/evo flags.

    ``is_spawn_subform`` marks periodic/death/auxiliary spawns (healing
    skeletons, interval skeletons, evo ghosts, bombs) that are entities
    but never direct card plays — mirroring the bridge's direct-deploy
    exclusions (firstlight_bridge.py:1851-1864) for shadow comparison.
    """
    name = str(unit_name or "")
    is_evo = "_EV1" in name
    is_hero = bool(_HERO_RE.search(name))
    is_spawn = any(m in name for m in _SUBFORM_MARKERS)
    base = name
    base = re.sub(r"_EV1.*$", "", base)
    base = re.sub(r"Hero.*$", "", base)
    base = re.sub(r"_(Walking|Small|Chess).*$", "", base)
    return FormKind(base_name=base, is_hero=is_hero, is_evo=is_evo, is_spawn_subform=is_spawn)


def corrected_hand_form_code(
    card_name: str,
    *,
    hero_cards: set[str],
    own_play_count: int,
    has_evo_form: bool,
) -> int:
    """Corrected version of ``FirstLightBridge._hand_form_code`` logic.

    Returns 2 for hero cards (by card *name*, the contract the bridge
    compares against), else 1 when the next play is the evolved one
    (plays 3, 6, 9, … i.e. count>=2 and count%3==2 — same cycle rule the
    bridge already uses at firstlight_bridge.py:1741-1744), else 0.
    """
    if card_name in hero_cards:
        return 2
    if has_evo_form and own_play_count >= 2 and own_play_count % 3 == 2:
        return 1
    return 0


def corrected_deck_tags(
    deck_names: list[str],
    *,
    hero_cards: set[str],
    equipped_evo: set[str],
    has_evo_form_by_name: dict[str, bool],
) -> tuple[int, ...]:
    """Corrected deck form-availability masks (bit1 evo ≤2, bit2 hero).

    Contract caps (V4 match contract, enforced by the tensorizer at episode
    start — "deck role counts violate the V4 match contract"): at most 1 hero
    bit and at most 3 role bits (hero+evo) per deck, first cards in deck
    order win.  Marking every ability-bearing card (Musketeer AND
    IceGolemite) plus both evos gives 4 roles and episode start fails
    (Task 19.6 hero_on arm evidence: 8303 start failures).
    """
    tags: list[int] = []
    evo_count = 0
    hero_count = 0
    role_count = 0
    for name in deck_names:
        mask = 0
        if name in hero_cards and hero_count < 1 and role_count < 3:
            mask |= 2
            hero_count += 1
            role_count += 1
        if (name in equipped_evo and has_evo_form_by_name.get(name)
                and evo_count < 2 and role_count < 3):
            mask |= 1
            evo_count += 1
            role_count += 1
        tags.append(mask)
    return tuple(tags)


HERO_ABILITY_COST = 3.0
HERO_ABILITY_COOLDOWN_TICKS = 22_000 // 50  # 22 s, as synthesized for Musketeer


def ability_shadow_state(
    *,
    hero_card: str,
    alive_hero_units: int,
    ticks_since_last_use: int | None,
    elixir: float,
) -> dict:
    """Shadow version of the bridge's Musketeer-only ability synthesis,
    generalised to any hero card (see proposal in the Phase 2A report)."""
    cooldown_ok = ticks_since_last_use is None or ticks_since_last_use >= HERO_ABILITY_COOLDOWN_TICKS
    elixir_ok = float(elixir) >= HERO_ABILITY_COST
    present = int(alive_hero_units) > 0
    return {
        "hero_card": hero_card,
        "available": bool(present and cooldown_ok and elixir_ok),
        "present": present,
        "cooldown_ok": cooldown_ok,
        "elixir_ok": elixir_ok,
        "elixir_cost": HERO_ABILITY_COST,
    }
