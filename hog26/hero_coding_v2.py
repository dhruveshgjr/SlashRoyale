"""Stage-3 hero/evolution & Snowstorm coding contract (NEW, standalone).

Defines the single pure-Python source of truth for ``HOG26_HERO_IG`` deck tags,
hand form codes, cycle-gated evolution tracking, and Hero ability runtime state
(including Hero Ice Golem's 2.0-elixir single-use Snowstorm ability) so
Stage-3 training and future live bridge wiring share exact 1:1
observation/action semantics.

This module is strictly ADD-ONLY: it never edits ``firstlight_bridge.py``,
``hero_ability.py``, ``hero_evo_shadow.py``, or any protected file.

Verified bugs in the existing bridge that this contract prevents:
1. ``firstlight_bridge.py:2549-2566`` passed ALL ability-bearing cards
   (Musketeer AND IceGolemite) into ``corrected_hand_form_code`` in
   ``hero_coding="on"`` mode instead of only the equipped hero slot, breaking
   V4 role-count limits (max 1 hero, max 2 evo, max 3 total).
2. ``firstlight_bridge.py:2892-2928`` hardcodes Musketeer-only ability
   synthesis (``3.0`` elixir, ``22_000 // 50`` cooldown) even when ``_fl`` is
   swapped to ``IceGolemite`` (whose Snowstorm costs ``2.0`` elixir, single-use
   per deployment, no pushback, pure ``-30%`` slow).
3. ``firstlight_bridge.py:2882-2883`` passes raw ``self._hero_ability_last_tick``
   to ``ability_shadow_state(ticks_since_last_use=...)`` instead of elapsed
   ticks (``current_tick - last_used_tick``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

TICK_MS = 50
MAX_EQUIPPED_EVO = 2
MAX_EQUIPPED_HERO = 1
MAX_DECK_ROLES = 3

# Exact HOG26_HERO_IG deck card names (matches hog26.league4_sim.HOG26_HERO_IG).
HOG26_HERO_IG_CARDS: tuple[str, ...] = (
    "HogRider",
    "Musketeer",
    "IceGolemite",
    "Cannon",
    "Fireball",
    "Log",
    "Skeletons",
    "IceSpirits",
)
HOG26_HERO_IG_EVOLVED: tuple[str, ...] = ("Skeletons", "Cannon")
HOG26_HERO_IG_HEROES: tuple[str, ...] = ("IceGolemite",)

# Native CardInfo.evo_cycle values verified on royalesim 0.1.73 (client=16.635):
# number of basic plays required before the next play is evolved.
# evo_cycle=2 => plays 1 and 2 are basic, play 3 is evolved (matches live audit).
HOG26_EVO_CYCLES: dict[str, int] = {
    "HogRider": 0,
    "Musketeer": 2,
    "IceGolemite": 0,
    "Cannon": 2,
    "Fireball": 0,
    "Log": 0,
    "Skeletons": 2,
    "IceSpirits": 2,
}

# Wire card IDs from royaleviser.model.Names.live().
HOG26_LIVE_CARD_IDS: dict[str, int] = {
    "Skeletons": 26000010,
    "Cannon": 27000000,
    "IceGolemite": 26000038,
    "Musketeer": 26000014,
    "HogRider": 26000021,
    "Fireball": 28000000,
    "Log": 28000011,
    "IceSpirits": 26000030,
}

VALID_HERO_CODING_MODES: tuple[str, ...] = ("off", "on")
VALID_SNOWSTORM_MODES: tuple[str, ...] = ("off", "on")


@dataclass(frozen=True)
class HeroAbilitySpec:
    """Verified per-hero ability cost/timing parameters."""

    card_name: str
    ability_id: str
    elixir_cost: float
    cooldown_ms: int
    radius_tiles: float
    min_alive_ticks: int
    min_hp_frac: float
    single_use: bool = True
    max_charges: int = 1

    @property
    def cooldown_ticks(self) -> int:
        return self.cooldown_ms // TICK_MS


# Verified against royalesim 0.1.73 cards-160635007-20261103.json (16.635 card
# data) and 2026 live CR.
#
# Field mapping from the engine's hero `ability` block:
#   card_name    <- hero_form.form_of for `*_hero` forms, or card.name for a
#                   standalone Champion card with an `ability` block
#   ability_id   <- ability.name
#   elixir_cost  <- ability.mana_cost
#   cooldown_ms  <- ability.cooldown_ms (null encoded as 0 for single-use)
#   max_charges  <- ability.max_charges
#   single_use   <- max_charges == 1 and cooldown_ms is null
#   radius_tiles <- primary combat area-of-effect radius_milli / 1000; 0.0 when
#                   the ability has no radial AOE (self-buff/targeted/line/unit
#                   spawn). Alternate/secondary radii are noted in comments.
#   min_alive_ticks / min_hp_frac are *tactical* survival guards (not engine
#   fields), conservative so the bot does not commit during a vulnerable cast.
#
# IceGolemiteHero_Ability has no pushback and pure -30% slow (no 3rd-blast
# freeze). Live tactical guard requires 20 ticks alive and >= 35% HP.
HERO_ABILITY_SPECS: dict[str, HeroAbilitySpec] = {
    "IceGolemite": HeroAbilitySpec(
        card_name="IceGolemite",
        ability_id="IceGolemiteHero_Ability",
        elixir_cost=2.0,
        cooldown_ms=0,
        single_use=True,
        max_charges=1,
        # IceGolemiteHero_Damage_AEO & IceGolemiteHero_Slow_AEO radius_milli=4000.
        radius_tiles=4.0,
        min_alive_ticks=20,
        min_hp_frac=0.35,
    ),
    "Musketeer": HeroAbilitySpec(
        card_name="Musketeer",
        ability_id="Musketeer_hero_Ability",
        elixir_cost=3.0,
        cooldown_ms=0,
        single_use=True,
        max_charges=1,
        # spawn_ahead relative_y=5 tiles; no radial AOE radius.
        radius_tiles=0.0,
        min_alive_ticks=20,
        min_hp_frac=0.45,
    ),
    "Wizard": HeroAbilitySpec(
        card_name="Wizard",
        ability_id="WizardHeroAbility",
        elixir_cost=1.0,
        cooldown_ms=0,
        single_use=True,
        max_charges=1,
        # royalesim 0.1.73: WizardHero_DamageAEO & WizardHero_MiniTornadoAEO radius_milli=4000.
        radius_tiles=4.0,
        min_alive_ticks=12,
        min_hp_frac=0.25,
    ),
    # --- Hero-form cards (*_hero) ---
    "Berserker": HeroAbilitySpec(
        card_name="Berserker",
        ability_id="BerserkerHeroAbility",
        elixir_cost=3.0,
        cooldown_ms=0,
        single_use=True,
        max_charges=1,
        # action_group self buff/BearForm; no radial AOE.
        radius_tiles=0.0,
        min_alive_ticks=20,
        min_hp_frac=0.35,
    ),
    "Balloon": HeroAbilitySpec(
        card_name="Balloon",
        ability_id="BalloonHero_Ability",
        elixir_cost=2.0,
        cooldown_ms=0,
        single_use=True,
        max_charges=1,
        # throw.landing.radius_milli=2000 damage AOE (throw.radius_milli=6500 is search range).
        radius_tiles=2.0,
        min_alive_ticks=20,
        min_hp_frac=0.35,
    ),
    "Valkyrie": HeroAbilitySpec(
        card_name="Valkyrie",
        ability_id="ValkyrieHero_Ability",
        elixir_cost=3.0,
        cooldown_ms=0,
        single_use=True,
        max_charges=1,
        # spin_chain.area (ValkyrieHero_AEO) radius_milli=2500 damage AOE
        # (spin_chain.radius_milli=5500 is chain acquisition range).
        radius_tiles=2.5,
        min_alive_ticks=20,
        min_hp_frac=0.35,
    ),
    "MiniPekka": HeroAbilitySpec(
        card_name="MiniPekka",
        ability_id="MiniPekkHeroAbility",
        elixir_cost=1.0,
        cooldown_ms=0,
        single_use=True,
        max_charges=1,
        # level_up self buff/heal; no radial AOE.
        radius_tiles=0.0,
        min_alive_ticks=20,
        min_hp_frac=0.35,
    ),
    "Knight": HeroAbilitySpec(
        card_name="Knight",
        ability_id="Knight_hero_Ability",
        elixir_cost=2.0,
        cooldown_ms=0,
        single_use=True,
        max_charges=1,
        # action_group taunt step (Knight_hero_TauntAEO) radius_milli=6500; also self shield.
        radius_tiles=6.5,
        min_alive_ticks=20,
        min_hp_frac=0.35,
    ),
    "MegaMinion": HeroAbilitySpec(
        card_name="MegaMinion",
        ability_id="MegaMinion_Teleport_Ability",
        elixir_cost=2.0,
        cooldown_ms=1000,
        single_use=False,
        max_charges=1,
        # warp single-target strike (instant_range_milli=1600); no radial AOE.
        radius_tiles=0.0,
        min_alive_ticks=20,
        min_hp_frac=0.35,
    ),
    "Giant": HeroAbilitySpec(
        card_name="Giant",
        ability_id="GiantHero_Ability",
        elixir_cost=2.0,
        cooldown_ms=0,
        single_use=True,
        max_charges=1,
        # slap radius_milli=2500 (landing_radius_milli=1000).
        radius_tiles=2.5,
        min_alive_ticks=20,
        min_hp_frac=0.35,
    ),
    "EliteArcher": HeroAbilitySpec(
        card_name="EliteArcher",
        ability_id="EliteArcherHero_Ability",
        elixir_cost=2.0,
        cooldown_ms=0,
        single_use=True,
        max_charges=1,
        # decoy_warp power middle/side projectile radius_milli=1000.
        radius_tiles=1.0,
        min_alive_ticks=20,
        min_hp_frac=0.35,
    ),
    "Bowler": HeroAbilitySpec(
        card_name="Bowler",
        ability_id="BowlerHeroAbility",
        elixir_cost=2.0,
        cooldown_ms=0,
        single_use=True,
        max_charges=1,
        # siege near/far projectiles radius_milli=2000 AOE (near_range_milli=3000,
        # range_milli=11500, normal_start_radius_milli=800).
        radius_tiles=2.0,
        min_alive_ticks=20,
        min_hp_frac=0.35,
    ),
    "Goblins": HeroAbilitySpec(
        card_name="Goblins",
        ability_id="GoblinHero_Ability",
        elixir_cost=1.0,
        cooldown_ms=0,
        single_use=True,
        max_charges=1,
        # flag_spawns at fixed dx/dy offsets; no radial AOE.
        radius_tiles=0.0,
        min_alive_ticks=20,
        min_hp_frac=0.35,
    ),
    "BarbLog": HeroAbilitySpec(
        card_name="BarbLog",
        ability_id="BarbLogHeroAbility",
        elixir_cost=1.0,
        cooldown_ms=0,
        single_use=True,
        max_charges=1,
        # reroll.roll projectile_radius_milli=1300 (roll projectile_radius_y_milli=600).
        radius_tiles=1.3,
        min_alive_ticks=20,
        min_hp_frac=0.35,
    ),
    "DarkPrince": HeroAbilitySpec(
        card_name="DarkPrince",
        ability_id="DarkPrinceHero_Ability",
        elixir_cost=3.0,
        cooldown_ms=0,
        single_use=True,
        max_charges=1,
        # dismount/form swap; no radial AOE radius declared.
        radius_tiles=0.0,
        min_alive_ticks=20,
        min_hp_frac=0.35,
    ),
    "Tombstone": HeroAbilitySpec(
        card_name="Tombstone",
        ability_id="Tombstone_hero_Ability",
        elixir_cost=5.0,
        cooldown_ms=0,
        single_use=True,
        max_charges=1,
        # tomb_monster unit activation; no radial AOE radius declared.
        radius_tiles=0.0,
        min_alive_ticks=20,
        min_hp_frac=0.35,
    ),
    "IceWizard": HeroAbilitySpec(
        card_name="IceWizard",
        ability_id="IceWizardHero_ability",
        elixir_cost=2.0,
        cooldown_ms=0,
        single_use=True,
        max_charges=1,
        # ice_cube freeze.radius_milli=2500 (bridge.radius_milli=2500).
        radius_tiles=2.5,
        min_alive_ticks=20,
        min_hp_frac=0.35,
    ),
    "ElectroWizard": HeroAbilitySpec(
        card_name="ElectroWizard",
        ability_id="ElectroWizardHero_Ability",
        elixir_cost=2.0,
        cooldown_ms=0,
        single_use=True,
        max_charges=1,
        # surge targeted multi-hit (multiple_targets=2); no radial AOE radius.
        radius_tiles=0.0,
        min_alive_ticks=20,
        min_hp_frac=0.35,
    ),
    # --- Standalone Champion card abilities (cards[] with ability block) ---
    "MightyMiner": HeroAbilitySpec(
        card_name="MightyMiner",
        ability_id="MightyMinerLaneSwitch",
        elixir_cost=1.0,
        cooldown_ms=0,
        single_use=True,
        max_charges=1,
        # lane_switch unit spawn; no radial AOE radius declared.
        radius_tiles=0.0,
        min_alive_ticks=20,
        min_hp_frac=0.35,
    ),
    "SkeletonKing": HeroAbilitySpec(
        card_name="SkeletonKing",
        ability_id="SkeletonKing",
        elixir_cost=2.0,
        cooldown_ms=0,
        single_use=True,
        max_charges=1,
        # soul_summon radius_milli=3500 (min_radius_milli=2500).
        radius_tiles=3.5,
        min_alive_ticks=20,
        min_hp_frac=0.35,
    ),
    "ArcherQueen": HeroAbilitySpec(
        card_name="ArcherQueen",
        ability_id="ArcherQueenRapid",
        elixir_cost=1.0,
        cooldown_ms=0,
        single_use=True,
        max_charges=1,
        # self_buff time_ms=3500; no radial AOE.
        radius_tiles=0.0,
        min_alive_ticks=20,
        min_hp_frac=0.35,
    ),
    "Monk": HeroAbilitySpec(
        card_name="Monk",
        ability_id="Deflect",
        elixir_cost=1.0,
        cooldown_ms=0,
        single_use=True,
        max_charges=1,
        # deflect radius_milli=1500, active_ms=4000.
        radius_tiles=1.5,
        min_alive_ticks=20,
        min_hp_frac=0.35,
    ),
    "LittlePrince": HeroAbilitySpec(
        card_name="LittlePrince",
        ability_id="ChampGuardianAbility",
        elixir_cost=3.0,
        cooldown_ms=0,
        single_use=True,
        max_charges=1,
        # guard target_radius_milli=4000 (push_radius_milli=2500, behind_milli=2000).
        radius_tiles=4.0,
        min_alive_ticks=20,
        min_hp_frac=0.35,
    ),
    "Goblinstein": HeroAbilitySpec(
        card_name="Goblinstein",
        ability_id="goblinstein_ability",
        elixir_cost=2.0,
        cooldown_ms=0,
        single_use=True,
        max_charges=1,
        # tether line (width_milli=2000, duration_ms=3500); no radial AOE radius.
        radius_tiles=0.0,
        min_alive_ticks=20,
        min_hp_frac=0.35,
    ),
    "BossBandit": HeroAbilitySpec(
        card_name="BossBandit",
        ability_id="BossBandit_ability",
        elixir_cost=1.0,
        cooldown_ms=3000,
        single_use=False,
        max_charges=2,
        # warp_back; no radial AOE radius.
        radius_tiles=0.0,
        min_alive_ticks=20,
        min_hp_frac=0.35,
    ),
}

# Explicit gaps: abilities present in the 16.635 card data that cannot be
# represented accurately with the current HeroAbilitySpec fields. Keeping these
# visible (instead of silently omitting them) prevents the bot/live encoder
# from treating a conditional/unsupported ability as generically "ready".
UNSUPPORTED_HERO_ABILITIES: dict[str, str] = {
    # cards[GoldenKnight].ability = GoldenKnightChain: mana_cost=1,
    # max_charges=1, cast_ms=0, radius_milli=5000, and
    # held_until_dashing=[ABILITY_COOLDOWN_PAUSED, ABILITY_PENDING,
    # UNIT_CUSTOM_TAG_1]. Availability depends on the dash state, which the
    # static cost/cooldown/radius spec cannot express (a spec would falsely
    # report ready on a standing Golden Knight).
    "GoldenKnight": "held_until_dashing activation condition not representable by current spec fields",
}


def normalize_card_name(name: str | None) -> str:
    return str(name or "").replace(" ", "")


def validate_role_contract(tags: Sequence[int]) -> None:
    """Enforce FirstLight V4 match contract caps (evo<=2, hero<=1, total<=3)."""
    evo_count = sum(1 for t in tags if t & 1)
    hero_count = sum(1 for t in tags if t & 2)
    role_count = sum(1 for t in tags if t & 3)
    if evo_count > MAX_EQUIPPED_EVO:
        raise ValueError(f"V4 contract violated: evo_count={evo_count} > {MAX_EQUIPPED_EVO}")
    if hero_count > MAX_EQUIPPED_HERO:
        raise ValueError(f"V4 contract violated: hero_count={hero_count} > {MAX_EQUIPPED_HERO}")
    if role_count > MAX_DECK_ROLES:
        raise ValueError(f"V4 contract violated: role_count={role_count} > {MAX_DECK_ROLES}")


def compute_deck_tags(
    deck_names: Sequence[str],
    *,
    equipped_evo: Sequence[str] = (),
    equipped_hero: Sequence[str] = (),
    evo_cycle_map: Mapping[str, int] | None = None,
    hero_coding: str = "off",
) -> tuple[int, ...]:
    """Return per-card deck role bitmasks (bit0/val1 = evo, bit1/val2 = hero).

    In ``hero_coding="on"`` mode, only the *equipped* hero slot receives bit 2
    (never unrelated ability-bearing cards such as Musketeer in HOG26_HERO_IG).
    In ``hero_coding="off"`` mode, hero bits are omitted for historical parity.
    """
    if hero_coding not in VALID_HERO_CODING_MODES:
        raise ValueError(f"hero_coding must be one of {VALID_HERO_CODING_MODES}, got {hero_coding!r}")
    cycles = evo_cycle_map if evo_cycle_map is not None else HOG26_EVO_CYCLES
    evo_set = {normalize_card_name(c) for c in equipped_evo}
    hero_set = {normalize_card_name(c) for c in equipped_hero}

    tags: list[int] = []
    evo_used = 0
    hero_used = 0
    role_used = 0
    for raw in deck_names:
        name = normalize_card_name(raw)
        mask = 0
        if hero_coding == "on" and name in hero_set and hero_used < MAX_EQUIPPED_HERO and role_used < MAX_DECK_ROLES:
            mask |= 2
            hero_used += 1
            role_used += 1
        has_evo = int(cycles.get(name, 0)) > 0
        if name in evo_set and has_evo and evo_used < MAX_EQUIPPED_EVO and role_used < MAX_DECK_ROLES:
            mask |= 1
            evo_used += 1
            role_used += 1
        tags.append(mask)

    result = tuple(tags)
    validate_role_contract(result)
    return result


def is_next_play_evolved(
    card_name: str,
    *,
    equipped_evo: set[str],
    own_play_count: int,
    evo_cycle_map: Mapping[str, int] | None = None,
    engine_next_evo: bool | None = None,
) -> bool:
    """Return True iff the card's next play will spawn its evolved form.

    If ``engine_next_evo`` is provided (sim or populated live ``evo`` rows),
    the engine truth wins. Otherwise falls back to exact cycle-count math:
    after ``cycle`` basic plays (count % (cycle + 1) == cycle), next is Evo.
    """
    name = normalize_card_name(card_name)
    if name not in equipped_evo:
        return False
    if engine_next_evo is not None:
        return bool(engine_next_evo)
    cycles = evo_cycle_map if evo_cycle_map is not None else HOG26_EVO_CYCLES
    req = int(cycles.get(name, 0))
    if req <= 0:
        return False
    count = int(own_play_count)
    if count < req:
        return False
    return (count % (req + 1)) == req


def compute_hand_form_code(
    card_name: str,
    *,
    equipped_evo: Sequence[str] = (),
    equipped_hero: Sequence[str] = (),
    own_play_count: int = 0,
    evo_cycle_map: Mapping[str, int] | None = None,
    hero_coding: str = "off",
    engine_next_evo: bool | None = None,
) -> int:
    """Return hand slot form code: 0=base, 1=evolved-ready, 2=hero."""
    if hero_coding not in VALID_HERO_CODING_MODES:
        raise ValueError(f"hero_coding must be one of {VALID_HERO_CODING_MODES}, got {hero_coding!r}")
    name = normalize_card_name(card_name)
    hero_set = {normalize_card_name(c) for c in equipped_hero}
    evo_set = {normalize_card_name(c) for c in equipped_evo}
    if hero_coding == "on" and name in hero_set:
        return 2
    if is_next_play_evolved(
        name,
        equipped_evo=evo_set,
        own_play_count=own_play_count,
        evo_cycle_map=evo_cycle_map,
        engine_next_evo=engine_next_evo,
    ):
        return 1
    return 0


def ability_spec_for_card(card_name: str) -> HeroAbilitySpec | None:
    return HERO_ABILITY_SPECS.get(normalize_card_name(card_name))


def build_ability_runtime_state(
    *,
    hero_card: str,
    source_entity: int | None,
    source_card_id: int | None,
    alive: bool,
    current_tick: int,
    last_used_tick: int | None,
    elixir: float,
    snowstorm: str = "off",
    controller_slot: int = 0,
    hp_frac: float = 1.0,
    alive_ticks: int | None = None,
) -> dict[str, Any] | None:
    """Synthesize a single ``ability-runtime-state.v1`` dict if available.

    Returns ``None`` when unavailable or when Snowstorm is disabled for
    ``IceGolemite``. Enforces single-use per deployment when ``spec.single_use``
    is True (``last_used_tick is not None`` returns ``None``), while still
    validating ``elapsed_ticks = current_tick - last_used_tick >= 0``. For
    non-single-use specs, enforces ``elapsed_ticks >= spec.cooldown_ticks``.
    """
    if snowstorm not in VALID_SNOWSTORM_MODES:
        raise ValueError(f"snowstorm must be one of {VALID_SNOWSTORM_MODES}, got {snowstorm!r}")
    spec = ability_spec_for_card(hero_card)
    if spec is None:
        return None
    if spec.card_name == "IceGolemite" and snowstorm != "on":
        return None
    if not alive or source_entity is None or source_card_id is None:
        return None
    if alive_ticks is not None and int(alive_ticks) < spec.min_alive_ticks:
        return None
    if float(hp_frac) < spec.min_hp_frac:
        return None
    if last_used_tick is not None:
        elapsed = int(current_tick) - int(last_used_tick)
        if elapsed < 0:
            raise ValueError(
                f"current_tick ({current_tick}) < last_used_tick ({last_used_tick})"
            )
        if spec.single_use:
            return None
        if elapsed < spec.cooldown_ticks:
            return None
    if float(elixir) + 1e-9 < spec.elixir_cost:
        return None
    return {
        "version": "ability-runtime-state.v1",
        "ability_id": spec.ability_id,
        "source_entity": int(source_entity),
        "phase": "ready",
        "elixir_cost": float(spec.elixir_cost),
        "available": True,
        "charges": int(spec.max_charges),
        "attributes": {
            "source_card_id": int(source_card_id),
            "controller_slot": int(controller_slot),
            "cooldown_ticks": int(spec.cooldown_ticks),
            "radius_tiles": float(spec.radius_tiles),
            "single_use": bool(spec.single_use),
            "charges": int(spec.max_charges),
        },
    }


def encode_observation_forms(
    *,
    deck_names: Sequence[str],
    hand_names: Sequence[str],
    equipped_evo: Sequence[str],
    equipped_hero: Sequence[str],
    own_play_counts: Mapping[str, int],
    hero_coding: str = "off",
    snowstorm: str = "off",
    engine_next_evo_by_card: Mapping[str, bool] | None = None,
    hero_unit_present: bool = False,
    hero_entity_id: int | None = None,
    hero_card_id: int | None = None,
    current_tick: int = 0,
    last_ability_tick: int | None = None,
    elixir: float = 0.0,
    alive_ticks: int | None = None,
    hp_frac: float = 1.0,
) -> dict[str, Any]:
    """Produce canonical form/ability encoding shared by sim and live checks."""
    deck_tags = compute_deck_tags(
        deck_names,
        equipped_evo=equipped_evo,
        equipped_hero=equipped_hero,
        hero_coding=hero_coding,
    )
    hand_codes = tuple(
        compute_hand_form_code(
            c,
            equipped_evo=equipped_evo,
            equipped_hero=equipped_hero,
            own_play_count=int(own_play_counts.get(normalize_card_name(c), 0)),
            hero_coding=hero_coding,
            engine_next_evo=(
                engine_next_evo_by_card.get(normalize_card_name(c))
                if engine_next_evo_by_card is not None
                else None
            ),
        )
        for c in hand_names
    )
    ability_states: list[dict[str, Any]] = []
    # Hero ability synthesis is enabled when Stage-3 hero coding is effectively
    # on: hero_coding="on" for generic heroes, or snowstorm="on" (which also
    # enables IceGolemite's Snowstorm). build_ability_runtime_state still
    # enforces IceGolemite's snowstorm=="on" requirement and returns None for
    # unknown/unsupported heroes. Defaults (both off) preserve old output.
    if (hero_coding == "on" or snowstorm == "on") and equipped_hero:
        primary_hero = normalize_card_name(equipped_hero[0])
        st = build_ability_runtime_state(
            hero_card=primary_hero,
            source_entity=hero_entity_id,
            source_card_id=hero_card_id,
            alive=hero_unit_present,
            current_tick=current_tick,
            last_used_tick=last_ability_tick,
            elixir=elixir,
            snowstorm=snowstorm,
            alive_ticks=alive_ticks,
            hp_frac=hp_frac,
        )
        if st is not None:
            ability_states.append(st)
    return {
        "hero_coding": hero_coding,
        "snowstorm": snowstorm,
        "deck_tags": deck_tags,
        "hand_form_codes": hand_codes,
        "ability_runtime_states": ability_states,
    }


@dataclass(frozen=True)
class ParityCheckResult:
    """Result of comparing sim-encoded vs live-reconstructed form/ability state."""

    passed: bool
    diffs: tuple[str, ...]
    sim_view: dict[str, Any]
    live_view: dict[str, Any]


def check_sim_live_parity(
    sim_view: Mapping[str, Any],
    live_view: Mapping[str, Any],
) -> ParityCheckResult:
    """Assert 1:1 parity between sim and live form/ability encodings."""
    diffs: list[str] = []
    for key in ("hero_coding", "snowstorm", "deck_tags", "hand_form_codes", "ability_runtime_states"):
        if sim_view.get(key) != live_view.get(key):
            diffs.append(f"{key}: sim={sim_view.get(key)!r} != live={live_view.get(key)!r}")
    return ParityCheckResult(
        passed=not diffs,
        diffs=tuple(diffs),
        sim_view=dict(sim_view),
        live_view=dict(live_view),
    )


@dataclass
class Stage3ProofCounters:
    """Diagnostic counters proving Evo cards and Snowstorm are actually used."""

    total_card_plays: int = 0
    evo_plays_by_card: dict[str, int] = field(default_factory=dict)
    hero_plays_by_card: dict[str, int] = field(default_factory=dict)
    ability_presses_by_card: dict[str, int] = field(default_factory=dict)
    ability_elixir_debited: float = 0.0
    ability_inter_press_ticks: list[int] = field(default_factory=list)
    _last_press_tick: dict[str, int] = field(default_factory=dict)
    _press_ticks: dict[str, list[int]] = field(default_factory=dict)

    def record_play(self, card_name: str, *, form_code: int = 0) -> None:
        name = normalize_card_name(card_name)
        self.total_card_plays += 1
        if form_code == 1:
            self.evo_plays_by_card[name] = self.evo_plays_by_card.get(name, 0) + 1
        elif form_code == 2:
            self.hero_plays_by_card[name] = self.hero_plays_by_card.get(name, 0) + 1

    def record_ability_press(self, hero_card: str, *, tick: int, elixir_cost: float) -> None:
        name = normalize_card_name(hero_card)
        t = int(tick)
        self.ability_presses_by_card[name] = self.ability_presses_by_card.get(name, 0) + 1
        self.ability_elixir_debited += float(elixir_cost)
        prev = self._last_press_tick.get(name)
        if prev is not None and t >= prev:
            self.ability_inter_press_ticks.append(t - prev)
        self._last_press_tick[name] = t
        self._press_ticks.setdefault(name, []).append(t)

    def rollback_ability_press(
        self,
        hero_card: str,
        elixir_cost: float,
        *,
        tick: int | None = None,
    ) -> None:
        """Undo a previously recorded ability press after a failed/refused emission."""
        name = normalize_card_name(hero_card)
        cur = self.ability_presses_by_card.get(name, 0)
        if cur <= 0:
            return
        if cur == 1:
            self.ability_presses_by_card.pop(name, None)
        else:
            self.ability_presses_by_card[name] = cur - 1
        self.ability_elixir_debited = max(0.0, self.ability_elixir_debited - float(elixir_cost))
        hist = self._press_ticks.get(name)
        if hist and (tick is None or hist[-1] == int(tick)):
            popped = hist.pop()
            if hist:
                prev = hist[-1]
                self._last_press_tick[name] = prev
                if popped >= prev:
                    expected = popped - prev
                    for idx in range(len(self.ability_inter_press_ticks) - 1, -1, -1):
                        if self.ability_inter_press_ticks[idx] == expected:
                            self.ability_inter_press_ticks.pop(idx)
                            break
            else:
                self._last_press_tick.pop(name, None)
                self._press_ticks.pop(name, None)

    def merge(self, other: "Stage3ProofCounters") -> None:
        self.total_card_plays += other.total_card_plays
        for k, v in other.evo_plays_by_card.items():
            self.evo_plays_by_card[k] = self.evo_plays_by_card.get(k, 0) + v
        for k, v in other.hero_plays_by_card.items():
            self.hero_plays_by_card[k] = self.hero_plays_by_card.get(k, 0) + v
        for k, v in other.ability_presses_by_card.items():
            self.ability_presses_by_card[k] = self.ability_presses_by_card.get(k, 0) + v
        self.ability_elixir_debited += other.ability_elixir_debited
        self.ability_inter_press_ticks.extend(other.ability_inter_press_ticks)

    @property
    def total_evo_plays(self) -> int:
        return sum(self.evo_plays_by_card.values())

    @property
    def total_hero_plays(self) -> int:
        return sum(self.hero_plays_by_card.values())

    @property
    def total_ability_presses(self) -> int:
        return sum(self.ability_presses_by_card.values())

    def to_dict(self) -> dict[str, Any]:
        inter = self.ability_inter_press_ticks
        return {
            "total_card_plays": self.total_card_plays,
            "total_evo_plays": self.total_evo_plays,
            "evo_plays_by_card": dict(sorted(self.evo_plays_by_card.items())),
            "total_hero_plays": self.total_hero_plays,
            "hero_plays_by_card": dict(sorted(self.hero_plays_by_card.items())),
            "total_ability_presses": self.total_ability_presses,
            "ability_presses_by_card": dict(sorted(self.ability_presses_by_card.items())),
            "ability_elixir_debited": round(self.ability_elixir_debited, 3),
            "ability_inter_press_ticks": list(inter),
            "mean_ability_inter_press_ticks": (
                round(sum(inter) / len(inter), 1) if inter else None
            ),
        }
