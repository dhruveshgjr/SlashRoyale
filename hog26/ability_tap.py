"""Compatibility name for the async Hero ability tapper.

The canonical implementation lives in :mod:`hog26.hero_ability` (daemon
ADB worker, active-port resolution, tactical/brain guards, and 20-tick
virtual elixir deduction).  This module keeps the original ``ability_tap``
import name working and exposes the same async tapper class.
"""

from __future__ import annotations

from .hero_ability import (  # noqa: F401
    ABILITY_ELIXIR_COST,
    ABILITY_ICE_GOLEM,
    ABILITY_MUSKETEER,
    BRIDGE_MIN_ELIXIR,
    HIGH_PRIORITY_MIN_ELIXIR,
    HIGH_PRIORITY_RANGE,
    HIGH_PRIORITY_THREATS,
    MIN_ELIXIR,
    VIRTUAL_ELIXIR_CLEAR_MILLI,
    VIRTUAL_ELIXIR_MILLI,
    VIRTUAL_ELIXIR_TICKS,
    HeroAbilityTapper,
    TapRequest,
    active_adb_port,
    active_serial,
    hero_adb_cmd,
    load_profile,
    run_hero_adb,
)

# Backwards-compatible name used by earlier live patches.
AbilityTapper = HeroAbilityTapper

__all__ = [
    "AbilityTapper",
    "HeroAbilityTapper",
    "TapRequest",
    "ABILITY_ELIXIR_COST",
    "ABILITY_ICE_GOLEM",
    "ABILITY_MUSKETEER",
    "BRIDGE_MIN_ELIXIR",
    "HIGH_PRIORITY_MIN_ELIXIR",
    "HIGH_PRIORITY_RANGE",
    "HIGH_PRIORITY_THREATS",
    "MIN_ELIXIR",
    "VIRTUAL_ELIXIR_CLEAR_MILLI",
    "VIRTUAL_ELIXIR_MILLI",
    "VIRTUAL_ELIXIR_TICKS",
    "active_adb_port",
    "active_serial",
    "hero_adb_cmd",
    "load_profile",
    "run_hero_adb",
]
