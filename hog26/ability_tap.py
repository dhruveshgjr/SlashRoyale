"""Tap live ability buttons decoded by the FirstLight policy.

The game link has no ability-press op, so :class:`FirstLightBridge` used to
drop every ``activate_ability`` action.  This helper resolves FirstLight
ability ids (``Musketeer_hero_Ability``) to the hand-calibrated profile keys
(``musketeer_ability``) and taps the button via ADB.  Optional colour
verification is off by default because the stored RGB came from an annotated
crosshair image; legality is enforced by the bridge/decoder instead.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hog26.auto_requeue import (
    COLOR_TOLERANCE,
    capture_frame,
    patch_mean_rgb,
    rgb_distance,
)
from royalebot.device import Device

DEFAULT_PROFILE = Path.home() / (
    "Desktop/Slash_royale/artifacts/ability_profile.json")

# FirstLight ability ids -> the hand-calibrated profile keys.
ABILITY_PROFILE_ALIASES = {
    "Musketeer_hero_Ability": "musketeer_ability",
    "musketeer_hero_ability": "musketeer_ability",
    "IceGolemiteHero_Ability": "ice_golem_ability",
    "icegolemitehero_ability": "ice_golem_ability",
}


def _profile_entry(buttons: dict[str, dict[str, Any]], ability_id: str) -> dict[str, Any] | None:
    entry = buttons.get(ability_id) or buttons.get(ABILITY_PROFILE_ALIASES.get(ability_id, ""))
    if entry is not None:
        return entry
    low = ability_id.lower()
    if "musketeer" in low:
        return buttons.get("musketeer_ability")
    if "icegolem" in low or "ice_golem" in low:
        return buttons.get("ice_golem_ability")
    return None


class AbilityTapper:
    def __init__(self, profile: str | Path | None = None, *,
                 serial: str | None = None, adb_port: int = 5039,
                 require_color: bool = False) -> None:
        path = Path(profile) if profile else DEFAULT_PROFILE
        data = json.loads(path.read_text())
        self.buttons: dict[str, dict[str, Any]] = data.get("abilities") or {}
        self.serial = serial
        self.adb_port = int(adb_port)
        self.profile = path
        # The stored rgb came from an annotated calibration image (crosshair
        # over the button), so it is not a reliable live-screen signature.
        # The decoder already checks ability legality; colour verification is
        # opt-in for setups with a clean, verified patch.
        self.require_color = bool(require_color)

    def __call__(self, action: dict[str, Any]) -> bool:
        """Return True only when a verified ability button was actually tapped."""
        ability_id = str(action.get("ability_id") or "")
        entry = _profile_entry(self.buttons, ability_id)
        if not entry:
            return False
        rx, ry = float(entry["rx"]), float(entry["ry"])
        patch = int(entry.get("patch", 15))
        rgb = entry.get("rgb")
        if rgb is None:
            return False
        try:
            if self.require_color:
                image = capture_frame(self.serial, adb_port=self.adb_port)
                mean = patch_mean_rgb(image, rx, ry, patch)
                if rgb_distance(mean, rgb) > COLOR_TOLERANCE:
                    return False  # button not visible / not ready
            device = Device.from_env(self.serial)
            device.tap_normalized(rx, ry)
            return True
        except Exception:
            return False
