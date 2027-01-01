"""Opt-in async ADB Hero ability tapper (strict port-5039 ADB only).

OFF by default: ``hog26.play_live`` only imports/starts this worker when
``--hero-abilities`` is passed, so every existing CLI path is unchanged.

Design
------
* **Strict ADB**: every subprocess argv is
  ``~/Library/Android/platform-tools/adb -P 5039 -s <serial> ...`` — the exact
  pattern used by :mod:`hog26.auto_requeue`.  Plain ``adb`` is never called.
* **Non-blocking**: the inference thread only evaluates cheap frame predicates
  and drops a :class:`TapRequest` onto a queue.  A daemon worker thread does
  the ``wm size`` / ``input tap`` subprocess work, so no ADB latency is added
  to the decision loop.
* **Never outside battle**: ``set_in_battle(False)`` is checked both when a
  request is queued and again in the worker immediately before tapping.
* **Modes**: ``brain`` fires when the FirstLight bridge natively emits an
  ``activate_ability`` action (Hero presence is synthesized into
  ``ability_state`` inside the bridge).  ``tactical`` fires Trusty Turret from
  local board state only.  ``auto`` does both (brain emission wins the tick;
  otherwise tactical fallback) with a single shared cooldown.
* **Never an elixir steal** (League-1 fix): every trigger path requires
  ``elixir >= MIN_ELIXIR`` (5.5), bridge defenders need 6.0 + 60% HP, and the
  blind ``ready:timeout`` fallback is gone, so 3 elixir is never dumped on an
  empty board.
* **Virtual elixir**: a fired tap costs 3 elixir, but the game only debits it a
  few ticks later.  ``apply_virtual_elixir`` folds a 20-tick ``-3000`` milli
  deduction into the following frames (cleared early once the real balance
  drops by >= 2500), so ``play_live`` hands the brain its true post-turret
  elixir and it stops submitting Cannon/Fireball plays that get refused.

One-time calibration::

    .venv/bin/python -m hog26.hero_ability --calibrate
    .venv/bin/python -m hog26.hero_ability --calibrate --screenshot path/to/battle.png

saves normalized coordinates + RGB patches in ``artifacts/ability_profile.json``
and annotated PNGs in ``artifacts/requeue_calib/``.  The button is auto-detected
from the battle screenshot (magenta cost badge + cyan ring, bottom-right above
the card row), so pressing Enter accepts the real button position instead of a
stale fallback that lands the crosshair on the Hero unit.  Overlays are verified
to sit on the button before the profile is trusted.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import queue
import subprocess
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .auto_requeue import (
    DEFAULT_ADB,
    DEFAULT_SERIAL,
    PATCH_SIZE,
    annotate_image,
    _parse_coords,
    parse_wm_size,
    patch_mean_rgb,
)

# --- strict ADB constants (port 5039, never the standard 5037 server) -------

HERO_ADB_PORT = 5039
DEFAULT_PROFILE_PATH = "artifacts/ability_profile.json"
DEFAULT_CALIB_DIR = "artifacts/requeue_calib"

MUSKETEER = "Musketeer"
ICE_GOLEM = "IceGolemite"
ABILITY_MUSKETEER = "musketeer_ability"
ABILITY_ICE_GOLEM = "ice_golem_ability"
ALL_ABILITIES: tuple[str, ...] = (ABILITY_MUSKETEER, ABILITY_ICE_GOLEM)
TRIGGER_LABELS: dict[str, str] = {
    ABILITY_MUSKETEER: "MusketeerHero",
    ABILITY_ICE_GOLEM: "IceGolemiteHero",
}

# Portrait-layout fallback coordinates for the *ability button* (bottom-right
# above the card row), measured from a real 1080x2460 battle screenshot.  The
# old fallbacks (0.50/0.72, 0.735) pointed at the Hero unit / empty grass, which
# made every tap miss the Trusty Turret button.  Calibration auto-detects the
# button and overrides these; they are only used when no screenshot is present.
FALLBACK_ABILITIES: dict[str, dict[str, float]] = {
    ABILITY_MUSKETEER: {"rx": 0.90, "ry": 0.82},
    ABILITY_ICE_GOLEM: {"rx": 0.90, "ry": 0.82},
}

# --- tactical trigger thresholds -------------------------------------------

TICK_MS = 50
COOLDOWN_TICKS = 22_000 // TICK_MS          # 22 s Hero ability cooldown
MIN_ALIVE_TICKS = 20                        # must survive >= 20 ticks
MIN_HP_FRAC = 0.45                          # healthy enough to commit
BRIDGE_HP_FRAC = 0.60                       # stricter near/past the bridge
ABILITY_ELIXIR_COST = 3.0                   # Trusty Turret / Hero Musketeer cost
ICE_GOLEM_ABILITY_COST = 2.0                # Snowstorm / Hero Ice Golem cost
ICE_GOLEM_COOLDOWN_TICKS = 17_000 // TICK_MS  # 17 s cooldown after ability ends
ICE_GOLEM_RADIUS_TILES = 4.0                # verified moving blizzard aura radius
ICE_GOLEM_MIN_ALIVE_TICKS = 20              # ~1.0 s deployed; avoid cast-death taps
ICE_GOLEM_MIN_HP_FRAC = 0.35                # must survive the 1.0 s cast delay
ICE_GOLEM_MIN_EFFECTIVE = ICE_GOLEM_ABILITY_COST + 0.5  # pending-adjusted floor
ICE_GOLEM_MIN_ENEMIES = 4                   # trigger on 4+ surrounding troops
ICE_GOLEM_MIN_ELIXIR = 5.0                  # leaves 3.0+ elixir after 2-elixir cost
# League-1 fix: the old floor was the bare 3.0 cost, so a tactical dump at
# elixir 3.1-4.7 stole the exact elixir the brain needed for the next defence
# (10-20 tick "not enough elixir" / "client refused" races).  A tactical tap
# must leave a real reserve on top of the ability cost.
MIN_ELIXIR = 5.5
# Near/past the bridge an offensive turret is only worth it with a deeper
# reserve, otherwise the counter-push has nothing left to defend with.
BRIDGE_MIN_ELIXIR = 6.0
# High-priority air/bridge threats justify opening the ability slightly
# earlier (4.5 elixir) ONLY when they are within 7500 wire units of our live
# Musketeer or one of our towers.  General WAIT-tick triggers keep 5.5 so
# 2.5 elixir remains for Log / Ice Spirits / Skeletons.
HIGH_PRIORITY_MIN_ELIXIR = 4.5
HIGH_PRIORITY_RANGE = 7500.0
HIGH_PRIORITY_THREATS = frozenset({
    "MinionGiant", "Balloon", "SkeletonBalloon", "BabyDragon", "RoyalHogs",
    "RoyalHog", "Golem", "MegaKnight", "Giant", "GiantHero", "LavaHound",
})
# There is deliberately NO ready-timeout fallback: firing the one-shot turret
# on an empty board (the old ``ready:timeout@200`` path) burned 3 elixir for
# zero value in every League-1 match.  It only fires on a real target now.

# Post-tap virtual elixir: the client debits the 3-elixir ability several ticks
# after the ADB tap lands.  Until that real debit is visible the bridge would
# otherwise plan with 3 elixir it no longer has.
VIRTUAL_ELIXIR_MILLI = 3_000                # 3 elixir, in wire milli-elixir
VIRTUAL_ELIXIR_TICKS = 20                   # 1 s window after the tap
VIRTUAL_ELIXIR_CLEAR_MILLI = 2_500          # real balance dropped => paid
TANK_NAMES = frozenset({
    "Golem", "Golemite", "ElixirGolem", "LavaHound", "LavaPups", "Giant",
    "MegaKnight", "RoyalGiant", "ElectroGiant", "Balloon", "MinionGiant",
    "HogRider", "RoyalHogs", "BattleRam", "Pekka", "GiantSkeleton",
    "GoblinGiant",
})
TANK_RANGE_TILES = 7.0
CROWD_RANGE_TILES = 6.5                     # >= 2 enemy troops in front
CROWD_MIN = 2
BRIDGE_RANGE_TILES = 5.5                    # defenders/tower near/past bridge
BRIDGE_TILES_FROM_RIVER = 2.0
TILE = 1000.0
BRIDGE_Y = 16_000.0
SPAWN_PRUNE_TICKS = 100                     # forget dead spawns after ~5 s

# --- safe Trusty Turret policy (Dec-2026 client / recorded-live verified) ---
# The ability is single-use per Musketeer deployment since 2026-08-04; only a
# short anti-double-tap debounce is needed.  The turret spawns 2.5 tiles ahead
# of the hero (client data + all recorded live turrets), so the geometry below
# is anchored on the SPAWN POINT, not merely the hero's y coordinate.
TAP_DEBOUNCE_TICKS = 20                    # 1 s anti-double-tap (not a 22 s cooldown)
TURRET_SPAWN_TILES = 2.5
TURRET_RANGE_TILES = 4.0
SPAWN_BLAST_RADIUS_TILES = 2.0
SPAWN_TOWER_CLEAR_TILES = 7.0              # never spawn a defensive turret inside enemy tower range
SPAWN_ENEMY_SIDE_LIMIT_TILES = 18.0        # team0; team1 symmetric at 14.0 (BRIDGE_Y +/- 2 tiles)
MIN_ELIXIR_VISIBLE = 8.0
MIN_ELIXIR_EFFECTIVE = 7.0                 # visible minus pending submitted card spend
WAVE_EXCEPTION_EFFECTIVE = 5.0             # optional high-value ground wave exception (off by default)
PENDING_COST_WINDOW_TICKS = 45             # client debit lag ~1.5-2 s
MUSKETEER_MIN_HP_FRAC = 0.50
MUSKETEER_PULL_AHEAD_MIN_TILES = 3.2
MUSKETEER_PULL_AHEAD_MAX_TILES = 6.5
MUSKETEER_TURRET_DIST_MAX_TILES = 4.5
MUSKETEER_CLUSTER_AHEAD_MIN_TILES = 3.0
MUSKETEER_CLUSTER_RANGE_TILES = 2.5
MUSKETEER_INTERCEPT_AHEAD_MIN_TILES = 3.2
MUSKETEER_INTERCEPT_RANGE_TILES = 2.2
MUSKETEER_INTERCEPT_DIST_MAX_TILES = 2.5
DEFAULT_GROUND_SPEED_TPS = 1.2

# Building-targeting win conditions that the turret can pull / distract.
# Curated: exclude ElectroGiant + fragments/low-value units (BT_NEVER).
BT_PULL = frozenset({
    "HogRider", "RoyalHogs", "RoyalHog", "Balloon", "SkeletonBalloon",
    "Giant", "Golem", "BattleRam", "RamRider", "LavaHound",
    "RoyalGiant", "GoblinGiant", "MinionGiant", "SkeletonBarrel",
})
BT_NEVER = frozenset({"ElectroGiant", "ElixirGolem", "Golemite", "LavaPups"})
BT_SPEED_TPS = {
    "HogRider": 2.4, "RoyalHogs": 2.4, "RoyalHog": 2.4,
    "Balloon": 1.2, "SkeletonBalloon": 1.2,
    "BattleRam": 1.2, "RamRider": 1.2, "MinionGiant": 1.2,
    "SkeletonBarrel": 1.2,
    "Giant": 0.9, "Golem": 0.9, "LavaHound": 0.9,
    "RoyalGiant": 0.9, "GoblinGiant": 0.9,
}
CARD_ELIXIR_COSTS = {
    "Cannon": 3.0, "HogRider": 4.0, "Musketeer": 4.0, "Fireball": 4.0,
    "Log": 2.0, "TheLog": 2.0, "IceGolemite": 2.0, "IceGolem": 2.0,
    "Skeletons": 1.0, "Skeleton": 1.0, "IceSpirits": 1.0, "IceSpirit": 1.0,
}


def card_elixir_cost(card: Any) -> float:
    """Elixir cost of a played card (live ``play.card`` names)."""
    name = str(card or "")
    base = _base_name(name)
    if base in CARD_ELIXIR_COSTS:
        return float(CARD_ELIXIR_COSTS[base])
    if name in CARD_ELIXIR_COSTS:
        return float(CARD_ELIXIR_COSTS[name])
    return 0.0



# --------------------------------------------------------------------- ADB


def active_adb_port() -> int:
    """Return the active RoyaleBot ADB port (``ROYALEBOT_ADB_PORT`` or 5039).

    ``play_live._auto_adb`` may move the session to 5037 when another adb
    server owns the phone; ability taps must follow the same server as the
    game link instead of blindly using 5039.
    """
    raw = str(os.environ.get("ROYALEBOT_ADB_PORT", "") or "").strip()
    if raw:
        try:
            port = int(raw)
            if 0 < port < 65536:
                return port
        except ValueError:
            pass
    return HERO_ADB_PORT


def active_serial(explicit: str | None = None) -> str | None:
    return explicit or os.environ.get("ROYALEBOT_SERIAL") or None


def hero_adb_cmd(*args: str, serial: str | None = None,
                 adb_path: str | Path | None = None,
                 adb_port: int | None = None) -> list[str]:
    """Build ``<adb> -P <active-port> -s <serial> ...``."""
    port = int(adb_port) if adb_port is not None else active_adb_port()
    return [
        str(adb_path or DEFAULT_ADB),
        "-P",
        str(port),
        "-s",
        str(active_serial(serial) or DEFAULT_SERIAL),
        *[str(a) for a in args],
    ]


def run_hero_adb(*args: str, serial: str | None = None,
                 adb_path: str | Path | None = None, runner: Callable | None = None,
                 timeout: float = 10.0, adb_port: int | None = None) -> Any:
    run = runner or (
        lambda cmd: subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
    )
    return run(hero_adb_cmd(*args, serial=serial, adb_path=adb_path, adb_port=adb_port))


@dataclass(frozen=True)
class TapRequest:
    """One queued ability tap, with the context needed for the verify log."""

    ability: str
    tick: int
    elixir: float
    reason: str
    hp_frac: float = 1.0
    cost: float = ABILITY_ELIXIR_COST


# ------------------------------------------------------------------ profile


def default_abilities() -> dict[str, dict[str, Any]]:
    return {
        name: {"rx": v["rx"], "ry": v["ry"], "rgb": None, "patch": PATCH_SIZE}
        for name, v in FALLBACK_ABILITIES.items()
    }


def load_profile(path: str | Path | None = DEFAULT_PROFILE_PATH) -> dict[str, Any]:
    """Load calibrated abilities, filling gaps with fallback coordinates."""
    abilities = default_abilities()
    profile: dict[str, Any] = {"abilities": abilities}
    if not path:
        return profile
    p = Path(path)
    if not p.is_file():
        return profile
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return profile
    profile = data if isinstance(data, dict) else {}
    saved = profile.get("abilities") or profile.get("buttons") or {}
    for name, entry in saved.items():
        if not isinstance(entry, dict) or "rx" not in entry or "ry" not in entry:
            continue
        abilities[name] = {
            "rx": float(entry["rx"]), "ry": float(entry["ry"]),
            "rgb": entry.get("rgb"), "patch": int(entry.get("patch", PATCH_SIZE)),
        }
    profile["abilities"] = abilities
    return profile


def save_profile(path: str | Path, abilities: dict[str, Any], *,
                 screen: tuple[int, int] | None = None,
                 serial: str | None = None) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {"abilities": abilities}
    if screen is not None:
        data["screen"] = {"width": int(screen[0]), "height": int(screen[1])}
    if serial:
        data["serial"] = str(serial)
    p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return p


# --------------------------------------------------------------- calibration


def detect_ability_button(image: Any, *, log: Callable[[str], None] | None = None) -> tuple[float, float] | None:
    """Find the Hero ability button in a battle screenshot.

    Both Hero abilities share the circular button at the bottom-right, above
    the card row.  Two visual cues are used (most confident first):

    1. the magenta elixir-cost badge on the button's upper-left edge, followed
       by the vivid cyan ring immediately down/right of it;
    2. the cyan ring alone, when the badge is hidden by an animation.

    Returns normalized ``(rx, ry)`` of the button centre, or ``None`` when no
    button is visible (lobby screen, Hero not deployed, ability on cooldown).
    """
    import numpy as np

    w, h = image.size
    if w < 64 or h < 64:
        return None
    a = np.asarray(image.convert("RGB"), dtype=np.int16)
    yy, xx = np.indices((h, w))
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]

    def cyan() -> tuple[Any, Any]:
        return ((b > 185) & (g > 135) & (r < 100)
                & (b - r > 115) & (b - g > 15))

    # Magenta cost badge (the "3" bubble).  Kept in the bottom-right quadrant
    # above the card row so the card-row elixir badge cannot be mistaken for it.
    roi = (xx > 0.70 * w) & (yy > 0.70 * h) & (yy < 0.86 * h)
    mag = (roi & (r > 140) & (b > 140) & (g < 115)
           & (r - g > 55) & (b - g > 55))
    ys, xs = np.nonzero(mag)
    cx = cy = None
    if xs.size >= 25:
        # Median resists stray magenta pixels from nearby card art.
        bx, by = float(np.median(xs)), float(np.median(ys))
        ring_roi = (
            (xx >= bx - 0.02 * w) & (xx <= bx + 0.16 * w)
            & (yy >= by - 0.02 * h) & (yy <= min(by + 0.08 * h, 0.845 * h))
        )
        ring_ys, ring_xs = np.nonzero(ring_roi & cyan())
        if ring_xs.size >= 40:
            cx = float(ring_xs.min() + ring_xs.max()) / 2.0
            cy = float(ring_ys.min() + ring_ys.max()) / 2.0
        else:
            # Badge centre -> button centre offset measured on a real
            # 1080x2460 battle screenshot (badge sits up-left of the button).
            cx, cy = bx + 0.052 * w, by + 0.030 * h
    if cx is None:
        ring_roi = (xx > 0.76 * w) & (yy > 0.74 * h) & (yy < 0.845 * h)
        ys, xs = np.nonzero(ring_roi & cyan())
        if xs.size < 40:
            return None
        cx = float(xs.min() + xs.max()) / 2.0
        cy = float(ys.min() + ys.max()) / 2.0
    rx, ry = cx / w, cy / h
    if not (0.72 <= rx <= 0.99 and 0.72 <= ry <= 0.88):
        if log:
            log(f"[ability] detected button candidate ({rx:.3f},{ry:.3f}) "
                "outside the expected bottom-right region; ignored")
        return None
    if log:
        log(f"[ability] auto-detected ability button at ({rx:.3f},{ry:.3f})")
    return round(rx, 3), round(ry, 3)


def _capture(serial: str | None, *, adb_path: str | Path | None = None,
             runner: Callable | None = None, timeout: float = 15.0,
             adb_port: int | None = None):
    """Screencap one RGB frame through the active ADB server."""
    proc = run_hero_adb("exec-out", "screencap", "-p", serial=serial,
                        adb_path=adb_path, runner=runner, timeout=timeout,
                        adb_port=adb_port)
    data = getattr(proc, "stdout", b"") or b""
    if not data:
        raise RuntimeError(f"screencap returned no data (rc={getattr(proc, 'returncode', '?')})")
    from PIL import Image

    return Image.open(io.BytesIO(data)).convert("RGB")


def calibrate(serial: str | None = None, *, adb_port: int | None = None,
              adb_path: str | Path | None = None,
              profile_path: str | Path = DEFAULT_PROFILE_PATH,
              calib_dir: str | Path = DEFAULT_CALIB_DIR,
              screenshot: str | Path | None = None,
              input_fn: Callable[[str], str] | None = None,
              screencap_fn: Callable[[], Any] | None = None,
              include_ice_golem: bool = True,
              log: Callable[[str], None] | None = None) -> Path:
    """Calibrate normalized coords + RGB patches from one battle screenshot.

    ``screenshot`` (or ``screencap_fn``) supplies the image; by default a real
    battle screenshot is captured over ``adb -P 5039``.  ``input_fn`` answers
    coordinate prompts; an empty answer accepts the auto-detected button (or
    the fallback when no button is visible in the screenshot).  If manual
    coordinates disagree with the detected button, a loud warning is logged.
    """
    adb_port = active_adb_port() if adb_port is None else int(adb_port)
    if not 0 < adb_port < 65536:
        raise ValueError(f"invalid hero ability ADB port {adb_port}")
    ask = input_fn or input
    say = log or (lambda msg: print(msg, flush=True))
    serial = serial or DEFAULT_SERIAL
    if screenshot is not None and screencap_fn is None:
        from PIL import Image

        screencap_fn = lambda: Image.open(str(screenshot)).convert("RGB")  # noqa: E731
    cap = screencap_fn or (
        lambda: _capture(serial, adb_path=adb_path, adb_port=adb_port)
    )
    image = cap()
    screen = image.size
    out_dir = Path(calib_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = load_profile(profile_path)
    abilities = default_abilities()
    for name, entry in saved["abilities"].items():
        if entry.get("rgb") is not None:
            abilities[name] = entry

    # Both Hero abilities use the same bottom-right button slot.  Detect it
    # once from this screenshot so Enter calibrates the real button, not the
    # fallback that previously landed the crosshair on the Hero unit.
    detected = detect_ability_button(image, log=say)
    if detected is None:
        say("[ability] WARNING: no ability button visible in this screenshot "
            "(deploy the Hero and wait for the button before calibrating); "
            "empty answers will use the fallback coordinates.")

    names = [ABILITY_MUSKETEER] + ([ABILITY_ICE_GOLEM] if include_ice_golem else [])
    for name in names:
        fallback = FALLBACK_ABILITIES.get(name)
        preferred = detected or (
            (fallback["rx"], fallback["ry"]) if fallback else None
        )
        say(f"\n[ability] {name}: over the Hero ability button at the bottom-right "
            f"(above the card row).")
        if preferred is not None:
            prompt = (f"[ability] {name} normalized coords rx,ry "
                      f"(Enter = {'detected' if detected else 'fallback'} "
                      f"{preferred[0]:.3f},{preferred[1]:.3f}): ")
        else:
            prompt = f"[ability] {name} normalized coords rx,ry (Enter = SKIP): "
        try:
            coords = _parse_coords(ask(prompt) or "")
        except EOFError:
            coords = None
        if coords is None:
            if preferred is None:
                continue
            coords = preferred
        rx, ry = coords
        if detected is not None and (abs(rx - detected[0]) > 0.05
                                     or abs(ry - detected[1]) > 0.05):
            say(f"[ability] WARNING: {name} coords ({rx:.3f},{ry:.3f}) are far "
                f"from the detected button at ({detected[0]:.3f},{detected[1]:.3f}); "
                "the tap will likely miss the ability button.")
        else:
            say(f"[ability] {name}: crosshair verified on the ability button "
                f"({rx:.3f},{ry:.3f}).")
        rgb = patch_mean_rgb(image, rx, ry)
        abilities[name] = {
            "rx": rx, "ry": ry,
            "rgb": [round(float(c), 1) for c in rgb], "patch": PATCH_SIZE,
        }
        annotate_image(image, rx, ry, f"{name} ({rx:.3f},{ry:.3f})").save(
            out_dir / f"{name}_annotated.png")
        say(f"[ability] {name}: ({rx:.3f},{ry:.3f}) rgb={[round(c) for c in rgb]} "
            f"-> {out_dir / (name + '_annotated.png')}")
        save_profile(profile_path, abilities, screen=screen, serial=serial)
    path = save_profile(profile_path, abilities, screen=screen, serial=serial)
    say(f"\n[ability] saved {path}; annotated PNGs in {out_dir}/")
    return path


# ------------------------------------------------------------------ trigger


def _team_of(frame: Any, bridge: Any = None) -> int:
    team = getattr(bridge, "team", None)
    if team is not None and int(team) in (0, 1):
        return int(team)
    for p in (getattr(frame, "players", []) or []):
        deck = {str(c) for c in (getattr(p, "deck", []) or [])}
        if MUSKETEER in deck:
            return int(getattr(p, "team", 0))
    return 0


def _alive(frame: Any, team: int, name: str) -> list[Any]:
    """Alive units of ``team`` whose card is ``name`` (Hero forms included).

    Live Null frames report the spawned *form* name -- ``MusketeerHero``, not
    the card name ``Musketeer``.  An exact-name check made both the tactical
    tapper and the brain's Hero synthesis blind to a deployed Hero, so the
    ability button was never pressed.  ``_base_name`` strips ``Hero``/_EV1/
    subform suffixes the same way the FirstLight bridge resolves live forms.
    """
    out = []
    for u in (getattr(frame, "units", []) or []):
        if _base_name(getattr(u, "name", "")) != name or int(getattr(u, "team", -1)) != team:
            continue
        hp = getattr(u, "hp", None)
        if hp is not None and int(hp) <= 0:
            continue
        out.append(u)
    return out


def _base_name(name: Any) -> str:
    """Strip form suffixes (``Giant_EV1`` -> ``Giant``, ``GolemHero`` -> ``Golem``)."""
    base = str(name).split("_", 1)[0]
    return base[:-4] if base.endswith("Hero") else base


def _is_ice_golem_hero_form(name: Any) -> bool:
    """True only for spawned Hero Ice Golem forms (never plain IceGolemite)."""
    s = str(name or "")
    if "Hero" not in s:
        return False
    return _base_name(s) in (ICE_GOLEM, "IceGolem")


def _alive_hero_ice_golems(frame: Any, team: int) -> list[Any]:
    out = []
    for u in (getattr(frame, "units", []) or []):
        if int(getattr(u, "team", -1)) != team:
            continue
        if not _is_ice_golem_hero_form(getattr(u, "name", "")):
            continue
        hp = getattr(u, "hp", None)
        if hp is not None and int(hp) <= 0:
            continue
        out.append(u)
    return out


def _hp_frac(u: Any) -> float:
    try:
        hp, mx = float(u.hp), float(u.max_hp or 0)
        return max(0.0, min(1.0, hp / mx)) if mx > 0 else 1.0
    except (TypeError, ValueError):
        return 1.0


def _high_priority_near(frame: Any, team: int, musks: list[Any] | None = None) -> list[tuple[float, str]]:
    """Live high-priority air/bridge threats within 7500 wire units of our
    Musketeer or one of our towers."""
    if musks is None:
        musks = _alive(frame, team, MUSKETEER)
    own_musks = [(float(getattr(u, "x", 0)), float(getattr(u, "y", 0))) for u in musks]
    own_towers = [
        (float(getattr(u, "x", 0)), float(getattr(u, "y", 0)))
        for u in (getattr(frame, "units", []) or [])
        if int(getattr(u, "team", -1)) == team
        and int(getattr(u, "kind", 0) or 0) in (2, 3)
        and not (getattr(u, "hp", None) is not None and int(u.hp) <= 0)
    ]
    anchors = own_musks + own_towers
    if not anchors:
        return []
    out: list[tuple[float, str]] = []
    for u in (getattr(frame, "units", []) or []):
        if int(getattr(u, "team", -1)) == team:
            continue
        hp_u = getattr(u, "hp", None)
        if hp_u is not None and int(hp_u) <= 0:
            continue
        name = str(getattr(u, "name", ""))
        if name not in HIGH_PRIORITY_THREATS and _base_name(name) not in HIGH_PRIORITY_THREATS:
            continue
        ux, uy = float(getattr(u, "x", 0)), float(getattr(u, "y", 0))
        dist = min(math.hypot(ux - ax, uy - ay) for ax, ay in anchors)
        if dist <= HIGH_PRIORITY_RANGE:
            out.append((dist, name))
    return out


class HeroAbilityTapper:
    """Frame-driven tactical/brain detector + async ADB tapper.

    ``runner`` is injectable so tests capture every ADB argv (and assert the
    explicit ``-P 5039``).  ``log`` is injectable for deterministic tests.
    """

    def __init__(self, profile: dict[str, Any] | None = None, *,
                 serial: str | None = None, mode: str = "tactical",
                 runner: Callable | None = None, log: Callable | None = None,
                 adb_path: str | Path | None = None,
                 adb_port: int | None = None,
                 min_elixir: float | None = None,
                 hero: str = "auto",
                 ig_min_enemies: int = ICE_GOLEM_MIN_ENEMIES,
                 allow_wave_exception: bool = False):
        if mode not in ("auto", "brain", "tactical"):
            raise ValueError(f"unknown ability mode {mode!r}")
        if hero not in ("auto", "musketeer", "ice_golem"):
            raise ValueError(f"unknown ability hero {hero!r}")
        self.mode = mode
        self.hero = hero
        self.ig_min_enemies = max(1, int(ig_min_enemies))
        self.min_elixir: float | None = float(min_elixir) if min_elixir is not None else None
        self.allow_wave_exception = bool(allow_wave_exception)
        self.last_trigger_cost: float = ABILITY_ELIXIR_COST
        self.profile = profile if profile is not None else load_profile(None)
        prof_serial = None
        if isinstance(self.profile, dict):
            prof_serial = self.profile.get("serial")
        self.serial = active_serial(serial) or prof_serial or DEFAULT_SERIAL
        self.adb_path = adb_path
        self._adb_port_override = int(adb_port) if adb_port is not None else None
        self._runner = runner or (
            lambda cmd: subprocess.run(cmd, capture_output=True, timeout=10.0, check=False)
        )
        self._log = log or (lambda msg: print(msg, flush=True))
        self._queue: queue.Queue[TapRequest | None] = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._in_battle = False
        # Calibrated screenshots carry the exact screen size; prefer it over a
        # later `wm size` query so rx/ry map to the same pixels as calibration.
        scr = (self.profile.get("screen") or {}) if isinstance(self.profile, dict) else {}
        self._screen_size: tuple[int, int] | None = None
        if int(scr.get("width") or 0) > 0 and int(scr.get("height") or 0) > 0:
            self._screen_size = (int(scr["width"]), int(scr["height"]))
        # tactical state
        self._last_trigger_tick: int | None = None
        self._spawns: dict[Any, dict[str, int | bool]] = {}
        self._recent_plays: list[tuple[int, float]] = []
        # verification records (tick, elixir, reason, tap coords, ability)
        self.taps: list[dict[str, Any]] = []
        # every fire decision (also counted when no ADB worker is running, so
        # offline replays can audit the trigger floor exactly).
        self.triggers: list[dict[str, Any]] = []
        self.stats: Counter = Counter()
        # post-tap virtual elixir window (see apply_virtual_elixir)
        self._virtual_until_tick: int | None = None
        self._virtual_ref_milli: int = 0
        self._virtual_cost_milli: int = VIRTUAL_ELIXIR_MILLI
        self._virtual_clear_milli: int = VIRTUAL_ELIXIR_CLEAR_MILLI

    @property
    def adb_port(self) -> int:
        return self._adb_port_override if self._adb_port_override is not None else active_adb_port()

    # -- lifecycle ---------------------------------------------------------

    def set_in_battle(self, in_battle: bool) -> None:
        with self._lock:
            self._in_battle = bool(in_battle)
            if not in_battle:
                self._spawns.clear()  # new battle: clean cooldown/spawn state
                self._last_trigger_tick = None
                self._recent_plays.clear()
                self._clear_virtual_elixir()
            else:
                self._recent_plays.clear()

    @property
    def in_battle(self) -> bool:
        with self._lock:
            return self._in_battle

    def reset(self) -> None:
        self._spawns.clear()
        self._last_trigger_tick = None
        self._recent_plays.clear()
        self._clear_virtual_elixir()

    # -- pending card spend ------------------------------------------------

    def note_card_play(self, tick: int, cost: float) -> None:
        """Record a just-submitted card play so the ability floor uses REAL elixir.

        The client debits a card play ~30-40 ticks after submit; until then the
        visible balance still looks spendable.  ``play_live`` calls this when
        it sends a play, and the Musketeer gate subtracts the pending cost.
        """
        c = float(cost or 0.0)
        if c <= 0.0:
            return
        t = int(tick)
        self._recent_plays.append((t, c))
        self._recent_plays = [
            (pt, pc) for (pt, pc) in self._recent_plays
            if t - pt <= PENDING_COST_WINDOW_TICKS
        ]

    def pending_card_cost(self, tick: int) -> float:
        t = int(tick)
        total = 0.0
        for pt, pc in self._recent_plays:
            if 0 <= t - pt <= PENDING_COST_WINDOW_TICKS:
                total += pc
        return total

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="hero-ability", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._queue.put_nowait(None)
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    # -- post-tap virtual elixir ------------------------------------------

    def _clear_virtual_elixir(self) -> None:
        self._virtual_until_tick = None
        self._virtual_ref_milli = 0
        self._virtual_cost_milli = VIRTUAL_ELIXIR_MILLI
        self._virtual_clear_milli = VIRTUAL_ELIXIR_CLEAR_MILLI

    def _arm_virtual_elixir(self, req: TapRequest) -> None:
        """Start (or extend) the post-tap deduction window for one fired tap.

        ``req.elixir`` is the balance the decision was made on.  When a window
        is already open its baseline is kept: that frame may itself have been
        virtually debited, and re-basing on the debited value would hide the
        client's real charge from the early-clear test below.
        """
        tick = int(req.tick)
        requested = int(round(float(req.elixir) * 1000.0))
        cost_milli = int(round(float(getattr(req, "cost", ABILITY_ELIXIR_COST)) * 1000.0))
        if self._virtual_until_tick is None:
            self._virtual_ref_milli = requested
            self._virtual_cost_milli = cost_milli
            self._virtual_clear_milli = max(500, cost_milli - 500)
        else:
            self._virtual_ref_milli = max(self._virtual_ref_milli, requested)
            self._virtual_cost_milli = cost_milli
            self._virtual_clear_milli = max(500, cost_milli - 500)
            self.stats["virtual_elixir_extended"] += 1
        self._virtual_until_tick = max(tick + VIRTUAL_ELIXIR_TICKS,
                                      self._virtual_until_tick or 0)
        self.stats["virtual_elixir_armed"] += 1

    def apply_virtual_elixir(self, frame: Any, team: int | None = None) -> int:
        """Debit the pending ability cost from ``frame`` in place.

        Called by ``hog26.play_live`` immediately before ``bridge.step`` so the
        brain sees its true post-turret balance instead of the pre-tap one.
        Returns the milli-elixir deducted (0 when no window is active).

        The window lasts :data:`VIRTUAL_ELIXIR_TICKS` ticks from the tap.  It is
        cleared early as soon as the observed balance has actually dropped by
        :data:`VIRTUAL_ELIXIR_CLEAR_MILLI` (the client charged the ability), so
        the deduction is never double-counted.
        """
        until = self._virtual_until_tick
        if until is None:
            return 0
        tick = int(getattr(frame, "tick", 0) or 0)
        if tick > until:
            self._clear_virtual_elixir()
            self.stats["virtual_elixir_expired"] += 1
            return 0
        team = _team_of(frame, None) if team is None else int(team)
        players = getattr(frame, "players", None) or []
        player = players[team] if 0 <= team < len(players) else None
        if player is None:
            return 0
        observed = int(getattr(player, "elixir_milli", 0) or 0)
        if observed <= self._virtual_ref_milli - self._virtual_clear_milli:
            # The real debit landed: stop pretending.
            self._clear_virtual_elixir()
            self.stats["virtual_elixir_cleared"] += 1
            return 0
        deducted = min(self._virtual_cost_milli, max(0, observed))
        player.elixir_milli = observed - deducted
        self.stats["virtual_elixir_frames"] += 1
        return deducted

    # -- async ADB ---------------------------------------------------------

    def _adb(self, *args: str) -> Any:
        return self._runner(hero_adb_cmd(*args, serial=self.serial,
                                         adb_path=self.adb_path,
                                         adb_port=self.adb_port))

    def _tap(self, req: TapRequest) -> tuple[int, int] | None:
        """Do the real tap.  Returns pixel coords, or None when suppressed."""
        if not self.in_battle:  # hard gate: NEVER tap outside a battle
            return None
        entry = self.profile["abilities"].get(req.ability) or {}
        if "rx" not in entry or "ry" not in entry:
            return None
        rx, ry = float(entry["rx"]), float(entry["ry"])
        size = self._screen_size
        if size is None:
            proc = self._adb("shell", "wm", "size")
            out = getattr(proc, "stdout", b"")
            if isinstance(out, (bytes, bytearray)):
                out = out.decode("utf-8", "ignore")
            size = parse_wm_size(str(out or ""))
            self._screen_size = size
        w, h = size or (1080, 2400)
        x = min(max(int(round(rx * w)), 0), w - 1)
        y = min(max(int(round(ry * h)), 0), h - 1)
        self._adb("shell", "input", "tap", str(x), str(y))
        line = (f"[ability] trigger={TRIGGER_LABELS.get(req.ability, req.ability)} "
                f"tick={req.tick} tap=({x},{y}) "
                f"elixir={req.elixir:.1f} reason={req.reason}")
        with self._lock:
            self.taps.append({"ability": req.ability, "tick": req.tick,
                              "tap": (x, y), "elixir": req.elixir,
                              "reason": req.reason, "hp_frac": req.hp_frac})
        self._log(line)
        return x, y

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                req = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if req is None:
                break
            try:
                self._tap(req)
            except Exception as exc:  # a flaky ADB call must never kill the loop
                self._log(f"[ability] tap failed ({req.ability}): {exc}")

    def queue_tap(self, req: TapRequest) -> bool:
        """Non-blocking enqueue from the inference thread."""
        if not self.in_battle:
            return False
        try:
            self._queue.put_nowait(req)
        except queue.Full:
            return False
        # The tap is now committed: the brain must plan with 3 elixir less
        # from this frame on, until the client's real debit is visible.
        self._arm_virtual_elixir(req)
        self._note_trigger(req)
        return True

    def fire_now(self, req: TapRequest) -> tuple[int, int] | None:
        """Synchronous tap helper used by tests and the replay harness."""
        if not self.in_battle:
            return None
        self._arm_virtual_elixir(req)
        self._note_trigger(req)
        return self._tap(req)

    def _note_trigger(self, req: TapRequest) -> None:
        """Record one fire decision for the verify log / replay audit."""
        entry = {"ability": req.ability, "tick": int(req.tick),
                 "elixir": float(req.elixir), "reason": str(req.reason),
                 "hp_frac": float(req.hp_frac),
                 "cost": float(getattr(req, "cost", ABILITY_ELIXIR_COST))}
        self.last_trigger_cost = float(getattr(req, "cost", ABILITY_ELIXIR_COST))
        with self._lock:
            self.triggers.append(entry)
            if len(self.triggers) > 1000:
                del self.triggers[:500]
        self.stats["triggers"] += 1
        self.stats[f"trigger:{str(req.reason).split('@', 1)[0].split(':', 1)[0]}"] += 1

    # -- decision ----------------------------------------------------------

    def _elixir_floors(self) -> tuple[float, float, float]:
        """Return ``(general, bridge, priority)`` elixir floors."""
        if self.min_elixir is None:
            return MIN_ELIXIR, BRIDGE_MIN_ELIXIR, HIGH_PRIORITY_MIN_ELIXIR
        floor = self.min_elixir
        return max(MIN_ELIXIR, floor), max(BRIDGE_MIN_ELIXIR, floor), max(HIGH_PRIORITY_MIN_ELIXIR, floor)

    def _ice_golem_elixir_floor(self) -> float:
        return self.min_elixir if self.min_elixir is not None else ICE_GOLEM_MIN_ELIXIR

    def decide_ice_golem(self, frame: Any, team: int | None = None) -> tuple[bool, TapRequest | None]:
        """Evaluate the Hero Ice Golem 'Snowstorm' trigger (2 elixir, 4-tile aura).

        Fires when at least ``self.ig_min_enemies`` living enemy troops (air or
        ground) are inside the 4.0-tile blizzard radius, we hold enough elixir
        (visible >= 5.0 by default; pending card spend leaves effective >= 2.5),
        and the Hero has enough HP/alive time to survive the 1.0-second cast.
        """
        if not self.in_battle or getattr(frame, "game_over", False):
            return False, None
        team = _team_of(frame, None) if team is None else int(team)
        tick = int(getattr(frame, "tick", 0))
        player = (getattr(frame, "players", []) or [None])[team]
        milli = getattr(player, "elixir_milli", None) if player is not None else None
        elixir = float(milli or 0) / 1000.0
        if elixir < self._ice_golem_elixir_floor():
            return False, None
        # Subtract card plays submitted in the last ~45 ticks: the client
        # debits them ~30-40 ticks late.  Evidence: r3_ig10 game 2 tick 1391
        # fired with visible 6.3 while a 4-elixir Fireball was pending
        # (effective 2.3) and did not activate.  Confirmed live activations
        # succeeded down to effective 2.9, so block below 2.5 (cost 2 + 0.5)
        # while keeping the visible-elixir floor at 5.0.
        effective = elixir - self.pending_card_cost(tick)
        if effective < ICE_GOLEM_MIN_EFFECTIVE:
            return False, None
        # Snowstorm is single-use per Ice Golem deployment since 2026-08-04;
        # only a short anti-double-tap debounce is global (per-uid fired is the
        # real single-use guard), so a fresh deployment can fire again quickly.
        if (self._last_trigger_tick is not None
                and tick - self._last_trigger_tick < TAP_DEBOUNCE_TICKS):
            return False, None

        golems = _alive_hero_ice_golems(frame, team)
        if not golems:
            return False, None
        present: set[Any] = set()
        target: Any | None = None
        for u in golems:
            uid = getattr(u, "uid", id(u))
            present.add(uid)
            rec = self._spawns.get(uid)
            if rec is None:
                age_ms = int(getattr(u, "age_ms", 0) or 0)
                rec = {"first": tick - age_ms // TICK_MS, "last": tick, "fired": False}
                self._spawns[uid] = rec
                self._log(f"[ability] hero seen: name={getattr(u, 'name', '')} "
                          f"uid={uid} tick={tick} elixir={elixir:.1f} "
                          f"hp={_hp_frac(u):.2f}")
            rec["last"] = tick
            if not rec["fired"] and target is None:
                target = u
        for uid in list(self._spawns):
            if uid not in present and tick - int(self._spawns[uid]["last"]) > SPAWN_PRUNE_TICKS:
                del self._spawns[uid]
        if target is None:
            return False, None
        uid = getattr(target, "uid", id(target))
        rec = self._spawns[uid]
        if tick - int(rec["first"]) < ICE_GOLEM_MIN_ALIVE_TICKS:
            return False, None
        hp = _hp_frac(target)
        if hp < ICE_GOLEM_MIN_HP_FRAC:
            return False, None

        gx, gy = float(getattr(target, "x", 0)), float(getattr(target, "y", 0))
        rad = ICE_GOLEM_RADIUS_TILES * TILE
        nearby = 0
        for u in (getattr(frame, "units", []) or []):
            if int(getattr(u, "team", -1)) == team:
                continue
            hp_u = getattr(u, "hp", None)
            if hp_u is not None and int(hp_u) <= 0:
                continue
            if int(getattr(u, "kind", 0) or 0) != 0:  # troops only (air + ground)
                continue
            ux, uy = float(getattr(u, "x", 0)), float(getattr(u, "y", 0))
            if math.hypot(ux - gx, uy - gy) <= rad:
                nearby += 1
        if nearby < self.ig_min_enemies:
            return False, None

        req = TapRequest(
            ABILITY_ICE_GOLEM, tick, elixir,
            f"snowstorm:{nearby}@{ICE_GOLEM_RADIUS_TILES:.1f}",
            hp, cost=ICE_GOLEM_ABILITY_COST,
        )
        self._last_trigger_tick = tick
        rec["fired"] = True
        return True, req

    def decide(self, frame: Any, team: int | None = None) -> tuple[bool, TapRequest | None]:
        """Evaluate the active Hero ability trigger on one frame.

        Mutates cooldown/spawn bookkeeping only when a tap is decided.  Returns
        ``(False, None)`` outside battle, without touching ADB.
        """
        if not self.in_battle or getattr(frame, "game_over", False):
            return False, None
        if self.hero == "ice_golem":
            return self.decide_ice_golem(frame, team)
        if self.hero == "auto":
            fired, req = self.decide_ice_golem(frame, team)
            if fired:
                return True, req
        team = _team_of(frame, None) if team is None else int(team)
        tick = int(getattr(frame, "tick", 0))
        player = (getattr(frame, "players", []) or [None])[team]
        milli = getattr(player, "elixir_milli", None) if player is not None else None
        elixir = float(milli or 0) / 1000.0

        # Post-Aug-2026 Trusty Turret: single-use per Musketeer deployment.
        # Only a short debounce is global; real elixir subtracts pending plays.
        visible_floor = max(MIN_ELIXIR_VISIBLE, float(self.min_elixir or 0.0))
        if elixir < visible_floor:
            return False, None
        if (self._last_trigger_tick is not None
                and tick - self._last_trigger_tick < TAP_DEBOUNCE_TICKS):
            return False, None
        pending = self.pending_card_cost(tick)
        effective = elixir - pending
        if effective < WAVE_EXCEPTION_EFFECTIVE:
            return False, None

        musks = _alive(frame, team, MUSKETEER)
        if not musks:
            return False, None
        present: set[Any] = set()
        tracked: list[tuple[Any, dict[str, Any]]] = []
        for u in musks:
            uid = getattr(u, "uid", id(u))
            present.add(uid)
            rec = self._spawns.get(uid)
            if rec is None:
                age_ms = int(getattr(u, "age_ms", 0) or 0)
                rec = {"first": tick - age_ms // TICK_MS, "last": tick, "fired": False}
                self._spawns[uid] = rec
                self._log(f"[ability] hero seen: name={getattr(u, 'name', '')} "
                          f"uid={uid} tick={tick} elixir={elixir:.1f} "
                          f"hp={_hp_frac(u):.2f}")
            rec["last"] = tick
            tracked.append((u, rec))
        for uid in list(self._spawns):
            if uid not in present and tick - int(self._spawns[uid]["last"]) > SPAWN_PRUNE_TICKS:
                del self._spawns[uid]
        if not tracked:
            return False, None

        units = list(getattr(frame, "units", []) or [])
        hand = {_base_name(str(c)) for c in (getattr(player, "hand", []) or [])}
        cannon_in_hand = "Cannon" in hand
        cannon_on_field = any(
            int(getattr(u, "team", -1)) == team
            and _base_name(str(getattr(u, "name", "") or "")) == "Cannon"
            and not (getattr(u, "hp", None) is not None and int(u.hp) <= 0)
            for u in units
        )
        enemy = [
            u for u in units
            if int(getattr(u, "team", -1)) != team
            and not (getattr(u, "hp", None) is not None and int(u.hp) <= 0)
        ]

        for musk, rec in tracked:
            if rec["fired"]:
                continue
            if tick - int(rec["first"]) < MIN_ALIVE_TICKS:
                continue
            hp = _hp_frac(musk)
            if hp < MUSKETEER_MIN_HP_FRAC:
                continue
            mx = float(getattr(musk, "x", 0))
            my = float(getattr(musk, "y", 0))
            direction = 1.0 if team == 0 else -1.0
            if team == 0:
                if my >= BRIDGE_Y:
                    continue
            else:
                if my <= BRIDGE_Y:
                    continue
            sx = mx
            sy = my + direction * TURRET_SPAWN_TILES * TILE
            # Defensive turret must land on our side and outside enemy tower range.
            if team == 0 and sy > SPAWN_ENEMY_SIDE_LIMIT_TILES * TILE:
                continue
            if team == 1 and sy < (32.0 - SPAWN_ENEMY_SIDE_LIMIT_TILES) * TILE:
                continue
            if any(
                int(getattr(u, "team", -1)) != team
                and int(getattr(u, "kind", 0) or 0) in (2, 3)
                and not (getattr(u, "hp", None) is not None and int(u.hp) <= 0)
                and math.hypot(float(getattr(u, "x", 0)) - sx,
                               float(getattr(u, "y", 0)) - sy)
                <= SPAWN_TOWER_CLEAR_TILES * TILE
                for u in units
            ):
                continue

            hero_max = float(getattr(musk, "max_hp", 0) or 0)
            if hero_max <= 0:
                hero_max = float(getattr(musk, "hp", 0) or 1.0) / max(hp, 1e-6)

            # T0 — defensive pull/block of a real building-targeting win condition.
            bt: list[tuple[float, str, float, float]] = []
            for u in enemy:
                if int(getattr(u, "kind", 0) or 0) != 0:
                    continue
                base = _base_name(str(getattr(u, "name", "") or ""))
                if base not in BT_PULL or base in BT_NEVER:
                    continue
                ux = float(getattr(u, "x", 0)); uy = float(getattr(u, "y", 0))
                ahead = (uy - my) * direction / TILE
                lateral = abs(ux - sx) / TILE
                d_spawn = math.hypot(ux - sx, uy - sy) / TILE
                if lateral > MUSKETEER_CLUSTER_RANGE_TILES:
                    continue
                if ahead < MUSKETEER_PULL_AHEAD_MIN_TILES or ahead > MUSKETEER_PULL_AHEAD_MAX_TILES:
                    continue
                if d_spawn > MUSKETEER_TURRET_DIST_MAX_TILES:
                    continue
                speed = float(BT_SPEED_TPS.get(base, DEFAULT_GROUND_SPEED_TPS))
                eta = d_spawn / max(speed, 1e-6)
                if not (1.0 <= eta <= 3.5):
                    continue
                bt.append((eta, base, ahead, d_spawn))
            if bt:
                if effective >= MIN_ELIXIR_EFFECTIVE and (
                    not cannon_in_hand or cannon_on_field or len(bt) >= 2
                ):
                    eta, base, ahead, d_spawn = min(bt)
                    reason = f"pull:{base}@ahead={ahead:.1f},d_spawn={d_spawn:.1f},eta={eta:.1f}"
                    rec["fired"] = True
                    self._last_trigger_tick = tick
                    return True, TapRequest(ABILITY_MUSKETEER, tick, elixir, reason, hp)

            # T1 — high-value same-lane ground wave/cluster.
            cluster: list[tuple[float, float, float]] = []
            for u in enemy:
                if int(getattr(u, "kind", 0) or 0) != 0:
                    continue
                if bool(getattr(u, "flying", False)):
                    continue
                base = _base_name(str(getattr(u, "name", "") or ""))
                if base in BT_NEVER:
                    continue
                ux = float(getattr(u, "x", 0)); uy = float(getattr(u, "y", 0))
                ahead = (uy - my) * direction / TILE
                lateral = abs(ux - sx) / TILE
                d_spawn = math.hypot(ux - sx, uy - sy) / TILE
                if lateral > MUSKETEER_CLUSTER_RANGE_TILES:
                    continue
                if ahead < MUSKETEER_CLUSTER_AHEAD_MIN_TILES:
                    continue
                if d_spawn > MUSKETEER_TURRET_DIST_MAX_TILES:
                    continue
                eta = d_spawn / max(DEFAULT_GROUND_SPEED_TPS, 1e-6)
                if not (1.0 <= eta <= 4.0):
                    continue
                mh = float(getattr(u, "max_hp", 0) or 0) or float(getattr(u, "hp", 0) or 0)
                cluster.append((ahead, d_spawn, mh))
            if cluster:
                n_cl = len(cluster)
                hp_sum = sum(c[2] for c in cluster)
                qualifies = n_cl >= 3 or (n_cl >= 2 and hp_sum >= 1.5 * hero_max)
                log_cover = (
                    "Log" in hand and n_cl >= 2
                    and all(c[2] <= 0.40 * hero_max for c in cluster)
                )
                if qualifies and not log_cover:
                    eff_ok = effective >= MIN_ELIXIR_EFFECTIVE
                    if (not eff_ok and self.allow_wave_exception and n_cl >= 2
                            and hp_sum >= 1.5 * hero_max and hp >= 0.85
                            and effective >= WAVE_EXCEPTION_EFFECTIVE):
                        eff_ok = True
                    if eff_ok:
                        min_eta = min(c[1] for c in cluster) / max(DEFAULT_GROUND_SPEED_TPS, 1e-6)
                        reason = (f"cluster:{n_cl}@{hp_sum / max(hero_max, 1e-6):.1f}x"
                                  f"@eta={min_eta:.1f}")
                        rec["fired"] = True
                        self._last_trigger_tick = tick
                        return True, TapRequest(ABILITY_MUSKETEER, tick, elixir, reason, hp)

            # T1b — intercept heavy non-building-targeting melee only in front.
            if effective >= MIN_ELIXIR_EFFECTIVE and not cannon_in_hand:
                for u in enemy:
                    if int(getattr(u, "kind", 0) or 0) != 0:
                        continue
                    if bool(getattr(u, "flying", False)):
                        continue
                    base = _base_name(str(getattr(u, "name", "") or ""))
                    if base in BT_PULL or base in BT_NEVER:
                        continue
                    ux = float(getattr(u, "x", 0)); uy = float(getattr(u, "y", 0))
                    ahead = (uy - my) * direction / TILE
                    lateral = abs(ux - sx) / TILE
                    d_spawn = math.hypot(ux - sx, uy - sy) / TILE
                    if lateral > MUSKETEER_INTERCEPT_RANGE_TILES:
                        continue
                    if ahead < MUSKETEER_INTERCEPT_AHEAD_MIN_TILES:
                        continue
                    if d_spawn > MUSKETEER_INTERCEPT_DIST_MAX_TILES:
                        continue
                    enemy_max = float(getattr(u, "max_hp", 0) or 0) or float(getattr(u, "hp", 0) or 0)
                    enemy_hp = float(getattr(u, "hp", 0) or 0)
                    if enemy_max < 1.2 * hero_max:
                        continue
                    if not (hp <= 0.85 or enemy_hp >= 1.6 * hero_max):
                        continue
                    reason = f"intercept:{base}@ahead={ahead:.1f},d_spawn={d_spawn:.1f}"
                    rec["fired"] = True
                    self._last_trigger_tick = tick
                    return True, TapRequest(ABILITY_MUSKETEER, tick, elixir, reason, hp)

        return False, None

    # -- per-frame hook ----------------------------------------------------

    def on_frame(self, frame: Any, bridge: Any = None,
                 team: int | None = None, *, allow_auto: bool = True) -> TapRequest | None:
        """Called once per live frame from the inference loop (non-blocking).

        ``allow_auto=False`` is used by play_live on ticks where the brain
        submitted a card play: the tactical fallback only fires on WAIT ticks.
        """
        if not self.in_battle or getattr(frame, "game_over", False):
            return None
        team = _team_of(frame, bridge) if team is None else int(team)
        tick = int(getattr(frame, "tick", 0))
        player = (getattr(frame, "players", []) or [None])[team]
        elixir = float(getattr(player, "elixir_milli", 0) or 0) / 1000.0

        if self.mode in ("brain", "auto") and bridge is not None:
            gen_floor, _bridge_floor, prio_floor = self._elixir_floors()
            consume = getattr(bridge, "consume_ability_emits", None)
            emits = consume() if callable(consume) else []
            for em in emits:
                aid = str(em.get("ability_id", ""))
                brain_cd_ok = (self._last_trigger_tick is None
                               or tick - self._last_trigger_tick >= TAP_DEBOUNCE_TICKS)
                priority = bool(_high_priority_near(frame, team))
                floor = prio_floor if priority else gen_floor
                if self.hero in ("auto", "musketeer") and "Musketeer" in aid and brain_cd_ok and elixir >= floor:
                    req = TapRequest(ABILITY_MUSKETEER, tick, elixir,
                                     f"brain:{aid or 'activate_ability'}",
                                     cost=ABILITY_ELIXIR_COST)
                    if self.queue_tap(req):
                        self.stats["ability_brain_taps"] += 1
                        self._last_trigger_tick = tick
                        return req
                if self.hero in ("auto", "ice_golem") and "IceGolem" in aid:
                    ig_cd_ok = (self._last_trigger_tick is None
                                or tick - self._last_trigger_tick >= ICE_GOLEM_COOLDOWN_TICKS)
                    if ig_cd_ok and elixir >= self._ice_golem_elixir_floor():
                        req = TapRequest(ABILITY_ICE_GOLEM, tick, elixir,
                                         f"brain:{aid or 'activate_ability'}",
                                         cost=ICE_GOLEM_ABILITY_COST)
                        if self.queue_tap(req):
                            self.stats["ability_brain_taps"] += 1
                            self._last_trigger_tick = tick
                            return req

        if allow_auto and self.mode in ("tactical", "auto"):
            fire, req = self.decide(frame, team)
            if fire and req is not None and self.queue_tap(req):
                self.stats["ability_auto_taps"] += 1
                return req
        return None


# --------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="hero_ability",
        description="Async port-5039 ADB Hero ability tapper (calibrate or run).",
    )
    parser.add_argument("--calibrate", action="store_true",
                        help="one-time calibration from a battle screenshot")
    parser.add_argument("--screenshot", help="use an existing PNG instead of capturing via ADB")
    parser.add_argument("--serial", help=f"device serial (default: {DEFAULT_SERIAL})")
    parser.add_argument("--adb-port", type=int, default=None,
                        help="ADB server port (default: ROYALEBOT_ADB_PORT or 5039)")
    parser.add_argument("--adb-path", default=str(DEFAULT_ADB))
    parser.add_argument("--profile", default=DEFAULT_PROFILE_PATH)
    parser.add_argument("--calib-dir", default=DEFAULT_CALIB_DIR)
    parser.add_argument("--no-ice-golem", action="store_true",
                        help="skip the optional ice_golem_ability calibration")
    args = parser.parse_args(argv)
    if not args.calibrate:
        parser.print_help()
        return 0
    calibrate(args.serial, adb_port=args.adb_port, adb_path=args.adb_path,
              profile_path=args.profile, calib_dir=args.calib_dir,
              screenshot=args.screenshot,
              include_ice_golem=not args.no_ice_golem)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
