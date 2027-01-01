"""Color-verified ADB auto-requeue for unattended live play.

``royalebot`` has no native lobby control: ``royalebot.link.GameLink``
only sends ``kind=play`` card plays (``send_play``) after a handshake, and
``royalebot.bridge.Bridge`` only exposes ``step``/``sent``/``reset`` for one
battle at a time. There is no lobby / requeue / battle-start command, so
this helper drives the phone UI directly over ADB:

* ``adb`` is *always* invoked as
  ``~/Library/Android/platform-tools/adb -P <port> -s <serial> ...``
  (default port ``5039``, default serial ``d35df4cb4692``). Bare ``adb``
  is never called — port 5037 belongs to a foreign server on this machine.
* Buttons are matched by the mean RGB of a 15x15 patch at calibrated
  normalized coordinates (Euclidean distance <= 45), checked in priority
  order ``confirm_ok`` -> ``play_again`` -> ``post_match_ok`` -> ``lobby_battle``.
  On the match-end screen ``play_again`` is checked first, so ladder matches
  restart directly instead of routing through OK -> lobby -> Battle.
* The worker thread taps ONLY while out of battle. The instant a battle
  frame arrives the caller pauses it (``set_in_battle(True)``); after
  ``battle over`` it resumes. It never taps blindly: 20s with no match
  sends one ``KEYCODE_BACK``, 90s stuck logs a warning and pauses 15s.

Calibration (one-time, interactive)::

    .venv/bin/python -m hog26.auto_requeue --calibrate

walks through one match transition, saves normalized tap coordinates +
patch colors to ``artifacts/requeue_profile.json`` and annotated debug
PNGs to ``artifacts/requeue_calib/``. Sane fallback coordinates are used
for any button missing from the profile, but color matching requires a
calibrated color (unknown colors never match — no blind taps).
"""

from __future__ import annotations

import argparse
import io
import json
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ADB = Path.home() / "Library/Android/platform-tools/adb"
DEFAULT_ADB_PORT = 5039
DEFAULT_SERIAL = "d35df4cb4692"
DEFAULT_PROFILE_PATH = "artifacts/requeue_profile.json"
DEFAULT_CALIB_DIR = "artifacts/requeue_calib"

PATCH_SIZE = 15
COLOR_TOLERANCE = 45.0
PRIORITY: tuple[str, ...] = ("confirm_ok", "play_again", "post_match_ok", "lobby_battle")

# Sane portrait-layout fallbacks (normalized rx, ry). ``confirm_ok`` has no
# safe default location, so it is only ever matched when calibrated.
# ``play_again`` sits left of OK on the match-end screen (1080x2460 layout).
FALLBACK_BUTTONS: dict[str, dict[str, float]] = {
    "play_again": {"rx": 0.28, "ry": 0.822},
    "post_match_ok": {"rx": 0.50, "ry": 0.89},
    "lobby_battle": {"rx": 0.50, "ry": 0.77},
}
NEUTRAL_SPOT = (0.50, 0.15)
CALIBRATION_STEPS: tuple[tuple[str, str], ...] = (
    ("post_match_ok", "on the match-end screen, over the blue OK button at the bottom"),
    (
        "play_again",
        "on the match-end screen, over the yellow/orange Play Again button (left of OK) — "
        "calibrate this to restart ladder matches directly instead of going via the lobby",
    ),
    ("lobby_battle", "on the main/lobby screen, over the yellow/orange Battle button"),
    (
        "confirm_ok",
        "on the confirmation popup shown after tapping Battle, over its OK button "
        "(press Enter at the coords prompt to SKIP if no such popup appears)",
    ),
)


# --------------------------------------------------------------------- ADB


def adb_cmd(
    *args: str,
    serial: str | None = None,
    adb_port: int = DEFAULT_ADB_PORT,
    adb_path: str | Path | None = None,
) -> list[str]:
    """Build a strict ADB argv: always ``<adb> -P <port> -s <serial> ...``."""
    return [
        str(adb_path or DEFAULT_ADB),
        "-P",
        str(int(adb_port)),
        "-s",
        str(serial or DEFAULT_SERIAL),
        *[str(a) for a in args],
    ]


def run_adb(serial: str | None, *args: str, adb_port: int = DEFAULT_ADB_PORT,
            adb_path: str | Path | None = None, timeout: float = 15.0,
            capture: bool = True) -> subprocess.CompletedProcess:
    """Run one ADB command through :func:`adb_cmd` (never bare ``adb``)."""
    return subprocess.run(
        adb_cmd(*args, serial=serial, adb_port=adb_port, adb_path=adb_path),
        capture_output=capture,
        timeout=timeout,
        check=False,
    )


def parse_wm_size(text: str) -> tuple[int, int] | None:
    """Parse ``wm size`` output (``Physical size: 1080x2400``) -> (w, h)."""
    for line in text.splitlines():
        line = line.strip()
        if "size:" in line.lower():
            tail = line.rsplit(":", 1)[-1].strip()
            try:
                w_s, h_s = tail.lower().split("x", 1)
                return int(w_s), int(h_s)
            except ValueError:
                continue
    return None


def capture_frame(serial: str | None = None, *, adb_port: int = DEFAULT_ADB_PORT,
                  adb_path: str | Path | None = None, runner: Callable | None = None,
                  timeout: float = 15.0):
    """Screencap one frame as a PIL RGB image (``exec-out screencap -p``)."""
    run = runner or (
        lambda cmd: subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
    )
    proc = run(adb_cmd("exec-out", "screencap", "-p", serial=serial,
                       adb_port=adb_port, adb_path=adb_path))
    data = getattr(proc, "stdout", b"") or b""
    if not data:
        raise RuntimeError(f"screencap returned no data (rc={getattr(proc, 'returncode', '?')})")
    from PIL import Image

    return Image.open(io.BytesIO(data)).convert("RGB")


def stay_awake(serial: str | None = None, *, adb_port: int = DEFAULT_ADB_PORT,
               adb_path: str | Path | None = None, runner: Callable | None = None) -> bool:
    """``svc power stayon usb`` so the phone does not lock mid-session.

    Non-fatal: returns False instead of raising when the device denies it.
    """
    run = runner or (
        lambda cmd: subprocess.run(cmd, capture_output=True, timeout=10.0, check=False)
    )
    try:
        proc = run(adb_cmd("shell", "svc", "power", "stayon", "usb",
                           serial=serial, adb_port=adb_port, adb_path=adb_path))
        return getattr(proc, "returncode", 1) == 0
    except Exception:
        return False


# ------------------------------------------------------------------ images


def _patch_box(image, rx: float, ry: float, patch: int = PATCH_SIZE) -> tuple[int, int, int, int]:
    w, h = image.size
    cx = min(max(int(round(float(rx) * w)), 0), w - 1)
    cy = min(max(int(round(float(ry) * h)), 0), h - 1)
    half = patch // 2
    return (max(0, cx - half), max(0, cy - half),
            min(w, cx + half + 1), min(h, cy + half + 1))


def patch_mean_rgb(image, rx: float, ry: float, patch: int = PATCH_SIZE) -> tuple[float, float, float]:
    """Mean RGB of the ``patch``x``patch`` region around normalized (rx, ry)."""
    x0, y0, x1, y1 = _patch_box(image, rx, ry, patch)
    region = image.crop((x0, y0, x1, y1))
    px = list(region.get_flattened_data()) if hasattr(region, "get_flattened_data") \
        else list(region.getdata())
    n = max(1, len(px))
    return (sum(p[0] for p in px) / n, sum(p[1] for p in px) / n,
            sum(p[2] for p in px) / n)


def rgb_distance(a: Any, b: Any) -> float:
    return (sum((float(x) - float(y)) ** 2 for x, y in zip(a, b))) ** 0.5


def annotate_image(image, rx: float, ry: float, label: str):
    """Copy of ``image`` with the tap patch boxed, cross-haired and labelled."""
    from PIL import ImageDraw

    out = image.copy()
    w, h = out.size
    cx, cy = int(round(float(rx) * w)), int(round(float(ry) * h))
    x0, y0, x1, y1 = _patch_box(out, rx, ry)
    draw = ImageDraw.Draw(out)
    draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(255, 0, 0), width=max(2, w // 200))
    arm = max(10, w // 40)
    draw.line([cx - arm, cy, cx + arm, cy], fill=(255, 0, 0), width=max(2, w // 300))
    draw.line([cx, cy - arm, cx, cy + arm], fill=(255, 0, 0), width=max(2, w // 300))
    draw.text((min(cx + arm // 2, w - 1), max(0, cy - arm)), label, fill=(255, 0, 0))
    return out


def match_button(image, buttons: dict[str, Any], tolerance: float = COLOR_TOLERANCE) -> str | None:
    """First button (priority order) whose patch color matches ``image``.

    Buttons without a calibrated RGB never match. Returns None otherwise.
    """
    for name in PRIORITY:
        entry = buttons.get(name) or {}
        rgb = entry.get("rgb")
        if rgb is None:
            continue
        mean = patch_mean_rgb(image, float(entry["rx"]), float(entry["ry"]),
                              int(entry.get("patch", PATCH_SIZE)))
        if rgb_distance(mean, rgb) <= tolerance:
            return name
    return None


# ------------------------------------------------------------------ profile


def default_buttons() -> dict[str, dict[str, Any]]:
    """Fallback buttons: sane coordinates, no calibrated colors (never match)."""
    return {name: {"rx": v["rx"], "ry": v["ry"], "rgb": None, "patch": PATCH_SIZE}
            for name, v in FALLBACK_BUTTONS.items()}


def load_profile(path: str | Path | None = DEFAULT_PROFILE_PATH) -> dict[str, Any]:
    """Load calibrated buttons, filling gaps with fallback coordinates.

    Prefers ``artifacts/requeue_profile.json`` whenever present; missing
    buttons fall back to :data:`FALLBACK_BUTTONS` coordinates (rgb=None).
    """
    buttons = default_buttons()
    profile: dict[str, Any] = {"buttons": buttons}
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
    saved = profile.get("buttons") or {}
    for name, entry in saved.items():
        if not isinstance(entry, dict) or "rx" not in entry or "ry" not in entry:
            continue
        buttons[name] = {
            "rx": float(entry["rx"]),
            "ry": float(entry["ry"]),
            "rgb": entry.get("rgb"),
            "patch": int(entry.get("patch", PATCH_SIZE)),
        }
    profile["buttons"] = buttons
    return profile


def save_profile(path: str | Path, buttons: dict[str, Any], *,
                 screen: tuple[int, int] | None = None, serial: str | None = None) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {"buttons": buttons}
    if screen is not None:
        data["screen"] = {"width": int(screen[0]), "height": int(screen[1])}
    if serial:
        data["serial"] = str(serial)
    p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return p


# ------------------------------------------------------------------- worker


class RequeueWorker(threading.Thread):
    """Background thread that taps calibration-verified buttons out of battle.

    All ADB goes through ``runner`` (injectable for tests) with commands
    built by :func:`adb_cmd`, so every subprocess call carries ``-P 5039``.
    ``screencap_fn`` is injectable; the default captures via ADB exec-out.
    """

    def __init__(self, buttons: dict[str, Any], *, serial: str | None = None,
                 adb_port: int = DEFAULT_ADB_PORT, adb_path: str | Path | None = None,
                 requeue_delay: float = 3.0, poll_seconds: float = 2.0,
                 cooldown_seconds: float = 2.5, battle_cooldown_seconds: float = 10.0,
                 no_match_back_seconds: float = 20.0, stuck_seconds: float = 90.0,
                 stuck_pause_seconds: float = 15.0, tolerance: float = COLOR_TOLERANCE,
                 runner: Callable | None = None, screencap_fn: Callable | None = None,
                 rng: random.Random | None = None, log: Callable[[str], None] | None = None):
        super().__init__(name="auto-requeue", daemon=True)
        self.buttons = buttons
        self.serial = serial or DEFAULT_SERIAL
        self.adb_port = int(adb_port)
        self.adb_path = adb_path
        self.requeue_delay = float(requeue_delay)
        self.poll_seconds = float(poll_seconds)
        self.cooldown_seconds = float(cooldown_seconds)
        self.battle_cooldown_seconds = float(battle_cooldown_seconds)
        self.no_match_back_seconds = float(no_match_back_seconds)
        self.stuck_seconds = float(stuck_seconds)
        self.stuck_pause_seconds = float(stuck_pause_seconds)
        self.tolerance = float(tolerance)
        self._runner = runner or (
            lambda cmd: subprocess.run(cmd, capture_output=True, timeout=10.0, check=False)
        )
        self._screencap_fn = screencap_fn or (
            lambda: capture_frame(self.serial, adb_port=self.adb_port, adb_path=adb_path)
        )
        self._rng = rng or random.Random()
        self._log = log or (lambda msg: print(msg, flush=True))
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._in_battle = False
        self._out_since: float | None = None
        self._started_at: float | None = None
        self._cooldown_until = 0.0
        self._paused_until = 0.0
        self._no_match_since: float | None = None
        self._back_allowed_at = 0.0  # grace period after a rematch request

    # -- state (called from the play_live loop thread) -------------------

    def set_in_battle(self, in_battle: bool) -> None:
        with self._lock:
            was = self._in_battle
            self._in_battle = bool(in_battle)
            if in_battle:
                self._out_since = None
                self._no_match_since = None
            elif was:
                self._out_since = time.monotonic()
                self._no_match_since = None

    @property
    def in_battle(self) -> bool:
        with self._lock:
            return self._in_battle

    def stop(self) -> None:
        self._stop_event.set()

    def start(self) -> None:  # noqa: D102 - thin override adding stayon + log
        self._started_at = time.monotonic()
        with self._lock:
            if self._out_since is None and not self._in_battle:
                self._out_since = self._started_at
        if stay_awake(self.serial, adb_port=self.adb_port, adb_path=self.adb_path,
                      runner=self._runner):
            self._log("[requeue] screen stay-awake enabled (svc power stayon usb)")
        else:
            self._log("[requeue] stay-awake denied (non-fatal);")
        super().start()

    # -- ADB actions ------------------------------------------------------

    def _adb(self, *args: str) -> Any:
        return self._runner(adb_cmd(*args, serial=self.serial,
                                     adb_port=self.adb_port, adb_path=self.adb_path))

    def tap_normalized(self, rx: float, ry: float) -> tuple[int, int]:
        size = getattr(self, "_screen_size", None)
        if size is None:
            proc = self._adb("shell", "wm", "size")
            size = parse_wm_size((getattr(proc, "stdout", b"") or b"").decode("utf-8", "ignore") \
                                 if isinstance(getattr(proc, "stdout", b""), (bytes, bytearray))
                                 else str(getattr(proc, "stdout", "") or ""))
            self._screen_size = size
        w, h = size if size else (1080, 2400)
        jx = int(round(self._rng.uniform(-6, 6)))
        jy = int(round(self._rng.uniform(-6, 6)))
        x = min(max(int(round(float(rx) * w)) + jx, 0), w - 1)
        y = min(max(int(round(float(ry) * h)) + jy, 0), h - 1)
        self._adb("shell", "input", "tap", str(x), str(y))
        return x, y

    # -- one decision -----------------------------------------------------

    def poll_once(self, image=None, *, now: float | None = None) -> str | None:
        """One out-of-battle decision. Returns the action taken, or None.

        Fires ZERO taps while ``in_battle`` is True (checked first, always).
        """
        if self.in_battle:
            return None
        now = time.monotonic() if now is None else now
        if now < self._cooldown_until or now < self._paused_until:
            return None
        if image is None:
            try:
                image = self._screencap_fn()
            except Exception as e:  # a flaky screencap must not kill the loop
                self._log(f"[requeue] screencap failed: {e}")
                return None
        matched = match_button(image, self.buttons, self.tolerance)
        if matched is not None:
            entry = self.buttons[matched]
            x, y = self.tap_normalized(float(entry["rx"]), float(entry["ry"]))
            self._log(f"[requeue] matched={matched} tap=({x},{y})")
            self._no_match_since = None
            rematch_requested = matched in {"play_again", "lobby_battle"}
            self._cooldown_until = now + (
                self.battle_cooldown_seconds if rematch_requested
                else self.cooldown_seconds
            )
            if matched == "play_again":
                # Give matchmaking room: never send the "stuck" BACK while the
                # direct rematch is still finding a game.
                self._back_allowed_at = now + self.battle_cooldown_seconds + self.no_match_back_seconds
            return matched
        # No known button: stuck / popup safety, never blind spam.
        if self._no_match_since is None:
            self._no_match_since = now
        elif now - self._no_match_since >= self.no_match_back_seconds and now >= self._back_allowed_at:
            self._adb("shell", "input", "keyevent", "KEYCODE_BACK")
            self._log("[requeue] no button matched for 20s; sent KEYCODE_BACK once")
            self._no_match_since = now
        return None

    # -- loop -------------------------------------------------------------

    def run(self) -> None:
        while not self._stop_event.is_set():
            now = time.monotonic()
            if self.in_battle:
                self._stop_event.wait(0.2)
                continue
            with self._lock:
                out_since = self._out_since
            if out_since is None:
                with self._lock:
                    self._out_since = now
                out_since = now
            # Delay after battle over; on startup also require 4s idle.
            delay = self.requeue_delay
            if self._started_at is not None and out_since == self._started_at:
                delay = max(delay, 4.0)
            if now - out_since < delay:
                self._stop_event.wait(0.2)
                continue
            if now < self._paused_until:
                self._stop_event.wait(0.2)
                continue
            if now - out_since >= self.stuck_seconds:
                self._log(
                    f"[requeue] WARNING: still out of battle after {self.stuck_seconds:.0f}s; "
                    f"pausing taps for {self.stuck_pause_seconds:.0f}s"
                )
                self._paused_until = now + self.stuck_pause_seconds
                with self._lock:
                    self._out_since = self._paused_until
                self._stop_event.wait(0.2)
                continue
            self.poll_once(now=now)
            self._stop_event.wait(self.poll_seconds)


# -------------------------------------------------------------- calibration


def _prompt(text: str) -> str:
    try:
        return input(text).strip()
    except EOFError:
        return ""


def _parse_coords(text: str) -> tuple[float, float] | None:
    parts = [p.strip() for p in text.replace(",", " ").split()]
    if len(parts) != 2:
        return None
    try:
        rx, ry = float(parts[0]), float(parts[1])
    except ValueError:
        return None
    return (rx, ry) if 0.0 <= rx <= 1.0 and 0.0 <= ry <= 1.0 else None


def calibrate(serial: str | None = None, *, adb_port: int = DEFAULT_ADB_PORT,
              adb_path: str | Path | None = None,
              profile_path: str | Path = DEFAULT_PROFILE_PATH,
              calib_dir: str | Path = DEFAULT_CALIB_DIR,
              input_fn: Callable[[str], str] | None = None,
              screencap_fn: Callable[[], Any] | None = None,
              log: Callable[[str], None] | None = None) -> Path:
    """Interactive walk-through: capture each button screen on demand."""
    ask = input_fn or _prompt
    say = log or (lambda msg: print(msg, flush=True))
    serial = serial or DEFAULT_SERIAL
    cap = screencap_fn or (
        lambda: capture_frame(serial, adb_port=adb_port, adb_path=adb_path)
    )
    buttons = default_buttons()
    screen: tuple[int, int] | None = None
    saved = load_profile(profile_path)
    for name in list(saved.get("buttons", {})):
        if saved["buttons"][name].get("rgb") is not None:
            buttons[name] = saved["buttons"][name]

    out_dir = Path(calib_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, instruction in CALIBRATION_STEPS:
        fallback = FALLBACK_BUTTONS.get(name)
        say(f"\n[calibrate] {name}: navigate the phone {instruction}.")
        say("[calibrate] press Enter when that screen is showing to capture screencap...")
        try:
            ask("")
        except EOFError:
            pass
        try:
            image = cap()
        except Exception as e:
            say(f"[calibrate] screencap failed for {name}: {e}; keeping fallback")
            continue
        screen = image.size
        image.save(out_dir / f"{name}_raw.png")
        if fallback is not None:
            prompt = (f"[calibrate] {name} normalized coords rx,ry "
                      f"(Enter = fallback {fallback['rx']:.2f},{fallback['ry']:.2f}): ")
        else:
            prompt = f"[calibrate] {name} normalized coords rx,ry (Enter = SKIP): "
        coords = _parse_coords(ask(prompt) or "")
        if coords is None:
            if fallback is None:
                say(f"[calibrate] skipping {name} (no coords)")
                buttons.pop(name, None)
                continue
            coords = (fallback["rx"], fallback["ry"])
        rx, ry = coords
        rgb = patch_mean_rgb(image, rx, ry)
        buttons[name] = {"rx": rx, "ry": ry,
                         "rgb": [round(float(c), 1) for c in rgb], "patch": PATCH_SIZE}
        annotate_image(image, rx, ry, f"{name} ({rx:.3f},{ry:.3f})").save(
            out_dir / f"{name}_annotated.png")
        say(f"[calibrate] {name}: ({rx:.3f},{ry:.3f}) rgb={[round(c) for c in rgb]} "
            f"-> {out_dir / (name + '_annotated.png')}")
        # Save incrementally: interrupting calibration later must not lose
        # buttons already captured (the profile is usable step-by-step).
        save_profile(profile_path, buttons, screen=screen, serial=serial)

    path = save_profile(profile_path, buttons, screen=screen, serial=serial)
    say(f"\n[calibrate] saved {path}; annotated PNGs in {out_dir}/")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="auto_requeue",
        description="Color-verified ADB auto-requeue (calibrate buttons, then tap them out of battle).",
    )
    parser.add_argument("--calibrate", action="store_true",
                        help="interactive one-time button calibration")
    parser.add_argument("--serial", help=f"device serial (default: {DEFAULT_SERIAL})")
    parser.add_argument("--adb-port", type=int, default=DEFAULT_ADB_PORT)
    parser.add_argument("--profile", default=DEFAULT_PROFILE_PATH)
    args = parser.parse_args(argv)
    if args.calibrate:
        calibrate(args.serial, adb_port=args.adb_port, profile_path=args.profile)
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
