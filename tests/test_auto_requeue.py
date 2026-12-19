"""Auto-requeue tests: synthetic frames, no phone / ADB server required.

Pins the safety contract: exact color matching in priority order
(confirm_ok > play_again > post_match_ok > lobby_battle), zero taps while
in battle, and every ADB subprocess argv carrying an explicit ``-P 5039``.
"""

import json
import random
from types import SimpleNamespace

from PIL import Image

from hog26.auto_requeue import (
    RequeueWorker,
    adb_cmd,
    calibrate,
    load_profile,
    match_button,
    parse_wm_size,
    patch_mean_rgb,
    stay_awake,
)

W, H = 200, 400
BUTTONS = {
    "confirm_ok": {"rx": 0.25, "ry": 0.25, "rgb": [255, 0, 0], "patch": 15},
    "play_again": {"rx": 0.30, "ry": 0.82, "rgb": [255, 196, 64], "patch": 15},
    "post_match_ok": {"rx": 0.50, "ry": 0.89, "rgb": [0, 0, 255], "patch": 15},
    "lobby_battle": {"rx": 0.50, "ry": 0.77, "rgb": [255, 200, 0], "patch": 15},
}


def frame(paint: dict[str, tuple[int, int, int]]) -> Image.Image:
    """Grey frame with 15x15 patches painted at the named button spots."""
    img = Image.new("RGB", (W, H), (10, 10, 10))
    for name, color in paint.items():
        b = BUTTONS[name]
        cx, cy = int(b["rx"] * W), int(b["ry"] * H)
        for x in range(cx - 7, cx + 8):
            for y in range(cy - 7, cy + 8):
                img.putpixel((x, y), color)
    return img


class Recorder:
    def __init__(self):
        self.cmds: list[list[str]] = []

    def __call__(self, cmd):
        self.cmds.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout=b"Physical size: 1080x2400")


def assert_all_port_5039(cmds):
    assert cmds, "expected at least one ADB command"
    for cmd in cmds:
        assert cmd[1:3] == ["-P", "5039"], cmd
        assert "-s" in cmd and "d35df4cb4692" in cmd, cmd
        assert cmd[0].endswith("Library/Android/platform-tools/adb"), cmd


# -------------------------------------------------------------- matching


def test_exact_match_each_button():
    assert match_button(frame({"confirm_ok": (255, 0, 0)}), BUTTONS) == "confirm_ok"
    assert match_button(frame({"play_again": (255, 196, 64)}), BUTTONS) == "play_again"
    assert match_button(frame({"post_match_ok": (0, 0, 255)}), BUTTONS) == "post_match_ok"
    assert match_button(frame({"lobby_battle": (255, 200, 0)}), BUTTONS) == "lobby_battle"


def test_priority_confirm_over_post_over_lobby():
    img = frame({"confirm_ok": (255, 0, 0), "post_match_ok": (0, 0, 255),
                 "lobby_battle": (255, 200, 0)})
    assert match_button(img, BUTTONS) == "confirm_ok"
    img = frame({"post_match_ok": (0, 0, 255), "lobby_battle": (255, 200, 0)})
    assert match_button(img, BUTTONS) == "post_match_ok"


def test_play_again_wins_over_post_match_ok_and_lobby():
    # Match-end screen: tapping Play Again restarts directly, so it outranks
    # OK and the lobby Battle button whenever both are visible.
    img = frame({"play_again": (255, 196, 64), "post_match_ok": (0, 0, 255),
                 "lobby_battle": (255, 200, 0)})
    assert match_button(img, BUTTONS) == "play_again"
    img = frame({"play_again": (255, 196, 64), "lobby_battle": (255, 200, 0)})
    assert match_button(img, BUTTONS) == "play_again"


def test_no_match_and_tolerance():
    assert match_button(frame({}), BUTTONS) is None
    # within Euclidean 45 of the calibrated color matches; beyond it does not
    assert match_button(frame({"confirm_ok": (240, 10, 10)}), BUTTONS) == "confirm_ok"
    assert match_button(frame({"confirm_ok": (200, 0, 0)}), BUTTONS) is None


def test_patch_mean_and_fallback_profile_never_matches(tmp_path):
    img = frame({"post_match_ok": (0, 0, 255)})
    assert patch_mean_rgb(img, 0.50, 0.89) == (0.0, 0.0, 255.0)
    profile = load_profile(tmp_path / "missing.json")
    assert profile["buttons"]["post_match_ok"]["rx"] == 0.50
    assert profile["buttons"]["lobby_battle"]["ry"] == 0.77
    # fallback coordinates carry no color -> conservative no-match
    assert match_button(img, profile["buttons"]) is None


# ------------------------------------------------------------------- ADB


def test_adb_cmd_always_explicit_port_and_serial():
    cmd = adb_cmd("shell", "input", "tap", "1", "2")
    assert cmd[1:5] == ["-P", "5039", "-s", "d35df4cb4692"]
    rec = Recorder()
    assert stay_awake(runner=rec) is True
    assert_all_port_5039(rec.cmds)
    assert rec.cmds[0][-4:] == ["svc", "power", "stayon", "usb"]


def test_parse_wm_size():
    assert parse_wm_size("Physical size: 1080x2400\n") == (1080, 2400)
    assert parse_wm_size("garbage") is None


# ---------------------------------------------------------------- worker


def _worker(rec: Recorder) -> RequeueWorker:
    return RequeueWorker(BUTTONS, serial="d35df4cb4692", runner=rec,
                         rng=random.Random(0), log=lambda _msg: None)


def test_zero_taps_while_in_battle():
    rec = Recorder()
    worker = _worker(rec)
    worker.set_in_battle(True)
    img = frame({"confirm_ok": (255, 0, 0), "lobby_battle": (255, 200, 0)})
    assert worker.poll_once(img) is None
    assert rec.cmds == []


def test_out_of_battle_tap_uses_strict_adb():
    rec = Recorder()
    worker = _worker(rec)
    worker._screen_size = (W, H)
    worker.set_in_battle(False)
    img = frame({"lobby_battle": (255, 200, 0)})
    assert worker.poll_once(img) == "lobby_battle"
    assert_all_port_5039(rec.cmds)
    taps = [c for c in rec.cmds if "tap" in c]
    assert len(taps) == 1
    x, y = int(taps[0][-2]), int(taps[0][-1])
    assert abs(x - 100) <= 6 and abs(y - int(0.77 * H)) <= 6  # ±6px jitter only


def test_play_again_no_double_tap_and_matchmaking_grace():
    rec = Recorder()
    worker = _worker(rec)
    worker._screen_size = (W, H)
    img = frame({"play_again": (255, 196, 64)})
    assert worker.poll_once(img, now=1000.0) == "play_again"
    # transition cooldown stops a second Play Again tap
    assert worker.poll_once(img, now=1001.0) is None
    # no stuck-BACK while matchmaking is still finding a game
    assert worker.poll_once(frame({}), now=1021.0) is None
    assert [c for c in rec.cmds if "KEYCODE_BACK" in c] == []
    # the normal safety BACK returns once the grace window has passed
    assert worker.poll_once(frame({}), now=1042.0) is None
    assert any("KEYCODE_BACK" in c for c in rec.cmds)


def test_no_match_no_tap():
    rec = Recorder()
    worker = _worker(rec)
    worker._screen_size = (W, H)
    assert worker.poll_once(frame({})) is None
    assert [c for c in rec.cmds if "tap" in c] == []


# ------------------------------------------------------------ calibration


def test_calibrate_saves_profile_and_annotated_pngs(tmp_path):
    img = frame({"post_match_ok": (0, 0, 255), "lobby_battle": (255, 200, 0)})
    # capture, coords x4; confirm_ok skipped at the end
    answers = iter(["", "0.50,0.89", "", "0.28,0.82", "", "0.50,0.77", "", ""])
    profile_path = tmp_path / "requeue_profile.json"
    calib_dir = tmp_path / "requeue_calib"
    calibrate(profile_path=profile_path, calib_dir=calib_dir,
              input_fn=lambda _prompt: next(answers),
              screencap_fn=lambda: img, log=lambda _msg: None)
    data = json.loads(profile_path.read_text())
    assert data["screen"] == {"width": W, "height": H}
    assert data["buttons"]["post_match_ok"]["rgb"] == [0.0, 0.0, 255.0]
    assert data["buttons"]["play_again"]["rgb"] == [10.0, 10.0, 10.0]
    assert data["buttons"]["lobby_battle"]["rgb"] == [255.0, 200.0, 0.0]
    assert "confirm_ok" not in data["buttons"]
    for name in ("post_match_ok", "play_again", "lobby_battle"):
        assert (calib_dir / f"{name}_raw.png").is_file()
        assert (calib_dir / f"{name}_annotated.png").is_file()
