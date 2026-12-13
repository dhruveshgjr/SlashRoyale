#!/usr/bin/env python3
"""Record-raw-first auto-recorder: play_live + headless scrcpy (ADB 5039 only).

By default this ONLY records: each match lands in ~/Desktop/ClashRoyaleSeries/
as day{DD}_match{NN}_{RESULT}_{c0}-{c1}_raw.mp4 + day{DD}_match{NN}_meta.json
(plays with video_sec/card/tile, auto_hook_sec). Pass --auto-edit to also run
auto_editor.py inline per match (finals go to ClashRoyaleSeries/); otherwise edit
on demand after the audit table printed on Ctrl+C. Port 5037 is never spawned
or touched; scrcpy is pinned to the same ADB 5039 server as play_live.
"""
from __future__ import annotations
import argparse, json, os, re, shutil, signal, subprocess, sys, time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ADB_BIN = Path.home()/"Library/Android/platform-tools/adb"
SERIAL = os.environ.get("ANDROID_SERIAL", "")  # empty = first device on ADB 5039
ADB_ENV = {"ADB": str(ADB_BIN), "ADB_SERVER_SOCKET": "tcp:localhost:5039"}
OUT_DEFAULT = Path.home()/"Desktop/ClashRoyaleSeries"  # ALL recordings + data live here
# Verified against ~/.local/bin/scrcpy 5.1 --help: -n/--no-control,
# -m/--max-size, --max-fps, -b/--video-bit-rate (M suffix), -s/--serial.
# 30 fps + 4M cap + no control keeps the phone's encoder from stealing frames
# from the game (the t5-direct vs day1-record diagnostic difference).
SCRCPY_FLAGS = ["--no-playback", "--no-window", "--no-control",
                "--max-size=1920", "--max-fps=30", "--video-bit-rate=4M",
                "--video-codec=h264", "--audio-codec=aac"]
BATTLE_RE = re.compile(r"battle at tick (\d+)")
OVER_RE = re.compile(r"battle over: winner (\w+), crowns \[(\d+),\s*(\d+)\]")
PLAY_RE = re.compile(r"t=(\d+) team(\d+) plays (\S+) \(slot (\d+)\) at \(([\d.]+),\s*([\d.]+)\)")
CARD_KEYS = {"HogRider":"hog", "Cannon":"cannon", "Fireball":"fb"}


def find_scrcpy():
    p = shutil.which("scrcpy")
    if p: return p
    for c in (Path.home()/".local/bin/scrcpy", Path("/opt/homebrew/bin/scrcpy")):
        if c.exists(): return str(c)
    hits = sorted((Path.home()/".local").glob("scrcpy-macos-*/scrcpy"))
    return str(hits[0]) if hits else None


def venv_python():
    p = PROJECT_ROOT/".venv/bin/python"
    return str(p) if p.exists() else sys.executable


def adb_device_state():
    try:
        r = subprocess.run([str(ADB_BIN),"-P","5039","devices"], capture_output=True, text=True, timeout=10)
    except Exception as e:
        return f"error: {e}"
    for line in r.stdout.splitlines():
        parts = line.split()
        if parts and parts[0] == SERIAL:
            return parts[1] if len(parts) > 1 else "?"
        if not SERIAL and len(parts) > 1 and parts[1] == "device":
            return "device"  # no ANDROID_SERIAL set: accept the first ready device
    return "absent"


def run_check(out_dir):
    lines, ok = [], True
    def rep(name, valid, detail):
        nonlocal ok; ok = ok and valid
        lines.append(f"{'OK  ' if valid else 'FAIL'} {name}: {detail}")
    sc = find_scrcpy(); rep("scrcpy", bool(sc), sc or "not found")
    for b in ("ffmpeg","ffprobe"):
        p = shutil.which(b) or (str(Path.home()/".local/bin"/b) if (Path.home()/".local/bin"/b).exists() else None)
        rep(b, bool(p), p or "not found")
    try:
        import PIL; rep("Pillow", True, PIL.__version__)
    except Exception as e:
        rep("Pillow", False, str(e))
    rep("output folder", Path(out_dir).exists(), str(out_dir))
    st = adb_device_state()
    rep("adb -P 5039 device", st == "device", f"{SERIAL} state={st} (port 5037 untouched)")
    return ok, lines


def normalize_crowns(result, c0, c1, our_team=None):
    """Always store crowns as (our_crowns, opp_crowns).

    play_live reports the crown pair in slot order (e.g. [0, 1] when 'us'
    won because our bot sat in team 1). Sorting by the match side -- and
    asserting WIN means ours >= theirs -- makes 'WIN 0-1' impossible.
    """
    a, b = int(c0), int(c1)
    if our_team in (0, 1):
        ours, opp = (a, b) if our_team == 0 else (b, a)
    elif result == "WIN":
        ours, opp = max(a, b), min(a, b)
    elif result == "LOSS":
        ours, opp = min(a, b), max(a, b)
    else:
        ours, opp = a, b
    if result == "WIN" and ours < opp:
        ours, opp = max(a, b), min(a, b)
    if result == "LOSS" and ours > opp:
        ours, opp = min(a, b), max(a, b)
    return ours, opp


def compute_auto_hook_sec(plays, battle_start, battle_end):
    """Cold-open hook: strongly weight the final 45s of the battle, where the
    2x/3x Elixir defenses and clutch finishes happen.

    Default to battle_end-5.0 (just before the final tower drop) so the clip
    teases the chaos without spoiling the crown; only a genuinely denser
    late-game 3s burst overrides the default.
    """
    WINDOW, LATE = 3.0, 45.0
    default = max(battle_start, battle_end - 5.0)
    times = sorted(float(p.get("video_sec", -1)) for p in (plays or [])
                   if battle_start <= float(p.get("video_sec", -1)) <= battle_end)

    def density(t):
        return sum(1 for x in times if t <= x < t + WINDOW)

    def late_density(t):
        lo = max(t, battle_end - LATE)
        return sum(1 for x in times if lo <= x < t + WINDOW)

    def score(t):
        return density(t) + 3.0 * late_density(t)

    if not times:
        return default
    cands = [t for t in times if battle_end - LATE <= t <= default]
    if not cands:
        return default
    best = max(cands, key=lambda t: (score(t), t))
    if score(best) <= score(default):
        return default
    return max(battle_start, min(best, default))


def fmt_mmss(sec):
    s = max(0, int(round(float(sec))))
    return f"{s//60:02d}:{s%60:02d}"


def print_audit(matches, day):
    if not matches:
        print("[auto_session] no matches recorded."); return
    print(f"\n=== MATCH AUDIT \u2014 Day {day} ===")
    print(f"{'#':>3}  {'Result':<10} {'Crowns':<7} {'Plays':>5}  {'Duration':<9} {'Auto-Hook':<10} Raw file")
    for m in matches:
        print(f"{m['n']:>3}  {m['result_display']:<10} {m['crowns']:<7} {m['plays']:>5}  "
              f"{fmt_mmss(m['duration_sec']):<9} {fmt_mmss(m['auto_hook_sec']):<10} {m['raw_name']}")
    print("Edit one match on demand (add --hook-at MM:SS / --no-hook / --notes as wanted):")
    for m in matches:
        print(f"  .venv/bin/python hog26/recording/auto_editor.py --day {day} --match {m['n']}")


def start_scrcpy(scrcpy, serial, raw_path, raw_dir, n):
    log = open(raw_dir/f"scrcpy_match{n:02d}.log", "ab")
    env = {**os.environ, **ADB_ENV}
    cmd = [scrcpy, "-s", serial, *SCRCPY_FLAGS, f"--record={raw_path}"]
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    return proc, time.monotonic(), log


def stop_scrcpy(proc):
    if proc is None or proc.poll() is not None: return
    proc.send_signal(signal.SIGINT)
    try: proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill(); proc.wait(timeout=5)


def spawn_editor(day, match_n, raw_dir, out_dir):
    editor = Path(__file__).resolve().parent/"auto_editor.py"
    log = open(raw_dir/f"editor_match{match_n:02d}.log", "ab")
    cmd = [venv_python(), str(editor), "--day", str(day), "--match", str(match_n),
           "--raw-dir", str(raw_dir), "--out-dir", str(out_dir)]
    nice = shutil.which("nice")
    if nice: cmd = [nice, "-n", "10"] + cmd
    return subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True)


def result_of(winner):
    return {"us":"WIN", "them":"LOSS", "nobody":"DRAW"}.get(winner, "DRAW")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Record raw matches (ADB 5039); audit on exit")
    ap.add_argument("--day", type=int, default=1)
    ap.add_argument("--bot", default="firstlight:everlight")
    ap.add_argument("--fl-gate-bias", type=float, default=None)
    ap.add_argument("--serial", default=SERIAL)
    ap.add_argument("--out-dir", default=str(OUT_DEFAULT))
    ap.add_argument("--auto-edit", action="store_true",
                    help="also run auto_editor.py inline per match (default: raw only)")
    ap.add_argument("--check", action="store_true", help="verify toolchain, then exit")
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="extra args passed to play_live (after --)")
    a = ap.parse_args(argv)
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)  # raw/ may not exist yet
    if a.check:
        ok, lines = run_check(a.out_dir)
        print("\n".join(lines))
        return 0 if ok else 1
    scrcpy = find_scrcpy()
    if not scrcpy:
        print("ERROR: scrcpy not found (~/.local/bin/scrcpy or PATH).", file=sys.stderr); return 1
    if adb_device_state() != "device":
        print(f"ERROR: {a.serial} not ready on ADB 5039; refusing to start.", file=sys.stderr); return 1

    raw_dir = Path(a.out_dir)   # ClashRoyaleSeries/: mp4 + meta.json + logs
    out_dir = raw_dir           # edited finals land here too
    raw_dir.mkdir(parents=True, exist_ok=True)
    extra = [x for x in (a.extra or []) if x != "--"]
    # parity with the direct winning invocation: argv is exactly
    #   .venv/bin/python -m hog26.play_live --bot ... --record-session ... --fl-gate-bias ...
    # (no -u, no injected serial/team, no extra CLI wrappers).
    cmd = [venv_python(), "-m", "hog26.play_live", "--bot", a.bot,
           "--record-session", f"artifacts/fl_everlight_day{a.day}_live.jsonl"]
    if a.fl_gate_bias is not None: cmd += ["--fl-gate-bias", str(a.fl_gate_bias)]
    cmd += extra
    # play_live inherits the caller's environment unchanged: ADB/ADB_SERVER_SOCKET
    # are NOT injected (royalebot always builds `adb -P 5039 -s <serial>` itself,
    # so that override was a no-op for the bot and only ever affected scrcpy).
    # PYTHONUNBUFFERED replaces the old -u argv flag so the observer pipe stays
    # line-by-line; it changes buffering only, never a play decision.
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    print(f"[auto_session] day {a.day} bot={a.bot} adb=5039 (5037 untouched) "
          f"auto_edit={a.auto_edit} scrcpy={' '.join(SCRCPY_FLAGS)}", flush=True)
    live = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    match_n = 1
    prov = raw_dir/f"day{a.day:02d}_match{match_n:02d}_recording.mp4"
    scr, scr_t0, scr_log = start_scrcpy(scrcpy, a.serial, prov, raw_dir, match_n)
    battle_start, our_team, pending = None, None, None
    plays, play_lines, matches = [], [], []

    def finalize(n, res, c0, c1, b_end, incomplete=False):
        counts = {"total": len(plays), "hog": 0, "cannon": 0, "fb": 0}
        for p in plays:
            k = CARD_KEYS.get(p["card"])
            if k: counts[k] += 1
        # Normalise once at the source: a WIN is always stored as our-ours >=
        # theirs, so neither the raw filename nor the finished edit can ever
        # read "WIN 0-1" when 'us' took the crown.
        c0, c1 = normalize_crowns(res, c0, c1, our_team)
        hook = compute_auto_hook_sec(plays, battle_start or 0.0, b_end)
        final = raw_dir/f"day{a.day:02d}_match{n:02d}_{res}_{c0}-{c1}_raw.mp4"
        if prov.exists(): prov.replace(final)
        meta = {"day": a.day, "match": n, "result": res, "crowns": [c0, c1],
                "our_team": our_team,
                "battle_start_sec": battle_start, "battle_end_sec": b_end,
                "plays": plays, "play_counts": counts, "auto_hook_sec": hook,
                "video": final.name, "incomplete": incomplete}
        (raw_dir/f"day{a.day:02d}_match{n:02d}_meta.json").write_text(json.dumps(meta, indent=2))
        matches.append({"n": n, "result_display": "INCOMPLETE" if incomplete else res,
                        "crowns": f"{c0}-{c1}", "plays": counts["total"],
                        "duration_sec": max(0.0, b_end - (battle_start or 0.0)),
                        "auto_hook_sec": hook, "raw_name": final.name})
        print(f"[auto_session] match {n} saved raw: {final.name} (hook @ {fmt_mmss(hook)})", flush=True)
        return final

    interrupted = False
    try:
        for line in live.stdout:
            print(line, end="", flush=True)
            now = time.monotonic()
            if BATTLE_RE.search(line) and battle_start is None:
                battle_start = now - scr_t0
                plays, play_lines = [], []
                print(f"[auto_session] battle start at {battle_start:.1f}s (match {match_n})", flush=True)
            m = PLAY_RE.search(line)
            if m:
                team = int(m.group(2))
                if our_team is None: our_team = team  # team0 in normal seat detection
                if team == our_team:
                    plays.append({"video_sec": round(now - scr_t0, 3), "card": m.group(3),
                                  "tile": [float(m.group(5)), float(m.group(6))],
                                  "tick": int(m.group(1)), "team": team})
                    play_lines.append(line.strip())
            o = OVER_RE.search(line)
            if o:
                pending = (result_of(o.group(1)), int(o.group(2)), int(o.group(3)), now - scr_t0)
                print("[auto_session] battle over: waiting 3.0s for crown screen...", flush=True)
                time.sleep(3.0)
                stop_scrcpy(scr); scr_log.close()
                res, c0, c1, b_end = pending; pending = None
                finalize(match_n, res, c0, c1, b_end)
                if a.auto_edit:
                    ed = spawn_editor(a.day, match_n, raw_dir, out_dir)
                    print(f"[auto_session] editor pid {ed.pid} (nice 10)", flush=True)
                match_n += 1
                prov = raw_dir/f"day{a.day:02d}_match{match_n:02d}_recording.mp4"
                scr, scr_t0, scr_log = start_scrcpy(scrcpy, a.serial, prov, raw_dir, match_n)
                battle_start, our_team = None, None
    except KeyboardInterrupt:
        interrupted = True
        print("\n[auto_session] Ctrl+C: finalizing recording cleanly...", flush=True)
    finally:
        try:
            stop_scrcpy(scr); scr_log.close()
        except Exception:
            pass
        if battle_start is not None:
            if pending:
                res, c0, c1, b_end = pending
                finalize(match_n, res, c0, c1, b_end)
            else:
                finalize(match_n, "DRAW", 0, 0, time.monotonic() - scr_t0, incomplete=True)
            if a.auto_edit and not interrupted:
                spawn_editor(a.day, match_n, raw_dir, out_dir)
        elif prov.exists():
            prov.unlink()  # menu-only recording between matches
        if live.poll() is None:
            live.send_signal(signal.SIGINT)
            try: live.wait(timeout=5)
            except subprocess.TimeoutExpired:
                live.terminate()
                try: live.wait(timeout=5)
                except subprocess.TimeoutExpired: live.kill(); live.wait(timeout=5)
    print_audit(matches, a.day)
    rc = live.poll()
    return rc if isinstance(rc, int) else 0


if __name__ == "__main__":
    sys.exit(main())
