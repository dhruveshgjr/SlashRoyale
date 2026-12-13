#!/usr/bin/env python3
"""Auto-edit engine (single-match, on demand): raw MP4 + meta JSON ->
ready-to-post 1080x1920 MP4 with a 2.8s Action-First Cold-Open Hook.

Modes:
  .venv/bin/python hog26/recording/auto_editor.py --day 1 --match 3
  .venv/bin/python hog26/recording/auto_editor.py RAW.mp4 --meta META.json
Overrides: --hook-at <sec|MM:SS>, --hook-dur (2.8), --hook-text, --no-hook, --notes.
Metadata schema (written by auto_session.py):
  {"day":1,"match":3,"result":"WIN","crowns":[2,1],"battle_start_sec":..,
   "battle_end_sec":..,"auto_hook_sec":..,
   "plays":[{"video_sec":..,"card":"HogRider","tile":[14.0,23.5]}], ...}

Edit layout (safe zones only, arena always unobstructed):
  Segment 0  hook      1.0x  cold-open, top-band question card
  Segment 1  rewind    0.65s dark "Earlier in the match..." card
  Segment 3  body      <=2.8x sped battle; header band y=150..275 + bottom
                       commentary band y=1470..1555.  NO result text here.
                       Long battles (>118s) use a 2-act highlight cut instead
                       of an unsafe speed ramp.
  Segment 4  payoff    1.0x  final 2.5s; header stays, "Result: WIN 1-0..."
                       appears only after the winning tower drops.
Isolated in hog26/recording/; never touches ADB or bot/training code.
"""
from __future__ import annotations
import argparse, json, shutil, subprocess, sys, tempfile
from pathlib import Path

W, H, FPS = 1080, 1920, 60
OUT_DEFAULT = Path.home() / "Desktop/ClashRoyaleSeries"          # finished edits
RAW_DEFAULT = OUT_DEFAULT  # recordings + full data live directly in ClashRoyaleSeries/
PROJECT_ROOT = Path(__file__).resolve().parents[2]
HASHTAGS = "#clashroyale #hog26 #ai #deeplearning #coding"
PAYOFF_END_PAD = 2.5
MAX_SPEED = 2.8            # hard cap: never blur the body or distort atempo
GAME_H = 1480              # framed gameplay height; top/bottom bands stay tower-free
REWIND_DUR = 0.65          # readable "Earlier in the match..." card
TRANS_DUR = 0.45           # dark "Jumping to Overtime..." card (highlight mode)
HIGHLIGHT_THRESHOLD = 118.0  # body_dur beyond this cannot fit ~42s at 2.8x
ACT1_LEN = 32.0
ACT2_LEN = 80.0


def find_bin(name):
    p = shutil.which(name)
    if p: return p
    for cand in (Path.home()/".local/bin"/name, Path("/opt/homebrew/bin")/name):
        if cand.exists(): return str(cand)
    return None


def probe(path):
    """Return (duration_seconds, stream_types, video_fps).

    auto_session records at 30 fps; older sessions were 60 fps. Report the
    source rate so run_editor can normalise everything to one target rate.
    """
    ff = find_bin("ffprobe") or "ffprobe"
    out = subprocess.run([ff,"-v","error","-show_format","-show_streams","-of","json",str(path)],
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {out.stderr.strip()[:400]}")
    d = json.loads(out.stdout)
    fps = 60.0
    for s in d.get("streams", []):
        if s.get("codec_type") != "video":
            continue
        rate = s.get("avg_frame_rate") or s.get("r_frame_rate") or ""
        try:
            num, den = rate.split("/", 1)
            v = float(num) / float(den)
            if 0 < v < 1000:
                fps = v
        except (ValueError, ZeroDivisionError):
            pass
        break
    return (float(d.get("format",{}).get("duration") or 0),
            {s.get("codec_type") for s in d.get("streams",[])}, fps)


def compute_speed(body_dur, fixed_dur):
    """Body speed so TOTAL lands 48-55s, clamped to [1.0, MAX_SPEED].

    2.8x is a hard ceiling: a 4-5 minute overtime is handled by the 2-act
    highlight path in run_editor, never by ramping up to 6x.
    """
    if body_dur <= 0 or body_dur + fixed_dur <= 55.0:
        return 1.0
    target_body = max(1.0, 51.5 - fixed_dur)
    s = body_dur / target_body
    return max(1.0, min(MAX_SPEED, s))


def needs_highlight(body_dur):
    """True when the battle cannot fit ~42s of output at the 2.8x cap."""
    return body_dur > HIGHLIGHT_THRESHOLD


def atempo_chain(speed):
    if speed <= 1.0: return "atempo=1.0"
    parts, rem = [], speed
    while rem > 2.0:
        parts.append(2.0); rem /= 2.0
    parts.append(rem)
    return ",".join(f"atempo={p:.6f}" for p in parts)


def get_result(meta):
    r = str(meta.get("result") or "").upper()
    if r in ("WIN","LOSS","DRAW"): return r
    return {"us":"WIN","them":"LOSS","nobody":"DRAW"}.get(str(meta.get("winner") or ""), "DRAW")


def normalize_crowns(result, c0, c1, our_team=None):
    """Always return (our_crowns, opp_crowns).

    play_live/auto_session report crowns in slot order (e.g. [0, 1] when
    'us' won, because our bot sat in team 1). Sorting by the match side --
    and asserting WIN means ours >= theirs -- makes 'WIN 0-1' impossible.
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


def get_crowns(meta):
    c = meta.get("crowns") or [0, 0]
    try: c0, c1 = int(c[0]), int(c[1])
    except Exception: c0, c1 = 0, 0
    return normalize_crowns(get_result(meta), c0, c1, meta.get("our_team"))


def compute_auto_hook_sec(plays, battle_start, battle_end):
    """Cold-open hook: strongly weight the final 45s (2x/3x elixir chaos).

    Default to battle_end-5.0 -- right before the final tower drop, so the
    clip teases the climax without spoiling the crown. Only a genuinely
    denser late-game 3s burst overrides the default.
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


def get_plays(meta):
    """Accepts new list-of-plays meta or legacy counts dict."""
    p = meta.get("plays")
    if isinstance(p, list):
        out = {"total": len(p), "hog": 0, "cannon": 0, "fb": 0}
        for e in p:
            c = (e or {}).get("card", "")
            if c == "HogRider": out["hog"] += 1
            elif c == "Cannon": out["cannon"] += 1
            elif c == "Fireball": out["fb"] += 1
        return out
    if isinstance(p, dict):
        return {"total": int(p.get("total",0)), "hog": int(p.get("hog",p.get("HogRider",0))),
                "cannon": int(p.get("cannon",p.get("Cannon",0))),
                "fb": int(p.get("fb",p.get("Fireball",0)))}
    pc = meta.get("play_counts") or {}
    return {"total": int(pc.get("total",0)), "hog": int(pc.get("hog",0)),
            "cannon": int(pc.get("cannon",0)), "fb": int(pc.get("fb",0))}


def build_commentary(meta):
    """Segment 3 (body) only: live action, never the result."""
    if meta.get("notes"):
        return [(0.0, 1.0, str(meta["notes"]).strip())]
    if isinstance(meta.get("commentary"), list) and meta["commentary"]:
        return [(float(a), float(b), str(t)) for a, b, t in meta["commentary"]]
    pl = get_plays(meta)
    return [
        (0.00, 0.30, "Zero scripts. Pure 17.4M neural net playing live."),
        (0.30, 0.65, f"Locked in: {pl['hog']} Hogs, {pl['cannon']} Cannons, {pl['fb']} Fireballs played."),
        (0.65, 1.00, f"{pl['total']} live plays executed by the neural net."),
    ]


def latest_training():
    base = PROJECT_ROOT/"artifacts"
    for pat in ("phase2_overnight/history.json","Everlight_phase2_overnight/history.json","phase2_smoke*.json"):
        files = sorted(base.glob(pat), key=lambda p: p.stat().st_mtime) if base.exists() else []
        if files:
            try:
                d = json.loads(files[-1].read_text())
                rows = d.get("history", []) if isinstance(d, dict) else d
                if rows:
                    r = rows[-1]
                    return (r.get("update"), r.get("step_gate_kl", r.get("gate_kl")),
                            r.get("step_cand_kl", r.get("cand_kl")), r.get("fb_per_game"),
                            r.get("cannon_per_game"), r.get("hog_per_game"))
            except Exception:
                pass
    return (None,) * 6


def parse_ts(s):
    """'90' | '1.5' | 'MM:SS' | 'HH:MM:SS' -> seconds (float)."""
    s = str(s).strip()
    if ":" not in s:
        return float(s)
    parts = [float(x) for x in s.split(":")]
    if len(parts) == 2: return parts[0]*60 + parts[1]
    if len(parts) == 3: return parts[0]*3600 + parts[1]*60 + parts[2]
    raise ValueError(f"bad timestamp: {s!r}")


def _font(size, bold=True):
    from PIL import ImageFont
    names = ["Arial Bold.ttf","Arial.ttf"] if bold else ["Arial.ttf","Helvetica.ttf"]
    for n in names:
        for pre in ("/System/Library/Fonts/Supplemental/", "/System/Library/Fonts/"):
            try: return ImageFont.truetype(pre+n, size)
            except Exception: continue
    try: return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
    except Exception: return ImageFont.load_default()


def _wrap(draw, text, font, max_w):
    lines, cur = [], ""
    for w in text.split():
        t = f"{cur} {w}".strip()
        if draw.textlength(t, font=font) <= max_w or not cur: cur = t
        else: lines.append(cur); cur = w
    if cur: lines.append(cur)
    return lines


def _fit_font(draw, text, max_w, sizes, bold=True):
    """Largest size from `sizes` that wraps into at most 2 short lines."""
    chosen = None
    for sz in sizes:
        f = _font(sz, bold)
        lines = _wrap(draw, text, f, max_w)
        if len(lines) <= 2:
            chosen = (f, lines)
            break
    if chosen is None:
        f = _font(sizes[-1], bold)
        chosen = (f, _wrap(draw, text, f, max_w)[:2])
    return chosen


def render_header_png(text, path):
    """Persistent header: crisp title + compact pill in band y=150..275.

    The gameplay is framed to GAME_H=1480 (y=220..1700), so this band sits on
    the dark backdrop above the opponent's King Tower -- fully unobstructed.
    """
    from PIL import Image, ImageDraw
    im = Image.new("RGBA", (W, H), (0,0,0,0)); d = ImageDraw.Draw(im)
    f = _font(36, True)
    for sz in (48,46,44,42,40,38,36):
        cand = _font(sz, True)
        if d.textlength(text, font=cand) <= W-120:
            f = cand; break
    tw = d.textlength(text, font=f)
    x = (W-tw)/2
    d.text((x+2, 152), text, font=f, fill=(0,0,0,190))
    d.text((x, 150), text, font=f, fill=(255,255,255,255))
    pill = "17.4M LSTM  \u2022  2.6 Hog Cycle"
    pf = _font(28, False); pw = d.textlength(pill, font=pf)
    py = 214
    d.rounded_rectangle([(W-pw)/2-24, py, (W+pw)/2+24, py+44], 22,
                        fill=(6,9,14,175), outline=(255,255,255,60), width=1)
    d.text(((W-pw)/2, py+8), pill, font=pf, fill=(255,230,120,255))
    im.save(path)
    return path


def render_text_png(text, path, mode, day=1):
    """mode: 'hook' (top band), 'rewind' (centered on dark card),
    'commentary' (bottom band, body) or 'payoff' (bottom band, result)."""
    from PIL import Image, ImageDraw
    im = Image.new("RGBA", (W, H), (0,0,0,0)); d = ImageDraw.Draw(im)
    if mode == "rewind":
        f = _font(54, True)
        for ln in _wrap(d, text, f, W-180):
            w = d.textlength(ln, font=f)
            d.text(((W-w)/2, H//2-30), ln, font=f, fill=(255,255,255,255))
    else:
        top_band = mode == "hook"
        max_w = W-280                      # 140px margins on both sides
        sizes = (46,44,42,40,38) if top_band else (46,44,42)
        f, lines = _fit_font(d, text, max_w, sizes, True)
        lh = f.size + 8
        box_h = lh*len(lines) + 16
        y0 = (150 if top_band else 1470) + max(0, ((275 if top_band else 1555)
                                                   - (150 if top_band else 1470) - box_h)//2)
        texts_w = max(d.textlength(ln, font=f) for ln in lines)
        tx = (W-texts_w)/2 if top_band else 140.0
        # subtle frameless dark pill: no white debug border, soft dark shadow
        d.rounded_rectangle([tx-16, y0-6, tx+texts_w+16, y0+box_h+6], 20, fill=(6,9,14,150))
        for ln in lines:
            d.text((tx, y0), ln, font=f, fill=(255,255,255,255),
                   stroke_width=2, stroke_fill=(0,0,0,255))
            y0 += lh
    im.save(path)
    return path


def render_overlays(meta, out_dir):
    """Persistent header + timed bottom commentary (both safe zones)."""
    from PIL import Image  # noqa: F401  (Pillow is required by the render helpers)
    header = render_header_png(
        f"Day {int(meta.get('day', 1))} of training an AI to beat Ultimate Champions",
        Path(out_dir)/"_overlay_header.png")
    segs = []
    for i, (a, b, text) in enumerate(build_commentary(meta)):
        p = Path(out_dir)/f"_overlay_seg{i}.png"
        render_text_png(text, p, "commentary")
        segs.append((a, b, p))
    return header, segs


def make_post_kit(meta):
    day = int(meta.get("day", 1)); pl = get_plays(meta)
    c0, c1 = get_crowns(meta); res = get_result(meta)
    upd, gk, ck, fb, cn, hg = latest_training()
    tweet = (f"Day {day} of training an AI to beat Ultimate Champions.\n\n"
             f"{res} {c0}-{c1} \u2014 {pl['total']} live plays by a 17.4M LSTM (2.6 Hog Cycle). "
             f"Zero scripts, pure 17.4M neural net playing live.\n\n{HASHTAGS}")
    assert len(tweet) < 260, f"X post too long: {len(tweet)} chars"
    reply = (f"Proof: live 32 ms inference on my M6 Mac mini, private RL sandbox. "
             f"Training update {upd} \u2014 Gate KL {gk}, Cand KL {ck}, "
             f"{fb} Fireballs / {cn} Cannons / {hg} Hogs per game.")
    caption = (f"Day {day}: my AI just played live \u2014 {res} {c0}-{c1}. "
               f"{pl['total']} neural-net plays, zero scripts.\n"
               f"No macros, no scripts \u2014 just a 17.4M LSTM playing live.\n"
               f"{HASHTAGS}\n\n"
               f"Pinned comment: What deck hard-counters 2.6 Hog? "
               f"Top comment gets added to Day {day+1} training.")
    return (f"=== X (Twitter) POST ({len(tweet)} chars) ===\n{tweet}\n\n"
            f"=== X REPLY #1 (pair with proof card) ===\n{reply}\n\n"
            f"=== INSTAGRAM REELS CAPTION ===\n{caption}\n")


def make_proof_card(meta, path):
    from PIL import Image, ImageDraw
    day = int(meta.get("day", 1)); pl = get_plays(meta)
    c0, c1 = get_crowns(meta); res = get_result(meta)
    upd, gk, ck, fb, cn, hg = latest_training()
    im = Image.new("RGB", (1200, 760), (12, 12, 18)); d = ImageDraw.Draw(im)
    d.rounded_rectangle([24,24,1176,736], 24, outline=(70,70,110), width=3)
    d.text((60,56), f"DAY {day}  \u00b7  MATCH {res} {c0}-{c1}", font=_font(52,True), fill=(255,255,255))
    d.text((60,128), "17.4M LSTM  \u2022  2.6 Hog Cycle  \u2022  Live Neural Net", font=_font(32,False), fill=(255,210,80))
    rows = [("Total live plays", pl["total"]), ("Hog Rider plays", pl["hog"]),
            ("Cannon plays", pl["cannon"]), ("Fireball plays", pl["fb"]),
            ("PPO update", upd if upd is not None else "\u2014"),
            ("Gate KL (step)", "\u2014" if gk is None else f"{float(gk):.6f}"),
            ("Cand KL (step)", "\u2014" if ck is None else f"{float(ck):.6f}"),
            ("Fireball / game", "\u2014" if fb is None else f"{float(fb):.1f}"),
            ("Cannon / game", "\u2014" if cn is None else f"{float(cn):.1f}"),
            ("Hog / game", "\u2014" if hg is None else f"{float(hg):.1f}")]
    y = 210
    for label, val in rows:
        d.text((60,y), label, font=_font(36,False), fill=(190,195,220))
        fv = _font(36,True)
        d.text((1140-d.textlength(str(val), font=fv), y), str(val), font=fv, fill=(255,255,255))
        y += 52
    im.save(path)
    return path


def resolve_day_match(day, match, raw_dir=RAW_DEFAULT):
    """Auto-load raw MP4 + meta for --day/--match from the ClashRoyaleSeries folder."""
    raw_dir = Path(raw_dir)
    search = list(dict.fromkeys([raw_dir, raw_dir/"raw", OUT_DEFAULT, OUT_DEFAULT/"raw"]))
    meta_path = next((d/f"day{day:02d}_match{match:02d}_meta.json" for d in search
                      if (d/f"day{day:02d}_match{match:02d}_meta.json").exists()), None)
    if meta_path is None:
        raise FileNotFoundError(f"meta not found for day{day} match{match} in {search}")
    meta = json.loads(meta_path.read_text())
    cand = meta.get("video") or meta.get("raw_file") or ""
    raw = (meta_path.parent/cand) if cand else None
    if raw is None or not raw.exists():
        hits = [h for d in search for h in sorted(d.glob(f"day{day:02d}_match{match:02d}_*_raw.mp4"))]
        if not hits: raise FileNotFoundError(f"raw mp4 not found for day{day} match{match} in {search}")
        raw = hits[0]
    return raw, meta, meta_path


def _run(cmd, label):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{label} failed:\n{r.stderr[-2000:]}")
    return r


def frame_chain(tag):
    """Fit the gameplay into GAME_H centered on a dark, subtly blurred backdrop.

    Result: the opponent's King/Princess towers and our own towers all sit in
    the clear middle; the y=150..275 header band and y=1470..1555 commentary
    band never cover a single HP bar.
    """
    return [
        f"[{tag}_raw]split=2[{tag}_bg][{tag}_fg]",
        (f"[{tag}_bg]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,"
         f"boxblur=12:2,scale={W}:{H},eq=brightness=-0.22:saturation=0.55,"
         f"format=yuv420p[{tag}_bg2]"),
        f"[{tag}_fg]scale=-2:{GAME_H}:flags=lanczos[{tag}_fg2]",
        (f"[{tag}_bg2][{tag}_fg2]overlay=(W-w)/2:(H-h)/2:format=auto,"
         f"setsar=1,format=yuv420p[{tag}_f]"),
    ]


def run_editor(raw, meta, out_dir=OUT_DEFAULT, notes=None, hook_at=None,
               hook_dur=2.8, hook_text="How did an AI actually pull this off?",
               no_hook=False):
    raw, out_dir = Path(raw), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if notes: meta = {**meta, "notes": notes}
    day = int(meta.get("day", 1))
    n = int(meta.get("match", meta.get("match_n", meta.get("n", 1))))
    c0, c1 = get_crowns(meta)                     # normalised (ours, theirs)
    res = get_result(meta)
    stem = f"day{day:02d}_match{n:02d}"
    dur, kinds, src_fps = probe(raw)
    # One target rate for the whole edit. PNG/color inputs and the final
    # output all use this value, with setsar=1 and a final aresample=async=1
    # so 30 fps sources never drift audio against video.
    fps = 60 if src_fps >= 45 else 30
    has_audio = "audio" in kinds
    battle_start = float(meta.get("battle_start_sec", 0.5))
    battle_end = float(meta.get("battle_end_sec", dur))
    bs = max(0.0, battle_start - 0.5)
    body_end = battle_end - 3.0
    if body_end <= bs: bs, body_end = 0.0, max(0.1, dur - 5.5)
    pay_start = max(bs, battle_end - 3.0)
    pay_end = min(dur, battle_end + PAYOFF_END_PAD)
    if pay_end <= pay_start: pay_start, pay_end = max(bs, dur-5.5), dur
    pay_dur = pay_end - pay_start
    # Result overlay only for the final 2.5s (= battle_end onward).
    result_at = max(0.0, pay_dur - 2.5)

    use_hook = not no_hook
    hk0 = hk1 = 0.0
    if use_hook:
        hk0 = float(hook_at) if hook_at is not None else compute_auto_hook_sec(
            meta.get("plays"), battle_start, battle_end)
        hk0 = max(0.0, min(hk0, max(0.0, dur - hook_dur)))
        hk1 = min(dur, hk0 + hook_dur)

    body_raw = body_end - bs
    if needs_highlight(body_raw):
        act1_start, act1_end, act1_speed = bs, min(bs+ACT1_LEN, body_end), 2.5
        act2_end = min(battle_end - 3.5, dur)
        act2_start = max(act1_end, act2_end - ACT2_LEN)
        act2_speed = 2.7
        acts = [(act1_start, act1_end, act1_speed), (act2_start, act2_end, act2_speed)]
        highlight = act2_end > act2_start + 5.0
    else:
        fixed = pay_dur + ((hk1-hk0) + REWIND_DUR if use_hook else 0.0)
        acts = [(bs, body_end, compute_speed(body_raw, fixed))]
        highlight = False
    if not acts or acts[-1][1] <= acts[-1][0]:
        acts = [(bs, max(bs+0.1, body_end), 1.0)]; highlight = False
    body_out = sum((b-a)/s for a, b, s in acts) + (TRANS_DUR if highlight else 0.0)
    fixed = pay_dur + ((hk1-hk0) + REWIND_DUR if use_hook else 0.0)
    pred = fixed + body_out
    speed = acts[0][2]
    ffmpeg = find_bin("ffmpeg") or "ffmpeg"

    comm = build_commentary(meta)
    payoff_text = f"Result: {res} {c0}-{c1}. Overnight training next for Day {day+1}."

    with tempfile.TemporaryDirectory(prefix="auto_editor_") as td:
        td = Path(td)
        header, segs = render_overlays(meta, td)
        payoff_png = render_text_png(payoff_text, td/"_overlay_payoff.png", "payoff")
        hook_png = render_text_png(hook_text, td/"_overlay_hook.png", "hook") if use_hook else None
        rewind_png = render_text_png("Earlier in the match...", td/"_overlay_rewind.png", "rewind") if use_hook else None
        trans_png = render_text_png("Jumping to Overtime...", td/"_overlay_trans.png", "rewind") if highlight else None
        # Input order: 0 raw, then PNG loops, then color cards, then silence.
        pngs = ([hook_png, rewind_png] if use_hook else []) + ([trans_png] if highlight else [])
        pngs += [header] + [p for _,_,p in segs] + [payoff_png]
        idx = {id(p): 1+i for i,p in enumerate(pngs)}
        rewind_color_idx = 1 + len(pngs)
        trans_color_idx = rewind_color_idx + 1
        sil_idx = trans_color_idx + 1
        a_src = 0 if has_audio else sil_idx
        cmd0 = [ffmpeg, "-y", "-i", str(raw)]
        for p in pngs: cmd0 += ["-loop","1","-framerate",str(fps),"-i",str(p)]
        cmd0 += ["-f","lavfi","-i",f"color=c=0x0B0E14:s={W}x{H}:d={REWIND_DUR}:r={fps}"]
        cmd0 += ["-f","lavfi","-i",f"color=c=0x0B0E14:s={W}x{H}:d={TRANS_DUR}:r={fps}"]
        cmd0 += ["-f","lavfi","-t",f"{dur+5:.1f}","-i","anullsrc=channel_layout=stereo:sample_rate=48000"]
        fg, vseg, aseg = [], [], []

        # Segment 0: hook (1.0x, full volume).
        if use_hook:
            fg.append(f"[0:v]trim=start={hk0:.3f}:end={hk1:.3f},setpts=PTS-STARTPTS[hk_raw]")
            fg += frame_chain("hk")
            fg.append(f"[hk_f][{idx[id(hook_png)]}:v]overlay=0:0:format=auto:shortest=1[vseg1]")
            fg.append(f"[{a_src}:a]atrim=start={hk0:.3f}:end={hk1:.3f},asetpts=PTS-STARTPTS,volume=1.0[aseg1]")
            # Segment 1: readable rewind card, silent.
            fg.append(f"[{rewind_color_idx}:v]setsar=1,format=yuv420p[vr0]")
            fg.append(f"[vr0][{idx[id(rewind_png)]}:v]overlay=0:0:format=auto:shortest=1[vseg2]")
            fg.append(f"[{sil_idx}:a]atrim=end={REWIND_DUR},asetpts=PTS-STARTPTS[aseg2]")
            vseg += ["vseg1","vseg2"]; aseg += ["aseg1","aseg2"]

        # Persistent header is reused across every body act and the payoff.
        n_hdr = len(acts) + 1
        hdr_labels = [f"hdr{i}" for i in range(n_hdr)]
        if n_hdr == 1:
            fg.append(f"[{idx[id(header)]}:v]null[hdr0]")
        else:
            fg.append(f"[{idx[id(header)]}:v]split={n_hdr}{''.join(f'[{h}]' for h in hdr_labels)}")

        # Segment 3: sped body. Header stays; commentary covers live action only.
        bv, ba = [], []
        act1_out = (acts[0][1]-acts[0][0])/acts[0][2]
        trans_start, trans_end = act1_out, act1_out + TRANS_DUR
        for ai,(s0,s1,sp) in enumerate(acts):
            tag = f"a{ai}"
            fg.append(f"[0:v]trim=start={s0:.3f}:end={s1:.3f},setpts=(PTS-STARTPTS)/{sp:.6f}[{tag}_raw]")
            fg += frame_chain(tag)
            fg.append(f"[{tag}_f][{hdr_labels[ai]}]overlay=0:0:format=auto:shortest=1[{tag}_h]")
            vn, an = f"vseg_b{ai}", f"aseg_b{ai}"
            fg.append(f"[{tag}_h]null[{vn}]")
            fg.append(f"[{a_src}:a]atrim=start={s0:.3f}:end={s1:.3f},asetpts=PTS-STARTPTS,"
                      f"{atempo_chain(sp)},volume=0.70[{an}]")
            bv.append(vn); ba.append(an)
            # Act 1 -> Act 2: quick dark card, never a speed ramp past 2.8x.
            if highlight and ai == 0:
                tn, tan = "vseg_bt", "aseg_bt"
                fg.append(f"[{trans_color_idx}:v]setsar=1,format=yuv420p[vtr0]")
                fg.append(f"[vtr0][{idx[id(trans_png)]}:v]overlay=0:0:format=auto:shortest=1[{tn}]")
                fg.append(f"[{sil_idx}:a]atrim=end={TRANS_DUR},asetpts=PTS-STARTPTS[{tan}]")
                bv.append(tn); ba.append(tan)
        fg.append(f"{''.join(f'[{v}][{a}]' for v,a in zip(bv,ba))}concat=n={len(bv)}:v=1:a=1[vbody][abody]")
        prev = "vbody"
        for si,(a,b,p) in enumerate(segs):
            ta, tb = a*body_out, b*body_out
            if highlight:
                ranges = [(ta, min(tb, trans_start)), (max(ta, trans_end), tb)]
                expr = "+".join(f"between(t,{x:.3f},{y:.3f})" for x,y in ranges if y > x)
                expr = expr or "lt(t,-1)"   # never show commentary on the dark card
            else:
                expr = f"between(t,{ta:.3f},{tb:.3f})"
            fg.append(f"[{prev}][{idx[id(p)]}:v]overlay=0:0:format=auto:shortest=1:"
                      f"enable='{expr}'[vc{si}]")
            prev = f"vc{si}"
        fg.append(f"[{prev}]null[vseg_body]")

        # Segment 4: payoff. Header persists; result only after the tower drops.
        fg.append(f"[0:v]trim=start={pay_start:.3f}:end={pay_end:.3f},setpts=PTS-STARTPTS[pay_raw]")
        fg += frame_chain("pay")
        fg.append(f"[pay_f][{hdr_labels[-1]}]overlay=0:0:format=auto:shortest=1[pay_h]")
        fg.append(f"[pay_h][{idx[id(payoff_png)]}:v]overlay=0:0:format=auto:shortest=1:"
                  f"enable='gte(t,{result_at:.3f})'[vseg_pay]")
        fg.append(f"[{a_src}:a]atrim=start={pay_start:.3f}:end={pay_end:.3f},"
                  f"asetpts=PTS-STARTPTS,volume=1.0[aseg_pay]")

        all_v = vseg + ["vseg_body","vseg_pay"]
        all_a = aseg + ["abody","aseg_pay"]
        pairs = "".join(f"[{v}][{a}]" for v, a in zip(all_v, all_a))
        fg.append(f"{pairs}concat=n={len(all_v)}:v=1:a=1[vcat][acat]")
        fg.append(f"[vcat]fps={fps},setsar=1,format=yuv420p[vout]")
        fg.append("[acat]aresample=async=1:first_pts=0[aout]")
        out_mp4 = out_dir/f"{stem}_{res}_{c0}-{c1}.mp4"
        base = cmd0 + ["-filter_complex",";".join(fg),"-map","[vout]","-map","[aout]"]
        tail = ["-c:a","aac","-b:a","128k","-movflags","+faststart","-shortest",str(out_mp4)]
        try:
            _run(base+["-c:v","h264_videotoolbox","-q:v","65"]+tail, "videotoolbox encode")
        except RuntimeError:
            _run(base+["-c:v","libx264","-preset","fast","-crf","20"]+tail, "libx264 encode")
    kit = out_dir/f"{stem}_post_kit.txt"; kit.write_text(make_post_kit(meta))
    proof = make_proof_card(meta, out_dir/f"{stem}_proof_card.png")
    return {"mp4": str(out_mp4), "post_kit": str(kit), "proof_card": str(proof),
            "speed": speed, "highlight": highlight, "acts": acts,
            "duration": pred, "trim": [bs, body_end],
            "hook": [hk0, hk1] if use_hook else None, "payoff": [pay_start, pay_end]}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Edit one raw match (cold-open hook, on demand)")
    ap.add_argument("raw", nargs="?", help="raw match MP4 (or use --day/--match)")
    ap.add_argument("--meta", default=None, help="match metadata JSON")
    ap.add_argument("--day", type=int, default=None)
    ap.add_argument("--match", type=int, default=None)
    ap.add_argument("--raw-dir", default=str(RAW_DEFAULT))
    ap.add_argument("--hook-at", default=None, help="seconds or MM:SS, overrides auto_hook_sec")
    ap.add_argument("--hook-dur", type=float, default=2.8)
    ap.add_argument("--hook-text", default="How did an AI actually pull this off?")
    ap.add_argument("--no-hook", action="store_true", help="skip cold-open hook + rewind")
    ap.add_argument("--notes", default=None, help="override timed bottom commentary")
    ap.add_argument("--out-dir", default=str(OUT_DEFAULT))
    a = ap.parse_args(argv)
    if a.day is not None and a.match is not None:
        raw, meta, _mp = resolve_day_match(a.day, a.match, a.raw_dir)
    elif a.raw and a.meta:
        raw, meta = Path(a.raw), json.loads(Path(a.meta).read_text())
    else:
        ap.error("give RAW + --meta, or --day + --match")
    hook_at = parse_ts(a.hook_at) if a.hook_at else None
    res = run_editor(raw, meta, a.out_dir, notes=a.notes, hook_at=hook_at,
                     hook_dur=a.hook_dur, hook_text=a.hook_text, no_hook=a.no_hook)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
