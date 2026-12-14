#!/usr/bin/env python3
"""Standalone video editor: drop any raw .mp4/.mov into the Desktop series
folder, run one command, get a ready-to-post 1080x1920 edit. No metadata,
no recording/mirroring automation, no ADB -- just ffmpeg + Pillow.

Usage:
  .venv/bin/python hog26/edit_video.py --day 1
      # auto-picks the newest non-edited .mp4/.mov inside SERIES_DIR
  .venv/bin/python hog26/edit_video.py --day 1 --input /path/to/video.mp4 \
      [--result "WIN 1-0"] [--beats "l1|l2|l3"] [--music track.mp3] \
      [--start 0:05] [--end 4:40] [--hook-at 4:35] [--no-hook]

SERIES_DIR detection (~/Desktop, case-insensitive): SlashRoyaleSeries if it
exists, else ClashRoyaleSeries; if both exist, the one holding the newest
video. --series-dir overrides.

Edit layout (all timings derived from ffprobe duration D / --start / --end):
  Hook    2.2s 1.0x  [end-4.5, end-2.3] cold-open, centred hook text (y=480).
  Rewind  0.55s      silent #000000 "Earlier in the match..." card.
  Body    2.3-2.6x   max(start, end-80) -> end-3.0, single continuous climax
                     run; story beats every ~6s in the lower grass gap
                     (y=1498, <=680px wide, >=245px right margin for Reels UI)
                     with 0.15s fade-in/out; game SFX ducked volume=0.25,
                     lowpass=f=4200.
  Payoff  1.0x       [end-3.0, end] full-speed finish; result / next-day
                     text in the final 2.0s with 0.15s fade-in.
Framing: exact aspect ratio preserved (proportional 990x1760 inside 1080x1920
below TOP_OFFSET=160, zero stretching/distortion). Seamless feathered top dark
vignette (solid #000000 above y=160, cosine ease-out y=160..265px) carries the
persistent centred title (y=114, >=90px side margins, 0:00 -> end) cleanly
above opponent name, timer, and King Tower. Optional music bed from
assets/music/ (volume=0.22, 0.6s fade-out, amix duration=first).

Outputs (straight into SERIES_DIR):
  day{day:02d}_final.mp4     1080x1920 source-fps (30-60fps) libx264 CRF 15 + aac 192k +faststart, ~34-40s
  day{day:02d}_post_kit.txt  X post + Instagram Reels caption + 5 hashtags
"""
from __future__ import annotations
import argparse, json, re, shutil, subprocess, sys, tempfile
from collections import Counter
from pathlib import Path

W, H, FPS = 1080, 1920, 30
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MUSIC_DIR = PROJECT_ROOT / "assets" / "music"
MUSIC_EXTS = (".mp3", ".wav", ".m4a")
VIDEO_EXTS = (".mp4", ".mov")
HASHTAGS = "#clashroyale #hog26 #ai #deeplearning #coding"
TARGET_TOTAL = 36.5        # aim: tight 34-40s cut
MAX_SPEED = 2.6
CLIMAX_SPEED_MIN = 2.3     # long overtime bodies sit in the 2.3-2.6x band
HOOK_DUR = 2.2
HOOK_BACK = 4.5            # default hook: [end-4.5, end-2.3]
REWIND_DUR = 0.55
BODY_START_BACK = 80.0
BODY_END_BACK = 3.0
PAYOFF_LEN = 3.0
RESULT_TAIL = 2.0          # result text shows in the final 2.0s of payoff
BEZEL_TOP_FRAC = 0.0       # preserve exact raw aspect ratio without cropping
TOP_OFFSET = 160           # proportional 990x1760 (exact 9:16) game placement below feathered header
TITLE_Y = 114              # safely below phone status bars & above opponent name/timer/King Tower
TITLE_MAX_W = 900          # >= 90px margin on left & right (>= 85px Reels safe zone)
BEAT_Y = 1498              # lower grass/ladder gap between King Tower & card deck
BEAT_MAX_W = 680           # <= 720px max width so captions wrap cleanly to 2 lines
BEAT_CENTER_X = 495        # slightly left-biased (>= 245px right margin for Reels UI)
HOOK_TEXT_Y = 480
VIGNETTE_FEATHER = 105     # smooth cosine fade below TOP_OFFSET (y=160..265px) into tree canopy
FADE_DUR = 0.15            # smooth 0.15s fade-in / fade-out on bottom beat overlays
COLOR_WHITE = (255, 255, 255, 255)
COLOR_GOLD = (255, 209, 102, 255)     # #FFD166
COLOR_EMERALD = (74, 222, 128, 255)   # #4ADE80
COLOR_SUBTITLE = (232, 238, 248, 255)
COLOR_STROKE = (10, 12, 18, 245)
DEFAULT_SUBTITLE = "2.6 Hog Neural Net  \u2022  Live Ranked Match"
DEFAULT_HOOK_TEXT = "Watch what my AI does in 3x Elixir..."
DEFAULT_BEATS = [
    "Zero scripts \u2014 pure neural net playing live",
    "Opponent starts spamming Rocket cycle",
    "3x Elixir hits \u2014 every tile matters",
    "Enemy tower chipped down to 116 HP",
    "Rocket in the air... AI fires Fireball first",
]

_ACCENT_RE = re.compile(
    r"(\bWIN(?:\s+\d+-\d+)?(?:\s*\(\+\d+\))?"
    r"|\b\d+W[\-\u2013]\d+L\b"
    r"|\b\d+%"
    r"|\b(?:2x|3x)\s+Elixir\b"
    r"|\bLv\.\d+\b"
    r"|\b\d+\s*HP\b"
    r"|\b\d+-\d+\b"
    r"|\bDay\s+\d+:?"
    r"|\bZero\s+scripts\b"
    r"|\bFireball\b"
    r"|\bEvo\s+PEKKA\b"
    r"|\bElixir\s+Golem\b"
    r"|\bHog\s+Rider\b"
    r"|\bHog\b"
    r"|\bCannon\b"
    r"|\bIce\s+Golem\b"
    r"|\bRocket\b)"
)
_KEEP_TOGETHER_PHRASES = (
    "Elixir Golem", "Ice Golem", "Evo PEKKA", "Hog Rider",
    "3x Elixir", "2x Elixir", "Zero scripts", "WIN 1-0", "Day 3",
)


def find_bin(name):
    p = shutil.which(name)
    if p: return p
    for cand in (Path.home()/".local/bin"/name, Path("/opt/homebrew/bin")/name):
        if cand.exists(): return str(cand)
    return None


def detect_series_dir(desktop=None, override=None):
    """Desktop series folder, case-insensitive.

    Prefer SlashRoyaleSeries, else ClashRoyaleSeries; if both exist, the
    one whose newest video is freshest. Falls back to ClashRoyaleSeries.
    """
    if override:
        return Path(override).expanduser()
    desktop = Path(desktop) if desktop else Path.home() / "Desktop"
    found = {}
    if desktop.exists():
        for d in desktop.iterdir():
            if d.is_dir():
                found[d.name.lower()] = d
    slash = found.get("slashroyaleseries")
    clash = found.get("clashroyaleseries")
    if slash and clash:
        def newest_video_mtime(d):
            vids = [p.stat().st_mtime for p in d.iterdir()
                    if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
            return max(vids) if vids else 0.0
        return slash if newest_video_mtime(slash) >= newest_video_mtime(clash) else clash
    return slash or clash or desktop / "ClashRoyaleSeries"


def find_input(series_dir):
    """Newest non-edited .mp4/.mov directly inside SERIES_DIR.

    Ignores *_final.mp4 editor outputs.
    """
    series_dir = Path(series_dir)
    cands = [p for p in series_dir.iterdir()
             if p.is_file() and p.suffix.lower() in VIDEO_EXTS
             and not p.name.lower().endswith("_final.mp4")]
    if not cands:
        raise FileNotFoundError(
            f"no .mp4/.mov input found directly inside {series_dir}; "
            f"drop a raw video there or pass --input")
    return max(cands, key=lambda p: p.stat().st_mtime)


def probe(path):
    """Return (duration_sec, stream_types, width, height) via ffprobe."""
    ff = find_bin("ffprobe") or "ffprobe"
    out = subprocess.run([ff,"-v","error","-show_format","-show_streams","-of","json",str(path)],
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {out.stderr.strip()[:400]}")
    d = json.loads(out.stdout)
    w = h = 0
    for s in d.get("streams", []):
        if s.get("codec_type") == "video":
            w, h = int(s.get("width") or 0), int(s.get("height") or 0)
            break
    return (float(d.get("format",{}).get("duration") or 0),
            {s.get("codec_type") for s in d.get("streams",[])}, w, h)


def probe_fps(path):
    """Return source video FPS (clamped 30..60, default FPS=30)."""
    ff = find_bin("ffprobe") or "ffprobe"
    out = subprocess.run(
        [ff, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=avg_frame_rate,r_frame_rate", "-of", "json", str(path)],
        capture_output=True, text=True,
    )
    if out.returncode == 0:
        streams = json.loads(out.stdout).get("streams", [])
        if streams:
            for key in ("avg_frame_rate", "r_frame_rate"):
                rate = streams[0].get(key, "")
                if "/" in rate:
                    num, den = rate.split("/", 1)
                    if float(den) > 0 and float(num) > 0:
                        val = float(num) / float(den)
                        return max(30, min(60, int(round(val))))
    return FPS


def compute_speed(body_dur, fixed_dur):
    """Body speed so TOTAL lands ~36.5s, clamped [1.0, 2.6]; long overtime
    bodies stay in the crisp 2.3-2.6x band (never a blurry 6x ramp)."""
    if body_dur <= 0:
        return 1.0
    target_body = max(1.0, TARGET_TOTAL - fixed_dur)
    s = body_dur / target_body
    if s > CLIMAX_SPEED_MIN:
        return max(CLIMAX_SPEED_MIN, min(MAX_SPEED, s))
    return max(1.0, min(MAX_SPEED, s))


def atempo_chain(speed):
    if speed <= 1.0: return "atempo=1.0"
    parts, rem = [], speed
    while rem > 2.0:
        parts.append(2.0); rem /= 2.0
    parts.append(rem)
    return ",".join(f"atempo={p:.6f}" for p in parts)


def parse_ts(s):
    """'90' | '1.5' | 'MM:SS' | 'HH:MM:SS' -> seconds (float)."""
    s = str(s).strip()
    if ":" not in s:
        return float(s)
    parts = [float(x) for x in s.split(":")]
    if len(parts) == 2: return parts[0]*60 + parts[1]
    if len(parts) == 3: return parts[0]*3600 + parts[1]*60 + parts[2]
    raise ValueError(f"bad timestamp: {s!r}")


def parse_beats(text):
    """'line1|line2|line3' -> [line1, line2, line3] (blank lines dropped)."""
    if not text:
        return []
    if isinstance(text, (list, tuple)):
        return [str(x).strip() for x in text if str(x).strip()]
    return [x.strip() for x in str(text).split("|") if x.strip()]


def build_commentary(beats=None):
    """Body story beats as (start_frac, end_frac, text) over the body output:
    --beats lines split evenly (~every 5-6s), else sharp default beats."""
    lines = parse_beats(beats) if beats else list(DEFAULT_BEATS)
    n = len(lines)
    return [(i/n, (i+1)/n, t) for i, t in enumerate(lines)]


def payoff_text(result, day):
    """Never invent a score: result only if the user supplied one."""
    tail = f"Overnight training next for Day {int(day)+1}"
    return f"{result.strip()} \u2014 {tail}" if result and result.strip() else tail


def resolve_music(music=None, music_dir=None):
    """Explicit --music path/dir, else first audio file in assets/music/."""
    music_dir = Path(music_dir) if music_dir else MUSIC_DIR
    if music:
        p = Path(music).expanduser()
        if p.is_dir():
            hits = sorted(f for f in p.iterdir()
                          if f.is_file() and f.suffix.lower() in MUSIC_EXTS)
            return hits[0] if hits else None
        return p if p.exists() else None
    if music_dir.exists():
        hits = sorted(f for f in music_dir.iterdir()
                      if f.is_file() and f.suffix.lower() in MUSIC_EXTS)
        if hits:
            return hits[0]
    return None


def _font(size, bold=True, weight=None):
    """Load heavy geometric macOS display font (Avenir Next Heavy/Bold preferred)."""
    from PIL import ImageFont
    w = weight or ("heavy" if bold else "demi")
    avenir_idx = {"heavy": 8, "bold": 0, "demi": 2, "medium": 5, "regular": 7}.get(w, 8)
    avenir = Path("/System/Library/Fonts/Avenir Next.ttc")
    if avenir.exists():
        try:
            return ImageFont.truetype(str(avenir), size, index=avenir_idx)
        except Exception:
            pass
    fallbacks = (
        [
            ("/System/Library/Fonts/HelveticaNeue.ttc", 10),
            ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
            ("/System/Library/Fonts/SFNS.ttf", 0),
            ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 0),
        ]
        if w in ("heavy", "bold")
        else [
            ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
            ("/System/Library/Fonts/Supplemental/Arial.ttf", 0),
        ]
    )
    for fp, idx in fallbacks:
        try:
            return ImageFont.truetype(fp, size, index=idx)
        except Exception:
            continue
    try:
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
    except Exception:
        return ImageFont.load_default()


def _wrap_balanced(draw, text, font, max_w, prefer_two=False):
    """Wrap text into <=2 balanced lines within max_w without splitting key phrases."""
    words = text.split()
    total_w = draw.textlength(text, font=font)
    if len(words) <= 1 or (total_w <= max_w and (not prefer_two or len(words) <= 4)):
        return [text]
    best_split = None
    best_cost = float("inf")
    for i in range(1, len(words)):
        l1 = " ".join(words[:i])
        l2 = " ".join(words[i:])
        w1 = draw.textlength(l1, font=font)
        w2 = draw.textlength(l2, font=font)
        if w1 <= max_w and w2 <= max_w:
            cost = abs(w1 - w2)
            # Penalize splitting inside compound card/Elixir phrases or dangling symbols
            join_pair = f"{words[i-1]} {words[i]}"
            if any(p.lower() in join_pair.lower() for p in _KEEP_TOGETHER_PHRASES):
                cost += 10000
            if words[i - 1] in ("+", "&", "\u2014"):
                cost += 250
            if cost < best_cost:
                best_cost = cost
                best_split = [l1, l2]
    if best_split:
        return best_split
    # Fallback greedy wrap when >2 lines are needed
    lines, cur = [], []
    for wd in words:
        cand = " ".join(cur + [wd])
        if cur and draw.textlength(cand, font=font) > max_w:
            lines.append(" ".join(cur))
            cur = [wd]
        else:
            cur.append(wd)
    if cur:
        lines.append(" ".join(cur))
    return lines


def _fit_wrapped(draw, text, sizes, max_w, weight="heavy", prefer_two=False, max_lines=2):
    """Pick the largest font from sizes that fits text in <= max_lines within max_w."""
    if not prefer_two:
        for sz in sizes:
            f = _font(sz, weight=weight)
            if draw.textlength(text, font=f) <= max_w:
                return f, [text]
    for sz in sizes:
        f = _font(sz, weight=weight)
        lines = _wrap_balanced(draw, text, f, max_w, prefer_two=prefer_two)
        if len(lines) <= max_lines and all(draw.textlength(ln, font=f) <= max_w for ln in lines):
            return f, lines
    f = _font(sizes[-1], weight=weight)
    return f, _wrap_balanced(draw, text, f, max_w, prefer_two=prefer_two)


def _tokenize_spans(line, mode):
    """Split a line into (substring, rgba_color) spans for creator-style highlights."""
    if mode == "title":
        m = re.match(r"^(Day\s+\d+:)(.*)$", line)
        if m:
            return [(m.group(1), COLOR_GOLD), (m.group(2), COLOR_WHITE)]
        return [(line, COLOR_WHITE)]
    if mode == "subtitle":
        return [(line, COLOR_SUBTITLE)]
    spans = []
    pos = 0
    for m in _ACCENT_RE.finditer(line):
        if m.start() > pos:
            spans.append((line[pos:m.start()], COLOR_WHITE))
        tok = m.group(0)
        col = COLOR_EMERALD if (mode == "payoff" and tok.startswith("WIN")) else COLOR_GOLD
        spans.append((tok, col))
        pos = m.end()
    if pos < len(line):
        spans.append((line[pos:], COLOR_WHITE))
    return spans or [(line, COLOR_WHITE)]


def _draw_styled_lines(im, lines, font, center_x, start_y, line_step,
                       mode="commentary", stroke=4, shadow_radius=8, shadow_alpha=170):
    """Render lines with soft Gaussian drop shadow, crisp dark stroke, and colored spans."""
    from PIL import Image, ImageDraw, ImageFilter
    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    for i, ln in enumerate(lines):
        tw = sd.textlength(ln, font=font)
        x0 = center_x - tw / 2
        y0 = start_y + i * line_step
        sd.text((x0, y0 + 4), ln, font=font, fill=(0, 0, 0, 255),
                stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
    if shadow_radius > 0:
        shadow = shadow.filter(ImageFilter.GaussianBlur(radius=shadow_radius))
    if shadow_alpha < 255:
        r, g, b, a = shadow.split()
        a = a.point(lambda v: int(v * shadow_alpha / 255))
        shadow = Image.merge("RGBA", (r, g, b, a))
    im = Image.alpha_composite(im, shadow)
    d = ImageDraw.Draw(im)
    for i, ln in enumerate(lines):
        tw = d.textlength(ln, font=font)
        x0 = center_x - tw / 2
        y0 = start_y + i * line_step
        # Pass 1: unified dark stroke behind the full line (prevents inter-span overlap)
        d.text((x0, y0), ln, font=font, fill=COLOR_STROKE,
               stroke_width=stroke, stroke_fill=COLOR_STROKE)
        # Pass 2: crisp colored fills positioned by cumulative prefix width
        cur = 0
        for sub, col in _tokenize_spans(ln, mode):
            sx = x0 + d.textlength(ln[:cur], font=font)
            d.text((sx, y0), sub, font=font, fill=col, stroke_width=0)
            cur += len(sub)
    return im


def render_header_png(day, path, title=None, subtitle=None, title_y=TITLE_Y, top_pad=TOP_OFFSET):
    """Seamless top dark gradient vignette (solid #000000 above top_pad, cosine
    ease-out feathering into the canopy below top_pad) + persistent title."""
    import math
    from PIL import Image, ImageDraw
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    vig = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    vd = ImageDraw.Draw(vig)
    top_pad = max(0, int(top_pad or 0))
    fade_end = top_pad + VIGNETTE_FEATHER
    for y in range(fade_end):
        if y < top_pad:
            alpha = 255
        else:
            frac = (y - top_pad) / max(1, fade_end - top_pad - 1)
            alpha = int(255 * ((0.5 * (1.0 + math.cos(math.pi * frac))) ** 1.2))
        vd.line([(0, y), (W, y)], fill=(0, 0, 0, alpha))
    im = Image.alpha_composite(im, vig)

    d = ImageDraw.Draw(im)
    line1 = title.strip() if title and title.strip() else f"Day {int(day)}: Reaching Ultimate Champion with an AI Bot"
    f1, l1_lines = _fit_wrapped(d, line1, (36, 34, 32), TITLE_MAX_W, weight="heavy",
                                prefer_two=False, max_lines=2)
    l1_step = int(f1.size * 1.18)
    im = _draw_styled_lines(im, l1_lines, f1, W / 2, title_y, l1_step, mode="title", stroke=4)

    d = ImageDraw.Draw(im)
    line2 = subtitle.strip() if subtitle and subtitle.strip() else DEFAULT_SUBTITLE
    f2, l2_lines = _fit_wrapped(d, line2, (24, 22, 20), TITLE_MAX_W, weight="demi",
                                prefer_two=False, max_lines=1)
    sub_y = title_y + l1_step * len(l1_lines) + 4
    im = _draw_styled_lines(im, l2_lines, f2, W / 2, sub_y, int(f2.size * 1.2),
                            mode="subtitle", stroke=3, shadow_radius=6, shadow_alpha=150)
    im.save(path)
    return path


def render_text_png(text, path, mode, day=1, beat_y=BEAT_Y, beat_cx=BEAT_CENTER_X):
    """mode: 'hook' (centred, upper arena), 'rewind' (centred on dark card),
    'commentary'/'payoff' (2-line wrapped story beat / result in lower grass gap)."""
    from PIL import Image, ImageDraw
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    if mode == "rewind":
        f = _font(52, weight="heavy")
        im = _draw_styled_lines(im, [text], f, W / 2, H // 2 - 30, 62, mode="rewind", stroke=4)
    elif mode == "hook":
        f, lines = _fit_wrapped(d, text, (42, 40, 38, 36), BEAT_MAX_W, weight="heavy",
                                prefer_two=True, max_lines=2)
        im = _draw_styled_lines(im, lines, f, W / 2, HOOK_TEXT_Y, int(f.size * 1.22),
                                mode="hook", stroke=4)
    else:  # commentary / payoff: 2 punchy lines in grass gap, clearing right-side Reels UI
        f, lines = _fit_wrapped(d, text, (38, 36, 34, 32), BEAT_MAX_W, weight="heavy",
                                prefer_two=True, max_lines=2)
        y_start = beat_y if len(lines) >= 2 else beat_y + 24
        im = _draw_styled_lines(im, lines, f, beat_cx, y_start, int(f.size * 1.22),
                                mode=mode, stroke=4)
    im.save(path)
    return path


def render_overlays(day, out_dir, beats=None, title=None, subtitle=None,
                    beat_y=BEAT_Y, title_y=TITLE_Y, top_pad=TOP_OFFSET):
    """Persistent header (vignette + title) + timed centred story beats."""
    from PIL import Image  # noqa: F401  (Pillow is required by the render helpers)
    header = render_header_png(day, Path(out_dir)/"_overlay_header.png",
                               title=title, subtitle=subtitle,
                               title_y=title_y, top_pad=top_pad)
    segs = []
    for i, (a, b, text) in enumerate(build_commentary(beats)):
        p = Path(out_dir)/f"_overlay_seg{i}.png"
        render_text_png(text, p, "commentary", beat_y=beat_y)
        segs.append((a, b, p))
    return header, segs


def make_post_kit(day, result=None, summary=None):
    day = int(day)
    res_clean = result.strip() if result and result.strip() else ""
    body_copy = (summary.strip() if summary and summary.strip()
                 else "Zero scripts, pure 17.4M neural net playing live (2.6 Hog Cycle).")
    if res_clean and body_copy.lower().startswith(res_clean.lower()):
        res_line = ""
    else:
        res_line = f"{res_clean}. " if res_clean else ""
    tweet = (f"Day {day} of reaching Ultimate Champion with an AI bot.\n\n"
             f"{res_line}{body_copy} "
             f"Overnight training next for Day {day+1}.\n\n{HASHTAGS}")
    if len(tweet) >= 280:
        tweet = (f"Day {day} — AI bot to Ultimate Champion.\n\n"
                 f"{res_line}{body_copy}\n\n{HASHTAGS}")
    assert len(tweet) < 280, f"X post too long: {len(tweet)} chars"
    caption = (f"Day {day}: Reaching Ultimate Champion with an AI Bot.\n\n"
               f"{res_line}{body_copy}\n"
               f"Overnight RL training next for Day {day+1}.\n\n"
               f"{HASHTAGS}\n\n"
               f"Pinned comment: What deck hard-counters 2.6 Hog? "
               f"Top comment gets added to Day {day+1} training.")
    return (f"=== X (Twitter) POST ===\n{tweet}\n\n"
            f"=== INSTAGRAM REELS CAPTION ===\n{caption}\n")


def _run(cmd, label):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{label} failed:\n{r.stderr[-2000:]}")
    return r


def detect_active_crop(path, probe_at, src_w, src_h):
    """Detect baked-in black pillarbox/letterbox borders (e.g., RecorderX 1080x1920
    wrapping an 842x1920 viewport) so the active game fills 1080x1920 edge-to-edge."""
    if src_w <= 0 or src_h <= 0:
        return None
    ff = find_bin("ffmpeg") or "ffmpeg"
    r = subprocess.run(
        [ff, "-ss", f"{max(0.0, probe_at):.2f}", "-t", "1.5", "-i", str(path),
         "-vf", "cropdetect=24:2:0", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    hits = re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", r.stderr)
    if not hits:
        return None
    cw, ch, cx, cy = map(int, Counter(hits).most_common(1)[0][0])
    if cw < 400 or ch < 800:
        return None
    if cw >= src_w - 16 and ch >= src_h - 16:
        return None
    return (cw, ch, cx, cy)


def frame_chain(tag, src_w, src_h, active_crop=None, bezel_top=BEZEL_TOP_FRAC, top_pad=TOP_OFFSET):
    """Preserve the exact aspect ratio of the raw video (never stretch or distort).

    Scales proportionally (force_original_aspect_ratio=decrease) into
    1080x(1920-top_pad) and centers below top_pad on clean #000000 so the top
    header sits cleanly above the opponent name, timer, and King Tower.
    """
    steps = []
    eff_w, eff_h = src_w, src_h
    if active_crop:
        cw, ch, cx, cy = active_crop
        steps.append(f"crop={cw}:{ch}:{cx}:{cy}")
        eff_w, eff_h = cw, ch
    top = int(eff_h * bezel_top) if bezel_top and bezel_top > 0 else 0
    crop_h = eff_h - top
    if top > 0:
        steps.append(f"crop=in_w:{crop_h}:0:{top}")
        eff_h = crop_h
    top_pad = max(0, int(top_pad or 0))
    target_h = H - top_pad
    if eff_w != W or eff_h != target_h:
        steps.append(f"scale={W}:{target_h}:force_original_aspect_ratio=decrease:flags=lanczos")
        steps.append(f"pad={W}:{H}:(ow-iw)/2:{top_pad}:0x000000")
    vf = (",".join(steps) + ",") if steps else ""
    return [f"[{tag}_raw]{vf}setsar=1,format=yuv420p[{tag}_f]"]


def run_editor(raw, day=1, series_dir=None, start=0.0, end=None, hook_at=None,
               hook_dur=HOOK_DUR, hook_text=DEFAULT_HOOK_TEXT, no_hook=False,
               beats=None, music=None, result=None, title=None, subtitle=None,
               summary=None, beat_y=BEAT_Y, bezel_top=None, top_pad=TOP_OFFSET,
               title_y=None):
    raw = Path(raw).expanduser()
    series_dir = Path(series_dir) if series_dir else detect_series_dir()
    series_dir.mkdir(parents=True, exist_ok=True)
    day = int(day)
    dur, kinds, src_w, src_h = probe(raw)
    if dur <= 0:
        raise RuntimeError(f"could not probe duration of {raw}")
    fps = probe_fps(raw)                        # preserve source fps (up to 60fps)
    has_audio = "audio" in kinds
    seg_start = max(0.0, min(float(start or 0.0), dur))
    seg_end = float(end) if end is not None else dur
    seg_end = max(seg_start + 1.0, min(seg_end, dur))
    active_crop = None                          # preserve exact raw aspect ratio
    eff_bezel = float(bezel_top) if bezel_top is not None else BEZEL_TOP_FRAC
    music_path = resolve_music(music)
    beats_list = parse_beats(beats) if beats else []

    # --- Tight climax cut (all relative to seg_end) -----------------------
    use_hook = not no_hook
    hk0 = hk1 = 0.0
    if use_hook:
        hk0 = float(hook_at) if hook_at is not None else seg_end - HOOK_BACK
        hk0 = max(seg_start, min(hk0, max(seg_start, seg_end - hook_dur)))
        hk1 = min(seg_end, hk0 + hook_dur)
    body_start = max(seg_start, seg_end - BODY_START_BACK)
    body_end = seg_end - BODY_END_BACK
    if body_end <= body_start:
        body_start, body_end = seg_start, max(seg_start + 0.1, seg_end - BODY_END_BACK)
    pay_start = max(seg_start, seg_end - PAYOFF_LEN)
    pay_end = seg_end
    pay_dur = pay_end - pay_start
    result_at = max(0.0, pay_dur - RESULT_TAIL)  # result text: final 2.0s only

    fixed = pay_dur + (((hk1-hk0) + REWIND_DUR) if use_hook else 0.0)
    body_raw = max(0.1, body_end - body_start)
    speed = compute_speed(body_raw, fixed)
    body_out = body_raw / speed
    pred = fixed + body_out
    ffmpeg = find_bin("ffmpeg") or "ffmpeg"
    payoff_png_text = payoff_text(result, day)

    with tempfile.TemporaryDirectory(prefix="edit_video_") as td:
        td = Path(td)
        eff_title_y = int(title_y) if title_y is not None else TITLE_Y
        header, segs = render_overlays(day, td, beats_list or None,
                                       title=title, subtitle=subtitle,
                                       beat_y=beat_y, title_y=eff_title_y,
                                       top_pad=top_pad)
        payoff_png = render_text_png(payoff_png_text, td/"_overlay_payoff.png",
                                     "payoff", beat_y=beat_y)
        hook_png = render_text_png(hook_text, td/"_overlay_hook.png", "hook") if use_hook else None
        rewind_png = render_text_png("Earlier in the match...", td/"_overlay_rewind.png", "rewind") if use_hook else None

        # Input order: 0 raw, PNG loops, rewind colour card, silence, music.
        pngs = ([hook_png, rewind_png] if use_hook else []) + [header] \
            + [p for _,_,p in segs] + [payoff_png]
        idx = {id(p): 1+i for i,p in enumerate(pngs)}
        next_idx = 1 + len(pngs)
        rewind_color_idx = next_idx; next_idx += 1
        sil_idx = next_idx; next_idx += 1
        music_idx = next_idx if music_path else None
        a_src = 0 if has_audio else sil_idx

        cmd0 = [ffmpeg, "-y", "-i", str(raw)]
        for p in pngs: cmd0 += ["-loop","1","-framerate",str(fps),"-i",str(p)]
        cmd0 += ["-f","lavfi","-i",f"color=c=0x000000:s={W}x{H}:d={REWIND_DUR}:r={fps}"]
        cmd0 += ["-f","lavfi","-t",f"{dur+5:.1f}","-i","anullsrc=channel_layout=stereo:sample_rate=48000"]
        if music_path:
            cmd0 += ["-stream_loop","-1","-i",str(music_path)]

        fg, vseg, aseg = [], [], []

        # Persistent header needs one split copy per video segment.
        n_hdr = (2 if use_hook else 0) + 2    # hook+rewind (opt) + body + payoff
        hdr_labels = [f"hdr{i}" for i in range(n_hdr)]
        if n_hdr == 1:
            fg.append(f"[{idx[id(header)]}:v]null[hdr0]")
        else:
            fg.append(f"[{idx[id(header)]}:v]split={n_hdr}{''.join(f'[{h}]' for h in hdr_labels)}")
        hdr_iter = iter(hdr_labels)

        # Segment 0: hook (1.0x, full volume), hook text + persistent header.
        if use_hook:
            fg.append(f"[0:v]trim=start={hk0:.3f}:end={hk1:.3f},setpts=PTS-STARTPTS[hk_raw]")
            fg += frame_chain("hk", src_w, src_h, active_crop=active_crop, bezel_top=eff_bezel, top_pad=top_pad)
            fg.append(f"[hk_f][{idx[id(hook_png)]}:v]overlay=0:0:format=auto:shortest=1[hk_t]")
            fg.append(f"[hk_t][{next(hdr_iter)}]overlay=0:0:format=auto:shortest=1[vseg1]")
            fg.append(f"[{a_src}:a]atrim=start={hk0:.3f}:end={hk1:.3f},asetpts=PTS-STARTPTS,volume=1.0[aseg1]")
            # Segment 1: rewind card, clean silence (no hook audio bleed).
            fg.append(f"[{rewind_color_idx}:v]setsar=1,format=yuv420p[vr0]")
            fg.append(f"[vr0][{idx[id(rewind_png)]}:v]overlay=0:0:format=auto:shortest=1[vr_t]")
            fg.append(f"[vr_t][{next(hdr_iter)}]overlay=0:0:format=auto:shortest=1[vseg2]")
            fg.append(f"[{sil_idx}:a]atrim=end={REWIND_DUR},asetpts=PTS-STARTPTS[aseg2]")
            vseg += ["vseg1","vseg2"]; aseg += ["aseg1","aseg2"]

        # Segment 2: single continuous sped-up climax body.
        # Header persists; softened game audio (no chipmunk artifacts).
        fg.append(f"[0:v]trim=start={body_start:.3f}:end={body_end:.3f},"
                  f"setpts=(PTS-STARTPTS)/{speed:.6f}[b_raw]")
        fg += frame_chain("b", src_w, src_h, active_crop=active_crop, bezel_top=eff_bezel, top_pad=top_pad)
        fg.append(f"[b_f][{next(hdr_iter)}]overlay=0:0:format=auto:shortest=1[vbody_raw]")
        fg.append(f"[{a_src}:a]atrim=start={body_start:.3f}:end={body_end:.3f},asetpts=PTS-STARTPTS,"
                  f"{atempo_chain(speed)},volume=0.25,lowpass=f=4200[abody]")
        prev = "vbody_raw"
        for si,(a,b,p) in enumerate(segs):
            t0, t1 = a * body_out, b * body_out
            fd = min(FADE_DUR, max(0.01, (t1 - t0) * 0.4))
            t1_fade = max(t0, t1 - fd)
            fg.append(f"[{idx[id(p)]}:v]format=rgba,"
                      f"fade=t=in:st={t0:.3f}:d={fd:.3f}:alpha=1,"
                      f"fade=t=out:st={t1_fade:.3f}:d={fd:.3f}:alpha=1[ov{si}]")
            expr = f"between(t,{t0:.3f},{t1:.3f})"
            fg.append(f"[{prev}][ov{si}]overlay=0:0:format=auto:shortest=1:"
                      f"enable='{expr}'[vc{si}]")
            prev = f"vc{si}"
        fg.append(f"[{prev}]null[vseg_body]")

        # Segment 3: payoff (1.0x, full volume). Header persists; result
        # text only in the final 2.0s with smooth 0.15s fade-in.
        fg.append(f"[0:v]trim=start={pay_start:.3f}:end={pay_end:.3f},setpts=PTS-STARTPTS[pay_raw]")
        fg += frame_chain("pay", src_w, src_h, active_crop=active_crop, bezel_top=eff_bezel, top_pad=top_pad)
        fg.append(f"[pay_f][{next(hdr_iter)}]overlay=0:0:format=auto:shortest=1[pay_h]")
        pay_fd = min(FADE_DUR, max(0.01, (pay_dur - result_at) * 0.4))
        fg.append(f"[{idx[id(payoff_png)]}:v]format=rgba,"
                  f"fade=t=in:st={result_at:.3f}:d={pay_fd:.3f}:alpha=1[ov_pay]")
        fg.append(f"[pay_h][ov_pay]overlay=0:0:format=auto:shortest=1:"
                  f"enable='gte(t,{result_at:.3f})'[vseg_pay]")
        fg.append(f"[{a_src}:a]atrim=start={pay_start:.3f}:end={pay_end:.3f},"
                  f"asetpts=PTS-STARTPTS,volume=1.0[aseg_pay]")

        all_v = vseg + ["vseg_body","vseg_pay"]
        all_a = aseg + ["abody","aseg_pay"]
        pairs = "".join(f"[{v}][{a}]" for v, a in zip(all_v, all_a))
        fg.append(f"{pairs}concat=n={len(all_v)}:v=1:a=1[vcat][acat]")
        fg.append(f"[vcat]fps={fps},setsar=1,format=yuv420p[vout]")
        fg.append("[acat]aresample=async=1:first_pts=0[agame]")
        if music_path:
            fade_st = max(0.0, pred - 0.6)
            fg.append(f"[{music_idx}:a]atrim=end={pred:.3f},asetpts=PTS-STARTPTS,"
                      f"volume=0.22,afade=t=out:st={fade_st:.3f}:d=0.6,aresample=48000[amus]")
            fg.append("[agame][amus]amix=inputs=2:duration=first:normalize=0[aout]")
        else:
            fg.append("[agame]anull[aout]")
        out_mp4 = series_dir/f"day{day:02d}_final.mp4"
        base = cmd0 + ["-filter_complex",";".join(fg),"-map","[vout]","-map","[aout]"]
        tail = ["-c:a","aac","-b:a","192k","-movflags","+faststart","-shortest",str(out_mp4)]
        try:
            _run(base+["-c:v","libx264","-preset","medium","-crf","15",
                       "-profile:v","high","-level","4.2","-pix_fmt","yuv420p"]+tail,
                 "libx264 encode")
        except RuntimeError:
            _run(base+["-c:v","h264_videotoolbox","-b:v","16M"]+tail, "videotoolbox encode")
    kit = series_dir/f"day{day:02d}_post_kit.txt"
    kit.write_text(make_post_kit(day, result, summary=summary))
    return {"mp4": str(out_mp4), "post_kit": str(kit), "input": str(raw),
            "series_dir": str(series_dir), "src_size": [src_w, src_h],
            "active_crop": list(active_crop) if active_crop else None,
            "bezel_top": eff_bezel,
            "speed": speed, "duration": pred, "fps": fps,
            "trim": [body_start, body_end], "body_out": body_out,
            "hook": [hk0, hk1] if use_hook else None, "payoff": [pay_start, pay_end],
            "result_at_payoff": result_at, "payoff_text": payoff_png_text,
            "music": str(music_path) if music_path else None,
            "beats": beats_list}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Standalone video editor (drop raw in series folder, one command)")
    ap.add_argument("--day", type=int, default=1)
    ap.add_argument("--input", default=None,
                    help="raw .mp4/.mov path (default: newest non-*_final video in SERIES_DIR)")
    ap.add_argument("--series-dir", default=None,
                    help="series folder (default: auto-detected on ~/Desktop)")
    ap.add_argument("--start", default=None, help="trim start sec or MM:SS (default 0)")
    ap.add_argument("--end", default=None, help="trim end sec or MM:SS (default: video duration)")
    ap.add_argument("--hook-at", default=None, help="hook start sec or MM:SS (default end-4.5)")
    ap.add_argument("--hook-dur", type=float, default=HOOK_DUR)
    ap.add_argument("--hook-text", default=DEFAULT_HOOK_TEXT)
    ap.add_argument("--no-hook", action="store_true", help="skip cold-open hook + rewind")
    ap.add_argument("--result", default=None, help='optional score, e.g. "WIN 1-0" (never guessed if omitted)')
    ap.add_argument("--beats", default=None,
                    help='centred story beats, pipe-separated: "line1|line2|line3"')
    ap.add_argument("--title", default=None, help="override persistent header line 1")
    ap.add_argument("--subtitle", default=None, help="override persistent header line 2")
    ap.add_argument("--summary", default=None, help="override body line in post kit")
    ap.add_argument("--beat-y", type=int, default=BEAT_Y, help="vertical Y for centered story beats")
    ap.add_argument("--title-y", type=int, default=None, help="vertical Y for top title")
    ap.add_argument("--top-pad", type=int, default=TOP_OFFSET, help="feathered top header offset above gameplay (px)")
    ap.add_argument("--bezel-top", type=float, default=None, help="override top bezel trim fraction")
    ap.add_argument("--music", default=None,
                    help="music bed path/dir (default: first .mp3/.wav/.m4a in assets/music/)")
    a = ap.parse_args(argv)
    series_dir = detect_series_dir(override=a.series_dir)
    raw = Path(a.input).expanduser() if a.input else find_input(series_dir)
    res = run_editor(raw, day=a.day, series_dir=series_dir,
                     start=parse_ts(a.start) if a.start else 0.0,
                     end=parse_ts(a.end) if a.end else None,
                     hook_at=parse_ts(a.hook_at) if a.hook_at else None,
                     hook_dur=a.hook_dur, hook_text=a.hook_text, no_hook=a.no_hook,
                     beats=a.beats, music=a.music, result=a.result,
                     title=a.title, subtitle=a.subtitle, summary=a.summary,
                     beat_y=a.beat_y, bezel_top=a.bezel_top,
                     top_pad=a.top_pad, title_y=a.title_y)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
