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
  Hook    2.2s 1.0x  [end-4.5, end-2.3] cold-open, centred hook text.
  Rewind  0.55s      silent black "Earlier in the match..." card.
  Body    2.3-2.6x   max(start, end-80) -> end-3.0, single continuous climax
                     run; centred story beats every ~6s at y=1310; game SFX
                     ducked volume=0.25,lowpass=f=4200.
  Payoff  1.0x       [end-3.0, end] full-speed finish; result / next-day
                     text in the final 2.0s only.
Framing: edge-to-edge 1080x1920, zero blurred sidebars -- smart bezel-only
crop (top shade band trimmed, then scaled to fill) preserving the top King
Tower + timer and bottom 4 cards + Elixir bar. Top dark gradient vignette
(alpha 0.60 -> 0.0 over 260px) carries the persistent centred title
(y=95, 0:00 -> end). Optional music bed from assets/music/ (volume=0.22,
0.6s fade-out, amix duration=first normalize=0).

Outputs (straight into SERIES_DIR):
  day{day:02d}_final.mp4     1080x1920 30fps h264+aac +faststart, ~34-40s
  day{day:02d}_post_kit.txt  X post + Instagram Reels caption + 5 hashtags
"""
from __future__ import annotations
import argparse, json, shutil, subprocess, sys, tempfile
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
BEZEL_TOP_FRAC = 0.035     # top shade/bezel band trimmed before scale-to-fill
TITLE_Y = 95
BEAT_Y = 1310              # centred story beats, above the card bar
HOOK_TEXT_Y = 520
VIGNETTE_H = 260
DEFAULT_HOOK_TEXT = "Watch what my AI does in 3x Elixir..."
DEFAULT_BEATS = [
    "Zero scripts \u2014 pure neural net playing live",
    "Opponent starts spamming Rocket cycle",
    "3x Elixir hits \u2014 every tile matters",
    "Enemy tower chipped down to 116 HP",
    "Rocket in the air... AI fires Fireball first",
]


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


def _font(size, bold=True):
    from PIL import ImageFont
    names = ["Arial Bold.ttf","Arial.ttf"] if bold else ["Arial.ttf","Helvetica.ttf"]
    for n in names:
        for pre in ("/System/Library/Fonts/Supplemental/", "/System/Library/Fonts/"):
            try: return ImageFont.truetype(pre+n, size)
            except Exception: continue
    try: return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
    except Exception: return ImageFont.load_default()


def _fit(draw, text, sizes, max_w, bold=True):
    """Largest font from sizes whose single rendered line fits max_w."""
    for sz in sizes:
        f = _font(sz, bold)
        if draw.textlength(text, font=f) <= max_w:
            return f
    return _font(sizes[-1], bold)


def _draw_centered(d, text, y, sizes, fill=(255,255,255,255), bold=True,
                   max_w=None, stroke=3):
    max_w = max_w or (W - 60)
    f = _fit(d, text, sizes, max_w, bold)
    tw = d.textlength(text, font=f)
    d.text(((W-tw)/2, y), text, font=f, fill=fill,
           stroke_width=stroke, stroke_fill=(0,0,0,230))
    return f


def render_header_png(day, path):
    """Top gradient vignette (alpha 0.60 -> 0.0 over top 260px) + persistent
    centred title: line 1 bold white at y=95, line 2 muted below it.
    No boxes, no pills -- just the vignette + text."""
    from PIL import Image, ImageDraw
    im = Image.new("RGBA", (W, H), (0,0,0,0)); d = ImageDraw.Draw(im)
    for y in range(VIGNETTE_H):
        alpha = int(0.60 * 255 * (1.0 - y / max(1, VIGNETTE_H - 1)))
        d.line([(0, y), (W, y)], fill=(0,0,0,alpha))
    line1 = f"Day {int(day)}: Training an AI to beat Ultimate Champions"
    _draw_centered(d, line1, TITLE_Y, (44,42,40,38,36,34,32), max_w=W-40, stroke=3)
    line2 = "17.4M LSTM  \u2022  2.6 Hog Cycle  \u2022  Live Match"
    f2 = _font(26, False)
    tw2 = d.textlength(line2, font=f2)
    d.text(((W-tw2)/2, TITLE_Y+56), line2, font=f2, fill=(205,212,225,255),
           stroke_width=2, stroke_fill=(0,0,0,200))
    im.save(path)
    return path


def render_text_png(text, path, mode, day=1):
    """mode: 'hook' (centred, upper arena), 'rewind' (centred on dark card),
    'commentary'/'payoff' (centred story beat / result at y=1310)."""
    from PIL import Image, ImageDraw
    im = Image.new("RGBA", (W, H), (0,0,0,0)); d = ImageDraw.Draw(im)
    if mode == "rewind":
        f = _font(54, True)
        tw = d.textlength(text, font=f)
        d.text(((W-tw)/2, H//2-30), text, font=f, fill=(255,255,255,255),
               stroke_width=3, stroke_fill=(0,0,0,230))
    elif mode == "hook":
        _draw_centered(d, text, HOOK_TEXT_Y, (44,42,40,38,36,34), max_w=W-80)
    else:  # commentary / payoff: centred 1-line beat above the card bar
        _draw_centered(d, text, BEAT_Y, (44,42,40,38,36,34,32), max_w=W-60)
    im.save(path)
    return path


def render_overlays(day, out_dir, beats=None):
    """Persistent header (vignette + title) + timed centred story beats."""
    from PIL import Image  # noqa: F401  (Pillow is required by the render helpers)
    header = render_header_png(day, Path(out_dir)/"_overlay_header.png")
    segs = []
    for i, (a, b, text) in enumerate(build_commentary(beats)):
        p = Path(out_dir)/f"_overlay_seg{i}.png"
        render_text_png(text, p, "commentary")
        segs.append((a, b, p))
    return header, segs


def make_post_kit(day, result=None):
    day = int(day)
    res_line = f"{result.strip()}. " if result and result.strip() else ""
    tweet = (f"Day {day} of training an AI to beat Ultimate Champions.\n\n"
             f"{res_line}Zero scripts, pure 17.4M neural net playing live (2.6 Hog Cycle). "
             f"Overnight training next for Day {day+1}.\n\n{HASHTAGS}")
    assert len(tweet) < 280, f"X post too long: {len(tweet)} chars"
    caption = (f"Day {day}: my AI just played live. {res_line}"
               f"Zero scripts \u2014 pure 17.4M LSTM playing live.\n"
               f"Overnight training next for Day {day+1}.\n"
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


def frame_chain(tag, src_w, src_h):
    """Smart bezel-only crop, edge-to-edge 1080x1920, zero blurred sidebars.

    Trims only the top bezel/shade band (BEZEL_TOP_FRAC of the height), then
    scales the remaining frame to fill 1080x1920 -- preserving the top King
    Tower + timer and the bottom 4 cards + Elixir bar. Very wide sources
    fall back to centred increase-crop instead of distorting.
    """
    top = int(src_h * BEZEL_TOP_FRAC)
    crop_h = src_h - top
    if src_w and crop_h and (src_w / crop_h) > (W / H) * 1.2:
        vf = (f"scale=1080:1920:force_original_aspect_ratio=increase:"
              f"flags=lanczos,crop=1080:1920")
    else:
        vf = (f"crop=in_w:{crop_h}:0:{top},"
              f"scale=1080:1920:flags=lanczos")
    return [f"[{tag}_raw]{vf},setsar=1,format=yuv420p[{tag}_f]"]


def run_editor(raw, day=1, series_dir=None, start=0.0, end=None, hook_at=None,
               hook_dur=HOOK_DUR, hook_text=DEFAULT_HOOK_TEXT, no_hook=False,
               beats=None, music=None, result=None):
    raw = Path(raw).expanduser()
    series_dir = Path(series_dir) if series_dir else detect_series_dir()
    series_dir.mkdir(parents=True, exist_ok=True)
    day = int(day)
    dur, kinds, src_w, src_h = probe(raw)
    if dur <= 0:
        raise RuntimeError(f"could not probe duration of {raw}")
    fps = FPS                                   # always 30fps output
    has_audio = "audio" in kinds
    seg_start = max(0.0, min(float(start or 0.0), dur))
    seg_end = float(end) if end is not None else dur
    seg_end = max(seg_start + 1.0, min(seg_end, dur))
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
        header, segs = render_overlays(day, td, beats_list or None)
        payoff_png = render_text_png(payoff_png_text, td/"_overlay_payoff.png", "payoff")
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
        cmd0 += ["-f","lavfi","-i",f"color=c=0x0B0E14:s={W}x{H}:d={REWIND_DUR}:r={fps}"]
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
            fg += frame_chain("hk", src_w, src_h)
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
        fg += frame_chain("b", src_w, src_h)
        fg.append(f"[b_f][{next(hdr_iter)}]overlay=0:0:format=auto:shortest=1[vbody_raw]")
        fg.append(f"[{a_src}:a]atrim=start={body_start:.3f}:end={body_end:.3f},asetpts=PTS-STARTPTS,"
                  f"{atempo_chain(speed)},volume=0.25,lowpass=f=4200[abody]")
        prev = "vbody_raw"
        for si,(a,b,p) in enumerate(segs):
            expr = f"between(t,{a*body_out:.3f},{b*body_out:.3f})"
            fg.append(f"[{prev}][{idx[id(p)]}:v]overlay=0:0:format=auto:shortest=1:"
                      f"enable='{expr}'[vc{si}]")
            prev = f"vc{si}"
        fg.append(f"[{prev}]null[vseg_body]")

        # Segment 3: payoff (1.0x, full volume). Header persists; result
        # text only in the final 2.0s.
        fg.append(f"[0:v]trim=start={pay_start:.3f}:end={pay_end:.3f},setpts=PTS-STARTPTS[pay_raw]")
        fg += frame_chain("pay", src_w, src_h)
        fg.append(f"[pay_f][{next(hdr_iter)}]overlay=0:0:format=auto:shortest=1[pay_h]")
        fg.append(f"[pay_h][{idx[id(payoff_png)]}:v]overlay=0:0:format=auto:shortest=1:"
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
        tail = ["-c:a","aac","-b:a","128k","-movflags","+faststart","-shortest",str(out_mp4)]
        try:
            _run(base+["-c:v","h264_videotoolbox","-q:v","65"]+tail, "videotoolbox encode")
        except RuntimeError:
            _run(base+["-c:v","libx264","-preset","fast","-crf","20"]+tail, "libx264 encode")
    kit = series_dir/f"day{day:02d}_post_kit.txt"; kit.write_text(make_post_kit(day, result))
    return {"mp4": str(out_mp4), "post_kit": str(kit), "input": str(raw),
            "series_dir": str(series_dir), "src_size": [src_w, src_h],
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
                     beats=a.beats, music=a.music, result=a.result)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
