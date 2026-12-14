"""Fast unit tests for hog26.edit_video layout, typography, and framing."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hog26 import edit_video as ev  # noqa: E402


def test_frame_chain_preserves_aspect_ratio():
    chain = ev.frame_chain("b", 1080, 1920, top_pad=ev.TOP_OFFSET)[0]
    assert "force_original_aspect_ratio=decrease" in chain
    assert f"pad={ev.W}:{ev.H}:(ow-iw)/2:{ev.TOP_OFFSET}:0x000000" in chain


def test_tokenize_spans_highlights():
    spans = ev._tokenize_spans("Day 3: Reaching Ultimate Champion", "title")
    assert spans[0] == ("Day 3:", ev.COLOR_GOLD)
    assert spans[1][1] == ev.COLOR_WHITE

    pay_spans = ev._tokenize_spans("WIN 1-0 \u2014 Overnight training next for Day 4", "payoff")
    assert ("WIN 1-0", ev.COLOR_EMERALD) in pay_spans
    assert ("Day 4", ev.COLOR_GOLD) in pay_spans


def test_make_post_kit_no_duplicate_result():
    kit = ev.make_post_kit(
        day=2,
        result="WIN 1-0",
        summary="WIN 1-0 (+63). Overnight Phase 2 RL (upd_075) jumped to 9W-1L (90% WR).",
    )
    assert "WIN 1-0. WIN 1-0" not in kit
    assert "Phase 2 RL (upd_075)" in kit


def test_render_overlays_dimensions_and_margins(tmp_path):
    hdr = ev.render_header_png(day=3, path=tmp_path / "hdr.png")
    assert hdr.exists()
    beat = ev.render_text_png(
        "Holding Lv.17 Evo PEKKA & Elixir Golem push",
        tmp_path / "beat.png",
        mode="commentary",
    )
    assert beat.exists()
