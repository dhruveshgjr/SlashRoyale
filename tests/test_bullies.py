"""Network-free checks for hardened bully training (seats, seeds, gym, presets, strict qual)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hog26 import live_pool as lp
from hog26 import train_bullies as tb


def test_seed_ranges_disjoint() -> None:
    s = tb.assert_seeds()
    assert s["heldout_eval"] == "91000..91015"
    assert s["qualification"] == "92000..92039"
    assert s["determinism_recheck"] == "92000..92001"
    assert s["training_span"][0] == 700000
    assert s["training_span"][1] < 880000
    for lbl, rlo, rhi in (*lp.RESERVED_SEED_RANGES, *tb.EXTRA_RESERVED):
        assert not (s["training_span"][0] < rhi and s["training_span"][1] > rlo), lbl
        assert not (91000 < rhi and 91016 > rlo), lbl
        assert not (92000 < rhi and 92040 > rlo), lbl

    # Overlapping holdout and qualification must raise AssertionError.
    with pytest.raises(AssertionError, match="overlaps"):
        tb.assert_seeds(qual_seed_base=91000)


def test_r3_precondition_sha() -> None:
    pre = tb.verify_precondition()
    assert pre["r3_sha256"] == tb.R3_SHA


def test_archetype_presets_and_slugs() -> None:
    expected = {
        "Royal Hogs",
        "Graveyard",
        "Sparky",
        "Elixir Golem",
        "Log Bait",
        "Bridge Spam / Pekka",
        "Goblin Drill",
    }
    assert set(tb.ARCHETYPES) == expected
    assert tb.slug("Bridge Spam / Pekka") == "bridge_spam_pekka"
    assert tb.slug("Log Bait") == "log_bait"
    assert tb.slug("Goblin Drill") == "goblin_drill"
    assert "/" not in tb.slug("Bridge Spam / Pekka")


def test_modal_decks_engine_validated_accurate() -> None:
    choices = tb.choose_decks(gym="accurate")
    assert set(choices) == set(tb.ARCHETYPES)
    for arch, c in choices.items():
        assert len(c["deck"]) == 8
        assert len(set(c["deck"])) == 8
        assert c["support_count"] >= 2
        assert len(c["seat_forms"]) == 8
        assert set(c["evolved"]).issubset(c["deck"])
        assert set(c["heroes"]).issubset(c["deck"])


def test_train_specs_balanced_seats_and_swapped_decks() -> None:
    choices = tb.choose_decks(archetypes=["Log Bait"], gym="stock")
    dc = choices["Log Bait"]
    s_u0 = tb._train_specs(dc, 0, upd=0, n_games=8, seed_base=700000, client=tb.DEFAULT_CLIENT, gym="accurate")
    s_u1 = tb._train_specs(dc, 0, upd=1, n_games=8, seed_base=700100, client=tb.DEFAULT_CLIENT, gym="accurate")
    assert [x["seat"] for x in s_u0] == [0, 1, 0, 1, 0, 1, 0, 1]
    assert [x["seat"] for x in s_u1] == [1, 0, 1, 0, 1, 0, 1, 0]
    bully_cards = list(dc["deck_spec"]["cards"])
    hog_cards = list(tb.HOG26_HERO_IG.cards)
    for x in s_u0:
        if x["seat"] == 0:
            assert x["deck_pair"] == [bully_cards, hog_cards]
        else:
            assert x["deck_pair"] == [hog_cards, bully_cards]


def test_delay_arg_parsing() -> None:
    assert tb.parse_delay_arg(None) is None
    assert tb.parse_delay_arg("40") == 40
    assert tb.parse_delay_arg("38,40") == (38, 40)
    assert tb.parse_delay_arg((20, 40)) == (20, 40)
    with pytest.raises(ValueError):
        tb.parse_delay_arg("1,2,3")
    with pytest.raises(ValueError):
        tb.parse_delay_arg("-5")


def test_qualification_pool_shape_and_balanced_seats(tmp_path: Path) -> None:
    choices = tb.choose_decks(archetypes=["Royal Hogs"], gym="stock")
    c = choices["Royal Hogs"]
    path = tmp_path / "eval_pool_shape_test.json"
    specs = tb._write_eval_pool(c, tb.V80_CKPT, path)
    assert len(specs) == 40
    assert [s["seed"] for s in specs] == list(range(92000, 92040))
    seats = [s["seat"] for s in specs]
    assert seats.count(0) == 20 and seats.count(1) == 20
    assert all(s["opp_gate"] == 0.50 for s in specs)
    assert all(s["deck"] == c["deck"] for s in specs)


def test_strict_qualification_rule() -> None:
    # Genuine improvement with best_update > 0 passes.
    ok, reasons = tb.is_strictly_qualified({
        "train": {"best_update": 5},
        "qual_baseline": {"errors": 0, "red_wr_pct": 60.0},
        "qual_bully": {"errors": 0, "red_wr_pct": 80.0},
        "determinism": {"passed": True},
    })
    assert ok and reasons == []

    # Sparky regression (67.5 -> 62.5) rejected.
    ok_sp, reasons_sp = tb.is_strictly_qualified({
        "train": {"best_update": 10},
        "qual_baseline": {"errors": 0, "red_wr_pct": 67.5},
        "qual_bully": {"errors": 0, "red_wr_pct": 62.5},
        "determinism": {"passed": True},
    })
    assert not ok_sp
    assert any("red_wr_not_above_baseline" in r for r in reasons_sp)

    # Graveyard untrained tie (update=0, 80.0 -> 80.0) rejected.
    ok_gy, reasons_gy = tb.is_strictly_qualified({
        "train": {"best_update": 0},
        "qual_baseline": {"errors": 0, "red_wr_pct": 80.0},
        "qual_bully": {"errors": 0, "red_wr_pct": 80.0},
        "determinism": {"passed": True},
    })
    assert not ok_gy
    assert any("untrained_best_update" in r for r in reasons_gy)
    assert any("red_wr_not_above_baseline" in r for r in reasons_gy)

    # Missing best_update rejected.
    ok_no, reasons_no = tb.is_strictly_qualified({
        "qual_baseline": {"errors": 0, "red_wr_pct": 50.0},
        "qual_bully": {"errors": 0, "red_wr_pct": 70.0},
        "determinism": {"passed": True},
    })
    assert not ok_no
    assert any("untrained_best_update" in r for r in reasons_no)


def test_arm_summary_wilson_symmetry() -> None:
    rows = [{"win": 1, "ticks": 100, "overtime": False, "min_opp_tower_hp": 1000, "error": None}
            for _ in range(10)] + [
        {"win": 0, "ticks": 200, "overtime": True, "min_opp_tower_hp": 0, "error": None}
        for _ in range(30)]
    s = tb._arm_summary(rows)
    assert s["n"] == 40 and s["r3_wins"] == 10 and s["red_wins"] == 30
    assert s["r3_wilson90"][0] == round(100.0 - s["red_wilson90"][1], 1)
    assert s["r3_wilson90"][1] == round(100.0 - s["red_wilson90"][0], 1)


def test_window_persistence_and_b3_original(tmp_path: Path, monkeypatch) -> None:
    import time as _time

    out = tmp_path / "bullies_v2"
    out.mkdir(parents=True)
    orig_start = out / "task_start.json"
    orig_start.write_text(json.dumps({"start_epoch": _time.time() - 12000}) + "\n", encoding="utf-8")
    (out / "stats.json").write_text(
        json.dumps({"wall_seconds": 10851.3, "stop_conditions": {"budget_exceeded": True}}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(tb, "OUT_ROOT", out)
    monkeypatch.setattr(tb, "TASK_START_FILE", orig_start)
    monkeypatch.setattr(tb, "TASK_WINDOWS_FILE", out / "task_windows.json")

    w1 = tb._get_or_create_window("b3b", budget_minutes=180)
    w2 = tb._get_or_create_window("b3b", budget_minutes=180)
    assert w1 == w2
    assert w1["window"] == "b3b"
    assert w1["budget_minutes"] == 180
    assert json.loads(orig_start.read_text())["start_epoch"] < w1["start_epoch"]

    assert tb._task_elapsed() > 10800.0
    assert tb._task_elapsed("b3b", 180) < 10.0

    args = SimpleNamespace(
        lanes=16, updates=30, eval_every=5, max_minutes_per_deck=30.0,
        max_total_minutes=180.0, window="b3b", workers=12,
        out_root=out, gym="stock", qual_seed_base=92000,
        deploy_delay_ticks=None, cycle_delay_ticks=None, client=tb.DEFAULT_CLIENT,
    )
    stats = tb.assemble_stats(args)
    assert stats["window"] == "b3b"
    assert stats["wall_seconds_b3_original"] == 10851.3
    assert stats["b3_original"] == {"budget_exceeded": True, "wall_seconds": 10851.3}
    assert stats["window_budget_minutes"] == 180
    assert stats["window_budget_exceeded"] is False
    assert stats["stop_conditions"]["budget_exceeded"] is False
    assert stats["any_stop_fired"] is False
    assert stats["total_compute_seconds"] >= 10851.3
    assert stats["wall_seconds_b3b"] == stats["wall_seconds"]
    assert stats["seeds"]["qualification"] == "92000..92039"
    assert "b3_original=10851.3 s" in (out / "BULLIES_REPORT.md").read_text(encoding="utf-8")

    stats2 = tb.assemble_stats(args)
    assert stats2["wall_seconds_b3_original"] == 10851.3
    assert stats2["b3_original"] == {"budget_exceeded": True, "wall_seconds": 10851.3}
