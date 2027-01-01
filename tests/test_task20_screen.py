"""Task 20 screen: paired-spec determinism + Wilson90/TV summary math."""

from collections import Counter

from hog26.task20_screen import (
    _task_key,
    arm_configs,
    build_specs,
    filter_pending,
    load_checkpoint_rows,
    summarize,
    wilson,
)


def test_specs_are_paired_and_multi_style():
    a = build_specs(100, seed_base=20000)
    b = build_specs(100, seed_base=20000)
    assert a == b  # identical spec list for every arm
    assert [s["seed"] for s in a] == list(range(20000, 20100))
    assert Counter(s["opp_style"] for s in a) == {
        "v80_050": 13, "v80_080": 13, "bs_pekka": 13, "bs_ram": 13,
        "drill": 12, "lava": 12, "siege": 12, "graveyard": 12}
    assert Counter(s["seat"] for s in a) == {0: 50, 1: 50}
    # BS exploiters face their trained decks; v80 styles rotate boss decks incl. Drill/GY/Sparky.
    assert all(s["deck"] == "l4_pekka_bridge" for s in a if s["opp_style"] == "bs_pekka")
    decks = {s["deck"] for s in a if s["opp_style"].startswith("v80")}
    assert {"l4_goblin_drill", "l4_gy_huts_poison", "l4_giant_sparky_rage"} <= decks


def test_arm_configs_cover_stage_a():
    cfgs = arm_configs()
    assert list(cfgs)[:10] == ["baseline", "A1_commit_sync", "A2_ot", "A3_both",
                               "A4_noantileak", "A5_gate08", "A6_sample",
                               "A7_r2_both", "A8_hero_on", "A9_tapper"]
    assert cfgs["OT_p10"]["ot_gate_bias"] == 1.0 and cfgs["fixed_build"]["kind"] == "synced"
    assert cfgs["baseline"]["ot_off"] is True and cfgs["baseline"]["kind"] == "stock"
    assert cfgs["A3_both"]["kind"] == "synced" and cfgs["A3_both"]["ot_off"] is False
    assert cfgs["A8_hero_on"]["hero_coding"] == "on"
    assert cfgs["A9_tapper"]["tapper"] is True


def test_checkpoint_load_and_filter_pending(tmp_path):
    specs = build_specs(4, seed_base=99000)
    tasks = [("baseline", {"arm_cfg": {}, "spec": s}) for s in specs]
    done_row = {"arm": "baseline", **specs[1]}
    p = tmp_path / "rows.jsonl"
    p.write_text('{"arm": "baseline", "seed": 99001, "seat": 1, "opp_style": "v80_080", "deck": "hog_mirror"}\n'
                 '{"truncated": ')
    rows = load_checkpoint_rows(p)
    assert len(rows) == 1  # truncated tail tolerated
    done = {_task_key(r["arm"], r) for r in rows}
    pending = filter_pending(tasks, done)
    assert len(pending) == 3
    assert _task_key("baseline", specs[1]) in done


def test_wilson90_and_summarize_tv():
    lo, hi = wilson(55, 100)
    assert lo < 55.0 < hi and hi - lo < 20.0
    rows = []
    for arm, wins, lt3 in (("baseline", 50, {"WAIT": 80, "HogRider": 20}),
                           ("A1_commit_sync", 60, {"WAIT": 60, "HogRider": 40})):
        for i in range(100):
            rows.append({
                "arm": arm, "win": 1 if i < wins else 0,
                "opp_style": "v80_050", "deck": "l4_goblin_drill",
                "decisions": 100, "plays": 10, "net_dmg": 100,
                "lt3_hist": lt3 if i == 0 else {}, "latencies_ms": [10.0] * 10,
                "refusals": 0, "tapper_fires": 0,
            })
    s = summarize(rows, ["baseline", "A1_commit_sync"])
    assert s["baseline"]["wr_pct"] == 50.0 and s["A1_commit_sync"]["wr_pct"] == 60.0
    # TV between {WAIT .8, Hog .2} and {WAIT .6, Hog .4} = 0.2
    assert s["A1_commit_sync"]["lt3_tv_vs_baseline"] == 0.2
    assert s["baseline"]["by_style"]["v80_050"]["games"] == 100
