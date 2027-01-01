"""Both-side hero/ability evaluation tests for hog26.live_pool_eval.

Covers:
(a) generic ability-gate behavior in ``encode_observation_forms`` (Bowler /
    ArcherQueen with hero_coding="on", snowstorm="off"; IceGolemite still
    requires snowstorm="on"; unknown/unsupported heroes never emit state);
(b) task/config propagation for ``--abilities both`` and per-seat forms;
(c) one short real in-process ability-enabled accurate-gym smoke game using
    the locked r3 checkpoint (main-repo path).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hog26 import hero_coding_v2 as hc
from hog26 import live_pool as lp
from hog26 import live_pool_eval as lpe
from hog26.league4_sim import HOG26_HERO_IG

MAIN_REPO = Path("/Users/dhruveshgujar/Desktop/Slash_royale")
R3_CKPT = MAIN_REPO / "artifacts" / "Everlight_blue_league_r3" / "best_blue.pt"
POOL_V2 = MAIN_REPO / "artifacts" / "live_pool_v2" / "pool_v2.json"


def _forms(
    hero: str,
    *,
    hero_coding: str,
    snowstorm: str,
    elixir: float = 5.0,
    current_tick: int = 200,
) -> dict:
    return hc.encode_observation_forms(
        deck_names=("HogRider", hero, "Cannon"),
        hand_names=(hero, "HogRider"),
        equipped_evo=(),
        equipped_hero=(hero,),
        own_play_counts={},
        hero_coding=hero_coding,
        snowstorm=snowstorm,
        hero_unit_present=True,
        hero_entity_id=42,
        hero_card_id=26000099,
        current_tick=current_tick,
        elixir=elixir,
    )


def test_generic_ability_gate_bowler_and_archer_queen() -> None:
    # Generic hero: hero_coding="on" enables ability state with snowstorm off.
    bowler = _forms("Bowler", hero_coding="on", snowstorm="off")
    states = bowler["ability_runtime_states"]
    assert len(states) == 1
    assert states[0]["ability_id"] == "BowlerHeroAbility"
    assert states[0]["elixir_cost"] == 2.0
    assert states[0]["attributes"]["single_use"] is True

    # Bowler below cost -> no state.
    assert _forms("Bowler", hero_coding="on", snowstorm="off", elixir=1.99)[
        "ability_runtime_states"
    ] == []

    # ArcherQueen normalized name and 1.0 elixir cost, snowstorm off.
    aq = _forms("ArcherQueen", hero_coding="on", snowstorm="off", elixir=1.0)
    states = aq["ability_runtime_states"]
    assert len(states) == 1
    assert states[0]["ability_id"] == "ArcherQueenRapid"
    assert states[0]["elixir_cost"] == 1.0
    assert _forms("ArcherQueen", hero_coding="on", snowstorm="off", elixir=0.99)[
        "ability_runtime_states"
    ] == []

    # Historical default (both flags off) still produces no ability state.
    assert _forms("Bowler", hero_coding="off", snowstorm="off")[
        "ability_runtime_states"
    ] == []


def test_ice_golemite_snowstorm_gate_and_unsupported_heroes() -> None:
    # IceGolemite still requires snowstorm="on" even with hero_coding="on".
    assert _forms("IceGolemite", hero_coding="on", snowstorm="off")[
        "ability_runtime_states"
    ] == []
    ig = _forms("IceGolemite", hero_coding="on", snowstorm="on")
    assert len(ig["ability_runtime_states"]) == 1
    assert ig["ability_runtime_states"][0]["ability_id"] == "IceGolemiteHero_Ability"
    assert ig["ability_runtime_states"][0]["elixir_cost"] == 2.0

    # snowstorm="on" is also an effective enable for IceGolemite alone.
    ig2 = _forms("IceGolemite", hero_coding="off", snowstorm="on")
    assert len(ig2["ability_runtime_states"]) == 1
    assert ig2["ability_runtime_states"][0]["ability_id"] == "IceGolemiteHero_Ability"

    # Unsupported and unknown heroes never fabricate state even with both on.
    assert _forms("GoldenKnight", hero_coding="on", snowstorm="on")[
        "ability_runtime_states"
    ] == []
    assert _forms("NotARealHero", hero_coding="on", snowstorm="on")[
        "ability_runtime_states"
    ] == []


def _wizard_spec() -> dict:
    return {
        "seed": 61000,
        "seat": 0,
        "opp_style": "v80_050",
        "opp_ckpt": "/tmp/fake_opp.pt",
        "opp_gate": 0.5,
        "deck": [
            "AngryBarbarians", "BarbLog", "BattleRam", "GiantSkeleton",
            "MiniSparkys", "Vines", "WitchMother", "Wizard",
        ],
        "opp_archetype": "Bridge Spam / Pekka",
        "decision_ms": 500,
        "evolved": ["AngryBarbarians", "BattleRam"],
        "heroes": ["Wizard"],
    }


def test_task_and_cli_defaults_are_backward_compatible() -> None:
    args = lpe.build_arg_parser().parse_args(["--out", "/tmp/x"])
    assert args.abilities == "off"
    assert args.bridge == "subprocess"
    assert args.hero_coding == "off"
    assert args.snowstorm == "off"

    spec = _wizard_spec()
    task = lpe._build_task(spec, "base", "/tmp/fake_me.pt")
    assert task["hero_coding"] == "off"
    assert task["snowstorm"] == "off"
    assert task["abilities"] == "off"
    assert task["bridge"] == "subprocess"
    assert task["enable_hero_abilities"] is False
    assert task["me_evolved"] == list(HOG26_HERO_IG.evolved)
    assert task["me_heroes"] == list(HOG26_HERO_IG.heroes)
    assert task["opp_evolved"] == spec["evolved"]
    assert task["opp_heroes"] == spec["heroes"]


def test_run_propagates_both_abilities_and_forms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = _wizard_spec()
    pool_path = tmp_path / "pool.json"
    pool_path.write_text(json.dumps([spec]), encoding="utf-8")
    captured: list[dict] = []

    def fake_run_one(task: dict) -> dict:
        captured.append(dict(task))
        row = lpe._new_row(task)
        row.update({
            "win": 1,
            "ticks": 100,
            "game_over": True,
            "me_ability_emits": 1,
            "opp_ability_emits": 0,
            "me_ability_presses": 1,
            "opp_ability_presses": 0,
            "me_ability_elixir_debited": 2.0,
            "opp_ability_elixir_debited": 0.0,
            "proof_counters": {
                "me": {
                    "total_ability_presses": 1,
                    "ability_presses_by_card": {"IceGolemite": 1},
                    "ability_elixir_debited": 2.0,
                },
                "opp": {
                    "total_ability_presses": 0,
                    "ability_presses_by_card": {},
                    "ability_elixir_debited": 0.0,
                },
            },
        })
        return row

    monkeypatch.setattr(lpe, "_run_one", fake_run_one)
    out_dir = tmp_path / "out"
    args = lpe.build_arg_parser().parse_args([
        "--pool", str(pool_path),
        "--n", "1",
        "--seed-base", str(spec["seed"]),
        "--limit", "1",
        "--workers", "1",
        "--ckpt", str(tmp_path / "fake_me.pt"),
        "--abilities", "both",
        "--bridge", "inprocess",
        "--out", str(out_dir),
    ])
    code, summary = lpe.run(args)
    assert code == 0
    assert len(captured) == 1
    task = captured[0]
    assert task["abilities"] == "both"
    assert task["bridge"] == "inprocess"
    assert task["hero_coding"] == "on"
    assert task["snowstorm"] == "on"
    assert task["enable_hero_abilities"] is True
    assert task["me_evolved"] == list(HOG26_HERO_IG.evolved)
    assert task["me_heroes"] == list(HOG26_HERO_IG.heroes)
    assert task["opp_evolved"] == spec["evolved"]
    assert task["opp_heroes"] == spec["heroes"]
    assert task["device"] == "cpu"

    assert summary["config"]["abilities"] == "both"
    assert summary["config"]["bridge"] == "inprocess"
    assert summary["config"]["hero_coding"] == "on"
    assert summary["config"]["snowstorm"] == "on"
    assert summary["abilities"]["me_ability_emits"] == 1
    assert summary["abilities"]["me_ability_presses"] == 1
    assert summary["abilities"]["me_ability_elixir_debited"] == 2.0
    assert summary["abilities"]["games_with_any_ability"] == 1
    report = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "abilities=both" in report
    assert "bridge=inprocess" in report
    assert "Ability activity:" in report
    assert "InProcessBridgeV2" in report


def test_inprocess_both_abilities_smoke_on_accurate_gym() -> None:
    if not R3_CKPT.is_file() or not Path(lp.V80_CKPT).is_file():
        pytest.skip("r3/v80 checkpoint or firstlight refs not available")
    if POOL_V2.is_file():
        spec = json.loads(POOL_V2.read_text(encoding="utf-8"))[0]
    else:
        spec = lp.build_live_specs(1, seed_base=60000)[0]
    task = lpe._build_task(spec, "base", str(R3_CKPT))
    task.update({
        "gym": "accurate",
        "hero_coding": "on",
        "snowstorm": "on",
        "abilities": "both",
        "bridge": "inprocess",
        "device": "cpu",
        "enable_hero_abilities": True,
        "max_steps": 10,  # short 5s-game smoke; full eval uses 630 steps
    })
    row = lpe._run_one(task)
    assert row["error"] is None, row["error"]
    assert row["ticks"] > 0
    assert row["proof_counters"]["me"] is not None
    assert row["proof_counters"]["opp"] is not None
    assert row["me_ability_emits"] >= 0
    assert row["opp_ability_emits"] >= 0
    assert row["me_ability_presses"] == row["proof_counters"]["me"]["total_ability_presses"]
    assert row["opp_ability_presses"] == row["proof_counters"]["opp"]["total_ability_presses"]
