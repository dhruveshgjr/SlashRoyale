"""Task 5: Calibrate an honest sim gate by handicapping v80 red seat.

Read-only on all existing checkpoints. No training, no edits to existing files.

Usage:
    .venv/bin/python -m hog26.diag_red_handicap --workers 6
"""

from __future__ import annotations

import argparse
import atexit
import concurrent.futures
import contextlib
import io
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from hog26.diag_matchup_profile import classify_archetype
from hog26.eval_league4 import V80_CKPT, _enc_action, _tower_hp_sum, build_suite
from hog26.firstlight_bridge import FirstLightBridge
from hog26.fl_tournament import state_to_frame
from hog26.league4_sim import (
    DEFAULT_CLIENT,
    DEFAULT_COMMAND_DELAY_TICKS,
    HOG26_HERO_IG,
    LEAGUE4_BOSS_DECKS,
    DeckSpec,
    make_league4_env,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHAMP = str(ROOT / "artifacts" / "Everlight_stageC3_tight" / "upd_012.pt")
DEFAULT_OUT = ROOT / "artifacts" / "diag_transfer_l4" / "red_handicap.json"
TASK3_JSON = ROOT / "artifacts" / "diag_transfer_l4" / "matchup_profile.json"
LIVE_TARGET_WR = 0.486
LOSS_DRIVER_ARCHS = ("Goblin Drill", "Graveyard", "Log Bait", "Sparky", "Giant Beatdown")
BASE_TOWER_HP = (4824, 3052, 3052)
BASE_ELIXIR_MILLI = 6000
BASE_CARD_LEVEL = 11

# Exact sweep specs: 3 native per-player knobs x 3 levels (small / medium / large).
SWEEP_SPECS: dict[str, list[tuple[str, float]]] = {
    "start_elixir": [("+1", 1.0), ("+2", 2.0), ("+3", 3.0)],
    "tower_hp": [("x1.2", 1.2), ("x1.5", 1.5), ("x2.0", 2.0)],
    "card_levels": [("+1", 1.0), ("+2", 2.0), ("+3", 3.0)],
}

_POOL: dict[tuple[str, float, int], FirstLightBridge] = {}


def _cleanup() -> None:
    for b in _POOL.values():
        try:
            b.close()
        except Exception:
            pass
    _POOL.clear()


atexit.register(_cleanup)


def _get_bridge(ckpt: str, gate_bias: float, seat: int) -> FirstLightBridge:
    key = (ckpt, float(gate_bias), int(seat))
    if key not in _POOL:
        _POOL[key] = FirstLightBridge(
            ckpt, team=seat, gate_bias=float(gate_bias),
            anti_leak_ticks=40, bridge_defense_ticks=0, counter_efficiency=False,
        )
    return _POOL[key]


def _wilson90(w: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    z = 1.6449
    p = w / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / d
    return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


def _make_handicap_mutator(base_mutator: Any, red_seat: int, h_type: str, h_val: float) -> Any:
    from royalegym.env import StateMutator
    from royalegym.protocol import MatchSetup, ShuffleMode

    class _HandicapMutator(StateMutator):
        def __init__(self) -> None:
            self.shuffle = ShuffleMode.NONE

        def config(self) -> dict[str, object]:
            out = dict(base_mutator.config())
            out["handicap"] = {"type": h_type, "value": h_val, "red_seat": red_seat}
            return out

        def build(self, rng: Any, cards: Any) -> MatchSetup:
            base_mutator.shuffle = self.shuffle
            setup = base_mutator.build(rng, cards)
            elixir_milli = None
            tower_hp = None
            levels = None
            if h_type == "start_elixir":
                elixir_milli = [BASE_ELIXIR_MILLI, BASE_ELIXIR_MILLI]
                elixir_milli[red_seat] = min(10000, BASE_ELIXIR_MILLI + int(round(h_val * 1000)))
            elif h_type == "tower_hp":
                tower_hp = [list(BASE_TOWER_HP), list(BASE_TOWER_HP)]
                tower_hp[red_seat] = [int(round(hp * h_val)) for hp in BASE_TOWER_HP]
            elif h_type == "card_levels":
                lv_red = min(16, BASE_CARD_LEVEL + int(round(h_val)))
                levels = [[BASE_CARD_LEVEL] * 8, [BASE_CARD_LEVEL] * 8]
                levels[red_seat] = [lv_red] * 8
            return MatchSetup(
                decks=setup.decks,
                shuffle=int(setup.shuffle),
                start_tick=setup.start_tick,
                elixir_milli=elixir_milli,
                tower_hp=tower_hp,
                spawns=setup.spawns,
                crowns_from_destroyed_towers=setup.crowns_from_destroyed_towers,
                forms=setup.forms,
                levels=levels,
                tower_levels=setup.tower_levels,
            )

    return _HandicapMutator()


def _run_game(task: dict[str, Any]) -> dict[str, Any]:
    champ_ckpt = str(task["champ_ckpt"])
    seat = int(task["seat"])
    opp_seat = 1 - seat
    opp_bias = float(task["opp_bias"])
    boss_name = str(task["deck"])
    boss_spec: DeckSpec = LEAGUE4_BOSS_DECKS[boss_name]
    blue_deck = HOG26_HERO_IG if seat == 0 else boss_spec
    red_deck = boss_spec if seat == 0 else HOG26_HERO_IG
    decision_ms = int(task["decision_ms"])
    client = str(task["client"])
    h_type = str(task["h_type"])
    h_val = float(task["h_val"])
    max_steps = int(math.ceil(315_000 / decision_ms))

    env = make_league4_env(
        blue_deck,
        red_deck,
        client=client,
        command_delay_ticks=DEFAULT_COMMAND_DELAY_TICKS,
        decision_ms=decision_ms,
    )
    env.state_mutator = _make_handicap_mutator(env.state_mutator, opp_seat, h_type, h_val)
    env.reset(seed=int(task["seed"]))

    me = _get_bridge(champ_ckpt, 0.50, seat)
    opp = _get_bridge(V80_CKPT, opp_bias, opp_seat)

    el_sum = 0.0
    ticks_total = 0
    hp0_me = hp0_opp = None

    with contextlib.redirect_stdout(io.StringIO()):
        me.reset()
        opp.reset()
        for _ in range(max_steps):
            st = env.battle_state
            if hp0_me is None:
                hp0_me = _tower_hp_sum(st, seat)
                hp0_opp = _tower_hp_sum(st, opp_seat)
            if st.game_over:
                break
            fr_me = state_to_frame(env, st, seat)
            fr_opp = state_to_frame(env, st, opp_seat)
            if st.tick >= 120:
                ticks_total += 1
                el_sum += float(st.players[seat].elixir_milli) / 1000.0
            pm = me.step(fr_me)
            po = opp.step(fr_opp)
            am = _enc_action(env, pm, seat)
            ao = _enc_action(env, po, opp_seat)
            if pm is not None:
                me.sent(True)
            if po is not None:
                opp.sent(True)
            env.step({"blue": am, "red": ao} if seat == 0 else {"blue": ao, "red": am})

        st = env.battle_state
        hp1_me = _tower_hp_sum(st, seat)
        hp1_opp = _tower_hp_sum(st, opp_seat)
        net_dmg = ((hp0_opp or 0) - hp1_opp) - ((hp0_me or 0) - hp1_me)
        win = 1 if (st.game_over and int(st.winner) == seat) else 0

    return {
        "tag": task["tag"],
        "deck": boss_name,
        "archetype": classify_archetype(boss_spec.cards),
        "win": win,
        "net_dmg": int(net_dmg),
        "avg_el": round(el_sum / max(1, ticks_total), 3),
        "real_ot": int(st.tick) > 3620,
    }


def _summarize(label: str, h_type: str, level_name: str, rows: list[dict[str, Any]], t3_loss_vec: dict[str, float]) -> dict[str, Any]:
    n = len(rows)
    w = sum(r["win"] for r in rows)
    wr = w / max(1, n)
    by_a: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_a[r["archetype"]].append(r)
    loss_vec = {
        a: round(sum(x["win"] for x in by_a[a]) / max(1, len(by_a[a])), 4)
        for a in LOSS_DRIVER_ARCHS if a in by_a
    }
    max_shift_pp = max(
        (abs(loss_vec[a] - t3_loss_vec[a]) * 100.0 for a in loss_vec if a in t3_loss_vec),
        default=0.0,
    )
    return {
        "label": label,
        "handicap_type": h_type,
        "level": level_name,
        "n_games": n,
        "wins": w,
        "losses": n - w,
        "wr": round(wr, 4),
        "ci90": list(_wilson90(w, n)),
        "abs_err_vs_live_pp": round(abs(wr - LIVE_TARGET_WR) * 100.0, 2),
        "gap_vs_live_pp": round((wr - LIVE_TARGET_WR) * 100.0, 2),
        "avg_el_blue": round(sum(r["avg_el"] for r in rows) / max(1, n), 3),
        "net_dmg_blue": round(sum(r["net_dmg"] for r in rows) / max(1, n), 1),
        "ot_count": sum(1 for r in rows if r["real_ot"]),
        "loss_driver_wr_vector": loss_vec,
        "max_loss_driver_shift_vs_t3_pp": round(max_shift_pp, 2),
    }


def _load_t3_loss_vec() -> dict[str, float]:
    if not TASK3_JSON.exists():
        return {}
    t3 = json.loads(TASK3_JSON.read_text(encoding="utf-8"))
    by_a: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in t3.get("by_boss_deck", {}).get("decks", []):
        by_a[d["archetype"]].append(d)
    return {
        a: round(sum(x["wins"] for x in by_a[a]) / max(1, sum(x["n_games"] for x in by_a[a])), 4)
        for a in LOSS_DRIVER_ARCHS if a in by_a
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--champ", default=DEFAULT_CHAMP)
    ap.add_argument("--seed-base", type=int, default=12000)
    ap.add_argument("--decision-ms", type=int, default=500)
    ap.add_argument("--client", default=DEFAULT_CLIENT)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    champ_abs = str(Path(args.champ).resolve())
    t3_loss_vec = _load_t3_loss_vec()

    knobs = {
        "MatchSetup.elixir_milli": {"default": [6000, 6000], "per_player": True, "used_as": "start_elixir"},
        "MatchSetup.tower_hp": {"default": [list(BASE_TOWER_HP), list(BASE_TOWER_HP)], "per_player": True, "used_as": "tower_hp"},
        "MatchSetup.levels": {"default": None, "note": "engine level 11", "per_player": True, "used_as": "card_levels"},
        "MatchSetup.tower_levels": {"default": None, "per_player": True, "used_as": "not swept (covered by tower_hp)"},
        "ClashParallelEnv.command_delay_ticks": {"default": 20, "per_player": True, "note": "accepts (blue, red) tuple"},
        "elixir_rate_multiplier": {"found": False},
        "damage_multiplier": {"found": False, "note": "scaled via MatchSetup.levels"},
    }

    # Step 2: Sweep 3 knobs x 3 levels x 32 games = 288 games
    suite32 = build_suite(seed_base=int(args.seed_base), decision_ms=int(args.decision_ms))
    sweep_tasks: list[dict[str, Any]] = []
    for h_type, levels in SWEEP_SPECS.items():
        for level_name, h_val in levels:
            tag = f"{h_type}::{level_name}"
            for spec in suite32:
                sweep_tasks.append({
                    "tag": tag,
                    "champ_ckpt": champ_abs,
                    "seat": int(spec["seat"]),
                    "opp_bias": float(spec["opp_bias"]),
                    "deck": str(spec["deck"]),
                    "seed": int(spec["seed"]),
                    "decision_ms": int(args.decision_ms),
                    "client": args.client,
                    "h_type": h_type,
                    "h_val": h_val,
                })

    print(f"=== STEP 2: Running {len(sweep_tasks)} sweep games ({args.workers} workers) ===", flush=True)
    by_tag: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        for i, r in enumerate(ex.map(_run_game, sweep_tasks), 1):
            by_tag[r["tag"]].append(r)
            if i % 32 == 0 or i == len(sweep_tasks):
                print(f"  sweep progress {i}/{len(sweep_tasks)} ({time.monotonic() - t0:.1f}s)", flush=True)

    sweep_out: dict[str, list[dict[str, Any]]] = {}
    best_per_type: dict[str, tuple[str, float, dict[str, Any]]] = {}
    for h_type, levels in SWEEP_SPECS.items():
        rows_type = []
        for level_name, h_val in levels:
            tag = f"{h_type}::{level_name}"
            s = _summarize(tag, h_type, level_name, by_tag[tag], t3_loss_vec)
            rows_type.append(s)
        sweep_out[h_type] = rows_type
        best_s = min(rows_type, key=lambda x: x["abs_err_vs_live_pp"])
        best_val = dict(levels)[best_s["level"]]
        best_per_type[h_type] = (best_s["level"], best_val, best_s)

    # Step 3: 64-game calibrated run for the best level of each handicap type
    suite64 = build_suite(seed_base=int(args.seed_base), decision_ms=int(args.decision_ms)) + build_suite(
        seed_base=int(args.seed_base) + 1000, decision_ms=int(args.decision_ms)
    )
    cal_tasks: list[dict[str, Any]] = []
    for h_type, (level_name, h_val, _bs) in best_per_type.items():
        tag = f"cal64::{h_type}::{level_name}"
        for spec in suite64:
            cal_tasks.append({
                "tag": tag,
                "champ_ckpt": champ_abs,
                "seat": int(spec["seat"]),
                "opp_bias": float(spec["opp_bias"]),
                "deck": str(spec["deck"]),
                "seed": int(spec["seed"]),
                "decision_ms": int(args.decision_ms),
                "client": args.client,
                "h_type": h_type,
                "h_val": h_val,
            })

    print(f"=== STEP 3: Running {len(cal_tasks)} calibrated 64-game checks ({args.workers} workers) ===", flush=True)
    cal_by_tag: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        for i, r in enumerate(ex.map(_run_game, cal_tasks), 1):
            cal_by_tag[r["tag"]].append(r)
            if i % 32 == 0 or i == len(cal_tasks):
                print(f"  cal64 progress {i}/{len(cal_tasks)} ({time.monotonic() - t0:.1f}s)", flush=True)

    calibrated_runs: list[dict[str, Any]] = []
    for h_type, (level_name, _h_val, _bs) in best_per_type.items():
        tag = f"cal64::{h_type}::{level_name}"
        s = _summarize(tag, h_type, level_name, cal_by_tag[tag], t3_loss_vec)
        s["calibrated"] = bool(0.43 <= s["wr"] <= 0.53 and s["max_loss_driver_shift_vs_t3_pp"] <= 15.0)
        calibrated_runs.append(s)

    best_cal = min(calibrated_runs, key=lambda x: x["abs_err_vs_live_pp"])
    calibrates = bool(best_cal["calibrated"])
    note = (
        f"Max loss-driver shift vs Task 3 is {best_cal['max_loss_driver_shift_vs_t3_pp']:.1f} pp (>15pp): handicap shifts the mean, not strictly the live loss pattern."
        if best_cal["max_loss_driver_shift_vs_t3_pp"] > 15.0
        else f"Max loss-driver shift vs Task 3 is {best_cal['max_loss_driver_shift_vs_t3_pp']:.1f} pp (within 15pp)."
    )

    verdicts = {
        "best_handicap": f"{best_cal['handicap_type']} {best_cal['level']} (calibrated_WR={best_cal['wr']*100:.1f}%, abs_err={best_cal['abs_err_vs_live_pp']:.2f} pp)",
        "handicap_calibrates": calibrates,
        "recommended_gate": (
            f"v80 + {best_cal['handicap_type']} {best_cal['level']}"
            if calibrates
            else "build_red_seat_from_live_bc"
        ),
        "note": note,
    }

    report = {
        "task3_loss_driver_wr_vector": t3_loss_vec,
        "handicap_knobs": knobs,
        "sweep": sweep_out,
        "calibrated_runs": calibrated_runs,
        "verdicts": verdicts,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path} in {time.monotonic() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
