"""Task 20 Stage A/B paired-seed sim screen (no training, no live play).

Paired design: every arm faces the *identical* spec list (same seeds, seats,
opponent styles and boss decks per seed).  Opponent styles are multi-style:
v80 @0.50, v80 @0.80, BS exploiter (Pekka-bridge deck), BS exploiter
(ram/EWiz/hut deck) — never v80-only.  Per-style WR is reported alongside
pooled WR.

Baseline anchor (pre-registered): r3 @ gate 0.5 / anti-leak 40 /
commit-sync OFF / OT-phase OFF / hero OFF.  The OT fix is unconditional in
the current bridge, so OT-off arms restore the pre-19.3 phase rule in
subclass (the same trick the 19.6 regression used).

Metrics per arm: WR + Wilson90 (pooled and per opponent style), act-rate,
low-elixir (<3) action TV-distance vs baseline, net HP/game, refusal rate
(structurally 0 in-sim: sent(True) is assumed — labelled, not a live
estimate), step latency p99.  Every run writes a run_config.json sidecar.

Usage:
    .venv/bin/python -m hog26.task20_screen --smoke --workers 5
    caffeinate -i .venv/bin/python -m hog26.task20_screen --n 100 --workers 5
    caffeinate -i .venv/bin/python -m hog26.task20_screen --n 300 \
        --arms A1_commit_sync,A2_ot,A3_both --out-dir artifacts/task20_stageB
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import io
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from hog26.firstlight_bridge import FirstLightBridge, write_run_config_json
from hog26.fl_tournament import state_to_frame
from hog26.league4_sim import (
    DEFAULT_CLIENT,
    HOG26_HERO_IG,
    LEAGUE4_BOSS_DECKS,
    DeckSpec,
    make_league4_env,
)
from hog26.synced_firstlight_bridge import SyncedFirstLightBridge

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT
R3_CKPT = str(REPO / "artifacts/Everlight_blue_league_r3/best_blue.pt")
R2_CKPT = str(REPO / "artifacts/Everlight_blue_league_r2/best_blue.pt")
V80_CKPT = str(REPO / "refs/FirstLight_CR_yes_delay/checkpoints/Everlight/v15-general-il100-kl5e-2-v80.pt")
BS_PEKKACkpt = str(REPO / "artifacts/Everlight_red_exploiters_bs/l4_pekka_bridge/best_red.pt")
BS_RAM_CKPT = str(REPO / "artifacts/Everlight_red_exploiters_bs/l4_ram_ewiz_hut/best_red.pt")
ALL_DECKS = list(LEAGUE4_BOSS_DECKS.keys())

# Task 20E styles must include Drill, LavaHound, Siege, BS/PEKKA, GY, boss,
# v80@.5/.8.  Lava/Siege decks are the exact 8-card decks decoded from live
# Stage C frames (artifacts/live_eval_40.json); heroes/evolved unknown live,
# so forms are all-zero (deck identity by cards is the style signal).
CUSTOM_DECKS: dict[str, DeckSpec] = {
    "lava_live": DeckSpec(name="lava_live",
                          cards=("Zap", "MegaMinion", "BabyDragon", "Fireball",
                                   "MinionGiant", "Barbarians", "Tombstone", "LavaHound")),
    "siege_live": DeckSpec(name="siege_live",
                           cards=("Mortar", "SkeletonKing", "SkeletonBalloon", "Rascals",
                                    "BlowdartGoblin", "Fireball", "BarbLog", "GoblinGang")),
}

# Opponent styles: (style name, checkpoint, gate_bias, fixed deck or None)
OPP_STYLES = [
    ("v80_050", V80_CKPT, 0.50, None),
    ("v80_080", V80_CKPT, 0.80, None),
    ("bs_pekka", BS_PEKKACkpt, 0.50, "l4_pekka_bridge"),
    ("bs_ram", BS_RAM_CKPT, 0.50, "l4_ram_ewiz_hut"),
    ("drill", V80_CKPT, 0.50, "l4_goblin_drill"),
    ("lava", V80_CKPT, 0.50, "lava_live"),
    ("siege", V80_CKPT, 0.50, "siege_live"),
    ("graveyard", V80_CKPT, 0.50, "l4_gy_huts_poison"),
]
OPP_BY_NAME = {s[0]: s for s in OPP_STYLES}


class _OldPhaseBridge:
    """Pre-19.3 phase rule mixin (frame.overtime only; never set live/sim)."""

    def _phase_at(self, frame):  # type: ignore[override]
        return "overtime" if getattr(frame, "overtime", False) else "regulation"


class OldPhaseFirstLightBridge(_OldPhaseBridge, FirstLightBridge):
    pass


class OldPhaseSyncedBridge(_OldPhaseBridge, SyncedFirstLightBridge):
    pass


def arm_configs() -> dict[str, dict[str, Any]]:
    """Stage A arms.  `ot_off` restores the pre-19.3 phase rule (baseline anchor)."""
    base = dict(ckpt=R3_CKPT, kind="stock", ot_off=True, gate_bias=0.50,
                sample=False, anti_leak_ticks=40, hero_coding="off",
                enable_hero_abilities=False, tapper=False, ot_gate_bias=None)
    return {
        "baseline": dict(base),
        "A1_commit_sync": dict(base, kind="synced"),
        "A2_ot": dict(base, ot_off=False),
        "A3_both": dict(base, kind="synced", ot_off=False),
        "A4_noantileak": dict(base, anti_leak_ticks=0),
        "A5_gate08": dict(base, gate_bias=0.80),
        "A6_sample": dict(base, sample=True),
        "A7_r2_both": dict(base, ckpt=R2_CKPT, kind="synced", ot_off=False),
        "A8_hero_on": dict(base, hero_coding="on"),
        "A9_tapper": dict(base, tapper=True),
        # Task 20D.3 OT-gate-bias sweep on the fixed build (r3 synced, OT on):
        # regulation gate stays 0.5; OT bias varies.
        "OT_m05": dict(base, kind="synced", ot_off=False, ot_gate_bias=-0.5),
        "OT_0": dict(base, kind="synced", ot_off=False, ot_gate_bias=0.0),
        "OT_p05": dict(base, kind="synced", ot_off=False, ot_gate_bias=0.5),
        "OT_p10": dict(base, kind="synced", ot_off=False, ot_gate_bias=1.0),
        "fixed_build": dict(base, kind="synced", ot_off=False),
        "fixed_hero": dict(base, kind="synced", ot_off=False, hero_coding="on"),
        "old_build": dict(base),  # explicit alias of baseline (sync OFF, OT OFF)
    }


def build_specs(n: int, seed_base: int = 20000) -> list[dict[str, Any]]:
    """Paired spec list: identical for every arm (seed, seat, style, deck)."""
    specs: list[dict[str, Any]] = []
    for i in range(n):
        style_name, ckpt, gate, fixed_deck = OPP_STYLES[i % len(OPP_STYLES)]
        deck = fixed_deck or ALL_DECKS[(i // len(OPP_STYLES)) % len(ALL_DECKS)]
        specs.append({
            "seed": seed_base + i, "seat": i % 2,
            "opp_style": style_name, "opp_ckpt": ckpt, "opp_gate": gate,
            "deck": deck, "decision_ms": 500,
        })
    return specs


def _make_me_bridge(cfg: dict[str, Any], team: int):
    if cfg["kind"] == "synced":
        cls = OldPhaseSyncedBridge if cfg["ot_off"] else SyncedFirstLightBridge
    else:
        cls = OldPhaseFirstLightBridge if cfg["ot_off"] else FirstLightBridge
    return cls(
        cfg["ckpt"], team=team, gate_bias=cfg["gate_bias"],
        ot_gate_bias=cfg.get("ot_gate_bias"),
        sample=(True if cfg["sample"] else None),
        anti_leak_ticks=cfg["anti_leak_ticks"], bridge_defense_ticks=0,
        hero_coding=cfg["hero_coding"],
        enable_hero_abilities=cfg["enable_hero_abilities"],
    )


def _tower_hp_sum(st: Any, team: int) -> int:
    pls = getattr(st, "players", None) or []
    if 0 <= team < len(pls):
        thp = getattr(pls[team], "tower_hp", None)
        if isinstance(thp, dict):
            return sum(max(0, int(v or 0)) for v in thp.values())
        if isinstance(thp, (list, tuple)):
            return sum(max(0, int(v or 0)) for v in thp)
    total = 0
    for tw in getattr(st, "towers", []) or []:
        if int(getattr(tw, "team", -1)) == team:
            total += max(0, int(getattr(tw, "hp", 0) or 0))
    return total


def _enc(env: Any, play: Any, team_idx: int) -> int:
    if play is None:
        return 0
    button = getattr(play, "button", None)
    if button is not None and bool(getattr(env.action_parser, "ability_buttons", False)):
        return int(env.action_parser.n_tile_actions) + int(button)
    gx, gy = int(play.x) // 1000, int(play.y) // 1000
    if team_idx == 1:
        gx, gy = 17 - gx, 31 - gy
    return int(env.action_parser.encode(int(play.hand_slot), gx, gy))


def run_one(task: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    arm_name, cfg = task[0], task[1]["arm_cfg"]
    spec = task[1]["spec"]
    seat = int(spec["seat"])
    opp_seat = 1 - seat
    boss_spec: DeckSpec = CUSTOM_DECKS.get(str(spec["deck"])) or LEAGUE4_BOSS_DECKS[str(spec["deck"])]
    blue = HOG26_HERO_IG if seat == 0 else boss_spec
    red = boss_spec if seat == 0 else HOG26_HERO_IG
    decision_ms = int(spec.get("decision_ms", 500))
    max_steps = int(math.ceil(315_000 / decision_ms))
    env = make_league4_env(blue, red, client=DEFAULT_CLIENT,
                           command_delay_ticks=20, decision_ms=decision_ms)
    env.reset(seed=int(spec["seed"]))
    tapper = None
    t0 = time.monotonic()
    latencies: list[float] = []
    lt3_hist: Counter = Counter()
    lt3_decisions = 0
    decisions = plays = tapper_fires = 0
    hp0_me = hp0_opp = None
    me = opp = None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            me = _make_me_bridge(cfg, seat)
            opp = FirstLightBridge(spec["opp_ckpt"], team=opp_seat,
                                   gate_bias=float(spec["opp_gate"]),
                                   anti_leak_ticks=40, bridge_defense_ticks=0)
            if cfg.get("tapper"):
                from hog26.hero_ability import HeroAbilityTapper

                tapper = HeroAbilityTapper(
                    {"buttons": {}}, serial="sim", mode="tactical",
                    hero="ice_golem", runner=lambda argv: None, log=lambda msg: None)
                tapper.set_in_battle(True)
            me.reset()
            opp.reset()
            for _ in range(max_steps):
                st = env.battle_state
                if hp0_me is None:
                    hp0_me = _tower_hp_sum(st, seat)
                    hp0_opp = _tower_hp_sum(st, opp_seat)
                if st.game_over:
                    break
                el = float(st.players[seat].elixir_milli) / 1000.0
                fr_me = state_to_frame(env, st, seat)
                fr_opp = state_to_frame(env, st, opp_seat)
                t_step = time.perf_counter()
                p_me = me.step(fr_me)
                latencies.append((time.perf_counter() - t_step) * 1000.0)
                p_opp = opp.step(fr_opp)
                decisions += 1
                a_me = _enc(env, p_me, seat)
                if p_me is not None:
                    cat = str(p_me.card)
                elif tapper is not None:
                    fired, _req = tapper.decide(fr_me, seat)
                    if fired and bool(getattr(env.action_parser, "ability_buttons", False)):
                        # IG ability is button 0 (validate_hero_ability precedent).
                        a_me = int(env.action_parser.n_tile_actions) + 0
                        tapper_fires += 1
                        cat = "ABILITY:IceGolemite"
                    else:
                        cat = "WAIT"
                else:
                    cat = "WAIT"
                if el < 3.0:
                    lt3_decisions += 1
                    lt3_hist[cat] += 1
                if p_me is not None:
                    me.sent(True, p_me)
                    plays += 1
                if p_opp is not None:
                    opp.sent(True, p_opp)
                a_opp = _enc(env, p_opp, opp_seat)
                env.step({"blue": a_me if seat == 0 else a_opp,
                          "red": a_opp if seat == 0 else a_me})
            st = env.battle_state
            hp1_me = _tower_hp_sum(st, seat)
            hp1_opp = _tower_hp_sum(st, opp_seat)
            win = 1 if (st.game_over and int(st.winner) == seat) else 0
            stats_me = {k: int(v) for k, v in (getattr(me, "stats", {}) or {}).items()}
    finally:
        for b in (me, opp):
            if b is not None:
                try:
                    b.close()
                except Exception:
                    pass
    latencies.sort()
    return {
        "arm": arm_name, "seed": int(spec["seed"]), "seat": seat,
        "opp_style": str(spec["opp_style"]), "opp_gate": float(spec["opp_gate"]),
        "deck": str(spec["deck"]), "win": win,
        "ticks": int(st.tick),
        "crowns_ours": int(st.players[seat].crowns),
        "crowns_opp": int(st.players[opp_seat].crowns),
        "net_dmg": int(((hp0_opp or 0) - hp1_opp) - ((hp0_me or 0) - hp1_me)),
        "dmg_dealt": int((hp0_opp or 0) - hp1_opp),
        "dmg_received": int((hp0_me or 0) - hp1_me),
        "decisions": decisions, "plays": plays,
        "act_rate": round(plays / max(1, decisions), 4),
        "lt3_decisions": lt3_decisions, "lt3_hist": dict(lt3_hist),
        "tapper_fires": tapper_fires,
        "lat_p50": round(latencies[len(latencies) // 2], 2) if latencies else 0.0,
        "lat_p99": round(latencies[min(len(latencies) - 1, int(0.99 * len(latencies)))], 2) if latencies else 0.0,
        "latencies_ms": [round(x, 2) for x in latencies],
        "refusals": 0,  # structural in-sim (sent(True) assumed) — not a live estimate
        "bridge_stats": stats_me,
        "seconds": round(time.monotonic() - t0, 1),
    }


def wilson(w: int, n: int, z: float = 1.6448536269514722) -> tuple[float, float]:
    """Wilson score interval (default 90% for Task 20 screen)."""
    if n == 0:
        return (0.0, 0.0)
    p = w / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(max(0.0, p * (1.0 - p) / n + z * z / (4.0 * n * n))) / d
    return (round(100.0 * (c - h), 1), round(100.0 * (c + h), 1))


def _tv_distance(hist_a: Counter, hist_b: Counter) -> float:
    na, nb = sum(hist_a.values()), sum(hist_b.values())
    if na == 0 or nb == 0:
        return 0.0
    keys = set(hist_a) | set(hist_b)
    return round(0.5 * sum(abs(hist_a.get(k, 0) / na - hist_b.get(k, 0) / nb) for k in keys), 4)


def _task_key(arm: str, spec_or_row: dict[str, Any]) -> tuple:
    return (str(arm), int(spec_or_row["seed"]), int(spec_or_row["seat"]),
            str(spec_or_row["opp_style"]), str(spec_or_row["deck"]))


def load_checkpoint_rows(path: Path) -> list[dict[str, Any]]:
    """Load rows.jsonl checkpoint (tolerates a truncated final line)."""
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break  # crash mid-write: keep everything before it
    return rows


def filter_pending(tasks: list, done: set[tuple]) -> list:
    """Drop tasks already present in a checkpoint (resume support)."""
    return [t for t in tasks if _task_key(t[0], t[1]["spec"]) not in done]


def summarize(rows: list[dict[str, Any]], arm_order: list[str]) -> dict[str, Any]:
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_arm[str(r["arm"])].append(r)
    base_lt3: Counter = Counter()
    for r in by_arm.get("baseline", []):
        base_lt3.update({k: int(v) for k, v in r.get("lt3_hist", {}).items()})
    out: dict[str, Any] = {}
    for arm in arm_order:
        rs = by_arm.get(arm, [])
        n = len(rs)
        w = sum(int(r["win"]) for r in rs)
        styles: dict[str, Any] = {}
        for style in sorted({str(r["opp_style"]) for r in rs}):
            srs = [r for r in rs if str(r["opp_style"]) == style]
            sw = sum(int(r["win"]) for r in srs)
            styles[style] = {
                "games": len(srs), "wins": sw,
                "wr_pct": round(100.0 * sw / max(1, len(srs)), 1),
                "ci90": list(wilson(sw, len(srs))),
            }
        lt3: Counter = Counter()
        for r in rs:
            lt3.update({k: int(v) for k, v in r.get("lt3_hist", {}).items()})
        lat: list[float] = []
        for r in rs:
            lat.extend(r.get("latencies_ms", []))
        lat.sort()
        dec = sum(int(r["decisions"]) for r in rs)
        out[arm] = {
            "games": n, "wins": w,
            "wr_pct": round(100.0 * w / max(1, n), 1),
            "ci90": list(wilson(w, n)),
            "by_style": styles,
            "act_rate": round(sum(int(r["plays"]) for r in rs) / max(1, dec), 4),
            "lt3_tv_vs_baseline": _tv_distance(base_lt3, lt3) if arm != "baseline" else 0.0,
            "lt3_hist": dict(lt3),
            "net_hp_per_g": round(sum(int(r["net_dmg"]) for r in rs) / max(1, n), 1),
            "refusals_total": sum(int(r.get("refusals", 0)) for r in rs),
            "refusal_rate_note": "structural 0 in-sim (sent(True) assumed)",
            "tapper_fires": sum(int(r.get("tapper_fires", 0)) for r in rs),
            "latency_p50_ms": round(lat[len(lat) // 2], 2) if lat else None,
            "latency_p99_ms": round(lat[min(len(lat) - 1, int(0.99 * len(lat)))], 2) if lat else None,
            "by_deck": {d: f"{sum(int(r['win']) for r in rs if r['deck'] == d)}W-{sum(1 for r in rs if r['deck'] == d) - sum(int(r['win']) for r in rs if r['deck'] == d)}L"
                        for d in sorted({str(r['deck']) for r in rs})},
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="task20_screen")
    ap.add_argument("--n", type=int, default=100, help="paired seeds per arm")
    ap.add_argument("--arms", default="", help="comma list (default: all Stage A arms)")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--seed-base", type=int, default=20000)
    ap.add_argument("--decision-ms", type=int, default=500)
    ap.add_argument("--out-dir", default="artifacts/task20_stageA")
    ap.add_argument("--smoke", action="store_true", help="tiny run (n=2, 2 arms) to verify plumbing")
    args = ap.parse_args(argv)
    n = 2 if args.smoke else int(args.n)
    cfgs = arm_configs()
    arm_order = ([a.strip() for a in args.arms.split(",") if a.strip()]
                 if args.arms else list(cfgs.keys()))
    if args.smoke:
        arm_order = [a for a in ("baseline", "A3_both") if a in arm_order] or arm_order[:2]
    unknown = [a for a in arm_order if a not in cfgs]
    if unknown:
        print(f"unknown arm(s): {unknown}; choose from {sorted(cfgs)}")
        return 2
    specs = build_specs(n, seed_base=args.seed_base)
    for s in specs:
        s["decision_ms"] = args.decision_ms
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    from hog26.live_run_manifest import sha256_file

    def _git(*a: str) -> str:
        import subprocess

        try:
            return subprocess.run(["git", *a], cwd=str(ROOT), capture_output=True,
                                  text=True, timeout=60).stdout.strip()
        except Exception:
            return ""

    import hashlib as _hashlib

    _git_head = _git("rev-parse", "HEAD")
    _git_diff_sha = _hashlib.sha256(_git("diff").encode()).hexdigest()[:16]

    run_config = {
        "task": "20-stageA" if not args.smoke else "20-smoke",
        "n_per_arm": n, "seed_base": args.seed_base, "decision_ms": args.decision_ms,
        "workers": args.workers, "arms": arm_order,
        "arm_configs": {a: cfgs[a] for a in arm_order},
        "opp_styles": [{"style": s[0], "ckpt": s[1], "gate": s[2], "deck": s[3]} for s in OPP_STYLES],
        "checkpoints_sha256": {
            p: sha256_file(p) for p in
            sorted({R3_CKPT, R2_CKPT, V80_CKPT, BS_PEKKACkpt, BS_RAM_CKPT})},
        "client": DEFAULT_CLIENT, "command_delay_ticks": 20,
        "git_head": _git_head, "git_diff_sha16": _git_diff_sha,
        "note": "refusals structural 0 in-sim; OT-off arms restore pre-19.3 phase in subclass",
    }
    sidecar = write_run_config_json(out_dir / "run_config.json", run_config)
    # Resume checkpointing (Overnight #2 P0): rows.jsonl is appended per game;
    # a restart with identical arms/n/seed-base reuses completed rows instead
    # of losing the whole batch (previous chain lost 35 min to a restart).
    ckpt_path = out_dir / "rows.jsonl"
    rows = load_checkpoint_rows(ckpt_path)
    _cfg_fp = {"arms": arm_order, "n": n, "seed_base": args.seed_base,
               "decision_ms": args.decision_ms}
    _fp_path = out_dir / "rows_fingerprint.json"
    if rows and _fp_path.is_file():
        try:
            _prev_fp = json.loads(_fp_path.read_text(encoding="utf-8"))
        except Exception:
            _prev_fp = None
        if _prev_fp != _cfg_fp:
            _stale = out_dir / f"rows_stale_{int(time.time())}.jsonl"
            ckpt_path.replace(_stale)
            rows = []
            print(f"task20_screen: checkpoint fingerprint mismatch; archived to {_stale}", flush=True)
    if rows:
        _fp_path.write_text(json.dumps(_cfg_fp, indent=2) + "\n", encoding="utf-8")
    done = {_task_key(str(r["arm"]), r) for r in rows}
    all_tasks = [(arm, {"arm_cfg": cfgs[arm], "spec": spec}) for arm in arm_order for spec in specs]
    tasks = filter_pending(all_tasks, done)
    print(f"task20_screen: {len(arm_order)} arms x {n} paired seeds = {len(all_tasks)} games; "
          f"resumed={len(rows)} pending={len(tasks)}; sidecar={sidecar}", flush=True)
    t0 = time.monotonic()
    total = len(all_tasks)

    def _record(r: dict[str, Any]) -> None:
        rows.append(r)
        with ckpt_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(r) + "\n")
            fh.flush()

    if args.workers and args.workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, r in enumerate(ex.map(run_one, tasks, chunksize=1), 1):
                _record(r)
                done_n = len(done) + i
                if i % 25 == 0 or i == len(tasks):
                    print(f"  progress {done_n}/{total} ({time.monotonic() - t0:.0f}s) last={r['arm']} seed={r['seed']} w={r['win']}", flush=True)
    else:
        for i, t in enumerate(tasks, 1):
            r = run_one(t)
            _record(r)
            print(f"  [{len(done) + i}/{total}] {r['arm']} seed={r['seed']} win={r['win']} plays={r['plays']}", flush=True)
    summary = summarize(rows, arm_order)
    payload = {"run_config": run_config, "summary": summary, "rows": rows,
               "elapsed_s": round(time.monotonic() - t0, 1)}
    out_path = out_dir / "report.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n{'arm':16s} {'WR':>6s} {'CI90':>16s} {'act':>6s} {'lt3TV':>6s} {'netHP/g':>9s} {'p99ms':>7s}")
    for arm in arm_order:
        s = summary[arm]
        print(f"{arm:16s} {s['wr_pct']:5.1f}% {str(s['ci90']):>16s} {s['act_rate']:6.3f} "
              f"{s['lt3_tv_vs_baseline']:6.3f} {s['net_hp_per_g']:9.0f} {s['latency_p99_ms']:7.1f}  "
              f"styles=" + ", ".join(f"{k}:{v['wr_pct']}%(n={v['games']})" for k, v in s["by_style"].items()))
    print(f"saved {out_path} in {time.monotonic() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
