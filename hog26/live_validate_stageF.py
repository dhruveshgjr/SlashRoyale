"""Task 12 Part A: Live validation wrapper & report analyzer for stageF_v80e1/upd_012.pt.

Usage:
    # Run 40 live games + write report.json
    .venv/bin/python -m hog26.live_validate_stageF --run

    # Analyze an already-recorded live match dir
    .venv/bin/python -m hog26.live_validate_stageF --matches-dir artifacts/matches/stageF_upd012_live40
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from hog26.diag_matchup_profile import classify_archetype
from hog26.diag_red_handicap import LOSS_DRIVER_ARCHS, _wilson90
from hog26.diag_transfer_l4 import _decode_frame_msgpack, _infer_our_team, _load_index_map, _player_by_team

ROOT = Path(__file__).resolve().parent.parent
UPD12_CKPT = ROOT / "artifacts" / "Everlight_stageF_v80e1" / "upd_012.pt"
DEFAULT_MATCHES = ROOT / "artifacts" / "matches" / "stageF_upd012_live40"
DEFAULT_SESSION = ROOT / "artifacts" / "live_sessions" / "stageF_upd012_live40.jsonl"
DEFAULT_REPORT = ROOT / "artifacts" / "stageF_upd012_live" / "report.json"
REQUEUE_PROFILE = ROOT / "artifacts" / "requeue_profile.json"
SERIAL = "d35df4cb4692"

STAGE_C3_LIVE_WR = 0.486
STAGE_C3_LIVE_N = 35
STAGE_C3_LIVE_CI90 = list(_wilson90(17, 35))
STAGE_F_SIM_WR = 0.5312


def check_adb_ready(serial: str = SERIAL, port: int = 5039) -> tuple[bool, str]:
    for exe in ("adb", "/opt/homebrew/bin/adb", str(Path.home() / "Library/Android/platform-tools/adb")):
        try:
            proc = subprocess.run([exe, "-P", str(port), "devices"], capture_output=True, text=True, timeout=10)
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip() and not ln.startswith("List of devices")]
            for ln in lines:
                parts = ln.split()
                if len(parts) >= 2 and parts[0] == serial and parts[1] == "device":
                    return True, f"ready ({exe}: {ln})"
            return False, f"adb_not_ready (output: {lines})"
        except FileNotFoundError:
            continue
        except Exception as exc:
            return False, f"adb_not_ready ({exc})"
    return False, "adb_not_ready (adb binary not found)"


def analyze_matches(matches_dir: Path) -> dict[str, Any]:
    idx_map = _load_index_map(matches_dir)
    mfs = sorted((matches_dir / "matches").glob("*.jsonl")) if (matches_dir / "matches").exists() else []
    wins = losses = ot_games = total_plays = refused_plays = 0
    el_vals: list[float] = []
    by_arch: dict[str, list[int]] = defaultdict(list)

    for mf in mfs:
        if mf.name.endswith(".partial.jsonl"):
            continue
        mid = mf.stem
        meta = idx_map.get(mid, {})
        outcome = str(meta.get("outcome") or "unknown")
        if outcome not in ("win", "loss"):
            continue
        w = 1 if outcome == "win" else 0
        wins += w
        losses += 1 - w
        ticks = int(meta.get("ticks", 0) or 0)
        if ticks >= 3600:
            ot_games += 1
        our_team: int | None = int(meta["our_team"]) if meta.get("our_team") is not None else None
        opp_deck: list[str] = []

        with mf.open("r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                k = obj.get("kind")
                if k == "play_result":
                    total_plays += 1
                    if not bool(obj.get("ok", False)):
                        refused_plays += 1
                elif k == "frame":
                    t = int(obj.get("tick", 0))
                    if t < 120:
                        continue
                    fr = _decode_frame_msgpack(obj.get("msgpack_b64", ""))
                    if not fr:
                        continue
                    pls = fr.get("players") or []
                    if our_team is None and pls:
                        our_team = _infer_our_team(pls)
                    me_p = _player_by_team(pls, our_team or 0)
                    opp_p = _player_by_team(pls, 1 - (our_team or 0))
                    el_vals.append(float(me_p.get("elixir_milli", 0)) / 1000.0)
                    if not opp_deck and opp_p.get("deck"):
                        opp_deck = [str(c) for c in opp_p["deck"]]

        if opp_deck:
            by_arch[classify_archetype(opp_deck)].append(w)

    n = wins + losses
    wr = wins / max(1, n)
    ci90 = list(_wilson90(wins, n))
    avg_el = sum(el_vals) / max(1, len(el_vals))
    lt3_frac = sum(1 for v in el_vals if v < 3.0) / max(1, len(el_vals))
    loss_vec = {a: round(sum(by_arch[a]) / len(by_arch[a]), 4) for a in LOSS_DRIVER_ARCHS if by_arch[a]}
    imp_pp = round((wr - STAGE_C3_LIVE_WR) * 100.0, 2)
    gate_bias_pp = round((STAGE_F_SIM_WR - wr) * 100.0, 2)
    # Conservative rule: live WR >= 50% (or > 48.6% with non-overlapping 90% CI).
    beats = bool(wr >= 0.50 or (wr > STAGE_C3_LIVE_WR and ci90[0] > STAGE_C3_LIVE_CI90[1]))
    return {
        "n_games": n,
        "wins": wins,
        "losses": losses,
        "wr": round(wr, 4),
        "ci90": ci90,
        "stageC3_live_wr": STAGE_C3_LIVE_WR,
        "stageC3_live_ci90": STAGE_C3_LIVE_CI90,
        "avg_el": round(avg_el, 3),
        "lt3_el_frac": round(lt3_frac, 4),
        "ot_frac": round(ot_games / max(1, n), 4),
        "refusals_pct": round(refused_plays / max(1, total_plays) * 100.0, 2),
        "loss_driver_wr_vector": loss_vec,
        "verdicts": {
            "stageF_upd012_live_wr": f"{wr*100:.1f}% ({wins}W-{losses}L), 90% CI {ci90}",
            "improvement_vs_stageC3_live": f"{imp_pp:+.2f} pp",
            "beats_stageC3_live": beats,
            "gate_bias_observed_live": f"{gate_bias_pp:+.2f} pp (53.1% sim - {wr*100:.1f}% live)",
            "recommendation": (
                "promote_upd012_and_continue_training"
                if beats
                else f"upd012_is_gate_noise_continue_training_only (overrate_confirmed={abs(gate_bias_pp) > 5.0})"
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--max-games", type=int, default=40)
    ap.add_argument("--serial", default=SERIAL)
    ap.add_argument("--matches-dir", default=str(DEFAULT_MATCHES))
    ap.add_argument("--session-jsonl", default=str(DEFAULT_SESSION))
    ap.add_argument("--out", default=str(DEFAULT_REPORT))
    args = ap.parse_args(argv)

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    matches_dir = Path(args.matches_dir).resolve()

    if args.run:
        ok, msg = check_adb_ready(args.serial)
        if not ok:
            report = {"status": "adb_not_ready", "detail": msg, "verdicts": {"recommendation": "adb_not_ready"}}
            out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"[live_validate_stageF] {msg}", flush=True)
            return 2
        cmd = [
            "caffeinate", "-i", sys.executable, "-m", "hog26.play_live",
            "--bot", f"firstlight:{UPD12_CKPT}",
            "--fl-gate-bias", "0.50",
            "--anti-leak-ticks", "40", "--bridge-defense-ticks", "0",
            "--auto-requeue",
            "--requeue-profile", str(REQUEUE_PROFILE),
            "--serial", args.serial,
            "--max-games", str(args.max_games),
            "--record-session", str(args.session_jsonl),
            "--record-matches", str(matches_dir),
        ]
        print("[live_validate_stageF] running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=False)

    report = {"status": "completed", "matches_dir": str(matches_dir), **analyze_matches(matches_dir)}
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
