"""Gate + benchmark ``bc_v4_cal``: sampled vs factorized (tau=0.2).

Checks the strict 8-card gate (Cannon>=2.0, Musketeer>=2.0, Fireball>=1.5,
cards/game 35-48, no top-tile >60% of top-5) **plus** Hog left-lane share >=35%
(share computed from the top-5 tile counts run_games reports; Hog plays are
~97% concentrated in the top-5, so this is accurate to a few points), then runs
the anti-deck suite and a 50-game H2H for both decoders.

Run from the repository root::

    .venv/bin/python -m hog26.eval_bc_v4
"""

from __future__ import annotations

import json
from pathlib import Path

import hog26.eval_factorized_tile as eft

POLICY = Path("artifacts/bc_v4/policy_cal")
OUT = Path("artifacts/bc_v4/eval_bc_v4.json")
MODES = {"sampled": "sampled", "factorized_tau02": "factorized_tile:bernoulli:0.2"}


def hog_left_share(suite: dict) -> float | None:
    tops = suite["top_tiles"].get("HogRider", [])
    total = sum(t["n"] for t in tops)
    if total < 20:
        return None
    left = sum(t["n"] for t in tops if t["xy"][0] <= 8)
    return round(left / total, 4)


def gate(suite: dict) -> dict:
    per = suite["per_card_per_game"]
    checks = {
        "cannon_ge_2.0": per["Cannon"] >= 2.0,
        "musketeer_ge_2.0": per["Musketeer"] >= 2.0,
        "fireball_ge_1.5": per["Fireball"] >= 1.5,
        "cards_per_game_35_48": 35.0 <= suite["cards_per_game"] <= 48.0,
        "hog_left_share_ge_35": (hog_left_share(suite) or 0) >= 0.35,
    }
    collapsed = []
    for card, tops in suite["top_tiles"].items():
        total = sum(t["n"] for t in tops)
        if total and tops and tops[0]["n"] / total > 0.60:
            checks["no_tile_collapse"] = False
            collapsed.append(card)
    checks.setdefault("no_tile_collapse", True)
    checks["all_pass"] = all(checks.values())
    return {"checks": checks, "collapsed_cards": collapsed, "hog_left_share": hog_left_share(suite)}


def main() -> None:
    eft.POLICY = POLICY
    results: dict = {"policy": str(POLICY)}
    for label, mode in MODES.items():
        print(f"== suite {label} ({mode}) ==", flush=True)
        r = eft.suite(mode, 10)
        g = gate(r)
        results[label] = {"suite": r, "gate": g}
        t = r["total"]
        print(
            f"  win={t['win_rate']:.0%} c/g={r['cards_per_game']:.2f} "
            f"C={r['per_card_per_game']['Cannon']:.2f} M={r['per_card_per_game']['Musketeer']:.2f} "
            f"F={r['per_card_per_game']['Fireball']:.2f} hog_left={g['hog_left_share']} "
            f"gate={'PASS' if g['checks']['all_pass'] else 'FAIL'} {g['checks']}",
            flush=True,
        )
        print(f"== anti-deck {label} ==", flush=True)
        a = eft.anti_suite(mode, 4)
        results[label]["anti_suite"] = a
        print(f"  win={a['total']['win_rate']:.0%} c/g={a['cards_per_game']:.2f} "
              + " ".join(f"{d}={v['win_rate']:.0%}" for d, v in a["opponents"].items()), flush=True)

    print("== H2H factorized vs sampled (50) ==", flush=True)
    from .eval_ppo_v2 import eval_h2h

    h = eval_h2h(POLICY, MODES["factorized_tau02"], POLICY, "sampled", games=50,
                 opponent_label="sampled")
    results["h2h"] = {"summary": h["summary"], "mode_a": h["mode_a"], "mode_b": h["mode_b"],
                      "games": h["games"]}
    print(f"  H2H: {h['summary']}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"report: {OUT}")


if __name__ == "__main__":
    main()
