"""Phase-2 smoke3 pre-diagnostic (Step 1): batched evals + rollout profile.

Batched eval: N lanes stepped in lockstep with BatchedPolicy (agent argmax,
frozen v80 argmax opponent), mirrored seats, both sides' card counts kept.
Profile rollout: sample+capture agent like smoke2, section timers accumulated.
"""
from __future__ import annotations
import argparse, json, sys, time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from hog26.finetune_everlight import (  # noqa: E402
    BatchedPolicy, InProcessBridge, bridge_prepare_obs, bridge_start,
    covered_decks, encode_play, load_model, state_to_frame, tower_diff,
)
from hog26.firstlight_bridge import HOG_DECK_NAMES  # noqa: E402

PROFILE = {"frame_prepare": 0.0, "env_step": 0.0, "lane_misc": 0.0,
           "agent_decide": 0.0, "opp_decide": 0.0, "decide_calls": 0,
           "agent_tensorize": 0.0, "agent_forward": 0.0, "agent_decode": 0.0,
           "opp_tensorize": 0.0, "opp_forward": 0.0, "opp_decode": 0.0,
           "ticks": 0}


def load_candidate(spec: str, device: str):
    if spec == "v80":
        return load_model(device)
    sd = torch.load(spec, map_location=device, weights_only=False)["model_state_dict"]
    return load_model(device, sd)


def run_round(agent_model, agent_bias, opp_model, opp_bias, games_meta, device,
              decision_ms, *, capture=False, max_steps=4000, profile=False,
              agent_kwargs=None, opp_kwargs=None):
    """games_meta: list of (gidx, seat, deck_pair, seed). Lockstep lanes."""
    from royalegym import make_env
    from hog26.arena import EVO_CARDS_26

    agent_policy = BatchedPolicy(agent_model, device=device,
                                 mode="sample" if capture else "argmax",
                                 gate_bias=agent_bias, capture=capture,
                                 **(agent_kwargs or {}))
    opp_policy = BatchedPolicy(opp_model, device=device, mode="argmax",
                               gate_bias=opp_bias, capture=False,
                               **(opp_kwargs or {}))
    if profile:
        agent_policy.profile = PROFILE
        agent_policy.profile_prefix = "agent"
        opp_policy.profile = PROFILE
        opp_policy.profile_prefix = "opp"
    lanes = []
    for li, (gidx, seat, pair, seed) in enumerate(games_meta):
        evolved = tuple(c for c in EVO_CARDS_26 if c in pair[0] and c in pair[1])
        env = make_env(deck=pair, evolved=evolved,
                       command_delay_ticks=20, decision_ms=decision_ms)
        env.reset(seed=seed)
        op_seat = 1 - seat
        ab = InProcessBridge(agent_model, mode="sample" if capture else "argmax",
                             gate_bias=agent_bias, capture=capture, device=device)
        ob = InProcessBridge(opp_model, mode="argmax", gate_bias=opp_bias, device=device)
        af = state_to_frame(env, env.battle_state, seat)
        of = state_to_frame(env, env.battle_state, op_seat)
        aobs = bridge_prepare_obs(ab, af, seat)
        oobs = bridge_prepare_obs(ob, of, op_seat)
        if aobs is None or oobs is None:
            raise RuntimeError(f"invalid initial frame g{gidx}")
        bridge_start(ab, af, seat, aobs)
        bridge_start(ob, of, op_seat, oobs)
        agent_policy.register(li, ab)
        opp_policy.register(li, ob)
        lanes.append({"li": li, "gidx": gidx, "env": env, "seat": seat,
                      "ab": ab, "ob": ob, "op_seat": op_seat,
                      "agent_name": ("blue", "red")[seat],
                      "opp_name": ("blue", "red")[op_seat],
                      "captures": [], "rewards": [], "aplays": Counter(),
                      "oplays": Counter(), "prev_diff": tower_diff(env.battle_state, seat),
                      "alive": True, "term": False, "trunc": False, "steps": 0,
                      "won": -1, "crowns": [0, 0]})
    while any(l["alive"] for l in lanes):
        t0 = time.perf_counter()
        agent_items, opp_items = [], []
        for lane in lanes:
            if not lane["alive"]:
                continue
            af = state_to_frame(lane["env"], lane["env"].battle_state, lane["seat"])
            of = state_to_frame(lane["env"], lane["env"].battle_state, lane["op_seat"])
            aobs = bridge_prepare_obs(lane["ab"], af, lane["seat"])
            oobs = bridge_prepare_obs(lane["ob"], of, lane["op_seat"])
            if aobs is not None:
                agent_items.append((lane["li"], af, lane["seat"], aobs))
            if oobs is not None:
                opp_items.append((lane["li"], of, lane["op_seat"], oobs))
        if profile:
            PROFILE["frame_prepare"] += time.perf_counter() - t0
            PROFILE["ticks"] += 1
        t0 = time.perf_counter()
        ares = agent_policy.decide(agent_items)
        tor = time.perf_counter()
        oresp = opp_policy.decide(opp_items) if opp_items else {}
        if profile:
            PROFILE["agent_decide"] += tor - t0
            PROFILE["opp_decide"] += time.perf_counter() - tor
        for lane in lanes:
            if not lane["alive"]:
                continue
            t0 = time.perf_counter()
            ap, cap = ares.get(lane["li"], (None, None))
            a_act = encode_play(lane["env"], ap, lane["seat"])
            if ap is not None:
                lane["aplays"][str(ap.card)] += 1
                lane["ab"].sent(True, ap)
            op = oresp.get(lane["li"])
            if op is None:
                o_act = 0
            else:
                op_play, _ = op
                o_act = encode_play(lane["env"], op_play, lane["op_seat"])
                if op_play is not None:
                    lane["oplays"][str(op_play.card)] += 1
                    lane["ob"].sent(True, op_play)
            lane["_misc"] = lane.get("_misc", 0.0) + (time.perf_counter() - t0)
            t1 = time.perf_counter()
            _o, _r, td, trd, _i = lane["env"].step(
                {lane["agent_name"]: a_act, lane["opp_name"]: o_act})
            if profile:
                PROFILE["env_step"] += time.perf_counter() - t1
            lane["steps"] += 1
            lane["term"] = bool(td[lane["agent_name"]])
            lane["trunc"] = bool(trd[lane["agent_name"]])
            diff = tower_diff(lane["env"].battle_state, lane["seat"])
            step_r = max(-0.1, min(0.1, (diff - lane["prev_diff"]) / 5000.0))
            lane["prev_diff"] = diff
            if cap is not None:
                lane["captures"].append(cap)
                lane["rewards"].append(step_r)
            elif lane["rewards"]:
                lane["rewards"][-1] += step_r
            if lane["term"] or lane["trunc"] or lane["steps"] >= max_steps:
                st = lane["env"].battle_state
                cm = int(st.players[lane["seat"]].crowns)
                co = int(st.players[lane["op_seat"]].crowns)
                w = int(getattr(st, "winner", -1))
                lane["won"] = 1 if w == lane["seat"] else (0 if w == lane["op_seat"] else -1)
                if not capture:
                    tie = tower_diff(st, lane["seat"]) / 20000.0 + 0.3 * (cm - co)
                    lane["won"] = 1 if w == lane["seat"] else (0 if w == lane["op_seat"] else -1)
                if capture:
                    terminal = (1.0 if lane["won"] == 1 else (-1.0 if lane["won"] == 0 else 0.0)) \
                        + tower_diff(st, lane["seat"]) / 20000.0 + 0.3 * (cm - co)
                    if lane["rewards"]:
                        lane["rewards"][-1] += terminal
                lane["crowns"] = [cm, co]
                lane["alive"] = False
        if profile:
            PROFILE["lane_misc"] += sum(l.get("_misc", 0.0) for l in lanes)
            for l in lanes:
                l["_misc"] = 0.0
    for lane in lanes:
        lane["env"].close(); lane["ab"].close(); lane["ob"].close()
    return lanes


def batched_eval(candidate_spec, games, decision_ms, bias, device, lanes_n=10, seed0=777000, opp_bias=None):
    cand = load_candidate(candidate_spec, device)
    cand.eval()
    opp = load_model(device)  # frozen v80
    opp.eval()
    if opp_bias is None:
        opp_bias = bias
    metas_all = []
    for g in range(games):
        metas_all.append((g, g % 2, [list(HOG_DECK_NAMES)] * 2, seed0 + g * 131))
    wins = losses = draws = 0
    aplays, oplays = Counter(), Counter()
    crown_diff = 0
    t0 = time.perf_counter()
    for s in range(0, games, lanes_n):
        lanes = run_round(cand, bias, opp, opp_bias, metas_all[s:s + lanes_n], device, decision_ms)
        for l in lanes:
            wins += l["won"] == 1; losses += l["won"] == 0; draws += l["won"] not in (0, 1)
            crown_diff += l["crowns"][0] - l["crowns"][1]
            aplays.update(l["aplays"]); oplays.update(l["oplays"])
            print(f"[diag-eval] {candidate_spec} g{l['gidx']} seat{l['seat']} won={l['won']} "
                  f"crowns={l['crowns']} steps={l['steps']}", flush=True)
    n = max(1, games)
    def rates(c):
        return {k: round(c.get(k, 0) / n, 2) for k in
                ("Fireball", "Cannon", "HogRider", "Log", "Musketeer", "Skeletons", "IceGolem", "IceSpirits")}
    return {"candidate": candidate_spec, "games": games, "decision_ms": decision_ms,
            "agent_gate_bias": bias, "opp_gate_bias": opp_bias, "wins": wins, "losses": losses,
            "draws": draws, "win_rate": round(wins / n, 3),
            "crown_diff": round(crown_diff / n, 2),
            "agent_per_game": rates(aplays), "opp_per_game": rates(oplays),
            "agent_cards_per_game": round(sum(aplays.values()) / n, 2),
            "opp_cards_per_game": round(sum(oplays.values()) / n, 2),
            "seconds": round(time.perf_counter() - t0, 1)}


def profile_rollout(device, lanes_n=10, max_steps=4000, decision_ms=250):
    """Sample+capture 10-lane rollout (smoke2 mix approximated: all opp v80
    batched as one group here; smoke2 used v80+snap two groups)."""
    from royalegym import make_env  # noqa: F401
    model = load_model(device); model.train()
    anchor = load_model(device); anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)
    probe = InProcessBridge(model, mode="argmax", device=device)
    decks = covered_decks(probe); probe.close()
    meta = [n for n in ("hog_mirror", "log_bait_rocket", "evo_mk_fc", "pekka_bridge",
                        "lava_loon", "mortar_bats", "beatdown") if n in decks]
    metas = []
    for li in range(lanes_n):
        seat = li % 2
        if li < 5:
            dname = meta[li % len(meta)]
        elif li < 8:
            dname = "hog_mirror"
        else:
            dname = "anti_spam_push"
        deck = decks.get(dname, list(HOG_DECK_NAMES))
        pair = [list(HOG_DECK_NAMES), list(deck)]
        if seat == 1:
            pair = pair[::-1]
        metas.append((li, seat, pair, 500000 + 1 * 10000 + li * 977))
        print(f"[profile] lane{li} deck={dname} seat={seat}", flush=True)
    for k in PROFILE:
        PROFILE[k] = 0.0 if isinstance(PROFILE[k], float) else 0
    t0 = time.perf_counter()
    lanes = run_round(model, 1.5, anchor, 1.5, metas, device, decision_ms,
                      capture=True, max_steps=max_steps, profile=True)
    wall = time.perf_counter() - t0
    prof = dict(PROFILE); prof["wall_seconds"] = round(wall, 1)
    prof["decisions_per_lane_avg"] = round(sum(len(l["captures"]) for l in lanes) / max(1, len(lanes)), 1)
    prof["env_steps_total_decisions"] = sum(l["steps"] for l in lanes)
    for l in lanes:
        print(f"[profile] lane{l['li']} won={l['won']} steps={l['steps']} captures={len(l['captures'])}", flush=True)
    return prof


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--candidate", required=True)
    e.add_argument("--games", type=int, default=20)
    e.add_argument("--decision-ms", type=int, default=500)
    e.add_argument("--bias", type=float, default=1.5)
    e.add_argument("--device", default="mps")
    e.add_argument("--lanes", type=int, default=10)
    e.add_argument("--out", required=True)
    q = sub.add_parser("seqeval")
    q.add_argument("--candidate", required=True)
    q.add_argument("--games", type=int, default=20)
    q.add_argument("--decision-ms", type=int, default=500)
    q.add_argument("--bias", type=float, default=1.5)
    q.add_argument("--opp-bias", type=float, default=None)
    q.add_argument("--device", default="mps")
    q.add_argument("--out", required=True)
    p = sub.add_parser("profile")
    p.add_argument("--device", default="mps")
    p.add_argument("--lanes", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=4000)
    p.add_argument("--decision-ms", type=int, default=250)
    p.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "seqeval":
        from hog26.finetune_everlight import eval_games
        cand = load_candidate(args.candidate, args.device)
        cand.eval()
        res = eval_games(cand, args.games, args.decision_ms, args.device,
                         gate_bias=args.bias, opp_gate_bias=args.opp_bias)
        res["candidate"] = args.candidate
    elif args.cmd == "eval":
        res = batched_eval(args.candidate, args.games, args.decision_ms, args.bias,
                           args.device, args.lanes)
    else:
        res = profile_rollout(args.device, args.lanes, args.max_steps, args.decision_ms)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
