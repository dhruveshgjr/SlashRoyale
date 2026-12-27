"""Grand Arena tournament: FirstLight bridges + bc/ppo policies in royalesim.

FirstLight bots play through ``hog26.firstlight_bridge`` fed with
RoyaleViser Frames converted from the env's ``BattleState`` each decision
(env step = 10 ticks; the bridge gates its own 5-tick decisions).
bc/ppo bots play through the standard ``play_battle`` policy path, so all
pairings share one harness, mirrored seats and identical seeds.

    .venv/bin/python -m hog26.fl_tournament --games 20 --bots everlight,general,specialist2,bc_v4_cal_sampled
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from royalegym import make_env, play_battle

from .arena import EVO_CARDS_26, EvoDeckCurriculumStateMutator
from .bc_v3_tools import TrackedBot
from .deck import DECK as DECK_NAMES
from .eval_factorized_tile import ANTI_DECKS
from .firstlight_bridge import FirstLightBridge

SEED0 = 20261212


def state_to_frame(env, state, team: int):
    from royaleviser.model import Frame, Names, Player, Projectile, Unit

    cards = env.engine.cards()
    unit_types = env.engine.unit_types()
    live = Names.live()

    def card_name(idx: int) -> str:
        return cards[idx].name if 0 <= idx < len(cards) else ""

    players = []
    for p in state.players:
        hand = [card_name(i) for i in p.hand]
        nxt = card_name(p.next_card) if p.next_card is not None and int(p.next_card) >= 0 else ""
        deck = [card_name(i) for i in p.deck]
        cycle = [n for n in deck if n not in hand and n != nxt]
        evo_rows = [list(row) for row in (getattr(p, "evo", None) or [])]
        ab_rows = [list(row) for row in (getattr(p, "abilities", None) or [])]
        p_forms = list(getattr(p, "forms", None) or [])
        # Task 19.4: Player.heroes is list[str] (live contract); the bridge
        # compares hero NAMES (form tags/hand codes), so emit names, not ids.
        hero_ids = [card_name(int(cid)) for cid, fm in zip(p.deck, p_forms) if int(fm) == 2]
        players.append(Player(
            team=int(p.team), elixir_milli=int(p.elixir_milli), elixir_known=True,
            hand=hand, hand_known=True, next_card=nxt, cycle=cycle,
            deck=deck, deck_known=True, crowns=int(p.crowns),
            tower_hp=[int(v) for v in p.tower_hp], tower_max_hp=[int(v) for v in p.tower_max_hp],
            king_active=bool(p.king_active),
            evo=evo_rows, abilities=ab_rows, heroes=hero_ids,
        ))
    units = []
    for e in state.entities:
        form = unit_types[e.unit_type] if 0 <= int(e.unit_type) < len(unit_types) else ""
        cname = card_name(int(e.card_id)) if int(e.card_id) >= 0 else form
        try:
            gid = int(live.id_of(cname)) if cname else -1
        except Exception:
            gid = -1
        units.append(Unit(
            uid=str(int(e.uid)), team=int(e.team), kind=int(e.kind),
            name=form or cname, x=int(e.x) // 18, y=int(e.y) // 18,
            hp=int(e.hp), max_hp=int(e.max_hp), radius=int(e.radius) // 18,
            flying=bool(e.flying), deploy_ticks=int(e.deploy_ticks),
            stun_ticks=int(getattr(e, "stun_ticks", 0) or 0),
            target=str(int(e.target_uid)) if int(getattr(e, "target_uid", -1)) >= 0 else None,
            path=[], direction=None, state=None,
            extra={"card_id": gid, "shield": int(getattr(e, "shield", 0) or 0)},
        ))
    projectiles = []
    for pr in (getattr(state, "projectiles", None) or ()):
        fcid = int(getattr(pr, "firer_card_id", -1) or -1)
        pname = card_name(fcid) if 0 <= fcid < len(cards) else ""
        projectiles.append(Projectile(
            team=int(pr.team), x=int(pr.x) // 18, y=int(pr.y) // 18,
            aim_x=int(pr.aim_x) // 18, aim_y=int(pr.aim_y) // 18,
            target=str(int(pr.target_uid)) if int(getattr(pr, "target_uid", -1)) >= 0 else None,
            splash=int(getattr(pr, "splash", 0) or 0) // 18,
            name=pname or None,
        ))
    for sp in (getattr(state, "spells", None) or ()):
        scid = int(getattr(sp, "card_id", -1) or -1)
        sname = card_name(scid) if 0 <= scid < len(cards) else ""
        projectiles.append(Projectile(
            team=int(sp.team), x=int(sp.x) // 18, y=int(sp.y) // 18,
            aim_x=int(sp.aim_x) // 18, aim_y=int(sp.aim_y) // 18,
            target=None, splash=0,
            name=f"{sname}Spell" if sname and not sname.endswith("Spell") else (sname or None),
        ))
    return Frame(
        tick=int(state.tick), tick_ms=50, units_per_tile=1000, players=players,
        units=units, spells=[], projectiles=projectiles,
        overtime=bool(getattr(state, "overtime", False)),
        game_over=bool(getattr(state, "game_over", False)),
        winner=int(getattr(state, "winner", -1) or -1),
        crowns=[int(p.crowns) for p in state.players], meta={"local_team": int(team)},
    )


class FLSimOpponent:
    """FirstLight bridge as a royalesim Opponent (act per env decision)."""

    def __init__(self, env, spec: str, team: int):
        self.env = env
        self.team = int(team)
        self.bridge = FirstLightBridge(spec, team=self.team)
        self.plays: Counter = Counter()
        self._last_tick = -1

    def act(self, obs, mask, rng):
        state = self.env.battle_state
        if int(state.tick) < self._last_tick - 100:
            self.bridge.reset()
        self._last_tick = int(state.tick)
        frame = state_to_frame(self.env, state, self.team)
        play = self.bridge.step(frame)
        if play is None:
            return 0
        self.bridge.sent(True)
        self.plays[str(play.card)] += 1
        gx, gy = int(play.x) // 1000, int(play.y) // 1000
        if self.team == 1:  # parser tiles are in the acting seat's own frame
            gx, gy = 17 - gx, 31 - gy
        return int(self.env.action_parser.encode(int(play.hand_slot), gx, gy))

    def close(self) -> None:
        self.bridge.close()


class PolicyOpponent:
    def __init__(self, path: Path, mode: str, seed: int, cards):
        self.bot = TrackedBot(path, mode=mode, noop_bias=0.0, seed=seed, cards=cards)
        self.plays = self.bot.plays

    def act(self, obs, mask, rng):
        return int(self.bot(obs))

    def close(self) -> None:
        pass


def make_bot(env, label: str, seat: int, seed: int):
    cards = env.engine.cards()
    if label.startswith("firstlight:"):
        return FLSimOpponent(env, label.split(":", 1)[1], team=seat)
    # bc_v4_cal_sampled / bc_v4_cal_factorized / ppo_v4_best_sampled / bc_v3_cal_sampled
    if label == "bc_v3_cal_sampled":
        return PolicyOpponent(Path("artifacts/live_bot/bc_v3"), "sampled", seed, cards)
    if label == "bc_v4_cal_sampled":
        return PolicyOpponent(Path("artifacts/bc_v4/policy_cal"), "sampled", seed, cards)
    if label == "bc_v4_cal_factorized":
        return PolicyOpponent(Path("artifacts/bc_v4/policy_cal"), "factorized_tile:bernoulli:0.2", seed, cards)
    if label == "ppo_v4_best_sampled":
        return PolicyOpponent(Path("artifacts/live_bot/ppo_v4_best"), "sampled", seed, cards)
    if label == "ppo_v4_best_factorized":
        return PolicyOpponent(Path("artifacts/live_bot/ppo_v4_best"), "factorized_tile:bernoulli:0.2", seed, cards)
    raise ValueError(f"unknown bot label {label}")


def play_pairing(env, label_a: str, label_b: str, games: int, seed0: int, decks=None) -> dict:
    rows = []
    for a_is_blue in (True, False):
        for g in range(games // 2):
            seed = seed0 + g * 7919 + (0 if a_is_blue else 104729)
            seat_a = 0 if a_is_blue else 1
            bot_a = make_bot(env, label_a, seat_a, seed)
            bot_b = make_bot(env, label_b, 1 - seat_a, seed + 1)
            t0 = time.monotonic()
            try:
                if seat_a == 0:
                    battle = play_battle(env, bot_a, bot_b, seed=seed)
                else:
                    battle = play_battle(env, bot_b, bot_a, seed=seed)
            finally:
                plays_a = dict(getattr(bot_a, "plays", {}))
                bot_a.close(); bot_b.close()
            winner = battle.winner
            won = winner == seat_a
            lost = winner is not None and winner != seat_a
            rows.append({
                "seed": seed, "a_seat": seat_a, "winner": winner,
                "crowns": list(battle.crowns), "ticks": int(battle.ticks),
                "won": bool(won), "lost": bool(lost),
                "crown_diff_a": int(battle.crowns[seat_a] - battle.crowns[1 - seat_a]),
                "plays_a": plays_a, "seconds": round(time.monotonic() - t0, 1),
            })
            print(f"  {label_a} vs {label_b} seed={seed} seat={'blue' if seat_a==0 else 'red'} "
                  f"winner={winner} crowns={battle.crowns} ({rows[-1]['seconds']}s)", flush=True)
    n = len(rows)
    wins = sum(r["won"] for r in rows); losses = sum(r["lost"] for r in rows)
    plays: Counter = Counter()
    for r in rows:
        plays.update(r["plays_a"])
    return {
        "bots": [label_a, label_b], "games": n, "wins_a": wins, "losses_a": losses,
        "draws_a": n - wins - losses, "win_rate_a": round(wins / max(1, n), 4),
        "crown_diff_a": round(sum(r["crown_diff_a"] for r in rows) / max(1, n), 3),
        "cards_per_game_a": round(sum(plays.values()) / max(1, n), 2),
        "per_card_per_game_a": {c: round(plays.get(c, 0) / max(1, n), 2) for c in plays},
        "rows": rows,
    }


def anti_suite(env_decks, label: str, games_per_deck_seat: int, seed0: int) -> dict:
    """Bot (Hog deck) vs scripted defend/push on each anti-spam deck."""
    out: dict = {}
    all_rows = []
    for di, (dname, opp_deck) in enumerate(ANTI_DECKS.items()):
        rows = []
        for seat in (0, 1):
            mut = EvoDeckCurriculumStateMutator(DECK_NAMES, evolved=EVO_CARDS_26, p=1.0,
                                                seat="blue" if seat == 0 else "red", pool=(opp_deck,))
            env = make_env(state_mutator=mut)
            try:
                for g in range(games_per_deck_seat):
                    seed = seed0 + di * 20000 + seat * 1000 + g
                    bot = make_bot(env, label, seat, seed)
                    opp = "defend" if g % 2 == 0 else "push"
                    try:
                        battle = play_battle(env, bot, opp, seed=seed) if seat == 0 else play_battle(env, opp, bot, seed=seed)
                    finally:
                        plays = dict(getattr(bot, "plays", {})); bot.close()
                    rows.append({"deck": dname, "seat": seat, "opp": opp, "winner": battle.winner,
                                 "crowns": list(battle.crowns), "plays": plays,
                                 "crown_diff": int(battle.crowns[seat] - battle.crowns[1 - seat])})
            finally:
                env.close()
        n = len(rows); wins = sum(r["winner"] == r["seat"] for r in rows)
        out[dname] = {"games": n, "wins": wins, "win_rate": round(wins / max(1, n), 4),
                      "crown_diff": round(sum(r["crown_diff"] for r in rows) / max(1, n), 3)}
        all_rows += rows
        print(f"  anti {label} vs {dname}: {wins}/{n} win={out[dname]['win_rate']:.0%}", flush=True)
    n = len(all_rows); wins = sum(r["winner"] == r["seat"] for r in all_rows)
    plays: Counter = Counter()
    for r in all_rows:
        plays.update(r["plays"])
    return {"bot": label, "opponents": out, "games": n, "wins": wins,
            "win_rate": round(wins / max(1, n), 4),
            "crown_diff": round(sum(r["crown_diff"] for r in all_rows) / max(1, n), 3),
            "cards_per_game": round(sum(plays.values()) / max(1, n), 2),
            "per_card_per_game": {c: round(plays.get(c, 0) / max(1, n), 2) for c in plays},
            "rows": all_rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bots", default="firstlight:everlight,firstlight:general,firstlight:specialist2,bc_v4_cal_sampled,bc_v3_cal_sampled")
    ap.add_argument("--games", type=int, default=20, help="games per pairing (split across seats)")
    ap.add_argument("--anti-games", type=int, default=2, help="games per anti deck per seat per bot")
    ap.add_argument("--skip-anti", action="store_true")
    ap.add_argument("--only-anti", action="store_true")
    ap.add_argument("--out", default="artifacts/grand_arena.json")
    args = ap.parse_args()

    labels = [b.strip() for b in args.bots.split(",") if b.strip()]
    results: dict = {"seed0": SEED0, "pairings": [], "anti_suites": {}}
    if not args.only_anti:
        env = make_env(deck=list(DECK_NAMES), evolved=EVO_CARDS_26)
        try:
            for i in range(len(labels)):
                for j in range(i + 1, len(labels)):
                    print(f"== {labels[i]} vs {labels[j]} ({args.games}g) ==", flush=True)
                    r = play_pairing(env, labels[i], labels[j], args.games, SEED0 + (i * 31 + j) * 100000)
                    results["pairings"].append(r)
                    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                    Path(args.out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        finally:
            env.close()
    if not args.skip_anti:
        for label in labels:
            print(f"== anti-deck suite: {label} ==", flush=True)
            results["anti_suites"][label] = anti_suite(None, label, args.anti_games, SEED0 + 5000000)
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Leaderboard: anti-suite win% primary, then H2H win% total.
    boards = []
    for label in labels:
        anti = results["anti_suites"].get(label, {})
        h2h_w = h2h_l = h2h_cd = 0
        for p in results["pairings"]:
            if p["bots"][0] == label:
                h2h_w += p["wins_a"]; h2h_l += p["losses_a"]; h2h_cd += p["crown_diff_a"] * p["games"]
            elif p["bots"][1] == label:
                h2h_w += p["losses_a"]; h2h_l += p["wins_a"]; h2h_cd -= p["crown_diff_a"] * p["games"]
        boards.append({
            "bot": label,
            "anti_win_rate": anti.get("win_rate"),
            "anti_crown_diff": anti.get("crown_diff"),
            "anti_cards_per_game": anti.get("cards_per_game"),
            "anti_per_card": anti.get("per_card_per_game", {}),
            "h2h_wins": h2h_w, "h2h_losses": h2h_l,
            "h2h_win_rate": round(h2h_w / max(1, h2h_w + h2h_l + max(0, 0)), 4) if (h2h_w + h2h_l) else None,
            "h2h_crown_diff": round(h2h_cd / max(1, h2h_w + h2h_l), 3) if (h2h_w + h2h_l) else None,
        })
    boards.sort(key=lambda b: (b["anti_win_rate"] or 0, b["h2h_win_rate"] or 0), reverse=True)
    results["leaderboard"] = boards
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(boards, indent=2))
    print(f"report: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
