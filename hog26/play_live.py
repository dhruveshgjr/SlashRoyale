"""Sharp-decoder launcher for ``royalebot-play`` — the safe way to play ckpt-5158528 live.

``royalebot-play`` itself only offers ``--greedy`` (argmax) or its default stochastic sampling.
Argmax freezes this policy at 0.0 cards/game (verified: ``hog26/live_bot_dryrun.py``), so this
wrapper:

* ``--mode sharp``  — injects the verified ``plugin:hog26.sharp_decode:sharp_tau025`` decoder
  (96.5% H2H policy) by patching ``royalelearn.learner.Bot.load`` **in memory** (site-packages
  files are never touched): after the original load, ``bot._play`` is rebuilt through
  ``EvalActors(..., release_mode="plugin:hog26.sharp_decode:sharp_tau025").policy(actor)``.
* ``--mode sampled`` — royalebot's default stochastic sampling (93.0% H2H, 34.2 cards/game).
* ``--mode factorized`` — ``plugin:hog26.sharp_decode:factorized_tile_sharp_tau02`` (Bernoulli
  play gate + card sampled from its tile-marginal + tile temperature 0.2). On ``bc_v3_cal`` it
  beat sampled on the 4-bot suite (100% vs 95%) and 50-game H2H (62%), but trailed it on the
  anti-deck suite (82.5% vs 87.5%, n=40) with Hog right-lane share 65% — so ``sampled`` stays
  the default; factorized is opt-in pending the ppo_v4 lane fix.
* ``--greedy`` is **rejected outright** so the bot can never freeze at 0 cards/game.
* ``ROYALEBOT_ADB`` is auto-pointed at ``~/Library/Android/platform-tools/adb`` when unset.
* ``--bot firstlight:<alias|checkpoint>`` swaps the brain for a pretrained FirstLight_CR
  V4 policy served by ``hog26.firstlight_bridge`` (subprocess, CPU): ``specialist2`` /
  ``specialist1`` / ``general`` use the ``main`` tree, ``everlight`` uses the
  ``refs/FirstLight_CR_yes_delay`` worktree. ``--mode`` is ignored for FirstLight bots.
* ``--record-session <path>`` appends raw live frames + plays as JSONL (off by default).
* ``--record-matches [dir]`` stores every battle as its own JSONL under ``dir``
  (default ``artifacts/matches``), with an index for training and a ``losses/``
  folder that mirrors the games we lost (like a pro reviewing defeats).
* ``--check`` runs an offline smoke test (no phone): builds the RoyaleBot ``Bridge`` with the
  chosen decoder and steps synthetic frames, reporting card plays and inference latency.
* ``--auto-reconnect`` (enabled by default; disable with ``--no-auto-reconnect``) catches
  post-match ``connection ended`` / socket drops, waits cleanly for Null's Royale to reopen on
  the phone, and re-attaches without restarting the command.
* ``--auto-requeue`` (off by default) plays match after match until ``Ctrl+C``: a background
  worker (``hog26.auto_requeue``, strict ``adb -P 5039``) taps color-calibrated
  buttons ONLY while out of battle. On the match-end screen it prefers the yellow
  ``Play Again`` button (direct rematch) over ``OK`` -> lobby -> ``Battle``;
  ``artifacts/requeue_profile.json`` holds the calibrated colors/positions
  (run ``python -m hog26.auto_requeue --calibrate`` to re-calibrate, including
  ``play_again``). ``--max-games N`` stops after N games (``0`` = unlimited).
* ``--hero-abilities`` (off by default) taps the Hero Musketeer ability button via a
  background thread (strict ``adb -P 5039``, zero inference-loop latency). Modes:
  ``brain`` (model-emitted ability), ``tactical`` (local high-value target rules), ``auto``
  (brain when emitted, else tactical). Calibrate once with
  ``python -m hog26.hero_ability --calibrate``. Taps NEVER fire outside a battle.

Run from the repository root::

    .venv/bin/python -m hog26.play_live --mode sharp --check          # offline smoke
    .venv/bin/python -m hog26.play_live --mode sharp --dry-run --viser  # Training Camp
    .venv/bin/python -m hog26.play_live --mode sharp                  # live matches
"""

from __future__ import annotations

import argparse
import functools
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # running as a script, not -m: make `hog26` importable
    sys.path.insert(0, str(ROOT))

DEFAULT_ADB = Path.home() / "Library/Android/platform-tools/adb"
DEFAULT_BOT = "artifacts/live_bot/ppo_v2_5158528"
SHARP_PLUGIN = "plugin:hog26.sharp_decode:sharp_tau025"
FACTORIZED_PLUGIN = "plugin:hog26.sharp_decode:factorized_tile_sharp_tau02"
RECONNECT_POLL_SECONDS = 1.5
DEFAULT_MATCH_DIR = str(ROOT / "artifacts" / "matches")


class _PermanentLinkError(RuntimeError):
    """Non-transient link refusal (official app, unprepared APK, or link problem)."""


class _MaxGamesReached(RuntimeError):
    """--max-games reached: unwind the session loop and exit cleanly (rc=0)."""


def _session_line(session: dict, max_games: int) -> str:
    cap = str(max_games) if max_games else "inf"
    return (f"[session] {session['w']}W-{session['l']}L-{session['d']}D "
            f"({session['games']}/{cap} games)")


def _auto_adb() -> None:
    if not os.environ.get("ROYALEBOT_ADB") and DEFAULT_ADB.is_file():
        os.environ["ROYALEBOT_ADB"] = str(DEFAULT_ADB)
    # RoyaleBot keeps its own adb server (5039) so it won't disturb other tools.
    # A USB phone is only ever owned by one server, though: if plain `adb` (or
    # another tool) claimed it on the standard port 5037 first, RoyaleBot sees
    # nothing and play_live dies with "No device found". Fall back to the
    # standard server in that case, unless the user chose a server/serial
    # explicitly. This is what makes the documented one-line command work when
    # the phone is attached but `adb devices` shows it on 5037.
    if os.environ.get("ROYALEBOT_ADB_PORT") or os.environ.get("ROYALEBOT_SERIAL"):
        return
    try:
        from royalebot.device import DEFAULT_ADB_PORT as RB_PORT, _devices

        adb = Path(os.environ["ROYALEBOT_ADB"])
        if not _devices(adb, RB_PORT) and _devices(adb, 5037):
            os.environ["ROYALEBOT_ADB_PORT"] = "5037"
            print("play_live: phone found on adb server 5037 (not RoyaleBot's "
                  f"{RB_PORT}); using 5037 for this session.", flush=True)
    except Exception:
        pass  # discovery is best-effort; real connection errors surface in Device.from_env


def _install_decoder(plugin: str) -> None:
    """Patch ``Bot.load`` in memory so every RoyaleBot bridge gets ``plugin`` decode."""
    import msgspec
    from royalelearn import config as cfg
    from royalelearn.api.rollout import EnvSpec
    from royalelearn.ladder.actors import EvalActors
    from royalelearn.ladder.snapshots import _decode_tensors
    from royalelearn.learn.decode import resolve_decoder
    from royalelearn.learn.nets import build_actor
    from royalelearn.learner import Bot, _bot_files

    resolve_decoder(plugin)  # fail here, loudly, if the plugin cannot be imported

    original_load = Bot.load.__func__

    @functools.wraps(original_load)
    def patched_load(cls, path, *, greedy: bool = False):  # greedy is ignored: decoder decides
        bot = original_load(cls, path, greedy=greedy)
        record_file, weights = _bot_files(Path(path))
        record = msgspec.json.decode(record_file.read_bytes())
        spec = msgspec.convert(record["env_spec"], EnvSpec)
        net = msgspec.convert(record["net"], cfg.NetConfig)
        actor = build_actor(spec, net)
        state = _decode_tensors(weights.read_bytes(), "cpu")
        if state and all(name.startswith("actor.") for name in state):
            state = {name.removeprefix("actor."): value for name, value in state.items()}
        actor.load_state_dict(state)
        actor.eval()
        bot._play = EvalActors(spec, net, None, release_mode=plugin).policy(actor)
        return bot

    Bot.load = classmethod(patched_load)


def _install_sharp_decoder() -> None:
    _install_decoder(SHARP_PLUGIN)


def _offline_check(bot_dir: str) -> int:
    """No phone needed: build the Bridge and step synthetic frames; report plays + latency."""
    from royalebot.bridge import Bridge

    from hog26.live_bot_dryrun import synthetic_frame

    bridge = Bridge(bot_dir, team=0, greedy=False)
    hand_cycle = ["HogRider", "Fireball", "Musketeer", "Skeletons", "IceSpirits", "Log"]
    plays, latencies = [], []
    for i, tick in enumerate(range(0, 600, bridge.decision_ticks)):
        frame = synthetic_frame(team=0, tick=tick)
        start = i % len(hand_cycle)
        frame.players[0].hand = [hand_cycle[(start + k) % len(hand_cycle)] for k in range(4)]
        t0 = time.perf_counter()
        play = bridge.step(frame)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        if play is not None:
            plays.append(f"t={play.tick} {play.card} (slot {play.hand_slot})")
    lat = sorted(latencies)
    print(f"offline check OK: bridge loaded from {bot_dir}")
    print(f"  decision_ticks={bridge.decision_ticks} (500 ms interval)")
    print(f"  synthetic-frame card plays: {len(plays)}" + (f" (first: {plays[0]})" if plays else ""))
    if not plays:
        print("  WARNING: zero plays — decoder is frozen; do not go live", file=sys.stderr)
        return 1
    print(f"  step latency p50={lat[len(lat) // 2]:.2f} ms  max={lat[-1]:.2f} ms")
    return 0


def _connect_link(device, *, dry_run: bool):
    """Forward the game link port, handshake, and validate playability."""
    from royalebot.link import LINK_PORT, GameLink

    if ":" in device.serial:
        device.connect()
    device.forward(LINK_PORT, LINK_PORT)
    link = GameLink(port=LINK_PORT, timeout=5.0)
    try:
        link.handshake()
    except Exception:
        link.close()
        raise
    if link.hello.get("problem"):
        problem = link.hello["problem"]
        link.close()
        device.remove_forward(LINK_PORT)
        raise _PermanentLinkError(f"the game link is not ready: {problem}")
    if not dry_run and not link.can_play:
        link.close()
        device.remove_forward(LINK_PORT)
        raise _PermanentLinkError(
            "this copy of the app is not prepared for play; prepare it again, or use --dry-run"
        )
    return link


def _is_firstlight(bot: str) -> bool:
    return bot.startswith("firstlight:")


def _make_bridge(bot: str, team, gate_bias=None, sample=None, enable_hero_abilities=False,
                 anti_leak_ticks: int = 40, bridge_defense_ticks: int | None = None):
    if _is_firstlight(bot):
        from hog26.firstlight_bridge import FirstLightBridge

        kw: dict[str, object] = {}
        if bridge_defense_ticks is not None:
            kw["bridge_defense_ticks"] = int(bridge_defense_ticks)
        return FirstLightBridge(bot.split(":", 1)[1], team=team, gate_bias=gate_bias,
                                sample=sample, enable_hero_abilities=enable_hero_abilities,
                                anti_leak_ticks=anti_leak_ticks, **kw)
    from royalebot.bridge import Bridge

    return Bridge(bot, team=team, greedy=False)


def _play_session(link, bridge, *, dry_run: bool, publisher, decode_frame, frame_bytes, recorder=None,
                  match_recorder=None, battle_start_cb=None, battle_over_cb=None,
                  ability_tapper=None) -> None:
    """Run one connected game-link session until disconnect or BridgeError."""
    next_id, waiting_for = 1, None
    inflight: dict[int, object] = {}
    sent = made = 0
    in_battle = False
    bridge.reset()
    try:
        link.sock.settimeout(None)
        for msg in link.messages():
            if msg.kind == "event":
                body = msg.body
                if body.get("name") == "play_result" and body.get("id") in inflight:
                    pid = body.get("id")
                    if pid == waiting_for:
                        waiting_for = None
                    ok = bool(body.get("ok"))
                    play_obj = inflight.pop(pid)
                    try:
                        bridge.sent(ok, play_obj)  # FL bridge: matched rollback
                    except TypeError:
                        bridge.sent(ok)
                    made += ok
                    if match_recorder is not None:
                        match_recorder.confirm_play(pid, ok, str(body.get("reason") or ""))
                    if not ok:
                        print(f"  not made: {body.get('reason')}", flush=True)
                continue
            if msg.kind != "frame":
                continue
            frame = decode_frame(frame_bytes(msg))
            if not frame.game_over and not in_battle:
                in_battle, sent, made = True, 0, 0
                inflight.clear()
                print(f"battle at tick {frame.tick}", flush=True)
                if match_recorder is not None:
                    match_recorder.start_match()
                if battle_start_cb is not None:
                    battle_start_cb()
            if recorder is not None:
                recorder.record_frame(frame)  # legacy master log: every frame
            if match_recorder is not None and in_battle:
                match_recorder.record_frame(frame)  # per-match: in-battle only
            if publisher is not None:
                publisher.publish(frame)
            if ability_tapper is not None and not frame.game_over:
                # Fold the not-yet-debited ability cost into this frame BEFORE
                # the brain sees it.  The client charges the 3-elixir Hero
                # ability a few ticks after the ADB tap, and without this the
                # bridge planned a Cannon/Fireball it could not afford and the
                # play was refused (League-1 "not enough elixir" races).
                ability_tapper.apply_virtual_elixir(frame, team=getattr(bridge, "team", None))
            play = bridge.step(frame)
            if ability_tapper is not None and not frame.game_over:
                # Non-blocking: brain-emitted taps are always queued; the
                # tactical auto fallback fires only on WAIT ticks (play None).
                ability_tapper.on_frame(frame, bridge, allow_auto=(play is None))
            if frame.game_over and in_battle:
                in_battle = False
                winner = (
                    "us"
                    if frame.winner == bridge.team
                    else ("them" if frame.winner in (0, 1) else "nobody")
                )
                print(
                    f"battle over: winner {winner}, crowns {list(frame.crowns)}; {made}/{sent} plays made",
                    flush=True,
                )
                if match_recorder is not None:
                    match_recorder.end_match(winner, crowns=frame.crowns, ticks=frame.tick,
                                             our_team=getattr(bridge, "team", None),
                                             winner_id=int(frame.winner))
                if battle_over_cb is not None:
                    battle_over_cb(winner)  # may raise _MaxGamesReached (unwinds cleanly)
                continue
            if play is None:
                continue
            where = f"({play.x / 1000:.1f}, {play.y / 1000:.1f})"
            if recorder is not None:
                recorder.record_play(play)
            if match_recorder is not None:
                match_recorder.record_play(play, frame=frame, play_id=next_id)
            if dry_run:
                print(
                    f"t={play.tick} team{bridge.team} would play {play.card} (slot {play.hand_slot}) at {where}",
                    flush=True,
                )
                continue
            link.send_play(next_id, play.hand_slot, play.x, play.y, play.tick)
            inflight[next_id] = play
            waiting_for, next_id, sent = next_id, next_id + 1, sent + 1
            print(
                f"t={play.tick} team{bridge.team} plays {play.card} (slot {play.hand_slot}) at {where}",
                flush=True,
            )
    except (ConnectionError, OSError) as e:
        print(f"connection ended: {e}", flush=True)
    finally:
        link.close()


def _run_with_reconnect(args: argparse.Namespace) -> int:
    """Keep Bridge/Viser alive across app restarts and re-attach when Null's Royale reopens."""
    import subprocess
    from royalebot.bridge import Bridge, BridgeError
    from royalebot.device import AdbMissing, Device
    from royalebot.link import LINK_PORT, frame_bytes
    from royalebot.policy import Refused
    from royaleviser.model import decode_frame

    recorder = None
    if getattr(args, "record_session", None):
        from hog26.firstlight_bridge import SessionRecorder

        recorder = SessionRecorder(args.record_session)
    match_recorder = None
    if getattr(args, "record_matches", None):
        from hog26.firstlight_bridge import MatchRecorder

        match_recorder = MatchRecorder(args.record_matches)
        print(f"play_live: recording every match to {match_recorder.root} "
              f"(losses -> {match_recorder.loss_dir})", flush=True)
    try:
        hero_mode = str(getattr(args, "ability_mode", "auto") or "auto")
        hero_on = bool(getattr(args, "hero_abilities", False))
        # Brain mode needs the FirstLight bridge to synthesize Hero presence;
        # non-FirstLight bots fall back to the local tactical rules.
        hero_bridge_mode = hero_on and _is_firstlight(args.bot) and hero_mode in ("brain", "auto")
        bridge = _make_bridge(args.bot, team=args.team,
                              gate_bias=getattr(args, "fl_gate_bias", None),
                              sample=True if getattr(args, "fl_sample", False) else None,
                              enable_hero_abilities=hero_bridge_mode,
                              anti_leak_ticks=int(getattr(args, "anti_leak_ticks", 40)),
                              bridge_defense_ticks=int(getattr(args, "bridge_defense_ticks", 15)))
        device = Device.from_env(args.serial)
    except (Refused, AdbMissing, BridgeError, OSError, ConnectionError, FileNotFoundError, RuntimeError) as e:
        print(f"royalebot-play: {e}", file=sys.stderr)
        return 2

    publisher = None
    if args.viser:
        from royaleviser.sources import Publisher

        publisher = Publisher()

    # --- auto-requeue (off by default; existing behaviour unchanged) ---
    auto_requeue = bool(getattr(args, "auto_requeue", False))
    max_games = int(getattr(args, "max_games", 0) or 0)
    session = {"w": 0, "l": 0, "d": 0, "games": 0}
    requeue_worker = None
    if auto_requeue and args.dry_run:
        print("play_live: --auto-requeue disabled under --dry-run (no real taps).", flush=True)
        auto_requeue = False
    if auto_requeue:
        from hog26.auto_requeue import RequeueWorker, load_profile

        profile = load_profile(getattr(args, "requeue_profile", None))
        serial = getattr(args, "serial", None) or getattr(device, "serial", None)
        requeue_worker = RequeueWorker(
            profile["buttons"], serial=serial,
            requeue_delay=float(getattr(args, "requeue_delay", 3.0) or 0.0),
        )
        calibrated = sorted(n for n, b in profile["buttons"].items() if b.get("rgb") is not None)
        print(f"play_live: auto-requeue ON (profile={getattr(args, 'requeue_profile', None)}, "
              f"calibrated={calibrated or 'none — run --calibrate'}); "
              "plays match after match until Ctrl+C.", flush=True)
        requeue_worker.start()

    # --- Hero ability tapper (off by default; existing CLI behaviour unchanged) ---
    ability_tapper = None
    if hero_on:
        from hog26.hero_ability import (
            HeroAbilityTapper,
            active_adb_port,
            load_profile as load_ability_profile,
        )

        effective_mode = hero_mode
        if hero_mode in ("brain", "auto") and not _is_firstlight(args.bot):
            print("play_live: --ability-mode brain/auto needs a FirstLight brain; "
                  "using tactical Hero rules.", file=sys.stderr)
            effective_mode = "tactical"
        profile = load_ability_profile(getattr(args, "ability_profile", None))
        active_serial = getattr(args, "serial", None) or getattr(device, "serial", None)
        ability_tapper = HeroAbilityTapper(
            profile, serial=active_serial, mode=effective_mode,
            adb_port=active_adb_port(),
        )
        print(f"play_live: hero abilities ON (mode={effective_mode}, "
              f"profile={getattr(args, 'ability_profile', None)}, "
              f"adb -P {ability_tapper.adb_port} -s {ability_tapper.serial}, "
              f"async daemon thread); calibrate once with "
              "`python -m hog26.hero_ability --calibrate`.", flush=True)
        ability_tapper.start()

    def _on_battle_start() -> None:
        if requeue_worker is not None:
            requeue_worker.set_in_battle(True)
        if ability_tapper is not None:
            ability_tapper.set_in_battle(True)

    def _on_battle_over(winner: str) -> None:
        if requeue_worker is not None:
            requeue_worker.set_in_battle(False)
        if ability_tapper is not None:
            ability_tapper.set_in_battle(False)
        session["games"] += 1
        session["w" if winner == "us" else "l" if winner == "them" else "d"] += 1
        if auto_requeue or max_games > 0:
            print(_session_line(session, max_games), flush=True)
        if max_games > 0 and session["games"] >= max_games:
            raise _MaxGamesReached()

    mode = "Dry run: plays are shown, not made." if args.dry_run else "Plays are made."
    attempt = 0
    waiting_logged = False
    try:
        while True:
            try:
                link = _connect_link(device, dry_run=args.dry_run)
            except (Refused, _PermanentLinkError) as e:
                print(f"royalebot-play: {e}", file=sys.stderr)
                return 2
            except (ConnectionError, OSError, RuntimeError, subprocess.TimeoutExpired) as e:
                if not waiting_logged:
                    prefix = "waiting for Null's Royale to reopen" if attempt > 0 else "waiting for Null's Royale"
                    print(f"play_live: {prefix} ({e}); retrying every {RECONNECT_POLL_SECONDS:.1f}s (Ctrl+C to quit)...", flush=True)
                    waiting_logged = True
                time.sleep(RECONNECT_POLL_SECONDS)
                continue

            waiting_logged = False
            if attempt == 0:
                print(f"bot loaded ({args.bot}); waiting for a battle. {mode}", flush=True)
            else:
                print(f"reconnected to game link (#{attempt}); waiting for a battle. {mode}", flush=True)
            attempt += 1

            try:
                _play_session(
                    link,
                    bridge,
                    dry_run=args.dry_run,
                    publisher=publisher,
                    decode_frame=decode_frame,
                    frame_bytes=frame_bytes,
                    recorder=recorder,
                    match_recorder=match_recorder,
                    battle_start_cb=_on_battle_start,
                    battle_over_cb=_on_battle_over,
                    ability_tapper=ability_tapper,
                )
            except _MaxGamesReached:
                print(f"play_live: --max-games {max_games} reached.", flush=True)
                print(_session_line(session, max_games), flush=True)
                return 0
            except BridgeError as e:
                print(f"royalebot-play: {e}", file=sys.stderr)
                return 1
            device.remove_forward(LINK_PORT)
            print(
                f"play_live: waiting for Null's Royale to reopen on {device.serial} "
                f"(checking every {RECONNECT_POLL_SECONDS:.1f}s, Ctrl+C to quit)...",
                flush=True,
            )
            waiting_logged = True
            time.sleep(RECONNECT_POLL_SECONDS)
    except KeyboardInterrupt:
        print("\nplay_live: stopped by user.", flush=True)
        if session["games"] or auto_requeue or max_games > 0:
            print(_session_line(session, max_games), flush=True)
        return 0
    finally:
        if ability_tapper is not None:
            ability_tapper.stop()
        if requeue_worker is not None:
            requeue_worker.stop()
            requeue_worker.join(timeout=3.0)
        device.remove_forward(LINK_PORT)
        if publisher is not None:
            publisher.close()
        close = getattr(bridge, "close", None)
        if close is not None:
            close()
        if recorder is not None:
            recorder.close()
        if match_recorder is not None:
            match_recorder.close()


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--greedy" in argv:
        print(
            "play_live: --greedy is blocked. Argmax makes ckpt-5158528 play 0.0 cards/game "
            "(it freezes). Use --mode sharp (96.5% policy) or --mode sampled (93.0%).",
            file=sys.stderr,
        )
        return 2

    parser = argparse.ArgumentParser(
        prog="play_live",
        description="royalebot-play with a safe decoder: --mode sharp (sharp_tau025) or sampled.",
    )
    parser.add_argument("--mode", choices=("sharp", "sampled", "factorized"), default="sampled")
    parser.add_argument("--bot", default=DEFAULT_BOT, help="bot folder, or firstlight:<alias|checkpoint> (default: %(default)s)")
    parser.add_argument("--record-session", help="append raw frames+plays JSONL to this path (off by default)")
    parser.add_argument("--record-matches", nargs="?", const=DEFAULT_MATCH_DIR, default=None,
                        metavar="DIR",
                        help="store each match as its own JSONL under DIR plus index.jsonl and "
                             "losses/ (default path when flag given with no value: %(const)s; off by default)")
    parser.add_argument("--fl-gate-bias", type=float, default=None,
                        help="FirstLight only: ACT-gate logit bias (Path-1 verified dose +1.5; env FIRSTLIGHT_GATE_BIAS)")
    parser.add_argument("--fl-sample", action="store_true",
                        help="FirstLight only: stochastic gate/candidate sampling instead of argmax")
    parser.add_argument("--anti-leak-ticks", type=int, default=40,
                        help="FirstLight only: consecutive full-elixir (>=9.8, tick>=120) frames with a "
                             "legal candidate before a WAIT gate is overridden to the model's own "
                             "argmax ACT (40 frames = 2.0 s; 0 disables)")
    parser.add_argument("--bridge-defense-ticks", type=int, default=15,
                        help="FirstLight only: minimum tick gap between immediate defensive ACTs fired "
                             "when a fresh enemy troop reaches the bridge zone. Plays the model's own "
                             "forced-ACT argmax, never a hand-picked card (0 disables)")
    parser.add_argument("--serial", help="device serial (default: the one attached phone)")
    parser.add_argument("--team", type=int, choices=(0, 1), help="your seat, when it cannot be detected")
    parser.add_argument("--viser", action="store_true", help="stream the match to RoyaleViser")
    parser.add_argument("--dry-run", action="store_true", help="show plays, do not make them")
    parser.add_argument("--check", action="store_true", help="offline smoke test, no phone needed")
    parser.add_argument(
        "--auto-reconnect",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="wait for Null's Royale to reopen and re-attach after disconnect (default: enabled)",
    )
    parser.add_argument("--auto-requeue", action="store_true",
                        help="play match after match: ADB worker taps calibrated buttons "
                             "while out of battle until Ctrl+C (default: off)")
    parser.add_argument("--requeue-profile", default="artifacts/requeue_profile.json",
                        help="auto-requeue calibration profile (default: %(default)s)")
    parser.add_argument("--hero-abilities", action="store_true",
                        help="tap Hero Musketeer's ability via async ADB (strict -P 5039; default: off)")
    parser.add_argument("--ability-mode", choices=("auto", "brain", "tactical"), default="auto",
                        help="auto: brain when the model emits, else tactical; brain: model only; "
                             "tactical: local high-value target rules (default: %(default)s)")
    parser.add_argument("--ability-profile", default="artifacts/ability_profile.json",
                        help="Hero ability calibration profile (default: %(default)s)")
    parser.add_argument("--max-games", type=int, default=0,
                        help="stop after N games (default: 0 = unlimited until Ctrl+C)")
    parser.add_argument("--requeue-delay", type=float, default=3.0,
                        help="seconds to wait after battle over before polling buttons (default: %(default)s)")
    args = parser.parse_args(argv)

    _auto_adb()
    if _is_firstlight(args.bot):
        fl_spec = args.bot.split(":", 1)[1]
        print(f"play_live: FirstLight brain active ({args.bot}); --mode is ignored.")
        if args.fl_gate_bias or args.fl_sample:
            print(f"play_live: FL decode gate_bias={args.fl_gate_bias} sample={args.fl_sample}")
        if args.check:
            from hog26.firstlight_bridge import _check_spec

            return _check_spec(fl_spec, anti_leak_ticks=int(args.anti_leak_ticks))
        if args.auto_reconnect:
            return _run_with_reconnect(args)
        # Non-reconnect live run: reuse the reconnect loop's first session by
        # forcing auto-reconnect semantics (a single session then Ctrl+C).
        return _run_with_reconnect(args)
    if args.mode == "sharp":
        _install_sharp_decoder()
        print(f"play_live: sharp decoder active ({SHARP_PLUGIN}) — joint-argmax (may starve spells).")
    elif args.mode == "factorized":
        _install_decoder(FACTORIZED_PLUGIN)
        print(
            f"play_live: factorized decoder active ({FACTORIZED_PLUGIN}) — "
            "Bernoulli gate + marginal-card sample + tile temp 0.2."
        )
    else:
        print(
            f"play_live: sampled decoder active (royalebot default) from {args.bot}; "
            "uses the artifact's baked NOOP calibration."
        )

    if args.check:
        return _offline_check(args.bot)

    if args.auto_reconnect:
        return _run_with_reconnect(args)

    from royalebot.play import main as play_main

    if args.auto_requeue or args.max_games > 0:
        print("play_live: --auto-requeue/--max-games need the reconnect loop; "
              "ignored with --no-auto-reconnect.", file=sys.stderr)
    if args.hero_abilities:
        print("play_live: --hero-abilities needs the reconnect loop; "
              "ignored with --no-auto-reconnect.", file=sys.stderr)
    passthrough = ["--bot", args.bot]
    if args.serial:
        passthrough += ["--serial", args.serial]
    if args.team is not None:
        passthrough += ["--team", str(args.team)]
    if args.viser:
        passthrough.append("--viser")
    if args.dry_run:
        passthrough.append("--dry-run")
    return play_main(passthrough)


if __name__ == "__main__":
    raise SystemExit(main())