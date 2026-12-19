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
* ``--check`` runs an offline smoke test (no phone): builds the RoyaleBot ``Bridge`` with the
  chosen decoder and steps synthetic frames, reporting card plays and inference latency.
* ``--auto-reconnect`` (enabled by default; disable with ``--no-auto-reconnect``) catches
  post-match ``connection ended`` / socket drops, waits cleanly for Null's Royale to reopen on
  the phone, and re-attaches without restarting the command.
* ``--auto-requeue`` (off by default) plays match after match until ``Ctrl+C``: a background
  worker (``hog26.auto_requeue``, strict ``adb -P 5039``) taps color-calibrated
  post-match/conformation/Battle buttons ONLY while out of battle. Calibrate once with
  ``python -m hog26.auto_requeue --calibrate``. ``--max-games N`` stops after N games
  (``0`` = unlimited).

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


def _make_bridge(bot: str, team, gate_bias=None, sample=None):
    if _is_firstlight(bot):
        from hog26.firstlight_bridge import FirstLightBridge

        return FirstLightBridge(bot.split(":", 1)[1], team=team, gate_bias=gate_bias, sample=sample)
    from royalebot.bridge import Bridge

    return Bridge(bot, team=team, greedy=False)


def _play_session(link, bridge, *, dry_run: bool, publisher, decode_frame, frame_bytes, recorder=None,
                  battle_start_cb=None, battle_over_cb=None) -> None:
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
                    if not ok:
                        print(f"  not made: {body.get('reason')}", flush=True)
                continue
            if msg.kind != "frame":
                continue
            frame = decode_frame(frame_bytes(msg))
            if recorder is not None:
                recorder.record_frame(frame)
            if publisher is not None:
                publisher.publish(frame)
            if not frame.game_over and not in_battle:
                in_battle, sent, made = True, 0, 0
                inflight.clear()
                print(f"battle at tick {frame.tick}", flush=True)
                if battle_start_cb is not None:
                    battle_start_cb()
            play = bridge.step(frame)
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
                if battle_over_cb is not None:
                    battle_over_cb(winner)  # may raise _MaxGamesReached (unwinds cleanly)
                continue
            if play is None:
                continue
            where = f"({play.x / 1000:.1f}, {play.y / 1000:.1f})"
            if recorder is not None:
                recorder.record_play(play)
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
    try:
        bridge = _make_bridge(args.bot, team=args.team,
                              gate_bias=getattr(args, "fl_gate_bias", None),
                              sample=True if getattr(args, "fl_sample", False) else None)
        device = Device.from_env(args.serial)
        if _is_firstlight(args.bot):
            try:
                from hog26.ability_tap import AbilityTapper

                bridge.ability_tapper = AbilityTapper(serial=device.serial)
                bridge.auto_ability = True
                print(f"play_live: ability buttons enabled (auto_ability=on, "
                      f"{bridge.ability_tapper.profile})", flush=True)
            except Exception as exc:
                print(f"play_live: ability buttons unavailable ({exc})", flush=True)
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

    def _on_battle_start() -> None:
        if requeue_worker is not None:
            requeue_worker.set_in_battle(True)

    def _on_battle_over(winner: str) -> None:
        if requeue_worker is not None:
            requeue_worker.set_in_battle(False)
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
                    battle_start_cb=_on_battle_start,
                    battle_over_cb=_on_battle_over,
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
    parser.add_argument("--fl-gate-bias", type=float, default=None,
                        help="FirstLight only: ACT-gate logit bias (Path-1 verified dose +1.5; env FIRSTLIGHT_GATE_BIAS)")
    parser.add_argument("--fl-sample", action="store_true",
                        help="FirstLight only: stochastic gate/candidate sampling instead of argmax")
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

            return _check_spec(fl_spec)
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