"""Accurate Gym v2 rollout wrapper (NEW, opt-in, closes 3 rollout gaps).

Builds on ``hog26.accurate_gym.build_accurate_env`` without editing it, adding
the 3 calibrated ``CalibratedEnv26`` behaviors that were previously absent from
training rollouts:

1. ``cycle_delay_ticks`` (calibrated ``38`` ticks):
   Splits total ``deploy_delay_ticks`` (``40``) into a native engine delay of
   ``max(0, deploy_delay_ticks - cycle_delay_ticks)`` (``2`` ticks) plus a
   per-seat shadow queue holding submitted card plays for ``cycle_delay_ticks``
   before releasing them to the engine — matching ``CalibratedEnv26:440,571``.
   Hero ability button actions bypass the 38-tick card shadow queue and go
   straight to the engine. Supports symmetric ``int`` or asymmetric
   ``(blue, red)`` tuples for ``deploy_delay_ticks`` / ``cycle_delay_ticks``.
2. ``elixir_regen_scale`` (default ``1.0``):
   Provides ``corrected_battle_state()`` using ``msgspec.structs.replace``
   relative to reset elixir (matching ``CalibratedEnv26:621-629``) without
   mutating or falsifying the engine's measured ``MANA_REGEN_MS_1X=28000``
   ledger. Default is ``1.0`` because scaling the net delta from 6000 with
   ``0.99`` caps full elixir at ``6000 + (10000 - 6000) * 0.99 = 9960``,
   preventing the policy from ever observing ``10.00`` elixir.
3. ``action_mask_mode`` (calibrated ``"relaxed"``):
   Provides ``check_relaxed_action(...)`` blocking duplicate pending shadow
   slots while relaxing ``TOO_EARLY``, ``CARD_PENDING``, and
   ``NOT_ENOUGH_ELIXIR`` (matching ``CalibratedEnv26:654-669``).

``use_live_exec_ticks`` remains honestly marked replay-only because rollouts
have no recorded live play timestamps.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from hog26.accurate_gym import (
    CALIBRATION_PATH,
    build_accurate_env,
    load_calibration,
)
from hog26.league4_sim import DEFAULT_CLIENT, DEFAULT_DECISION_MS, HOG26_HERO_IG, DeckSpec

VALID_MASK_MODES: tuple[str, ...] = ("engine", "live_pending", "relaxed")

# Live ladder level profile measured from the 351 recorded games: own cards and
# towers are L15 (multiplier 372/100): tower max_hp [king 7032, princess 4424,
# princess 4424]; Hog 2466, Musketeer 1049, IceGolemite 1785, Skeletons 119,
# Cannon 1197, IceSpirits 312.  Legacy calibration used L16 towers (7728/4858).
LIVE_TOWER_LEVEL = 15
LIVE_LEVEL_PROFILE = "live_l15"
LEGACY_CALIBRATED_TOWER_LEVEL = 16
LIVE_TOWER_MAX_HP = (7032, 4424, 4424)


def _parse_delay_pair(value: int | tuple[int, int] | Sequence[int], name: str) -> tuple[int, int]:
    """Normalize a non-negative delay specified as ``int`` or ``(blue, red)`` pair."""
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError(f"{name} pair must have length 2, got {value!r}")
        b, r = int(value[0]), int(value[1])
    else:
        b = r = int(value)
    if b < 0 or r < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return (b, r)


def _collapse_pair(pair: tuple[int, int]) -> int | tuple[int, int]:
    return pair[0] if pair[0] == pair[1] else pair


@dataclass(frozen=True)
class ShadowQueuedAction:
    """One action held in the per-seat shadow cycle queue."""

    due_tick: int
    submit_tick: int
    seat: int
    action: Any
    hand_slot: int | None
    seq: int


def is_wait_action(action: Any) -> bool:
    """Return True for a WAIT action in int or dict representation."""
    if action is None:
        return True
    if isinstance(action, int):
        return action == 0
    if isinstance(action, Mapping):
        kind = action.get("kind")
        if kind is not None:
            return str(kind) == "wait"
        idx = action.get("action")
        if isinstance(idx, int):
            return idx == 0
    return False


def is_ability_action(action: Any, *, tiles_per_slot: int | None = None) -> bool:
    """Return True for Hero ability button actions that bypass card shadow delay."""
    if isinstance(action, Mapping):
        return str(action.get("kind", "")) == "activate_ability"
    if isinstance(action, int) and tiles_per_slot is not None and tiles_per_slot > 0:
        return action >= 1 + 4 * int(tiles_per_slot)
    return False


def extract_hand_slot(action: Any, *, tiles_per_slot: int | None = None) -> int | None:
    """Best-effort hand slot extraction for duplicate-pending blocking."""
    if isinstance(action, Mapping):
        hs = action.get("hand_slot")
        return int(hs) if hs is not None else None
    if isinstance(action, int) and action > 0 and tiles_per_slot and tiles_per_slot > 0:
        return (action - 1) // tiles_per_slot
    return None


def project_elixir_state(
    state: Any,
    base_elixir_milli: list[int] | tuple[int, ...],
    scale: float,
) -> Any:
    """Return a non-mutating state copy with projected elixir regen scale.

    Note: when ``scale != 1.0``, scaling the net delta relative to ``base``
    (e.g. ``0.99`` from ``6000``) caps full elixir below ``10_000``
    (``6000 + 4000 * 0.99 = 9960``), so ``1.0`` is the calibrated default.
    """
    if abs(float(scale) - 1.0) <= 1e-9 or not base_elixir_milli:
        return state
    import msgspec

    players = []
    for t, p in enumerate(state.players):
        base = int(base_elixir_milli[t])
        delta = int(round((int(p.elixir_milli) - base) * float(scale)))
        val = max(0, min(10_000, base + delta))
        players.append(msgspec.structs.replace(p, elixir_milli=val))
    return msgspec.structs.replace(state, players=players)


def _fresh_shadow_stats() -> dict[str, int]:
    return {
        "submitted_actions": 0,
        "delivered_actions": 0,
        "ability_direct_actions": 0,
        "staggered_actions": 0,
        "flushed_on_terminal": 0,
    }


class AccurateGymV2Env:
    """Rollout wrapper layering shadow cycle delay, regen scale, and mask mode."""

    def __init__(
        self,
        inner: Any,
        *,
        deploy_delay_ticks: int | tuple[int, int] = 40,
        cycle_delay_ticks: int | tuple[int, int] = 38,
        elixir_regen_scale: float = 1.0,
        action_mask_mode: str = "relaxed",
        calibration_source: str = str(CALIBRATION_PATH),
    ) -> None:
        if action_mask_mode not in VALID_MASK_MODES:
            raise ValueError(
                f"action_mask_mode must be one of {VALID_MASK_MODES}, got {action_mask_mode!r}"
            )
        deploy_pair = _parse_delay_pair(deploy_delay_ticks, "deploy_delay_ticks")
        cycle_pair = _parse_delay_pair(cycle_delay_ticks, "cycle_delay_ticks")
        engine_pair = (
            max(0, deploy_pair[0] - cycle_pair[0]),
            max(0, deploy_pair[1] - cycle_pair[1]),
        )
        self._inner = inner
        self._deploy_delay_pair = deploy_pair
        self._cycle_delay_pair = cycle_pair
        self._engine_delay_pair = engine_pair
        self.deploy_delay_ticks: int | tuple[int, int] = _collapse_pair(deploy_pair)
        self.cycle_delay_ticks: int | tuple[int, int] = _collapse_pair(cycle_pair)
        self.engine_delay_ticks: int | tuple[int, int] = _collapse_pair(engine_pair)
        # Default 1.0 avoids net-delta cap (6000 + (10000 - 6000) * 0.99 = 9960 < 10000).
        self.elixir_regen_scale = float(elixir_regen_scale)
        self.action_mask_mode = action_mask_mode
        self._base_elixir_milli: list[int] | None = None
        self._queues: dict[int, deque[ShadowQueuedAction]] = {0: deque(), 1: deque()}
        self._last_delivered: dict[int, ShadowQueuedAction | None] = {0: None, 1: None}
        self._seq = 0
        self.shadow_stats: dict[str, int] = _fresh_shadow_stats()
        self._tiles_per_slot = self._infer_tiles_per_slot(inner)
        self.accurate_gym_v2_info: dict[str, Any] = {
            "wired_at_env_or_wrapper_level": {
                "deploy_delay_ticks": self.deploy_delay_ticks,
                "cycle_delay_ticks": self.cycle_delay_ticks,
                "engine_command_delay_ticks": self.engine_delay_ticks,
                "elixir_regen_scale": self.elixir_regen_scale,
                "action_mask_mode": self.action_mask_mode,
            },
            "replay_only_not_applicable_to_rollouts": ["use_live_exec_ticks"],
            "calibration_source": calibration_source,
        }

    @staticmethod
    def _infer_tiles_per_slot(env: Any) -> int | None:
        arena = getattr(env, "arena", None)
        tx = getattr(arena, "tiles_x", None)
        ty = getattr(arena, "tiles_y", None)
        if tx is not None and ty is not None:
            return int(tx) * int(ty)
        # Real ClashParallelEnv exposes its grid on the action parser
        # (nx * ny), not an `arena` object. Without this fallback
        # _tiles_per_slot is None and integer ability actions (>= n_tile_actions)
        # are misclassified as card plays and wrongly held in the shadow queue.
        parser = getattr(env, "action_parser", None)
        pnx = getattr(parser, "nx", None)
        pny = getattr(parser, "ny", None)
        if pnx is not None and pny is not None:
            return int(pnx) * int(pny)
        return None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        self._queues = {0: deque(), 1: deque()}
        self._last_delivered = {0: None, 1: None}
        self._seq = 0
        self.shadow_stats = _fresh_shadow_stats()
        out = self._inner.reset(*args, **kwargs)
        st = self._inner.battle_state
        self._base_elixir_milli = [int(p.elixir_milli) for p in st.players]
        return out

    def pending_slots(self, seat: int) -> set[int]:
        return {
            item.hand_slot
            for item in self._queues[int(seat)]
            if item.hand_slot is not None
        }

    def pending_count(self, seat: int | None = None) -> int:
        if seat is None:
            return len(self._queues[0]) + len(self._queues[1])
        return len(self._queues[int(seat)])

    def flush_pending(self) -> int:
        """Clear all queued shadow actions and record them as flushed."""
        leftover = self.pending_count()
        self.shadow_stats["flushed_on_terminal"] += leftover
        self._queues = {0: deque(), 1: deque()}
        self._last_delivered = {0: None, 1: None}
        return leftover

    def last_delivered_actions(self) -> dict[int, ShadowQueuedAction | None]:
        """Return shadow-queue action metadata popped for each seat on the last step."""
        return dict(self._last_delivered)

    def last_refusals(self) -> list[Any]:
        """Return non-OK ``DeployResult`` entries from the last inner engine step."""
        results = getattr(self._inner, "last_results", None)
        if results is None:
            results = getattr(getattr(self._inner, "engine", None), "last_results", None)
        if not results:
            return []
        return [r for r in results if int(getattr(r, "status", 0)) != 0]

    def check_relaxed_action(self, seat: int, hand_slot: int | None) -> tuple[bool, str]:
        """Enforce shadow pending-slot exclusivity while allowing relaxed masks."""
        if self.action_mask_mode in ("live_pending", "relaxed") and hand_slot is not None:
            if hand_slot in self.pending_slots(seat):
                return False, "pending_slot"
        return True, "OK"

    def _pop_due_action(self, seat: int, current_tick: int) -> tuple[Any, ShadowQueuedAction | None]:
        q = self._queues[seat]
        if not q:
            return 0, None
        if q[0].due_tick <= current_tick:
            item = q.popleft()
            self.shadow_stats["delivered_actions"] += 1
            return item.action, item
        return 0, None

    def step(self, actions: Mapping[str, Any]) -> Any:
        if self._cycle_delay_pair == (0, 0):
            self._last_delivered = {0: None, 1: None}
            return self._inner.step(actions)

        st = self._inner.battle_state
        tick = int(getattr(st, "tick", 0))
        seat_names = ("blue", "red")
        to_engine: dict[str, Any] = {}
        delivered: dict[int, ShadowQueuedAction | None] = {0: None, 1: None}

        for seat, name in enumerate(seat_names):
            raw_act = actions.get(name, 0)
            if is_ability_action(raw_act, tiles_per_slot=self._tiles_per_slot):
                # Hero ability buttons bypass the card shadow queue. If a card
                # is simultaneously due on this seat, it stays at the head of
                # `_queues[seat]` and pops on the next step (one cmd/team/step).
                to_engine[name] = raw_act
                self.shadow_stats["ability_direct_actions"] += 1
                delivered[seat] = None
                continue

            seat_cycle_delay = self._cycle_delay_pair[seat]
            if seat_cycle_delay == 0:
                to_engine[name] = raw_act
                delivered[seat] = None
                continue

            if not is_wait_action(raw_act):
                slot = extract_hand_slot(raw_act, tiles_per_slot=self._tiles_per_slot)
                self._seq += 1
                q = self._queues[seat]
                due = tick + seat_cycle_delay
                if q and due <= q[-1].due_tick:
                    due = q[-1].due_tick + 1
                    self.shadow_stats["staggered_actions"] += 1
                q.append(
                    ShadowQueuedAction(
                        due_tick=due,
                        submit_tick=tick,
                        seat=seat,
                        action=raw_act,
                        hand_slot=slot,
                        seq=self._seq,
                    )
                )
                self.shadow_stats["submitted_actions"] += 1
            act, item = self._pop_due_action(seat, tick)
            to_engine[name] = act
            delivered[seat] = item

        out = self._inner.step(to_engine)
        self._last_delivered = delivered
        st2 = self._inner.battle_state
        if getattr(st2, "game_over", False):
            self.flush_pending()
        return out

    def corrected_battle_state(self) -> Any:
        """Return non-mutating battle state with calibrated ``elixir_regen_scale``."""
        st = self._inner.battle_state
        if self._base_elixir_milli is None:
            return st
        return project_elixir_state(st, self._base_elixir_milli, self.elixir_regen_scale)

    def close(self) -> Any:
        return self._inner.close()


def build_accurate_env_v2(
    blue: DeckSpec = HOG26_HERO_IG,
    red: DeckSpec | str = "l4_bowler_gs_ram",
    *,
    client: str = DEFAULT_CLIENT,
    decision_ms: int = DEFAULT_DECISION_MS,
    calibration: Mapping[str, Any] | None = None,
    reward: Any = None,
    ability_buttons: bool | None = None,
    enable_shadow_cycle_delay: bool = True,
    deploy_delay_ticks: int | tuple[int, int] | None = None,
    cycle_delay_ticks: int | tuple[int, int] | None = None,
    elixir_regen_scale: float = 1.0,
    action_mask_mode: str | None = None,
    tower_level: int = LIVE_TOWER_LEVEL,
    **env_kwargs: Any,
) -> AccurateGymV2Env:
    """Build ``AccurateGymV2Env`` using verified ``calibration.json`` defaults.

    Default level profile is the live L15 profile measured from the 351 recorded
    games (``tower_level=15`` -> engine tower max_hp ``[king 7032, princess
    4424, princess 4424]``; cards L15 -> Hog 2466, Musketeer 1049, IceGolemite
    1785, Skeletons 119, Cannon 1197, IceSpirits 312).  The legacy calibration
    used L16 (7728/4858); pass ``tower_level=16`` for that legacy profile.

    Note: ``elixir_regen_scale`` defaults to ``1.0`` (not ``calibration.json``'s
    ``0.99``) so full elixir reaches ``10_000`` instead of capping at ``9960``.
    Pass ``elixir_regen_scale=cfg["elixir_regen_scale"]`` explicitly to opt in.
    """
    cfg = load_calibration() if calibration is None else calibration
    raw_deploy = cfg["deploy_delay_ticks"] if deploy_delay_ticks is None else deploy_delay_ticks
    raw_cycle = (
        (cfg.get("cycle_delay_ticks", 0) if enable_shadow_cycle_delay else 0)
        if cycle_delay_ticks is None
        else cycle_delay_ticks
    )
    deploy_pair = _parse_delay_pair(raw_deploy, "deploy_delay_ticks")
    cycle_pair = _parse_delay_pair(raw_cycle, "cycle_delay_ticks")
    engine_pair = (
        max(0, deploy_pair[0] - cycle_pair[0]),
        max(0, deploy_pair[1] - cycle_pair[1]),
    )
    engine_delay = _collapse_pair(engine_pair)
    regen_scale = float(elixir_regen_scale)
    mask_mode = str(cfg.get("action_mask_mode", "engine") if action_mask_mode is None else action_mask_mode)

    # accurate_gym.build_accurate_env reads its module-level
    # CALIBRATED_TOWER_LEVEL at build time (for both tower_levels and card
    # levels).  Set it for this build only and restore immediately so callers
    # asking for legacy L16 via tower_level=16 still work and there is no
    # persistent global change.
    import hog26.accurate_gym as _accurate_gym

    level = int(tower_level)
    if level not in (15, 16):
        # Engine supports wider levels, but only the two calibrated profiles
        # (live L15 and legacy L16) are validated for this add-on.
        if level < 1 or level > 16:
            raise ValueError(f"tower_level must be 1..16, got {tower_level!r}")
    prev_level = int(_accurate_gym.CALIBRATED_TOWER_LEVEL)
    _accurate_gym.CALIBRATED_TOWER_LEVEL = level
    try:
        inner = build_accurate_env(
            blue,
            red,
            client=client,
            command_delay_ticks=engine_delay,
            decision_ms=decision_ms,
            calibration=cfg,
            reward=reward,
            ability_buttons=ability_buttons,
            **env_kwargs,
        )
    finally:
        _accurate_gym.CALIBRATED_TOWER_LEVEL = prev_level
    env = AccurateGymV2Env(
        inner,
        deploy_delay_ticks=_collapse_pair(deploy_pair),
        cycle_delay_ticks=_collapse_pair(cycle_pair),
        elixir_regen_scale=regen_scale,
        action_mask_mode=mask_mode,
    )
    env.accurate_gym_v2_info.setdefault("wired_at_env_or_wrapper_level", {})[
        "tower_level"
    ] = level
    env.accurate_gym_v2_info["wired_at_env_or_wrapper_level"][
        "level_profile"
    ] = LIVE_LEVEL_PROFILE if level == LIVE_TOWER_LEVEL else f"legacy_l{level}"
    env.accurate_gym_v2_info["wired_at_env_or_wrapper_level"][
        "tower_max_hp_expected"
    ] = list(LIVE_TOWER_MAX_HP) if level == LIVE_TOWER_LEVEL else [7728, 4858, 4858]
    return env
