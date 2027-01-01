"""Action-history-synchronized FirstLight bridge (Phase 2A, P0-A).

Problem (Phase 1 §3): the enhanced serve process records *its own* decoded
action into the tensorizer (``tensorizer.record_action``) at act time, before
``FirstLightBridge._step`` post-processes it.  When the anti-leak guard
(default ON, 40 ticks) or bridge-defense guard executes the server's
forced-ACT action instead of the model's WAIT, when the bridge drops an
action (elixir sanity / building blocked), nudges a building tile, or the
client refuses a deployment, the tensorizer's ``previous_action`` — the
LSTM's only record of what was executed — diverges from reality.

Verified semantics (refs/FirstLight_CR_yes_delay/.../tensorizer.py:427-466):
``record_action`` **replaces** ``_previous_action`` wholesale from the given
sequence; it does not append history and does not itself deduct elixir
(tracker state comes from observation events).  The debug server's
``commit_action`` op (hog26/fl_debug_server.py:78-100) re-records a stored
sequence (model / forced / wait / per-slot) against the last act batch.
Committing is therefore a true reconciliation, not a double-append — as
long as it is sent before the next ``act`` overwrites ``last_batch``.

Integration shape: a plain subclass overriding only ``_launch`` (force the
enhanced debug server, which owns ``commit_action``), ``_request`` (capture
the last act response), ``_actions_to_play`` (decide + send the commit after
the parent's unchanged conversion), ``sent`` (refusal reconciliation while
the refused act is still the server's last batch), and ``reset``.  No
monkey-patching; the parent conversion logic is reused verbatim via
``super()``.  Adoption by ``hog26.play_live`` requires editing that
protected file — see the exact patch proposal in
``artifacts/Everlight_blue_league_r3/PHASE2A_IMPLEMENTATION_REPORT.md``.
This subclass is usable today by new callers (e.g. ``eval_league4_safe``).

Known limitations (documented, counted in ``stats`` where applicable):
- Building-tile nudges commit via the Phase-2B ``slot_cell`` server mode
  (explicit executed target cell); if that mode is unavailable the bridge
  falls back to the plain ``slot`` commit and counts ``commit_tile_approx``.
- Queued second micro-actions are recorded at decision time as part of the
  model sequence; if the queued action is later dropped, previous_action
  still contains it (no server mode expresses "first micro only").
- Refusals that arrive after a subsequent act cannot be committed safely
  (``last_batch`` has moved on); counted as ``refusal_commit_missed``.
"""

from __future__ import annotations

from typing import Any

from hog26.firstlight_bridge import FirstLightBridge


def _grid_of(play: Any) -> tuple[int, int]:
    return (int(play.x) // 1000, int(play.y) // 1000)


def decide_commit(
    model_actions: list[dict[str, Any]],
    gate_wait: bool,
    executed: Any | None,
) -> tuple[str, int | None, str] | None:
    """Pure decision: which ``commit_action`` (if any) reconciles history?

    ``executed`` is the ``Play`` the parent bridge actually produced (or
    ``None`` when it produced nothing).  Returns ``(mode, hand_slot, reason)``
    or ``None`` when the server's recorded action already matches reality.
    """
    play_cards = [a for a in (model_actions or []) if str(a.get("kind")) == "play_card"]
    if executed is None:
        if gate_wait or not model_actions:
            return None  # WAIT recorded, WAIT executed
        if play_cards:
            return ("wait", None, "dropped")  # model ACTed, bridge executed nothing
        return None  # e.g. ability-only actions are handled outside play_card
    # Something was executed.
    if gate_wait or not play_cards:
        return ("forced", None, "forced_act")  # model WAITed; forced ACT executed
    first = play_cards[0]
    if int(executed.hand_slot) != int(first.get("hand_slot", -1)):
        return ("slot", int(executed.hand_slot), "slot_substituted")
    target = first.get("target_grid")
    if target is not None and _grid_of(executed) != (int(target[0]), int(target[1])):
        return ("slot_cell", int(executed.hand_slot), "tile_adjusted")
    return None  # executed == model's first action; already recorded correctly


class SyncedFirstLightBridge(FirstLightBridge):
    """FirstLightBridge that commits the actually-executed action per act."""

    def __init__(self, spec: str, *, synced: bool = True, **kwargs: Any) -> None:
        self._synced = bool(synced)
        self._last_act_resp: dict[str, Any] | None = None
        self._act_serial = 0
        self._commit_pending_serial: int | None = None
        self._play_act_serial: dict[tuple[int, int, str], int] = {}
        self.last_decision: dict[str, Any] | None = None
        self.last_refusal: dict[str, Any] | None = None
        super().__init__(spec, **kwargs)
        if self._synced:
            # commit_action needs the enhanced debug server even when no
            # gate/sample/anti-leak knob would otherwise select it (Task 19.2).
            self._enhanced_server = True
            self.commit_sync = True

    # -- server selection: synced mode needs the enhanced debug server ----
    def _launch(self) -> None:
        if not getattr(self, "_synced", False):
            return super()._launch()
        if self._proc is not None and self._proc.poll() is None:
            return
        from pathlib import Path

        server = Path(__file__).with_name("fl_debug_server.py")
        import sys

        cmd = [sys.executable, str(server), str(self.tree), str(self.checkpoint)]
        import subprocess

        self._proc = subprocess.Popen(
            cmd,
            cwd=str(self.tree), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1,
        )
        self.stats["launches"] += 1

    # -- capture act responses --------------------------------------------
    def _request(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        resp = super()._request(payload)
        if payload.get("op") == "act" and resp and resp.get("ok"):
            self._last_act_resp = resp
            self._act_serial = int(getattr(self, "_act_serial", 0)) + 1
            self._commit_pending_serial = self._act_serial
            gate = (resp.get("debug") or {}).get("gate")
            if gate == 0:
                self.stats["sync_gate_wait"] += 1
            elif gate == 1:
                self.stats["sync_gate_act"] += 1
        return resp

    # -- commit sender ------------------------------------------------------
    def _send_commit(
        self, mode: str, hand_slot: int | None = None, *, reason: str = "",
        target_cell: int | None = None,
    ) -> dict[str, Any] | None:
        payload: dict[str, Any] = {"op": "commit_action", "mode": mode}
        if mode in ("slot", "slot_cell"):
            payload["hand_slot"] = int(hand_slot if hand_slot is not None else -1)
        if mode == "slot_cell" and target_cell is not None:
            payload["target_cell"] = int(target_cell)
        resp = self._request(payload)
        ok = bool(resp and resp.get("ok"))
        if mode == "slot_cell" and not ok:
            # Server without the Phase-2B mode (older debug server): fall
            # back to the per-slot sequence so history still names the
            # executed card (tile remains the model's — counted).
            self.stats["commit_slot_fallback"] += 1
            payload = {"op": "commit_action", "mode": "slot",
                       "hand_slot": int(hand_slot if hand_slot is not None else -1)}
            resp = self._request(payload)
            ok = bool(resp and resp.get("ok"))
            mode = "slot"
        self.stats[f"commit_{mode}"] += 1
        if not ok:
            self.stats["commit_failed"] += 1
        if reason == "tile_adjusted" and mode == "slot":
            self.stats["commit_tile_approx"] += 1
        return resp

    # -- main reconciliation point ------------------------------------------
    def _actions_to_play(self, frame: Any, team: int, actions: list[dict[str, Any]]):
        play = super()._actions_to_play(frame, team, actions)
        if not getattr(self, "_synced", False):
            return play
        pending = getattr(self, "_commit_pending_serial", None)
        current = int(getattr(self, "_act_serial", 0))
        if pending is None or pending != current:
            return play  # no uncommitted act batch (e.g. direct calls in tests)
        self._commit_pending_serial = None
        resp = getattr(self, "_last_act_resp", None) or {}
        model_actions = list(resp.get("actions") or [])
        debug = resp.get("debug") or {}
        gate_wait = int(debug["gate"]) == 0 if "gate" in debug else not model_actions
        # Queued-second-micro instrumentation: the parent queues every
        # play_card after the first within one decoded action list.
        n_play_cards = sum(1 for a in actions if str(a.get("kind")) == "play_card")
        if play is not None and n_play_cards > 1:
            self.stats["sync_queued_planned"] += 1
        decision = decide_commit(model_actions, gate_wait, play)
        commit_mode: str | None = None
        commit_reason: str | None = None
        if decision is not None:
            mode, slot, reason = decision
            commit_mode, commit_reason = mode, reason
            cell = None
            if mode == "slot_cell" and play is not None:
                gx, gy = _grid_of(play)
                cell = gy * 18 + gx  # board_width=18 (decoding.py:448-450)
            self._send_commit(mode, slot, reason=reason, target_cell=cell)
        compact_model_actions = [
            {
                k: a.get(k)
                for k in ("kind", "card", "card_id", "hand_slot", "target_grid", "ability_id")
                if k in a
            }
            for a in model_actions[:4]
        ]
        top_cands = list(debug.get("top_candidates") or [])[:5]
        self.last_decision = {
            "act_serial": current,
            "tick": int(getattr(frame, "tick", 0) or 0),
            "team": int(team),
            "value": debug.get("value"),
            "gate": debug.get("gate"),
            "forced_gate": debug.get("forced_gate"),
            "p_wait": debug.get("p_wait"),
            "p_act": debug.get("p_act"),
            "gate_logits": debug.get("gate_logits"),
            "gate_bias": debug.get("gate_bias"),
            "sample": debug.get("sample"),
            "n_legal_candidates": debug.get("n_legal_candidates"),
            "top_candidates": top_cands,
            "model_actions": compact_model_actions,
            "commit_mode": commit_mode,
            "commit_reason": commit_reason,
            "executed": play is not None,
            "executed_card": str(play.card) if play is not None else None,
            "executed_slot": int(play.hand_slot) if play is not None else None,
            "executed_x": int(play.x) if play is not None else None,
            "executed_y": int(play.y) if play is not None else None,
        }
        if play is not None:
            key = (int(play.hand_slot), int(play.tick), str(play.card))
            self._play_act_serial[key] = current
        return play

    # -- refusal reconciliation ----------------------------------------------
    def sent(self, ok: bool, play: Any = None) -> None:
        self.last_refusal = None
        if getattr(self, "_synced", False) and play is not None:
            key = (int(play.hand_slot), int(play.tick), str(play.card))
            serial = self._play_act_serial.pop(key, None)
            if not ok and serial is not None:
                if serial == int(getattr(self, "_act_serial", 0)):
                    # Refused act is still the server's last batch: rewrite
                    # previous_action to WAIT before any next act.
                    self._send_commit("wait", reason="refused")
                    self.stats["commit_refused"] += 1
                    self._commit_pending_serial = None
                    self.last_refusal = {
                        "tick": int(play.tick), "card": str(play.card),
                        "hand_slot": int(play.hand_slot), "commit_mode": "wait",
                        "commit_missed": False,
                    }
                else:
                    self.stats["refusal_commit_missed"] += 1
                    self.last_refusal = {
                        "tick": int(play.tick), "card": str(play.card),
                        "hand_slot": int(play.hand_slot), "commit_mode": None,
                        "commit_missed": True,
                    }
        return super().sent(ok, play)

    def reset(self) -> None:
        super().reset()
        self._last_act_resp = None
        self._act_serial = 0
        self._commit_pending_serial = None
        self._play_act_serial = {}
        self.last_decision = None
        self.last_refusal = None
