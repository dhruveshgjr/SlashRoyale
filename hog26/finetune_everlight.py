"""Phase-2 pilot: in-process Everlight (v80) PPO fine-tuning on royalesim.

Warm-starts from ``refs/FirstLight_CR_yes_delay/checkpoints/Everlight/
v15-general-il100-kl5e-2-v80.pt`` (read-only; never modified) and fine-tunes a
16.635.1 2.6 Hog specialist against delay-native royalesim 0.1.68
(``command_delay_ticks=20``).  The live ``FirstLightBridge`` observation
builder (Track-1/Phase-1 semantics: masks, tracker events, spell synthesis,
HP rescale, Evo/Hero resolution) is reused verbatim by subclassing it and
replacing only the serve subprocess transport with an in-process
``PolicySession``-equivalent driver (same tensorizer/forward/decode sequence
as ``hog26/fl_debug_server.py``), which additionally exposes sampled actions,
``logp``/``value``/components and the recurrent LSTM state for PPO.

Modes::

    .venv/bin/python -m hog26.finetune_everlight parity
    .venv/bin/python -m hog26.finetune_everlight smoke --updates 10 --eps-per-update 4 --eval-games 20

Opponent pool per rollout episode: 50% frozen v80 / specialist2, 30% latest
PPO snapshot (self-play pool), 20% anti-spam push decks.  Ablations/aborts:
hard-stop if Fireball < 0.8/game, Cannon < 1.5/game, Hog < 3.5/game, or any
NaN trips.  Snapshots go to ``artifacts/phase2_snapshots/``; v80 is untouched.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import resource
import shutil
import subprocess
import sys
import time
import types
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
YES_TREE = ROOT / "refs" / "FirstLight_CR_yes_delay"
if str(YES_TREE) not in sys.path:
    sys.path.insert(0, str(YES_TREE))

import torch  # noqa: E402

from hog26.firstlight_bridge import (  # noqa: E402
    HOG_DECK_NAMES, FirstLightBridge, frame_signature,
)

V80_CKPT = YES_TREE / "checkpoints/Everlight/v15-general-il100-kl5e-2-v80.pt"
SNAP_DIR = ROOT / "artifacts/phase2_snapshots"
SNAP2_DIR = ROOT / "artifacts/phase2_snapshots2"
SNAP3_DIR = ROOT / "artifacts/phase2_snapshots3"
SNAP4_DIR = ROOT / "artifacts/phase2_snapshots4"
# Overnight run (smoke4 machinery + adaptive-KL/LR guardrails).  The real dir
# is Everlight-named behind this symlink name so play_live's tree inference
# (yes-delay iff the resolved path contains "Everlight") picks the yes tree.
OVERNIGHT_DIR = ROOT / "artifacts/phase2_overnight"
# Smoke5 (forensic fixes): real dir is Everlight-named behind this symlink
# name so play_live's tree inference resolves the yes-delay tree.
SNAP5_DIR = ROOT / "artifacts/phase2_snapshots5"
SNAP5_REAL_DIR = ROOT / "artifacts/Everlight_phase2_snapshots5"
SMOKE5_REPORT = ROOT / "artifacts/PHASE2_SMOKE5_REPORT.md"
SPEC2_CKPT = ROOT / "refs/FirstLight_CR/checkpoints/2_6hog_expert/hog26-specialist2.pt"
OVERNIGHT_REPORT = ROOT / "artifacts/PHASE2_OVERNIGHT_REPORT.md"

# FL-native imports (yes-delay tree only; must run in this process).
from native_runner.contracts import EpisodeConfigV1, ObservationV1  # noqa: E402
from native_runner.training.v4.decoding import (  # noqa: E402
    decode_action_sequence_v4,
)
from native_runner.training.v4.factory import build_episode_tensorizer_v4  # noqa: E402
from native_runner.training.v4.learning import (  # noqa: E402
    evaluate_recurrent_sequence,
    generalized_advantage_estimate,
)
from native_runner.training.v4.model import ShadowCandidateLegality  # noqa: E402
from native_runner.training.v4.policy_session import load_policy_v4  # noqa: E402
from native_runner.training.v4.tensors import (  # noqa: E402
    GATE_ACT, EncodedObservationV4, PolicyContextV4, RecurrentPolicyStateV4,
    concatenate_padded_tensor_records,
)

try:
    from native_runner.training.v4.decoding import elixir_multiplier_from_match_scalars
except Exception:  # pragma: no cover
    elixir_multiplier_from_match_scalars = None  # type: ignore[assignment]

# Perf (smoke3 diag): royaleviser Names.live() re-reads+reparses the cards
# JSON on every call (~25k calls/rollout). Cache the singleton per path.
try:
    from royaleviser.model import Names as _RVNames

    _orig_live = _RVNames.__dict__["live"].__func__
    _live_cache: dict = {}

    def _cached_live(cls, path=None):  # noqa: N805
        key = str(path)
        if key not in _live_cache:
            _live_cache[key] = _orig_live(cls, path)
        return _live_cache[key]

    _RVNames.live = classmethod(_cached_live)  # type: ignore[assignment]
except Exception:  # pragma: no cover
    pass

# ---------------------------------------------------------------------------
# Frame conversion (royalesim BattleState -> RoyaleViser Frame; same contract
# as hog26/fl_tournament.py state_to_frame, copied to keep this module
# import-light).


def state_to_frame(env, state, team: int):
    from royaleviser.model import Frame, Names, Player, Unit

    _cache = getattr(env, "_sar_frame_cache", None)
    if _cache is None:
        _cache = (env.engine.cards(), env.engine.unit_types())
        try:
            env._sar_frame_cache = _cache
        except Exception:
            pass
    cards, unit_types = _cache
    live = Names.live()

    def card_name(idx: int) -> str:
        return cards[idx].name if 0 <= idx < len(cards) else ""

    players = []
    for p in state.players:
        hand = [card_name(i) for i in p.hand]
        nxt = card_name(p.next_card) if p.next_card is not None and int(p.next_card) >= 0 else ""
        deck = [card_name(i) for i in p.deck]
        cycle = [n for n in deck if n not in hand and n != nxt]
        players.append(Player(
            team=int(p.team), elixir_milli=int(p.elixir_milli), elixir_known=True,
            hand=hand, hand_known=True, next_card=nxt, cycle=cycle,
            deck=deck, deck_known=True, crowns=int(p.crowns),
            tower_hp=[int(v) for v in p.tower_hp], tower_max_hp=[int(v) for v in p.tower_max_hp],
            king_active=bool(p.king_active),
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
    return Frame(
        tick=int(state.tick), tick_ms=50, units_per_tile=1000, players=players,
        units=units, spells=[], overtime=bool(getattr(state, "overtime", False)),
        game_over=bool(getattr(state, "game_over", False)),
        winner=int(getattr(state, "winner", -1) or -1),
        crowns=[int(p.crowns) for p in state.players], meta={"local_team": int(team)},
    )


def encode_play(env, play, team: int) -> int:
    if play is None:
        return 0
    gx, gy = int(play.x) // 1000, int(play.y) // 1000
    if int(team) == 1:  # parser tiles are in the acting seat's own frame
        gx, gy = 17 - gx, 31 - gy
    return int(env.action_parser.encode(int(play.hand_slot), gx, gy))


# ---------------------------------------------------------------------------
# In-process bridge: FirstLightBridge observations + FL policy, no subprocess.


class InProcessBridge(FirstLightBridge):
    """Live-bridge semantics with the serve subprocess replaced in-process.

    ``mode="argmax"`` replicates the live biased decode (``fl_debug_server``
    gate_bias branch) for parity/eval; ``mode="sample"`` draws from the
    checkpoint PPO temperatures for rollouts.  With ``capture=True`` every
    act stores (batch, ActionSequenceV4, logp, value, components, pre-state)
    for the PPO update.
    """

    def __init__(self, model, *, team: int | None = None, mode: str = "argmax",
                 gate_bias: float = 1.5, capture: bool = False, device: str = "cpu",
                 spec: str = "everlight") -> None:
        self._fl_model = model
        self._fl_mode = mode
        self._fl_gate_bias = float(gate_bias)
        self._fl_capture = capture
        self._fl_device = torch.device(device)
        self._tensorizer = None
        self._fl_state = None
        self._fl_first = True
        self.trajectory: list[dict] = []
        self._fl_fallback_done = False
        super().__init__(spec, team=team, gate_bias=0.0, sample=False)

    # -- transport overrides: no subprocess ever launches -------------------
    def _launch(self) -> None:
        return

    def _kill(self) -> None:
        self._proc = None

    def close(self) -> None:
        try:
            self._request({"op": "end"})
        except Exception:
            pass
        self._tensorizer = None
        self._fl_state = None

    def _end_episode(self) -> None:
        if self._tensorizer is not None:
            try:
                self._tensorizer.end_episode()
            except Exception:
                pass
        self._tensorizer = None
        self._fl_state = None
        self._fl_first = True

    def _request(self, payload: dict) -> dict | None:
        op = payload.get("op")
        try:
            if op == "end":
                self._end_episode()
                return {"ok": True}
            if op == "start":
                self._end_episode()
                episode = EpisodeConfigV1.from_mapping(payload["episode"])
                observation = ObservationV1.from_mapping(payload["observation"])
                self._tensorizer = build_episode_tensorizer_v4(
                    episode, actor_owner=observation.owner)
                self._tensorizer.start_episode(
                    observation,
                    initial_elixir={int(k): float(v) for k, v in payload["initial_elixir"].items()},
                )
                self._fl_state = self._fl_model.initial_state(1, device=self._fl_device)
                self._fl_first = True
                self.trajectory = []
                return {"ok": True}
            if self._tensorizer is None or self._fl_state is None:
                return {"ok": False, "error": "no episode"}
            observation = ObservationV1.from_mapping(payload["observation"])
            if op == "observe":
                self._tensorizer.tensorize(observation, validate=False)
                return {"ok": True}
            if op != "act":
                return {"ok": False, "error": f"bad op {op}"}
            return self._act(observation)
        except Exception as exc:
            self._end_episode()
            return {"ok": False, "error": str(exc)}

    def _forward(self, batch, episode_start):
        try:
            return self._fl_model.forward(batch, self._fl_state, episode_start=episode_start, validate=False)
        except Exception:
            if self._fl_fallback_done or self._fl_device.type != "mps":
                raise
            print("[finetune] MPS forward failed; falling back to CPU", flush=True)
            self._fl_fallback_done = True
            self._fl_model.to("cpu")
            self._fl_device = torch.device("cpu")
            self._fl_state = self._fl_state.to("cpu") if self._fl_state is not None else None
            batch = batch.to("cpu")
            return self._fl_model.forward(batch, self._fl_state, episode_start=episode_start.to("cpu"), validate=False)

    def _act(self, observation) -> dict:
        model = self._fl_model
        batch = self._tensorizer.tensorize(observation, validate=False)
        if batch.match_scalars.device != self._fl_device:
            batch = batch.to(self._fl_device)
        state_pre = None
        if self._fl_capture and self._fl_state is not None:
            state_pre = RecurrentPolicyStateV4(
                hidden=self._fl_state.hidden.detach().clone().cpu(),
                cell=self._fl_state.cell.detach().clone().cpu(),
            )
        episode_start = torch.tensor([self._fl_first], dtype=torch.bool, device=self._fl_device)
        ctx = torch.inference_mode() if self._fl_mode != "sample" else torch.no_grad()
        with ctx:
            context = self._forward(batch, episode_start)
            if self._fl_mode == "sample":
                output = model._select_action(batch, context, sample=True, validate=False)
            else:
                # Live biased argmax (fl_debug_server gate_bias branch).
                if elixir_multiplier_from_match_scalars is not None:
                    shadow = ShadowCandidateLegality(
                        batch.candidates, model.config,
                        elixir_multiplier=elixir_multiplier_from_match_scalars(batch.match_scalars),
                        allowed_delay_bins=getattr(model, "_inference_delay_offset_mask", None),
                    )
                else:
                    shadow = ShadowCandidateLegality(batch.candidates, model.config)
                legal = shadow.candidate_mask()
                gate_logits = model.gate_head(context.policy_context)[0].float()
                masked = gate_logits.clone()
                if not bool(legal.any()):
                    masked[1] = -1e9
                biased = masked.clone()
                biased[1] += self._fl_gate_bias
                preselected = torch.argmax(biased).reshape(1)
                output = model._decode(
                    batch, context, sample=False, forced_actions=None,
                    gate_temperature=1.0, action_temperature=1.0, continue_temperature=1.0,
                    validate=False, preselected_gate=preselected,
                )
            decoded = decode_action_sequence_v4(
                output.actions, batch.candidates, row=0, observation=observation,
                catalog=self._tensorizer.catalog, deck=self._tensorizer.deck,
                card_costs=self._tensorizer.card_costs,
                ability_id_by_vocab_id=self._tensorizer.ability_id_by_vocab_id,
                horizontal_mirror=self._tensorizer.perspective.horizontal_mirror,
                hand_slot_permutation=self._tensorizer.perspective.hand_slot_permutation,
                config=self._tensorizer.config, base_latency_ticks=1, base_latency_ms=0.0,
                validate=False,
            )
            self._tensorizer.record_action(output.actions, batch, row=0, validate=False)
            if self._fl_capture:
                comps = output.action_components
                self.trajectory.append({
                    "batch": batch.to("cpu") if batch.match_scalars.device.type != "cpu" else batch,
                    "actions": output.actions.to("cpu") if hasattr(output.actions, "to") else output.actions,
                    "logp": float(output.log_prob.detach().cpu().reshape(-1)[0]),
                    "value": float(output.value.detach().cpu().reshape(-1)[0]),
                    "gate_logp": float(comps.gate_log_prob.detach().cpu().reshape(-1)[0]),
                    "cand_logp": float(comps.candidate_log_prob.detach().cpu().sum()),
                    "state_pre": state_pre,
                    "episode_start": bool(self._fl_first),
                    "tick": int(observation.tick),
                })
            self._fl_state = output.next_state
            self._fl_first = False
        return {"ok": True, "actions": [a.to_dict() for a in decoded.actions]}


def load_model(device: str, state_dict: dict | None = None):
    loaded = load_policy_v4(V80_CKPT, device=device)
    model = loaded.model
    if state_dict is not None:
        model.load_state_dict(state_dict, strict=True)
        model.eval()
    return model


# ---------------------------------------------------------------------------
# Exact analytical KL (SMOKE2 fix #1).  The old "anchor KL" was a signed
# log-ratio / squared-logp surrogate, which can be negative.  These helpers
# compute KL(pi_theta || pi_v80) over the *full* masked categorical, so the
# result is non-negative by construction, separately for the binary gate and
# the legal candidate distribution on ACT rows.


def _safe_mask(mask: torch.Tensor) -> torch.Tensor:
    empty = ~mask.any(dim=-1, keepdim=True)
    return torch.cat((mask[..., :1] | empty, mask[..., 1:]), dim=-1)


def _masked_log_softmax(logits: torch.Tensor, mask: torch.Tensor, temperature: float) -> torch.Tensor:
    scaled = logits.float() / float(temperature)
    scaled = scaled.masked_fill(~_safe_mask(mask), float("-inf"))
    return scaled - torch.logsumexp(scaled, dim=-1, keepdim=True)


def analytic_kl(p_logits: torch.Tensor, q_logits: torch.Tensor,
                mask: torch.Tensor, temperature: float) -> torch.Tensor:
    """Exact per-row KL(p || q) for two masked softmaxes (always >= 0).

    PHASE2_FORENSIC_AUDIT root-cause fix (smoke5): ``p`` must NOT be detached.
    With p constant, dKL/dz = E_p[dlogp/dz] == 0 identically (the overnight
    bug: kl_coef 0.25->2.5 multiplied a zero gradient). The true gradient
    flows through the probability weights themselves; the KL *value* is
    unchanged by removing the detach.
    """
    legal = _safe_mask(mask)
    logp = _masked_log_softmax(p_logits, mask, temperature)
    logq = _masked_log_softmax(q_logits, mask, temperature)
    # Illegal rows are -inf in both log-softmaxes; 0 * (-inf - -inf) = NaN.
    diff = torch.where(legal, logp - logq, torch.zeros_like(logp))
    p = torch.where(legal, logp.exp(), torch.zeros_like(logp))
    return (p * diff).sum(dim=-1).clamp_min(0.0)


def sampled_kl_k3(learner_log_prob: torch.Tensor, reference_log_prob: torch.Tensor) -> torch.Tensor:
    """Native k3 estimator (r-1)-log r, r = pi_ref(a)/pi_theta(a) (ppo_anchor.py).

    Used for the target/placement head, where only the selected cell's
    log-prob is exposed (no dense 576-way anchor logits are cached). Gradient
    descent on k3 moves pi_theta(a) toward pi_ref(a) on the sampled cells.
    """
    log_ratio = (reference_log_prob.detach().float() - learner_log_prob.float()).clamp(-20.0, 20.0)
    return torch.expm1(log_ratio) - log_ratio


def _log1mexp(log_p: torch.Tensor) -> torch.Tensor:
    """Stable log(1-exp(log_p)) for log_p <= 0 (native ppo_anchor.py)."""
    log_p = log_p.clamp_max(0.0)
    tiny = torch.finfo(log_p.dtype).tiny
    near_one = log_p > -math.log(2.0)
    return torch.where(
        near_one,
        torch.log((-torch.expm1(log_p)).clamp_min(tiny)),
        torch.log1p(-torch.exp(log_p).clamp_max(1.0 - torch.finfo(log_p.dtype).eps)),
    )


def binary_kl_from_selected_log_prob(learner_log_prob: torch.Tensor,
                                     reference_log_prob: torch.Tensor) -> torch.Tensor:
    """Native analytic binary KL from the selected action's log-probs (continue head).

    p(other) = 1 - p(a) recovers the two-way distribution; a masked other
    class (logp == 0) contributes exactly 0. Gradient flows through learner.
    """
    learner = learner_log_prob.float()
    reference = reference_log_prob.detach().float()
    p_selected = learner.exp()
    selected_term = p_selected * (learner - reference)
    learner_other = _log1mexp(learner)
    reference_other = _log1mexp(reference)
    p_other = (1.0 - p_selected).clamp_min(0.0)
    other_term = p_other * (learner_other - reference_other)
    other_term = torch.where(learner >= 0.0, torch.zeros_like(other_term), other_term)
    return (selected_term + other_term).clamp_min(0.0)


def policy_head_logits(model, context) -> tuple[torch.Tensor, torch.Tensor]:
    """[B,2] gate logits and [B,C] candidate logits from one FL context."""
    gate = model.gate_head(context.policy_context).float()
    dec = model._decoder_context(model.decoder_initial(context.policy_context), context.encoded)
    cand = model.candidate_logits(dec, context.encoded.candidate_memory).float()
    return gate, cand


def legality_masks(model, batch) -> tuple[torch.Tensor, torch.Tensor]:
    if elixir_multiplier_from_match_scalars is not None:
        shadow = ShadowCandidateLegality(
            batch.candidates, model.config,
            elixir_multiplier=elixir_multiplier_from_match_scalars(batch.match_scalars),
            allowed_delay_bins=getattr(model, "_inference_delay_offset_mask", None),
        )
    else:
        shadow = ShadowCandidateLegality(batch.candidates, model.config)
    cand_mask = shadow.candidate_mask()
    gate_mask = torch.stack(
        (torch.ones(cand_mask.shape[0], dtype=torch.bool, device=cand_mask.device),
         cand_mask.any(dim=-1)), dim=-1)
    return gate_mask, cand_mask


def stepped_head_logits(model, obs, ep_start, init_state, device: torch.device | str, *,
                        train: bool, independent_rows: bool = False):
    """Replay one TBPTT chunk through the LSTM heads (grad on when train=True)."""
    st = RecurrentPolicyStateV4(
        hidden=init_state.hidden.to(device), cell=init_state.cell.to(device))
    # KL is always evaluated without keeping 128-step autograd graphs.  The
    # differentiable penalty uses a small sampled-row pass in ppo_update2.
    ctx = contextlib.nullcontext() if train and len(obs) <= 32 else torch.inference_mode()
    gates, cands = [], []
    with ctx:
        for t, ob in enumerate(obs):
            batch = ob if ob.match_scalars.device == torch.device(device) else ob.to(device)
            bs = int(batch.match_scalars.shape[0])
            row_state = st if not independent_rows else RecurrentPolicyStateV4(
                hidden=st.hidden[t:t + bs], cell=st.cell[t:t + bs])
            es = ep_start[t].to(device)
            if es.ndim == 0:
                es = es.reshape(1)
            c = model.forward(batch, row_state, episode_start=es, validate=False)
            g, cd = policy_head_logits(model, c)
            gates.append(g.detach() if ctx is torch.inference_mode() else g)
            cands.append(cd.detach() if ctx is torch.inference_mode() else cd)
            if not independent_rows:
                st = c.next_state
    return torch.stack(gates), torch.stack(cands)


# ---------------------------------------------------------------------------
# Opponent pool decks (royalesim names; filtered to FL-catalog coverage).

META_DECKS: dict[str, list[str]] = {
    "hog_mirror": list(HOG_DECK_NAMES),
    "log_bait_rocket": ["Knight", "Princess", "GoblinBarrel", "SkeletonArmy",
                        "Musketeer", "InfernoTower", "Log", "Rocket"],
    "evo_mk_fc": ["MegaKnight", "Firecracker", "ElectroWizard", "Tornado",
                  "Skeletons", "DarkPrince", "Wizard", "Log"],
    "pekka_bridge": ["Pekka", "BattleRam", "ElectroWizard", "Assassin",
                     "Ghost", "Wizard", "ElectroDragon", "Poison"],
    "lava_loon": ["LavaHound", "Balloon", "BabyDragon", "Musketeer",
                  "Arrows", "Tombstone", "IceWizard", "MegaMinion"],
    "mortar_bats": ["Mortar", "Bats", "SkeletonArmy", "Tornado",
                    "Musketeer", "Knight", "Arrows", "Rocket"],
    "beatdown": ["Golem", "Witch", "BabyDragon", "ElectroDragon",
                 "MegaMinion", "Tornado", "Lightning", "Minions"],
    "anti_spam_push": ["HogRider", "Musketeer", "MinionHorde", "GoblinGang",
                       "Skeletons", "IceSpirits", "Log", "Fireball"],
}

COUNTER_DECK_NAMES: tuple[str, ...] = (
    "log_bait_rocket",
    "evo_mk_fc",
    "pekka_bridge",
    "lava_loon",
    "mortar_bats",
    "beatdown",
    "anti_spam_push",
)

REGULATION_SECONDS = 180.0
OVERTIME_SECONDS = 120.0
# Tiebreaker drains towers after 300s (~7.4s / 148 ticks observed on full HP);
# 15s headroom prevents artificial truncation of full-duration tiebreaker games.
TIEBREAKER_HEADROOM_SECONDS = 15.0
DEFAULT_MAX_SIM_SECONDS = REGULATION_SECONDS + OVERTIME_SECONDS + TIEBREAKER_HEADROOM_SECONDS
SIM_TICK_MS = 50.0


def max_steps_for_cadence(
    decision_ms: int, max_sim_seconds: float = DEFAULT_MAX_SIM_SECONDS
) -> int:
    """Return explicit decision-step limit for ``decision_ms`` over ``max_sim_seconds``."""
    if int(decision_ms) <= 0:
        raise ValueError(f"decision_ms must be positive, got {decision_ms}")
    return int(math.ceil((float(max_sim_seconds) * 1000.0) / float(decision_ms)))


def scale_gae_params(
    gamma_base: float, lambda_base: float, decision_ms: int | float
) -> tuple[float, float]:
    """Scale GAE discount and trace decay consistently with elapsed duration."""
    if float(decision_ms) < 0.0:
        raise ValueError(f"decision_ms must be non-negative, got {decision_ms}")
    scale = float(decision_ms) / 250.0
    return float(gamma_base) ** scale, float(lambda_base) ** scale


def covered_decks(bridge: FirstLightBridge, *, strict: bool = False) -> dict[str, list[str]]:
    out = {}
    missing_by_deck: dict[str, list[str]] = {}
    for name, deck in META_DECKS.items():
        missing = [c for c in deck if bridge._fl_card_id(c) is None]
        if missing:
            missing_by_deck[name] = missing
            print(f"[finetune] deck {name} dropped (not in FL catalog): {missing}", flush=True)
            continue
        out[name] = deck
    if strict and missing_by_deck:
        raise RuntimeError(f"Missing FL catalog cards for meta deck(s): {missing_by_deck}")
    return out


# ---------------------------------------------------------------------------
# Batched rollout inference (SMOKE2 fix #2).  One forward per decision tick
# for all N agent lanes (and, separately, all in-process opponent lanes),
# instead of N sequential forwards.  Entities/events/masks still come from
# the live bridge semantics; only the transport/forward is batched.


def bridge_prepare_obs(bridge: InProcessBridge, frame, team: int):
    """Bridge prelude up to (but not including) policy forward/act."""
    if int(frame.tick) < bridge._last_tick - 100:
        return None  # lane reset is handled by the collector
    bridge._last_tick = int(frame.tick)
    if bridge._first_frame_tick is None:
        bridge._first_frame_tick = int(frame.tick)
        bridge._next_observe_tick = int(frame.tick)
        if int(frame.tick) > 90:
            bridge._next_act_tick = int(frame.tick)
    bridge._ensure_episode_meta(frame, team)
    if bridge._sanitized_hand(frame.players[team]) is None:
        return None
    bridge._update_proj_tracks(frame, team)
    bridge._track_opp_spells(frame, team)
    bridge._track_entities_and_events(frame, team)
    bridge._retire_pending(frame, team)
    if bridge._opp_deck_dirty or bridge._replay_pending:
        # Sim decks are fixed and catalog-covered; never replay a stale event.
        bridge._opp_deck_dirty = False
        bridge._replay_pending = False
        bridge._pending_events = []
    if bridge._queued and bridge._started:
        # Queued second actions are drained by the collector's play path.
        pass
    return bridge._build_observation(frame, team)


def bridge_start(bridge: InProcessBridge, frame, team: int, obs: dict) -> bool:
    resp = bridge._request({
        "op": "start", "episode": bridge._episode_dict(team), "observation": obs,
        "initial_elixir": {str(k): float(v) for k, v in bridge._initial_elixir.items()},
    })
    if resp and resp.get("ok"):
        bridge._started = True
        bridge._pending_events = []
        bridge.stats["episodes_started"] += 1
        return True
    return False


_ENCODED_FP32_FIELDS = (
    "scene_state", "token_memory", "token_mask",
    "own_card_memory", "group_memory", "child_memory",
    "spatial_memory", "spatial_summary", "scalar_summary",
    "event_summary", "previous_action_summary",
    "candidate_memory", "candidate_summary",
)


def _cast_encoded_fp32(encoded: EncodedObservationV4) -> EncodedObservationV4:
    ef = {}
    for fn in _ENCODED_FP32_FIELDS:
        ft = getattr(encoded, fn)
        ef[fn] = ft.float() if ft.is_floating_point() else ft
    return EncodedObservationV4(**ef)


def _forward_policy_context(
    model,
    batch,
    state: RecurrentPolicyStateV4,
    ep_start: torch.Tensor,
    *,
    device: torch.device | str,
    trunk_dtype: str | None = None,
    bf16_nograd: bool = False,
):
    """Run model.forward + optional trunk autocast consistently across rollout and bootstrap."""
    if trunk_dtype not in (None, "bf16", "fp16"):
        raise ValueError(f"trunk_dtype must be None/'bf16'/'fp16', got {trunk_dtype!r}")
    dev = torch.device(device)
    trunk_active = bool(trunk_dtype and not bf16_nograd and dev.type in ("mps", "cuda", "cpu"))
    trunk_ctx = (
        torch.autocast(
            dev.type,
            dtype=(torch.bfloat16 if trunk_dtype == "bf16" else torch.float16),
        )
        if trunk_active
        else contextlib.nullcontext()
    )
    with trunk_ctx:
        ctx = model.forward(batch, state, episode_start=ep_start, validate=False)
    if trunk_active:
        ctx = model._policy_context(
            _cast_encoded_fp32(ctx.encoded), ctx.next_state.hidden, ctx.next_state.cell
        )
    return ctx


class BatchedPolicy:
    """Batched forward + decode for a group of bridge lanes sharing one model."""

    def __init__(self, model, *, device: str, mode: str, gate_bias: float = 1.5,
                 capture: bool = False, anchor_model=None, bf16_nograd: bool = False,
                 anchor_bf16: bool = False, cpu_decode: bool = True,
                 anchor_shared: bool = False, cache_encoded: bool = False,
                 trunk_dtype: str | None = None) -> None:
        if anchor_shared and anchor_model is None:
            raise ValueError("anchor_shared requires anchor_model")
        if anchor_shared and bf16_nograd:
            raise ValueError("anchor_shared requires the fp32 learner forward "
                             "(bf16_nograd would diverge from the fp32 anchor replay)")
        self.model = model
        self.device = torch.device(device)
        self.mode = mode
        self.gate_bias = float(gate_bias)
        self.capture = capture
        # Stage-1 speedup (frozen trunk): anchor_shared computes the frozen
        # v80 anchor's policy context from the LEARNER's encoded observation
        # + recurrent hidden (identical trunk/LSTM weights) with only the
        # anchor's head params — one trunk pass per tick serves both.
        # cache_encoded stores the detached encoded summaries/memories +
        # recurrent next state per capture for heads-only PPO epochs.
        self.anchor_shared = bool(anchor_shared)
        self.cache_encoded = bool(cache_encoded)
        # Trunk-only autocast (frozen encoder/LSTM pass); policy context is
        # recomputed fp32 outside autocast so all heads stay fp32.
        if trunk_dtype not in (None, "bf16", "fp16"):
            raise ValueError(f"trunk_dtype must be None/'bf16'/'fp16', got {trunk_dtype!r}")
        self.trunk_dtype = trunk_dtype
        # Smoke4: optional frozen-anchor capture on the SAME concatenated
        # batch (per-lane anchor recurrent states), bf16 autocast for
        # no-grad forwards (opponents), and bulk-CPU decode/record.
        self.anchor_model = anchor_model
        self.bf16_nograd = bool(bf16_nograd)
        self.anchor_bf16 = bool(anchor_bf16)
        self.cpu_decode = bool(cpu_decode)
        self._anchor_states: dict[int, object] = {}
        self.profile: dict | None = None
        self.profile_prefix = "agent"
        self.bridges: dict[int, InProcessBridge] = {}

    def register(self, lane: int, bridge: InProcessBridge) -> None:
        self.bridges[lane] = bridge

    def unregister(self, lane: int) -> None:
        self.bridges.pop(lane, None)

    def decide(self, items: list[tuple[int, object, int, dict]]):
        """items = [(lane, frame, team, obs_dict), ...]. Returns lane -> (Play|None, capture|None)."""
        if not items:
            return {}
        from royaleviser.model import Names  # noqa: F401  (decode uses bridge metadata)

        _pt = time.perf_counter() if self.profile is not None else 0.0
        batches, obs_maps, lane_ids = [], {}, []
        for lane, frame, team, obs in items:
            observation = ObservationV1.from_mapping(obs)
            batch = self.bridges[lane]._tensorizer.tensorize(observation, validate=False)
            batches.append(batch)  # stays CPU; one .to() after concat (smoke3 perf)
            obs_maps[lane] = (observation, frame, team)
            lane_ids.append(lane)
        batch_cpu = concatenate_padded_tensor_records(tuple(batches))
        batch = batch_cpu.to(self.device)
        if self.profile is not None:
            self.profile[f"{self.profile_prefix}_tensorize"] += time.perf_counter() - _pt
            _pt = time.perf_counter()
        hidden = torch.cat([self.bridges[i]._fl_state.hidden for i in lane_ids], 0).to(self.device)
        cell = torch.cat([self.bridges[i]._fl_state.cell for i in lane_ids], 0).to(self.device)
        state = RecurrentPolicyStateV4(hidden=hidden, cell=cell)
        ep_start = torch.tensor(
            [bool(self.bridges[i]._fl_first) for i in lane_ids], dtype=torch.bool, device=self.device)
        model = self.model
        _bf16_ctx = (torch.autocast("mps", dtype=torch.bfloat16)
                     if self.bf16_nograd and self.device.type == "mps" else contextlib.nullcontext())
        ag_cpu = ac_cpu = agm_cpu = acm_cpu = at_cpu = acont_cpu = None
        with torch.no_grad():
            ctx = _forward_policy_context(
                model, batch, state, ep_start,
                device=self.device, trunk_dtype=self.trunk_dtype, bf16_nograd=self.bf16_nograd,
            )
            with _bf16_ctx:
                cap_gate = cap_cand = None
                if self.capture:
                    # Rollout-policy head logits (fp16 cache for epoch KL audit;
                    # avoids a second theta replay in the update).
                    cap_gate, cap_cand = policy_head_logits(model, ctx)
                if self.mode == "sample":
                    output = model._select_action(batch, ctx, sample=True, validate=False)
                else:
                    gate_mask, cand_mask = legality_masks(model, batch)
                    gate_logits = model.gate_head(ctx.policy_context).float()
                    masked = gate_logits.clone()
                    masked[:, 1] = masked[:, 1].masked_fill(~cand_mask.any(dim=-1), -1e9)
                    biased = masked.clone()
                    biased[:, 1] += self.gate_bias
                    preselected = torch.argmax(biased, dim=-1)
                    output = model._decode(
                        batch, ctx, sample=False, forced_actions=None,
                        gate_temperature=1.0, action_temperature=1.0, continue_temperature=1.0,
                        validate=False, preselected_gate=preselected,
                    )
            if self.anchor_shared and self.anchor_model is not None:
                # Frozen-trunk shared pass: anchor policy context from the
                # learner's encoded obs + next hidden, anchor heads only.
                # Also evaluates the learner's selected actions under the
                # anchor (target/continue components) for the k3 terms.
                _at0 = time.perf_counter()
                actx = self.anchor_model._policy_context(
                    ctx.encoded, ctx.next_state.hidden, ctx.next_state.cell)
                ag_t, ac_t = policy_head_logits(self.anchor_model, actx)
                agm_t, acm_t = legality_masks(self.anchor_model, batch)
                aev = self.anchor_model._evaluate_sparse_forced_actions(
                    batch, actx, output.actions,
                    gate_temperature=float(self.anchor_model.ppo_gate_temperature),
                    action_temperature=float(self.anchor_model.ppo_action_temperature),
                    continue_temperature=float(self.anchor_model.ppo_continue_temperature),
                    validate=False, return_components=True)
                _acomp = aev[2]
                ag_cpu = ag_t.half().cpu()
                ac_cpu = ac_t.half().cpu()
                agm_cpu = agm_t.cpu()
                acm_cpu = acm_t.cpu()
                at_cpu = _acomp.target_log_prob.reshape(len(lane_ids), -1).sum(dim=-1).detach().cpu().float()
                acont_cpu = _acomp.continue_log_prob.reshape(len(lane_ids)).detach().cpu().float()
                if self.profile is not None:
                    _k = f"{self.profile_prefix}_anchor_forward"
                    self.profile[_k] = self.profile.get(_k, 0.0) + (time.perf_counter() - _at0)
            elif self.anchor_model is not None:
                # Smoke4: frozen-v80 anchor logits on the SAME batch tensor,
                # advancing a per-lane anchor recurrent state. Replaces the
                # separate post-rollout replay (re-tensorize + transfers).
                _at0 = time.perf_counter()
                ah, ac_ = [], []
                for i in lane_ids:
                    st = self._anchor_states.get(i)
                    if st is None:
                        st = self.anchor_model.initial_state(1, device=self.device)
                    ah.append(st.hidden)
                    ac_.append(st.cell)
                a_state = RecurrentPolicyStateV4(
                    hidden=torch.cat(ah, 0).to(self.device), cell=torch.cat(ac_, 0).to(self.device))
                _abf16 = (torch.autocast("mps", dtype=torch.bfloat16)
                          if self.anchor_bf16 and self.device.type == "mps" else contextlib.nullcontext())
                with _abf16:
                    actx = self.anchor_model.forward(batch, a_state, episode_start=ep_start, validate=False)
                    ag_t, ac_t = policy_head_logits(self.anchor_model, actx)
                    agm_t, acm_t = legality_masks(self.anchor_model, batch)
                for j2, i in enumerate(lane_ids):
                    self._anchor_states[i] = RecurrentPolicyStateV4(
                        hidden=actx.next_state.hidden[j2:j2 + 1].detach().clone(),
                        cell=actx.next_state.cell[j2:j2 + 1].detach().clone())
                ag_cpu = ag_t.half().cpu()
                ac_cpu = ac_t.half().cpu()
                agm_cpu = agm_t.cpu()
                acm_cpu = acm_t.cpu()
                if self.profile is not None:
                    _k = f"{self.profile_prefix}_anchor_forward"
                    self.profile[_k] = self.profile.get(_k, 0.0) + (time.perf_counter() - _at0)
        if self.profile is not None:
            self.profile[f"{self.profile_prefix}_forward"] += time.perf_counter() - _pt
            _pt = time.perf_counter()
        # Smoke4: ONE bulk transfer of actions (and masks/logits above) to
        # CPU, then per-lane decode/record run on CPU tensors. The old path
        # issued per-lane MPS .item()/.nonzero() syncs inside
        # decode_action_sequence_v4 + record_action (~30 s/rollout).
        actions_cpu = output.actions.to("cpu") if self.cpu_decode else output.actions
        dec_batch = batch_cpu if self.cpu_decode else batch
        if self.capture:
            _logp_l = output.log_prob.detach().cpu().tolist()
            _val_l = output.value.detach().cpu().tolist()
            _glp_l = output.action_components.gate_log_prob.detach().cpu().tolist()
            _clp_l = output.action_components.candidate_log_prob.detach().cpu().sum(dim=-1).tolist()
            _tlp_l = output.action_components.target_log_prob.detach().cpu().sum(dim=-1).tolist()
            _contlp_l = output.action_components.continue_log_prob.detach().cpu().tolist()
            _gate_l = actions_cpu.gate.tolist()
            _ep_l = ep_start.detach().cpu().tolist()
        out: dict[int, tuple] = {}
        idx = torch.arange(len(lane_ids), device=self.device)
        for j, lane in enumerate(lane_ids):
            bridge = self.bridges[lane]
            observation, frame, team = obs_maps[lane]
            acts = output.actions.index_select(idx[j:j + 1])
            decoded = decode_action_sequence_v4(
                actions_cpu, dec_batch.candidates, row=j, observation=observation,
                catalog=bridge._tensorizer.catalog, deck=bridge._tensorizer.deck,
                card_costs=bridge._tensorizer.card_costs,
                ability_id_by_vocab_id=bridge._tensorizer.ability_id_by_vocab_id,
                horizontal_mirror=bridge._tensorizer.perspective.horizontal_mirror,
                hand_slot_permutation=bridge._tensorizer.perspective.hand_slot_permutation,
                config=bridge._tensorizer.config, base_latency_ticks=1, base_latency_ms=0.0,
                validate=False,
            )
            bridge._tensorizer.record_action(actions_cpu, dec_batch, row=j, validate=False)
            # Keep recurrent state on the policy device: host copies inside
            # the MPS hot path are what wedged the earlier Metal run.
            bridge._fl_state = RecurrentPolicyStateV4(
                hidden=output.next_state.hidden[j:j + 1].detach().clone(),
                cell=output.next_state.cell[j:j + 1].detach().clone())
            bridge._fl_first = False
            bridge._pending_events = []
            play = bridge._actions_to_play(frame, team, [a.to_dict() for a in decoded.actions])
            cap = None
            if self.capture:
                _act_j = bool(int(_gate_l[j]) == GATE_ACT)
                enc_row = None
                if self.cache_encoded:
                    _e = ctx.encoded
                    enc_row = {
                        "scene_state": _e.scene_state[j:j + 1].detach().float().cpu().clone(),
                        "spatial_summary": _e.spatial_summary[j:j + 1].detach().float().cpu().clone(),
                        "scalar_summary": _e.scalar_summary[j:j + 1].detach().float().cpu().clone(),
                        "event_summary": _e.event_summary[j:j + 1].detach().float().cpu().clone(),
                        "candidate_summary": _e.candidate_summary[j:j + 1].detach().float().cpu().clone(),
                        "token_mask": _e.token_mask[j:j + 1].detach().cpu().clone(),
                        "token_memory": _e.token_memory[j:j + 1].detach().half().cpu().clone(),
                        "candidate_memory": _e.candidate_memory[j:j + 1].detach().half().cpu().clone(),
                        # Sparse ACT decode only: WAIT rows never read the
                        # spatial map, so cache it only for ACT captures.
                        "spatial_memory": (_e.spatial_memory[j:j + 1].detach().half().cpu().clone()
                                           if _act_j else None),
                        "spatial_shape": tuple(int(_s) for _s in _e.spatial_memory.shape[1:]),
                    }
                cap = {
                    "batch": batches[j].detach(),
                    "actions": (actions_cpu.index_select(torch.tensor([j])) if self.cpu_decode
                                else acts.detach()),
                    "logp": float(_logp_l[j]),
                    "value": float(_val_l[j]),
                    "gate_logp": float(_glp_l[j]),
                    "cand_logp": float(_clp_l[j]),
                    "target_logp": float(_tlp_l[j]),
                    "continue_logp": float(_contlp_l[j]),
                    "state_pre": RecurrentPolicyStateV4(
                        hidden=hidden[j:j + 1].detach().clone(),
                        cell=cell[j:j + 1].detach().clone()),
                    "episode_start": bool(_ep_l[j]),
                    "tick": int(frame.tick),
                    "act": _act_j,
                    "encoded": enc_row,
                    "hidden_next": output.next_state.hidden[j:j + 1].detach().float().cpu().clone(),
                    "cell_next": output.next_state.cell[j:j + 1].detach().float().cpu().clone(),
                    "gate_logits": cap_gate[j].half().cpu() if cap_gate is not None else None,
                    "cand_logits": cap_cand[j].half().cpu() if cap_cand is not None else None,
                    "anchor_gate": ag_cpu[j].clone() if ag_cpu is not None else None,
                    "anchor_cand": ac_cpu[j].clone() if ac_cpu is not None else None,
                    "anchor_gate_mask": agm_cpu[j].clone() if agm_cpu is not None else None,
                    "anchor_cand_mask": acm_cpu[j].clone() if acm_cpu is not None else None,
                    "anchor_target_logp": float(at_cpu[j]) if at_cpu is not None else None,
                    "anchor_continue_logp": float(acont_cpu[j]) if acont_cpu is not None else None,
                }
            out[lane] = (play, cap)
        if self.profile is not None:
            self.profile[f"{self.profile_prefix}_decode"] += time.perf_counter() - _pt
        # Exposed for distillation's batched capture builder: the forward
        # context and per-lane tensors are otherwise discarded here.  These
        # are detached/no-grad views; retaining them costs no extra memory in
        # the rollout path and lets Stage A derive its teacher/student targets
        # from the SAME batched forward (no second theta replay).
        self._last_ctx = ctx
        self._last_batches = batches
        self._last_lane_ids = tuple(lane_ids)
        return out

    def evaluate_value(self, batch_cpu, state_cpu, *, episode_start: bool = False) -> float:
        """Compute scalar V(s) for a single observation (e.g. truncation bootstrap)."""
        batch = batch_cpu.to(self.device)
        if state_cpu is None:
            raise ValueError("evaluate_value requires an explicit recurrent state (refusing silent zero state)")
        state = RecurrentPolicyStateV4(
            hidden=state_cpu.hidden.to(self.device),
            cell=state_cpu.cell.to(self.device),
        )
        ep_start = torch.tensor([bool(episode_start)], dtype=torch.bool, device=self.device)
        model = self.model
        _bf16_ctx = (torch.autocast("mps", dtype=torch.bfloat16)
                     if self.bf16_nograd and self.device.type == "mps" else contextlib.nullcontext())
        with torch.no_grad():
            ctx = _forward_policy_context(
                model, batch, state, ep_start,
                device=self.device, trunk_dtype=self.trunk_dtype, bf16_nograd=self.bf16_nograd,
            )
            with _bf16_ctx:
                return float(ctx.value.detach().cpu().reshape(-1)[0])


# ---------------------------------------------------------------------------
# Rollout collector


class Opponent:
    """Unified opponent: InProcessBridge (v80/snapshot) or specialist2 subprocess."""

    def __init__(self, kind: str, bridge=None, fl_opponent=None):
        self.kind = kind
        self.bridge = bridge
        self.fl_opponent = fl_opponent
        self.plays: Counter = Counter()

    def reset(self):
        self.plays = Counter()
        if self.bridge is not None:
            self.bridge.reset()

    def act_play(self, env, team: int):
        if self.fl_opponent is not None:
            self.fl_opponent.env = env
            a = self.fl_opponent.act(None, None, None)
            return a
        frame = state_to_frame(env, env.battle_state, team)
        play = self.bridge.step(frame)
        if play is not None:
            self.plays[str(play.card)] += 1
            self.bridge.sent(True, play)
        return encode_play(env, play, team)


def tower_diff(state, seat: int) -> float:
    me = sum(int(v) for v in state.players[seat].tower_hp)
    op = sum(int(v) for v in state.players[1 - seat].tower_hp)
    return float(me - op)


def compute_terminal_outcome(state, seat: int) -> dict:
    """Explicit three-way terminal outcome: win (1, +1.0), loss (0, -1.0), draw (-1, 0.0)."""
    cm = int(state.players[seat].crowns)
    co = int(state.players[1 - seat].crowns)
    winner = int(getattr(state, "winner", -1))
    if winner == seat:
        won = 1
        outcome = "win"
        base_reward = 1.0
    elif winner == 1 - seat:
        won = 0
        outcome = "loss"
        base_reward = -1.0
    else:
        # Simultaneous tiebreaker / draw (royalesim sets winner == 2).
        won = -1
        outcome = "draw"
        base_reward = 0.0
    tiebreak = tower_diff(state, seat) / 20000.0 + 0.3 * (cm - co)
    return {
        "won": won,
        "outcome": outcome,
        "winner": winner,
        "crowns": [cm, co],
        "base_reward": base_reward,
        "tiebreak": tiebreak,
        "terminal_reward": base_reward + tiebreak,
    }


def run_episode(env, agent: InProcessBridge, opp: Opponent, agent_seat: int,
                seed: int, *, capture: bool) -> dict:
    """One delay-native game.  Agent plays InProcessBridge (sampled if capture);
    returns trajectory + rewards + outcome + play counts."""
    from royalegym.env import AGENTS  # ("blue", "red") == seats (0, 1)

    agent_name, opp_name = AGENTS[agent_seat], AGENTS[1 - agent_seat]
    env.reset(seed=seed)
    agent.reset()
    opp.reset()
    rewards: list[float] = []
    plays: Counter = Counter()
    prev_diff = tower_diff(env.battle_state, agent_seat)
    steps = 0
    max_steps = 4000
    term = trunc = False
    while steps < max_steps:
        state = env.battle_state
        n_cap0 = len(agent.trajectory) if capture else 0
        frame = state_to_frame(env, state, agent_seat)
        play = agent.step(frame)
        if play is not None:
            plays[str(play.card)] += 1
            agent.sent(True, play)
        a_agent = encode_play(env, play, agent_seat)
        a_opp = opp.act_play(env, 1 - agent_seat)
        _obs, _rew, term_d, trunc_d, _info = env.step({agent_name: a_agent, opp_name: a_opp})
        steps += 1
        term = bool(term_d.get(agent_name, False))
        trunc = bool(trunc_d.get(agent_name, False))
        diff = tower_diff(env.battle_state, agent_seat)
        r = max(-0.1, min(0.1, (diff - prev_diff) / 5000.0))
        prev_diff = diff
        if not capture or len(agent.trajectory) > n_cap0:
            rewards.append(r)
        if term or trunc:
            break
    state = env.battle_state
    if term:
        out_info = compute_terminal_outcome(state, agent_seat)
        won = out_info["won"]
        outcome = out_info["outcome"]
        crowns_me, crowns_op = out_info["crowns"]
        if rewards:
            rewards[-1] += out_info["terminal_reward"]
        end_reason = "terminated"
    else:
        crowns_me = int(state.players[agent_seat].crowns)
        crowns_op = int(state.players[1 - agent_seat].crowns)
        trunc = True
        won = -1
        outcome = "truncated"
        end_reason = "truncated"
    traj = list(agent.trajectory) if capture else []
    return {
        "trajectory": traj, "rewards": rewards, "won": won, "outcome": outcome,
        "term": term, "trunc": trunc, "interrupted": False, "end_reason": end_reason,
        "crowns": [crowns_me, crowns_op], "plays": dict(plays),
        "opp_plays": dict(opp.plays), "steps": steps, "ticks": int(state.tick),
    }


# ---------------------------------------------------------------------------
# PPO update (chunked TBPTT, KL anchor to frozen v80)


def rss_mb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / 1048576.0 if sys.platform == "darwin" else raw / 1024.0


def _eval_chunk_dev(model, obs_d, acts, ep_start, init_state, device):
    """_eval_chunk with observations already on device (narrowed views of one
    concatenated transfer — avoids ~100 CPU->MPS .to() calls per step)."""
    acts_d = tuple(a.to(device) if hasattr(a, "to") else a for a in acts)
    st = RecurrentPolicyStateV4(
        hidden=init_state.hidden.to(device), cell=init_state.cell.to(device))
    return evaluate_recurrent_sequence(
        model, obs_d, acts_d, ep_start.to(device), initial_state=st,
        validate=False, fused=True, preencode_observations=True,
        mid_chunk_reset=False)


def _eval_chunk_dev_with_logits(model, obs_d, acts, ep_start, init_state, device):
    """Smoke4 fused TBPTT evaluator that ALSO returns differentiable dense
    gate/candidate head logits from the SAME encode+LSTM+heads pass.

    Mirrors ``evaluate_encoded_action_sequence`` (encode_observation ->
    _core_input -> fused LSTM -> _policy_context -> sparse forced-action
    decode) and adds ``policy_head_logits`` on that context, so the PG loss
    and the exact anchor/step KL penalties share one forward. This removes
    smoke3's separate sampled 32-row KL forward per chunk (136/update).
    ``ep_start`` is the host CPU [T,B] tensor; mid-chunk resets are not
    supported here (single-episode trajectories never have one)."""
    if bool(ep_start[1:].any()):
        raise RuntimeError("fused-with-logits evaluator: mid-chunk reset unsupported")
    T = len(obs_d)
    B = int(obs_d[0].match_scalars.shape[0])
    acts_d = tuple(a.to(device) if hasattr(a, "to") else a for a in acts)
    ep_d = ep_start.to(device)
    st_h = init_state.hidden.to(device)
    st_c = init_state.cell.to(device)
    flat_obs = concatenate_padded_tensor_records(tuple(obs_d))
    encoded = model.encode_observation(flat_obs, validate=False)
    flat_actions = concatenate_padded_tensor_records(tuple(acts_d))
    keep = (~ep_d[0]).unsqueeze(-1).to(torch.float32)
    core_input = model._core_input(encoded).reshape(T, B, -1)
    with torch.autocast(device_type=core_input.device.type, enabled=False):
        core_input = core_input.float()
        if model.lstm_core is None:
            recurrent = model.core_mlp(core_input)
            final_hidden = recurrent[-1:]
            final_cell = torch.zeros_like(final_hidden)
        else:
            hidden = (st_h.float() * keep).unsqueeze(0)
            cell = (st_c.float() * keep).unsqueeze(0)
            recurrent, final_hidden, final_cell = torch._VF.lstm(
                core_input, (hidden, cell),
                (model.lstm_core.weight_ih, model.lstm_core.weight_hh,
                 model.lstm_core.bias_ih, model.lstm_core.bias_hh),
                True, 1, 0.0, model.training, False, False)
    recurrent_flat = recurrent.flatten(0, 1)
    context = model._policy_context(encoded, recurrent_flat, torch.zeros_like(recurrent_flat))
    gate_logits, cand_logits = policy_head_logits(model, context)
    evaluated = model._evaluate_sparse_forced_actions(
        flat_obs, context, flat_actions,
        gate_temperature=float(model.ppo_gate_temperature),
        action_temperature=float(model.ppo_action_temperature),
        continue_temperature=float(model.ppo_continue_temperature),
        validate=False, return_components=True)
    ev = types.SimpleNamespace(
        log_prob=evaluated[0].reshape(T, B),
        entropy=evaluated[1].reshape(T, B),
        value=context.value.reshape(T, B),
        components=evaluated[2] if len(evaluated) > 2 else None,
        final_state=RecurrentPolicyStateV4(hidden=final_hidden[0], cell=final_cell[0]),
    )
    return ev, gate_logits, cand_logits


_ENC_MEM_FIELDS = ("token_memory", "spatial_memory", "candidate_memory")


def _encoded_from_captures(traj_slice, device) -> EncodedObservationV4:
    """Rebuild one chunk's EncodedObservationV4 from per-step capture rows.

    Summaries stay fp32; token/candidate/spatial memories were cached fp16
    (max logit deviation ~1e-6 on real batches). Fields the heads never read
    after encode (own_card/group/child_memory, previous_action_summary —
    the latter only feeds the frozen LSTM core, whose output hidden is
    cached per step) are empty placeholders. WAIT-row spatial maps are
    zero-filled: the sparse ACT decoder indexes only ACT rows.
    """
    rows = len(traj_slice)
    fields: dict[str, torch.Tensor] = {}
    for name in ("scene_state", "spatial_summary", "scalar_summary",
                 "event_summary", "candidate_summary", "token_mask"):
        fields[name] = torch.cat(
            [t["encoded"][name] for t in traj_slice], 0).to(device)
    fields["token_memory"] = torch.cat(
        [t["encoded"]["token_memory"] for t in traj_slice], 0).to(device).float()
    fields["candidate_memory"] = torch.cat(
        [t["encoded"]["candidate_memory"] for t in traj_slice], 0).to(device).float()
    sp_parts = []
    for t in traj_slice:
        sp = t["encoded"]["spatial_memory"]
        if sp is None:
            sp = torch.zeros((1,) + tuple(t["encoded"]["spatial_shape"]),
                             dtype=torch.float16)
        sp_parts.append(sp)
    fields["spatial_memory"] = torch.cat(sp_parts, 0).to(device).float()
    for name in ("own_card_memory", "group_memory", "child_memory",
                 "previous_action_summary"):
        fields[name] = torch.empty((rows, 0), device=device)
    return EncodedObservationV4(**fields)


def _eval_chunk_cached_with_logits(model, obs_d, acts, traj_slice, device):
    """Heads-only twin of ``_eval_chunk_dev_with_logits`` for frozen-trunk
    PPO epochs: identical math (policy context from cached encoded +
    cached recurrent hidden, dense head logits, sparse forced-action
    evaluation) with NO trunk re-encode and NO LSTM/graph through the
    frozen 12.8M trunk. Chunk rows are B=1 per capture (ppo_update4
    narrow_batch), so hidden rows align 1:1 with traj_slice."""
    T = len(traj_slice)
    B = int(obs_d[0].match_scalars.shape[0])
    if B != 1:
        raise ValueError(f"cached chunk eval expects B=1 rows, got B={B}")
    acts_d = tuple(a.to(device) if hasattr(a, "to") else a for a in acts)
    flat_obs = concatenate_padded_tensor_records(tuple(obs_d))
    flat_actions = concatenate_padded_tensor_records(tuple(acts_d))
    encoded = _encoded_from_captures(traj_slice, device)
    hidden = torch.cat([t["hidden_next"] for t in traj_slice], 0).to(device)
    cell = torch.cat([t["cell_next"] for t in traj_slice], 0).to(device)
    context = model._policy_context(encoded, hidden, torch.zeros_like(hidden))
    gate_logits, cand_logits = policy_head_logits(model, context)
    evaluated = model._evaluate_sparse_forced_actions(
        flat_obs, context, flat_actions,
        gate_temperature=float(model.ppo_gate_temperature),
        action_temperature=float(model.ppo_action_temperature),
        continue_temperature=float(model.ppo_continue_temperature),
        validate=False, return_components=True)
    ev = types.SimpleNamespace(
        log_prob=evaluated[0].reshape(T, B),
        entropy=evaluated[1].reshape(T, B),
        value=context.value.reshape(T, B),
        components=evaluated[2] if len(evaluated) > 2 else None,
        final_state=RecurrentPolicyStateV4(hidden=hidden[-B:], cell=cell[-B:]),
    )
    return ev, gate_logits, cand_logits


def _eval_chunk(model, obs, acts, ep_start, init_state, device):
    obs_d = tuple(o.to(device) for o in obs)
    acts_d = tuple(a.to(device) if hasattr(a, "to") else a for a in acts)
    st = RecurrentPolicyStateV4(
        hidden=init_state.hidden.to(device), cell=init_state.cell.to(device))
    # Fused TBPTT: one encoded [T*B] pass + sparse ACT decode instead of T
    # stepped autograd graphs (the stepped path inflated RSS to ~15 GB).
    return evaluate_recurrent_sequence(
        model, obs_d, acts_d, ep_start.to(device), initial_state=st,
        validate=False, fused=True, preencode_observations=True,
        mid_chunk_reset=False)


DEPRECATED_ENTRYPOINT_MSG = (
    "Deprecated unsafe Everlight training path ({name}): lacks Phase 0/0.6 truncation, "
    "variable-duration GAE, cadence step-limit, or deck safeguards. Use canonical entrypoints "
    "'python -m hog26.phase2_run3' or 'python -m hog26.finetune_everlight smoke5'."
)


def ppo_update(model, anchor, episodes, opt, *, device, chunk: int = 128,
               epochs: int = 2, clip: float = 0.2, vf_coef: float = 0.5,
               ent_coef: float = 0.01, anchor_coef: float = 0.05,
               gamma: float = 0.99, lam: float = 0.95, max_updates_info=None) -> dict:
    """Deprecated PPO update; refused in favor of ppo_update4."""
    raise RuntimeError(DEPRECATED_ENTRYPOINT_MSG.format(name="ppo_update"))
    nll = 0
    losses: list[float] = []
    # Precompute advantages per episode.
    prepared = []
    for ep in episodes:
        traj = ep["trajectory"]
        T = len(traj)
        if T == 0:
            continue
        rewards = torch.tensor(ep["rewards"][:T], dtype=torch.float32).reshape(T, 1)
        values = torch.tensor([t["value"] for t in traj], dtype=torch.float32).reshape(T, 1)
        next_values = torch.zeros(T, 1)
        if T > 1:
            next_values[:-1] = values[1:]
        terminated = torch.zeros(T, 1, dtype=torch.bool)
        truncated = torch.zeros(T, 1, dtype=torch.bool)
        if ep["term"]:
            terminated[-1, 0] = True
        elif ep["trunc"]:
            truncated[-1, 0] = True
        adv, ret = generalized_advantage_estimate(
            rewards, values, next_values, terminated, truncated, gamma=gamma, gae_lambda=lam)
        prepared.append((ep, adv.reshape(-1), ret.reshape(-1)))
    if not prepared:
        return {"error": "no prepared episodes"}
    all_adv = torch.cat([a for _e, a, _r in prepared])
    adv_mean, adv_std = float(all_adv.mean()), float(all_adv.std() + 1e-8)
    tot_steps = sum(len(a) for _e, a, _r in prepared)
    explained = []
    for epoch in range(epochs):
        for ep, adv_raw, ret in prepared:
            traj = ep["trajectory"]
            adv_n = ((adv_raw - adv_mean) / adv_std).to(device)
            ret_d = ret.to(device)
            old_logp_all = torch.tensor([t["logp"] for t in traj], dtype=torch.float32)
            old_val_all = torch.tensor([t["value"] for t in traj], dtype=torch.float32)
            for start in range(0, len(traj), chunk):
                sl = slice(start, min(start + chunk, len(traj)))
                obs = [t["batch"] for t in traj[sl]]
                acts = [t["actions"] for t in traj[sl]]
                ep_start = torch.tensor([[t["episode_start"]] for t in traj[sl]], dtype=torch.bool)
                init_state = traj[start]["state_pre"]
                if init_state is None:
                    init_state = model.initial_state(1, device="cpu")
                ev = _eval_chunk(model, obs, acts, ep_start, init_state, device)
                new_logp = ev.log_prob.reshape(-1)
                new_val = ev.value.reshape(-1)
                with torch.no_grad():
                    ev_a = _eval_chunk(anchor, obs, acts, ep_start, init_state, "cpu")
                    anchor_logp = ev_a.log_prob.reshape(-1).cpu()
                    anchor_gate = ev_a.components.gate_log_prob.reshape(-1).cpu()
                    anchor_cand = ev_a.components.candidate_log_prob.reshape(-1, 2).sum(-1).cpu()
                new_logp_d = new_logp
                old_logp = old_logp_all[sl].to(device)
                ratio = torch.exp(new_logp_d - old_logp)
                adv_c = adv_n[sl]
                surr = torch.min(ratio * adv_c, torch.clamp(ratio, 1 - clip, 1 + clip) * adv_c)
                pg_loss = -surr.mean()
                old_val = old_val_all[sl].to(device)
                ret_c = ret_d[sl]
                v_clipped = old_val + torch.clamp(new_val - old_val, -clip, clip)
                v_loss = torch.max((new_val - ret_c) ** 2, (v_clipped - ret_c) ** 2).mean()
                ent = ev.entropy.reshape(-1).mean()
                anch = ((new_logp_d.cpu() - anchor_logp) ** 2).mean()
                loss = pg_loss + vf_coef * v_loss - ent_coef * ent + anchor_coef * anch
                if not torch.isfinite(loss):
                    metrics["nan_trips"] += 1
                    continue
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(gn):
                    metrics["nan_trips"] += 1
                    opt.zero_grad(set_to_none=True)
                    continue
                opt.step()
                losses.append(float(loss.detach().cpu()))
                metrics["steps"] += len(obs)
                metrics["clip_frac"] += float(((ratio - 1).abs() > clip).float().mean().detach().cpu())
                metrics["kl_old"] += float((old_logp - new_logp_d).mean().detach().cpu())
                metrics["kl_anchor"] += float((anchor_logp - new_logp_d.cpu()).mean().detach().cpu())
                metrics["kl_gate"] += float((anchor_gate - ev.components.gate_log_prob.reshape(-1).detach().cpu()).mean())
                metrics["kl_cand"] += float((anchor_cand - ev.components.candidate_log_prob.reshape(-1, 2).sum(-1).detach().cpu()).mean())
                metrics["anchor_sq"] += float(anch.detach().cpu())
                metrics["entropy"] += float(ent.detach().cpu())
                metrics["grad_norm"] += float(gn.detach().cpu())
                metrics["chunks"] += 1
                if device == "mps":
                    torch.mps.empty_cache()
        # explained variance (behavior values vs returns, rollout-time)
    for ep, adv_raw, ret in prepared:
        vals = torch.tensor([t["value"] for t in ep["trajectory"]], dtype=torch.float32)
        var_ret = float(ret.var())
        if var_ret > 1e-8:
            explained.append(1.0 - float((ret - vals).var()) / var_ret)
    n = max(1, metrics["chunks"])
    for k in ("clip_frac", "kl_old", "kl_anchor", "kl_gate", "kl_cand", "anchor_sq", "entropy", "grad_norm"):
        metrics[k] = round(metrics[k] / n, 5)
    metrics["loss_mean"] = round(sum(losses) / max(1, len(losses)), 5)
    metrics["explained_variance"] = round(sum(explained) / max(1, len(explained)), 4)
    metrics["total_steps"] = tot_steps
    metrics["param_drift"] = 0.0
    return dict(metrics)


def ppo_update2(model, anchor, episodes, opt, *, device, warmup: bool = False,
                chunk: int = 128, epochs: int = 1, clip: float = 0.2,
                vf_coef: float = 0.5, ent_coef: float = 0.01, kl_coef: float = 0.02,
                gate_kl_limit: float = 0.015, cand_kl_limit: float = 0.010,
                gamma: float = 0.99, lam: float = 0.95) -> dict:
    """Deprecated SMOKE2 PPO; refused in favor of ppo_update4."""
    raise RuntimeError(DEPRECATED_ENTRYPOINT_MSG.format(name="ppo_update2"))
    losses: list[float] = []
    prepared = []
    for ep in episodes:
        traj = ep["trajectory"]
        T = len(traj)
        if T == 0:
            continue
        rewards = torch.tensor(ep["rewards"][:T], dtype=torch.float32).reshape(T, 1)
        values = torch.tensor([t["value"] for t in traj], dtype=torch.float32).reshape(T, 1)
        next_values = torch.zeros(T, 1)
        if T > 1:
            next_values[:-1] = values[1:]
        terminated = torch.zeros(T, 1, dtype=torch.bool)
        truncated = torch.zeros(T, 1, dtype=torch.bool)
        if ep["term"]:
            terminated[-1, 0] = True
        elif ep["trunc"]:
            truncated[-1, 0] = True
        adv, ret = generalized_advantage_estimate(
            rewards, values, next_values, terminated, truncated, gamma=gamma, gae_lambda=lam)
        prepared.append((ep, adv.reshape(-1), ret.reshape(-1)))
    if not prepared:
        return {"error": "no prepared episodes"}
    all_adv = torch.cat([a for _e, a, _r in prepared])
    adv_mean, adv_std = float(all_adv.mean()), float(all_adv.std() + 1e-8)
    explained: list[float] = []
    for epoch in range(epochs):
        for ep, adv_raw, ret in prepared:
            traj = ep["trajectory"]
            T = len(traj)
            adv_n = ((adv_raw - adv_mean) / adv_std).to(device)
            ret_d = ret.to(device)
            old_logp_all = torch.tensor([t["logp"] for t in traj], dtype=torch.float32)
            old_val_all = torch.tensor([t["value"] for t in traj], dtype=torch.float32)
            for start in range(0, T, chunk):
                sl = slice(start, min(start + chunk, T))
                obs = [t["batch"] for t in traj[sl]]
                acts = [t["actions"] for t in traj[sl]]
                ep_start = torch.tensor(
                    [[t["episode_start"]] for t in traj[sl]], dtype=torch.bool)
                init_state = traj[start]["state_pre"]
                ev = _eval_chunk(model, obs, acts, ep_start, init_state, device)
                new_logp = ev.log_prob.reshape(-1)
                new_val = ev.value.reshape(-1)
                old_logp = old_logp_all[sl].to(device)
                old_val = old_val_all[sl].to(device)
                ret_c = ret_d[sl]
                v_clipped = old_val + torch.clamp(new_val - old_val, -clip, clip)
                v_loss = torch.max((new_val - ret_c) ** 2, (v_clipped - ret_c) ** 2).mean()
                loss = vf_coef * v_loss
                gkl = ckl = None
                if not warmup:
                    ratio = torch.exp(new_logp - old_logp)
                    adv_c = adv_n[sl]
                    surr = torch.min(ratio * adv_c, torch.clamp(ratio, 1 - clip, 1 + clip) * adv_c)
                    pg_loss = -surr.mean()
                    ent = ev.entropy.reshape(-1).mean()
                    # Exact analytical KL(pi_theta || pi_v80), same device.
                    # Full-chunk monitoring is no-grad (bounded memory); the
                    # differentiable penalty uses up to 8 sampled rows with
                    # their stored recurrent states (exact KL on those rows).
                    g_th, c_th = stepped_head_logits(
                        model, obs, ep_start, init_state, device, train=False)
                    with torch.no_grad():
                        g_an, c_an = stepped_head_logits(
                            anchor, obs, ep_start, init_state, device, train=False)
                    gm, cm = [], []
                    for ob in obs:
                        gmask, cmask = legality_masks(model, ob.to(device))
                        gm.append(gmask)
                        cm.append(cmask)
                    gate_mask = torch.stack(gm)
                    cand_mask = torch.stack(cm)
                    gkl = analytic_kl(g_th, g_an, gate_mask, model.ppo_gate_temperature).mean()
                    ckl_all = analytic_kl(c_th, c_an, cand_mask, model.ppo_action_temperature)
                    act_rows = torch.stack([
                        (a.gate.to(device) == GATE_ACT).to(torch.float32) for a in acts])
                    ckl = (ckl_all * act_rows).sum() / act_rows.sum().clamp_min(1.0)
                    sample_rows = torch.linspace(0, len(obs) - 1,
                                                 steps=min(32, len(obs))).long().tolist()
                    sub_obs = [obs[i] for i in sample_rows]
                    sub_start = RecurrentPolicyStateV4(
                        hidden=torch.cat([traj[start + i]["state_pre"].hidden for i in sample_rows]).to(device),
                        cell=torch.cat([traj[start + i]["state_pre"].cell for i in sample_rows]).to(device))
                    sub_ep = torch.zeros(len(sample_rows), dtype=torch.bool, device=device)
                    sg_th, sc_th = stepped_head_logits(
                        model, sub_obs, sub_ep, sub_start, device, train=True,
                        independent_rows=True)
                    with torch.no_grad():
                        sg_an, sc_an = stepped_head_logits(
                            anchor, sub_obs, sub_ep, sub_start, device, train=False,
                            independent_rows=True)
                    sgm, scm = [], []
                    for i in sample_rows:
                        gmask, cmask = legality_masks(model, obs[i].to(device))
                        sgm.append(gmask[0])
                        scm.append(cmask[0])
                    sgate_mask, scand_mask = torch.stack(sgm), torch.stack(scm)
                    s_gkl = analytic_kl(sg_th, sg_an, sgate_mask, model.ppo_gate_temperature).mean()
                    s_ckl = analytic_kl(sc_th, sc_an, scand_mask, model.ppo_action_temperature).mean()
                    if metrics.get("nan_trips", 0) == 0 and not bool(torch.isfinite(s_ckl + s_gkl)):
                        print("[smoke2] KL NaN source:", {
                            "sg_th": bool(torch.isfinite(sg_th).all()),
                            "sc_th": bool(torch.isfinite(sc_th).all()),
                            "sg_an": bool(torch.isfinite(sg_an).all()),
                            "sc_an": bool(torch.isfinite(sc_an).all()),
                            "gate_mask_rows": int(sgate_mask.all(dim=-1).sum()),
                            "cand_mask_rows": int(scand_mask.all(dim=-1).sum()),
                            "sgate_shape": tuple(sg_th.shape), "scand_shape": tuple(sc_th.shape),
                        }, flush=True)
                    loss = loss + pg_loss - ent_coef * ent + kl_coef * (s_gkl + s_ckl)
                if not bool(torch.isfinite(loss)):
                    metrics["nan_trips"] += 1
                    if metrics["nan_trips"] <= 3:
                        details = {
                            "v_loss": float(v_loss.detach().cpu()),
                            "ev_value": float(ev.value.detach().cpu().reshape(-1)[0]),
                            "new_logp": float(new_logp.detach().cpu()[0]),
                            "old_logp": float(old_logp.detach().cpu()[0]),
                        }
                        if not warmup:
                            details.update({
                                "pg_loss": float(pg_loss.detach().cpu()),
                                "entropy": float(ent.detach().cpu()),
                                "s_gkl": float(s_gkl.detach().cpu()),
                                "s_ckl": float(s_ckl.detach().cpu()),
                            })
                        print(f"[smoke2] NaN details: {details}", flush=True)
                    opt.zero_grad(set_to_none=True)
                    continue
                gkl_v = 0.0 if gkl is None else float(gkl.detach().cpu())
                ckl_v = 0.0 if ckl is None else float(ckl.detach().cpu())
                if (not warmup) and (gkl_v > gate_kl_limit or ckl_v > cand_kl_limit):
                    metrics["kl_early_stops"] += 1
                    opt.zero_grad(set_to_none=True)
                    continue
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not bool(torch.isfinite(gn)):
                    metrics["nan_trips"] += 1
                    opt.zero_grad(set_to_none=True)
                    continue
                opt.step()
                losses.append(float(loss.detach().cpu()))
                metrics["steps"] += len(obs)
                metrics["chunks"] += 1
                if not warmup:
                    metrics["clip_frac"] += float(
                        ((ratio - 1).abs() > clip).float().mean().detach().cpu())
                    metrics["entropy"] += float(ent.detach().cpu())
                    metrics["gate_kl"] += gkl_v
                    metrics["cand_kl"] += ckl_v
                metrics["grad_norm"] += float(gn.detach().cpu())
                if device == "mps":
                    torch.mps.empty_cache()
    for ep, adv_raw, ret in prepared:
        vals = torch.tensor([t["value"] for t in ep["trajectory"]], dtype=torch.float32)
        var_ret = float(ret.var())
        if var_ret > 1e-8:
            explained.append(1.0 - float((ret - vals).var()) / var_ret)
    n = max(1, int(metrics["chunks"]))
    for k in ("clip_frac", "entropy", "gate_kl", "cand_kl", "grad_norm"):
        metrics[k] = round(float(metrics[k]) / n, 5)
    metrics["loss_mean"] = round(sum(losses) / max(1, len(losses)), 5)
    metrics["explained_variance"] = round(sum(explained) / max(1, len(explained)), 4)
    metrics["total_steps"] = sum(len(ep["trajectory"]) for ep in episodes)
    total_chunks = int(metrics["chunks"]) + int(metrics.get("kl_early_stops", 0))
    metrics["kl_total_chunks"] = total_chunks
    metrics["kl_stop_fraction"] = round(float(metrics.get("kl_early_stops", 0)) / max(1, total_chunks), 3)
    return dict(metrics)


def is_value_param(name: str) -> bool:
    return name.startswith("value_head") or "value_skip" in name or name.startswith("value_context_norm")


# Smoke5 trunk freeze: policy/value HEADS only stay trainable (~4.01M params
# per PHASE2_FORENSIC_AUDIT param census); the shared encoder+LSTM trunk
# (~12.8M) is frozen with requires_grad=False and never enters an optimizer.
# Frozen modules: lstm_core, relation_transformer, spatial_encoder,
# input_projection, candidate_encoder and every *_encoder sub-encoder
# (card/token/mechanic/group/event/child/tower/effect/scalar/active_effect),
# previous_action_encoder, action_embedding, no_target_embedding.
HEAD_TRAINABLE_PREFIXES = (
    "gate_head.", "value_head.", "decoder_initial.", "cross_attention.",
    "decoder_norm.", "decoder_step.", "candidate_query.", "candidate_key.",
    "location_condition.", "location_query.", "location_film.", "location_key.",
    "continue_head.", "delay_offset_head.",
    "policy_context_norm.", "value_context_norm.", "core_output_norm.",
    "scene_policy_skip.", "spatial_policy_skip.", "candidate_policy_skip.",
    "scene_value_skip.", "spatial_value_skip.", "scalar_value_skip.",
    "event_value_skip.",
)


def is_head_param(name: str) -> bool:
    return any(name.startswith(p) for p in HEAD_TRAINABLE_PREFIXES)


def freeze_trunk(model) -> dict:
    """Freeze every non-head parameter; return the param census."""
    counts = {"total": 0, "trainable_heads": 0, "actor_heads": 0,
              "value_heads": 0, "frozen_trunk": 0}
    for n, p in model.named_parameters():
        counts["total"] += p.numel()
        if is_head_param(n):
            counts["trainable_heads"] += p.numel()
            counts["value_heads" if is_value_param(n) else "actor_heads"] += p.numel()
            p.requires_grad_(True)
        else:
            counts["frozen_trunk"] += p.numel()
            p.requires_grad_(False)
    return counts


def trunk_drift_vs(model, ref_sd: dict) -> float:
    """Max |drift| over frozen-trunk params vs a reference state dict (must be 0.0)."""
    drift = 0.0
    msd = model.state_dict()
    for n, _p in model.named_parameters():
        if is_head_param(n):
            continue
        drift = max(drift, float((msd[n].detach().cpu().float() - ref_sd[n].float()).abs().max()))
    return drift


def save_snapshot(model, step: int) -> Path:
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    p = SNAP_DIR / f"step_{step:03d}.pt"
    torch.save({"model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "update": step}, p)
    return p


def latest_snapshot() -> Path | None:
    if not SNAP_DIR.exists():
        return None
    files = sorted(SNAP_DIR.glob("step_*.pt"))
    return files[-1] if files else None


def latest_snapshot2() -> Path | None:
    if not SNAP2_DIR.exists():
        return None
    files = sorted(SNAP2_DIR.glob("full_*.pt"))
    return files[-1] if files else None


# ---------------------------------------------------------------------------
# Modes


def parity_test(out_path: str) -> dict:
    import base64

    import msgspec
    from royaleviser.model import Frame

    # Load t4 match-1 frames (teacher-forced parity vs live subprocess bridge).
    segs, cur, last = [], None, -10**9
    for line in open(ROOT / "artifacts/fl_everlight_t4_snapshot_p2.jsonl"):
        o = msgspec.json.decode(line.encode())
        if o.get("kind") != "frame":
            continue
        f = msgspec.msgpack.decode(base64.b64decode(o["msgpack_b64"]), type=Frame)
        if int(f.tick) < last - 100 or cur is None:
            cur = []
            segs.append(cur)
        last = int(f.tick)
        cur.append(f)
    frames = segs[0]
    print(f"[parity] frames={len(frames)}", flush=True)

    live = FirstLightBridge("everlight", gate_bias=1.5)
    t0 = time.perf_counter()
    live_plays = []
    for f in frames:
        p = live.step(f)
        if p is not None:
            live_plays.append((int(p.tick), int(p.hand_slot), str(p.card), int(p.x), int(p.y)))
            live.sent(True, p)
    live_s = time.perf_counter() - t0
    live.close()

    model = load_model("cpu")
    fast = InProcessBridge(model, mode="argmax", gate_bias=1.5, capture=True, device="cpu")
    t0 = time.perf_counter()
    fast_plays = []
    for f in frames:
        p = fast.step(f)
        if p is not None:
            fast_plays.append((int(p.tick), int(p.hand_slot), str(p.card), int(p.x), int(p.y)))
            fast.sent(True, p)
    fast_s = time.perf_counter() - t0
    fast.close()
    finite = all(math.isfinite(t["logp"]) and math.isfinite(t["value"]) for t in fast.trajectory)
    n_match = sum(1 for a, b in zip(live_plays, fast_plays) if a == b)
    res = {
        "frames": len(frames), "live_plays": len(live_plays), "inprocess_plays": len(fast_plays),
        "exact_match_positions": n_match,
        "identical": live_plays == fast_plays,
        "captured_acts": len(fast.trajectory), "finite_logp_value": bool(finite),
        "live_seconds": round(live_s, 1), "inprocess_seconds": round(fast_s, 1),
        "live_ms_per_frame": round(1000 * live_s / len(frames), 1),
        "inprocess_ms_per_frame": round(1000 * fast_s / len(frames), 1),
    }
    print(json.dumps(res, indent=2), flush=True)
    Path(out_path).write_text(json.dumps(res, indent=2) + "\n")
    return res


def eval_games(agent_model, n_games: int, decision_ms: int, device: str, *, seed0: int = 777000,
               gate_bias: float = 1.5, opp_gate_bias: float | None = None,
               agent_mode: str = "argmax", opp_mode: str | None = None,
               opp_decks: list[list[str]] | None = None) -> dict:
    from royalegym import make_env

    from hog26.arena import EVO_CARDS_26

    if opp_gate_bias is None:
        opp_gate_bias = gate_bias
    if opp_mode is None:
        opp_mode = agent_mode
    frozen = load_model(device)  # single-device eval: no cross-device copies
    agent = InProcessBridge(agent_model, mode=agent_mode, gate_bias=gate_bias, device=device)
    opp_bridge = InProcessBridge(frozen, mode=opp_mode, gate_bias=opp_gate_bias, device=device)
    wins = losses = draws = 0
    plays: Counter = Counter()
    opp_plays: Counter = Counter()
    crowns_diff = 0
    t0 = time.perf_counter()
    try:
        for g in range(n_games):
            seat = g % 2
            opp_deck = list(opp_decks[g % len(opp_decks)]) if opp_decks else list(HOG_DECK_NAMES)
            pair = [list(HOG_DECK_NAMES), opp_deck]
            if seat == 1:
                pair = pair[::-1]
            evolved = tuple(c for c in EVO_CARDS_26 if c in pair[0] and c in pair[1])
            env = make_env(deck=pair, evolved=evolved,
                           command_delay_ticks=20, decision_ms=decision_ms)
            opp = Opponent("v80", bridge=opp_bridge)
            try:
                ep = run_episode(env, agent, opp, seat, seed0 + g * 131, capture=False)
            finally:
                env.close()
            wins += ep["won"] == 1
            losses += ep["won"] == 0
            draws += ep["won"] not in (0, 1)
            # run_episode crowns are [agent, opp]
            crowns_diff += ep["crowns"][0] - ep["crowns"][1]
            plays.update(ep["plays"])
            opp_plays.update(ep.get("opp_plays") or {})
            print(f"[eval] g{g} seat{seat} won={ep['won']} crowns={ep['crowns']} ticks={ep['ticks']}", flush=True)
    finally:
        agent.close(); opp_bridge.close()
    n = max(1, n_games)
    return {
        "games": n_games, "decision_ms": decision_ms, "wins": wins, "losses": losses, "draws": draws,
        "win_rate": round(wins / n, 3), "crown_diff": round(crowns_diff / n, 2),
        "per_card_per_game": {c: round(plays.get(c, 0) / n, 2) for c in
                              ("Fireball", "Cannon", "HogRider", "Log", "Musketeer", "Skeletons")},
        "opp_per_card_per_game": {c: round(opp_plays.get(c, 0) / n, 2) for c in
                                  ("Fireball", "Cannon", "HogRider", "Log", "Musketeer", "Skeletons")},
        "opp_cards_per_game": round(sum(opp_plays.values()) / n, 2),
        "agent_gate_bias": gate_bias, "opp_gate_bias": opp_gate_bias,
        "agent_mode": agent_mode, "opp_mode": opp_mode,
        "cards_per_game": round(sum(plays.values()) / n, 2),
        "seconds": round(time.perf_counter() - t0, 1),
    }


def smoke(args) -> dict:
    raise RuntimeError(DEPRECATED_ENTRYPOINT_MSG.format(name="hog26.finetune_everlight smoke"))

    from hog26.arena import EVO_CARDS_26

    device = args.device
    print(f"[smoke] device={device} updates={args.updates} eps/update={args.eps_per_update}", flush=True)
    model = load_model(device)
    model.train()
    anchor = load_model("cpu")
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    agent = InProcessBridge(model, mode="sample", capture=True, device=device)
    decks = covered_decks(agent)
    frozen_opp = InProcessBridge(anchor, mode="argmax", gate_bias=1.5, device="cpu")
    snap_opp_bridge = None
    spec2_opp = None
    if args.with_specialist2:
        from hog26.fl_tournament import FLSimOpponent

        spec2_opp = FLSimOpponent(holder_env(), "specialist2", team=1)  # env patched per episode
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    abort = None
    history = []
    t_begin = time.perf_counter()
    total_env_steps = 0
    for upd in range(1, args.updates + 1):
        t_upd = time.perf_counter()
        episodes = []
        rates = Counter()
        for ei in range(args.eps_per_update):
            kind_roll = (ei + upd) % 10
            seat = (ei + upd) % 2
            if kind_roll < 5:
                opp_kind = "v80"
                opp_deck_name = ["hog_mirror", "log_bait_rocket", "evo_mk_fc", "pekka_bridge",
                                 "lava_loon", "mortar_bats", "beatdown"][ei % 7]
                if opp_deck_name not in decks:
                    opp_deck_name = "hog_mirror"
                if spec2_opp is not None and ei % 3 == 0:
                    opp = Opponent("specialist2", fl_opponent=spec2_opp)
                    opp_deck_name = "hog_mirror"
                else:
                    opp = Opponent("v80", bridge=frozen_opp)
            elif kind_roll < 8:
                opp_kind = "snapshot"
                snap = latest_snapshot()
                if snap is None:
                    opp = Opponent("v80", bridge=frozen_opp)
                else:
                    if snap_opp_bridge is None or snap_opp_bridge._snap_path != str(snap):  # type: ignore[attr-defined]
                        sd = torch.load(snap, map_location="cpu", weights_only=False)["model_state_dict"]
                        snap_opp_bridge = InProcessBridge(load_model("cpu", sd), mode="argmax", gate_bias=1.5, device="cpu")
                        snap_opp_bridge._snap_path = str(snap)  # type: ignore[attr-defined]
                    opp = Opponent("snapshot", bridge=snap_opp_bridge)
                opp_deck_name = "hog_mirror"
            else:
                opp_kind = "anti_spam"
                opp = Opponent("v80", bridge=frozen_opp)
                opp_deck_name = "anti_spam_push" if "anti_spam_push" in decks else "hog_mirror"
            opp_deck = decks.get(opp_deck_name, list(HOG_DECK_NAMES))
            pair = [list(HOG_DECK_NAMES), list(opp_deck)]
            if seat == 1:
                pair = pair[::-1]
            evolved = tuple(c for c in EVO_CARDS_26 if c in pair[0] and c in pair[1])
            env = make_env(deck=pair, evolved=evolved, command_delay_ticks=20, decision_ms=250)
            t_ep = time.perf_counter()
            try:
                ep = run_episode(env, agent, opp, seat, seed=900000 + upd * 10000 + ei * 137, capture=True)
            finally:
                env.close()
            ep["seconds"] = round(time.perf_counter() - t_ep, 1)
            ep["opp_kind"] = opp_kind
            ep["opp_deck"] = opp_deck_name
            episodes.append(ep)
            total_env_steps += ep["steps"]
            for c, v in ep["plays"].items():
                rates[c] += v
            print(f"[smoke] upd{upd} ep{ei} opp={opp_kind}/{opp_deck_name} seat={seat} "
                  f"won={ep['won']} crowns={ep['crowns']} steps={ep['steps']} captures={len(ep['trajectory'])} "
                  f"FB={ep['plays'].get('Fireball',0)} Cannon={ep['plays'].get('Cannon',0)} Hog={ep['plays'].get('HogRider',0)}", flush=True)
        n_eps = max(1, len(episodes))
        fb = rates.get("Fireball", 0) / n_eps
        cn = rates.get("Cannon", 0) / n_eps
        hg = rates.get("HogRider", 0) / n_eps
        t_roll = time.perf_counter() - t_upd
        pre = {k: v.detach().cpu().clone() for k, v in list(model.state_dict().items())[:5]}
        t_opt = time.perf_counter()
        met = ppo_update(model, anchor, episodes, opt, device=device, epochs=args.epochs)
        t_opt = time.perf_counter() - t_opt
        drift = 0.0
        for k, v in pre.items():
            drift += float((model.state_dict()[k].detach().cpu() - v).abs().mean())
        met["param_drift_sample"] = round(drift, 6)
        met["rollout_seconds"] = round(t_roll, 1)
        met["update_seconds"] = round(t_opt, 1)
        met["fb_per_game"] = round(fb, 2); met["cannon_per_game"] = round(cn, 2); met["hog_per_game"] = round(hg, 2)
        met["rss_mb"] = round(rss_mb(), 0)
        if device == "mps" and torch.backends.mps.is_available():
            try:
                met["mps_mb"] = round(torch.mps.current_allocated_memory() / 1e6, 0)
            except Exception:
                pass
        save_snapshot(model, upd)
        history.append({"update": upd, **met})
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"device": device, "updates_done": len(history), "history": history}, indent=2) + "\n")
        print(f"[smoke] upd{upd} done rollout={t_roll:.0f}s update={t_opt:.0f}s met={met}", flush=True)
        if met.get("nan_trips", 0) > 0 and float(met.get("loss_mean", 0)) != float(met.get("loss_mean", 0)):
            abort = f"NaN loss at update {upd}"
        elif fb < 0.8 or cn < 1.5 or hg < 3.5:
            abort = f"rate abort at update {upd}: FB={fb:.2f} Cannon={cn:.2f} Hog={hg:.2f}"
        if abort:
            print(f"[smoke] ABORT {abort}", flush=True)
            break
        # free episode batches
        for ep in episodes:
            ep["trajectory"] = []
    elapsed = time.perf_counter() - t_begin
    agent.close(); frozen_opp.close()
    if snap_opp_bridge is not None:
        snap_opp_bridge.close()
    res = {
        "device": device, "updates_done": len(history), "history": history,
        "total_env_steps": total_env_steps, "elapsed_seconds": round(elapsed, 1),
        "abort": abort, "decks": sorted(decks.keys()),
        "per_update_seconds": round(elapsed / max(1, len(history)), 1),
    }
    if args.eval_games > 0 and not abort:
        model.eval()
        res["eval_10tick"] = eval_games(model, args.eval_games, 500, device)
        res["eval_5tick"] = eval_games(model, min(10, args.eval_games), 250, device)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: res[k] for k in ("updates_done", "elapsed_seconds", "total_env_steps", "abort")}, indent=2), flush=True)
    print(f"[smoke] wrote {out}", flush=True)
    return res


def attach_detached_value(model) -> None:
    """Detach critic gradients from the shared trunk (vf_trunk_scale=0).

    Replaces ``model._policy_context`` on this instance only: the value
    branch reads ``core_output_norm(hidden).detach()`` while the policy
    branch keeps the live graph. Forward values are unchanged; the value
    loss can only train value_head / value_skip* / value_context_norm.
    """

    def detached_policy_context(self, encoded, hidden, cell):
        normalized = self.core_output_norm(hidden)
        policy_context = self.policy_context_norm(
            normalized
            + self.scene_policy_skip(encoded.scene_state)
            + self.spatial_policy_skip(encoded.spatial_summary)
            + self.candidate_policy_skip(encoded.candidate_summary)
        )
        value_context = self.value_context_norm(
            normalized.detach()
            + self.scene_value_skip(encoded.scene_state.detach())
            + self.spatial_value_skip(encoded.spatial_summary.detach())
            + self.scalar_value_skip(encoded.scalar_summary.detach())
            + self.event_value_skip(encoded.event_summary.detach())
        )
        return PolicyContextV4(
            policy_context=policy_context,
            value_context=value_context,
            encoded=encoded,
            next_state=RecurrentPolicyStateV4(hidden=hidden, cell=cell),
            value=self.value_head(value_context).squeeze(-1),
        )

    model._policy_context = types.MethodType(detached_policy_context, model)  # type: ignore[assignment]


def replay_anchor_logits(anchor, episodes, device: str) -> list[dict]:
    """Frozen-v80 gate/candidate logits + legality masks for every captured
    step, computed once per update by time-aligned batched replay across
    lanes (zero anchor forwards inside the PPO loop afterwards)."""
    trajs = [ep["trajectory"] for ep in episodes]
    out: list[dict] = [{"gate": [], "cand": [], "gate_mask": [], "cand_mask": []} for _ in trajs]
    if not trajs:
        return out
    tmax = max(len(t) for t in trajs)
    states: dict[int, RecurrentPolicyStateV4] = {}
    dev = torch.device(device)
    with torch.no_grad():
        for t in range(tmax):
            idx = [i for i, tr in enumerate(trajs) if t < len(tr)]
            if not idx:
                continue
            batch = concatenate_padded_tensor_records(
                tuple(trajs[i][t]["batch"] for i in idx)).to(dev)
            hidden, cell = [], []
            for i in idx:
                st = states.get(i)
                if st is None:
                    st = anchor.initial_state(1, device="cpu")
                hidden.append(st.hidden)
                cell.append(st.cell)
            state = RecurrentPolicyStateV4(
                hidden=torch.cat(hidden, 0).to(dev), cell=torch.cat(cell, 0).to(dev))
            ep_start = torch.tensor(
                [bool(trajs[i][t]["episode_start"]) for i in idx], dtype=torch.bool, device=dev)
            ctx = anchor.forward(batch, state, episode_start=ep_start, validate=False)
            g, c = policy_head_logits(anchor, ctx)
            gm, cm = legality_masks(anchor, batch)
            for j, i in enumerate(idx):
                out[i]["gate"].append(g[j].half().cpu())
                out[i]["cand"].append(c[j].half().cpu())
                out[i]["gate_mask"].append(gm[j].cpu())
                out[i]["cand_mask"].append(cm[j].cpu())
                states[i] = RecurrentPolicyStateV4(
                    hidden=ctx.next_state.hidden[j:j + 1].detach().cpu(),
                    cell=ctx.next_state.cell[j:j + 1].detach().cpu())
    for o in out:
        for k in o:
            o[k] = torch.stack(o[k]) if o[k] else torch.empty(0)
    return out


def epoch_kl_audit_full(model, episodes, anchor_cache) -> dict:
    """Smoke5 full anchor audit from rollout captures vs the anchor cache.

    gate: analytic KL all-rows mean. candidate: analytic KL ACT-rows mean.
    target: native k3 on selected-cell logp (capture target_logp vs cache
    target_logp), ACT-rows mean (+ all-rows mean for native comparability).
    continue: native binary KL from selected logp, ACT-rows mean.
    Target/continue are 0.0 with ``has_target=False`` on legacy caches.
    """
    g_tot, c_tot, t_tot, cont_tot, c_rows = 0.0, 0.0, 0.0, 0.0, 0
    gt = float(model.ppo_gate_temperature)
    ct = float(model.ppo_action_temperature)
    has_target = bool(anchor_cache) and "target_logp" in anchor_cache[0] \
        and anchor_cache[0]["target_logp"] is not None and len(anchor_cache[0]["target_logp"]) > 0
    for ep, cache in zip(episodes, anchor_cache):
        traj = ep["trajectory"]
        if not traj or cache["gate"].shape[0] != len(traj):
            continue
        g_th = torch.stack([t["gate_logits"].float() for t in traj])
        c_th = torch.stack([t["cand_logits"].float() for t in traj])
        g_kl = analytic_kl(g_th, cache["gate"].float(), cache["gate_mask"], gt)
        c_kl = analytic_kl(c_th, cache["cand"].float(), cache["cand_mask"], ct)
        act = torch.tensor([bool(t.get("act", False)) for t in traj])
        g_tot += float(g_kl.sum())
        c_tot += float(c_kl[act].sum()) if bool(act.any()) else 0.0
        c_rows += int(act.sum())
        if has_target and traj[0].get("target_logp") is not None:
            t_th = torch.tensor([float(t["target_logp"]) for t in traj], dtype=torch.float32)
            t_kl = sampled_kl_k3(t_th, cache["target_logp"].float().reshape(-1)).detach()
            cont_th = torch.tensor([float(t.get("continue_logp", 0.0)) for t in traj],
                                     dtype=torch.float32)
            cont_kl = binary_kl_from_selected_log_prob(
                cont_th, cache["continue_logp"].float().reshape(-1)).detach()
            t_tot += float(t_kl[act].sum()) if bool(act.any()) else 0.0
            cont_tot += float(cont_kl[act].sum()) if bool(act.any()) else 0.0
    n = sum(len(ep["trajectory"]) for ep in episodes)
    return {
        "gate": g_tot / max(1, n),
        "cand": c_tot / max(1, c_rows),
        "target_act": t_tot / max(1, c_rows),
        "target_allrows": t_tot / max(1, n),
        "continue_act": cont_tot / max(1, c_rows),
        "has_target": has_target,
    }


def epoch_kl_audit(model, episodes, anchor_cache) -> tuple[float, float]:
    """Exact mean KL(pi_rollout || pi_v80) from rollout-captured theta head
    logits vs cached anchor logits: gate over all rows, candidate over ACT
    rows. Always >= 0 per row (clamped in analytic_kl)."""
    full = epoch_kl_audit_full(model, episodes, anchor_cache)
    return (full["gate"], full["cand"])


def replay_anchor_cache5(anchor, episodes, device: str, chunk: int = 128) -> list[dict]:
    """Smoke5 anchor cache: per-episode sequential replay carrying the
    ANCHOR's own LSTM state (independent of theta state_pre), returning
    gate/candidate logits + masks AND selected-action target/continue
    log-probs (evaluator components) for the k3/binary anchor terms."""
    out: list[dict] = []
    dev = torch.device(device)
    with torch.no_grad():
        for ep in episodes:
            traj = ep["trajectory"]
            T = len(traj)
            cache = {"gate": [], "cand": [], "gate_mask": [], "cand_mask": [],
                     "target_logp": [], "continue_logp": []}
            state = anchor.initial_state(1, device="cpu")
            for start in range(0, T, chunk):
                sl = slice(start, min(start + chunk, T))
                clen = len(traj[sl])
                obs = [t["batch"] for t in traj[sl]]
                acts = [t["actions"] for t in traj[sl]]
                ep_start = torch.tensor(
                    [[t["episode_start"]] for t in traj[sl]], dtype=torch.bool)
                concat = concatenate_padded_tensor_records(tuple(obs)).to(dev)
                obs_d = tuple(concat.narrow_batch(i, 1) for i in range(clen))
                ev, g_logits, c_logits = _eval_chunk_dev_with_logits(
                    anchor, obs_d, acts, ep_start, state, device)
                flat = concatenate_padded_tensor_records(tuple(obs_d))
                gm, cm = legality_masks(anchor, flat)
                cache["gate"].append(g_logits.reshape(-1, 2).half().cpu())
                cache["cand"].append(c_logits.reshape(-1, c_logits.shape[-1]).half().cpu())
                cache["gate_mask"].append(gm.cpu())
                cache["cand_mask"].append(cm.cpu())
                comp = ev.components
                cache["target_logp"].append(
                    comp.target_log_prob.reshape(clen, -1).sum(dim=-1).float().cpu())
                cache["continue_logp"].append(
                    comp.continue_log_prob.reshape(clen).float().cpu())
                state = ev.final_state
            for k in cache:
                cache[k] = torch.cat(cache[k], dim=0) if cache[k] else torch.empty(0)
            out.append(cache)
    return out


def ppo_update3(model, episodes, opt_actor, opt_critic, anchor_cache, *, device,
                warmup: bool, actor_params, value_params, chunk: int = 64,
                clip: float = 0.2, vf_coef: float = 0.5, ent_coef: float = 0.01,
                kl_coef: float = 5.0, gate_kl_limit: float = 0.015,
                cand_kl_limit: float = 0.010, gamma: float = 0.99, lam: float = 0.95) -> dict:
    """Deprecated Smoke3 PPO; refused in favor of ppo_update4."""
    raise RuntimeError(DEPRECATED_ENTRYPOINT_MSG.format(name="ppo_update3"))
    losses: list[float] = []
    prepared = []
    for ep_idx, ep in enumerate(episodes):
        traj = ep["trajectory"]
        T = len(traj)
        if T == 0:
            continue
        rewards = torch.tensor(ep["rewards"][:T], dtype=torch.float32).reshape(T, 1)
        values = torch.tensor([t["value"] for t in traj], dtype=torch.float32).reshape(T, 1)
        next_values = torch.zeros(T, 1)
        if T > 1:
            next_values[:-1] = values[1:]
        terminated = torch.zeros(T, 1, dtype=torch.bool)
        truncated = torch.zeros(T, 1, dtype=torch.bool)
        if ep["term"]:
            terminated[-1, 0] = True
        elif ep["trunc"] or not ep["term"]:
            truncated[-1, 0] = True
        adv, ret = generalized_advantage_estimate(
            rewards, values, next_values, terminated, truncated, gamma=gamma, gae_lambda=lam)
        prepared.append((ep_idx, ep, adv.reshape(-1), ret.reshape(-1)))
    if not prepared:
        return {"error": "no prepared episodes"}
    all_adv = torch.cat([a for _i, _e, a, _r in prepared])
    adv_mean, adv_std = float(all_adv.mean()), float(all_adv.std() + 1e-8)
    total_steps = int(sum(len(ep["trajectory"]) for _i, ep, _a, _r in prepared))
    total_chunks = 0
    ep_gate_kl, ep_cand_kl = epoch_kl_audit(model, episodes, anchor_cache)
    metrics["epoch_gate_kl"] = round(ep_gate_kl, 6)
    metrics["epoch_cand_kl"] = round(ep_cand_kl, 6)
    metrics["gate_kl"] = metrics["epoch_gate_kl"]
    metrics["cand_kl"] = metrics["epoch_cand_kl"]
    epoch_stop = (not warmup) and (ep_gate_kl > gate_kl_limit or ep_cand_kl > cand_kl_limit)
    metrics["kl_epoch_stop"] = int(epoch_stop)
    metrics["kl_trigger_gate"] = round(ep_gate_kl, 6) if epoch_stop else None
    metrics["kl_trigger_cand"] = round(ep_cand_kl, 6) if epoch_stop else None
    if epoch_stop:
        return {**dict(metrics), "chunks": 0, "chunks_updated": 0, "total_chunks": 0,
                "steps": 0, "total_steps": total_steps, "clip_frac": 0.0, "entropy": 0.0,
                "grad_norm": 0.0, "loss_mean": 0.0, "nan_trips": 0,
                "explained_variance": 0.0}
    if not warmup:
        opt_actor.zero_grad(set_to_none=True)
    opt_critic.zero_grad(set_to_none=True)
    for epi, (ep, adv_raw, ret) in [(i, (e, a, r)) for i, e, a, r in prepared]:
        traj = ep["trajectory"]
        T = len(traj)
        adv_n = ((adv_raw - adv_mean) / adv_std).to(device)
        ret_d = ret.to(device)
        old_logp_all = torch.tensor([t["logp"] for t in traj], dtype=torch.float32)
        old_val_all = torch.tensor([t["value"] for t in traj], dtype=torch.float32)
        cache = anchor_cache[epi]
        for start in range(0, T, chunk):
            sl = slice(start, min(start + chunk, T))
            clen = len(traj[sl])
            total_chunks += 1
            obs = [t["batch"] for t in traj[sl]]
            acts = [t["actions"] for t in traj[sl]]
            ep_start = torch.tensor([[t["episode_start"]] for t in traj[sl]], dtype=torch.bool)
            init_state = traj[start]["state_pre"]
            concat = concatenate_padded_tensor_records(tuple(obs)).to(device)
            obs_d = tuple(concat.narrow_batch(i, 1) for i in range(clen))
            ev = _eval_chunk_dev(model, obs_d, acts, ep_start, init_state, device)
            new_logp = ev.log_prob.reshape(-1)
            new_val = ev.value.reshape(-1)
            old_logp = old_logp_all[sl].to(device)
            old_val = old_val_all[sl].to(device)
            ret_c = ret_d[sl]
            v_clipped = old_val + torch.clamp(new_val - old_val, -clip, clip)
            v_loss = torch.max((new_val - ret_c) ** 2, (v_clipped - ret_c) ** 2).mean()
            w = clen / max(1, total_steps)
            if warmup:
                loss = vf_coef * v_loss
                if not bool(torch.isfinite(loss)):
                    metrics["nan_trips"] += 1
                    opt_critic.zero_grad(set_to_none=True)
                    continue
                opt_critic.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(value_params, 1.0)
                if not bool(torch.isfinite(gn)):
                    metrics["nan_trips"] += 1
                    opt_critic.zero_grad(set_to_none=True)
                    continue
                opt_critic.step()
                losses.append(float(loss.detach().cpu()))
                metrics["steps"] += clen
                metrics["chunks"] += 1
                metrics["grad_norm"] += float(gn.detach().cpu())
            else:
                ratio = torch.exp(new_logp - old_logp)
                adv_c = adv_n[sl]
                surr = torch.min(ratio * adv_c, torch.clamp(ratio, 1 - clip, 1 + clip) * adv_c)
                pg_loss = -surr.mean()
                ent = ev.entropy.reshape(-1).mean()
                # Differentiable exact-KL penalty on up to 32 sampled rows in
                # ONE batched forward, anchor logits/masks from cache.
                sample_rows = sorted(set(torch.linspace(
                    0, clen - 1, steps=min(32, clen)).long().tolist()))
                sub_batch = concatenate_padded_tensor_records(
                    tuple(obs[i] for i in sample_rows)).to(device)
                sub_start = RecurrentPolicyStateV4(
                    hidden=torch.cat([traj[start + i]["state_pre"].hidden for i in sample_rows]).to(device),
                    cell=torch.cat([traj[start + i]["state_pre"].cell for i in sample_rows]).to(device))
                sub_ep = torch.zeros(len(sample_rows), dtype=torch.bool, device=device)
                sctx = model.forward(sub_batch, sub_start, episode_start=sub_ep, validate=False)
                sg_th, sc_th = policy_head_logits(model, sctx)
                sg_an = cache["gate"][start:start + clen][sample_rows].to(device).float()
                sc_an = cache["cand"][start:start + clen][sample_rows].to(device).float()
                sgm = cache["gate_mask"][start:start + clen][sample_rows].to(device)
                scm = cache["cand_mask"][start:start + clen][sample_rows].to(device)
                s_gkl = analytic_kl(sg_th, sg_an, sgm, model.ppo_gate_temperature).mean()
                s_ckl_all = analytic_kl(sc_th, sc_an, scm, model.ppo_action_temperature)
                act_s = torch.tensor(
                    [bool(traj[start + i].get("act", False)) for i in sample_rows], device=device)
                s_ckl = (s_ckl_all * act_s.float()).sum() / act_s.float().sum().clamp_min(1.0) \
                    if bool(act_s.any()) else torch.zeros((), device=device)
                loss = pg_loss + vf_coef * v_loss - ent_coef * ent + kl_coef * (s_gkl + s_ckl)
                if not bool(torch.isfinite(loss)):
                    metrics["nan_trips"] += 1
                    continue
                (loss * w).backward()
                losses.append(float(loss.detach().cpu()))
                metrics["steps"] += clen
                metrics["chunks"] += 1
                metrics["clip_frac"] += float(((ratio - 1).abs() > clip).float().mean().detach().cpu())
                metrics["entropy"] += float(ent.detach().cpu())
                metrics["kl_pen_gate"] += float(s_gkl.detach().cpu())
                metrics["kl_pen_cand"] += float(s_ckl.detach().cpu())
            if device == "mps":
                torch.mps.empty_cache()
    explained: list[float] = []
    for _epi, ep, _adv_raw, ret in prepared:
        vals = torch.tensor([t["value"] for t in ep["trajectory"]], dtype=torch.float32)
        var_ret = float(ret.var())
        if var_ret > 1e-8:
            explained.append(1.0 - float((ret - vals).var()) / var_ret)
    n = max(1, int(metrics["chunks"]))
    for k in ("clip_frac", "entropy", "grad_norm", "kl_pen_gate", "kl_pen_cand"):
        if k in metrics:
            metrics[k] = round(float(metrics[k]) / n, 5)
    if not warmup:
        all_params = list(actor_params) + list(value_params)
        gn = torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        if bool(torch.isfinite(gn)):
            metrics["grad_norm"] = round(float(gn.detach().cpu()), 5)
            opt_actor.step()
            opt_critic.step()
        else:
            metrics["nan_trips"] += 1
    opt_actor.zero_grad(set_to_none=True) if not warmup else None
    opt_critic.zero_grad(set_to_none=True)
    metrics["loss_mean"] = round(sum(losses) / max(1, len(losses)), 5)
    metrics["explained_variance"] = round(sum(explained) / max(1, len(explained)), 4)
    metrics["total_steps"] = total_steps
    metrics["total_chunks"] = total_chunks
    metrics["chunks_updated"] = int(metrics["chunks"])
    metrics["chunks_updated_pct"] = round(100.0 * int(metrics["chunks"]) / max(1, total_chunks), 1)
    return dict(metrics)


def latest_snapshot3() -> Path | None:
    if not SNAP3_DIR.exists():
        return None
    files = sorted(SNAP3_DIR.glob("full_*.pt"))
    return files[-1] if files else None


def latest_snapshot4() -> Path | None:
    if not SNAP4_DIR.exists():
        return None
    files = sorted(SNAP4_DIR.glob("full_*.pt"))
    return files[-1] if files else None


# ---------------------------------------------------------------------------
# Overnight guardrails (adaptive KL coef, cosine actor LR, checkpoints/evals)
# Spec: start kl_coef=0.35; x1.4 (cap 2.5) if anchor gate KL>0.045 or cand
# KL>0.035; /1.15 (floor 0.25) if both <0.020. Wide hard abort (0.15/0.10
# in ppo_update4) unchanged. LR: linear warmup updates 3-5, cosine decay
# updates 6-85 from 1.5e-5 to 5e-6; critic detached at 5e-5.


def actor_lr_at(upd: int, total_updates: int = 85, lr_max: float = 1.5e-5,
                lr_min: float = 5e-6) -> float:
    if upd <= 2:
        return 0.0
    if upd <= 5:
        return float(lr_max * (upd - 2) / 3.0)
    prog = min(1.0, max(0.0, (upd - 6) / max(1, total_updates - 6)))
    return float(lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog)))


def adapt_kl_coef(kl_coef: float, anchor_gate_kl: float, anchor_cand_kl: float) -> float:
    if anchor_gate_kl > 0.045 or anchor_cand_kl > 0.035:
        return min(2.5, kl_coef * 1.4)
    if anchor_gate_kl < 0.020 and anchor_cand_kl < 0.020:
        return max(0.25, kl_coef / 1.15)
    return float(kl_coef)


def _card_rates_healthy(fb: float, cn: float, hg: float) -> bool:
    return fb >= 1.0 and cn >= 2.0 and hg >= 3.0


def save_overnight_checkpoint(path: Path, model, upd: int, template: dict,
                              opt_actor, opt_critic, kl_coef_next: float,
                              lr_actor_now: float) -> Path:
    """Full v80-format checkpoint (play_live-loadable), unlike the bare
    smoke snapshots: template = v80 payload (schema/contract/temps), weights
    and split Adam states replaced. Custom keys carry both optimizers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(template)
    payload["model_state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload["checkpoint_id"] = f"phase2_overnight_upd{upd:03d}"
    payload["update_step"] = int(upd)
    extra = dict(template.get("extra") or {})
    extra.update({"phase2_overnight_update": int(upd), "kl_coef_next": float(kl_coef_next),
                  "lr_actor": float(lr_actor_now)})
    payload["extra"] = extra
    payload["optimizer_state_dict"] = opt_actor.state_dict() if opt_actor is not None else None
    payload["overnight_opt_actor_state_dict"] = (
        opt_actor.state_dict() if opt_actor is not None else None)
    payload["overnight_opt_critic_state_dict"] = (
        opt_critic.state_dict() if opt_critic is not None else None)
    payload["kl_coef_next"] = float(kl_coef_next)
    torch.save(payload, path)
    return path


def latest_overnight_snapshot(history: list[dict]) -> Path | None:
    """Most recent healthy upd_*.pt (pool refreshes when a new every-10
    checkpoint lands; unhealthy checkpoints are skipped as opponents)."""
    if not OVERNIGHT_DIR.exists():
        return None
    by_upd = {int(h["update"]): h for h in history}
    for p in sorted(OVERNIGHT_DIR.glob("upd_*.pt"), reverse=True):
        try:
            u = int(p.stem.split("_")[1])
        except Exception:
            continue
        h = by_upd.get(u)
        if h is not None and _card_rates_healthy(
                float(h.get("fb_per_game", 0)), float(h.get("cannon_per_game", 0)),
                float(h.get("hog_per_game", 0))):
            return p
    return None


def _eval_card_healthy(ev: dict) -> bool:
    pc = ev.get("per_card_per_game") or {}
    return _card_rates_healthy(float(pc.get("Fireball", 0)), float(pc.get("Cannon", 0)),
                                float(pc.get("HogRider", 0)))


def _fmt_eval(ev: dict | None) -> str:
    if not ev:
        return "not run"
    pc = ev.get("per_card_per_game") or {}
    return (f"{ev.get('wins')}/{ev.get('games')} win_rate={ev.get('win_rate')} "
            f"crown_diff={ev.get('crown_diff')} "
            f"FB/Cannon/Hog={pc.get('Fireball')}/{pc.get('Cannon')}/{pc.get('HogRider')} "
            f"cards/g={ev.get('cards_per_game')} ({ev.get('seconds')}s)")


def _write_overnight_report(*, history, mid_evals, final_evals, best_info, abort,
                            elapsed_s, total_env_steps, decks, spec2_loaded,
                            playlive_check, smoke4_note: str) -> Path:
    total_nans = sum(int(h.get("nan_trips", 0)) for h in history)
    peak_rss = max([float(h.get("rss_mb", 0)) for h in history], default=0)
    eval_s = 0.0
    for ev in list(mid_evals) + [v for v in final_evals.values() if isinstance(v, dict)]:
        eval_s += float(ev.get("seconds", 0) or 0)
    lines = [
        "# PHASE 2 OVERNIGHT REPORT — MPS 2-epoch run (85 updates)",
        "",
        f"Abort: `{abort}` | updates done: {len(history)} | env steps: {total_env_steps} | "
        f"training wall: {elapsed_s:.0f}s | eval wall (in-run): {eval_s:.0f}s | "
        f"total NaNs: {total_nans} | peak RSS: {peak_rss:.0f} MB",
        "",
        smoke4_note,
        "",
        f"Decks covered (FL catalog): {sorted(decks)}. PEKKA bridge excluded: Bandit + "
        "RoyalGhost are absent from the FL catalog (verified), so the PEKKA ladder "
        "matchup cannot be tensored by either FL policy.",
        f"specialist2 opponent loaded: {spec2_loaded} (frozen lanes alternate v80/specialist2; "
        "snapshot lanes hog-mirror; anti-spam lanes v80 on anti_spam_push).",
        "Mix per 10 lanes: 5 frozen (v80/specialist2, meta decks rotated by update so all "
        "covered meta decks appear), 3 self-play snapshot (latest healthy upd_*.pt, "
        "refreshes every 10 updates), 2 anti-spam push.",
        "",
        "## Update curve",
        "",
        "| upd | phase | anchor_gkl | anchor_ckl | kl_coef_used | lr_actor | EV | FB/g | Cannon/g | Hog/g | peak RSS MB | sec/upd | NaNs |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for h in history:
        lines.append(
            f"| {h.get('update')} | {h.get('phase')} | {h.get('anchor_gate_kl')} | "
            f"{h.get('anchor_cand_kl')} | {h.get('kl_coef_used', h.get('kl_coef'))} | "
            f"{h.get('lr_actor')} | {h.get('explained_variance')} | {h.get('fb_per_game')} | "
            f"{h.get('cannon_per_game')} | {h.get('hog_per_game')} | {h.get('rss_mb')} | "
            f"{h.get('total_seconds')} | {h.get('nan_trips')} |")
    lines += ["", "## Mid-run 20-game evals (10-tick, bias 1.5, vs frozen v80)", ""]
    if mid_evals:
        for ev in mid_evals:
            lines.append(f"- upd {ev.get('update')}: {_fmt_eval(ev)} healthy={_eval_card_healthy(ev)}")
    else:
        lines.append("- none (run ended before update 20)")
    if best_info:
        lines.append(f"- best_10t.pt <- upd {best_info.get('update')} "
                     f"(win_rate={best_info.get('win_rate')}, healthy={best_info.get('healthy')})")
    lines += ["", "## Final evals vs frozen v80", ""]
    for k in ("best_10tick40", "best_5tick20_sampled", "best_antideck20", "final_10tick40"):
        if k in final_evals:
            lines.append(f"- {k}: {_fmt_eval(final_evals[k])}")
    if playlive_check:
        lines.append(f"- play_live --check on best: rc={playlive_check.get('returncode')} "
                     f"tail={playlive_check.get('tail')!r}")
    # Verdict: SHIP iff best 40g 10-tick >=45% + spec health bars + 0 NaNs + live check rc 0.
    cand = final_evals.get("best_10tick40") or {}
    pc = cand.get("per_card_per_game") or {}
    checks = {
        "best_10tick40 win_rate>=0.45": bool(cand) and float(cand.get("win_rate", 0)) >= 0.45,
        "best_10tick40 cards FB>=1.0 Cannon>=2.0 Hog>=3.0": bool(cand) and _eval_card_healthy(cand),
        "0 NaNs": total_nans == 0,
        "play_live --check rc==0": bool(playlive_check) and playlive_check.get("returncode") == 0,
    }
    verdict = "SHIP" if all(checks.values()) else "HOLD"
    lines += ["", "## Verdict: **" + verdict + "**", ""]
    for k, v in checks.items():
        lines.append(f"- {'PASS' if v else 'FAIL'}: {k}")
    lines += [
        "",
        "## Test best_10t.pt live on Redmi (exact command)",
        "",
        "```bash",
        ".venv/bin/python -m hog26.play_live --bot firstlight:artifacts/phase2_overnight/best_10t.pt --fl-gate-bias 1.5",
        "```",
        "",
        "(best_10t is a full v80-format checkpoint; artifacts/phase2_overnight is a symlink to the "
        "Everlight-named real dir so play_live resolves the yes-delay tree for this path.)",
        "",
    ]
    out = OVERNIGHT_REPORT
    out.write_text("\n".join(lines))
    return out


def _clone_state_dict_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _clone_state_dict_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_state_dict_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_state_dict_cpu(v) for v in obj)
    return copy.deepcopy(obj)


def _snapshot_params_and_opts(model, opts):
    params = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    opt_snaps = []
    seen_ids: dict[int, int] = {}
    for o in opts:
        if o is None:
            opt_snaps.append(None)
            continue
        oid = id(o)
        if oid in seen_ids:
            opt_snaps.append(("alias", seen_ids[oid]))
        else:
            seen_ids[oid] = len(opt_snaps)
            opt_snaps.append(_clone_state_dict_cpu(o.state_dict()))
    return params, opt_snaps


def _restore_params_and_opts(model, opts, snap):
    params, opt_snaps = snap
    dev = next(model.parameters()).device
    model.load_state_dict({k: v.to(dev) for k, v in params.items()}, strict=True)
    if opt_snaps is None:
        return
    for o, osnap in zip(opts, opt_snaps):
        if o is None or osnap is None:
            continue
        if isinstance(osnap, tuple) and len(osnap) == 2 and osnap[0] == "alias":
            continue
        o.load_state_dict(_clone_state_dict_cpu(osnap))
        o.zero_grad(set_to_none=True)


def compute_bootstrap_value(
    model,
    ep: dict,
    device: torch.device | str,
    *,
    trunk_dtype: str | None = None,
) -> float:
    """Compute bootstrap V(s_T) for a truncated episode from its final observation."""
    final_batch = ep.get("final_batch")
    if final_batch is not None and model is not None:
        final_state = ep.get("final_state")
        if final_state is None:
            traj = ep.get("trajectory") or []
            if traj and traj[-1].get("hidden_next") is not None and traj[-1].get("cell_next") is not None:
                final_state = RecurrentPolicyStateV4(
                    hidden=traj[-1]["hidden_next"],
                    cell=traj[-1]["cell_next"],
                )
            else:
                raise ValueError(
                    "Truncated episode with 'final_batch' is missing both 'final_state' "
                    "and preceding 'hidden_next'/'cell_next'; refusing silent zero recurrent initialization"
                )
        st = RecurrentPolicyStateV4(
            hidden=final_state.hidden.to(device),
            cell=final_state.cell.to(device),
        )
        ep_start = torch.tensor(
            [bool(ep.get("final_first", False))], dtype=torch.bool, device=device
        )
        eff_trunk_dtype = ep.get("trunk_dtype") if trunk_dtype is None else trunk_dtype
        with torch.no_grad():
            ctx = _forward_policy_context(
                model, final_batch.to(device), st, ep_start,
                device=device, trunk_dtype=eff_trunk_dtype, bf16_nograd=False,
            )
            return float(ctx.value.detach().cpu().reshape(-1)[0])
    if ep.get("bootstrap_value") is not None:
        return float(ep["bootstrap_value"])
    raise ValueError("Truncated episode requires 'final_batch' or 'bootstrap_value' for bootstrapping")


def aggregate_transition_rewards(ep: dict, T: int, gamma_base: float) -> torch.Tensor:
    """Aggregate sub-step rewards under the base-step discount convention.

    For macro-transition t with sub-steps [(offset_ms_m, r_m), ...], each sub-step
    occurring offset_ms_m after the start of transition t is discounted by
    gamma_base ** (offset_ms_m / 250.0), matching the expanded base-step return.
    """
    substeps = ep.get("transition_substeps")
    if substeps is not None:
        if len(substeps) < T:
            raise ValueError(f"transition_substeps length {len(substeps)} < trajectory length {T}")
        agg = []
        g_b = float(gamma_base)
        for t in range(T):
            total_r = 0.0
            for offset_ms, r_val in substeps[t]:
                if float(offset_ms) < 0.0:
                    raise ValueError(f"sub-step offset_ms must be non-negative, got {offset_ms}")
                total_r += (g_b ** (float(offset_ms) / 250.0)) * float(r_val)
            agg.append(total_r)
        return torch.tensor(agg, dtype=torch.float32).reshape(T, 1)
    if len(ep["rewards"]) < T:
        raise ValueError(f"rewards length {len(ep['rewards'])} < trajectory length {T}")
    return torch.tensor(ep["rewards"][:T], dtype=torch.float32).reshape(T, 1)


def resolve_transition_durations_ms(ep: dict, T: int) -> list[float]:
    """Return per-transition elapsed durations in ms for each of T recorded steps."""
    if ep.get("elapsed_ms") is not None:
        raw = list(ep["elapsed_ms"])
        if len(raw) != T:
            raise ValueError(f"elapsed_ms length {len(raw)} != trajectory length {T}")
        out = [float(d) for d in raw]
    elif ep.get("elapsed_ticks") is not None:
        raw = list(ep["elapsed_ticks"])
        if len(raw) != T:
            raise ValueError(f"elapsed_ticks length {len(raw)} != trajectory length {T}")
        out = [float(tk) * SIM_TICK_MS for tk in raw]
    else:
        default_dms = float(ep.get("decision_ms", 250) or 250)
        out = [default_dms] * T
    for idx, d in enumerate(out):
        if not math.isfinite(d) or d < 0.0:
            raise ValueError(f"Invalid elapsed duration at step {idx}: {d!r}")
    return out


def generalized_advantage_estimate_variable(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    *,
    gamma_t: torch.Tensor,
    gae_lambda_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute variable-duration GAE without leaking traces across episode boundaries."""
    if (
        rewards.ndim != 2
        or tuple(values.shape) != tuple(rewards.shape)
        or tuple(next_values.shape) != tuple(rewards.shape)
        or tuple(gamma_t.shape) != tuple(rewards.shape)
        or tuple(gae_lambda_t.shape) != tuple(rewards.shape)
    ):
        raise ValueError("rewards, values, next_values, gamma_t, and gae_lambda_t must share [T,B]")
    time_steps, batch_size = rewards.shape
    for mask, label in ((terminated, "terminated"), (truncated, "truncated")):
        if mask.dtype != torch.bool or tuple(mask.shape) != (time_steps, batch_size):
            raise ValueError(f"{label} must be bool [T,B]")
    if torch.any(terminated & truncated):
        raise ValueError("a transition cannot be both terminated and truncated")
    for name, tensor in (
        ("rewards", rewards), ("values", values), ("next_values", next_values),
        ("gamma_t", gamma_t), ("gae_lambda_t", gae_lambda_t),
    ):
        if not tensor.is_floating_point() or not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{name} must be finite floating-point")
    if bool(((gamma_t < 0.0) | (gamma_t > 1.0)).any()):
        raise ValueError("gamma_t must be in [0, 1]")
    if bool(((gae_lambda_t < 0.0) | (gae_lambda_t > 1.0)).any()):
        raise ValueError("gae_lambda_t must be in [0, 1]")

    not_terminal = (~terminated).to(rewards.dtype)
    deltas = rewards + gamma_t * not_terminal * next_values - values
    trace_continues = (~(terminated | truncated)).to(rewards.dtype)
    advantage = torch.empty_like(rewards)
    running = torch.zeros(batch_size, device=rewards.device, dtype=rewards.dtype)
    for step in range(time_steps - 1, -1, -1):
        running = deltas[step] + gamma_t[step] * gae_lambda_t[step] * trace_continues[step] * running
        advantage[step] = running
    return advantage, advantage + values


def prepare_episode_gae(
    ep: dict,
    *,
    model=None,
    device: torch.device | str = "cpu",
    gamma: float = 0.9997,
    lam: float = 0.98,
    trunk_dtype: str | None = None,
) -> dict:
    """Separate terminated, truncated, and interrupted episodes and compute variable-duration GAE."""
    traj = ep["trajectory"]
    T = len(traj)
    if T == 0:
        return {"status": "empty", "adv": None, "ret": None, "bootstrap_value": None,
                "gamma_dt": None, "lambda_dt": None, "gamma_t": None, "lambda_t": None,
                "elapsed_ms": None, "rewards": None}
    ep_term = bool(ep.get("term", False))
    ep_trunc = bool(ep.get("trunc", False))
    ep_interrupted = bool(ep.get("interrupted", False)) or ep.get("end_reason") == "interrupted" or (not ep_term and not ep_trunc)
    if ep_interrupted:
        return {"status": "interrupted", "adv": None, "ret": None, "bootstrap_value": None,
                "gamma_dt": None, "lambda_dt": None, "gamma_t": None, "lambda_t": None,
                "elapsed_ms": None, "rewards": None}

    rewards = aggregate_transition_rewards(ep, T, gamma)
    values = torch.tensor([t["value"] for t in traj], dtype=torch.float32).reshape(T, 1)
    next_values = torch.zeros(T, 1)
    if T > 1:
        next_values[:-1] = values[1:]
    terminated = torch.zeros(T, 1, dtype=torch.bool)
    truncated = torch.zeros(T, 1, dtype=torch.bool)
    bootstrap_val: float | None = None
    if ep_term:
        status = "terminated"
        terminated[-1, 0] = True
    else:
        status = "truncated"
        truncated[-1, 0] = True
        eff_trunk_dtype = ep.get("trunk_dtype") if trunk_dtype is None else trunk_dtype
        bootstrap_val = compute_bootstrap_value(model, ep, device, trunk_dtype=eff_trunk_dtype)
        next_values[-1, 0] = bootstrap_val

    elapsed_ms = resolve_transition_durations_ms(ep, T)
    g_list, l_list = [], []
    for d_ms in elapsed_ms:
        g_i, l_i = scale_gae_params(gamma, lam, d_ms)
        g_list.append(g_i)
        l_list.append(l_i)
    gamma_t = torch.tensor(g_list, dtype=torch.float32).reshape(T, 1)
    lambda_t = torch.tensor(l_list, dtype=torch.float32).reshape(T, 1)
    adv, ret = generalized_advantage_estimate_variable(
        rewards, values, next_values, terminated, truncated,
        gamma_t=gamma_t, gae_lambda_t=lambda_t,
    )
    return {
        "status": status,
        "adv": adv.reshape(-1),
        "ret": ret.reshape(-1),
        "rewards": rewards.reshape(-1),
        "bootstrap_value": bootstrap_val,
        "elapsed_ms": elapsed_ms,
        "gamma_t": gamma_t.reshape(-1),
        "lambda_t": lambda_t.reshape(-1),
        "gamma_dt": float(gamma_t.mean().item()),
        "lambda_dt": float(lambda_t.mean().item()),
    }


def _param_grad_norm(params) -> float:
    """Compute unclipped L2 gradient norm over params; returns NaN on non-finite grads."""
    sq = 0.0
    for p in params:
        if p.grad is not None:
            g = p.grad.detach().float()
            if not bool(torch.isfinite(g).all()):
                return float("nan")
            sq += float(g.pow(2).sum())
    return sq ** 0.5


def ppo_update4(model, episodes, opt_actor, opt_critic, anchor_cache, *, device,
                warmup: bool, actor_params, value_params, chunk: int = 128,
                clip: float = 0.2, vf_coef: float = 0.5, ent_coef: float = 0.0,
                kl_coef: float = 0.4, anchor_gate_abort: float = 0.15,
                anchor_cand_abort: float = 0.10, anchor_target_abort: float = 0.50,
                kl_coef_continue: float | None = None,
                normalize_adv: bool = False, max_epochs: int = 2,
                step_gate_limit: float = 0.012, step_cand_limit: float = 0.008,
                step_hard_limit: float = 0.025, gamma: float = 0.9997, lam: float = 0.98,
                use_cached_trunk: bool = False, profile_out: dict | None = None,
                trunk_dtype: str | None = None) -> dict:
    """Smoke4 PPO: split anchor-KL vs per-update step-KL (no 0.015 freeze).

    - Anchor KL(pi_rollout || pi_v80) from rollout-captured logits vs the
      folded anchor cache: only a WIDE safety abort (>0.15 gate / >0.10
      cand) skips the update. Differentiable anchor penalty (kl_coef=0.25)
      is computed from the PG forward's own dense logits — zero extra
      forwards.
    - Up to ``max_epochs`` full-rollout accumulated epochs. Epoch 2's
      accumulation measures exact step KL(pi_epoch1 || pi_old) from its
      chunk logits vs rollout-captured old logits (free: those forwards
      ARE pi_epoch1); its step is taken only if step_gate<=0.012 and
      step_cand<=0.008, discarded if in (0.012/0.008, 0.025], and epoch 1
      is rolled back (params+Adam) only if step KL exceeds 0.025.
    - Warmup: critic-only per-chunk steps, actor frozen (as smoke3)."""
    metrics: Counter = Counter()
    losses: list[float] = []
    prepared = []
    bootstrap_values: list[float] = []
    for ep_idx, ep in enumerate(episodes):
        gae_res = prepare_episode_gae(
            ep, model=model, device=device, gamma=gamma, lam=lam, trunk_dtype=trunk_dtype,
        )
        status = gae_res["status"]
        if status == "empty":
            continue
        if status == "interrupted":
            metrics["interrupted_skipped"] += 1
            continue
        if status == "terminated":
            metrics["terminated_episodes"] += 1
        elif status == "truncated":
            metrics["truncated_episodes"] += 1
            if gae_res["bootstrap_value"] is not None:
                bootstrap_values.append(float(gae_res["bootstrap_value"]))
        prepared.append((ep_idx, ep, gae_res["adv"], gae_res["ret"]))
    if bootstrap_values:
        metrics["bootstrap_value_mean"] = round(sum(bootstrap_values) / len(bootstrap_values), 6)
        metrics["bootstrap_value_min"] = round(min(bootstrap_values), 6)
        metrics["bootstrap_value_max"] = round(max(bootstrap_values), 6)
    if not prepared:
        return {**dict(metrics), "error": "no prepared episodes"}
    all_adv = torch.cat([a for _i, _e, a, _r in prepared])
    adv_mean, adv_std = float(all_adv.mean()), float(all_adv.std() + 1e-8)
    total_steps = int(sum(len(ep["trajectory"]) for _i, ep, _a, _r in prepared))
    total_chunks = sum((len(ep["trajectory"]) + chunk - 1) // chunk
                         for _i, ep, _a, _r in prepared)

    _audit = epoch_kl_audit_full(model, episodes, anchor_cache)
    anc_g, anc_c = _audit["gate"], _audit["cand"]
    anc_t, anc_cont = _audit["target_act"], _audit["continue_act"]
    metrics["anchor_gate_kl"] = round(anc_g, 6)
    metrics["anchor_cand_kl"] = round(anc_c, 6)
    metrics["anchor_target_kl"] = round(anc_t, 6)
    metrics["anchor_target_kl_allrows"] = round(_audit["target_allrows"], 6)
    metrics["anchor_continue_kl"] = round(anc_cont, 6)
    metrics["anchor_kl_max"] = round(max(anc_g, anc_c, anc_t, anc_cont), 6)
    metrics["anchor_has_target"] = int(_audit["has_target"])
    metrics["gate_kl"] = metrics["anchor_gate_kl"]
    metrics["cand_kl"] = metrics["anchor_cand_kl"]
    metrics["target_kl"] = metrics["anchor_target_kl"]
    metrics["continue_kl"] = metrics["anchor_continue_kl"]
    metrics["step_gate_kl"] = 0.0
    metrics["step_cand_kl"] = 0.0
    metrics["step_target_kl"] = 0.0
    metrics["step_continue_kl"] = 0.0
    metrics["epochs_taken"] = 0
    metrics["step_kl_rollback"] = 0
    metrics["nan_rollback"] = 0
    metrics["rollback_events"] = 0
    metrics["non_finite_grad_events"] = 0
    metrics["non_finite_loss_events"] = 0
    metrics["failed_optimizer_steps"] = 0
    metrics["actor_grad_norm"] = 0.0
    metrics["critic_grad_norm"] = 0.0
    metrics["lstm_grad_norm"] = 0.0
    metrics["anchor_abort"] = 0
    metrics["kl_epoch_stop"] = 0
    anchor_abort = (not warmup) and (anc_g > anchor_gate_abort or anc_c > anchor_cand_abort
                                     or (_audit["has_target"] and anc_t > anchor_target_abort))
    if anchor_abort:
        metrics["anchor_abort"] = 1
        metrics["kl_trigger_gate"] = round(anc_g, 6)
        metrics["kl_trigger_cand"] = round(anc_c, 6)
        return {**dict(metrics), "chunks": 0, "chunks_updated": 0, "total_chunks": total_chunks,
                "steps": 0, "total_steps": total_steps, "clip_frac": 0.0, "entropy": 0.0,
                "grad_norm": 0.0, "loss_mean": 0.0, "nan_trips": 0,
                "explained_variance": 0.0, "explained_variance_pooled": None,
                "error": "anchor_safety_abort"}
    metrics["kl_trigger_gate"] = None
    metrics["kl_trigger_cand"] = None
    lstm_params = [p for n, p in model.named_parameters() if "lstm_core" in n and p.requires_grad]

    def _accumulate_epoch(epoch_idx: int):
        """One full-rollout accumulation. Returns (st, step_g, step_c).
        Step KL vs pi_old is measured from this epoch's detached logits."""
        if not warmup:
            opt_actor.zero_grad(set_to_none=True)
        opt_critic.zero_grad(set_to_none=True)
        st = {"losses": [], "steps": 0, "chunks": 0, "nan": 0,
              "nf_loss": 0, "nf_grad": 0, "failed_steps": 0, "clip": 0.0,
              "ent": 0.0, "kpg": 0.0, "kpc": 0.0, "kpt": 0.0, "kpcont": 0.0,
              "g_sum": 0.0, "c_gn_sum": 0.0, "g_rows": 0,
              "c_sum": 0.0, "c_rows": 0, "sg_sum": 0.0, "sg_rows": 0,
              "sc_sum": 0.0, "sc_rows": 0, "st_sum": 0.0, "st_rows": 0,
              "scont_sum": 0.0, "scont_rows": 0}
        for epi, ep, adv_raw, ret in prepared:
            traj = ep["trajectory"]
            T = len(traj)
            # Smoke5: NO std division (audit root cause #2: raw adv std was
            # 0.07-0.12/episode, so /std amplified noise ~10x). Raw
            # mean-centered advantages only, as in native distributed_ppo.
            if normalize_adv:
                adv_n = ((adv_raw - adv_mean) / adv_std).to(device)
            else:
                adv_n = (adv_raw - adv_mean).to(device)
            ret_d = ret.to(device)
            old_logp_all = torch.tensor([t["logp"] for t in traj], dtype=torch.float32)
            old_val_all = torch.tensor([t["value"] for t in traj], dtype=torch.float32)
            cache = anchor_cache[epi]
            for start in range(0, T, chunk):
                sl = slice(start, min(start + chunk, T))
                clen = len(traj[sl])
                obs = [t["batch"] for t in traj[sl]]
                acts = [t["actions"] for t in traj[sl]]
                ep_start = torch.tensor([[t["episode_start"]] for t in traj[sl]], dtype=torch.bool)
                init_state = traj[start]["state_pre"]
                concat = concatenate_padded_tensor_records(tuple(obs)).to(device)
                obs_d = tuple(concat.narrow_batch(i, 1) for i in range(clen))
                _cached = (use_cached_trunk and traj[start].get("encoded") is not None
                           and all(t.get("encoded") is not None for t in traj[sl]))
                _pt0 = time.perf_counter() if profile_out is not None else 0.0
                if _cached:
                    ev, g_logits, c_logits = _eval_chunk_cached_with_logits(
                        model, obs_d, acts, traj[sl], device)
                    if warmup:
                        g_logits = c_logits = None
                elif warmup:
                    ev = _eval_chunk_dev(model, obs_d, acts, ep_start, init_state, device)
                    g_logits = c_logits = None
                else:
                    ev, g_logits, c_logits = _eval_chunk_dev_with_logits(
                        model, obs_d, acts, ep_start, init_state, device)
                if profile_out is not None:
                    profile_out["ppo_heads_s"] = profile_out.get("ppo_heads_s", 0.0) \
                        + (time.perf_counter() - _pt0)
                new_logp = ev.log_prob.reshape(-1)
                new_val = ev.value.reshape(-1)
                old_logp = old_logp_all[sl].to(device)
                old_val = old_val_all[sl].to(device)
                ret_c = ret_d[sl]
                v_clipped = old_val + torch.clamp(new_val - old_val, -clip, clip)
                v_loss = torch.max((new_val - ret_c) ** 2, (v_clipped - ret_c) ** 2).mean()
                w = clen / max(1, total_steps)
                if not warmup:
                    g_flat = g_logits.reshape(-1, g_logits.shape[-1])
                    c_flat = c_logits.reshape(-1, c_logits.shape[-1])
                    act_mask = torch.tensor([bool(t.get("act", False)) for t in traj[sl]], device=device)
                if warmup:
                    loss = vf_coef * v_loss
                    if not bool(torch.isfinite(loss)):
                        st["nan"] += 1
                        st["nf_loss"] += 1
                        st["failed_steps"] += 1
                        opt_critic.zero_grad(set_to_none=True)
                        continue
                    # critic-only per-chunk step (actor grads are detached/frozen)
                    opt_critic.zero_grad(set_to_none=True)
                    loss.backward()
                    c_gn = _param_grad_norm(value_params)
                    gn = torch.nn.utils.clip_grad_norm_(value_params, 1.0)
                    if not (math.isfinite(c_gn) and bool(torch.isfinite(gn))):
                        st["nan"] += 1
                        st["nf_grad"] += 1
                        st["failed_steps"] += 1
                        opt_critic.zero_grad(set_to_none=True)
                        continue
                    opt_critic.step()
                    st["losses"].append(float(loss.detach().cpu()))
                    st["steps"] += clen
                    st["chunks"] += 1
                    st["g_sum"] += float(gn.detach().cpu())
                    st["c_gn_sum"] += float(c_gn)
                    continue
                ratio = torch.exp(new_logp - old_logp)
                adv_c = adv_n[sl]
                surr = torch.min(ratio * adv_c, torch.clamp(ratio, 1 - clip, 1 + clip) * adv_c)
                pg_loss = -surr.mean()
                ent = ev.entropy.reshape(-1).mean()
                # Exact differentiable anchor KL from THIS forward's logits.
                ag = cache["gate"][start:start + clen].to(device).float().reshape(-1, 2)
                ac_ = cache["cand"][start:start + clen].to(device).float()
                ac_ = ac_.reshape(-1, ac_.shape[-1])
                agm = cache["gate_mask"][start:start + clen].to(device).reshape(-1, 2)
                acm = cache["cand_mask"][start:start + clen].to(device)
                acm = acm.reshape(-1, acm.shape[-1])
                a_gkl = analytic_kl(g_flat, ag, agm, model.ppo_gate_temperature)
                a_ckl = analytic_kl(c_flat, ac_, acm, model.ppo_action_temperature)
                anc_g_mean = a_gkl.mean()
                anc_c_mean = (a_ckl * act_mask.float()).sum() / act_mask.float().sum().clamp_min(1.0) \
                    if bool(act_mask.any()) else torch.zeros((), device=device)
                # Smoke5: target/placement (k3 on selected-cell logp) + continue
                # (binary KL) anchor terms, ACT-rows mean, from this forward's
                # evaluator components vs the replayed anchor cache.
                cont_coef = kl_coef if kl_coef_continue is None else float(kl_coef_continue)
                t_learner = None
                cont_learner = None
                if cache.get("target_logp") is not None and len(cache["target_logp"]) and ev.components is not None:
                    t_learner = ev.components.target_log_prob.reshape(clen, -1).sum(dim=-1)
                    t_anchor = cache["target_logp"][start:start + clen].to(device).float().reshape(-1)
                    a_tkl = sampled_kl_k3(t_learner, t_anchor)
                    cont_learner = ev.components.continue_log_prob.reshape(clen)
                    cont_anchor = cache["continue_logp"][start:start + clen].to(device).float().reshape(-1)
                    a_contkl = binary_kl_from_selected_log_prob(cont_learner, cont_anchor)
                else:
                    a_tkl = torch.zeros(clen, device=device)
                    a_contkl = torch.zeros(clen, device=device)
                anc_t_mean = (a_tkl * act_mask.float()).sum() / act_mask.float().sum().clamp_min(1.0) \
                    if bool(act_mask.any()) else torch.zeros((), device=device)
                anc_cont_mean = (a_contkl * act_mask.float()).sum() / act_mask.float().sum().clamp_min(1.0) \
                    if bool(act_mask.any()) else torch.zeros((), device=device)
                loss = pg_loss + vf_coef * v_loss - ent_coef * ent \
                    + kl_coef * (anc_g_mean + anc_c_mean + anc_t_mean) + cont_coef * anc_cont_mean
                if not bool(torch.isfinite(loss)):
                    st["nan"] += 1
                    st["nf_loss"] += 1
                    continue
                # Step KL of this epoch's policy vs pi_old (detached audit,
                # using rollout-captured old logits; free in epoch 2).
                with torch.no_grad():
                    og = torch.stack([t["gate_logits"].float() for t in traj[sl]]).to(device).reshape(-1, 2)
                    oc = torch.stack([t["cand_logits"].float() for t in traj[sl]]).to(device)
                    oc = oc.reshape(-1, oc.shape[-1])
                    s_gkl = analytic_kl(g_flat.detach(), og, agm, model.ppo_gate_temperature)
                    s_ckl = analytic_kl(c_flat.detach(), oc, acm, model.ppo_action_temperature)
                    st["sg_sum"] += float(s_gkl.sum().cpu())
                    st["sg_rows"] += int(s_gkl.shape[0])
                    if bool(act_mask.any()):
                        st["sc_sum"] += float(s_ckl[act_mask].sum().cpu())
                        st["sc_rows"] += int(act_mask.sum().cpu())
                    if t_learner is not None and traj[sl][0].get("target_logp") is not None:
                        ot = torch.tensor([float(t["target_logp"]) for t in traj[sl]],
                                          dtype=torch.float32, device=device)
                        s_tkl = sampled_kl_k3(t_learner.detach(), ot)
                        if bool(act_mask.any()):
                            st["st_sum"] += float(s_tkl[act_mask].sum().cpu())
                            st["st_rows"] += int(act_mask.sum().cpu())
                    if cont_learner is not None and traj[sl][0].get("continue_logp") is not None:
                        ocont = torch.tensor([float(t["continue_logp"]) for t in traj[sl]],
                                             dtype=torch.float32, device=device)
                        s_contkl = binary_kl_from_selected_log_prob(cont_learner.detach(), ocont)
                        if bool(act_mask.any()):
                            st["scont_sum"] += float(s_contkl[act_mask].sum().cpu())
                            st["scont_rows"] += int(act_mask.sum().cpu())
                    st["g_sum"] += float(a_gkl.detach().sum().cpu())
                    st["g_rows"] += int(a_gkl.shape[0])
                    if bool(act_mask.any()):
                        st["c_sum"] += float(a_ckl[act_mask].sum().cpu())
                        st["c_rows"] += int(act_mask.sum().cpu())
                _pt0 = time.perf_counter() if profile_out is not None else 0.0
                (loss * w).backward()
                if profile_out is not None:
                    profile_out["ppo_heads_s"] = profile_out.get("ppo_heads_s", 0.0) \
                        + (time.perf_counter() - _pt0)
                st["losses"].append(float(loss.detach().cpu()))
                st["steps"] += clen
                st["chunks"] += 1
                st["clip"] += float(((ratio - 1).abs() > clip).float().mean().detach().cpu())
                st["ent"] += float(ent.detach().cpu())
                st["kpg"] += float(anc_g_mean.detach().cpu())
                st["kpc"] += float(anc_c_mean.detach().cpu())
                st["kpt"] += float(anc_t_mean.detach().cpu())
                st["kpcont"] += float(anc_cont_mean.detach().cpu())
                if device == "mps":
                    torch.mps.empty_cache()
        step_g = st["sg_sum"] / max(1, st["sg_rows"])
        step_c = st["sc_sum"] / max(1, st["sc_rows"])
        return st, step_g, step_c

    def _epoch_kl_dict(st) -> dict[str, float]:
        return {
            "gate": round(st["sg_sum"] / max(1, st["sg_rows"]), 6),
            "cand": round(st["sc_sum"] / max(1, st["sc_rows"]), 6),
            "target": round(st.get("st_sum", 0.0) / max(1, st.get("st_rows", 0)), 6),
            "continue": round(st.get("scont_sum", 0.0) / max(1, st.get("scont_rows", 0)), 6),
        }

    def _step_epoch(st):
        actor_gn = _param_grad_norm(actor_params)
        critic_gn = _param_grad_norm(value_params)
        lstm_gn = _param_grad_norm(lstm_params) if lstm_params else 0.0
        all_params = list(actor_params) + list(value_params)
        gn = torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        finite_all = (
            math.isfinite(actor_gn)
            and math.isfinite(critic_gn)
            and math.isfinite(lstm_gn)
            and bool(torch.isfinite(gn))
        )
        if not finite_all:
            return False, {
                "grad_norm": 0.0,
                "actor_grad_norm": 0.0 if not math.isfinite(actor_gn) else round(actor_gn, 5),
                "critic_grad_norm": 0.0 if not math.isfinite(critic_gn) else round(critic_gn, 5),
                "lstm_grad_norm": 0.0 if not math.isfinite(lstm_gn) else round(lstm_gn, 5),
                "non_finite": True,
            }
        opt_actor.step()
        opt_critic.step()
        return True, {
            "grad_norm": round(float(gn.detach().cpu()), 5),
            "actor_grad_norm": round(actor_gn, 5),
            "critic_grad_norm": round(critic_gn, 5),
            "lstm_grad_norm": round(lstm_gn, 5),
            "non_finite": False,
        }

    explained: list[float] = []
    all_vals_list: list[torch.Tensor] = []
    all_rets_list: list[torch.Tensor] = []
    for _epi, ep, _adv_raw, ret in prepared:
        vals = torch.tensor([t["value"] for t in ep["trajectory"]], dtype=torch.float32)
        all_vals_list.append(vals)
        all_rets_list.append(ret.float())
        var_ret = float(ret.var())
        if var_ret > 1e-8:
            explained.append(1.0 - float((ret - vals).var()) / var_ret)
    ev_mean = round(sum(explained) / max(1, len(explained)), 4) if explained else 0.0
    all_vals = torch.cat(all_vals_list)
    all_rets = torch.cat(all_rets_list)
    var_all_ret = float(all_rets.var(unbiased=False)) if all_rets.numel() > 0 else 0.0
    var_all_err = float((all_rets - all_vals).var(unbiased=False)) if all_rets.numel() > 0 else 0.0
    if all_rets.numel() > 0 and var_all_ret > 1e-8:
        ev_pooled: float | None = round(1.0 - var_all_err / var_all_ret, 4)
        pooled_near_zero = False
    else:
        ev_pooled = None
        pooled_near_zero = True

    if warmup:
        st, _sg, _sc = _accumulate_epoch(0)
        metrics["epochs_taken"] = 1
        metrics["chunks"] = st["chunks"]
        metrics["steps"] = st["steps"]
        metrics["nan_trips"] = st["nan"]
        metrics["non_finite_loss_events"] = st["nf_loss"]
        metrics["non_finite_grad_events"] = st["nf_grad"]
        metrics["failed_optimizer_steps"] = st["failed_steps"]
        metrics["grad_norm"] = round(st["g_sum"] / max(1, st["chunks"]), 5)
        metrics["actor_grad_norm"] = 0.0
        metrics["critic_grad_norm"] = round(st["c_gn_sum"] / max(1, st["chunks"]), 5)
        metrics["lstm_grad_norm"] = 0.0
        metrics["loss_mean"] = round(sum(st["losses"]) / max(1, len(st["losses"])), 5) if st["losses"] else 0.0
        metrics["clip_frac"] = 0.0
        metrics["entropy"] = 0.0
        losses.extend(st["losses"])
    else:
        snap = _snapshot_params_and_opts(model, [opt_actor, opt_critic])
        st1, _sg1, _sc1 = _accumulate_epoch(0)
        ekl1 = _epoch_kl_dict(st1)
        metrics["epoch1_step_gate_kl"] = ekl1["gate"]
        metrics["epoch1_step_cand_kl"] = ekl1["cand"]
        metrics["epoch1_step_target_kl"] = ekl1["target"]
        metrics["epoch1_step_continue_kl"] = ekl1["continue"]
        metrics["non_finite_loss_events"] = st1["nf_loss"]
        ok1, ginfo1 = _step_epoch(st1)
        if not ok1:
            metrics["nan_trips"] = st1["nan"] + 1
            metrics["non_finite_grad_events"] = 1
            metrics["failed_optimizer_steps"] = 1 + st1["nf_loss"]
            metrics["nan_rollback"] = 1
            metrics["rollback_events"] = 1
            _restore_params_and_opts(model, [opt_actor, opt_critic], snap)
            metrics["epochs_taken"] = 0
            metrics["chunks"] = 0
            metrics["steps"] = 0
            metrics["grad_norm"] = 0.0
            metrics["actor_grad_norm"] = ginfo1["actor_grad_norm"]
            metrics["critic_grad_norm"] = ginfo1["critic_grad_norm"]
            metrics["lstm_grad_norm"] = ginfo1["lstm_grad_norm"]
            metrics["loss_mean"] = round(sum(st1["losses"]) / max(1, len(st1["losses"])), 5) if st1["losses"] else 0.0
            metrics["clip_frac"] = round(st1["clip"] / max(1, st1["chunks"]), 5)
            metrics["entropy"] = round(st1["ent"] / max(1, st1["chunks"]), 5)
        else:
            metrics["epochs_taken"] = 1
            metrics["chunks"] = st1["chunks"]
            metrics["steps"] = st1["steps"]
            metrics["nan_trips"] = st1["nan"]
            metrics["failed_optimizer_steps"] = st1["nf_loss"]
            metrics["grad_norm"] = ginfo1["grad_norm"]
            metrics["actor_grad_norm"] = ginfo1["actor_grad_norm"]
            metrics["critic_grad_norm"] = ginfo1["critic_grad_norm"]
            metrics["lstm_grad_norm"] = ginfo1["lstm_grad_norm"]
            metrics["epoch1_grad_norm"] = ginfo1["grad_norm"]
            metrics["epoch1_actor_grad_norm"] = ginfo1["actor_grad_norm"]
            metrics["epoch1_critic_grad_norm"] = ginfo1["critic_grad_norm"]
            metrics["epoch1_lstm_grad_norm"] = ginfo1["lstm_grad_norm"]
            metrics["loss_mean"] = round(sum(st1["losses"]) / max(1, len(st1["losses"])), 5) if st1["losses"] else 0.0
            metrics["clip_frac"] = round(st1["clip"] / max(1, st1["chunks"]), 5)
            metrics["entropy"] = round(st1["ent"] / max(1, st1["chunks"]), 5)
            metrics["kl_pen_gate"] = round(st1["kpg"] / max(1, st1["chunks"]), 5)
            metrics["kl_pen_cand"] = round(st1["kpc"] / max(1, st1["chunks"]), 5)
            metrics["kl_pen_target"] = round(st1.get("kpt", 0.0) / max(1, st1["chunks"]), 5)
            metrics["kl_pen_continue"] = round(st1.get("kpcont", 0.0) / max(1, st1["chunks"]), 5)
            if max_epochs >= 2:
                st2, sg2, sc2 = _accumulate_epoch(1)
                ekl2 = _epoch_kl_dict(st2)
                metrics["epoch2_step_gate_kl"] = ekl2["gate"]
                metrics["epoch2_step_cand_kl"] = ekl2["cand"]
                metrics["epoch2_step_target_kl"] = ekl2["target"]
                metrics["epoch2_step_continue_kl"] = ekl2["continue"]
                metrics["step_gate_kl"] = ekl2["gate"]
                metrics["step_cand_kl"] = ekl2["cand"]
                metrics["step_target_kl"] = ekl2["target"]
                metrics["step_continue_kl"] = ekl2["continue"]
                metrics["nan_trips"] = int(metrics["nan_trips"]) + st2["nan"]
                metrics["non_finite_loss_events"] = int(metrics["non_finite_loss_events"]) + st2["nf_loss"]
                metrics["failed_optimizer_steps"] = int(metrics["failed_optimizer_steps"]) + st2["nf_loss"]
                if sg2 > step_hard_limit or sc2 > step_hard_limit:
                    _restore_params_and_opts(model, [opt_actor, opt_critic], snap)
                    metrics["step_kl_rollback"] = 1
                    metrics["rollback_events"] = int(metrics["rollback_events"]) + 1
                    metrics["epochs_taken"] = 0
                elif sg2 <= step_gate_limit and sc2 <= step_cand_limit:
                    ok2, ginfo2 = _step_epoch(st2)
                    if ok2:
                        metrics["epochs_taken"] = 2
                        metrics["grad_norm"] = ginfo2["grad_norm"]
                        metrics["actor_grad_norm"] = ginfo2["actor_grad_norm"]
                        metrics["critic_grad_norm"] = ginfo2["critic_grad_norm"]
                        metrics["lstm_grad_norm"] = ginfo2["lstm_grad_norm"]
                        metrics["epoch2_grad_norm"] = ginfo2["grad_norm"]
                        metrics["epoch2_actor_grad_norm"] = ginfo2["actor_grad_norm"]
                        metrics["epoch2_critic_grad_norm"] = ginfo2["critic_grad_norm"]
                        metrics["epoch2_lstm_grad_norm"] = ginfo2["lstm_grad_norm"]
                        comb_losses = st1["losses"] + st2["losses"]
                        metrics["loss_mean"] = round(sum(comb_losses) / max(1, len(comb_losses)), 5) if comb_losses else 0.0
                    else:
                        metrics["nan_trips"] = int(metrics["nan_trips"]) + 1
                        metrics["non_finite_grad_events"] = int(metrics["non_finite_grad_events"]) + 1
                        metrics["failed_optimizer_steps"] = int(metrics["failed_optimizer_steps"]) + 1
                        opt_actor.zero_grad(set_to_none=True)
                        opt_critic.zero_grad(set_to_none=True)
                else:
                    opt_actor.zero_grad(set_to_none=True)
                    opt_critic.zero_grad(set_to_none=True)
    if not warmup:
        opt_actor.zero_grad(set_to_none=True)
    opt_critic.zero_grad(set_to_none=True)
    metrics["explained_variance"] = ev_mean
    metrics["explained_variance_per_ep_mean"] = ev_mean
    metrics["explained_variance_per_ep_min"] = round(min(explained), 4) if explained else None
    metrics["explained_variance_per_ep_max"] = round(max(explained), 4) if explained else None
    metrics["explained_variance_pooled"] = ev_pooled
    metrics["pooled_ret_var"] = round(var_all_ret, 6)
    metrics["pooled_val_err_var"] = round(var_all_err, 6)
    metrics["pooled_ret_var_near_zero"] = pooled_near_zero
    metrics["total_steps"] = total_steps
    metrics["total_chunks"] = total_chunks
    metrics["chunks_updated"] = int(metrics.get("chunks", 0))
    metrics["chunks_updated_pct"] = round(100.0 * int(metrics.get("chunks", 0)) / max(1, total_chunks), 1)
    return dict(metrics)


def smoke2(args) -> dict:
    """Deprecated smoke2 gate; refused in favor of smoke5 / phase2_run3."""
    raise RuntimeError(DEPRECATED_ENTRYPOINT_MSG.format(name="hog26.finetune_everlight smoke2"))

    from hog26.arena import EVO_CARDS_26

    device = args.device
    n_lanes = args.lanes
    print(f"[smoke2] device={device} lanes={n_lanes} warmup=2 full=3 "
          f"lr_actor=1.5e-5 lr_critic=5e-5 kl_limits=({args.gate_kl_limit},{args.cand_kl_limit})",
          flush=True)
    torch.manual_seed(20261212)
    model = load_model(device)
    model.train()
    anchor = load_model(device)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    probe = InProcessBridge(model, mode="argmax", device=device)
    decks = covered_decks(probe)
    probe.close()
    meta_names = [n for n in ("hog_mirror", "log_bait_rocket", "evo_mk_fc", "pekka_bridge",
                              "lava_loon", "mortar_bats", "beatdown") if n in decks]
    value_params = [p for n, p in model.named_parameters() if is_value_param(n)]
    actor_params = [p for n, p in model.named_parameters() if not is_value_param(n)]
    opt_critic = torch.optim.Adam(value_params, lr=5e-5)
    opt_full = torch.optim.Adam(
        [{"params": actor_params, "lr": 1.5e-5}, {"params": value_params, "lr": 5e-5}])

    agent_policy = BatchedPolicy(model, device=device, mode="sample", capture=True)
    v80_policy = BatchedPolicy(anchor, device=device, mode="argmax", gate_bias=1.5)
    snap_model = load_model(device)
    snap_policy = BatchedPolicy(snap_model, device=device, mode="argmax", gate_bias=1.5)
    snap_policy_path: str | None = None
    groups = {"v80": v80_policy, "snapshot": snap_policy}

    abort = None
    history: list[dict] = []
    t_begin = time.perf_counter()
    total_env_steps = 0

    def make_lane_env(deck_pair):
        evolved = tuple(c for c in EVO_CARDS_26 if c in deck_pair[0] and c in deck_pair[1])
        return make_env(deck=deck_pair, evolved=evolved,
                        command_delay_ticks=20, decision_ms=250)

    for upd in range(1, 6):
        warmup = upd <= 2
        t_upd = time.perf_counter()
        for p in actor_params:
            p.requires_grad_(not warmup)
        snap_path = latest_snapshot2()
        if snap_path is not None and str(snap_path) != snap_policy_path:
            sd = torch.load(snap_path, map_location=device, weights_only=False)["model_state_dict"]
            snap_model.load_state_dict(sd, strict=True)
            snap_model.eval()
            snap_policy_path = str(snap_path)

        lanes: list[dict] = []
        for li in range(n_lanes):
            if li < 5:
                opp_kind, policy_key = "v80", "v80"
                dname = meta_names[li % len(meta_names)]
            elif li < 8:
                opp_kind, policy_key, dname = "snapshot", "snapshot", "hog_mirror"
            else:
                opp_kind, policy_key, dname = "anti_spam", "v80", "anti_spam_push"
            deck = decks.get(dname, list(HOG_DECK_NAMES))
            seat = li % 2
            pair = [list(HOG_DECK_NAMES), list(deck)]
            if seat == 1:
                pair = pair[::-1]
            env = make_lane_env(pair)
            env.reset(seed=500000 + upd * 10000 + li * 977)
            op_seat = 1 - seat
            ab = InProcessBridge(model, mode="sample", capture=True, device=device)
            ob = InProcessBridge(anchor, mode="argmax", gate_bias=1.5, device=device)
            af = state_to_frame(env, env.battle_state, seat)
            of = state_to_frame(env, env.battle_state, op_seat)
            aobs = bridge_prepare_obs(ab, af, seat)
            oobs = bridge_prepare_obs(ob, of, op_seat)
            if aobs is None or oobs is None:
                raise RuntimeError("invalid initial sim frame")
            bridge_start(ab, af, seat, aobs)
            bridge_start(ob, of, op_seat, oobs)
            agent_policy.register(li, ab)
            groups[policy_key].register(li, ob)
            lanes.append({
                "env": env, "seat": seat, "ab": ab, "ob": ob, "policy_key": policy_key,
                "opp_kind": opp_kind, "dname": dname, "agent_name": ("blue", "red")[seat],
                "opp_name": ("blue", "red")[op_seat], "op_seat": op_seat,
                "rewards": [], "captures": [], "plays": Counter(),
                "prev_diff": tower_diff(env.battle_state, seat),
                "alive": True, "term": False, "trunc": False, "steps": 0,
            })

        while any(l["alive"] for l in lanes):
            agent_items, opp_items_by_group = [], {}
            for lane in lanes:
                if not lane["alive"]:
                    continue
                af = state_to_frame(lane["env"], lane["env"].battle_state, lane["seat"])
                of = state_to_frame(lane["env"], lane["env"].battle_state, lane["op_seat"])
                aobs = bridge_prepare_obs(lane["ab"], af, lane["seat"])
                oobs = bridge_prepare_obs(lane["ob"], of, lane["op_seat"])
                if aobs is not None:
                    agent_items.append((lane_i(lanes, lane), af, lane["seat"], aobs))
                if oobs is not None:
                    key = lane["policy_key"]
                    opp_items_by_group.setdefault(key, []).append(
                        (lane_i(lanes, lane), of, lane["op_seat"], oobs))
            ares = agent_policy.decide(agent_items)
            oresp = {k: groups[k].decide(v) for k, v in opp_items_by_group.items()}
            for li, lane in enumerate(lanes):
                if not lane["alive"]:
                    continue
                ap, cap = ares.get(li, (None, None))
                a_act = encode_play(lane["env"], ap, lane["seat"])
                if ap is not None:
                    lane["plays"][str(ap.card)] += 1
                    lane["ab"].sent(True, ap)
                op = oresp.get(lane["policy_key"], {}).get(li)
                if op is None:
                    o_act = 0
                else:
                    op_play, _ = op
                    o_act = encode_play(lane["env"], op_play, lane["op_seat"])
                    if op_play is not None:
                        lane["ob"].sent(True, op_play)
                _obs, _r, td, tr, _info = lane["env"].step(
                    {lane["agent_name"]: a_act, lane["opp_name"]: o_act})
                lane["steps"] += 1
                lane["term"] = bool(td[lane["agent_name"]])
                lane["trunc"] = bool(tr[lane["agent_name"]])
                diff = tower_diff(lane["env"].battle_state, lane["seat"])
                step_r = max(-0.1, min(0.1, (diff - lane["prev_diff"]) / 5000.0))
                lane["prev_diff"] = diff
                if cap is not None:
                    lane["captures"].append(cap)
                    lane["rewards"].append(step_r)
                elif lane["rewards"]:
                    lane["rewards"][-1] += step_r
                if lane["term"] or lane["trunc"] or lane["steps"] >= args.max_steps:
                    st = lane["env"].battle_state
                    cm = int(st.players[lane["seat"]].crowns)
                    co = int(st.players[lane["op_seat"]].crowns)
                    won = int(getattr(st, "winner", -1)) == lane["seat"]
                    terminal = (1.0 if won else -1.0) + tower_diff(st, lane["seat"]) / 20000.0 \
                        + 0.3 * (cm - co)
                    if lane["rewards"]:
                        lane["rewards"][-1] += terminal
                    lane["won"] = int(won)
                    lane["crowns"] = [cm, co]
                    lane["alive"] = False
                    total_env_steps += lane["steps"]

        episodes = [{
            "trajectory": l["captures"], "rewards": l["rewards"], "term": l["term"],
            "trunc": l["trunc"], "plays": dict(l["plays"]), "won": l.get("won", -1),
            "crowns": l.get("crowns", [0, 0]), "opp_kind": l["opp_kind"], "dname": l["dname"],
            "steps": l["steps"], "seat": l["seat"],
        } for l in lanes]
        rates = Counter()
        for ep in episodes:
            rates.update(ep["plays"])
            print(f"[smoke2] upd{upd} {ep['opp_kind']}/{ep['dname']} seat={ep['seat']} "
                  f"won={ep['won']} crowns={ep['crowns']} steps={ep['steps']} captures={len(ep['trajectory'])} "
                  f"FB={ep['plays'].get('Fireball',0)} Cannon={ep['plays'].get('Cannon',0)} "
                  f"Hog={ep['plays'].get('HogRider',0)}", flush=True)
        n_eps = max(1, len(episodes))
        rollout_s = time.perf_counter() - t_upd
        t_opt = time.perf_counter()
        met = ppo_update2(
            model, anchor, episodes, opt_critic if warmup else opt_full, device=device,
            warmup=warmup, epochs=1, chunk=args.chunk, kl_coef=args.kl_coef,
            gate_kl_limit=args.gate_kl_limit, cand_kl_limit=args.cand_kl_limit,
        )
        update_s = time.perf_counter() - t_opt
        met.update({
            "phase": "critic_warmup" if warmup else "full_ppo",
            "rollout_seconds": round(rollout_s, 1), "update_seconds": round(update_s, 1),
            "env_steps_per_s": round(total_env_steps / max(1, time.perf_counter() - t_begin), 1),
            "fb_per_game": round(rates.get("Fireball", 0) / n_eps, 2),
            "cannon_per_game": round(rates.get("Cannon", 0) / n_eps, 2),
            "hog_per_game": round(rates.get("HogRider", 0) / n_eps, 2),
            "rss_mb": round(rss_mb(), 0),
            "nan_trips": int(met.get("nan_trips", 0)),
        })
        if device == "mps" and torch.backends.mps.is_available():
            try:
                met["mps_mb"] = round(torch.mps.current_allocated_memory() / 1e6, 0)
            except Exception:
                pass
        SNAP2_DIR.mkdir(parents=True, exist_ok=True)
        tag = f"warmup_{upd:03d}" if warmup else f"full_{upd:03d}"
        torch.save({"model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "update": upd}, SNAP2_DIR / f"{tag}.pt")
        history.append({"update": upd, **met})
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"history": history}, indent=2) + "\n")
        print(f"[smoke2] upd{upd} {met['phase']} rollout={rollout_s:.0f}s update={update_s:.0f}s "
              f"gate_kl={met.get('gate_kl')} cand_kl={met.get('cand_kl')} "
              f"EV={met.get('explained_variance')} clip={met.get('clip_frac')} "
              f"FB={met['fb_per_game']} Cannon={met['cannon_per_game']} Hog={met['hog_per_game']} "
              f"RSS={met['rss_mb']}MB kl_stops={met.get('kl_early_stops',0)}", flush=True)
        if met.get("nan_trips", 0) > 0:
            abort = f"NaN at update {upd}"
            break
        # Per-minibatch KL early-stop is enforced inside ppo_update2; a high
        # stop fraction is reported as a health metric, not a run-killing
        # abort, so the ship-gate eval always gets its 5 updates.
    for l in lanes:
        agent_policy.unregister(lanes.index(l))
        groups[l["policy_key"]].unregister(lanes.index(l))
        l["env"].close(); l["ab"].close(); l["ob"].close()

    elapsed = time.perf_counter() - t_begin
    res = {"device": device, "lanes": n_lanes, "history": history, "abort": abort,
           "decks": sorted(decks), "elapsed_seconds": round(elapsed, 1),
           "total_env_steps": total_env_steps}
    if args.eval_games > 0 and not abort:
        model.eval()
        res["eval_10tick"] = eval_games(model, args.eval_games, 500, device)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"[smoke2] wrote {out}", flush=True)
    return res


def smoke3(args) -> dict:
    """Deprecated smoke3 gate; refused in favor of smoke5 / phase2_run3."""
    raise RuntimeError(DEPRECATED_ENTRYPOINT_MSG.format(name="hog26.finetune_everlight smoke3"))

    from hog26.arena import EVO_CARDS_26

    device = args.device
    n_lanes = args.lanes
    print(f"[smoke3] device={device} lanes={n_lanes} warmup=2 full=3 "
          f"lr_actor_max={args.lr_actor_max} lr_critic={args.lr_critic} "
          f"kl_limits=({args.gate_kl_limit},{args.cand_kl_limit}) kl_coef={args.kl_coef}", flush=True)
    torch.manual_seed(20261212)
    model = load_model(device)
    attach_detached_value(model)
    model.train()
    anchor = load_model(device)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)
    anchor_sd = {k: v.detach().cpu().clone() for k, v in anchor.state_dict().items()}

    probe = InProcessBridge(model, mode="argmax", device=device)
    decks = covered_decks(probe)
    probe.close()
    meta_names = [n for n in ("hog_mirror", "log_bait_rocket", "evo_mk_fc", "pekka_bridge",
                              "lava_loon", "mortar_bats", "beatdown") if n in decks]
    value_params = [p for n, p in model.named_parameters() if is_value_param(n)]
    actor_params = [p for n, p in model.named_parameters() if not is_value_param(n)]
    opt_critic = torch.optim.Adam(value_params, lr=args.lr_critic)
    opt_actor: torch.optim.Adam | None = None

    profile = {"frame_prepare": 0.0, "env_step": 0.0, "lane_misc": 0.0,
               "agent_decide": 0.0, "opp_decide": 0.0,
               "agent_tensorize": 0.0, "agent_forward": 0.0, "agent_decode": 0.0,
               "opp_tensorize": 0.0, "opp_forward": 0.0, "opp_decode": 0.0, "ticks": 0}
    agent_policy = BatchedPolicy(model, device=device, mode="sample", capture=True)
    agent_policy.profile = profile; agent_policy.profile_prefix = "agent"
    v80_policy = BatchedPolicy(anchor, device=device, mode="argmax", gate_bias=1.5)
    v80_policy.profile = profile; v80_policy.profile_prefix = "opp"
    snap_model = load_model(device)
    snap_policy = BatchedPolicy(snap_model, device=device, mode="argmax", gate_bias=1.5)
    snap_policy.profile = profile; snap_policy.profile_prefix = "opp"
    snap_policy_path: str | None = None
    groups = {"v80": v80_policy, "snapshot": snap_policy}

    abort = None
    history: list[dict] = []
    t_begin = time.perf_counter()
    total_env_steps = 0
    rollout_profiles: list[dict] = []

    def make_lane_env(deck_pair):
        evolved = tuple(c for c in EVO_CARDS_26 if c in deck_pair[0] and c in deck_pair[1])
        return make_env(deck=deck_pair, evolved=evolved,
                        command_delay_ticks=20, decision_ms=250)

    for upd in range(1, 6):
        warmup = upd <= 2
        if warmup:
            lr_actor_now = 0.0
            for p in actor_params:
                p.requires_grad_(False)
        else:
            for p in actor_params:
                p.requires_grad_(True)
            lr_actor_now = args.lr_actor_max * (upd - 2) / 3.0
            if opt_actor is None:
                opt_actor = torch.optim.Adam(actor_params, lr=lr_actor_now)
            for g in opt_actor.param_groups:
                g["lr"] = lr_actor_now
        t_upd = time.perf_counter()
        snap_path = latest_snapshot3()
        if snap_path is not None and str(snap_path) != snap_policy_path:
            sd = torch.load(snap_path, map_location=device, weights_only=False)["model_state_dict"]
            snap_model.load_state_dict(sd, strict=True)
            snap_model.eval()
            snap_policy_path = str(snap_path)

        for k in profile:
            profile[k] = 0.0 if isinstance(profile[k], float) else 0
        lanes: list[dict] = []
        for li in range(n_lanes):
            if li < 5:
                opp_kind, policy_key = "v80", "v80"
                dname = meta_names[li % len(meta_names)]
            elif li < 8:
                opp_kind, policy_key, dname = "snapshot", "snapshot", "hog_mirror"
            else:
                opp_kind, policy_key, dname = "anti_spam", "v80", "anti_spam_push"
            deck = decks.get(dname, list(HOG_DECK_NAMES))
            seat = li % 2
            pair = [list(HOG_DECK_NAMES), list(deck)]
            if seat == 1:
                pair = pair[::-1]
            env = make_lane_env(pair)
            env.reset(seed=500000 + upd * 10000 + li * 977)
            op_seat = 1 - seat
            ab = InProcessBridge(model, mode="sample", capture=True, device=device)
            ob = InProcessBridge(anchor, mode="argmax", gate_bias=1.5, device=device)
            af = state_to_frame(env, env.battle_state, seat)
            of = state_to_frame(env, env.battle_state, op_seat)
            aobs = bridge_prepare_obs(ab, af, seat)
            oobs = bridge_prepare_obs(ob, of, op_seat)
            if aobs is None or oobs is None:
                raise RuntimeError("invalid initial sim frame")
            bridge_start(ab, af, seat, aobs)
            bridge_start(ob, of, op_seat, oobs)
            agent_policy.register(li, ab)
            groups[policy_key].register(li, ob)
            lanes.append({
                "env": env, "seat": seat, "ab": ab, "ob": ob, "policy_key": policy_key,
                "opp_kind": opp_kind, "dname": dname, "agent_name": ("blue", "red")[seat],
                "opp_name": ("blue", "red")[op_seat], "op_seat": op_seat,
                "rewards": [], "captures": [], "plays": Counter(), "oplays": Counter(),
                "prev_diff": tower_diff(env.battle_state, seat),
                "alive": True, "term": False, "trunc": False, "steps": 0,
            })

        while any(l["alive"] for l in lanes):
            t0 = time.perf_counter()
            agent_items, opp_items_by_group = [], {}
            queued_agent: dict[int, object] = {}
            queued_opp: dict[int, object] = {}
            for li2, lane in enumerate(lanes):
                if not lane["alive"]:
                    continue
                af = state_to_frame(lane["env"], lane["env"].battle_state, lane["seat"])
                of = state_to_frame(lane["env"], lane["env"].battle_state, lane["op_seat"])
                aobs = bridge_prepare_obs(lane["ab"], af, lane["seat"])
                oobs = bridge_prepare_obs(lane["ob"], of, lane["op_seat"])
                # Drain queued second plays exactly like sequential _step.
                if lane["ab"]._queued:
                    queued_agent[li2] = lane["ab"]._pop_queued(af, lane["seat"])
                elif aobs is not None:
                    agent_items.append((li2, af, lane["seat"], aobs))
                if lane["ob"]._queued:
                    queued_opp[li2] = lane["ob"]._pop_queued(of, lane["op_seat"])
                elif oobs is not None:
                    key = lane["policy_key"]
                    opp_items_by_group.setdefault(key, []).append(
                        (li2, of, lane["op_seat"], oobs))
            profile["frame_prepare"] += time.perf_counter() - t0
            profile["ticks"] += 1
            t0 = time.perf_counter()
            ares = agent_policy.decide(agent_items)
            tor = time.perf_counter()
            oresp = {k: groups[k].decide(v) for k, v in opp_items_by_group.items()}
            profile["agent_decide"] += tor - t0
            profile["opp_decide"] += time.perf_counter() - tor
            for li2, lane in enumerate(lanes):
                if not lane["alive"]:
                    continue
                t0 = time.perf_counter()
                if li2 in queued_agent:
                    ap, cap = queued_agent[li2], None
                else:
                    ap, cap = ares.get(li2, (None, None))
                a_act = encode_play(lane["env"], ap, lane["seat"])
                if ap is not None:
                    lane["plays"][str(ap.card)] += 1
                    lane["ab"].sent(True, ap)
                if li2 in queued_opp:
                    op_play = queued_opp[li2]
                else:
                    op_entry = oresp.get(lane["policy_key"], {}).get(li2)
                    op_play = op_entry[0] if op_entry is not None else None
                o_act = encode_play(lane["env"], op_play, lane["op_seat"]) if op_play is not None else 0
                if op_play is not None:
                    lane["oplays"][str(op_play.card)] += 1
                    lane["ob"].sent(True, op_play)
                lane["_misc_t"] = time.perf_counter() - t0
                t1 = time.perf_counter()
                _obs, _r, td, trd, _info = lane["env"].step(
                    {lane["agent_name"]: a_act, lane["opp_name"]: o_act})
                profile["env_step"] += time.perf_counter() - t1
                profile["lane_misc"] += lane.get("_misc_t", 0.0)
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
                if lane["term"] or lane["trunc"] or lane["steps"] >= args.max_steps:
                    st = lane["env"].battle_state
                    cm = int(st.players[lane["seat"]].crowns)
                    co = int(st.players[lane["op_seat"]].crowns)
                    won = int(getattr(st, "winner", -1)) == lane["seat"]
                    terminal = (1.0 if won else -1.0) + tower_diff(st, lane["seat"]) / 20000.0 \
                        + 0.3 * (cm - co)
                    if lane["rewards"]:
                        lane["rewards"][-1] += terminal
                    lane["won"] = int(won)
                    lane["crowns"] = [cm, co]
                    lane["alive"] = False
                    total_env_steps += lane["steps"]

        episodes = [{
            "trajectory": l["captures"], "rewards": l["rewards"], "term": l["term"],
            "trunc": l["trunc"], "plays": dict(l["plays"]), "won": l.get("won", -1),
            "crowns": l.get("crowns", [0, 0]), "opp_kind": l["opp_kind"], "dname": l["dname"],
            "steps": l["steps"], "seat": l["seat"],
        } for l in lanes]
        rates = Counter()
        orates = Counter()
        for ep in episodes:
            rates.update(ep["plays"])
            print(f"[smoke3] upd{upd} {ep['opp_kind']}/{ep['dname']} seat={ep['seat']} "
                  f"won={ep['won']} crowns={ep['crowns']} steps={ep['steps']} captures={len(ep['trajectory'])} "
                  f"FB={ep['plays'].get('Fireball',0)} Cannon={ep['plays'].get('Cannon',0)} "
                  f"Hog={ep['plays'].get('HogRider',0)}", flush=True)
        for l in lanes:
            orates.update(l["oplays"])
        n_eps = max(1, len(episodes))
        rollout_s = time.perf_counter() - t_upd
        prof_snap = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in profile.items()}
        prof_snap["rollout_wall_s"] = round(rollout_s, 1)
        prof_snap["update"] = upd
        rollout_profiles.append(prof_snap)
        t_opt = time.perf_counter()
        anchor_cache = replay_anchor_logits(anchor, episodes, device)
        t_anchor = time.perf_counter() - t_opt
        assert opt_actor is not None or warmup
        met = ppo_update3(
            model, episodes, opt_actor if opt_actor is not None else opt_critic, opt_critic,
            anchor_cache, device=device, warmup=warmup, actor_params=actor_params,
            value_params=value_params, chunk=args.chunk, kl_coef=args.kl_coef,
            gate_kl_limit=args.gate_kl_limit, cand_kl_limit=args.cand_kl_limit)
        update_s = time.perf_counter() - t_opt
        # actor-param drift vs frozen v80 (must be 0.0 through warmup)
        drift = 0.0
        msd = model.state_dict()
        for n, p in model.named_parameters():
            if is_value_param(n):
                continue
            drift = max(drift, float((msd[n].detach().cpu().float() - anchor_sd[n].float()).abs().max()))
        met.update({
            "phase": "critic_warmup" if warmup else "full_ppo",
            "lr_actor": lr_actor_now, "lr_critic": args.lr_critic,
            "rollout_seconds": round(rollout_s, 1), "update_seconds": round(update_s, 1),
            "anchor_replay_seconds": round(t_anchor, 1),
            "total_seconds": round(rollout_s + update_s, 1),
            "projected_updates_per_8h": round(28800.0 / max(1.0, rollout_s + update_s), 1),
            "env_steps_per_s": round(total_env_steps / max(1, time.perf_counter() - t_begin), 1),
            "fb_per_game": round(rates.get("Fireball", 0) / n_eps, 2),
            "cannon_per_game": round(rates.get("Cannon", 0) / n_eps, 2),
            "hog_per_game": round(rates.get("HogRider", 0) / n_eps, 2),
            "opp_fb_per_game": round(orates.get("Fireball", 0) / n_eps, 2),
            "opp_cannon_per_game": round(orates.get("Cannon", 0) / n_eps, 2),
            "opp_hog_per_game": round(orates.get("HogRider", 0) / n_eps, 2),
            "actor_param_max_diff_vs_v80": drift,
            "rss_mb": round(rss_mb(), 0),
            "nan_trips": int(met.get("nan_trips", 0)),
            "rollout_profile": prof_snap,
        })
        if device == "mps" and torch.backends.mps.is_available():
            try:
                met["mps_mb"] = round(torch.mps.current_allocated_memory() / 1e6, 0)
            except Exception:
                pass
        SNAP3_DIR.mkdir(parents=True, exist_ok=True)
        tag = f"warmup_{upd:03d}" if warmup else f"full_{upd:03d}"
        torch.save({"model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "update": upd}, SNAP3_DIR / f"{tag}.pt")
        history.append({"update": upd, **met})
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"device": device, "lanes": n_lanes, "history": history,
             "rollout_profiles": rollout_profiles}, indent=2) + "\n")
        print(f"[smoke3] upd{upd} {met['phase']} rollout={rollout_s:.0f}s update={update_s:.0f}s "
              f"anchor={t_anchor:.0f}s gate_kl={met.get('gate_kl')} cand_kl={met.get('cand_kl')} "
              f"EV={met.get('explained_variance')} clip={met.get('clip_frac')} "
              f"chunks_upd={met.get('chunks_updated_pct')}% drift_vs_v80={drift:.2e} "
              f"FB={met['fb_per_game']} Cannon={met['cannon_per_game']} Hog={met['hog_per_game']} "
              f"RSS={met['rss_mb']}MB", flush=True)
        if met.get("nan_trips", 0) > 0:
            abort = f"NaN at update {upd}"
            break
    for li2, l in enumerate(lanes):
        agent_policy.unregister(li2)
        groups[l["policy_key"]].unregister(li2)
        l["env"].close(); l["ab"].close(); l["ob"].close()

    elapsed = time.perf_counter() - t_begin
    res = {"device": device, "lanes": n_lanes, "history": history, "abort": abort,
           "decks": sorted(decks), "elapsed_training_seconds": round(elapsed, 1),
           "total_env_steps": total_env_steps, "rollout_profiles": rollout_profiles}
    if args.eval_games > 0 and not abort:
        model.eval()
        w2_path = SNAP3_DIR / "warmup_002.pt"
        if w2_path.exists():
            w2_model = load_model(device, torch.load(
                w2_path, map_location=device, weights_only=False)["model_state_dict"])
            res["eval_warmup2_10tick"] = eval_games(w2_model, args.eval_games, 500, device, gate_bias=1.5)
            del w2_model
        res["eval_10tick"] = eval_games(model, args.eval_games, 500, device, gate_bias=1.5)
        res["eval_5tick"] = eval_games(model, args.eval_games, 250, device, gate_bias=0.0)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"[smoke3] wrote {out}", flush=True)
    return res


def _anchor_cache_from_captures(episodes) -> list[dict] | None:
    """Build the anchor cache from rollout-folded captures (smoke4)."""
    out: list[dict] = []
    for ep in episodes:
        traj = ep["trajectory"]
        if not traj or traj[0].get("anchor_gate") is None:
            return None
        if any(t.get("anchor_gate") is None for t in traj):
            return None
        entry = {
            "gate": torch.stack([t["anchor_gate"] for t in traj]),
            "cand": torch.stack([t["anchor_cand"] for t in traj]),
            "gate_mask": torch.stack([t["anchor_gate_mask"] for t in traj]),
            "cand_mask": torch.stack([t["anchor_cand_mask"] for t in traj]),
        }
        if traj[0].get("anchor_target_logp") is not None:
            entry["target_logp"] = torch.tensor(
                [float(t["anchor_target_logp"]) for t in traj], dtype=torch.float32)
            entry["continue_logp"] = torch.tensor(
                [float(t.get("anchor_continue_logp", 0.0)) for t in traj], dtype=torch.float32)
        out.append(entry)
    return out


# ---------------------------------------------------------------------------
# Smoke5 (PHASE2_FORENSIC_AUDIT fixes): locked-KL gradient, native gamma/lambda,
# zero entropy, raw mean-centered advantages, frozen trunk, gate+candidate+
# target+continue anchor. 6 updates: 2 critic warmups (10g) + 4 full (20g).


def _ensure_snap5_dir() -> Path:
    SNAP5_REAL_DIR.mkdir(parents=True, exist_ok=True)
    if not SNAP5_DIR.exists():
        SNAP5_DIR.symlink_to(SNAP5_REAL_DIR.name, target_is_directory=True)
    return SNAP5_DIR


def save_smoke5_checkpoint(path: Path, model, upd: int, template: dict,
                           opt_actor, opt_critic, kl_coef_used: float,
                           lr_actor_now: float, trunk_counts: dict) -> Path:
    """Full v80-format checkpoint in artifacts/phase2_snapshots5/upd_XXX.pt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(template)
    payload["model_state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload["checkpoint_id"] = f"phase2_smoke5_upd{upd:03d}"
    payload["update_step"] = int(upd)
    extra = dict(template.get("extra") or {})
    extra.update({"phase2_smoke5_update": int(upd), "kl_coef_used": float(kl_coef_used),
                  "lr_actor": float(lr_actor_now), "trunk_param_counts": trunk_counts,
                  "ent_coef": 0.0, "gamma": 0.9997, "gae_lambda": 0.98,
                  "normalize_adv": False})
    payload["extra"] = extra
    payload["optimizer_state_dict"] = opt_actor.state_dict() if opt_actor is not None else None
    payload["smoke5_opt_actor_state_dict"] = (
        opt_actor.state_dict() if opt_actor is not None else None)
    payload["smoke5_opt_critic_state_dict"] = (
        opt_critic.state_dict() if opt_critic is not None else None)
    payload["kl_coef_next"] = float(kl_coef_used)
    torch.save(payload, path)
    return path


def _chunk_kl_pg_terms(model, ep, cache, start, chunk, device, adv_full=None):
    """One TBPTT chunk: differentiable anchor KLs (gate/cand/target/continue)
    and optional PG loss vs rollout logp with full-episode advantages."""
    traj = ep["trajectory"]
    sl = slice(start, min(start + chunk, len(traj)))
    clen = len(traj[sl])
    obs = [t["batch"] for t in traj[sl]]
    acts = [t["actions"] for t in traj[sl]]
    ep_start = torch.tensor([[t["episode_start"]] for t in traj[sl]], dtype=torch.bool)
    concat = concatenate_padded_tensor_records(tuple(obs)).to(device)
    obs_d = tuple(concat.narrow_batch(i, 1) for i in range(clen))
    ev, g_logits, c_logits = _eval_chunk_dev_with_logits(
        model, obs_d, acts, ep_start, traj[start]["state_pre"], device)
    g_flat = g_logits.reshape(-1, 2)
    c_flat = c_logits.reshape(-1, c_logits.shape[-1])
    ag = cache["gate"][start:start + clen].to(device).float().reshape(-1, 2)
    ac_ = cache["cand"][start:start + clen].to(device).float().reshape(-1, c_flat.shape[-1])
    agm = cache["gate_mask"][start:start + clen].to(device).reshape(-1, 2)
    acm = cache["cand_mask"][start:start + clen].to(device).reshape(-1, c_flat.shape[-1])
    act_mask = torch.tensor([bool(t.get("act", False)) for t in traj[sl]], device=device)
    anc_g = analytic_kl(g_flat, ag, agm, model.ppo_gate_temperature).mean()
    a_ckl = analytic_kl(c_flat, ac_, acm, model.ppo_action_temperature)
    anc_c = (a_ckl * act_mask.float()).sum() / act_mask.float().sum().clamp_min(1.0) \
        if bool(act_mask.any()) else torch.zeros((), device=device)
    if cache.get("target_logp") is not None and len(cache["target_logp"]) and ev.components is not None:
        t_learner = ev.components.target_log_prob.reshape(clen, -1).sum(dim=-1)
        a_tkl = sampled_kl_k3(t_learner, cache["target_logp"][start:start + clen].to(device).float().reshape(-1))
        cont_learner = ev.components.continue_log_prob.reshape(clen)
        a_cont = binary_kl_from_selected_log_prob(
            cont_learner, cache["continue_logp"][start:start + clen].to(device).float().reshape(-1))
    else:
        a_tkl = torch.zeros(clen, device=device)
        a_cont = torch.zeros(clen, device=device)
    anc_t = (a_tkl * act_mask.float()).sum() / act_mask.float().sum().clamp_min(1.0) \
        if bool(act_mask.any()) else torch.zeros((), device=device)
    anc_cont = (a_cont * act_mask.float()).sum() / act_mask.float().sum().clamp_min(1.0) \
        if bool(act_mask.any()) else torch.zeros((), device=device)
    out = {"gkl": anc_g, "ckl": anc_c, "tkl": anc_t, "contkl": anc_cont,
           "kl_total": anc_g + anc_c + anc_t + anc_cont, "pg": None, "act_rows": int(act_mask.sum())}
    if adv_full is not None:
        old_logp = torch.tensor([t["logp"] for t in traj[sl]], dtype=torch.float32).to(device)
        adv_c = adv_full[sl].to(device)
        ratio = torch.exp(ev.log_prob.reshape(-1) - old_logp)
        surr = torch.min(ratio * adv_c, torch.clamp(ratio, 0.8, 1.2) * adv_c)
        out["pg"] = -surr.mean()
    return out


def _loss_grad_norm(loss, params, model) -> float:
    for p in model.parameters():
        p.grad = None
    loss.backward()
    tot = 0.0
    for p in params:
        if p.grad is not None:
            tot += float(p.grad.detach().float().pow(2).sum())
    for p in model.parameters():
        p.grad = None
    return tot ** 0.5


def _episode_adv_mean_centered(ep, gamma: float = 0.9997, lam: float = 0.98, *,
                               model=None, device: torch.device | str = "cpu"):
    gae_res = prepare_episode_gae(ep, model=model, device=device, gamma=gamma, lam=lam)
    if gae_res["adv"] is None:
        raise ValueError(f"Cannot compute advantages for episode with status={gae_res['status']}")
    adv = gae_res["adv"]
    return adv - adv.mean()


def episodes_from_lanes(lanes: list[dict]) -> list[dict]:
    """Convert _lockstep_games lane dicts into episode dicts for PPO update."""
    episodes = []
    for l in lanes:
        episodes.append({
            "trajectory": l["captures"],
            "rewards": l["rewards"],
            "transition_substeps": l.get("transition_substeps"),
            "elapsed_ms": l.get("transition_elapsed_ms"),
            "elapsed_ticks": l.get("transition_elapsed_ticks"),
            "term": l["term"],
            "trunc": l["trunc"],
            "interrupted": bool(l.get("interrupted", False)),
            "end_reason": l.get("end_reason"),
            "outcome": l.get("outcome"),
            "final_batch": l.get("final_batch"),
            "final_state": l.get("final_state"),
            "final_first": bool(l.get("final_first", False)),
            "bootstrap_value": l.get("bootstrap_value"),
            "trunk_dtype": l.get("trunk_dtype"),
            "plays": dict(l["plays"]),
            "won": l["won"],
            "crowns": l["crowns"],
            "opp_kind": l["opp_kind"],
            "dname": l["dname"],
            "steps": l["steps"],
            "max_steps": l.get("max_steps"),
            "seat": l["seat"],
            "decision_ms": int(l.get("decision_ms", 250)),
        })
    return episodes


def _lockstep_games(agent_model, *, agent_mode: str, agent_gate_bias: float, capture: bool,
                    opp_models: dict, specs: list[dict], device: str,
                    decision_ms: int, max_steps: int | None = None,
                    max_sim_seconds: float | None = None, anchor_model=None,
                    anchor_shared: bool = False, cache_encoded: bool = False,
                    profile: dict | None = None, trunk_dtype: str | None = None,
                    opp_bf16: bool = False, opp_gate_bias: dict[str, float] | None = None):
    """Lockstep batched games (smoke4 loop generalized). specs: dicts with
    policy_key (into opp_models), deck_pair [seat0_deck, seat1_deck], seat
    (agent seat), seed, plus arbitrary tags copied to the returned lanes.

    ``opp_gate_bias`` optionally maps each ``policy_key`` to its live argmax
    gate bias (default 1.5, the historical behavior)."""
    from royalegym import make_env

    from hog26.arena import EVO_CARDS_26

    agent_policy = BatchedPolicy(agent_model, device=device, mode=agent_mode,
                                 gate_bias=agent_gate_bias, capture=capture,
                                 anchor_model=anchor_model, anchor_shared=anchor_shared,
                                 cache_encoded=cache_encoded, trunk_dtype=trunk_dtype)
    if profile is not None:
        for _k in ("sim_step_s", "bridge_obs_s", "mps_fwd_s", "ppo_heads_s"):
            profile.setdefault(_k, 0.0)
    opp_bias = {k: float((opp_gate_bias or {}).get(k, 1.5)) for k in opp_models}
    groups = {k: BatchedPolicy(m, device=device, mode="argmax", gate_bias=opp_bias[k],
                                bf16_nograd=opp_bf16)
              for k, m in opp_models.items()}
    lanes: list[dict] = []
    for li, spec in enumerate(specs):
        pair = spec["deck_pair"]
        lane_dms = int(spec.get("decision_ms", decision_ms))
        if spec.get("max_steps") is not None:
            lane_max_steps = int(spec["max_steps"])
        elif max_sim_seconds is not None:
            lane_max_steps = max_steps_for_cadence(lane_dms, float(max_sim_seconds))
        elif max_steps is not None:
            lane_max_steps = int(max_steps)
        else:
            lane_max_steps = max_steps_for_cadence(lane_dms)
        evolved = tuple(c for c in EVO_CARDS_26 if c in pair[0] and c in pair[1])
        env = make_env(deck=pair, evolved=evolved,
                       command_delay_ticks=20,
                       decision_ms=lane_dms)
        env.reset(seed=int(spec["seed"]))
        seat = int(spec["seat"])
        op_seat = 1 - seat
        ab = InProcessBridge(agent_model, mode=agent_mode, capture=capture, device=device)
        ob = InProcessBridge(opp_models[spec["policy_key"]], mode="argmax",
                             gate_bias=opp_bias[spec["policy_key"]], device=device)
        af = state_to_frame(env, env.battle_state, seat)
        of = state_to_frame(env, env.battle_state, op_seat)
        _pt0 = time.perf_counter() if profile is not None else 0.0
        aobs = bridge_prepare_obs(ab, af, seat)
        oobs = bridge_prepare_obs(ob, of, op_seat)
        if profile is not None:
            profile["bridge_obs_s"] += time.perf_counter() - _pt0
        if aobs is None or oobs is None:
            env.close(); ab.close(); ob.close()
            raise RuntimeError("invalid initial sim frame")
        bridge_start(ab, af, seat, aobs)
        bridge_start(ob, of, op_seat, oobs)
        agent_policy.register(li, ab)
        groups[spec["policy_key"]].register(li, ob)
        lanes.append({**spec, "li": li, "env": env, "ab": ab, "ob": ob,
                      "decision_ms": lane_dms, "max_steps": lane_max_steps,
                      "trunk_dtype": trunk_dtype,
                      "agent_name": ("blue", "red")[seat],
                      "opp_name": ("blue", "red")[op_seat], "op_seat": op_seat,
                      "rewards": [], "captures": [],
                      "transition_substeps": [], "transition_elapsed_ticks": [],
                      "transition_elapsed_ms": [], "_cur_start_tick": None,
                      "plays": Counter(), "oplays": Counter(),
                      "prev_diff": tower_diff(env.battle_state, seat),
                      "alive": True, "term": False, "trunc": False, "interrupted": False,
                      "end_reason": None, "outcome": None,
                      "final_obs": None, "final_batch": None,
                      "final_state": None, "final_first": False, "bootstrap_value": None,
                      "steps": 0, "won": -1, "crowns": [0, 0]})
    try:
        while any(l["alive"] for l in lanes):
            agent_items, opp_items_by_group = [], {}
            for li2, lane in enumerate(lanes):
                if not lane["alive"]:
                    continue
                _pt0 = time.perf_counter() if profile is not None else 0.0
                af = state_to_frame(lane["env"], lane["env"].battle_state, lane["seat"])
                of = state_to_frame(lane["env"], lane["env"].battle_state, lane["op_seat"])
                aobs = bridge_prepare_obs(lane["ab"], af, lane["seat"])
                oobs = bridge_prepare_obs(lane["ob"], of, lane["op_seat"])
                if profile is not None:
                    profile["bridge_obs_s"] += time.perf_counter() - _pt0
                if lane["ab"]._queued:
                    lane["_queued_agent"] = lane["ab"]._pop_queued(af, lane["seat"])
                elif aobs is not None:
                    agent_items.append((li2, af, lane["seat"], aobs))
                if lane["ob"]._queued:
                    lane["_queued_opp"] = lane["ob"]._pop_queued(of, lane["op_seat"])
                elif oobs is not None:
                    opp_items_by_group.setdefault(lane["policy_key"], []).append(
                        (li2, of, lane["op_seat"], oobs))
            _pt0 = time.perf_counter() if profile is not None else 0.0
            ares = agent_policy.decide(agent_items) if agent_items else {}
            oresp = {k: groups[k].decide(v) for k, v in opp_items_by_group.items()}
            if profile is not None:
                profile["mps_fwd_s"] += time.perf_counter() - _pt0
            _jobs = []
            for li2, lane in enumerate(lanes):
                if not lane["alive"]:
                    continue
                tick_before = int(lane["env"].battle_state.tick)
                if "_queued_agent" in lane:
                    ap, cap = lane.pop("_queued_agent"), None
                else:
                    ap, cap = ares.get(li2, (None, None))
                a_act = encode_play(lane["env"], ap, lane["seat"])
                if ap is not None:
                    lane["plays"][str(ap.card)] += 1
                    lane["ab"].sent(True, ap)
                if "_queued_opp" in lane:
                    op_play = lane.pop("_queued_opp")
                else:
                    op_entry = oresp.get(lane["policy_key"], {}).get(li2)
                    op_play = op_entry[0] if op_entry is not None else None
                o_act = encode_play(lane["env"], op_play, lane["op_seat"]) if op_play is not None else 0
                if op_play is not None:
                    lane["oplays"][str(op_play.card)] += 1
                    lane["ob"].sent(True, op_play)
                _jobs.append((lane, a_act, o_act, cap, tick_before))
            # Serial lane stepping (benchmarked ThreadPoolExecutor variant was
            # not faster: sim_step_s is ~1% of rollout; see bench report).
            _pt0 = time.perf_counter() if profile is not None else 0.0
            _results = [lane["env"].step({lane["agent_name"]: a_act,
                                           lane["opp_name"]: o_act})
                        for (lane, a_act, o_act, _cap, _tb) in _jobs]
            if profile is not None:
                profile["sim_step_s"] += time.perf_counter() - _pt0
            for (lane, _a_act, _o_act, cap, tick_before), (_obs, _r, td, trd, _info) in zip(_jobs, _results):
                lane["steps"] += 1
                st_after = lane["env"].battle_state
                tick_after = int(st_after.tick)
                raw_dt_ticks = tick_after - tick_before
                dt_ticks = raw_dt_ticks if raw_dt_ticks > 0 else max(1, int(round(lane["decision_ms"] / SIM_TICK_MS)))
                dt_ms = float(raw_dt_ticks) * SIM_TICK_MS if raw_dt_ticks > 0 else float(lane["decision_ms"])
                env_term = bool(td[lane["agent_name"]])
                env_trunc = bool(trd[lane["agent_name"]])
                hit_step_limit = (not env_term) and (lane["steps"] >= lane["max_steps"])
                lane["term"] = env_term
                lane["trunc"] = (not env_term) and (env_trunc or hit_step_limit)
                diff = tower_diff(st_after, lane["seat"])
                step_r = max(-0.1, min(0.1, (diff - lane["prev_diff"]) / 5000.0))
                lane["prev_diff"] = diff
                if cap is not None:
                    lane["_cur_start_tick"] = tick_before
                    lane["captures"].append(cap)
                    lane["transition_substeps"].append([(0.0, float(step_r))])
                    lane["transition_elapsed_ticks"].append(int(dt_ticks))
                    lane["transition_elapsed_ms"].append(float(dt_ms))
                    lane["rewards"].append(float(step_r))
                elif lane["captures"]:
                    offset_ms = float(lane["transition_elapsed_ms"][-1])
                    lane["transition_substeps"][-1].append((offset_ms, float(step_r)))
                    lane["transition_elapsed_ticks"][-1] += int(dt_ticks)
                    lane["transition_elapsed_ms"][-1] += float(dt_ms)
                    lane["rewards"][-1] += (0.9997 ** (offset_ms / 250.0)) * float(step_r)
                if lane["term"]:
                    out_info = compute_terminal_outcome(st_after, lane["seat"])
                    terminal = float(out_info["terminal_reward"])
                    if lane["transition_substeps"]:
                        last_offset_ms, last_r = lane["transition_substeps"][-1][-1]
                        lane["transition_substeps"][-1][-1] = (last_offset_ms, last_r + terminal)
                        lane["rewards"][-1] += (0.9997 ** (last_offset_ms / 250.0)) * terminal
                    lane["won"] = int(out_info["won"])
                    lane["outcome"] = str(out_info["outcome"])
                    lane["crowns"] = list(out_info["crowns"])
                    lane["end_reason"] = "terminated"
                    lane["alive"] = False
                elif lane["trunc"]:
                    cm = int(st_after.players[lane["seat"]].crowns)
                    co = int(st_after.players[lane["op_seat"]].crowns)
                    # Time-limit truncation: never assign terminal win/loss outcome reward.
                    lane["won"] = -1
                    lane["outcome"] = "truncated"
                    lane["crowns"] = [cm, co]
                    lane["end_reason"] = "truncated"
                    if capture and lane["captures"]:
                        af_t = state_to_frame(lane["env"], st_after, lane["seat"])
                        aobs_t = bridge_prepare_obs(lane["ab"], af_t, lane["seat"])
                        if aobs_t is None or lane["ab"]._fl_state is None:
                            lane["trunc"] = False
                            lane["interrupted"] = True
                            lane["outcome"] = "interrupted"
                            lane["end_reason"] = "interrupted"
                        else:
                            obs_t = ObservationV1.from_mapping(aobs_t)
                            batch_t = lane["ab"]._tensorizer.tensorize(obs_t, validate=False).detach()
                            state_t = RecurrentPolicyStateV4(
                                hidden=lane["ab"]._fl_state.hidden.detach().cpu().clone(),
                                cell=lane["ab"]._fl_state.cell.detach().cpu().clone(),
                            )
                            first_t = bool(lane["ab"]._fl_first)
                            lane["final_obs"] = aobs_t
                            lane["final_batch"] = batch_t
                            lane["final_state"] = state_t
                            lane["final_first"] = first_t
                            lane["bootstrap_value"] = agent_policy.evaluate_value(
                                batch_t, state_t, episode_start=first_t
                            )
                    lane["alive"] = False
    except BaseException:
        for lane in lanes:
            if lane["alive"]:
                lane["alive"] = False
                lane["term"] = False
                lane["trunc"] = False
                lane["interrupted"] = True
                lane["outcome"] = "interrupted"
                lane["end_reason"] = "interrupted"
        raise
    finally:
        for li2, lane in enumerate(lanes):
            try:
                agent_policy.unregister(li2)
                groups[lane["policy_key"]].unregister(li2)
                lane["env"].close(); lane["ab"].close(); lane["ob"].close()
            except Exception:
                pass
    return lanes


def smoke5_preflight(model, anchor, device: str, actor_params, *, noise_std: float,
                     eps: float = 0.02, chunk: int = 128) -> dict:
    """Automated KL proof on a captured 2-lane batch, run on a SEPARATE copy
    so the training model is never perturbed. At exact v80 the KL and its
    gradient are both ~0 (vacuous), so the test policy is the real drifted
    overnight checkpoint (upd_020, the forensic setup; naturally balanced
    per-head drift) when present, else the training model with per-tensor
    std-scaled head noise. Asserts ||grad KL||/||grad PG|| >= 0.3 at
    kl_coef=1 (heads only), then 3 normalized KL-only steps (displacement
    norm eps each, heads only) must cut gKL/cKL/tKL by >= 50%."""
    t0 = time.perf_counter()
    # Faithful frozen-trunk setup: trunk == v80 trunk, heads perturbed off the
    # anchor (v80 itself has KL==0, gradient vacuous). Per-tensor std-scaled
    # noise keeps per-head drift balanced; retries scale up until every head
    # KL is measurable. Exact backup is restored afterwards.
    test_model = model
    test_actor = actor_params
    backup = None
    source = "noise_perturbation"
    specs = []
    for li, seat in enumerate((0, 1)):
        pair = [list(HOG_DECK_NAMES)] * 2
        specs.append({"policy_key": "v80", "deck_pair": pair, "seat": seat,
                      "seed": 555101 + li, "opp_kind": "v80", "dname": "hog_mirror"})
    lanes = _lockstep_games(test_model, agent_mode="sample", agent_gate_bias=1.5,
                            capture=True, opp_models={"v80": anchor}, specs=specs,
                            device=device, decision_ms=250,
                            max_steps=None, max_sim_seconds=DEFAULT_MAX_SIM_SECONDS)
    episodes = episodes_from_lanes(lanes)
    cache = replay_anchor_cache5(anchor, episodes, device, chunk)
    # chunk with the most ACT rows
    best = None
    for epi, ep in enumerate(episodes):
        traj = ep["trajectory"]
        for start in range(0, len(traj), chunk):
            n_act = sum(1 for t in traj[start:start + chunk] if t.get("act"))
            if best is None or n_act > best[0]:
                best = (n_act, epi, start)
    _n_act, epi, start = best
    ep = episodes[epi]
    adv_full = _episode_adv_mean_centered(ep, model=test_model, device=device)
    backup = {k: v.detach().cpu().clone() for k, v in test_model.state_dict().items()}
    named_actor = [(n, p) for n, p in test_model.named_parameters()
                   if is_head_param(n) and not is_value_param(n)]
    test_actor = [p for _n, p in named_actor]
    gen = torch.Generator(device="cpu")
    gen.manual_seed(1234)
    scales = {(n): (float(p.detach().float().std()) if p.numel() > 1 else 0.01)
              for n, p in named_actor}
    rels = [float(noise_std), 2.0 * float(noise_std), 4.0 * float(noise_std)]
    for _try, rel in enumerate(rels):
        with torch.no_grad():
            for n, p in named_actor:
                scale = scales[n]
                if not math.isfinite(scale) or scale <= 0:
                    scale = 0.01
                # the 576-way location head is far more noise-sensitive: keep
                # its drift in the same band as gate/candidate
                factor = 0.1 if n.startswith("location_") else 1.0
                p.add_(torch.randn(p.shape, generator=gen).to(p.device) * scale * rel * factor)
        test_model.train()
        probe_terms = _chunk_kl_pg_terms(test_model, ep, cache[epi], start, chunk, device, None)
        g_v = float(probe_terms["gkl"].detach()); c_v = float(probe_terms["ckl"].detach())
        t_v = float(probe_terms["tkl"].detach())
        if min(g_v, c_v, t_v) >= 0.03 and g_v <= 1.0 and c_v <= 1.0 and t_v <= 2.0:
            noise_std = rel
            break
        if _try < len(rels) - 1:
            test_model.load_state_dict(
                {k: v.to(next(test_model.parameters()).device) for k, v in backup.items()},
                strict=True)
            gen.manual_seed(1234 + _try + 1)
        else:
            noise_std = rel  # keep the largest perturbation and test it as-is
    test_model.train()
    terms0 = _chunk_kl_pg_terms(test_model, ep, cache[epi], start, chunk, device, adv_full)
    gn_pg = _loss_grad_norm(terms0["pg"], test_actor, test_model)
    terms0b = _chunk_kl_pg_terms(test_model, ep, cache[epi], start, chunk, device, adv_full)
    gn_kl = _loss_grad_norm(terms0b["kl_total"], test_actor, test_model)
    ratio = gn_kl / max(gn_pg, 1e-12)
    init = {"gkl": float(terms0["gkl"].detach()), "ckl": float(terms0["ckl"].detach()),
            "tkl": float(terms0["tkl"].detach()), "contkl": float(terms0["contkl"].detach())}
    # 3 KL-only normalized-gradient steps (param displacement norm eps each,
    # heads only) on the total KL loss — the forensic directional test.
    traj_steps = []
    for _s in range(3):
        terms = _chunk_kl_pg_terms(test_model, ep, cache[epi], start, chunk, device, None)
        for p in test_model.parameters():
            p.grad = None
        terms["kl_total"].backward()
        gn = math.sqrt(sum(float(p.grad.detach().float().pow(2).sum())
                           for p in test_actor if p.grad is not None))
        with torch.no_grad():
            for p in test_actor:
                if p.grad is not None:
                    p.add_(p.grad * (-float(eps) / max(gn, 1e-12)))
        for p in test_model.parameters():
            p.grad = None
        after = _chunk_kl_pg_terms(test_model, ep, cache[epi], start, chunk, device, None)
        traj_steps.append({"gkl": float(after["gkl"].detach()), "ckl": float(after["ckl"].detach()),
                           "tkl": float(after["tkl"].detach()),
                           "contkl": float(after["contkl"].detach())})
    final = traj_steps[-1]
    if backup is not None:
        test_model.load_state_dict(
            {k: v.to(next(test_model.parameters()).device) for k, v in backup.items()}, strict=True)
    test_model.train()
    for p in test_model.parameters():
        p.grad = None
    reductions = {}
    for k in ("gkl", "ckl", "tkl"):
        reductions[k] = (1.0 - final[k] / init[k]) if init[k] > 1e-9 else 0.0
    passed = bool(ratio >= 0.3 and all(reductions[k] >= 0.5 for k in ("gkl", "ckl", "tkl")))
    return {
        "passed": passed, "source": source,
        "grad_ratio_kl1_over_pg": round(ratio, 4),
        "gn_pg": round(gn_pg, 6), "gn_kl_coef1": round(gn_kl, 6),
        "kl_initial": {k: round(v, 6) for k, v in init.items()},
        "kl_after_3_steps": {k: round(v, 6) for k, v in final.items()},
        "kl_steps": [{k: round(v, 6) for k, v in s.items()} for s in traj_steps],
        "reductions": {k: round(v, 4) for k, v in reductions.items()},
        "episode": epi, "chunk_start": start, "act_rows": _n_act,
        "noise_std": float(noise_std), "eps_per_step": float(eps),
        "capture_and_test_seconds": round(time.perf_counter() - t0, 1),
    }


def _batched_eval5(candidate, opp_model, n_games: int, decision_ms: int, device: str,
                   opp_decks: list[list[str]] | None = None, seed0: int = 777000) -> dict:
    specs = []
    for g in range(n_games):
        seat = g % 2
        opp_deck = list(opp_decks[g % len(opp_decks)]) if opp_decks else list(HOG_DECK_NAMES)
        pair = [list(HOG_DECK_NAMES), opp_deck]
        if seat == 1:
            pair = pair[::-1]
        specs.append({"policy_key": "v80", "deck_pair": pair, "seat": seat,
                      "seed": seed0 + g * 131, "opp_kind": "v80", "dname": "eval"})
    t0 = time.perf_counter()
    lanes = _lockstep_games(candidate, agent_mode="argmax", agent_gate_bias=1.5,
                            capture=False, opp_models={"v80": opp_model}, specs=specs,
                            device=device, decision_ms=decision_ms, max_steps=2000)
    wins = sum(1 for l in lanes if l["won"] == 1)
    losses = sum(1 for l in lanes if l["won"] == 0)
    draws = sum(1 for l in lanes if l["won"] not in (0, 1))
    plays: Counter = Counter()
    oplays: Counter = Counter()
    crown_diff = 0
    for l in lanes:
        plays.update(l["plays"])
        oplays.update(l["oplays"])
        crown_diff += l["crowns"][0] - l["crowns"][1]
        print(f"[smoke5-eval] g{l['li']} seat={l['seat']} won={l['won']} "
              f"crowns={l['crowns']} steps={l['steps']}", flush=True)
    n = max(1, n_games)
    return {
        "games": n_games, "decision_ms": decision_ms, "wins": wins, "losses": losses,
        "draws": draws, "win_rate": round(wins / n, 3), "crown_diff": round(crown_diff / n, 2),
        "per_card_per_game": {c: round(plays.get(c, 0) / n, 2) for c in
                              ("Fireball", "Cannon", "HogRider", "Log", "Musketeer",
                               "Skeletons", "IceSpirits", "IceGolem")},
        "opp_per_card_per_game": {c: round(oplays.get(c, 0) / n, 2) for c in
                                  ("Fireball", "Cannon", "HogRider", "Log", "Musketeer",
                                   "Skeletons", "IceSpirits", "IceGolem")},
        "cards_per_game": round(sum(plays.values()) / n, 2),
        "agent_gate_bias": 1.5, "agent_mode": "argmax",
        "seconds": round(time.perf_counter() - t0, 1),
        "plays_total": dict(plays),
    }


def _write_smoke5_report(*, preflight, history, ship_eval, anti_eval, playlive_check,
                         abort, elapsed_s, trunk_counts, verdict, checks) -> Path:
    total_nans = sum(int(h.get("nan_trips", 0)) for h in history)
    peak_rss = max([float(h.get("rss_mb", 0)) for h in history], default=0.0)
    full_secs = [float(h.get("total_seconds", 0)) for h in history if h.get("phase") == "full_ppo"]
    proj = round(28800.0 / (sum(full_secs) / len(full_secs)), 1) if full_secs else 0.0
    lines = [
        "# PHASE 2 SMOKE5 REPORT — forensic-fix validation gate (STOP for GO/NO-GO)",
        "",
        f"Abort: `{abort}` | updates done: {len(history)} | elapsed: {elapsed_s:.0f}s | "
        f"total NaNs: {total_nans} | peak RSS: {peak_rss:.0f} MB | "
        f"projected updates in 8h (full-update mean): {proj}",
        "",
        "Fixes applied: analytic_kl detach removed; gate+candidate analytic KL plus "
        "target k3 + continue binary KL anchored (native ppo_anchor estimators); "
        "ent_coef=0.0; gamma=0.9997/lambda=0.98; raw mean-centered advantages (no "
        "std division); shared trunk frozen (heads only trainable).",
        f"Trunk census: {trunk_counts}",
        "",
        "## Pre-flight KL proof (before rollout 1)",
        "",
        f"- passed: {preflight.get('passed')} | ||grad KL(coef=1)||/||grad PG|| = "
        f"{preflight.get('grad_ratio_kl1_over_pg')} (assert >= 0.3) | "
        f"gn_pg={preflight.get('gn_pg')} gn_kl={preflight.get('gn_kl_coef1')}",
        f"- KL initial (perturbed heads, noise_std={preflight.get('noise_std')}): {preflight.get('kl_initial')}",
        f"- KL after 3 normalized KL-only steps (eps={preflight.get('eps_per_step')}): "
        f"{preflight.get('kl_after_3_steps')} | reductions: {preflight.get('reductions')} (assert >= 0.5 each)",
        f"- chunk: ep{preflight.get('episode')} start={preflight.get('chunk_start')} "
        f"act_rows={preflight.get('act_rows')} | capture+test {preflight.get('capture_and_test_seconds')}s",
        "",
        "## Per-update table",
        "",
        "| upd | phase | anchor_gkl | anchor_ckl | anchor_tkl | kl_grad_ratio | EV | FB/g | Cannon/g | Hog/g | sec/upd | peak RSS MB | NaNs |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for h in history:
        lines.append(
            f"| {h.get('update')} | {h.get('phase')} | {h.get('anchor_gate_kl')} | "
            f"{h.get('anchor_cand_kl')} | {h.get('anchor_target_kl')} | "
            f"{h.get('kl_grad_ratio')} | {h.get('explained_variance')} | {h.get('fb_per_game')} | "
            f"{h.get('cannon_per_game')} | {h.get('hog_per_game')} | {h.get('total_seconds')} | "
            f"{h.get('rss_mb')} | {h.get('nan_trips')} |")
    lines += ["", "## Ship-gate eval on upd_006.pt", ""]
    lines.append(f"- 20g vs frozen v80 @10-tick bias1.5: {_fmt_eval(ship_eval)}")
    lines.append(f"- 10g anti-deck ladder @10-tick bias1.5: {_fmt_eval(anti_eval)}")
    if playlive_check:
        lines.append(f"- play_live --check: rc={playlive_check.get('returncode')} "
                     f"card_mix={playlive_check.get('card_mix')} tail={playlive_check.get('tail')!r}")
    lines += ["", "## Overnight GO criteria", ""]
    for k, v in checks.items():
        lines.append(f"- {'PASS' if v else 'FAIL'}: {k}")
    lines += ["", f"## Verdict: **{verdict}**", "",
              "STOPPED after smoke5 as instructed — no overnight run launched.", ""]
    SMOKE5_REPORT.write_text("\n".join(lines))
    return SMOKE5_REPORT


def smoke5(args) -> dict:
    """Smoke5 validation gate: preflight KL proof + 2 critic warmups (10g) +
    4 full head-only PPO updates (20g), ship-gate evals, GO/NO-GO report."""
    device = args.device
    kl_coef = float(args.kl_coef)
    print(f"[smoke5] device={device} kl_coef={kl_coef} chunk={args.chunk} "
          f"lr_actor_max={args.lr_actor_max} lr_critic={args.lr_critic} "
          f"ent=0 gamma=0.9997 lam=0.98 normalize_adv=False trunk=frozen", flush=True)
    torch.manual_seed(20261212)
    t_begin = time.perf_counter()
    model = load_model(device)
    attach_detached_value(model)
    model.train()
    anchor = load_model(device)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)
    anchor_sd = {k: v.detach().cpu().clone() for k, v in anchor.state_dict().items()}
    trunk_counts = freeze_trunk(model)
    # warmup toggles actor grads; frozen trunk params are not in actor_params
    # and keep requires_grad=False from freeze_trunk.
    actor_params = [p for n, p in model.named_parameters()
                    if is_head_param(n) and not is_value_param(n)]
    value_params = [p for n, p in model.named_parameters() if is_value_param(n)]
    print(f"[smoke5] param census: {trunk_counts}", flush=True)

    probe = InProcessBridge(model, mode="argmax", device=device)
    decks = covered_decks(probe, strict=True)
    probe.close()
    meta_names = list(META_DECKS.keys())
    counter_names = list(COUNTER_DECK_NAMES)
    template = torch.load(V80_CKPT, map_location="cpu", weights_only=False)
    snap_dir = _ensure_snap5_dir()

    opt_critic = torch.optim.Adam(value_params, lr=args.lr_critic)
    opt_actor: torch.optim.Adam | None = None

    preflight = smoke5_preflight(model, anchor, device, actor_params,
                                   noise_std=float(args.preflight_noise_std),
                                   eps=float(args.preflight_eps),
                                   chunk=max(int(args.chunk), 256))
    print(f"[smoke5] PREFLIGHT passed={preflight['passed']} "
          f"ratio={preflight['grad_ratio_kl1_over_pg']} init={preflight['kl_initial']} "
          f"after3={preflight['kl_after_3_steps']} reductions={preflight['reductions']}",
          flush=True)
    # exact restore verification: every actor head must equal v80 again
    restore_drift = 0.0
    msd = model.state_dict()
    for n, p in model.named_parameters():
        if is_head_param(n) and not is_value_param(n):
            restore_drift = max(restore_drift,
                                float((msd[n].detach().cpu().float() - anchor_sd[n].float()).abs().max()))
    preflight["restore_actor_drift_vs_v80"] = restore_drift
    if not preflight["passed"] or restore_drift != 0.0:
        preflight["passed"] = False
        checks = {"preflight KL ratio>=0.3 + 3-step reductions>=50% + exact restore": False}
        report = _write_smoke5_report(
            preflight=preflight, history=[], ship_eval=None, anti_eval=None,
            playlive_check=None, abort="preflight_failed",
            elapsed_s=time.perf_counter() - t_begin, trunk_counts=trunk_counts,
            verdict="NO-GO", checks=checks)
        res = {"preflight": preflight, "history": [], "abort": "preflight_failed",
               "trunk_counts": trunk_counts, "report": str(report)}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
        print(f"[smoke5] PREFLIGHT FAILED — wrote {report}", flush=True)
        return res

    snap_model = load_model(device)
    snap_model.eval()
    history: list[dict] = []
    abort = None
    for upd in range(1, 7):
        warmup = upd <= 2
        if warmup:
            lr_actor_now = 0.0
            for p in actor_params:
                p.requires_grad_(False)
        else:
            for p in actor_params:
                p.requires_grad_(True)
            lr_actor_now = float(args.lr_actor_max) * min(1.0, 0.5 * (upd - 2))
            if opt_actor is None:
                opt_actor = torch.optim.Adam(actor_params, lr=lr_actor_now)
            for g in opt_actor.param_groups:
                g["lr"] = lr_actor_now
        # self-play snapshot opponent: latest smoke5 snapshot (actor=v80 until upd3)
        snap_files = sorted(snap_dir.glob("upd_*.pt"))
        if snap_files:
            sd = torch.load(snap_files[-1], map_location=device, weights_only=False)["model_state_dict"]
            snap_model.load_state_dict(sd, strict=True)
            snap_model.eval()
        if warmup:
            mix = [(5, "v80", "meta"), (3, "snapshot", "hog_mirror"), (2, "v80", "counter")]
        else:
            mix = [(10, "v80", "meta"), (6, "snapshot", "hog_mirror"), (4, "v80", "counter")]
        specs: list[dict] = []
        idx = 0
        for count, policy_key, kind in mix:
            for _i in range(count):
                seat = idx % 2
                if kind == "meta":
                    dname = meta_names[((upd - 1) * 3 + idx) % len(meta_names)]
                    opp_deck = decks[dname]
                elif kind == "counter":
                    dname = counter_names[((upd - 1) * 3 + idx) % len(counter_names)]
                    opp_deck = decks[dname]
                else:
                    dname = "hog_mirror"
                    opp_deck = decks["hog_mirror"]
                pair = [list(HOG_DECK_NAMES), list(opp_deck)]
                if seat == 1:
                    pair = pair[::-1]
                specs.append({"policy_key": policy_key, "deck_pair": pair, "seat": seat,
                              "seed": 600000 + upd * 10000 + idx * 977,
                              "opp_kind": policy_key if kind != "counter" else "counter",
                              "dname": dname})
                idx += 1
        t_upd = time.perf_counter()
        _max_steps = int(args.max_steps) if int(getattr(args, "max_steps", 0) or 0) > 0 else None
        _max_sim_s = float(getattr(args, "max_sim_seconds", DEFAULT_MAX_SIM_SECONDS))
        lanes = _lockstep_games(model, agent_mode="sample", agent_gate_bias=1.5,
                                capture=True,
                                opp_models={"v80": anchor, "snapshot": snap_model},
                                specs=specs, device=device, decision_ms=250,
                                max_steps=_max_steps, max_sim_seconds=_max_sim_s)
        rollout_s = time.perf_counter() - t_upd
        episodes = episodes_from_lanes(lanes)
        rates: Counter = Counter()
        orates: Counter = Counter()
        for l in lanes:
            rates.update(l["plays"])
            orates.update(l["oplays"])
            print(f"[smoke5] upd{upd} {l['opp_kind']}/{l['dname']} seat={l['seat']} "
                  f"won={l['won']} crowns={l['crowns']} steps={l['steps']} "
                  f"end={l.get('end_reason')} captures={len(l['captures'])} FB={l['plays'].get('Fireball',0)} "
                  f"Cannon={l['plays'].get('Cannon',0)} Hog={l['plays'].get('HogRider',0)}",
                  flush=True)
        n_eps = max(1, len(episodes))
        t_opt = time.perf_counter()
        anchor_cache = replay_anchor_cache5(anchor, episodes, device, args.chunk)
        anchor_s = time.perf_counter() - t_opt
        met = ppo_update4(
            model, episodes, opt_actor if opt_actor is not None else opt_critic, opt_critic,
            anchor_cache, device=device, warmup=warmup, actor_params=actor_params,
            value_params=value_params, chunk=args.chunk, kl_coef=kl_coef,
            ent_coef=0.0, gamma=0.9997, lam=0.98, normalize_adv=False, max_epochs=2)
        update_s = time.perf_counter() - t_opt
        # per-update KL/PG gradient ratio at the used kl_coef (diagnostic on
        # episode 0's first chunk, post-step params; grads cleared after)
        kl_ratio = None
        if not warmup:
            try:
                adv0 = _episode_adv_mean_centered(episodes[0], model=model, device=device)
                # separate forwards: one backward frees the shared graph
                terms_pg = _chunk_kl_pg_terms(model, episodes[0], anchor_cache[0], 0,
                                              args.chunk, device, adv0)
                gn_pg = _loss_grad_norm(terms_pg["pg"], actor_params, model)
                terms_kl = _chunk_kl_pg_terms(model, episodes[0], anchor_cache[0], 0,
                                              args.chunk, device, adv0)
                gn_kl = _loss_grad_norm(terms_kl["kl_total"], actor_params, model)
                kl_ratio = round(float(kl_coef) * gn_kl / max(gn_pg, 1e-12), 4)
            except Exception as exc:
                kl_ratio = None
                print(f"[smoke5] kl_grad_ratio diagnostic failed: {exc!r}", flush=True)
        msd = model.state_dict()
        actor_drift = 0.0
        for n, p in model.named_parameters():
            if is_head_param(n) and not is_value_param(n):
                actor_drift = max(actor_drift, float(
                    (msd[n].detach().cpu().float() - anchor_sd[n].float()).abs().max()))
        t_drift = trunk_drift_vs(model, anchor_sd)
        met.update({
            "phase": "critic_warmup" if warmup else "full_ppo",
            "kl_coef_used": kl_coef, "lr_actor": lr_actor_now,
            "lr_critic": float(args.lr_critic),
            "kl_grad_ratio": kl_ratio,
            "rollout_seconds": round(rollout_s, 1),
            "anchor_replay_seconds": round(anchor_s, 1),
            "update_seconds": round(update_s, 1),
            "total_seconds": round(rollout_s + update_s, 1),
            "projected_updates_per_8h": round(
                28800.0 / max(1.0, rollout_s + update_s), 1),
            "games": n_eps,
            "fb_per_game": round(rates.get("Fireball", 0) / n_eps, 2),
            "cannon_per_game": round(rates.get("Cannon", 0) / n_eps, 2),
            "hog_per_game": round(rates.get("HogRider", 0) / n_eps, 2),
            "opp_fb_per_game": round(orates.get("Fireball", 0) / n_eps, 2),
            "opp_cannon_per_game": round(orates.get("Cannon", 0) / n_eps, 2),
            "opp_hog_per_game": round(orates.get("HogRider", 0) / n_eps, 2),
            "actor_param_max_diff_vs_v80": actor_drift,
            "trunk_param_max_diff_vs_v80": t_drift,
            "rss_mb": round(rss_mb(), 0),
            "nan_trips": int(met.get("nan_trips", 0)),
        })
        if device == "mps" and torch.backends.mps.is_available():
            try:
                met["mps_mb"] = round(torch.mps.current_allocated_memory() / 1e6, 0)
            except Exception:
                pass
        ckpt_path = snap_dir / f"upd_{upd:03d}.pt"
        save_smoke5_checkpoint(ckpt_path, model, upd, template, opt_actor, opt_critic,
                               kl_coef, lr_actor_now, trunk_counts)
        history.append({"update": upd, **met})
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"device": device, "preflight": preflight, "history": history,
             "trunk_counts": trunk_counts, "decks": sorted(decks)}, indent=2) + "\n")
        print(f"[smoke5] upd{upd} {met['phase']} rollout={rollout_s:.0f}s update={update_s:.0f}s "
              f"anchor_g={met.get('anchor_gate_kl')} anchor_c={met.get('anchor_cand_kl')} "
              f"anchor_t={met.get('anchor_target_kl')} kl_ratio={kl_ratio} "
              f"EV={met.get('explained_variance')} epochs={met.get('epochs_taken')} "
              f"actor_drift={actor_drift:.2e} trunk_drift={t_drift:.2e} "
              f"FB={met['fb_per_game']} Cannon={met['cannon_per_game']} Hog={met['hog_per_game']} "
              f"RSS={met['rss_mb']}MB", flush=True)
        if met.get("anchor_abort"):
            abort = f"anchor safety abort at update {upd}"
            break
        if met.get("nan_trips", 0) > 0:
            abort = f"NaN at update {upd}"
            break
        if t_drift != 0.0:
            abort = f"trunk drift nonzero at update {upd}: {t_drift}"
            break

    elapsed = time.perf_counter() - t_begin
    ship_eval = anti_eval = None
    playlive_check = None
    upd6 = snap_dir / "upd_006.pt"
    if abort is None and upd6.exists() and len(history) == 6:
        cand = load_model(device, torch.load(upd6, map_location=device,
                                             weights_only=False)["model_state_dict"])
        cand.eval()
        ship_eval = _batched_eval5(cand, anchor, 20, 500, device)
        ladder_names = ("log_bait_rocket", "evo_mk_fc", "pekka_bridge", "lava_loon", "mortar_bats", "beatdown")
        ladder = [decks[n] for n in ladder_names]
        anti_eval = _batched_eval5(cand, anchor, 10, 500, device, opp_decks=ladder,
                                   seed0=888000)
        del cand
        try:
            cp = subprocess.run(
                [sys.executable, "-m", "hog26.play_live", "--bot",
                 "firstlight:artifacts/phase2_snapshots5/upd_006.pt",
                 "--fl-gate-bias", "1.5", "--check"],
                cwd=ROOT, capture_output=True, text=True, timeout=600)
            out_text = cp.stdout + cp.stderr
            card_mix = {}
            for card in ("Fireball", "Cannon", "HogRider", "Log", "Musketeer",
                         "Skeletons", "IceSpirits", "IceGolem"):
                card_mix[card] = out_text.count(card)
            playlive_check = {"returncode": cp.returncode, "card_mix": card_mix,
                              "tail": out_text.strip().splitlines()[-5:]}
        except Exception as exc:
            playlive_check = {"returncode": -1, "card_mix": {}, "tail": [repr(exc)]}
        print(f"[smoke5] play_live --check: {playlive_check}", flush=True)

    total_nans = sum(int(h.get("nan_trips", 0)) for h in history)
    full_hist = [h for h in history if h.get("phase") == "full_ppo"]
    pc = (ship_eval or {}).get("per_card_per_game") or {}
    # non-degenerate mix: spam share from the live check if parsed, else eval rates
    mix_ok = False
    if playlive_check and playlive_check.get("returncode") == 0:
        cm = playlive_check.get("card_mix") or {}
        tot = sum(cm.values())
        if tot >= 3:
            spam = cm.get("IceSpirits", 0) + cm.get("Skeletons", 0)
            mix_ok = spam <= 0.5 * tot
        elif ship_eval:
            cards = float(ship_eval.get("cards_per_game", 0) or 0)
            spam_g = float(pc.get("IceSpirits", 0)) + float(pc.get("Skeletons", 0))
            mix_ok = cards > 0 and spam_g <= 0.5 * cards and float(pc.get("HogRider", 0)) >= 5.5
    checks = {
        "preflight KL ratio>=0.3 + 3-step g/c/t reductions>=50%": bool(preflight.get("passed")),
        "anchor g/c/t all <0.025 on full updates": bool(full_hist) and all(
            float(h.get("anchor_gate_kl", 9)) < 0.025
            and float(h.get("anchor_cand_kl", 9)) < 0.025
            and float(h.get("anchor_target_kl", 9)) < 0.025 for h in full_hist),
        "real movement >0.001 (upd6 g/c/t)": bool(full_hist) and all(
            float(full_hist[-1].get(k, 0)) > 0.001
            for k in ("anchor_gate_kl", "anchor_cand_kl", "anchor_target_kl")),
        "zero abort + 0 NaNs": abort is None and total_nans == 0,
        "trunk drift 0.0 every update": all(float(h.get("trunk_param_max_diff_vs_v80", 1)) == 0.0
                                            for h in history) and len(history) == 6,
        "ship >=50% (10+/20) vs frozen v80 @10-tick": bool(ship_eval)
            and float(ship_eval.get("win_rate", 0)) >= 0.5,
        "anti-deck >=40% (4+/10)": bool(anti_eval) and float(anti_eval.get("win_rate", 0)) >= 0.4,
        "eval cards FB>=2.2 Cannon>=4.0 Hog>=5.5": bool(ship_eval)
            and float(pc.get("Fireball", 0)) >= 2.2 and float(pc.get("Cannon", 0)) >= 4.0
            and float(pc.get("HogRider", 0)) >= 5.5,
        "play_live --check rc=0 + non-degenerate card mix": bool(mix_ok),
    }
    verdict = "GO" if all(checks.values()) else "NO-GO"
    report = _write_smoke5_report(
        preflight=preflight, history=history, ship_eval=ship_eval, anti_eval=anti_eval,
        playlive_check=playlive_check, abort=abort, elapsed_s=elapsed,
        trunk_counts=trunk_counts, verdict=verdict, checks=checks)
    res = {"device": device, "preflight": preflight, "history": history, "abort": abort,
           "decks": sorted(decks), "elapsed_training_seconds": round(elapsed, 1),
           "trunk_counts": trunk_counts, "ship_eval_20g_10tick": ship_eval,
           "anti_eval_10g_10tick": anti_eval, "playlive_check": playlive_check,
           "checks": checks, "verdict": verdict, "report": str(report)}
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    print(f"[smoke5] verdict={verdict} wrote {report} and {args.out}", flush=True)
    return res


def smoke4(args) -> dict:
    """Deprecated smoke4/overnight entrypoint; refused in favor of smoke5 / phase2_run3."""
    name = "hog26.finetune_everlight overnight" if getattr(args, "overnight", False) else "hog26.finetune_everlight smoke4"
    raise RuntimeError(DEPRECATED_ENTRYPOINT_MSG.format(name=name))

    from hog26.arena import EVO_CARDS_26

    device = args.device
    n_lanes = args.lanes
    overnight = bool(getattr(args, "overnight", False))
    total_updates = int(getattr(args, "total_updates", 7)) if overnight else 7
    kl_coef_now = 0.35 if overnight else float(args.kl_coef)
    bf16_opp = bool(getattr(args, "bf16_opp", False))
    bf16_anchor = bool(getattr(args, "bf16_anchor", False))
    print(f"[smoke4] device={device} lanes={n_lanes} warmup=2 full=5 chunk={args.chunk} "
          f"overnight={overnight} total_updates={total_updates} kl_coef_start={kl_coef_now} "
          f"lr_actor_max={args.lr_actor_max} lr_critic={args.lr_critic} kl_coef={args.kl_coef} "
          f"anchor_abort=({args.anchor_gate_abort},{args.anchor_cand_abort}) "
          f"step_limits=({args.step_gate_limit},{args.step_cand_limit},{args.step_hard_limit}) "
          f"bf16_opp={bf16_opp} bf16_anchor={bf16_anchor}", flush=True)
    torch.manual_seed(20261212)
    model = load_model(device)
    attach_detached_value(model)
    model.train()
    anchor = load_model(device)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)
    anchor_sd = {k: v.detach().cpu().clone() for k, v in anchor.state_dict().items()}

    probe = InProcessBridge(model, mode="argmax", device=device)
    decks = covered_decks(probe)
    probe.close()
    meta_names = [n for n in ("hog_mirror", "log_bait_rocket", "evo_mk_fc", "pekka_bridge",
                               "lava_loon", "mortar_bats", "beatdown") if n in decks]
    value_params = [p for n, p in model.named_parameters() if is_value_param(n)]
    actor_params = [p for n, p in model.named_parameters() if not is_value_param(n)]
    opt_critic = torch.optim.Adam(value_params, lr=args.lr_critic)
    opt_actor: torch.optim.Adam | None = None

    profile = {"frame_prepare": 0.0, "env_step": 0.0, "lane_misc": 0.0,
               "agent_decide": 0.0, "opp_decide": 0.0,
               "agent_tensorize": 0.0, "agent_forward": 0.0, "agent_decode": 0.0,
               "agent_anchor_forward": 0.0,
               "opp_tensorize": 0.0, "opp_forward": 0.0, "opp_decode": 0.0, "ticks": 0}
    agent_policy = BatchedPolicy(model, device=device, mode="sample", capture=True,
                                  anchor_model=anchor, anchor_bf16=bf16_anchor)
    agent_policy.profile = profile; agent_policy.profile_prefix = "agent"
    v80_policy = BatchedPolicy(anchor, device=device, mode="argmax", gate_bias=1.5,
                                bf16_nograd=bf16_opp)
    v80_policy.profile = profile; v80_policy.profile_prefix = "opp"
    snap_model = load_model(device)
    snap_policy = BatchedPolicy(snap_model, device=device, mode="argmax", gate_bias=1.5,
                                 bf16_nograd=bf16_opp)
    snap_policy.profile = profile; snap_policy.profile_prefix = "opp"
    snap_policy_path: str | None = None
    groups = {"v80": v80_policy, "snapshot": snap_policy}

    # Overnight-only: frozen specialist2 group (fallback to v80 on load
    # failure), v80 checkpoint template, guardrail state. Fresh start from
    # v80: smoke4 full_007.pt has no optimizer state (model+update only).
    spec2_model = None
    spec2_loaded = False
    v80_template = None
    bad_streak = 0
    mid_evals: list[dict] = []
    best_score = -1.0
    best_info: dict | None = None
    if overnight:
        v80_template = torch.load(V80_CKPT, map_location="cpu", weights_only=False)
        try:
            spec2_model = load_policy_v4(SPEC2_CKPT, device=device).model
            spec2_model.eval()
            for p in spec2_model.parameters():
                p.requires_grad_(False)
            spec2_policy = BatchedPolicy(spec2_model, device=device, mode="argmax",
                                         gate_bias=1.5, bf16_nograd=bf16_opp)
            spec2_policy.profile = profile; spec2_policy.profile_prefix = "opp"
            groups["specialist2"] = spec2_policy
            spec2_loaded = True
            print(f"[overnight] specialist2 loaded from {SPEC2_CKPT}", flush=True)
        except Exception as exc:
            spec2_model = None
            print(f"[overnight] specialist2 load FAILED ({exc!r}); frozen lanes use v80 only",
                  flush=True)

    abort = None
    history: list[dict] = []
    t_begin = time.perf_counter()
    total_env_steps = 0
    rollout_profiles: list[dict] = []

    def make_lane_env(deck_pair):
        evolved = tuple(c for c in EVO_CARDS_26 if c in deck_pair[0] and c in deck_pair[1])
        return make_env(deck=deck_pair, evolved=evolved,
                        command_delay_ticks=20, decision_ms=250)

    for upd in range(1, total_updates + 1):
        warmup = upd <= 2
        if warmup:
            lr_actor_now = 0.0
            for p in actor_params:
                p.requires_grad_(False)
        else:
            for p in actor_params:
                p.requires_grad_(True)
            if overnight:
                lr_actor_now = actor_lr_at(upd, total_updates, args.lr_actor_max)
            else:
                lr_actor_now = min(args.lr_actor_max, args.lr_actor_max * (upd - 2) / 3.0)
            if opt_actor is None:
                opt_actor = torch.optim.Adam(actor_params, lr=lr_actor_now)
            for g in opt_actor.param_groups:
                g["lr"] = lr_actor_now
        t_upd = time.perf_counter()
        snap_path = latest_overnight_snapshot(history) if overnight else latest_snapshot4()
        if snap_path is not None and str(snap_path) != snap_policy_path:
            sd = torch.load(snap_path, map_location=device, weights_only=False)["model_state_dict"]
            snap_model.load_state_dict(sd, strict=True)
            snap_model.eval()
            snap_policy_path = str(snap_path)

        for k in profile:
            profile[k] = 0.0 if isinstance(profile[k], float) else 0
        agent_policy._anchor_states = {}
        lanes: list[dict] = []
        for li in range(n_lanes):
            if li < 5:
                if overnight and spec2_loaded and li % 2 == 1:
                    opp_kind, policy_key = "specialist2", "specialist2"
                else:
                    opp_kind, policy_key = "v80", "v80"
                # Overnight: rotate by update so every covered meta deck
                # (incl. beatdown) appears; PEKKA is not catalog-covered.
                dname = (meta_names[((upd - 1) * 5 + li) % len(meta_names)]
                         if overnight else meta_names[li % len(meta_names)])
            elif li < 8:
                opp_kind, policy_key, dname = "snapshot", "snapshot", "hog_mirror"
            else:
                opp_kind, policy_key, dname = "anti_spam", "v80", "anti_spam_push"
            deck = decks.get(dname, list(HOG_DECK_NAMES))
            seat = li % 2
            pair = [list(HOG_DECK_NAMES), list(deck)]
            if seat == 1:
                pair = pair[::-1]
            env = make_lane_env(pair)
            env.reset(seed=500000 + upd * 10000 + li * 977)
            op_seat = 1 - seat
            ab = InProcessBridge(model, mode="sample", capture=True, device=device)
            ob_model = ({"v80": anchor, "snapshot": snap_model,
                         "specialist2": spec2_model}.get(policy_key, anchor)
                        if overnight else anchor)
            ob = InProcessBridge(ob_model, mode="argmax", gate_bias=1.5, device=device)
            af = state_to_frame(env, env.battle_state, seat)
            of = state_to_frame(env, env.battle_state, op_seat)
            aobs = bridge_prepare_obs(ab, af, seat)
            oobs = bridge_prepare_obs(ob, of, op_seat)
            if aobs is None or oobs is None:
                raise RuntimeError("invalid initial sim frame")
            bridge_start(ab, af, seat, aobs)
            bridge_start(ob, of, op_seat, oobs)
            agent_policy.register(li, ab)
            groups[policy_key].register(li, ob)
            lanes.append({
                "env": env, "seat": seat, "ab": ab, "ob": ob, "policy_key": policy_key,
                "opp_kind": opp_kind, "dname": dname, "agent_name": ("blue", "red")[seat],
                "opp_name": ("blue", "red")[op_seat], "op_seat": op_seat,
                "rewards": [], "captures": [], "plays": Counter(), "oplays": Counter(),
                "prev_diff": tower_diff(env.battle_state, seat),
                "alive": True, "term": False, "trunc": False, "steps": 0,
            })

        while any(l["alive"] for l in lanes):
            t0 = time.perf_counter()
            agent_items, opp_items_by_group = [], {}
            queued_agent: dict[int, object] = {}
            queued_opp: dict[int, object] = {}
            for li2, lane in enumerate(lanes):
                if not lane["alive"]:
                    continue
                af = state_to_frame(lane["env"], lane["env"].battle_state, lane["seat"])
                of = state_to_frame(lane["env"], lane["env"].battle_state, lane["op_seat"])
                aobs = bridge_prepare_obs(lane["ab"], af, lane["seat"])
                oobs = bridge_prepare_obs(lane["ob"], of, lane["op_seat"])
                if lane["ab"]._queued:
                    queued_agent[li2] = lane["ab"]._pop_queued(af, lane["seat"])
                elif aobs is not None:
                    agent_items.append((li2, af, lane["seat"], aobs))
                if lane["ob"]._queued:
                    queued_opp[li2] = lane["ob"]._pop_queued(of, lane["op_seat"])
                elif oobs is not None:
                    key = lane["policy_key"]
                    opp_items_by_group.setdefault(key, []).append(
                        (li2, of, lane["op_seat"], oobs))
            profile["frame_prepare"] += time.perf_counter() - t0
            profile["ticks"] += 1
            t0 = time.perf_counter()
            ares = agent_policy.decide(agent_items)
            tor = time.perf_counter()
            oresp = {k: groups[k].decide(v) for k, v in opp_items_by_group.items()}
            profile["agent_decide"] += tor - t0
            profile["opp_decide"] += time.perf_counter() - tor
            for li2, lane in enumerate(lanes):
                if not lane["alive"]:
                    continue
                t0 = time.perf_counter()
                if li2 in queued_agent:
                    ap, cap = queued_agent[li2], None
                else:
                    ap, cap = ares.get(li2, (None, None))
                a_act = encode_play(lane["env"], ap, lane["seat"])
                if ap is not None:
                    lane["plays"][str(ap.card)] += 1
                    lane["ab"].sent(True, ap)
                if li2 in queued_opp:
                    op_play = queued_opp[li2]
                else:
                    op_entry = oresp.get(lane["policy_key"], {}).get(li2)
                    op_play = op_entry[0] if op_entry is not None else None
                o_act = encode_play(lane["env"], op_play, lane["op_seat"]) if op_play is not None else 0
                if op_play is not None:
                    lane["oplays"][str(op_play.card)] += 1
                    lane["ob"].sent(True, op_play)
                lane["_misc_t"] = time.perf_counter() - t0
                t1 = time.perf_counter()
                _obs, _r, td, trd, _info = lane["env"].step(
                    {lane["agent_name"]: a_act, lane["opp_name"]: o_act})
                profile["env_step"] += time.perf_counter() - t1
                profile["lane_misc"] += lane.get("_misc_t", 0.0)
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
                if lane["term"] or lane["trunc"] or lane["steps"] >= args.max_steps:
                    st = lane["env"].battle_state
                    cm = int(st.players[lane["seat"]].crowns)
                    co = int(st.players[lane["op_seat"]].crowns)
                    won = int(getattr(st, "winner", -1)) == lane["seat"]
                    terminal = (1.0 if won else -1.0) + tower_diff(st, lane["seat"]) / 20000.0 \
                        + 0.3 * (cm - co)
                    if lane["rewards"]:
                        lane["rewards"][-1] += terminal
                    lane["won"] = int(won)
                    lane["crowns"] = [cm, co]
                    lane["alive"] = False
                    total_env_steps += lane["steps"]

        episodes = [{
            "trajectory": l["captures"], "rewards": l["rewards"], "term": l["term"],
            "trunc": l["trunc"], "plays": dict(l["plays"]), "won": l.get("won", -1),
            "crowns": l.get("crowns", [0, 0]), "opp_kind": l["opp_kind"], "dname": l["dname"],
            "steps": l["steps"], "seat": l["seat"],
        } for l in lanes]
        rates = Counter()
        orates = Counter()
        for ep in episodes:
            rates.update(ep["plays"])
            print(f"[smoke4] upd{upd} {ep['opp_kind']}/{ep['dname']} seat={ep['seat']} "
                  f"won={ep['won']} crowns={ep['crowns']} steps={ep['steps']} captures={len(ep['trajectory'])} "
                  f"FB={ep['plays'].get('Fireball',0)} Cannon={ep['plays'].get('Cannon',0)} "
                  f"Hog={ep['plays'].get('HogRider',0)}", flush=True)
        for l in lanes:
            orates.update(l["oplays"])
        n_eps = max(1, len(episodes))
        if overnight:
            # Free this update's envs/bridges now (85 updates must not leak
            # lanes). Captures are detached tensors, unaffected by close.
            for li2, l in enumerate(lanes):
                try:
                    agent_policy.unregister(li2)
                    groups[l["policy_key"]].unregister(li2)
                    l["env"].close(); l["ab"].close(); l["ob"].close()
                except Exception:
                    pass
            lanes = []
        rollout_s = time.perf_counter() - t_upd
        prof_snap = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in profile.items()}
        prof_snap["rollout_wall_s"] = round(rollout_s, 1)
        prof_snap["update"] = upd
        rollout_profiles.append(prof_snap)
        t_opt = time.perf_counter()
        anchor_cache = _anchor_cache_from_captures(episodes)
        anchor_source = "folded_rollout"
        if anchor_cache is None:
            anchor_cache = replay_anchor_logits(anchor, episodes, device)
            anchor_source = "replay_fallback"
        anchor_capture_s = time.perf_counter() - t_opt
        verify_diff = None
        if upd == 1 and getattr(args, "verify_anchor_first", False):
            replay_cache = replay_anchor_logits(anchor, episodes, device)
            md = 0.0
            for c1, c2 in zip(anchor_cache, replay_cache):
                for kk in ("gate", "cand"):
                    if c1[kk].shape == c2[kk].shape and c1[kk].numel():
                        md = max(md, float((c1[kk].float() - c2[kk].float()).abs().max()))
                for kk in ("gate_mask", "cand_mask"):
                    if c1[kk].shape == c2[kk].shape and c1[kk].numel():
                        md = max(md, float((c1[kk] != c2[kk]).float().mean()))
            verify_diff = round(md, 6)
            print(f"[smoke4] upd1 anchor capture-vs-replay maxdiff={verify_diff}", flush=True)
        assert opt_actor is not None or warmup
        kl_used = kl_coef_now if overnight else float(args.kl_coef)
        met = ppo_update4(
            model, episodes, opt_actor if opt_actor is not None else opt_critic, opt_critic,
            anchor_cache, device=device, warmup=warmup, actor_params=actor_params,
            value_params=value_params, chunk=args.chunk, kl_coef=kl_used,
            anchor_gate_abort=args.anchor_gate_abort, anchor_cand_abort=args.anchor_cand_abort,
            max_epochs=args.max_epochs, step_gate_limit=args.step_gate_limit,
            step_cand_limit=args.step_cand_limit, step_hard_limit=args.step_hard_limit)
        if overnight and not warmup:
            kl_coef_now = adapt_kl_coef(
                kl_used, float(met.get("anchor_gate_kl", 0.0) or 0.0),
                float(met.get("anchor_cand_kl", 0.0) or 0.0))
        update_s = time.perf_counter() - t_opt
        drift = 0.0
        msd = model.state_dict()
        for n, p in model.named_parameters():
            if is_value_param(n):
                continue
            drift = max(drift, float((msd[n].detach().cpu().float() - anchor_sd[n].float()).abs().max()))
        met.update({
            "phase": "critic_warmup" if warmup else "full_ppo",
            "kl_coef_used": kl_used, "kl_coef_next": kl_coef_now if overnight else kl_used,
            "lr_actor": lr_actor_now, "lr_critic": args.lr_critic,
            "rollout_seconds": round(rollout_s, 1), "update_seconds": round(update_s, 1),
            "anchor_replay_seconds": 0.0, "anchor_capture_seconds": round(anchor_capture_s, 1),
            "anchor_source": anchor_source,
            "anchor_verify_maxdiff_upd1": verify_diff,
            "total_seconds": round(rollout_s + update_s, 1),
            "projected_updates_per_8h": round(28800.0 / max(1.0, rollout_s + update_s), 1),
            "env_steps_per_s": round(total_env_steps / max(1, time.perf_counter() - t_begin), 1),
            "fb_per_game": round(rates.get("Fireball", 0) / n_eps, 2),
            "cannon_per_game": round(rates.get("Cannon", 0) / n_eps, 2),
            "hog_per_game": round(rates.get("HogRider", 0) / n_eps, 2),
            "opp_fb_per_game": round(orates.get("Fireball", 0) / n_eps, 2),
            "opp_cannon_per_game": round(orates.get("Cannon", 0) / n_eps, 2),
            "opp_hog_per_game": round(orates.get("HogRider", 0) / n_eps, 2),
            "actor_param_max_diff_vs_v80": drift,
            "rss_mb": round(rss_mb(), 0),
            "nan_trips": int(met.get("nan_trips", 0)),
            "rollout_profile": prof_snap,
        })
        if device == "mps" and torch.backends.mps.is_available():
            try:
                met["mps_mb"] = round(torch.mps.current_allocated_memory() / 1e6, 0)
            except Exception:
                pass
        if overnight:
            if upd % 10 == 0 or upd == total_updates:
                save_overnight_checkpoint(
                    OVERNIGHT_DIR / f"upd_{upd:03d}.pt", model, upd, v80_template,
                    opt_actor, opt_critic, kl_coef_now, lr_actor_now)
                print(f"[overnight] saved upd_{upd:03d}.pt (kl_next={kl_coef_now:.3f})", flush=True)
        else:
            SNAP4_DIR.mkdir(parents=True, exist_ok=True)
            tag = f"warmup_{upd:03d}" if warmup else f"full_{upd:03d}"
            torch.save({"model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "update": upd}, SNAP4_DIR / f"{tag}.pt")
        history.append({"update": upd, **met})
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"device": device, "lanes": n_lanes, "history": history,
             "rollout_profiles": rollout_profiles}, indent=2) + "\n")
        print(f"[smoke4] upd{upd} {met['phase']} rollout={rollout_s:.0f}s update={update_s:.0f}s "
              f"anchor_g={met.get('anchor_gate_kl')} anchor_c={met.get('anchor_cand_kl')} "
              f"step_g={met.get('step_gate_kl')} step_c={met.get('step_cand_kl')} "
              f"epochs={met.get('epochs_taken')} rollback={met.get('step_kl_rollback')} "
              f"EV={met.get('explained_variance')} drift={drift:.2e} "
              f"FB={met['fb_per_game']} Cannon={met['cannon_per_game']} Hog={met['hog_per_game']} "
              f"RSS={met['rss_mb']}MB", flush=True)
        if verify_diff is not None and verify_diff > 0.05:
            abort = f"anchor capture mismatch upd1 maxdiff={verify_diff}"
            break
        if met.get("anchor_abort"):
            abort = f"anchor safety abort at update {upd}"
            break
        if met.get("nan_trips", 0) > 0:
            abort = f"NaN at update {upd}"
            break
        if overnight:
            # Card-health abort only after 2 consecutive bad updates.
            fb = float(met.get("fb_per_game", 0.0)); cn = float(met.get("cannon_per_game", 0.0))
            hg = float(met.get("hog_per_game", 0.0))
            if _card_rates_healthy(fb, cn, hg):
                bad_streak = 0
            else:
                bad_streak += 1
            print(f"[overnight] upd{upd} health_streak_bad={bad_streak} "
                  f"FB={fb:.2f} Cannon={cn:.2f} Hog={hg:.2f} kl_next={kl_coef_now:.3f}", flush=True)
            if bad_streak >= 2:
                abort = (f"card-health abort at update {upd} (2 consecutive): "
                         f"FB={fb:.2f} Cannon={cn:.2f} Hog={hg:.2f}")
                print(f"[overnight] ABORT {abort}", flush=True)
                break
            if upd % 20 == 0 and upd < total_updates:
                model.eval()
                try:
                    ev = eval_games(model, 20, 500, device, gate_bias=1.5)
                finally:
                    model.train()
                healthy = _eval_card_healthy(ev)
                rec = {"update": upd, "healthy": healthy, **ev}
                mid_evals.append(rec)
                print(f"[overnight] mid-eval upd{upd}: {_fmt_eval(ev)} healthy={healthy}",
                      flush=True)
                ckpt = OVERNIGHT_DIR / f"upd_{upd:03d}.pt"
                if healthy and ckpt.exists() and float(ev.get("win_rate", 0)) > best_score:
                    shutil.copyfile(ckpt, OVERNIGHT_DIR / "best_10t.pt")
                    best_score = float(ev.get("win_rate", 0))
                    best_info = {"update": upd, "win_rate": best_score, "healthy": healthy}
                    print(f"[overnight] best_10t.pt <- upd{upd} (win_rate={best_score})", flush=True)
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                Path(args.out).write_text(json.dumps(
                    {"device": device, "lanes": n_lanes, "history": history,
                     "mid_evals": mid_evals, "best": best_info,
                     "kl_coef_next": kl_coef_now, "abort": abort}, indent=2) + "\n")
    for li2, l in enumerate(lanes):
        agent_policy.unregister(li2)
        groups[l["policy_key"]].unregister(li2)
        l["env"].close(); l["ab"].close(); l["ob"].close()

    elapsed = time.perf_counter() - t_begin
    res = {"device": device, "lanes": n_lanes, "history": history, "abort": abort,
           "decks": sorted(decks), "elapsed_training_seconds": round(elapsed, 1),
           "total_env_steps": total_env_steps, "rollout_profiles": rollout_profiles,
           "bf16_opp": bf16_opp, "bf16_anchor": bf16_anchor, "chunk": args.chunk,
           "kl_coef": args.kl_coef, "lr_actor_max": args.lr_actor_max}
    if args.eval_games > 0 and not abort and not overnight:
        model.eval()
        res["eval_10tick_argmax_b15"] = eval_games(
            model, args.eval_games, 500, device, gate_bias=1.5, agent_mode="argmax")
        res["eval_5tick_sample_b0"] = eval_games(
            model, args.eval_games, 250, device, gate_bias=0.0, agent_mode="sample")
    final_evals: dict = {}
    playlive_check: dict | None = None
    if overnight:
        best_path = OVERNIGHT_DIR / "best_10t.pt"
        upd_files = sorted(OVERNIGHT_DIR.glob("upd_*.pt")) if OVERNIGHT_DIR.exists() else []
        chosen = best_path if best_path.exists() else (upd_files[-1] if upd_files else None)
        if chosen is not None:
            print(f"[overnight] final evals on {chosen} (best={best_info})", flush=True)
            cand = load_model(device, torch.load(
                chosen, map_location=device, weights_only=False)["model_state_dict"])
            cand.eval()
            final_evals["best_10tick40"] = eval_games(
                cand, 40, 500, device, gate_bias=1.5, agent_mode="argmax")
            final_evals["best_5tick20_sampled"] = eval_games(
                cand, 20, 250, device, gate_bias=0.0, agent_mode="sample")
            ladder = [decks[n] for n in ("log_bait_rocket", "evo_mk_fc", "lava_loon",
                                          "mortar_bats", "beatdown") if n in decks]
            final_evals["best_antideck20"] = eval_games(
                cand, 20, 500, device, gate_bias=1.5, agent_mode="argmax", opp_decks=ladder)
            del cand
            final_ckpt = OVERNIGHT_DIR / f"upd_{total_updates:03d}.pt"
            if best_path.exists() and final_ckpt.exists() and chosen != final_ckpt:
                fmodel = load_model(device, torch.load(
                    final_ckpt, map_location=device, weights_only=False)["model_state_dict"])
                fmodel.eval()
                final_evals["final_10tick40"] = eval_games(
                    fmodel, 40, 500, device, gate_bias=1.5, agent_mode="argmax")
                del fmodel
            # Exact spec'd live check (subprocess; symlink name resolves to
            # the Everlight-named real dir so the yes tree is inferred).
            rel = chosen.relative_to(ROOT) if chosen.is_relative_to(ROOT) else chosen
            try:
                cp = subprocess.run(
                    [sys.executable, "-m", "hog26.play_live", "--bot",
                     f"firstlight:{rel.as_posix()}", "--fl-gate-bias", "1.5", "--check"],
                    cwd=ROOT, capture_output=True, text=True, timeout=600)
                tail = (cp.stdout + cp.stderr).strip().splitlines()[-3:]
                playlive_check = {"returncode": cp.returncode, "tail": tail}
            except Exception as exc:
                playlive_check = {"returncode": -1, "tail": [repr(exc)]}
            print(f"[overnight] play_live --check: {playlive_check}", flush=True)
        res["overnight"] = {
            "total_updates": total_updates, "kl_coef_final": kl_coef_now,
            "spec2_loaded": spec2_loaded, "decks_covered": sorted(decks),
            "mid_evals": mid_evals, "best": best_info, "final_evals": final_evals,
            "playlive_check": playlive_check,
            "note": ("fresh from v80 (smoke4 full_007.pt carries no optimizer state); "
                     "PEKKA excluded (Bandit/RoyalGhost not in FL catalog)"),
        }
        report = _write_overnight_report(
            history=history, mid_evals=mid_evals, final_evals=final_evals,
            best_info=best_info, abort=abort, elapsed_s=elapsed,
            total_env_steps=total_env_steps, decks=sorted(decks),
            spec2_loaded=spec2_loaded, playlive_check=playlive_check,
            smoke4_note=("Fresh from v80 (full_007.pt has no optimizer state, so no resume). "
                         "Adaptive kl_coef + cosine actor LR per overnight guardrails; "
                         "wide anchor abort 0.15/0.10 retained."))
        res["morning_report"] = str(report)
        print(f"[overnight] wrote morning report {report}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"[smoke4] wrote {out}", flush=True)
    return res


def lane_i(lanes, lane) -> int:
    return lanes.index(lane)


def holder_env():  # placeholder patched per-episode by Opponent.act_play
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parity")
    p.add_argument("--out", default="artifacts/phase2_parity.json")
    s = sub.add_parser("smoke", help="[DEPRECATED] refused; use smoke5 or hog26.phase2_run3")
    s.add_argument("--updates", type=int, default=10)
    s.add_argument("--eps-per-update", type=int, default=4)
    s.add_argument("--epochs", type=int, default=2)
    s.add_argument("--lr", type=float, default=7e-5)
    s.add_argument("--device", default="cpu")
    s.add_argument("--with-specialist2", action="store_true")
    s.add_argument("--eval-games", type=int, default=20)
    s.add_argument("--out", default="artifacts/phase2_smoke.json")
    s2 = sub.add_parser("smoke2", help="[DEPRECATED] refused; use smoke5 or hog26.phase2_run3")
    s2.add_argument("--lanes", type=int, default=8)
    s2.add_argument("--max-steps", type=int, default=0)
    s2.add_argument("--chunk", type=int, default=64)
    s2.add_argument("--kl-coef", type=float, default=5.0)
    s2.add_argument("--gate-kl-limit", type=float, default=0.015)
    s2.add_argument("--cand-kl-limit", type=float, default=0.010)
    s2.add_argument("--device", default="cpu")
    s2.add_argument("--eval-games", type=int, default=20)
    s2.add_argument("--out", default="artifacts/phase2_smoke2.json")
    s3 = sub.add_parser("smoke3", help="[DEPRECATED] refused; use smoke5 or hog26.phase2_run3")
    s3.add_argument("--lanes", type=int, default=10)
    s3.add_argument("--max-steps", type=int, default=0)
    s3.add_argument("--chunk", type=int, default=64)
    s3.add_argument("--kl-coef", type=float, default=5.0)
    s3.add_argument("--gate-kl-limit", type=float, default=0.015)
    s3.add_argument("--cand-kl-limit", type=float, default=0.010)
    s3.add_argument("--lr-actor-max", type=float, default=1.0e-5)
    s3.add_argument("--lr-critic", type=float, default=5e-5)
    s3.add_argument("--device", default="mps")
    s3.add_argument("--eval-games", type=int, default=20)
    s3.add_argument("--out", default="artifacts/phase2_smoke3.json")
    s4 = sub.add_parser("smoke4", help="[DEPRECATED] refused; use smoke5 or hog26.phase2_run3")
    s4.add_argument("--lanes", type=int, default=10)
    s4.add_argument("--max-steps", type=int, default=0)
    s4.add_argument("--chunk", type=int, default=128)
    s4.add_argument("--kl-coef", type=float, default=0.25)
    s4.add_argument("--anchor-gate-abort", type=float, default=0.15)
    s4.add_argument("--anchor-cand-abort", type=float, default=0.10)
    s4.add_argument("--step-gate-limit", type=float, default=0.012)
    s4.add_argument("--step-cand-limit", type=float, default=0.008)
    s4.add_argument("--step-hard-limit", type=float, default=0.025)
    s4.add_argument("--max-epochs", type=int, default=2)
    s4.add_argument("--lr-actor-max", type=float, default=1.5e-5)
    s4.add_argument("--lr-critic", type=float, default=5e-5)
    s4.add_argument("--bf16-opp", action="store_true")
    s4.add_argument("--bf16-anchor", action="store_true")
    s4.add_argument("--verify-anchor-first", action="store_true")
    s4.add_argument("--device", default="mps")
    s4.add_argument("--eval-games", type=int, default=20)
    s4.add_argument("--out", default="artifacts/phase2_smoke4.json")
    ov = sub.add_parser("overnight", help="[DEPRECATED] refused; use smoke5 or hog26.phase2_run3")
    ov.add_argument("--lanes", type=int, default=10)
    ov.add_argument("--max-steps", type=int, default=0)
    ov.add_argument("--chunk", type=int, default=128)
    ov.add_argument("--kl-coef", type=float, default=0.35)
    ov.add_argument("--anchor-gate-abort", type=float, default=0.15)
    ov.add_argument("--anchor-cand-abort", type=float, default=0.10)
    ov.add_argument("--step-gate-limit", type=float, default=0.012)
    ov.add_argument("--step-cand-limit", type=float, default=0.008)
    ov.add_argument("--step-hard-limit", type=float, default=0.025)
    ov.add_argument("--max-epochs", type=int, default=2)
    ov.add_argument("--lr-actor-max", type=float, default=1.5e-5)
    ov.add_argument("--lr-critic", type=float, default=5e-5)
    ov.add_argument("--total-updates", type=int, default=85)
    ov.add_argument("--bf16-opp", action="store_true")
    ov.add_argument("--bf16-anchor", action="store_true")
    ov.add_argument("--verify-anchor-first", action="store_true")
    ov.add_argument("--device", default="mps")
    ov.add_argument("--eval-games", type=int, default=20)
    ov.add_argument("--out", default="artifacts/phase2_overnight/history.json")
    s5 = sub.add_parser("smoke5", help="smoke5 gate: forensic fixes, frozen trunk, preflight KL proof")
    s5.add_argument("--max-steps", type=int, default=0,
                    help="explicit step cap (<=0 computes cadence-aware limit from --max-sim-seconds)")
    s5.add_argument("--max-sim-seconds", type=float, default=DEFAULT_MAX_SIM_SECONDS)
    s5.add_argument("--chunk", type=int, default=128)
    s5.add_argument("--kl-coef", type=float, default=0.4)
    s5.add_argument("--lr-actor-max", type=float, default=1.5e-5)
    s5.add_argument("--lr-critic", type=float, default=5e-5)
    s5.add_argument("--preflight-noise-std", type=float, default=0.5)
    s5.add_argument("--preflight-eps", type=float, default=0.03,
                    help="param-displacement norm per KL-only preflight step")
    s5.add_argument("--device", default="mps")
    s5.add_argument("--out", default="artifacts/phase2_smoke5.json")
    args = ap.parse_args()
    args.overnight = args.cmd == "overnight"
    if args.cmd in ("smoke", "smoke2", "smoke3", "smoke4", "overnight"):
        raise SystemExit(DEPRECATED_ENTRYPOINT_MSG.format(name=f"hog26.finetune_everlight {args.cmd}"))
    if args.cmd == "parity":
        parity_test(args.out)
    elif args.cmd == "smoke5":
        smoke5(args)
    else:
        raise SystemExit(f"Unsupported command {args.cmd!r}")
    return 0


if __name__ == "__main__":
    main()
