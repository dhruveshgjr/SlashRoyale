"""Opt-in FirstLight bridge v2 (fixes all 3 verified hero/evo/ability bugs).

Strictly ADD-ONLY: subclasses ``FirstLightBridge``, ``SyncedFirstLightBridge``,
and ``InProcessBridge`` without editing any protected file.

Fixes implemented via ``HeroCodingV2Mixin`` (delegating to ``hog26.hero_coding_v2``):
1. **V4 role-count overflow** (``firstlight_bridge.py:2549-2566``):
   Parent ``hero_coding="on"`` passed ALL ability-bearing cards (Musketeer AND
   IceGolemite). Here we pass ``hero_coding="off"`` to ``super()`` internally
   so that buggy block never runs, and own ``_form_tags_for`` /
   ``_hand_form_code`` using ONLY the single equipped hero slot.
2. **Hardcoded Musketeer ability pricing/cooldown** (``firstlight_bridge.py:2892-2928``):
   Parent hardcoded ``3.0`` elixir and ``22_000 // 50`` (440 ticks) even for
   IceGolemite. Here parent ``enable_hero_abilities`` is suppressed, and
   ``_build_observation`` / ``_actions_to_play`` delegate to
   ``hero_coding_v2.build_ability_runtime_state`` with exact verified single-use
   specs (``IceGolemite``: ``2.0`` elixir / ``4.0`` tiles; ``Musketeer``:
   ``3.0`` elixir; ``Wizard``: ``1.0`` elixir).
3. **Raw tick vs elapsed cooldown** (``firstlight_bridge.py:2882-2883``):
   Tracks ``_v2_last_ability_tick`` per deployed hero ``uid`` and enforces
   single-use per deployment inside ``build_ability_runtime_state``.
4. **Ghost ``activate_ability`` no-op** (parent returned ``None``):
   When ``snowstorm == "on"`` and a ready equipped hero emits
   ``activate_ability``, returns a real ``AbilityPlay(Play)`` with
   ``.button`` set (for ``encode_play``) and populates ``ability_emits``,
   recording proof counters only on actual emission and rolling back on
   ``sent(False, ability_play)``.

Also records real ``Stage3ProofCounters`` (Evo plays, hero plays, ability
presses, elixir debited, inter-press ticks) on every executed play/ability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from hog26 import hero_coding_v2 as hc
from hog26.firstlight_bridge import FirstLightBridge, Play
from hog26.hero_evo_shadow import detect_form_kind
from hog26.synced_firstlight_bridge import SyncedFirstLightBridge

_STATUS_HERO = 16


@dataclass(frozen=True)
class AbilityPlay(Play):
    """``Play`` carrying an ability ``button`` index for ``encode_play``."""

    button: int = 0
    ability_id: str = ""


def _extract_unit_base_name(unit: Any) -> str:
    raw = str(getattr(unit, "name", "") or "")
    fk = detect_form_kind(raw)
    return hc.normalize_card_name(fk.base_name)


def _is_hero_form_unit(unit: Any) -> bool:
    """True only when ``unit`` explicitly represents a Hero form unit."""
    if detect_form_kind(str(getattr(unit, "name", "") or "")).is_hero:
        return True
    if bool(getattr(unit, "hero", False)):
        return True
    if getattr(unit, "form", None) == 2:
        return True
    extra = getattr(unit, "extra", None)
    if isinstance(extra, Mapping):
        sf = extra.get("status_flags")
        if isinstance(sf, int) and not isinstance(sf, bool) and sf >= 0 and (sf & _STATUS_HERO):
            return True
    return False


def _is_hero_unit_match(unit: Any, hero_name: str) -> bool:
    """True when ``unit`` is an alive Hero-form match for ``hero_name``."""
    if unit.hp is not None and int(unit.hp) <= 0:
        return False
    if _extract_unit_base_name(unit) != hc.normalize_card_name(hero_name):
        return False
    return _is_hero_form_unit(unit)


class HeroCodingV2Mixin:
    """Mixin adding verified Stage-3 hero/evo/Snowstorm semantics + proof counters."""

    def _init_v2_state(
        self,
        *,
        stage3_hero_coding: str = "off",
        snowstorm: str = "off",
        equipped_evo: Sequence[str] = hc.HOG26_HERO_IG_EVOLVED,
        equipped_hero: Sequence[str] = hc.HOG26_HERO_IG_HEROES,
    ) -> None:
        if stage3_hero_coding not in hc.VALID_HERO_CODING_MODES:
            raise ValueError(
                f"stage3_hero_coding must be {hc.VALID_HERO_CODING_MODES}, got {stage3_hero_coding!r}"
            )
        if snowstorm not in hc.VALID_SNOWSTORM_MODES:
            raise ValueError(
                f"snowstorm must be {hc.VALID_SNOWSTORM_MODES}, got {snowstorm!r}"
            )
        # Never bolt Snowstorm onto an uncoded policy.
        if snowstorm == "on" and stage3_hero_coding != "on":
            stage3_hero_coding = "on"
        self.stage3_hero_coding = stage3_hero_coding
        self.snowstorm = snowstorm
        self.stage3_equipped_evo: tuple[str, ...] = tuple(hc.normalize_card_name(c) for c in equipped_evo)
        self.stage3_equipped_hero: tuple[str, ...] = tuple(hc.normalize_card_name(c) for c in equipped_hero)
        self.proof_counters = hc.Stage3ProofCounters()
        self._v2_hero_uid: Any = None
        self._v2_hero_spawn_tick: int | None = None
        self._v2_last_ability_tick: int | None = None
        self._v2_last_ability_card: str | None = None
        self._v2_last_ability_cost: float = 0.0
        self._v2_external_ability_spend: float = 0.0
        self._v2_last_tick: int = 0
        self._v2_last_frame_evo_ready: dict[str, bool] = {}
        self._v2_episode_team: int | None = None
        self.ability_emits: list[dict[str, Any]] = []

    def reset_v2_episode_state(self) -> None:
        self._v2_hero_uid = None
        self._v2_hero_spawn_tick = None
        self._v2_last_ability_tick = None
        self._v2_last_ability_card = None
        self._v2_last_ability_cost = 0.0
        self._v2_external_ability_spend = 0.0
        self._v2_last_tick = 0
        self._v2_last_frame_evo_ready = {}
        self.ability_emits = []
        self._reset_proof_counters()

    def _reset_proof_counters(self) -> None:
        self.proof_counters = hc.Stage3ProofCounters()

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        self.reset_v2_episode_state()
        return super().reset(*args, **kwargs)  # type: ignore[misc]

    def _ensure_episode_meta(self, frame: Any, team: int) -> None:
        # Record which absolute seat this bridge is acting for *before* the
        # parent computes deck tags; InProcessBridge is constructed without a
        # fixed team, so self.team may be None and deck-order guessing fails
        # for mirror decks / differently configured seats.
        self._v2_episode_team = int(team)
        return super()._ensure_episode_meta(frame, team)  # type: ignore[misc]

    def _normalize_evo_rows(self, rows: Any) -> set[str]:
        # Engine-index evo rows (royalesim) are not wire card ids; the parent
        # resolver yields "#93"-style placeholders for them. Drop those unknown
        # names so they never shadow the configured equipped-evo fallback.
        names = super()._normalize_evo_rows(rows)  # type: ignore[misc]
        return {n for n in names if n and not str(n).startswith("#")}

    # -- Bug #1 fix: exact equipped-hero role tags (never _hero_card_names) --
    def _form_tags_for(
        self,
        player: Any,
        deck: tuple[int, ...],
        equipped_evo: set[str] | None = None,
    ) -> tuple[int, ...]:
        from royaleviser.model import Names

        live = Names.live()
        names = [hc.normalize_card_name(live.name_of(int(cid))) for cid in deck]
        is_own = False
        acting_team = getattr(self, "_v2_episode_team", None)
        if acting_team is None:
            acting_team = getattr(self, "team", None)
        player_team = getattr(player, "team", None)
        try:
            if player_team is not None and acting_team is not None:
                # Real frames carry the player's absolute seat (0/1).
                is_own = int(player_team) == int(acting_team)
            elif getattr(self, "_decks", None) is not None:
                idx = int(acting_team) if acting_team is not None else 0
                is_own = tuple(deck) == tuple(self._decks[idx])
        except Exception:
            is_own = False

        evo_names: set[str] = {hc.normalize_card_name(c) for c in (equipped_evo or ())}
        if is_own and not evo_names:
            evo_names.update(self.stage3_equipped_evo)
        for row in getattr(player, "evo", []) or []:
            try:
                raw_id = row[0]
                if isinstance(raw_id, int):
                    evo_names.add(hc.normalize_card_name(live.name_of(raw_id)))
                else:
                    evo_names.add(hc.normalize_card_name(str(raw_id)))
            except Exception:
                pass

        hero_names: tuple[str, ...] = ()
        if self.stage3_hero_coding == "on" and is_own:
            # ONLY equipped hero slots whose ability contract exists in the
            # pinned V4 catalog (IceWizard/ElectroWizard are catalog-unsupported
            # and must stay non-hero roles or episode start fails).
            hero_names = self._v4_supported_equipped_heroes()

        # Respect FL specs for whether each card has an evo form.
        evo_cycles: dict[str, int] = dict(hc.HOG26_EVO_CYCLES)
        specs = getattr(self, "specs", None) or {}
        for cid, nm in zip(deck, names):
            spec = specs.get(int(cid)) or {}
            if spec.get("evo_form") and nm not in evo_cycles:
                evo_cycles[nm] = 2
            elif nm in evo_cycles and not spec.get("evo_form") and int(cid) in specs:
                evo_cycles[nm] = 0

        return hc.compute_deck_tags(
            names,
            equipped_evo=sorted(evo_names),
            equipped_hero=hero_names,
            evo_cycle_map=evo_cycles,
            hero_coding=self.stage3_hero_coding,
        )

    def _frame_evo_next_map(self, player: Any) -> dict[str, bool]:
        """Extract engine-reported next-play-is-evolved map if populated."""
        out: dict[str, bool] = {}
        evo_rows = getattr(player, "evo", None) or []
        if not evo_rows:
            return out
        try:
            from royaleviser.model import Names

            live = Names.live()
        except Exception:
            live = None
        for row in evo_rows:
            try:
                # Protocol: [card_id, basic_plays_since_evo, next_is_evo, cycle_req]
                if len(row) >= 3:
                    raw = row[0]
                    name = (
                        hc.normalize_card_name(live.name_of(int(raw)))
                        if (isinstance(raw, int) and live is not None)
                        else hc.normalize_card_name(str(raw))
                    )
                    out[name] = bool(int(row[2]) == 1)
            except Exception:
                continue
        return out

    def _hand_form_code(self, player: Any, card_name: str) -> int:
        norm = hc.normalize_card_name(card_name)
        evo_next_map = self._frame_evo_next_map(player)
        if evo_next_map:
            self._v2_last_frame_evo_ready = evo_next_map
        evo_cycles = dict(hc.HOG26_EVO_CYCLES)
        fl = None
        try:
            fl = self._fl_card_id(card_name)  # type: ignore[attr-defined]
        except Exception:
            pass
        if fl is not None:
            spec = (getattr(self, "specs", None) or {}).get(fl) or {}
            if spec.get("evo_form") and norm not in evo_cycles:
                evo_cycles[norm] = 2
            elif not spec.get("evo_form") and norm in evo_cycles:
                evo_cycles[norm] = 0
        own_counts = getattr(self, "_own_play_counts", {}) or {}
        play_count = int(own_counts.get(card_name, own_counts.get(norm, 0)))
        return hc.compute_hand_form_code(
            norm,
            equipped_evo=self.stage3_equipped_evo,
            equipped_hero=self._v4_supported_equipped_heroes(),
            own_play_count=play_count,
            evo_cycle_map=evo_cycles,
            hero_coding=self.stage3_hero_coding,
            engine_next_evo=evo_next_map.get(norm) if evo_next_map else None,
        )

    # -- Bug #2 & #3 fix: exact per-hero cost/cooldown & elapsed ticks -------
    def _primary_equipped_hero(self) -> str | None:
        if not self.stage3_equipped_hero:
            return None
        supported = self._v4_supported_equipped_heroes()
        if supported:
            return supported[0]
        return hc.normalize_card_name(self.stage3_equipped_hero[0])

    def _v4_ability_contract_ok(self, hero_card: str | None) -> bool:
        """True when the FirstLight V4 ability catalog can represent this hero.

        The V4 checkpoint's ability vocabulary is fixed at 25 entries (24
        abilities + pad). Some 16.635 engine hero cards (currently IceWizard and
        ElectroWizard) have no ability contract in the pinned FirstLight
        catalog; tagging them as hero roles makes episode start fail with
        "an enabled hero card needs exactly one ability contract". Such cards
        are treated as non-hero roles in V4 observation coding (same as the old
        ``hero_coding='off'`` behavior) so games still run, with the ability
        explicitly reported as catalog-unsupported rather than silently lost.
        """
        if not hero_card:
            return False
        hero = hc.normalize_card_name(hero_card)
        if hero in hc.UNSUPPORTED_HERO_ABILITIES:
            return False
        specs = getattr(self, "specs", None)
        if not isinstance(specs, Mapping) or not specs:
            return True
        try:
            cid = self._fl_card_id(hero)  # type: ignore[attr-defined]
        except Exception:
            cid = None
        if cid is None:
            return True
        spec = specs.get(int(cid)) or specs.get(str(int(cid)))
        if not isinstance(spec, Mapping):
            return True
        if "ability_ids" not in spec:
            # Lightweight/test parent bridges may omit the key entirely.
            return True
        aids = spec.get("ability_ids") or ()
        return len(aids) == 1

    def _v4_supported_equipped_heroes(self) -> tuple[str, ...]:
        return tuple(
            h for h in self.stage3_equipped_hero if self._v4_ability_contract_ok(h)
        )

    def _ability_enabled_for(self, hero_card: str | None) -> bool:
        """True when ability synthesis is enabled for this equipped hero card.

        ``snowstorm`` is an IceGolemite-specific feature flag; it must not gate
        other heroes that have a verified ``HERO_ABILITY_SPECS`` entry. Unknown
        cards, ``UNSUPPORTED_HERO_ABILITIES`` (e.g. GoldenKnight), and heroes
        missing from the pinned V4 ability catalog (IceWizard, ElectroWizard)
        are never enabled.
        """
        if not hero_card:
            return False
        hero = hc.normalize_card_name(hero_card)
        spec = hc.ability_spec_for_card(hero)
        if spec is None:
            return False
        if not self._v4_ability_contract_ok(hero):
            return False
        if spec.card_name == "IceGolemite":
            return self.snowstorm == "on" and self.stage3_hero_coding == "on"
        return self.stage3_hero_coding == "on"

    def _build_observation(self, frame: Any, team: int) -> dict[str, Any]:
        obs = super()._build_observation(frame, team)  # type: ignore[misc]
        tick = int(getattr(frame, "tick", 0))
        self._v2_last_tick = tick

        primary_hero = self._primary_equipped_hero()
        if primary_hero is None or not self._ability_enabled_for(primary_hero):
            return obs

        own = frame.players[team]
        candidates = [
            u for u in (getattr(frame, "units", ()) or ())
            if int(getattr(u, "team", -1)) == int(team) and _is_hero_unit_match(u, primary_hero)
        ]
        if not candidates:
            self._v2_hero_uid = None
            self._v2_hero_spawn_tick = None
            self._v2_last_ability_tick = None
            return obs

        unit = candidates[0]
        uid = getattr(unit, "uid", None)
        if uid != self._v2_hero_uid:
            self._v2_hero_uid = uid
            self._v2_hero_spawn_tick = tick
            self._v2_last_ability_tick = None

        alive_ticks = (tick - self._v2_hero_spawn_tick) if self._v2_hero_spawn_tick is not None else 0
        hp = getattr(unit, "hp", None)
        max_hp = getattr(unit, "max_hp", None)
        hp_frac = (float(hp) / float(max_hp)) if (hp is not None and max_hp and float(max_hp) > 0) else 1.0
        eid = (getattr(self, "_entity_ids", None) or {}).get(uid)
        cid = None
        try:
            cid = self._fl_card_id(primary_hero)  # type: ignore[attr-defined]
        except Exception:
            cid = hc.HOG26_LIVE_CARD_IDS.get(primary_hero)

        state = hc.build_ability_runtime_state(
            hero_card=primary_hero,
            source_entity=eid,
            source_card_id=cid,
            alive=True,
            current_tick=tick,
            last_used_tick=self._v2_last_ability_tick,
            elixir=float(getattr(own, "elixir_milli", 0)) / 1000.0,
            snowstorm=self.snowstorm,
            controller_slot=0,
            hp_frac=hp_frac,
            alive_ticks=alive_ticks,
        )
        if state is None:
            return obs

        self._v2_last_ability_cost = float(state["elixir_cost"])
        aid = str(state["ability_id"])
        pdict = obs["players"][team]
        pdict["ability_state"] = {aid: state}
        pdict["ability_runtime_states"] = [state]
        pdict["runtime_provenance"] = {
            "version": "semantic-provenance.v1",
            "field_evidence": {
                "ability_runtime_states": "native_derived",
                "evolution_runtime_states": "native_derived",
            },
        }
        mask = obs["action_mask"]
        mask["kinds"]["activate_ability"] = True
        mask["ability_sources"] = [int(state["source_entity"])]
        return obs

    def record_ability_spend(self, cost: float, *, tick: int | None = None) -> None:
        """Record an external (e.g. ADB tapper) hero ability spend.

        Kept separate from ``proof_counters`` so bridge-emitted ``AbilityPlay``
        taps are not double-counted when confirmed externally.
        """
        use_tick = int(self._v2_last_tick if tick is None else tick)
        self._v2_external_ability_spend = float(
            getattr(self, "_v2_external_ability_spend", 0.0)
        ) + float(cost)
        self._v2_last_ability_tick = use_tick
        self._v2_last_ability_cost = float(cost)
        if self.stage3_equipped_hero:
            self._v2_last_ability_card = self.stage3_equipped_hero[0]
        parent_fn = getattr(super(), "record_ability_spend", None)
        if parent_fn is not None:
            parent_fn(cost)

    def _try_make_ability_play_v2(
        self,
        frame: Any,
        team: int,
        tick: int,
        act: Mapping[str, Any],
    ) -> AbilityPlay | None:
        hero = self._primary_equipped_hero()
        if hero is None or self._v2_hero_uid is None:
            return None
        if not self._ability_enabled_for(hero):
            return None
        spec = hc.ability_spec_for_card(hero)
        if spec is None:
            return None
        if self._v2_last_ability_tick is not None:
            elapsed = int(tick) - int(self._v2_last_ability_tick)
            if elapsed < 0:
                return None
            if spec.single_use or elapsed < spec.cooldown_ticks:
                return None
        players = getattr(frame, "players", ()) or ()
        if not (0 <= int(team) < len(players)):
            return None
        elixir = float(getattr(players[int(team)], "elixir_milli", 0)) / 1000.0
        if elixir + 1e-9 < spec.elixir_cost:
            return None

        ability_id = str(act.get("ability_id") or spec.ability_id)
        button_idx = int(act.get("button", 0) or 0)
        emits = getattr(self, "ability_emits", None)
        if emits is None:
            emits = []
            self.ability_emits = emits
        emits.append({
            "tick": int(tick),
            "ability_id": ability_id,
            "action": dict(act),
        })
        self._v2_last_ability_tick = int(tick)
        self._v2_last_ability_card = hero
        self._v2_last_ability_cost = float(spec.elixir_cost)
        self.proof_counters.record_ability_press(
            hero, tick=int(tick), elixir_cost=float(spec.elixir_cost)
        )
        return AbilityPlay(
            hand_slot=-1,
            card=hero,
            x=0,
            y=0,
            tick=int(tick),
            button=button_idx,
            ability_id=ability_id,
        )

    def _rollback_ability_emission_v2(self, play: Any) -> None:
        hero = hc.normalize_card_name(
            getattr(play, "card", None) or self._v2_last_ability_card or ""
        )
        if not hero and self.stage3_equipped_hero:
            hero = self.stage3_equipped_hero[0]
        spec = hc.ability_spec_for_card(hero)
        cost = float(spec.elixir_cost) if spec is not None else float(self._v2_last_ability_cost)
        play_tick = getattr(play, "tick", None)
        if self._v2_last_ability_tick is not None and (
            play_tick is None or self._v2_last_ability_tick == int(play_tick)
        ):
            self._v2_last_ability_tick = None
        if hero:
            self.proof_counters.rollback_ability_press(
                hero,
                cost,
                tick=int(play_tick) if play_tick is not None else None,
            )

    def _actions_to_play(
        self,
        frame: Any,
        team: int,
        actions: list[dict[str, Any]],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        tick = int(getattr(frame, "tick", self._v2_last_tick))
        self._v2_last_tick = tick
        ability_play: AbilityPlay | None = None
        card_actions: list[dict[str, Any]] = []
        for act in actions or ():
            if isinstance(act, Mapping) and str(act.get("kind")) == "activate_ability":
                if ability_play is None and self._ability_enabled_for(
                    self._primary_equipped_hero()
                ):
                    ability_play = self._try_make_ability_play_v2(frame, team, tick, act)
                continue
            card_actions.append(act)
        if ability_play is not None:
            if hasattr(self, "_commit_pending_serial"):
                self._commit_pending_serial = None
            return ability_play
        return super()._actions_to_play(frame, team, card_actions, *args, **kwargs)  # type: ignore[misc]

    def sent(self, ok: bool, play: Any | None = None, *args: Any, **kwargs: Any) -> Any:
        if play is not None and getattr(play, "button", None) is not None:
            if not ok:
                self._rollback_ability_emission_v2(play)
            return None
        if ok and play is not None:
            card_name = hc.normalize_card_name(getattr(play, "card", None) or getattr(play, "card_name", ""))
            if card_name:
                form_code = 0
                if (
                    self.stage3_hero_coding == "on"
                    and card_name in self._v4_supported_equipped_heroes()
                ):
                    form_code = 2
                elif self._v2_last_frame_evo_ready.get(card_name):
                    form_code = 1
                else:
                    own_counts = getattr(self, "_own_play_counts", {}) or {}
                    cnt = int(own_counts.get(card_name, own_counts.get(getattr(play, "card", ""), 0)))
                    if hc.is_next_play_evolved(
                        card_name,
                        equipped_evo=set(self.stage3_equipped_evo),
                        own_play_count=cnt,
                    ):
                        form_code = 1
                self.proof_counters.record_play(card_name, form_code=form_code)
        return super().sent(ok, play, *args, **kwargs)  # type: ignore[misc]


class FirstLightBridgeV2(HeroCodingV2Mixin, FirstLightBridge):
    """Opt-in FirstLightBridge with verified hero/evo & Snowstorm coding."""

    def __init__(
        self,
        spec: str,
        *,
        stage3_hero_coding: str = "off",
        snowstorm: str = "off",
        equipped_evo: Sequence[str] = hc.HOG26_HERO_IG_EVOLVED,
        equipped_hero: Sequence[str] = hc.HOG26_HERO_IG_HEROES,
        **kwargs: Any,
    ) -> None:
        self._init_v2_state(
            stage3_hero_coding=stage3_hero_coding,
            snowstorm=snowstorm,
            equipped_evo=equipped_evo,
            equipped_hero=equipped_hero,
        )
        # Always suppress parent's buggy hero_coding="on" and Musketeer-only abilities.
        kwargs["hero_coding"] = "off"
        kwargs["enable_hero_abilities"] = False
        super().__init__(spec, **kwargs)


class SyncedFirstLightBridgeV2(HeroCodingV2Mixin, SyncedFirstLightBridge):
    """Opt-in SyncedFirstLightBridge with verified hero/evo & Snowstorm coding."""

    def __init__(
        self,
        spec: str,
        *,
        stage3_hero_coding: str = "off",
        snowstorm: str = "off",
        equipped_evo: Sequence[str] = hc.HOG26_HERO_IG_EVOLVED,
        equipped_hero: Sequence[str] = hc.HOG26_HERO_IG_HEROES,
        **kwargs: Any,
    ) -> None:
        self._init_v2_state(
            stage3_hero_coding=stage3_hero_coding,
            snowstorm=snowstorm,
            equipped_evo=equipped_evo,
            equipped_hero=equipped_hero,
        )
        kwargs["hero_coding"] = "off"
        kwargs["enable_hero_abilities"] = False
        super().__init__(spec, **kwargs)


def make_inprocess_bridge_v2(
    model: Any,
    *,
    stage3_hero_coding: str = "off",
    snowstorm: str = "off",
    equipped_evo: Sequence[str] = hc.HOG26_HERO_IG_EVOLVED,
    equipped_hero: Sequence[str] = hc.HOG26_HERO_IG_HEROES,
    **kwargs: Any,
) -> Any:
    """Instantiate an ``InProcessBridgeV2`` (lazy-imports ``finetune_everlight``)."""
    from hog26.finetune_everlight import InProcessBridge

    class _InProcessBridgeV2(HeroCodingV2Mixin, InProcessBridge):  # type: ignore[misc,valid-type]
        def __init__(self, _model: Any, **kw: Any) -> None:
            self._init_v2_state(
                stage3_hero_coding=stage3_hero_coding,
                snowstorm=snowstorm,
                equipped_evo=equipped_evo,
                equipped_hero=equipped_hero,
            )
            super().__init__(_model, **kw)
            # Ensure parent buggy flags remain suppressed even after super().__init__.
            self.hero_coding = "off"
            self.enable_hero_abilities = False

    return _InProcessBridgeV2(model, **kwargs)


def build_v2_diagnostics(bridge: HeroCodingV2Mixin) -> dict[str, Any]:
    return {
        "stage3_hero_coding": bridge.stage3_hero_coding,
        "snowstorm": bridge.snowstorm,
        "equipped_evo": list(bridge.stage3_equipped_evo),
        "equipped_hero": list(bridge.stage3_equipped_hero),
        "proof_counters": bridge.proof_counters.to_dict(),
    }
