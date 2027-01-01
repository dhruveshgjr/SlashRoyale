#!/usr/bin/env python3
"""Read-only coverage audit: opponent cards, forms, evolutions, hero abilities.

Scans recorded live match session ``index.jsonl`` summaries (default: the
``r5_live_arm1_b*`` and ``r3_ig*`` sessions under the main repo's
``artifacts/matches`` directory) and reports, for the opponent seat:

* deck cards seen across games (frequency + rarity),
* observed hero / evolved ``forms_seen`` names,
* whether each observed card/form resolves natively in the FirstLight catalog,
  through the alias tables in ``hog26/firstlight_bridge.py``, through the
  bridge's programmatic ``_variant_stems`` normalization, or not at all,
* which observed hero forms map to an entry in
  ``hog26/hero_coding_v2.py::HERO_ABILITY_SPECS`` (and which do not).

Writes ``coverage.json`` and ``coverage.md`` under
``artifacts/path_a/card_coverage/`` (relative to the worktree root).

Fast + CPU-only + read-only: only the small ``index.jsonl`` summaries are read
(never the large frame match files), no production files are modified, and the
FirstLight catalog extraction is a one-shot local subprocess if a FirstLight
tree is present (otherwise the audit degrades gracefully to the live 16.635
catalog + static alias tables).
"""

from __future__ import annotations

import argparse
import ast
import datetime as _dt
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

WORKTREE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKTREE_ROOT))

DEFAULT_MATCHES_ROOT = Path("/Users/dhruveshgujar/Desktop/Slash_royale/artifacts/matches")
DEFAULT_OUT_DIR = WORKTREE_ROOT / "artifacts" / "path_a" / "card_coverage"
DEFAULT_SESSION_PREFIXES = ("r5_live_arm1_b", "r3_ig")

# Hero base unit -> deck card (read statically from hog26/live_pool_v2.py so we
# never import that module, which has import-time match-corpus side effects).
DEFAULT_HERO_BASE_TO_CARD = {
    "BalloonHero": "Balloon",
    "BarbLogBarbarianHero": "BarbLog",
    "BerserkerHero": "Berserker",
    "BowlerHero": "Bowler",
    "DarkPrinceHero": "DarkPrince",
    "ElectroWizardHero": "ElectroWizard",
    "EliteArcherHero": "EliteArcher",
    "GiantHero": "Giant",
    "GoblinHero": "Goblins",
    "IceGolemiteHero": "IceGolemite",
    "IceWizardHero": "IceWizard",
    "KnightHero": "Knight",
    "MegaMinionHero": "MegaMinion",
    "MiniPekkaHero": "MiniPekka",
    "MusketeerHero": "Musketeer",
    "TombstoneHero": "Tombstone",
    "ValkyrieHero": "Valkyrie",
    "WizardHero": "Wizard",
}
DEFAULT_HERO_SUBVARIANT_TO_BASE = {
    "BalloonHero_Bomb": "BalloonHero",
    "BerserkerHero_BearForm": "BerserkerHero",
    "DarkPrinceHero_Mount": "DarkPrinceHero",
    "DarkPrinceHero_Walking": "DarkPrinceHero",
    "EliteArcherHero_Dummy": "EliteArcherHero",
    "GoblinHero_Flag_Building": "GoblinHero",
    "IceWizardHeroFloatingCube": "IceWizardHero",
    "IceWizardHero_IceCube": "IceWizardHero",
    "Musketeer_hero_DummyBuilding": "MusketeerHero",
    "TombstoneHeroSkeleton": "TombstoneHero",
    "TombstoneHero_Monster_Passive": "TombstoneHero",
    "TombstoneHero_broken_visual_dummy": "TombstoneHero",
    "TombstoneHero_visual_dummy": "TombstoneHero",
    "WizardHero_air": "WizardHero",
}
DEFAULT_EVO_BASE_TO_CARD = {
    "AngryBarbarian": "AngryBarbarians",
    "AxeMan": "AxeMan",
    "BabyDragon": "BabyDragon",
    "Bat": "Bats",
    "BattleRam": "BattleRam",
    "BlowdartGoblin": "BlowdartGoblin",
    "Cannon": "Cannon",
    "electro_dragon": "ElectroDragon",
    "ElectroGiant": "ElectroGiant",
    "Firecracker": "Firecracker",
    "Furnace": "FirespiritHut",
    "Ghost": "Ghost",
    "Giant": "Giant",
    "GoblinDrill": "GoblinDrill",
    "GoblinGiant": "GoblinGiant",
    "Hunter": "Hunter",
    "IceSpirits": "IceSpirits",
    "InfernoDragon": "InfernoDragon",
    "Knight": "Knight",
    "MegaKnight": "MegaKnight",
    "MinionHorde": "MinionHorde",
    "Mortar": "Mortar",
    "Musketeer": "Musketeer",
    "Pekka": "Pekka",
    "Princess": "Princess",
    "RageBarbarian": "RageBarbarian",
    "Recruit": "RoyalRecruits",
    "RoyalGiant": "RoyalGiant",
    "RoyalHog": "RoyalHogs",
    "Skeleton": "Skeletons",
    "SkeletonArmy": "SkeletonArmy",
    "SkeletonBalloon": "SkeletonBalloon",
    "Tesla": "Tesla",
    "Wallbreaker": "Wallbreakers",
    "Witch": "Witch",
    "Wizard": "Wizard",
}


# ---------------------------------------------------------------------------
# Lightweight loaders (clean import first, static AST parse fallback)


def _parse_module_dict(path: Path, names: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """Parse literal dict assignments from a module without executing it."""
    out: dict[str, dict[str, Any]] = {}
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except Exception:
        return out
    for node in tree.body:
        target = None
        value = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign):
            target, value = node.target, node.value
        if not isinstance(target, ast.Name) or target.id not in names or value is None:
            continue
        if not isinstance(value, ast.Dict):
            continue
        parsed: dict[str, Any] = {}
        for k_node, v_node in zip(value.keys, value.values):
            try:
                key = ast.literal_eval(k_node)
            except Exception:
                continue
            try:
                parsed[str(key)] = ast.literal_eval(v_node)
            except Exception:
                # For dicts whose values are constructor calls (e.g.
                # HERO_ABILITY_SPECS), keep the key with a None placeholder.
                parsed[str(key)] = None
        out[target.id] = parsed
    return out


def load_bridge_tables() -> tuple[dict[str, str], dict[str, str], dict[str, str], bool]:
    """Return (FORM_ALIASES, CARD_ALIASES, ENTITY_CARD_ALIASES, imported_cleanly)."""
    try:
        from hog26 import firstlight_bridge as fb  # clean, stdlib-only import

        return (
            dict(fb.FORM_ALIASES),
            dict(fb.CARD_ALIASES),
            dict(fb.ENTITY_CARD_ALIASES),
            True,
        )
    except Exception:
        parsed = _parse_module_dict(
            WORKTREE_ROOT / "hog26" / "firstlight_bridge.py",
            ("FORM_ALIASES", "CARD_ALIASES", "ENTITY_CARD_ALIASES"),
        )
        return (
            dict(parsed.get("FORM_ALIASES") or {}),
            dict(parsed.get("CARD_ALIASES") or {}),
            dict(parsed.get("ENTITY_CARD_ALIASES") or {}),
            False,
        )


def load_variant_stems():
    """Return the bridge's programmatic `_variant_stems` function.

    Uses the clean module import when possible; otherwise returns a simple
    equivalent fallback that strips `_EV1`/Hero/subform suffixes.
    """
    try:
        from hog26.firstlight_bridge import _variant_stems

        return _variant_stems, True
    except Exception:
        suffixes = (
            "_Flag_Building", "_Healing_Skeleton", "_Skeleton_Interval",
            "_Walking", "_Mount", "_Bomb", "_Soldier", "_General", "_Spectral",
            "_Base", "_Dummy", "_Chess", "_Small", "_Party", "_Rework",
            "_SpookyChess", "EvoGhost", "Ghost", "BottleEvo", "Bottle", "Evo",
        )

        def fallback(name: str | None) -> list[str]:
            if not name:
                return []
            out: list[str] = []
            def add(x: str) -> None:
                if x and x not in out:
                    out.append(x)
            add(name)
            cur = name
            changed = True
            while changed:
                changed = False
                for suf in suffixes:
                    if cur.endswith(suf) and len(cur) > len(suf):
                        cur = cur[: -len(suf)]
                        add(cur)
                        changed = True
                        break
            if "_EV1" in cur:
                cur = cur.split("_EV1", 1)[0]
                add(cur)
            if cur.endswith("Hero") and len(cur) > 4:
                cur = cur[:-4]
                add(cur)
            add(cur)
            for stem in list(out):
                if stem.endswith("s") and len(stem) > 1:
                    add(stem[:-1])
                add(stem + "s")
            return out

        return fallback, False


def load_hero_ability_specs() -> tuple[dict[str, dict[str, Any]], bool]:
    try:
        from hog26 import hero_coding_v2 as hc

        specs: dict[str, dict[str, Any]] = {}
        for key, spec in hc.HERO_ABILITY_SPECS.items():
            specs[str(key)] = {
                "card_name": str(getattr(spec, "card_name", key)),
                "ability_id": str(getattr(spec, "ability_id", "")),
                "elixir_cost": float(getattr(spec, "elixir_cost", 0.0)),
                "cooldown_ms": int(getattr(spec, "cooldown_ms", 0)),
                "radius_tiles": float(getattr(spec, "radius_tiles", 0.0)),
                "min_alive_ticks": int(getattr(spec, "min_alive_ticks", 0)),
                "min_hp_frac": float(getattr(spec, "min_hp_frac", 0.0)),
                "single_use": bool(getattr(spec, "single_use", False)),
                "max_charges": int(getattr(spec, "max_charges", 0)),
            }
        return specs, True
    except Exception:
        parsed = _parse_module_dict(
            WORKTREE_ROOT / "hog26" / "hero_coding_v2.py",
            ("HERO_ABILITY_SPECS",),
        )
        return {k: {"card_name": k} for k in (parsed.get("HERO_ABILITY_SPECS") or {})}, False


def load_live_pool_tables() -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Read hero/evo normalization maps from live_pool_v2.py without importing."""
    parsed = _parse_module_dict(
        WORKTREE_ROOT / "hog26" / "live_pool_v2.py",
        ("HERO_BASE_TO_CARD", "HERO_SUBVARIANT_TO_BASE", "EVO_BASE_TO_CARD"),
    )
    hero_map = dict(DEFAULT_HERO_BASE_TO_CARD)
    hero_map.update({str(k): str(v) for k, v in (parsed.get("HERO_BASE_TO_CARD") or {}).items()})
    hero_sub = dict(DEFAULT_HERO_SUBVARIANT_TO_BASE)
    hero_sub.update(
        {str(k): str(v) for k, v in (parsed.get("HERO_SUBVARIANT_TO_BASE") or {}).items()}
    )
    evo_map = dict(DEFAULT_EVO_BASE_TO_CARD)
    evo_map.update({str(k): str(v) for k, v in (parsed.get("EVO_BASE_TO_CARD") or {}).items()})
    return hero_map, hero_sub, evo_map


def load_firstlight_catalog(tree: Path | None) -> tuple[dict[str, Any] | None, str | None]:
    if tree is None or not tree.is_dir():
        return None, None
    try:
        from hog26.firstlight_bridge import extract_catalog

        return extract_catalog(tree), str(tree)
    except Exception as exc:  # degrade gracefully
        print(f"warning: could not extract FirstLight catalog from {tree}: {exc}", file=sys.stderr)
        return None, None


def load_live_card_names() -> set[str]:
    """Optional live 16.635 catalog card names (cheap, stdlib JSON load)."""
    try:
        import royalesim

        raw = getattr(royalesim, "EMBEDDED_CARDS_160635007_20261103_JSON", None)
        if not raw:
            return set()
        data = json.loads(raw)
        return {str(c.get("name")) for c in data.get("cards") or [] if c.get("name")}
    except Exception:
        return set()


# ---------------------------------------------------------------------------
# Session discovery & indexing


def discover_sessions(matches_root: Path, explicit: list[str] | None, all_sessions: bool) -> list[Path]:
    if explicit:
        out = []
        for name in explicit:
            p = matches_root / name
            if (p / "index.jsonl").is_file():
                out.append(p)
            else:
                print(f"warning: skipping {name}: missing {p / 'index.jsonl'}", file=sys.stderr)
        return sorted(out)
    dirs = sorted(
        p for p in matches_root.iterdir()
        if p.is_dir() and (p / "index.jsonl").is_file()
    )
    if all_sessions:
        return dirs
    selected = [p for p in dirs if p.name.startswith(DEFAULT_SESSION_PREFIXES)]
    return selected or dirs


def _team_bucket(container: Any, team: int) -> Any:
    if not isinstance(container, dict):
        return None
    for key in (str(team), team, f"team_{team}"):
        try:
            if key in container:
                return container[key]
        except TypeError:
            continue
    return None


def scan_sessions(sessions: list[Path]) -> dict[str, Any]:
    card_games: Counter[str] = Counter()
    card_occurrences: Counter[str] = Counter()
    hero_form_games: Counter[str] = Counter()
    evo_form_games: Counter[str] = Counter()
    hero_form_occurrences: Counter[str] = Counter()
    evo_form_occurrences: Counter[str] = Counter()
    per_session: dict[str, dict[str, int]] = {}
    games = 0
    skipped = 0

    for session_dir in sessions:
        idx_path = session_dir / "index.jsonl"
        s_games = 0
        with idx_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    skipped += 1
                    continue
                if not isinstance(row, dict):
                    skipped += 1
                    continue
                our_team_raw = row.get("our_team")
                if our_team_raw is None:
                    skipped += 1
                    continue
                try:
                    our_team = int(our_team_raw)
                except (TypeError, ValueError):
                    skipped += 1
                    continue
                opp_team = 1 - our_team
                games += 1
                s_games += 1

                deck = _team_bucket(row.get("player_decks"), opp_team) or []
                if isinstance(deck, dict):
                    deck = deck.get("cards") or deck.get("deck") or []
                seen_cards: set[str] = set()
                for card in deck:
                    if card is None:
                        continue
                    name = str(card)
                    if not name:
                        continue
                    card_occurrences[name] += 1
                    seen_cards.add(name)
                for name in seen_cards:
                    card_games[name] += 1

                forms = _team_bucket(row.get("forms_seen"), opp_team) or {}
                if isinstance(forms, dict):
                    seen_hero: set[str] = set()
                    seen_evo: set[str] = set()
                    for name in forms.get("heroes") or []:
                        if name is None:
                            continue
                        n = str(name)
                        if not n:
                            continue
                        hero_form_occurrences[n] += 1
                        seen_hero.add(n)
                    for name in forms.get("evolved") or []:
                        if name is None:
                            continue
                        n = str(name)
                        if not n:
                            continue
                        evo_form_occurrences[n] += 1
                        seen_evo.add(n)
                    for n in seen_hero:
                        hero_form_games[n] += 1
                    for n in seen_evo:
                        evo_form_games[n] += 1
        per_session[session_dir.name] = {"games": s_games}

    return {
        "games": games,
        "skipped_rows": skipped,
        "card_games": card_games,
        "card_occurrences": card_occurrences,
        "hero_form_games": hero_form_games,
        "hero_form_occurrences": hero_form_occurrences,
        "evo_form_games": evo_form_games,
        "evo_form_occurrences": evo_form_occurrences,
        "per_session": per_session,
    }


# ---------------------------------------------------------------------------
# Resolution logic


def norm_card(name: str | None) -> str:
    return str(name or "").replace(" ", "")


def make_card_resolver(
    fl_card_names: set[str],
    live_card_names: set[str],
    card_aliases: dict[str, str],
    have_catalog: bool,
):
    norm_aliases = {norm_card(k): (k, str(v)) for k, v in card_aliases.items()}

    def resolve(card: str) -> dict[str, Any]:
        n = norm_card(card)
        alias_entry = norm_aliases.get(n)
        if have_catalog:
            if n in fl_card_names:
                return {
                    "resolution": "native",
                    "target": n,
                    "alias_table_entry": alias_entry[1] if alias_entry else None,
                }
            if alias_entry:
                target = norm_card(alias_entry[1])
                if target in fl_card_names:
                    return {
                        "resolution": "alias",
                        "target": target,
                        "alias_table": "CARD_ALIASES",
                        "alias_source": alias_entry[0],
                    }
                return {
                    "resolution": "unresolved_alias_target",
                    "target": target,
                    "alias_table": "CARD_ALIASES",
                    "alias_source": alias_entry[0],
                }
            if n in live_card_names:
                return {
                    "resolution": "native_live_not_in_fl",
                    "target": n,
                    "alias_table_entry": None,
                }
            return {"resolution": "unresolved", "target": None}
        # No FirstLight catalog available: fall back to alias tables + live catalog.
        if alias_entry:
            return {
                "resolution": "alias_unverified",
                "target": norm_card(alias_entry[1]),
                "alias_table": "CARD_ALIASES",
                "alias_source": alias_entry[0],
            }
        if n in live_card_names:
            return {"resolution": "native_live_catalog", "target": n}
        return {"resolution": "unresolved", "target": None}

    return resolve


def make_form_resolver(
    fl_forms: set[str],
    fl_card_names: set[str],
    form_aliases: dict[str, str],
    entity_card_aliases: dict[str, str],
    variant_stems,
    have_catalog: bool,
):
    def resolve(form: str) -> dict[str, Any]:
        alias_entry = form_aliases.get(form)
        entity_entry = entity_card_aliases.get(form)
        if have_catalog:
            if form in fl_forms:
                return {
                    "resolution": "native_exact",
                    "target": form,
                    "alias_table_entry": alias_entry,
                    "entity_card_alias_entry": entity_entry,
                }
            if entity_entry:
                target = norm_card(entity_entry)
                if target in fl_card_names:
                    return {
                        "resolution": "alias",
                        "target": target,
                        "alias_table": "ENTITY_CARD_ALIASES",
                        "alias_table_entry": alias_entry,
                    }
            if alias_entry:
                target = form_aliases[form]
                if target in fl_forms:
                    return {
                        "resolution": "alias",
                        "target": target,
                        "alias_table": "FORM_ALIASES",
                    }
                for stem in variant_stems(target):
                    if stem in fl_forms:
                        return {
                            "resolution": "alias",
                            "target": stem,
                            "alias_table": "FORM_ALIASES",
                            "alias_target_via_variant_stem": True,
                        }
                if norm_card(target) in fl_card_names:
                    return {
                        "resolution": "alias",
                        "target": norm_card(target),
                        "alias_table": "FORM_ALIASES",
                        "alias_target_is_card_name": True,
                    }
                return {
                    "resolution": "unresolved_alias_target",
                    "target": target,
                    "alias_table": "FORM_ALIASES",
                }
            for stem in variant_stems(form):
                if stem != form and stem in fl_forms:
                    return {
                        "resolution": "variant_stem",
                        "target": stem,
                        "alias_table_entry": alias_entry,
                    }
            for stem in variant_stems(form):
                if stem in fl_forms:
                    return {
                        "resolution": "variant_stem",
                        "target": stem,
                        "alias_table_entry": alias_entry,
                    }
            for stem in variant_stems(form):
                if norm_card(stem) in fl_card_names:
                    return {
                        "resolution": "variant_stem_card",
                        "target": norm_card(stem),
                        "alias_table_entry": alias_entry,
                    }
            return {"resolution": "unresolved", "target": None}
        # Fallback without FirstLight catalog: alias table presence only.
        if entity_entry:
            return {
                "resolution": "alias_unverified",
                "target": norm_card(entity_entry),
                "alias_table": "ENTITY_CARD_ALIASES",
                "alias_table_entry": alias_entry,
            }
        if alias_entry:
            return {
                "resolution": "alias_unverified",
                "target": alias_entry,
                "alias_table": "FORM_ALIASES",
            }
        return {"resolution": "native_unverified", "target": form}

    return resolve


def hero_base_form(name: str, hero_subvariant_to_base: dict[str, str]) -> str:
    """Map a live hero form/subform name to its canonical ``*Hero`` base form."""
    if name in hero_subvariant_to_base:
        return hero_subvariant_to_base[name]
    m = re.search(r"hero", name, flags=re.IGNORECASE)
    if not m:
        return name
    prefix = name[: m.start()]
    if prefix.endswith("_"):
        prefix = prefix[:-1]
    return f"{prefix}Hero" if prefix else name


def hero_form_to_card(
    form: str,
    hero_subvariant_to_base: dict[str, str],
    hero_base_to_card: dict[str, str],
) -> tuple[str, str]:
    base_hero = hero_base_form(form, hero_subvariant_to_base)
    card = hero_base_to_card.get(base_hero)
    if card is None:
        bare = base_hero[:-4] if base_hero.endswith("Hero") else base_hero
        card = bare
    return base_hero, card


def evo_form_to_base_card(
    form: str,
    evo_base_to_card: dict[str, str],
) -> tuple[str, str]:
    idx = form.lower().find("_ev1")
    base_token = form[:idx] if idx >= 0 else form
    card = evo_base_to_card.get(base_token, base_token)
    return base_token, card


# ---------------------------------------------------------------------------
# Report construction


def build_report(
    matches_root: Path,
    sessions: list[Path],
    scan: dict[str, Any],
    tables: dict[str, Any],
) -> dict[str, Any]:
    form_aliases: dict[str, str] = tables["form_aliases"]
    card_aliases: dict[str, str] = tables["card_aliases"]
    entity_card_aliases: dict[str, str] = tables["entity_card_aliases"]
    variant_stems = tables["variant_stems"]
    ability_specs: dict[str, dict[str, Any]] = tables["ability_specs"]
    hero_base_to_card: dict[str, str] = tables["hero_base_to_card"]
    hero_subvariant_to_base: dict[str, str] = tables["hero_subvariant_to_base"]
    evo_base_to_card: dict[str, str] = tables["evo_base_to_card"]
    fl_catalog: dict[str, Any] | None = tables["fl_catalog"]
    fl_tree: str | None = tables["fl_tree"]

    have_catalog = fl_catalog is not None
    fl_card_names: set[str] = set()
    fl_forms: set[str] = set()
    if have_catalog:
        for spec in (fl_catalog.get("specs") or {}).values():
            nm = str(spec.get("name") or "")
            if nm:
                fl_card_names.add(norm_card(nm))
            for summoned in spec.get("summoned") or []:
                if summoned:
                    fl_card_names.add(norm_card(str(summoned)))
        for form in (fl_catalog.get("forms") or {}).keys():
            fl_forms.add(str(form))

    live_card_names = tables["live_card_names"]
    resolve_card = make_card_resolver(fl_card_names, live_card_names, card_aliases, have_catalog)
    resolve_form = make_form_resolver(
        fl_forms, fl_card_names, form_aliases, entity_card_aliases, variant_stems, have_catalog
    )

    # --- Cards ---
    card_resolution: dict[str, dict[str, Any]] = {}
    card_rows = []
    for card, count in sorted(scan["card_games"].items(), key=lambda kv: (-kv[1], kv[0])):
        res = resolve_card(card)
        card_resolution[card] = {**res, "games": count, "occurrences": scan["card_occurrences"][card]}
        card_rows.append({
            "card": card,
            "games": count,
            "occurrences": scan["card_occurrences"][card],
            **res,
        })
    native_cards = [r for r in card_rows if r["resolution"] == "native"]
    alias_cards = [r for r in card_rows if r["resolution"].startswith("alias")]
    unresolved_cards = [r for r in card_rows if not r["resolution"].startswith(("native", "alias"))]
    variant_cards = [r for r in card_rows if r["resolution"].startswith("variant")]
    rare_cards_bottom = sorted(card_rows, key=lambda r: (r["games"], r["card"]))[:20]

    # --- Forms ---
    def classify_form_set(counts: Counter[str], kind: str) -> dict[str, Any]:
        rows = []
        for form, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            res = resolve_form(form)
            rows.append({
                "form": form,
                "kind": kind,
                "games": count,
                "occurrences": scan[f"{'hero' if kind == 'hero' else 'evo'}_form_occurrences"][form],
                **res,
            })
        return {
            "counts": dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
            "rows": rows,
            "native_exact": [r for r in rows if r["resolution"] == "native_exact"],
            "alias_resolved": [r for r in rows if r["resolution"] == "alias"],
            "variant_stem": [r for r in rows if r["resolution"].startswith("variant")],
            "unresolved": [r for r in rows if r["resolution"].startswith("unresolved")],
            "alias_table_entries_observed": [
                r for r in rows if r.get("alias_table_entry") or r.get("entity_card_alias_entry")
            ],
        }

    heroes = classify_form_set(scan["hero_form_games"], "hero")
    evolutions = classify_form_set(scan["evo_form_games"], "evolved")

    # --- Hero ability coverage ---
    hero_form_rows = []
    hero_card_forms: dict[str, list[dict[str, Any]]] = defaultdict(list)
    hero_card_games: Counter[str] = Counter()
    for form, count in sorted(scan["hero_form_games"].items(), key=lambda kv: (-kv[1], kv[0])):
        base_hero, card = hero_form_to_card(form, hero_subvariant_to_base, hero_base_to_card)
        spec = ability_specs.get(norm_card(card))
        row = {
            "form": form,
            "games": count,
            "base_hero_form": base_hero,
            "card": card,
            "ability_spec": bool(spec),
            "ability_id": spec.get("ability_id") if spec else None,
            "elixir_cost": spec.get("elixir_cost") if spec else None,
        }
        hero_form_rows.append(row)
        hero_card_forms[card].append(row)
        hero_card_games[card] += count

    hero_cards = []
    for card, forms_list in sorted(
        hero_card_forms.items(), key=lambda kv: (-hero_card_games[kv[0]], kv[0])
    ):
        spec = ability_specs.get(norm_card(card))
        hero_cards.append({
            "card": card,
            "games": hero_card_games[card],
            "forms": [r["form"] for r in forms_list],
            "ability_spec": bool(spec),
            "spec": spec,
            "covering_spec_key": norm_card(card) if spec else None,
        })
    heroes_with_spec = [r for r in hero_cards if r["ability_spec"]]
    heroes_without_spec = [r for r in hero_cards if not r["ability_spec"]]

    # --- Evolutions by base card ---
    evo_base_rows = []
    evo_base_games: Counter[str] = Counter()
    for form, count in sorted(scan["evo_form_games"].items(), key=lambda kv: (-kv[1], kv[0])):
        base_token, card = evo_form_to_base_card(form, evo_base_to_card)
        evo_base_games[card] += count
        evo_base_rows.append({
            "form": form,
            "games": count,
            "base_token": base_token,
            "base_card": card,
            "card_resolution": resolve_card(card),
        })
    evo_by_base_card = [
        {"base_card": card, "games": count,
         "forms": sorted(f for f, c in scan["evo_form_games"].items()
                         if evo_form_to_base_card(f, evo_base_to_card)[1] == card)}
        for card, count in sorted(evo_base_games.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    alias_observed = {
        "CARD_ALIASES": {
            k: v for k, v in sorted(card_aliases.items())
            if norm_card(k) in {norm_card(c) for c in scan["card_games"]}
        },
        "FORM_ALIASES": {
            k: v for k, v in sorted(form_aliases.items())
            if k in scan["hero_form_games"] or k in scan["evo_form_games"]
        },
        "ENTITY_CARD_ALIASES": {
            k: v for k, v in sorted(entity_card_aliases.items())
            if k in scan["hero_form_games"] or k in scan["evo_form_games"]
        },
    }

    return {
        "meta": {
            "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "matches_root": str(matches_root),
            "sessions": [p.name for p in sessions],
            "session_games": scan["per_session"],
            "games": scan["games"],
            "skipped_rows": scan["skipped_rows"],
            "firstlight_catalog": {
                "available": have_catalog,
                "tree": fl_tree,
                "specs": len(fl_catalog.get("specs") or {}) if have_catalog else 0,
                "forms": len(fl_forms),
            },
            "live_card_catalog_size": len(live_card_names),
            "bridge_tables_imported_cleanly": tables["bridge_imported_cleanly"],
            "hero_specs_imported_cleanly": tables["specs_imported_cleanly"],
            "hero_ability_spec_keys": sorted(ability_specs.keys()),
            "normalization_explained": {
                "cards": "strip spaces (normalize_card_name); native if exact FirstLight spec/summoned name; else CARD_ALIASES target if present; otherwise unresolved.",
                "forms": "emulate firstlight_bridge exact-first order: exact FirstLight form -> native_exact; ENTITY_CARD_ALIASES -> alias; FORM_ALIASES -> alias; _variant_stems (strips _EV1/Hero/subform suffixes + singular/plural) -> variant_stem; otherwise unresolved.",
                "hero_forms": "map subform to canonical *Hero via live_pool_v2 HERO_SUBVARIANT_TO_BASE (or cut at first case-insensitive 'hero' and normalize to XHero), strip 'Hero' to base card, map via HERO_BASE_TO_CARD (BarbLogBarbarian->BarbLog, Goblin->Goblins), then look up in hero_coding_v2 HERO_ABILITY_SPECS.",
                "evolutions": "strip at '_EV1' (case-insensitive), map base token via live_pool_v2 EVO_BASE_TO_CARD.",
                "hero_ability_lookup": "hero_coding_v2.normalize_card_name(card) in HERO_ABILITY_SPECS (spaces removed); observed spec keys = IceGolemite, Musketeer, Wizard.",
            },
        },
        "summary": {
            "games": scan["games"],
            "distinct_opponent_cards": len(scan["card_games"]),
            "distinct_opponent_hero_forms": len(scan["hero_form_games"]),
            "distinct_opponent_evo_forms": len(scan["evo_form_games"]),
            "cards": {
                "native": len(native_cards),
                "alias": len(alias_cards),
                "variant_stem": len(variant_cards),
                "unresolved": len(unresolved_cards),
            },
            "hero_forms": {
                "native_exact": len(heroes["native_exact"]),
                "alias_resolved": len(heroes["alias_resolved"]),
                "variant_stem": len(heroes["variant_stem"]),
                "unresolved": len(heroes["unresolved"]),
            },
            "evo_forms": {
                "native_exact": len(evolutions["native_exact"]),
                "alias_resolved": len(evolutions["alias_resolved"]),
                "variant_stem": len(evolutions["variant_stem"]),
                "unresolved": len(evolutions["unresolved"]),
            },
            "hero_cards_observed": len(hero_cards),
            "hero_cards_with_ability_spec": len(heroes_with_spec),
            "hero_cards_without_ability_spec": len(heroes_without_spec),
        },
        "opponent_cards": {
            "counts_games": dict(sorted(scan["card_games"].items(), key=lambda kv: (-kv[1], kv[0]))),
            "counts_occurrences": dict(
                sorted(scan["card_occurrences"].items(), key=lambda kv: (-kv[1], kv[0]))
            ),
            "rows": card_rows,
            "native": native_cards,
            "alias": alias_cards,
            "variant_stem": variant_cards,
            "unresolved": unresolved_cards,
            "rare_bottom20": rare_cards_bottom,
            "rare_le_2_games": [r for r in card_rows if r["games"] <= 2],
        },
        "opponent_forms": {
            "heroes": {
                "counts_games": heroes["counts"],
                "rows": heroes["rows"],
                "native_exact": heroes["native_exact"],
                "alias_resolved": heroes["alias_resolved"],
                "variant_stem": heroes["variant_stem"],
                "unresolved": heroes["unresolved"],
                "alias_table_entries_observed": heroes["alias_table_entries_observed"],
            },
            "evolutions": {
                "counts_games": evolutions["counts"],
                "rows": evolutions["rows"],
                "native_exact": evolutions["native_exact"],
                "alias_resolved": evolutions["alias_resolved"],
                "variant_stem": evolutions["variant_stem"],
                "unresolved": evolutions["unresolved"],
                "alias_table_entries_observed": evolutions["alias_table_entries_observed"],
                "by_base_card": evo_by_base_card,
                "base_rows": evo_base_rows,
            },
        },
        "hero_abilities": {
            "spec_keys": sorted(ability_specs.keys()),
            "specs": ability_specs,
            "observed_forms": hero_form_rows,
            "observed_cards": hero_cards,
            "with_spec": heroes_with_spec,
            "without_spec": heroes_without_spec,
        },
        "alias_tables_observed": alias_observed,
        "alias_tables_full_sizes": {
            "FORM_ALIASES": len(form_aliases),
            "CARD_ALIASES": len(card_aliases),
            "ENTITY_CARD_ALIASES": len(entity_card_aliases),
        },
    }


def _fmt_row(r: dict[str, Any], *cols: str) -> str:
    vals = []
    for c in cols:
        v = r.get(c)
        if v is None:
            v = ""
        if isinstance(v, list):
            v = ", ".join(str(x) for x in v)
        vals.append(str(v).replace("|", "\\|"))
    return "| " + " | ".join(vals) + " |"


def render_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    s = report["summary"]
    cards = report["opponent_cards"]
    forms = report["opponent_forms"]
    hab = report["hero_abilities"]
    lines: list[str] = []
    add = lines.append

    add("# Card / Form / Hero Ability Coverage Audit")
    add("")
    add(f"- Generated: {meta['generated_utc']}")
    add(f"- Matches root: `{meta['matches_root']}`")
    add(f"- Sessions: {len(meta['sessions'])} ({', '.join(meta['sessions'])})")
    add(f"- Games: {meta['games']} (skipped rows: {meta['skipped_rows']})")
    fl = meta["firstlight_catalog"]
    add(
        f"- FirstLight catalog: available={fl['available']} "
        f"(tree=`{fl['tree']}`, specs={fl['specs']}, forms={fl['forms']})"
    )
    add(f"- HERO_ABILITY_SPECS keys: {', '.join(meta['hero_ability_spec_keys'])}")
    add(f"- Alias table sizes: {report['alias_tables_full_sizes']}")
    add("")

    add("## Summary")
    add("")
    add("| Metric | Value |")
    add("|---|---|")
    add(f"| Games scanned | {s['games']} |")
    add(f"| Distinct opponent cards | {s['distinct_opponent_cards']} |")
    add(f"| Distinct opponent hero forms | {s['distinct_opponent_hero_forms']} |")
    add(f"| Distinct opponent evolution forms | {s['distinct_opponent_evo_forms']} |")
    add(f"| Cards native / alias / variant / unresolved | "
        f"{s['cards']['native']} / {s['cards']['alias']} / {s['cards']['variant_stem']} / {s['cards']['unresolved']} |")
    add(f"| Hero forms native_exact / alias / variant / unresolved | "
        f"{s['hero_forms']['native_exact']} / {s['hero_forms']['alias_resolved']} / "
        f"{s['hero_forms']['variant_stem']} / {s['hero_forms']['unresolved']} |")
    add(f"| Evo forms native_exact / alias / variant / unresolved | "
        f"{s['evo_forms']['native_exact']} / {s['evo_forms']['alias_resolved']} / "
        f"{s['evo_forms']['variant_stem']} / {s['evo_forms']['unresolved']} |")
    add(f"| Observed hero cards / with ability spec / without | "
        f"{s['hero_cards_observed']} / {s['hero_cards_with_ability_spec']} / "
        f"{s['hero_cards_without_ability_spec']} |")
    add("")

    add("## Hero Ability Coverage")
    add("")
    add("### Hero cards WITH HERO_ABILITY_SPECS entry")
    add("")
    if hab["with_spec"]:
        add("| Hero card | Games | Spec key | Ability ID | Elixir | Cooldown ms | Radius tiles | Forms |")
        add("|---|---|---|---|---|---|---|---|")
        for r in hab["with_spec"]:
            sp = r["spec"] or {}
            add(
                f"| {r['card']} | {r['games']} | {r['covering_spec_key']} | "
                f"{sp.get('ability_id', '')} | {sp.get('elixir_cost', '')} | "
                f"{sp.get('cooldown_ms', '')} | {sp.get('radius_tiles', '')} | "
                f"{', '.join(r['forms'])} |"
            )
    else:
        add("_None observed._")
    add("")

    add("### Heroes WITH NO ability spec (observed, missing from HERO_ABILITY_SPECS)")
    add("")
    if hab["without_spec"]:
        add("| Hero card | Games | Observed forms |")
        add("|---|---|---|")
        for r in hab["without_spec"]:
            add(f"| {r['card']} | {r['games']} | {', '.join(r['forms'])} |")
    else:
        add("_None._")
    add("")

    add("### All observed hero forms -> card mapping")
    add("")
    add("| Hero form | Games | Base hero form | Card | Ability spec? |")
    add("|---|---|---|---|---|")
    for r in hab["observed_forms"]:
        add(_fmt_row(r, "form", "games", "base_hero_form", "card", "ability_spec"))
    add("")

    add("## Alias-Resolved Forms & Cards")
    add("")
    add("### Cards resolved via CARD_ALIASES")
    add("")
    if cards["alias"]:
        add("| Card | Games | Alias target | Resolution |")
        add("|---|---|---|---|")
        for r in cards["alias"]:
            add(_fmt_row(r, "card", "games", "target", "resolution"))
    else:
        add("_None._")
    add("")

    add("### Hero forms resolved via alias table (exact FirstLight form miss)")
    add("")
    if forms["heroes"]["alias_resolved"]:
        add("| Hero form | Games | Alias table | Target |")
        add("|---|---|---|---|")
        for r in forms["heroes"]["alias_resolved"]:
            add(_fmt_row(r, "form", "games", "alias_table", "target"))
    else:
        add("_None._")
    add("")

    add("### Hero forms resolved via variant stems (programmatic `_variant_stems`)")
    add("")
    if forms["heroes"]["variant_stem"]:
        add("| Hero form | Games | Stem target | Resolution |")
        add("|---|---|---|---|")
        for r in forms["heroes"]["variant_stem"]:
            add(_fmt_row(r, "form", "games", "target", "resolution"))
    else:
        add("_None._")
    add("")

    add("### Evolution forms resolved via alias table (exact FirstLight form miss)")
    add("")
    if forms["evolutions"]["alias_resolved"]:
        add("| Evolution form | Games | Alias table | Target |")
        add("|---|---|---|---|")
        for r in forms["evolutions"]["alias_resolved"]:
            add(_fmt_row(r, "form", "games", "alias_table", "target"))
    else:
        add("_None._")
    add("")

    add("### Evolution forms resolved via variant stems")
    add("")
    if forms["evolutions"]["variant_stem"]:
        add("| Evolution form | Games | Stem target | Resolution |")
        add("|---|---|---|---|")
        for r in forms["evolutions"]["variant_stem"]:
            add(_fmt_row(r, "form", "games", "target", "resolution"))
    else:
        add("_None._")
    add("")

    add("### All observed alias table entries (even if exact native form won)")
    add("")
    for table_name, entries in report["alias_tables_observed"].items():
        add(f"- **{table_name}** ({len(entries)} observed):")
        if entries:
            for k, v in entries.items():
                add(f"  - `{k}` -> `{v}`")
        else:
            add("  - _none_")
    add("")

    add("### Unresolved cards / forms")
    add("")
    add(f"- Unresolved cards: {[r['card'] for r in cards['unresolved']] or 'none'}")
    add(f"- Unresolved hero forms: {[r['form'] for r in forms['heroes']['unresolved']] or 'none'}")
    add(f"- Unresolved evo forms: {[r['form'] for r in forms['evolutions']['unresolved']] or 'none'}")
    add("")

    add("## Rare Opponent Cards (20 rarest by game count)")
    add("")
    add("| Card | Games | Resolution | Target |")
    add("|---|---|---|---|")
    for r in cards["rare_bottom20"]:
        add(_fmt_row(r, "card", "games", "resolution", "target"))
    add("")
    add(f"Cards seen in <=2 games: {len(cards['rare_le_2_games'])}")
    add("")

    add("## Most Common Opponent Cards (top 25)")
    add("")
    add("| Card | Games | Resolution | Target |")
    add("|---|---|---|---|")
    for r in cards["rows"][:25]:
        add(_fmt_row(r, "card", "games", "resolution", "target"))
    add("")

    add("## Evolutions Observed (by base card)")
    add("")
    add("| Base card | Games | Forms |")
    add("|---|---|---|")
    for r in forms["evolutions"]["by_base_card"]:
        add(f"| {r['base_card']} | {r['games']} | {', '.join(r['forms'])} |")
    add("")

    add("## Normalization / Mapping Rules")
    add("")
    for k, v in meta["normalization_explained"].items():
        add(f"- **{k}**: {v}")
    add("")
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--matches-root",
        type=Path,
        default=DEFAULT_MATCHES_ROOT,
        help="Root directory containing session folders with index.jsonl.",
    )
    p.add_argument(
        "--sessions",
        nargs="+",
        default=None,
        help="Explicit session folder names under --matches-root.",
    )
    p.add_argument(
        "--all-sessions",
        action="store_true",
        help="Scan every session dir with index.jsonl (default: r5_live_arm1_b* + r3_ig*).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory to write coverage.json and coverage.md.",
    )
    p.add_argument(
        "--firstlight-tree",
        type=Path,
        default=None,
        help="FirstLight_CR tree for catalog extraction (auto-detected if omitted).",
    )
    p.add_argument(
        "--rare-threshold",
        type=int,
        default=2,
        help="Game-count threshold for the rare-card list (default 2).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    matches_root = args.matches_root.expanduser()
    if not matches_root.is_dir():
        print(f"error: matches root not found: {matches_root}", file=sys.stderr)
        return 2

    sessions = discover_sessions(matches_root, args.sessions, args.all_sessions)
    if not sessions:
        print(f"error: no sessions with index.jsonl found under {matches_root}", file=sys.stderr)
        return 2

    form_aliases, card_aliases, entity_card_aliases, bridge_imported = load_bridge_tables()
    variant_stems, _ = load_variant_stems()
    ability_specs, specs_imported = load_hero_ability_specs()
    hero_base_to_card, hero_subvariant_to_base, evo_base_to_card = load_live_pool_tables()
    live_card_names = load_live_card_names()

    tree = args.firstlight_tree
    if tree is None:
        candidates = [
            WORKTREE_ROOT / "refs" / "FirstLight_CR",
            matches_root.parent.parent / "refs" / "FirstLight_CR",
        ]
        tree = next((c for c in candidates if c.is_dir()), None)
    fl_catalog, fl_tree = load_firstlight_catalog(tree)

    scan = scan_sessions(sessions)
    tables = {
        "form_aliases": form_aliases,
        "card_aliases": card_aliases,
        "entity_card_aliases": entity_card_aliases,
        "variant_stems": variant_stems,
        "ability_specs": ability_specs,
        "hero_base_to_card": hero_base_to_card,
        "hero_subvariant_to_base": hero_subvariant_to_base,
        "evo_base_to_card": evo_base_to_card,
        "fl_catalog": fl_catalog,
        "fl_tree": fl_tree,
        "live_card_names": live_card_names,
        "bridge_imported_cleanly": bridge_imported,
        "specs_imported_cleanly": specs_imported,
    }
    report = build_report(matches_root, sessions, scan, tables)

    # Attach rare threshold info without changing upstream data.
    report["opponent_cards"]["rare_threshold"] = args.rare_threshold
    report["opponent_cards"]["rare_le_threshold"] = [
        r for r in report["opponent_cards"]["rows"] if r["games"] <= args.rare_threshold
    ]

    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "coverage.json"
    md_path = out_dir / "coverage.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")

    s = report["summary"]
    print(
        f"scanned {len(sessions)} sessions / {s['games']} games: "
        f"{s['distinct_opponent_cards']} cards "
        f"(native {s['cards']['native']}, alias {s['cards']['alias']}, unresolved {s['cards']['unresolved']}), "
        f"{s['distinct_opponent_hero_forms']} hero forms, "
        f"{s['distinct_opponent_evo_forms']} evo forms; "
        f"hero cards with spec {s['hero_cards_with_ability_spec']}/{s['hero_cards_observed']}"
    )
    print(f"json: {json_path}")
    print(f"md:   {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
