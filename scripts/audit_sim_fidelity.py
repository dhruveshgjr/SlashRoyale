#!/usr/bin/env python3
"""Sim-to-real fidelity audit: observed live cards/forms vs sim + bridge data.

Fast, CPU-only, read-only audit that combines:

* observed opponent cards / hero forms / evolutions from
  ``scripts/audit_card_ability_coverage.py`` (reuses the main repo's cached
  ``artifacts/path_a/card_coverage/coverage.json`` when present, otherwise
  regenerates it into the worktree),
* presence in royalesim's embedded 16.635 card data
  (``EMBEDDED_CARDS_160635007_20261103_JSON``) and/or ``Names.live()``,
* hero ability coverage in ``hog26.hero_coding_v2``
  (``HERO_ABILITY_SPECS`` / ``UNSUPPORTED_HERO_ABILITIES``), cross-checked
  field-by-field against the engine's ability blocks,
* bridge resolution through ``hog26.firstlight_bridge``
  (``CARD_ALIASES`` / ``FORM_ALIASES`` / ``ENTITY_CARD_ALIASES`` and
  ``_variant_stems``), with native vs alias vs variant-stem vs unresolved
  counts and explicit alias-table entries observed,
* key sim/live flag defaults from ``hog26/live_pool_eval.py`` and
  ``hog26/firstlight_bridge_v2.py`` (``hero_coding``, ``snowstorm``,
  opponent bridge ``enable_hero_abilities``).

Writes ``sim_fidelity.json`` and ``sim_fidelity.md`` under
``artifacts/path_a/sim_fidelity/`` (relative to the worktree root) with
counts, a gap list, and PASS/FAIL checks for:

1. all observed cards/forms resolvable,
2. all observed hero abilities specified or explicitly unsupported,
3. no silent unresolved.

No production defaults are modified and no live play / ADB / GPU is used.
"""

from __future__ import annotations

import argparse
import ast
import datetime as _dt
import importlib.util
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

WORKTREE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKTREE_ROOT))

MAIN_REPO_ROOT = Path("/Users/dhruveshgujar/Desktop/Slash_royale")
MAIN_COVERAGE_JSON = MAIN_REPO_ROOT / "artifacts" / "path_a" / "card_coverage" / "coverage.json"
WORKTREE_COVERAGE_JSON = WORKTREE_ROOT / "artifacts" / "path_a" / "card_coverage" / "coverage.json"
DEFAULT_OUT_DIR = WORKTREE_ROOT / "artifacts" / "path_a" / "sim_fidelity"


def _load_acc_module():
    """Load scripts/audit_card_ability_coverage.py without needing a package."""
    path = Path(__file__).resolve().with_name("audit_card_ability_coverage.py")
    spec = importlib.util.spec_from_file_location("audit_card_ability_coverage", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ACC = _load_acc_module()


# ---------------------------------------------------------------------------
# Coverage loading (reuse main repo cache or regenerate into worktree)


def load_coverage(
    *,
    coverage_json: Path | None = None,
    matches_root: Path | None = None,
    out_dir: Path | None = None,
) -> tuple[dict[str, Any], str, bool]:
    """Return (coverage_dict, source_path, regenerated)."""
    candidates: list[Path] = []
    if coverage_json is not None:
        candidates.append(Path(coverage_json))
    candidates.extend([MAIN_COVERAGE_JSON, WORKTREE_COVERAGE_JSON])
    for path in candidates:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "opponent_cards" in data:
                    return data, str(path), False
            except Exception:
                continue

    cov_out = out_dir or WORKTREE_COVERAGE_JSON.parent
    cmd = [
        sys.executable,
        str(WORKTREE_ROOT / "scripts" / "audit_card_ability_coverage.py"),
        "--out-dir",
        str(cov_out),
    ]
    if matches_root is not None:
        cmd.extend(["--matches-root", str(matches_root)])
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    path = cov_out / "coverage.json"
    return json.loads(path.read_text(encoding="utf-8")), str(path), True


# ---------------------------------------------------------------------------
# Engine 16.635 data + Names.live()


def _collect_names(obj: Any, keys: set[str], vals: set[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k))
            _collect_names(v, keys, vals)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_names(v, keys, vals)
    elif isinstance(obj, str):
        vals.add(obj)


def load_engine_data() -> dict[str, Any]:
    import royalesim

    raw = getattr(royalesim, "EMBEDDED_CARDS_160635007_20261103_JSON", None)
    data = json.loads(raw) if isinstance(raw, str) else (raw or {})
    cards = data.get("cards") or []
    card_names = {str(c.get("name")) for c in cards if c.get("name")}
    unit_names = {str(k) for k in (data.get("units") or {}).keys()}
    hero_forms = data.get("hero_forms") or []
    hero_form_names: set[str] = set()
    for h in hero_forms:
        if h.get("name"):
            hero_form_names.add(str(h["name"]))
        if h.get("summon_character"):
            hero_form_names.add(str(h["summon_character"]))
    evo_names: set[str] = set()
    for e in data.get("evolutions") or []:
        if e.get("name"):
            evo_names.add(str(e["name"]))
        if e.get("summon_character"):
            evo_names.add(str(e["summon_character"]))
    keys: set[str] = set()
    vals: set[str] = set()
    _collect_names(data, keys, vals)
    name_universe = keys | vals

    live = None
    try:
        from royaleviser.model import Names

        live = Names.live()
    except Exception:
        live = None

    return {
        "raw": raw,
        "data": data,
        "embedded_cards": card_names,
        "unit_names": unit_names,
        "hero_form_names": hero_form_names,
        "evo_names": evo_names,
        "name_universe": name_universe,
        "names_live": live,
        "counts": {
            "cards": len(card_names),
            "units": len(unit_names),
            "hero_forms": len(hero_forms),
            "evolutions": len(data.get("evolutions") or []),
            "name_universe": len(name_universe),
        },
    }


def names_live_has(engine: dict[str, Any], name: str) -> bool:
    live = engine.get("names_live")
    if live is None:
        return False
    try:
        return live.id_of(str(name)) is not None
    except Exception:
        return False


def engine_presence(engine: dict[str, Any], name: str, *, is_card: bool) -> dict[str, Any]:
    in_cards = name in engine["embedded_cards"]
    in_universe = name in engine["name_universe"]
    live = names_live_has(engine, name)
    return {
        "in_embedded_cards": in_cards,
        "in_embedded_data": in_universe,
        "in_names_live": live,
        "present": (in_cards if is_card else in_universe) or live,
    }


def engine_hero_abilities(engine: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Normalized hero card name -> engine ability block (16.635 card data)."""
    data = engine["data"]
    out: dict[str, dict[str, Any]] = {}
    for hero in data.get("hero_forms") or []:
        ability = hero.get("ability")
        if not ability:
            continue
        name = str(hero.get("form_of") or "").replace(" ", "")
        if name:
            out[name] = ability
    for card in data.get("cards") or []:
        ability = card.get("ability")
        if not ability:
            continue
        name = str(card.get("name") or "").replace(" ", "")
        if name:
            out[name] = ability
    return out


# ---------------------------------------------------------------------------
# Bridge tables


def load_bridge_tables() -> dict[str, Any]:
    from hog26 import firstlight_bridge as fb

    return {
        "form_aliases": dict(fb.FORM_ALIASES),
        "card_aliases": dict(fb.CARD_ALIASES),
        "entity_card_aliases": dict(fb.ENTITY_CARD_ALIASES),
        "variant_stems": fb._variant_stems,
        "is_visual_dummy": fb._is_visual_dummy,
    }


# ---------------------------------------------------------------------------
# Ability spec cross-check


def _spec_fields(spec: Any) -> dict[str, Any]:
    if isinstance(spec, dict):
        return {
            "card_name": spec.get("card_name"),
            "ability_id": spec.get("ability_id"),
            "elixir_cost": spec.get("elixir_cost"),
            "cooldown_ms": spec.get("cooldown_ms"),
            "max_charges": spec.get("max_charges"),
            "single_use": spec.get("single_use"),
        }
    return {
        "card_name": getattr(spec, "card_name", None),
        "ability_id": getattr(spec, "ability_id", None),
        "elixir_cost": getattr(spec, "elixir_cost", None),
        "cooldown_ms": getattr(spec, "cooldown_ms", None),
        "max_charges": getattr(spec, "max_charges", None),
        "single_use": getattr(spec, "single_use", None),
    }


def crosscheck_ability_specs(
    specs: dict[str, Any],
    unsupported: dict[str, str],
    engine_abilities: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    specs_norm = {str(k).replace(" ", ""): v for k, v in specs.items()}
    unsupported_norm = {str(k).replace(" ", ""): v for k, v in unsupported.items()}
    engine_keys = set(engine_abilities)

    spec_keys = set(specs_norm)
    unsupported_keys = set(unsupported_norm)
    missing = sorted(engine_keys - spec_keys - unsupported_keys)
    unknown = sorted((spec_keys | unsupported_keys) - engine_keys)
    overlap = sorted(spec_keys & unsupported_keys)
    bad_reasons = sorted(
        k for k, v in unsupported_norm.items() if not (isinstance(v, str) and v.strip())
    )
    mismatches: list[dict[str, Any]] = []
    for name in sorted(spec_keys & engine_keys):
        fields = _spec_fields(specs_norm[name])
        ab = engine_abilities[name]
        expected = {
            "ability_id": str(ab.get("name")),
            "elixir_cost": float(ab.get("mana_cost")),
            "max_charges": int(ab.get("max_charges")),
            "cooldown_ms": int(ab.get("cooldown_ms") or 0),
            "single_use": (
                int(ab.get("max_charges")) == 1 and ab.get("cooldown_ms") is None
            ),
        }
        for key, exp in expected.items():
            got = fields.get(key)
            ok = False
            if key == "elixir_cost":
                try:
                    ok = abs(float(got) - exp) < 1e-9
                except (TypeError, ValueError):
                    ok = False
            elif key in ("max_charges", "cooldown_ms"):
                try:
                    ok = int(got) == exp
                except (TypeError, ValueError):
                    ok = False
            elif key == "single_use":
                ok = bool(got) is bool(exp)
            else:
                ok = str(got) == exp
            if not ok:
                mismatches.append({
                    "name": name,
                    "field": key,
                    "expected": exp,
                    "actual": got,
                })
    return {
        "engine_ability_count": len(engine_keys),
        "engine_ability_names": sorted(engine_keys),
        "spec_count": len(spec_keys),
        "unsupported_count": len(unsupported_keys),
        "unsupported_with_reason": sorted(
            k for k, v in unsupported_norm.items() if isinstance(v, str) and v.strip()
        ),
        "unsupported_reasons": dict(sorted(unsupported_norm.items())),
        "missing_from_specs_and_unsupported": missing,
        "unknown_not_in_engine": unknown,
        "overlap_spec_and_unsupported": overlap,
        "unsupported_missing_reason": bad_reasons,
        "field_mismatches": mismatches,
        "ok": not (missing or unknown or overlap or bad_reasons or mismatches),
    }


# ---------------------------------------------------------------------------
# Flag / default extraction from source (no heavy imports)


def _parse_source(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _literal(node: ast.AST) -> Any:
    try:
        return ast.literal_eval(node)
    except Exception:
        try:
            return ast.unparse(node)
        except Exception:
            return None


def _function_node(tree: ast.Module, name: str, class_name: str | None = None):
    containers: list[ast.AST] = [tree]
    if class_name is not None:
        containers = [
            n for n in ast.walk(tree)
            if isinstance(n, ast.ClassDef) and n.name == class_name
        ]
        if not containers:
            return None
    for container in containers:
        body = getattr(container, "body", [])
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                return node
    return None


def _function_defaults(tree: ast.Module, name: str, class_name: str | None = None) -> dict[str, Any]:
    node = _function_node(tree, name, class_name)
    if node is None:
        return {}
    args = node.args
    out: dict[str, Any] = {}
    pos = list(args.posonlyargs) + list(args.args)
    if args.defaults:
        for arg, default in zip(pos[-len(args.defaults):], args.defaults):
            out[arg.arg] = _literal(default)
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        if default is not None:
            out[arg.arg] = _literal(default)
    return out


def _find_assign_calls(tree: ast.Module, target_name: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id == target_name and isinstance(node.value, ast.Call):
                func = node.value.func
                call_name = (
                    func.id if isinstance(func, ast.Name)
                    else func.attr if isinstance(func, ast.Attribute)
                    else None
                )
                kwargs = {kw.arg: _literal(kw.value) for kw in node.value.keywords if kw.arg}
                out.append({
                    "func": call_name,
                    "keywords": kwargs,
                    "keyword_names": [kw.arg for kw in node.value.keywords if kw.arg],
                    "lineno": node.lineno,
                })
    return sorted(out, key=lambda c: c["lineno"])


def _extract_argparse_defaults(tree: ast.Module) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr != "add_argument" or not node.args:
            continue
        flag = _literal(node.args[0])
        if not isinstance(flag, str):
            continue
        kw = {k.arg: _literal(k.value) for k in node.keywords if k.arg}
        if "default" in kw or "choices" in kw:
            out[flag] = {
                "default": kw.get("default"),
                "choices": kw.get("choices"),
            }
    return out


def _extract_dict_literal_keys(node: ast.AST | None, keys: tuple[str, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(node, ast.Dict):
        for k_node, v_node in zip(node.keys, node.values):
            key = _literal(k_node) if k_node is not None else None
            if isinstance(key, str) and key in keys:
                out[key] = _literal(v_node)
    return out


def _extract_build_task_defaults(tree: ast.Module) -> dict[str, Any]:
    node = _function_node(tree, "_build_task")
    if node is None:
        return {}
    for child in ast.walk(node):
        if isinstance(child, ast.Return):
            found = _extract_dict_literal_keys(
                child.value,
                ("hero_coding", "enable_hero_abilities", "snowstorm"),
            )
            if found:
                return found
    return {}


def _kwargs_suppression_values(tree: ast.Module) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Subscript):
            continue
        base = target.value
        if not (isinstance(base, ast.Name) and base.id == "kwargs"):
            continue
        key = _literal(target.slice)
        if isinstance(key, str):
            out.setdefault(key, []).append(_literal(node.value))
    return out


def extract_flags() -> dict[str, Any]:
    live_path = WORKTREE_ROOT / "hog26" / "live_pool_eval.py"
    v2_path = WORKTREE_ROOT / "hog26" / "firstlight_bridge_v2.py"
    fb_path = WORKTREE_ROOT / "hog26" / "firstlight_bridge.py"

    live_tree = _parse_source(live_path)
    v2_tree = _parse_source(v2_path)
    fb_tree = _parse_source(fb_path)

    live_build = _extract_build_task_defaults(live_tree)
    live_args = _extract_argparse_defaults(live_tree)
    opp_calls = _find_assign_calls(live_tree, "opp")
    me_calls = _find_assign_calls(live_tree, "me")
    live_opp_call = next((c for c in opp_calls if c["func"] == "FirstLightBridge"), None)
    live_me_call = next(
        (
            c
            for c in me_calls
            if c["keywords"].get("hero_coding") == "off"
            or "enable_hero_abilities" in c["keywords"]
        ),
        me_calls[0] if me_calls else None,
    )

    fb_defaults = _function_defaults(fb_tree, "__init__", class_name="FirstLightBridge")
    fb_hero_coding_default = fb_defaults.get("hero_coding", False)
    fb_hc_norm = "off" if fb_hero_coding_default in (False, "off", "", None) else str(fb_hero_coding_default)
    fb_enable_default = bool(fb_defaults.get("enable_hero_abilities", False))

    opp_explicit_enable = (
        live_opp_call["keywords"].get("enable_hero_abilities")
        if live_opp_call and "enable_hero_abilities" in live_opp_call["keywords"]
        else None
    )
    opp_enable = bool(opp_explicit_enable) if opp_explicit_enable is not None else fb_enable_default

    v2_init_defaults = _function_defaults(v2_tree, "__init__", class_name="FirstLightBridgeV2")
    v2_synced_defaults = _function_defaults(v2_tree, "__init__", class_name="SyncedFirstLightBridgeV2")
    v2_mixin_defaults = _function_defaults(v2_tree, "_init_v2_state", class_name="HeroCodingV2Mixin")
    v2_make_defaults = _function_defaults(v2_tree, "make_inprocess_bridge_v2")
    suppressed = _kwargs_suppression_values(v2_tree)
    forced_unique = {
        k: list(dict.fromkeys(v)) for k, v in suppressed.items()
    }

    opp_gap = not opp_enable
    flags = {
        "live_pool_eval": {
            "source": str(live_path),
            "_build_task_defaults": live_build,
            "argparse_defaults": live_args,
            "hero_coding_default": live_build.get(
                "hero_coding",
                (live_args.get("--hero-coding") or {}).get("default", "off"),
            ),
            "snowstorm_default": (live_args.get("--snowstorm") or {}).get("default", "off"),
            "cli_hero_coding_default": (live_args.get("--hero-coding") or {}).get("default"),
            "cli_snowstorm_default": (live_args.get("--snowstorm") or {}).get("default"),
            "opponent_bridge": live_opp_call,
            "opponent_bridge_enable_hero_abilities": opp_enable,
            "opponent_bridge_sets_enable_hero_abilities": "enable_hero_abilities" in (
                (live_opp_call or {}).get("keyword_names") or []
            ),
            "opponent_bridge_hero_abilities_gap": opp_gap,
            "our_me_bridge_calls": me_calls,
            "our_legacy_bridge_fallback": live_me_call,
            "our_legacy_bridge_enable_hero_abilities": (
                (live_me_call or {}).get("keywords", {}).get("enable_hero_abilities")
            ),
        },
        "firstlight_bridge_v2": {
            "source": str(v2_path),
            "stage3_hero_coding_default": v2_init_defaults.get(
                "stage3_hero_coding", v2_mixin_defaults.get("stage3_hero_coding")
            ),
            "snowstorm_default": v2_init_defaults.get(
                "snowstorm", v2_mixin_defaults.get("snowstorm")
            ),
            "synced_stage3_hero_coding_default": v2_synced_defaults.get("stage3_hero_coding"),
            "synced_snowstorm_default": v2_synced_defaults.get("snowstorm"),
            "inprocess_stage3_hero_coding_default": v2_make_defaults.get("stage3_hero_coding"),
            "inprocess_snowstorm_default": v2_make_defaults.get("snowstorm"),
            "mixin_defaults": v2_mixin_defaults,
            "init_defaults": v2_init_defaults,
            "parent_kwargs_forced": {
                "hero_coding": forced_unique.get("hero_coding"),
                "enable_hero_abilities": forced_unique.get("enable_hero_abilities"),
            },
        },
        "firstlight_bridge": {
            "source": str(fb_path),
            "init_defaults": fb_defaults,
            "hero_coding_default": fb_hero_coding_default,
            "hero_coding_default_normalized": fb_hc_norm,
            "enable_hero_abilities_default": fb_enable_default,
        },
    }
    return flags


# ---------------------------------------------------------------------------
# Report construction


def _is_resolved(resolution: Any) -> bool:
    return isinstance(resolution, str) and resolution.startswith(("native", "alias", "variant_stem"))


def _resolution_mechanism(row: dict[str, Any], kind: str) -> dict[str, Any]:
    res = str(row.get("resolution") or "")
    table = row.get("alias_table")
    if res.startswith("alias"):
        if not table:
            table = "CARD_ALIASES" if kind == "card" else "FORM_ALIASES"
        explicit = table in ("CARD_ALIASES", "FORM_ALIASES", "ENTITY_CARD_ALIASES")
        return {
            "mechanism": table,
            "explicit": explicit,
            "alias_table": table,
            "target": row.get("target"),
        }
    if res.startswith("variant_stem"):
        return {
            "mechanism": "_variant_stems",
            "explicit": True,
            "alias_table": None,
            "target": row.get("target"),
        }
    if res.startswith("native"):
        return {
            "mechanism": "native",
            "explicit": True,
            "alias_table": None,
            "target": row.get("target"),
        }
    return {
        "mechanism": res or "unresolved",
        "explicit": False,
        "alias_table": None,
        "target": row.get("target"),
    }


def _augment_rows(
    rows: list[dict[str, Any]],
    *,
    kind: str,
    engine: dict[str, Any],
    bridge: dict[str, Any],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    form_aliases = bridge["form_aliases"]
    card_aliases = bridge["card_aliases"]
    entity_aliases = bridge["entity_card_aliases"]
    for raw in rows:
        name = str(raw.get("card") or raw.get("form") or "")
        pres = engine_presence(engine, name, is_card=(kind == "card"))
        mech = _resolution_mechanism(raw, kind)
        alias_table_entry = raw.get("alias_table_entry")
        entity_entry = raw.get("entity_card_alias_entry")
        live_table_value = None
        live_table_name = None
        if kind == "card" and name in card_aliases:
            live_table_name, live_table_value = "CARD_ALIASES", card_aliases[name]
        elif kind != "card":
            if name in entity_aliases:
                live_table_name, live_table_value = "ENTITY_CARD_ALIASES", entity_aliases[name]
            elif name in form_aliases:
                live_table_name, live_table_value = "FORM_ALIASES", form_aliases[name]
        row = {
            **raw,
            "name": name,
            "engine_presence": pres,
            "resolvable": _is_resolved(raw.get("resolution")),
            "resolution_mechanism": mech["mechanism"],
            "resolution_explicit": bool(mech["explicit"]),
            "alias_used": str(raw.get("resolution") or "").startswith(("alias", "variant_stem")),
            "alias_table_entry_observed": bool(alias_table_entry or entity_entry or live_table_name),
            "live_table_entry": (
                {"table": live_table_name, "target": live_table_value}
                if live_table_name
                else None
            ),
            "visual_dummy": bool(bridge["is_visual_dummy"](name)),
        }
        out.append(row)
    return out


def build_report(
    coverage: dict[str, Any],
    *,
    coverage_source: str,
    coverage_regenerated: bool,
) -> dict[str, Any]:
    from hog26 import hero_coding_v2 as hc

    engine = load_engine_data()
    bridge = load_bridge_tables()
    ability_engine = engine_hero_abilities(engine)
    crosscheck = crosscheck_ability_specs(
        hc.HERO_ABILITY_SPECS,
        hc.UNSUPPORTED_HERO_ABILITIES,
        ability_engine,
    )
    hero_base_to_card, hero_subvariant_to_base, evo_base_to_card = ACC.load_live_pool_tables()

    # --- Cards ---
    raw_card_rows = list((coverage.get("opponent_cards") or {}).get("rows") or [])
    card_rows = _augment_rows(raw_card_rows, kind="card", engine=engine, bridge=bridge)

    # --- Hero forms ---
    raw_hero_rows = list(
        ((coverage.get("opponent_forms") or {}).get("heroes") or {}).get("rows") or []
    )
    hero_rows = _augment_rows(raw_hero_rows, kind="hero_form", engine=engine, bridge=bridge)

    # --- Evo forms ---
    raw_evo_rows = list(
        ((coverage.get("opponent_forms") or {}).get("evolutions") or {}).get("rows") or []
    )
    evo_rows = _augment_rows(raw_evo_rows, kind="evo_form", engine=engine, bridge=bridge)
    evo_base_rows: list[dict[str, Any]] = []
    for raw in raw_evo_rows:
        form = str(raw.get("form") or "")
        base_token, base_card = ACC.evo_form_to_base_card(form, evo_base_to_card)
        pres = engine_presence(engine, base_card, is_card=True)
        evo_base_rows.append({
            "form": form,
            "base_token": base_token,
            "base_card": base_card,
            "games": raw.get("games"),
            "base_card_engine_presence": pres,
            "base_card_resolvable": pres["present"],
        })

    # --- Hero ability coverage (recomputed against current specs/unsupported) ---
    hero_form_counts = (
        ((coverage.get("opponent_forms") or {}).get("heroes") or {}).get("counts_games")
        or {}
    )
    card_counts = (coverage.get("opponent_cards") or {}).get("counts_games") or {}
    observed_hero_cards: dict[str, dict[str, Any]] = {}
    hero_form_card_rows: list[dict[str, Any]] = []
    for form, games in hero_form_counts.items():
        base_hero, card = ACC.hero_form_to_card(
            str(form), hero_subvariant_to_base, hero_base_to_card
        )
        norm_card = hc.normalize_card_name(card)
        spec = hc.HERO_ABILITY_SPECS.get(norm_card)
        unsupported_reason = hc.UNSUPPORTED_HERO_ABILITIES.get(norm_card)
        status = (
            "spec"
            if spec is not None
            else "unsupported"
            if unsupported_reason
            else "missing"
        )
        row = {
            "form": form,
            "games": games,
            "base_hero_form": base_hero,
            "card": card,
            "normalized_card": norm_card,
            "status": status,
            "ability_id": getattr(spec, "ability_id", None),
            "elixir_cost": getattr(spec, "elixir_cost", None),
            "unsupported_reason": unsupported_reason,
        }
        hero_form_card_rows.append(row)
        entry = observed_hero_cards.setdefault(
            norm_card,
            {
                "card": norm_card,
                "games": 0,
                "forms": [],
                "sources": [],
                "status": status,
                "ability_id": row["ability_id"],
                "elixir_cost": row["elixir_cost"],
                "unsupported_reason": unsupported_reason,
            },
        )
        entry["games"] += int(games or 0)
        if form not in entry["forms"]:
            entry["forms"].append(form)
        if "hero_form" not in entry["sources"]:
            entry["sources"].append("hero_form")

    engine_ability_names = set(ability_engine)
    for card, games in card_counts.items():
        norm = hc.normalize_card_name(card)
        if norm not in engine_ability_names:
            continue
        spec = hc.HERO_ABILITY_SPECS.get(norm)
        unsupported_reason = hc.UNSUPPORTED_HERO_ABILITIES.get(norm)
        status = (
            "spec"
            if spec is not None
            else "unsupported"
            if unsupported_reason
            else "missing"
        )
        entry = observed_hero_cards.setdefault(
            norm,
            {
                "card": norm,
                "games": 0,
                "forms": [],
                "sources": [],
                "status": status,
                "ability_id": getattr(spec, "ability_id", None),
                "elixir_cost": getattr(spec, "elixir_cost", None),
                "unsupported_reason": unsupported_reason,
            },
        )
        entry["games"] += int(games or 0)
        if "opponent_deck_card" not in entry["sources"]:
            entry["sources"].append("opponent_deck_card")

    hero_cards_sorted = sorted(
        observed_hero_cards.values(), key=lambda r: (-r["games"], r["card"])
    )
    with_spec = [r for r in hero_cards_sorted if r["status"] == "spec"]
    unsupported_observed = [r for r in hero_cards_sorted if r["status"] == "unsupported"]
    missing_observed = [r for r in hero_cards_sorted if r["status"] == "missing"]

    # --- Alias table entries observed (even when exact native form wins) ---
    alias_entries_observed: dict[str, dict[str, str]] = {
        "CARD_ALIASES": {},
        "FORM_ALIASES": {},
        "ENTITY_CARD_ALIASES": {},
    }
    for row in card_rows:
        live_entry = row.get("live_table_entry")
        if live_entry and live_entry["table"] == "CARD_ALIASES":
            alias_entries_observed["CARD_ALIASES"][row["name"]] = str(live_entry["target"])
    for row in hero_rows + evo_rows:
        live_entry = row.get("live_table_entry")
        if live_entry and live_entry["table"] in alias_entries_observed:
            alias_entries_observed[live_entry["table"]][row["name"]] = str(live_entry["target"])
        if row.get("alias_table_entry"):
            alias_entries_observed["FORM_ALIASES"].setdefault(
                row["name"], str(row["alias_table_entry"])
            )
        if row.get("entity_card_alias_entry"):
            alias_entries_observed["ENTITY_CARD_ALIASES"].setdefault(
                row["name"], str(row["entity_card_alias_entry"])
            )
    alias_entries_observed = {
        k: dict(sorted(v.items())) for k, v in alias_entries_observed.items()
    }

    flags = extract_flags()

    # --- Checks ---
    all_card_rows = card_rows
    all_form_rows = hero_rows + evo_rows
    unresolved_cards = [r for r in card_rows if not r["resolvable"]]
    unresolved_heroes = [r for r in hero_rows if not r["resolvable"]]
    unresolved_evos = [r for r in evo_rows if not r["resolvable"]]
    unresolved_evobase = [r for r in evo_base_rows if not r["base_card_resolvable"]]
    unresolved_all = {
        "cards": [r["name"] for r in unresolved_cards],
        "hero_forms": [r["name"] for r in unresolved_heroes],
        "evo_forms": [r["name"] for r in unresolved_evos],
        "evo_base_cards": [r["base_card"] for r in unresolved_evobase],
    }

    non_native_without_mechanism = [
        {"kind": "card", "name": r["name"], "resolution": r.get("resolution")}
        for r in card_rows
        if r["alias_used"] and not r["resolution_explicit"]
    ] + [
        {"kind": "form", "name": r["name"], "resolution": r.get("resolution")}
        for r in hero_rows + evo_rows
        if r["alias_used"] and not r["resolution_explicit"]
    ]

    check_resolvable = {
        "passed": not (
            unresolved_cards or unresolved_heroes or unresolved_evos or unresolved_evobase
        ),
        "details": unresolved_all,
    }
    check_abilities = {
        "passed": bool(
            not missing_observed
            and not crosscheck["missing_from_specs_and_unsupported"]
            and not crosscheck["overlap_spec_and_unsupported"]
            and not crosscheck["unknown_not_in_engine"]
            and not crosscheck["field_mismatches"]
        ),
        "details": {
            "observed_hero_cards_missing": [r["card"] for r in missing_observed],
            "engine_missing_from_specs_and_unsupported": crosscheck[
                "missing_from_specs_and_unsupported"
            ],
            "crosscheck_ok": crosscheck["ok"],
        },
    }
    check_no_silent = {
        "passed": bool(
            not any(unresolved_all.values())
            and not non_native_without_mechanism
            and not missing_observed
            and not crosscheck["missing_from_specs_and_unsupported"]
        ),
        "details": {
            "unresolved": unresolved_all,
            "non_native_without_explicit_mechanism": non_native_without_mechanism,
            "observed_ability_missing": [r["card"] for r in missing_observed],
            "engine_ability_missing": crosscheck["missing_from_specs_and_unsupported"],
        },
    }
    checks = {
        "all_observed_cards_forms_resolvable": {
            "status": "PASS" if check_resolvable["passed"] else "FAIL",
            **check_resolvable,
        },
        "all_observed_hero_abilities_specified_or_unsupported": {
            "status": "PASS" if check_abilities["passed"] else "FAIL",
            **check_abilities,
        },
        "no_silent_unresolved": {
            "status": "PASS" if check_no_silent["passed"] else "FAIL",
            **check_no_silent,
        },
    }
    overall = "PASS" if all(c["passed"] for c in checks.values()) else "FAIL"

    # --- Gaps ---
    gaps: list[dict[str, Any]] = []

    def add_gap(gid: str, severity: str, category: str, detail: str, **extra: Any) -> None:
        gaps.append({
            "id": gid,
            "severity": severity,
            "category": category,
            "detail": detail,
            **extra,
        })

    live_flags = flags["live_pool_eval"]
    if live_flags["hero_coding_default"] != "on":
        add_gap(
            "flag_live_pool_eval_hero_coding_off",
            "medium",
            "flag",
            f"live_pool_eval hero_coding default is {live_flags['hero_coding_default']!r}; "
            "corrected Stage-3 hero/evo coding only activates with --hero-coding on.",
            default=live_flags["hero_coding_default"],
        )
    if live_flags["snowstorm_default"] != "on":
        add_gap(
            "flag_live_pool_eval_snowstorm_off",
            "medium",
            "flag",
            f"live_pool_eval snowstorm default is {live_flags['snowstorm_default']!r}; "
            "Snowstorm ability synthesis is opt-in via --snowstorm on.",
            default=live_flags["snowstorm_default"],
        )
    if live_flags["opponent_bridge_hero_abilities_gap"]:
        add_gap(
            "opponent_bridge_enable_hero_abilities_disabled",
            "high",
            "flag",
            "live_pool_eval constructs the opponent FirstLightBridge without "
            "enable_hero_abilities=True (default False), so opponent hero abilities "
            "are not modeled in sim while live opponents can cast them.",
            opponent_bridge_enable_hero_abilities=live_flags[
                "opponent_bridge_enable_hero_abilities"
            ],
        )
    v2_flags = flags["firstlight_bridge_v2"]
    if v2_flags["stage3_hero_coding_default"] != "on" or v2_flags["snowstorm_default"] != "on":
        add_gap(
            "flag_firstlight_bridge_v2_defaults_off",
            "medium",
            "flag",
            f"firstlight_bridge_v2 defaults stage3_hero_coding="
            f"{v2_flags['stage3_hero_coding_default']!r}, snowstorm="
            f"{v2_flags['snowstorm_default']!r}.",
            stage3_hero_coding_default=v2_flags["stage3_hero_coding_default"],
            snowstorm_default=v2_flags["snowstorm_default"],
        )
    if flags["firstlight_bridge"]["hero_coding_default_normalized"] != "on":
        add_gap(
            "flag_firstlight_bridge_hero_coding_off",
            "low",
            "flag",
            "FirstLightBridge constructor defaults hero_coding=False (normalized 'off') "
            "and enable_hero_abilities=False.",
            hero_coding_default=flags["firstlight_bridge"]["hero_coding_default"],
            enable_hero_abilities_default=flags["firstlight_bridge"][
                "enable_hero_abilities_default"
            ],
        )

    for kind_label, rows in (
        ("card", card_rows),
        ("hero_form", hero_rows),
        ("evo_form", evo_rows),
    ):
        for r in rows:
            if not r["resolvable"]:
                add_gap(
                    f"unresolved_{kind_label}_{r['name']}",
                    "critical",
                    "unresolved",
                    f"Observed {kind_label} {r['name']!r} did not resolve "
                    f"(resolution={r.get('resolution')!r}).",
                    resolution=r.get("resolution"),
                )
            elif str(r.get("resolution")).startswith("alias"):
                add_gap(
                    f"alias_{kind_label}_{r['name']}",
                    "low",
                    "alias",
                    f"Observed {kind_label} {r['name']!r} resolves via "
                    f"{r.get('resolution_mechanism')} -> {r.get('target')!r} "
                    "(approximation, not a native FirstLight match).",
                    table=r.get("resolution_mechanism"),
                    target=r.get("target"),
                    games=r.get("games"),
                )
            elif str(r.get("resolution")).startswith("variant_stem"):
                add_gap(
                    f"variant_stem_{kind_label}_{r['name']}",
                    "low",
                    "alias",
                    f"Observed {kind_label} {r['name']!r} resolves implicitly via "
                    f"_variant_stems -> {r.get('target')!r} (no alias table entry).",
                    mechanism="_variant_stems",
                    target=r.get("target"),
                    games=r.get("games"),
                )

    for r in card_rows + hero_rows + evo_rows:
        if not r["engine_presence"]["present"]:
            add_gap(
                f"engine_absent_{r['name']}",
                "medium" if not r["visual_dummy"] else "info",
                "engine_data",
                f"Observed {r['name']!r} is absent from embedded 16.635 card data and "
                "Names.live()"
                + (
                    "; it is a live-only visual dummy prop filtered by _is_visual_dummy."
                    if r["visual_dummy"]
                    else "."
                ),
                visual_dummy=r["visual_dummy"],
                bridge_resolution=r.get("resolution"),
                bridge_target=r.get("target"),
            )

    for r in unsupported_observed:
        add_gap(
            f"unsupported_ability_{r['card']}",
            "medium",
            "unsupported_ability",
            f"Observed hero card {r['card']!r} has an explicitly unsupported ability: "
            f"{r['unsupported_reason']}",
            reason=r["unsupported_reason"],
            games=r["games"],
            sources=r["sources"],
        )
    for r in missing_observed:
        add_gap(
            f"missing_ability_{r['card']}",
            "critical",
            "unsupported_ability",
            f"Observed hero card {r['card']!r} has neither a HeroAbilitySpec nor an "
            "explicit UNSUPPORTED_HERO_ABILITIES reason.",
            games=r["games"],
            sources=r["sources"],
        )

    # --- Counts / summary ---
    def _resolution_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        return {
            "native": sum(1 for r in rows if r.get("resolution") in ("native", "native_exact")),
            "native_other": sum(
                1
                for r in rows
                if str(r.get("resolution")).startswith("native")
                and r.get("resolution") not in ("native", "native_exact")
            ),
            "alias": sum(1 for r in rows if str(r.get("resolution")).startswith("alias")),
            "variant_stem": sum(
                1 for r in rows if str(r.get("resolution")).startswith("variant_stem")
            ),
            "unresolved": sum(1 for r in rows if not r["resolvable"]),
            "engine_present": sum(1 for r in rows if r["engine_presence"]["present"]),
            "engine_absent": sum(1 for r in rows if not r["engine_presence"]["present"]),
            "alias_table_entry_observed": sum(
                1 for r in rows if r["alias_table_entry_observed"]
            ),
        }

    summary = {
        "games": (coverage.get("summary") or {}).get("games")
        or (coverage.get("meta") or {}).get("games"),
        "distinct_opponent_cards": len(card_rows),
        "distinct_opponent_hero_forms": len(hero_rows),
        "distinct_opponent_evo_forms": len(evo_rows),
        "cards": _resolution_counts(card_rows),
        "hero_forms": _resolution_counts(hero_rows),
        "evo_forms": _resolution_counts(evo_rows),
        "hero_abilities": {
            "observed_hero_cards": len(hero_cards_sorted),
            "with_spec": len(with_spec),
            "unsupported": len(unsupported_observed),
            "missing": len(missing_observed),
            "engine_ability_count": crosscheck["engine_ability_count"],
            "spec_count": crosscheck["spec_count"],
            "unsupported_declared_count": crosscheck["unsupported_count"],
        },
        "alias_resolutions_used": {
            "CARD_ALIASES": [
                r for r in card_rows if str(r.get("resolution")).startswith("alias")
            ],
            "FORM_ALIASES": [
                r
                for r in hero_rows + evo_rows
                if str(r.get("resolution")).startswith("alias")
            ],
            "variant_stem": [
                r
                for r in card_rows + hero_rows + evo_rows
                if str(r.get("resolution")).startswith("variant_stem")
            ],
        },
        "alias_entries_observed": alias_entries_observed,
        "gaps_total": len(gaps),
        "gaps_by_severity": dict(sorted(Counter(g["severity"] for g in gaps).items())),
    }

    return {
        "meta": {
            "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "worktree_root": str(WORKTREE_ROOT),
            "coverage_source": coverage_source,
            "coverage_regenerated": coverage_regenerated,
            "engine_embedded_attr": "royalesim.EMBEDDED_CARDS_160635007_20261103_JSON",
            "engine_counts": engine["counts"],
            "names_live_available": engine["names_live"] is not None,
            "bridge_table_sizes": {
                "FORM_ALIASES": len(bridge["form_aliases"]),
                "CARD_ALIASES": len(bridge["card_aliases"]),
                "ENTITY_CARD_ALIASES": len(bridge["entity_card_aliases"]),
            },
            "normalization": {
                "cards": "present in embedded 16.635 cards and/or Names.live(); bridge resolution "
                "native / alias (CARD_ALIASES) / unresolved.",
                "forms": "present in embedded 16.635 name universe and/or Names.live(); bridge "
                "resolution native_exact / alias (FORM_ALIASES|ENTITY_CARD_ALIASES) / "
                "variant_stem (_variant_stems) / unresolved.",
                "hero_abilities": "observed hero forms mapped to base card via live_pool_v2 "
                "tables, then HERO_ABILITY_SPECS or UNSUPPORTED_HERO_ABILITIES; engine "
                "ability blocks cross-checked field-by-field.",
            },
        },
        "summary": summary,
        "checks": checks,
        "overall_status": overall,
        "flags": flags,
        "engine_ability_crosscheck": crosscheck,
        "blocking_ability_cards": {
            "spec": [r["card"] for r in with_spec],
            "unsupported": [r["card"] for r in unsupported_observed],
            "missing": [r["card"] for r in missing_observed],
        },
        "observed_hero_cards": hero_cards_sorted,
        "hero_form_to_card": hero_form_card_rows,
        "cards": card_rows,
        "hero_forms": hero_rows,
        "evo_forms": evo_rows,
        "evo_base_cards": evo_base_rows,
        "gaps": gaps,
    }


def render_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    s = report["summary"]
    checks = report["checks"]
    flags = report["flags"]
    lines: list[str] = []
    add = lines.append

    add("# Sim-to-Real Fidelity Audit")
    add("")
    add(f"- Generated: {meta['generated_utc']}")
    add(f"- Coverage source: `{meta['coverage_source']}` "
        f"(regenerated={meta['coverage_regenerated']})")
    add(f"- Engine data: `{meta['engine_embedded_attr']}` "
        f"(cards={meta['engine_counts']['cards']}, units={meta['engine_counts']['units']}, "
        f"hero_forms={meta['engine_counts']['hero_forms']}, "
        f"evolutions={meta['engine_counts']['evolutions']})")
    add(f"- Names.live available: {meta['names_live_available']}")
    add(f"- Bridge table sizes: {meta['bridge_table_sizes']}")
    add("")
    add(f"## Overall: **{report['overall_status']}**")
    add("")
    add("| Check | Result |")
    add("|---|---|")
    for name, c in checks.items():
        add(f"| `{name}` | **{c['status']}** |")
    add("")

    add("## Counts")
    add("")
    add("| Scope | Distinct | Native | Alias | Variant stem | Unresolved | Engine present | Engine absent | Alias entries observed |")
    add("|---|---|---|---|---|---|---|---|---|")
    for label, key in (("Cards", "cards"), ("Hero forms", "hero_forms"), ("Evo forms", "evo_forms")):
        c = s[key]
        add(
            f"| {label} | {s['distinct_opponent_' + {'cards': 'cards', 'hero_forms': 'hero_forms', 'evo_forms': 'evo_forms'}[key]]} | "
            f"{c['native'] + c['native_other']} | {c['alias']} | {c['variant_stem']} | "
            f"{c['unresolved']} | {c['engine_present']} | {c['engine_absent']} | "
            f"{c['alias_table_entry_observed']} |"
        )
    add("")
    hab = s["hero_abilities"]
    add(f"- Games scanned: {s['games']}")
    add(f"- Observed hero cards: {hab['observed_hero_cards']} "
        f"(with spec {hab['with_spec']}, explicitly unsupported {hab['unsupported']}, "
        f"missing {hab['missing']})")
    add(f"- Engine 16.635 abilities: {hab['engine_ability_count']} "
        f"(specs {hab['spec_count']}, unsupported {hab['unsupported_declared_count']})")
    add(f"- Gaps: {s['gaps_total']} {s['gaps_by_severity']}")
    add("")

    add("## Key Flags / Defaults")
    add("")
    add("| Component | Flag | Value | Gap? |")
    add("|---|---|---|---|")
    lf = flags["live_pool_eval"]
    add(f"| live_pool_eval | hero_coding default | `{lf['hero_coding_default']}` | "
        f"{'YES' if lf['hero_coding_default'] != 'on' else 'no'} |")
    add(f"| live_pool_eval | snowstorm default | `{lf['snowstorm_default']}` | "
        f"{'YES' if lf['snowstorm_default'] != 'on' else 'no'} |")
    add(f"| live_pool_eval | opponent bridge enable_hero_abilities | "
        f"`{lf['opponent_bridge_enable_hero_abilities']}` | "
        f"{'YES' if lf['opponent_bridge_hero_abilities_gap'] else 'no'} |")
    add(f"| live_pool_eval | our legacy bridge enable_hero_abilities | "
        f"`{lf['our_legacy_bridge_enable_hero_abilities']}` | no |")
    v2 = flags["firstlight_bridge_v2"]
    add(f"| firstlight_bridge_v2 | stage3_hero_coding default | `{v2['stage3_hero_coding_default']}` | "
        f"{'YES' if v2['stage3_hero_coding_default'] != 'on' else 'no'} |")
    add(f"| firstlight_bridge_v2 | snowstorm default | `{v2['snowstorm_default']}` | "
        f"{'YES' if v2['snowstorm_default'] != 'on' else 'no'} |")
    add(f"| firstlight_bridge_v2 | parent hero_coding forced | "
        f"`{v2['parent_kwargs_forced'].get('hero_coding')}` | no |")
    add(f"| firstlight_bridge_v2 | parent enable_hero_abilities forced | "
        f"`{v2['parent_kwargs_forced'].get('enable_hero_abilities')}` | no |")
    fbf = flags["firstlight_bridge"]
    add(f"| firstlight_bridge | hero_coding default | `{fbf['hero_coding_default']}` "
        f"(normalized `{fbf['hero_coding_default_normalized']}`) | YES |")
    add(f"| firstlight_bridge | enable_hero_abilities default | "
        f"`{fbf['enable_hero_abilities_default']}` | YES |")
    add("")

    add("## Gaps")
    add("")
    if report["gaps"]:
        add("| Severity | Category | ID | Detail |")
        add("|---|---|---|---|")
        for g in report["gaps"]:
            detail = str(g["detail"]).replace("|", "\\|")
            add(f"| {g['severity']} | {g['category']} | `{g['id']}` | {detail} |")
    else:
        add("_None._")
    add("")

    add("## Hero Ability Coverage (observed)")
    add("")
    add("| Hero card | Games | Status | Sources | Ability ID | Elixir | Unsupported reason | Forms |")
    add("|---|---|---|---|---|---|---|---|")
    for r in report["observed_hero_cards"]:
        add(
            f"| {r['card']} | {r['games']} | {r['status']} | {', '.join(r['sources'])} | "
            f"{r.get('ability_id') or ''} | {r.get('elixir_cost') if r.get('elixir_cost') is not None else ''} | "
            f"{r.get('unsupported_reason') or ''} | {', '.join(r['forms'])} |"
        )
    add("")
    cc = report["engine_ability_crosscheck"]
    add(f"Engine 16.635 ability cross-check: **{'PASS' if cc['ok'] else 'FAIL'}** "
        f"(missing from specs/unsupported: {cc['missing_from_specs_and_unsupported']}, "
        f"unknown: {cc['unknown_not_in_engine']}, "
        f"field mismatches: {len(cc['field_mismatches'])})")
    if cc["field_mismatches"]:
        add("")
        add("| Name | Field | Expected | Actual |")
        add("|---|---|---|---|")
        for m in cc["field_mismatches"]:
            add(f"| {m['name']} | {m['field']} | {m['expected']} | {m['actual']} |")
    add("")

    add("## Alias Resolutions Used")
    add("")
    for table_name, rows in s["alias_resolutions_used"].items():
        add(f"### {table_name}")
        add("")
        if rows:
            add("| Kind | Observed | Games | Resolution | Target | Mechanism |")
            add("|---|---|---|---|---|---|")
            for r in rows:
                kind = "card" if r.get("card") else "form"
                name = r.get("card") or r.get("form")
                add(f"| {kind} | {name} | {r.get('games', '')} | "
                    f"{r.get('resolution', '')} | {r.get('target', '')} | "
                    f"{r.get('resolution_mechanism', '')} |")
        else:
            add("_None._")
        add("")
    add("### All observed alias-table entries (even if exact native won)")
    add("")
    for table_name, entries in s["alias_entries_observed"].items():
        add(f"- **{table_name}** ({len(entries)}): "
            + (", ".join(f"`{k}` -> `{v}`" for k, v in entries.items()) if entries else "_none_"))
    add("")

    add("## Engine Data Absence (observed names not in embedded 16.635 / Names.live)")
    add("")
    absent = [
        r for r in report["cards"] + report["hero_forms"] + report["evo_forms"]
        if not r["engine_presence"]["present"]
    ]
    if absent:
        add("| Kind | Name | Games | Visual dummy | Bridge resolution | Target |")
        add("|---|---|---|---|---|---|")
        for r in absent:
            kind = "card" if r.get("card") else "form"
            name = r.get("card") or r.get("form")
            add(f"| {kind} | {name} | {r.get('games', '')} | {r['visual_dummy']} | "
                f"{r.get('resolution', '')} | {r.get('target', '')} |")
    else:
        add("_None._")
    add("")

    add("## Unresolved")
    add("")
    details = checks["all_observed_cards_forms_resolvable"]["details"]
    add(f"- Cards: {details.get('cards') or 'none'}")
    add(f"- Hero forms: {details.get('hero_forms') or 'none'}")
    add(f"- Evo forms: {details.get('evo_forms') or 'none'}")
    add(f"- Evo base cards: {details.get('evo_base_cards') or 'none'}")
    add("")

    add("## Normalization / Mapping Rules")
    add("")
    for k, v in meta["normalization"].items():
        add(f"- **{k}**: {v}")
    add("")
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--coverage-json", type=Path, default=None)
    p.add_argument("--matches-root", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    coverage, source, regenerated = load_coverage(
        coverage_json=args.coverage_json,
        matches_root=args.matches_root,
    )
    report = build_report(
        coverage,
        coverage_source=source,
        coverage_regenerated=regenerated,
    )
    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "sim_fidelity.json"
    md_path = out_dir / "sim_fidelity.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    s = report["summary"]
    print(
        f"sim-fidelity: {report['overall_status']} | "
        f"cards {s['distinct_opponent_cards']} "
        f"(native {s['cards']['native'] + s['cards']['native_other']}, "
        f"alias {s['cards']['alias']}, unresolved {s['cards']['unresolved']}) | "
        f"hero forms {s['distinct_opponent_hero_forms']} "
        f"(alias {s['hero_forms']['alias']}, variant {s['hero_forms']['variant_stem']}, "
        f"unresolved {s['hero_forms']['unresolved']}) | "
        f"evo forms {s['distinct_opponent_evo_forms']} "
        f"(alias {s['evo_forms']['alias']}, unresolved {s['evo_forms']['unresolved']}) | "
        f"hero abilities {s['hero_abilities']['with_spec']} spec / "
        f"{s['hero_abilities']['unsupported']} unsupported / "
        f"{s['hero_abilities']['missing']} missing | gaps {s['gaps_total']}"
    )
    for name, c in report["checks"].items():
        print(f"  {name}: {c['status']}")
    print(f"  json: {json_path}")
    print(f"  md:   {md_path}")
    return 0 if report["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
