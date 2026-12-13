"""Audit live 16.635 catalog coverage against both FirstLight trees.

Every card in royalesim's 16.635 catalog must resolve to a FirstLight card,
and every unit form must resolve to a FirstLight archetype (exact form,
alias table, suffix variant, or a classified non-ladder form).  Writes
``artifacts/firstlight_catalog_audit.json``; exits non-zero on any gap.
"""

from __future__ import annotations

import json
from pathlib import Path

import royalesim

from .firstlight_bridge import (
    CARD_ALIASES,
    FORM_ALIASES,
    MAIN_TREE,
    YES_TREE,
    FirstLightBridge,
    _variant_stems,
    extract_catalog,
)

NON_LADDER_MARKERS = (
    "Tower", "KingTower", "PrincessTower", "Obstacle", "Dummy", "Boat",
    "Storage", "Collector", "Heist", "CaptureTower", "ClanWar", "Gift",
    "SpawnMelee", "Battleground", "AllRandom", "Egg", "Middle", "Swapping",
    "Event_", "Spawner", "Bush", "Pancake", "SantaPresent", "BattleGround",
    "Spawnblocker", "Randomiser",
)


def _strip_variants(name: str) -> list[str]:
    # UC Phase-1: reuse the bridge's programmatic variant stems so the
    # audit covers the same _EV1/Hero/subform resolution the live path uses.
    out = _variant_stems(name)
    for suf in ("_Chess", "_Small", "Party", "_Party", "_Rework", "_SpookyChess"):
        if name.endswith(suf):
            out.append(name[: -len(suf)])
    return out


def audit_tree(label: str, tree: Path) -> dict:
    b = FirstLightBridge.__new__(FirstLightBridge)
    b.catalog = extract_catalog(tree)
    b.forms = {str(k): int(v) for k, v in b.catalog["forms"].items()}
    b.specs = {int(c): s for c, s in b.catalog["specs"].items()}
    b._form_to_cards = {}
    for cid, s in b.specs.items():
        for f in s.get("summoned") or []:
            b._form_to_cards.setdefault(str(f), []).append(cid)
        b._form_to_cards.setdefault(str(s.get("name") or ""), []).append(cid)
    b._hp_scale_cache = {}

    cat16 = json.loads(royalesim.EMBEDDED_CARDS_160635007_20261103_JSON)
    unresolved_cards = [
        c["name"] for c in cat16["cards"] if b._fl_card_id(c["name"]) is None
    ]
    unresolved_forms: list[str] = []
    non_ladder_forms: list[str] = []
    aliased_forms: dict[str, str] = {}
    for form in cat16["units"]:
        cands = _strip_variants(form) + [FORM_ALIASES.get(form, "")]
        hit = next((c for c in cands if c in b.forms), None)
        if hit is not None:
            if hit != form:
                aliased_forms[form] = hit
        elif any(m in form for m in NON_LADDER_MARKERS):
            non_ladder_forms.append(form)
        else:
            unresolved_forms.append(form)
    return {
        "tree": label,
        "fl_specs": len(b.specs),
        "fl_forms": len(b.forms),
        "live_cards": len(cat16["cards"]),
        "live_unit_forms": len(cat16["units"]),
        "unresolved_cards": unresolved_cards,
        "unresolved_forms": unresolved_forms,
        "non_ladder_forms": sorted(non_ladder_forms),
        "aliased_forms": aliased_forms,
        "card_aliases_applied": {
            k: v for k, v in CARD_ALIASES.items() if b._fl_card_id(k) is not None
        },
    }


def main() -> int:
    results = [audit_tree("main", MAIN_TREE), audit_tree("yes_delay", YES_TREE)]
    out = Path("artifacts/firstlight_catalog_audit.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"trees": results}, indent=2) + "\n", encoding="utf-8")
    ok = True
    for r in results:
        bad = r["unresolved_cards"] + r["unresolved_forms"]
        print(
            f"{r['tree']}: cards {r['live_cards']-len(r['unresolved_cards'])}/{r['live_cards']} "
            f"forms resolved (aliased {len(r['aliased_forms'])}, non-ladder {len(r['non_ladder_forms'])}, "
            f"unresolved {len(bad)})"
        )
        if bad:
            ok = False
            print("  UNRESOLVED:", bad)
    print(f"report: {out} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
