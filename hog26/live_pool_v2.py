"""Reconstruct observed opponent Evo/Hero forms into a live-matched pool v2.

Reads only the accepted ``hog26.live_pool`` corpus (141 recorded r3 live-default
games) and writes only inside ``artifacts/live_pool_v2``. No training, no live
games, no protected edits, no gate changes, no promotion.

Usage::

    .venv/bin/python -m hog26.live_pool_v2 --out artifacts/live_pool_v2
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import msgspec
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from hog26 import live_pool as lp
from hog26.league4_sim import build_seat_forms

REPO = Path(__file__).resolve().parent.parent

# Canonical opponent evolved-unit base -> opponent deck card name.
# Derived from the engine's unit naming and validated against every game's
# observed 8-card multiset; a mapping is accepted only if the card is in that
# game's deck (build_seat_forms enforces this too).
EVO_BASE_TO_CARD: dict[str, str] = {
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

# Canonical opponent hero-unit base -> opponent deck card name.
HERO_BASE_TO_CARD: dict[str, str] = {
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

# Sub-variant / animation / spawned-entity names that map to a base hero unit.
HERO_SUBVARIANT_TO_BASE: dict[str, str] = {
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

# Suffixes on canonical *_EV1 units that are alternate poses of the same card.
EVO_SUBVARIANT_TO_BASE: dict[str, str] = {
    "AngryBarbarian_EV1_2": "AngryBarbarian_EV1",
    "RoyalHog_EV1_Grounded": "RoyalHog_EV1",
}

# Spawn tokens / helper FX that are NOT the opponent's Evo/Hero card itself.
IGNORED_SPAWN_OR_FX: frozenset[str] = frozenset({
    "Barbarian_EV1",             # spawned by Evo BattleRam; deck has no Barbarians
    "GoblinCage_EV1_GoblinBrawler",
    "GoblinCage_EV1_TEMPNAME",
    "Ghost_EV1_Summon_Left",
    "Ghost_EV1_Summon_Right",
    "SpearGoblinGiant_EV1",      # spawned by Evo GoblinGiant
    "Witch_EV1_Healing_Skeleton",
    "Witch_EV1_Skeleton_Interval",
    "RageBarbarianBottleEvo",
    "RageBarbarianEvoGhost",
})

# Exact Evo/SkeletonArmy troop variants (no plain SkeletonArmy_EV1 unit exists).
EVO_EXACT_TO_BASE: dict[str, str] = {
    "SkeletonArmy_EV1_General": "SkeletonArmy",
    "SkeletonArmy_EV1_Soldier": "SkeletonArmy",
    "SkeletonArmy_EV1_Spectral": "SkeletonArmy",
}


def decode_unit_names(game: lp.LiveGame) -> tuple[list[str], dict[str, Any]]:
    """Return (all opponent unit names, index metadata) for one recorded game."""
    idx = lp._load_index_map(lp.MATCHES_ROOT / game.session)
    meta = idx.get(game.match_id)
    if meta is None or meta.get("our_team") is None:
        raise ValueError(f"missing our_team for {game.session}/{game.match_id}")
    our_team = int(meta["our_team"])
    opp_team = 1 - our_team
    mf = lp.MATCHES_ROOT / game.session / "matches" / f"{game.match_id}.jsonl"
    names: list[str] = []
    with mf.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("kind") != "frame":
                continue
            fr = msgspec.msgpack.decode(base64.b64decode(obj["msgpack_b64"]))
            for u in fr.get("units") or []:
                if int(u.get("team", -1)) == opp_team:
                    names.append(str(u.get("name")))
    return names, {"our_team": our_team, "opp_team": opp_team, "match_file": str(mf.relative_to(REPO))}


def classify_unit(name: str) -> tuple[str, str | None] | None:
    """Classify an opponent unit name as ('evolved'|'hero', base) or None.

    ``base`` is a canonical key into EVO_BASE_TO_CARD / HERO_BASE_TO_CARD.
    Spawn tokens and helper FX return None. Unrecognized Evo/Hero names return
    ('evolved'|'hero', None) so the caller can record them as unmatched.
    """
    if name in IGNORED_SPAWN_OR_FX:
        return None
    if "evo" in name.lower() and "_ev1" not in name.lower():
        # Helper/fx names containing "Evo" (e.g. RageBarbarianBottleEvo).
        return None
    if name in HERO_SUBVARIANT_TO_BASE:
        return ("hero", HERO_SUBVARIANT_TO_BASE[name])
    if name in EVO_SUBVARIANT_TO_BASE:
        base_ev = EVO_SUBVARIANT_TO_BASE[name]
        return ("evolved", base_ev.split("_EV1", 1)[0])
    if name in EVO_EXACT_TO_BASE:
        return ("evolved", EVO_EXACT_TO_BASE[name])
    low = name.lower()
    if "_ev1" in low:
        base = name[: low.index("_ev1")]
        return ("evolved", base if base in EVO_BASE_TO_CARD else None)
    if "hero" in low:
        base = name[: low.index("hero")] + "Hero" if low.index("hero") > 0 else name
        # Explicit canonicalization: e.g. "BarbLogBarbarian" -> BarbLogBarbarianHero.
        if name in HERO_BASE_TO_CARD:
            return ("hero", name)
        return ("hero", base if base in HERO_BASE_TO_CARD else None)
    return None


def infer_profile(
    game: lp.LiveGame, unit_names: Sequence[str]
) -> dict[str, Any]:
    """Infer (evolved, heroes) card tuples from observed opponent unit names."""
    deck_set = set(game.opponent_deck)
    evolved: set[str] = set()
    heroes: set[str] = set()
    unmatched: dict[str, list[dict[str, str]]] = {"evolved": [], "heroes": []}
    ignored: Counter[str] = Counter()
    seen: set[tuple[str, str]] = set()

    for name in sorted(set(unit_names)):
        kind = classify_unit(name)
        if kind is None:
            if name in IGNORED_SPAWN_OR_FX:
                ignored[name] += 1
            continue
        form, base = kind
        key = (form, name)
        if key in seen:
            continue
        seen.add(key)
        table = EVO_BASE_TO_CARD if form == "evolved" else HERO_BASE_TO_CARD
        card = table.get(base) if base is not None else None
        if card is None or card not in deck_set:
            unmatched[form].append({
                "unit": name, "base": base or "", "mapped_card": card or "",
                "reason": "unmapped_base" if card is None else "card_not_in_deck",
            })
            continue
        (evolved if form == "evolved" else heroes).add(card)

    ev = tuple(sorted(evolved))
    he = tuple(sorted(heroes))
    # Hard engine-form validation against this game's exact deck.
    build_seat_forms(game.opponent_deck, ev, he)
    return {
        "session": game.session,
        "match_id": game.match_id,
        "deck": list(game.opponent_deck),
        "archetype": game.archetype,
        "evolved": list(ev),
        "heroes": list(he),
        "profile": [list(ev), list(he)],
        "unmatched": unmatched,
        "ignored": dict(sorted(ignored.items())),
    }


def decode_profiles() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Scan all 141 recorded games for opponent Evo/Hero unit forms."""
    profiles: list[dict[str, Any]] = []
    unmatched_all: list[dict[str, Any]] = []
    for game in lp._GAMES:
        unit_names, _meta = decode_unit_names(game)
        prof = infer_profile(game, unit_names)
        profiles.append(prof)
        for form, items in prof["unmatched"].items():
            for item in items:
                unmatched_all.append({
                    "session": game.session, "match_id": game.match_id,
                    "form": form, **item,
                })
    n_evo = sum(1 for p in profiles if p["evolved"])
    n_hero = sum(1 for p in profiles if p["heroes"])
    dist = Counter(tuple(tuple(x) for x in p["profile"]) for p in profiles)
    return profiles, {
        "n_games": len(profiles),
        "games_with_opp_evo": n_evo,
        "games_with_opp_hero": n_hero,
        "games_with_any_form": sum(1 for p in profiles if p["evolved"] or p["heroes"]),
        "profile_distribution": [
            {"evolved": list(ev), "heroes": list(he), "n_games": c}
            for (ev, he), c in sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))
        ],
        "n_unique_profiles": len(dist),
        "unmatched": unmatched_all,
        "n_unmatched": len(unmatched_all),
        "evolved_card_counts": dict(sorted(Counter(
            c for p in profiles for c in p["evolved"]
        ).items())),
        "hero_card_counts": dict(sorted(Counter(
            c for p in profiles for c in p["heroes"]
        ).items())),
    }


def build_pool_v2(
    specs_v1: Sequence[Mapping[str, Any]],
    profiles: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Attach observed per-deck Evo/Hero profiles to the S1 spec slots.

    Rule: for each observed 8-card deck, take the slots assigned to that deck
    by ``live_pool.build_live_specs`` (same seeds, seats, archetype quotas).
    Allocate those slots across the deck's observed profiles by observed game
    frequency using ``live_pool.largest_remainder`` (deterministic Hamilton
    apportionment, tie-broken by sorted profile tuple), then assign the
    resulting profiles to the deck's slots in ascending seed order.
    """
    by_deck: dict[tuple[str, ...], list[tuple[Mapping[str, Any], tuple[str, ...], tuple[str, ...]]]] = defaultdict(list)
    for s in specs_v1:
        by_deck[tuple(s["deck"])].append(
            (s, tuple(), tuple())
        )
    prof_by_deck: dict[tuple[str, ...], Counter[tuple[tuple[str, ...], tuple[str, ...]]]] = defaultdict(Counter)
    for p in profiles:
        prof_by_deck[tuple(p["deck"])][(tuple(p["evolved"]), tuple(p["heroes"]))] += 1

    allocations: dict[str, int] = Counter()
    fallback_decks: list[str] = []
    out: list[dict[str, Any]] = []
    for deck in sorted(by_deck):
        slots = by_deck[deck]
        counts = prof_by_deck[deck]
        if not counts:
            raise ValueError(f"no observed profiles for deck {deck}")
        quota = lp.largest_remainder(counts, len(slots))
        ordered = sorted(counts, key=lambda k: (-quota[k], k))
        assigned: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
        for prof in ordered:
            assigned.extend([prof] * int(quota[prof]))
        if len(assigned) != len(slots):
            raise AssertionError("profile allocation did not sum to deck slots")
        for (s, _e, _h), (ev, he) in zip(slots, assigned):
            # Engine-form validation on every emitted spec.
            build_seat_forms(list(deck), ev, he)
            allocations[f"{len(ev)}evo_{len(he)}hero"] += 1
            row = dict(s)
            row["evolved"] = list(ev)
            row["heroes"] = list(he)
            out.append(row)
    out.sort(key=lambda r: int(r["seed"]))
    if [r["seed"] for r in out] != [s["seed"] for s in specs_v1]:
        raise AssertionError("pool_v2 seeds differ from pool.json")
    if [r["deck"] for r in out] != [s["deck"] for s in specs_v1]:
        raise AssertionError("pool_v2 decks differ from pool.json")
    return out, {
        "n_specs": len(out),
        "specs_by_evolved_count": dict(sorted(Counter(len(r["evolved"]) for r in out).items())),
        "specs_by_hero_count": dict(sorted(Counter(len(r["heroes"]) for r in out).items())),
        "allocations": dict(sorted(allocations.items())),
        "fallback_decks": fallback_decks,
        "allocation_rule": (
            "For each observed 8-card deck, allocate its S1 spec slots across that "
            "deck's observed (evolved, heroes) profiles by observed game frequency "
            "with live_pool.largest_remainder (Hamilton apportionment, deterministic "
            "tie-break by sorted profile tuple); assign resulting profiles to the "
            "deck's slots in ascending seed order. Seeds, seats, decks and "
            "archetype quotas are identical to pool.json."
        ),
    }


def render_profile_report(stats: Mapping[str, Any], alloc: Mapping[str, Any]) -> str:
    L: list[str] = []
    L.append("# Opponent Evo/Hero reconstruction (C1, profile decode)")
    L.append("")
    L.append(f"- Games scanned: **{stats['n_games']}** (all 141 recorded r3 games; opponent team = 1 - our_team).")
    L.append(f"- Games with >=1 opponent Evo: **{stats['games_with_opp_evo']}**; "
             f"games with >=1 opponent Hero: **{stats['games_with_opp_hero']}**; "
             f"games with any form: **{stats['games_with_any_form']}**.")
    L.append(f"- Distinct per-game profiles: **{stats['n_unique_profiles']}**; "
             f"unmatched Evo/Hero names: **{stats['n_unmatched']}**.")
    L.append(f"- Pool v2 specs: **{alloc['n_specs']}**; by #evolved "
             f"{alloc['specs_by_evolved_count']}; by #heroes {alloc['specs_by_hero_count']}.")
    L.append("")
    L.append("## Profile distribution (evolved | heroes | games)")
    L.append("")
    L.append("| evolved | heroes | games |")
    L.append("|---|---|---:|")
    for r in stats["profile_distribution"]:
        ev = ", ".join(r["evolved"]) or "(none)"
        he = ", ".join(r["heroes"]) or "(none)"
        L.append(f"| {ev} | {he} | {r['n_games']} |")
    L.append("")
    L.append("## Inferred card frequencies")
    L.append("")
    L.append("Evolved: " + "; ".join(f"{k}={v}" for k, v in stats["evolved_card_counts"].items()))
    L.append("")
    L.append("Heroes: " + "; ".join(f"{k}={v}" for k, v in stats["hero_card_counts"].items()))
    L.append("")
    L.append("## Unmatched Evo/Hero names (not guessed)")
    L.append("")
    if stats["unmatched"]:
        for u in stats["unmatched"]:
            L.append(f"- {u['session']}/{u['match_id']} {u['form']} `{u['unit']}` "
                     f"base={u['base']!r} map={u['mapped_card']!r} ({u['reason']})")
    else:
        L.append("None (0 unmatched; every inferred card was in that game's 8-card deck).")
    L.append("")
    L.append("## Allocation rule")
    L.append("")
    L.append(alloc["allocation_rule"])
    L.append("")
    return "\n".join(L)


def write_artifacts(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    profiles, stats = decode_profiles()
    specs_v1 = lp.build_live_specs(300, seed_base=lp.DEFAULT_SEED_BASE)
    specs_v2, alloc = build_pool_v2(specs_v1, profiles)
    pool_path = out_dir / "pool_v2.json"
    pool_bytes = (json.dumps(specs_v2, indent=2, sort_keys=False) + "\n").encode("utf-8")
    pool_path.write_bytes(pool_bytes)
    (out_dir / "profiles.json").write_text(
        json.dumps({"summary": stats, "profiles": profiles}, indent=2) + "\n",
        encoding="utf-8",
    )
    v1_bytes = (json.dumps(specs_v1, indent=2, sort_keys=False) + "\n").encode("utf-8")
    v1_sha = hashlib.sha256(v1_bytes).hexdigest()
    if v1_sha != "ec59dd505594ca90295bbd906a3cf080c82e879c634e84e5071b8ce30796c30d":
        raise AssertionError(f"v1 pool spec reconstruction mismatch: {v1_sha}")
    (out_dir / "pool_v2_diagnostics.json").write_text(
        json.dumps({"allocation": alloc, "v1_pool_sha256": v1_sha}, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "profile_report.md").write_text(
        render_profile_report(stats, alloc), encoding="utf-8"
    )
    return {
        "n_specs": len(specs_v2),
        "pool_v2_sha256": hashlib.sha256(pool_bytes).hexdigest(),
        **stats,
        **{k: v for k, v in alloc.items() if k not in ("allocation_rule", "fallback_decks")},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hog26.live_pool_v2")
    ap.add_argument("--out", default=str(REPO / "artifacts" / "live_pool_v2"))
    args = ap.parse_args(argv)
    result = write_artifacts(Path(args.out))
    print(json.dumps({k: v for k, v in result.items() if k != "unmatched"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
