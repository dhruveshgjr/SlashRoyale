"""Read-only, pure access helpers for the public RoyaleAPI replay corpus.

Dataset: ``Cochon123/clash-royale-replays`` on Hugging Face.  This module only
reads files from the extracted snapshot; it performs no modelling, feature
extraction, training, simulator runs or network access.

Documented layouts tolerated:
- flat ``data/raw/{battle_tag}.json`` and sharded ``data/raw/{shard}/*.json``;
- snapshot manifest at ``artifacts/corpus/royaleapi_dl/snapshots/`` or alongside
  the extracted corpus root;
- replay HTML with ``<img class="replay_card" data-card data-ability data-t
  data-s>`` timeline entries and ``<div class="* marker" data-x data-y data-c
  data-t data-i data-s>`` map markers, plus ``_invalid`` ability placeholders.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Iterator

from hog26.deck import REPLAY_KEYS

DATASET_REPO = "Cochon123/clash-royale-replays"
HF_REVISION = "10cca44e9d863d06cf078f142d3e744f78698b0a"
ARCHIVE_REL = "snapshots/data-2026-11-01.tar.gz"
MANIFEST_REL = "snapshots/data-2026-11-01.manifest.json"
ARCHIVE_SHA256 = "01fa9b8973b67c8115547f815e9ca0218240fe928aa2f2f33a3c29f040ea7fc9"
TICKS_PER_SECOND = 20
INVALID_CARD = "_invalid"

# 2.6 Hog Cycle card set in RoyaleAPI slug spelling.
HOG26_SLUGS = frozenset(REPLAY_KEYS)

_TAG_RE = re.compile(r"<(?P<tag>[a-zA-Z0-9]+)\b(?P<attrs>[^>]*)>", re.S)
_ATTR_RE = re.compile(r"""([a-zA-Z0-9_-]+)\s*=\s*(?:"([^"]*)"|'([^']*)')""")
_BATTLE_TAG_RE = re.compile(r'data-tag="([^"]+)"')

# Slug -> engine canonical card name for the archetype classifier in
# hog26/live_pool.py.  Unmapped slugs fall back to a deterministic PascalCase
# conversion; only the classifier's anchor cards need exact spellings.
_SLUG_OVERRIDES: dict[str, str] = {
    "the-log": "Log",
    "ice-golem": "IceGolemite",
    "ice-spirit": "IceSpirits",
    "hog-rider": "HogRider",
    "royal-hogs": "RoyalHogs",
    "elixir-golem": "ElixirGolem",
    "goblin-drill": "GoblinDrill",
    "lava-hound": "LavaHound",
    "mini-p-e-k-k-a": "MiniPekka",
    "p-e-k-k-a": "Pekka",
    "x-bow": "XBow",
    "three-musketeers": "ThreeMusketeers",
    "skeleton-army": "SkeletonArmy",
    "skeleton-barrel": "SkeletonBarrel",
    "skeleton-dragons": "SkeletonDragons",
    "skeleton-king": "SkeletonKing",
    "giant-skeleton": "GiantSkeleton",
    "goblin-barrel": "GoblinBarrel",
    "goblin-giant": "GoblinGiant",
    "goblin-cage": "GoblinCage",
    "goblin-gang": "GoblinGang",
    "goblin-hut": "GoblinHut",
    "goblin-machine": "GoblinMachine",
    "royal-giant": "RoyalGiant",
    "royal-delivery": "RoyalDelivery",
    "royal-recruits": "RoyalRecruits",
    "elite-barbarians": "EliteBarbarians",
    "electro-wizard": "ElectroWizard",
    "electro-dragon": "ElectroDragon",
    "electro-giant": "ElectroGiant",
    "electro-spirit": "ElectroSpirit",
    "battle-ram": "BattleRam",
    "ram-rider": "RamRider",
    "mega-knight": "MegaKnight",
    "mega-minion": "MegaMinion",
    "baby-dragon": "BabyDragon",
    "inferno-dragon": "InfernoDragon",
    "inferno-tower": "InfernoTower",
    "bomb-tower": "BombTower",
    "cannon-cart": "CannonCart",
    "barbarian-barrel": "BarbarianBarrel",
    "barbarian-hut": "BarbarianHut",
    "dark-prince": "DarkPrince",
    "fire-spirit": "FireSpirit",
    "ice-wizard": "IceWizard",
    "little-prince": "LittlePrince",
    "mother-witch": "MotherWitch",
    "night-witch": "NightWitch",
    "rune-giant": "RuneGiant",
    "spirit-empress": "SpiritEmpress",
    "suspicious-bush": "SuspiciousBush",
    "giant-snowball": "GiantSnowball",
    "skeleton-dogs": "SkeletonDogs",
    "firecracker": "Firecracker",
}


def corpus_root() -> Path:
    """Root of the extracted ``data/`` tree (overridable via HOG26_CORPUS_ROOT)."""
    env = os.environ.get("HOG26_CORPUS_ROOT")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent.parent / "artifacts" / "corpus" / "royaleapi"


def download_root() -> Path:
    """Root of the HF download directory (overridable via HOG26_CORPUS_DL)."""
    env = os.environ.get("HOG26_CORPUS_DL")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent.parent / "artifacts" / "corpus" / "royaleapi_dl"


def read_manifest(root: Path | None = None, dl_root: Path | None = None) -> dict[str, Any]:
    """Load the snapshot manifest (65,907 file entries + archive checksum)."""
    candidates = [
        (dl_root or download_root()) / MANIFEST_REL,
        (root or corpus_root()) / MANIFEST_REL,
        (root or corpus_root()) / "data" / MANIFEST_REL,
        (root or corpus_root()) / "manifest.json",
    ]
    for path in candidates:
        if path.is_file():
            with path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict) and isinstance(data.get("files"), list):
                return data
    raise FileNotFoundError(f"snapshot manifest not found in {candidates}")


def iter_raw_files(root: Path | None = None) -> Iterator[tuple[Path, str]]:
    """Deterministically yield ``(path, battle_id)`` for every raw replay JSON."""
    raw_dir = (root or corpus_root()) / "data" / "raw"
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"raw replay directory not found: {raw_dir}")
    for path in sorted(raw_dir.rglob("*.json")):
        yield path, path.stem


def load_raw_json(path: str | Path) -> dict[str, Any]:
    """Parse one raw replay capture, raising ValueError on malformed payloads."""
    with Path(path).open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("raw replay is not a JSON object")
    if data.get("schema_version") != 1:
        raise ValueError(f"unexpected schema_version: {data.get('schema_version')!r}")
    payload = data.get("payload")
    if not isinstance(payload, dict) or "html" not in payload:
        raise ValueError("missing payload.html")
    if not isinstance(payload["html"], str):
        raise ValueError("payload.html is not a string")
    return data


def ticks_to_seconds(ticks: int | float) -> float:
    """RoyaleAPI replay ticks -> seconds (20 ticks per second)."""
    return float(ticks) / TICKS_PER_SECOND


def _attrs(raw: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v1, v2 in _ATTR_RE.findall(raw):
        out[k] = v1 or v2
    return out


def _as_int(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def parse_deck_from_html(html: str) -> dict[str, Any]:
    """Extract timeline events, map markers and side decks from replay HTML.

    Returns a dict with::

        battle_tag, timeline_events, map_markers, decks, ability_activations,
        invalid_ability_events, invalid_ability_ticks, has_timeline, has_markers

    ``decks`` maps ``"blue"`` / ``"red"`` to the sorted unique non-``_invalid``
    cards played by that side.  These are *inferred played decks*, not the
    authoritative 8-card pre-battle decks in ``data/metadata/battles.jsonl``.
    """
    if not isinstance(html, str):
        raise ValueError("html must be a string")
    battle_tag_m = _BATTLE_TAG_RE.search(html)
    events: list[dict[str, Any]] = []
    markers: list[dict[str, Any]] = []
    for match in _TAG_RE.finditer(html):
        attrs = _attrs(match.group("attrs"))
        if "data-card" in attrs:
            tick = _as_int(attrs.get("data-t"))
            events.append(
                {
                    "card": attrs["data-card"],
                    "ability": _as_int(attrs.get("data-ability")),
                    "tick": tick,
                    "seconds": ticks_to_seconds(tick) if tick is not None else None,
                    "side": attrs.get("data-s"),
                }
            )
        elif "data-c" in attrs and "data-x" in attrs and "data-y" in attrs:
            tick = _as_int(attrs.get("data-t"))
            markers.append(
                {
                    "card": attrs["data-c"],
                    "x": _as_int(attrs.get("data-x")),
                    "y": _as_int(attrs.get("data-y")),
                    "tick": tick,
                    "seconds": ticks_to_seconds(tick) if tick is not None else None,
                    "side": attrs.get("data-s"),
                    "index": _as_int(attrs.get("data-i")),
                }
            )
    decks: dict[str, list[str]] = {"blue": [], "red": []}
    invalid_ticks: list[int] = []
    ability_activations = 0
    invalid_ability_events = 0
    for ev in events:
        card = ev["card"]
        if ev["ability"] == 1:
            ability_activations += 1
            if card == INVALID_CARD:
                invalid_ability_events += 1
                if ev["tick"] is not None:
                    invalid_ticks.append(ev["tick"])
        if card != INVALID_CARD and ev["side"] in decks and card not in decks[ev["side"]]:
            decks[ev["side"]].append(card)
    for side in decks:
        decks[side].sort()
    return {
        "battle_tag": battle_tag_m.group(1) if battle_tag_m else None,
        "timeline_events": events,
        "map_markers": markers,
        "decks": decks,
        "ability_activations": ability_activations,
        "invalid_ability_events": invalid_ability_events,
        "invalid_ability_ticks": sorted(invalid_ticks),
        "has_timeline": bool(events),
        "has_markers": bool(markers),
    }


def slug_to_engine_card(slug: str) -> str:
    """Convert a RoyaleAPI card slug (or display name) to engine canonical name."""
    s = str(slug).strip().lower().replace(" ", "-")
    if s in _SLUG_OVERRIDES:
        return _SLUG_OVERRIDES[s]
    return "".join(part.capitalize() for part in s.split("-") if part)


def deck_to_engine(deck: Any) -> list[str]:
    """Convert an iterable of RoyaleAPI slugs/display names to engine card names."""
    return [slug_to_engine_card(c) for c in deck]


def _iter_jsonl(name: str, root: Path | None = None) -> Iterator[dict[str, Any]]:
    path = (root or corpus_root()) / "data" / name
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def iter_metadata_battles(root: Path | None = None) -> Iterator[dict[str, Any]]:
    """Yield rows from ``data/metadata/battles.jsonl``."""
    yield from _iter_jsonl("metadata/battles.jsonl", root)


def iter_cleaned_matches(root: Path | None = None) -> Iterator[dict[str, Any]]:
    """Yield accepted battles from ``data/cleaned-legacy/matches.jsonl``."""
    yield from _iter_jsonl("cleaned-legacy/matches.jsonl", root)


def iter_cleaned_events(root: Path | None = None) -> Iterator[dict[str, Any]]:
    """Yield labelled events from ``data/cleaned-legacy/events.jsonl``."""
    yield from _iter_jsonl("cleaned-legacy/events.jsonl", root)


def iter_cleaned_quarantine(root: Path | None = None) -> Iterator[dict[str, Any]]:
    """Yield quarantine entries from ``data/cleaned-legacy/quarantine.jsonl``."""
    yield from _iter_jsonl("cleaned-legacy/quarantine.jsonl", root)


def read_cleaned_manifest(root: Path | None = None) -> dict[str, Any]:
    """Load ``data/cleaned-legacy/manifest.json``."""
    path = (root or corpus_root()) / "data" / "cleaned-legacy" / "manifest.json"
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)
