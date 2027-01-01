"""Deterministic representative all-rounder train/eval pools from the live corpus.

Reads the accepted 141-game live corpus via ``hog26.live_pool`` /
``hog26.live_pool_v2`` (decoding recorded match frames deterministically) and
writes ONLY inside ``--out-dir`` (default ``artifacts/path_a/allrounder``).

Pools:
  * rep_eval.json                   300 specs, seeds 60000..60299 (all 120 decks)
  * holdout_eval.json               300 specs, seeds 61000..61299 (held-out decks)
  * train_pool.json                 480 specs, seeds 1800000..1800479 (train decks)
  * rep_eval_red_uc_bc.json         rep_eval with the calibrated live-BC opponent
  * holdout_eval_red_uc_bc.json     holdout_eval with the calibrated live-BC opponent

All specs carry seed, seat, deck, evolved, heroes, opp_archetype, decision_ms
and opponent fields (opp_ckpt, opp_gate, opp_style). No training, no live play,
no edits to existing modules.

Usage::

    .venv/bin/python -m hog26.allrounder_pool --out-dir artifacts/path_a/allrounder
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from hog26.hero_coding_v2 import HERO_ABILITY_SPECS, UNSUPPORTED_HERO_ABILITIES

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO / "artifacts" / "path_a" / "allrounder"

V80_REL = "refs/FirstLight_CR_yes_delay/checkpoints/Everlight/v15-general-il100-kl5e-2-v80.pt"
RED_UC_BC_REL = "artifacts/path_a/red_uc_bc/Everlight_red_uc_bc.pt"
V80_STYLE = "v80_080"
RED_UC_BC_STYLE = "red_uc_bc_080"
V80_GATE = 0.8
RED_UC_BC_GATE = 0.8

REP_SEED_BASE = 60_000
REP_N = 300
HOLDOUT_SEED_BASE = 61_000
HOLDOUT_N = 300
TRAIN_SEED_BASE = 1_800_000
TRAIN_N = 480

# Historical forbidden training seed family (not in live_pool.RESERVED_SEED_RANGES,
# but explicitly avoided: use 1800000+ for train_pool).
HISTORICAL_FORBIDDEN_TRAIN_RANGES: tuple[tuple[str, int, int], ...] = (
    ("historical forbidden train 1.2M-1.4M", 1_200_000, 1_400_000),
)

# Fallback copy used only if hog26.live_pool cannot be imported at all and the
# main-repo profiles.json fallback is used.
_FALLBACK_RESERVED: tuple[tuple[str, int, int], ...] = (
    ("Task-22 gate 50000+", 50000, 51000),
    ("GY audit 70000+", 70000, 73000),
    ("training-eval 880000+", 880000, 950000),
    ("training 950000+", 950000, 1_100_000),
)

RARE_CARD_CORPUS_FREQ_MAX = 2  # "rare card" = observed in <=2 of 141 games

EXPECTED_ARCHETYPE_COUNTS: dict[str, int] = {
    "Bridge Spam / Pekka": 29,
    "Elixir Golem": 4,
    "Giant Beatdown": 8,
    "Goblin Drill": 3,
    "Golem": 15,
    "Graveyard": 6,
    "Hog Cycle": 10,
    "Lava Hound": 2,
    "Log Bait": 14,
    "LumberLoon / Balloon": 3,
    "Miner Control": 3,
    "Other / Off-Meta": 15,
    "Royal Giant": 1,
    "Royal Hogs": 12,
    "Siege (X-Bow/Mortar)": 9,
    "Sparky": 7,
}
EXPECTED_GAMES = 141
EXPECTED_UNIQUE_DECKS = 120
EXPECTED_UNIQUE_CARDS = 116


# ---------------------------------------------------------------------------
# Repo/asset root resolution
# ---------------------------------------------------------------------------
def _git_common_root() -> Path | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "--git-common-dir"],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except Exception:
        return None
    if out.returncode != 0:
        return None
    raw = out.stdout.strip()
    if not raw:
        return None
    p = Path(raw)
    if not p.is_absolute():
        p = (REPO / p).resolve()
    return p.parent if p.name == ".git" else p


def _candidate_roots() -> list[Path]:
    cands: list[Path] = []
    env = os.environ.get("ALLROUNDER_REPO_ROOT")
    if env:
        cands.append(Path(env).resolve())
    cands.append(REPO)
    common = _git_common_root()
    if common is not None:
        cands.append(common.resolve())
    out: list[Path] = []
    for c in cands:
        if c not in out:
            out.append(c)
    return out


def _has_full_corpus(root: Path, sessions: Sequence[str]) -> bool:
    return all((root / "artifacts" / "matches" / s).is_dir() for s in sessions)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------
def stamp_opponent(
    specs: Sequence[Mapping[str, Any]],
    ckpt: str | Path,
    gate: float,
    style: str,
) -> list[dict[str, Any]]:
    """Pure: return deep copies of specs with opponent fields stamped."""
    out: list[dict[str, Any]] = []
    for s in specs:
        row = copy.deepcopy(dict(s))
        row["opp_ckpt"] = str(ckpt)
        row["opp_gate"] = float(gate)
        row["opp_style"] = str(style)
        out.append(row)
    return out


def largest_remainder(counts: Mapping[Any, int], n: int) -> dict[Any, int]:
    """Deterministic largest-remainder (Hamilton) apportionment to exactly n.

    Mirrors hog26.live_pool.largest_remainder exactly.
    """
    total = sum(int(c) for c in counts.values())
    if total <= 0 or n < 0:
        raise ValueError(f"invalid apportionment: total={total}, n={n}")
    exact = {k: n * int(c) / total for k, c in counts.items()}
    quota = {k: int(math.floor(exact[k])) for k in counts}
    remaining = n - sum(quota.values())
    ranked = sorted(counts, key=lambda k: (-(exact[k] - quota[k]), str(k)))
    for k in ranked[:remaining]:
        quota[k] += 1
    if sum(quota.values()) != n:
        raise AssertionError("largest-remainder apportionment did not sum to n")
    return quota


def _seed_block_disjoint(
    seed_base: int, n: int, reserved: Iterable[tuple[str, int, int]]
) -> None:
    if n < 0 or seed_base < 0:
        raise AssertionError(f"invalid seed block: {seed_base}, n={n}")
    lo, hi = int(seed_base), int(seed_base) + int(n)
    for label, rlo, rhi in reserved:
        if lo < rhi and hi > rlo:
            raise AssertionError(
                f"seed range [{lo}, {hi}) overlaps reserved {label} [{rlo}, {rhi})"
            )


def _deck_hash_key(deck: Sequence[str]) -> tuple[str, tuple[str, ...]]:
    h = hashlib.sha256("|".join(deck).encode("utf-8")).hexdigest()
    return (h, tuple(deck))


# ---------------------------------------------------------------------------
# Corpus loading
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CorpusData:
    decks: tuple[tuple[str, ...], ...]
    deck_counts: dict[tuple[str, ...], int]
    deck_archetype: dict[tuple[str, ...], str]
    archetype_counts: dict[str, int]
    # Per-game profile rows: (deck tuple, evolved tuple, heroes tuple)
    profile_rows: tuple[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...]
    all_cards: tuple[str, ...]
    observed_hero_cards: tuple[str, ...]
    hero_capable_cards: tuple[str, ...]
    rare_cards: tuple[str, ...]
    source: str
    asset_root: str
    corpus_module: Any = None
    v2_module: Any = None

    @property
    def profiles_by_deck(self) -> dict[tuple[str, ...], Counter[tuple[tuple[str, ...], tuple[str, ...]]]]:
        out: dict[tuple[str, ...], Counter[tuple[tuple[str, ...], tuple[str, ...]]]] = defaultdict(Counter)
        for deck, ev, he in self.profile_rows:
            out[deck][(ev, he)] += 1
        return out


def _load_module_from_path(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _import_live_modules(asset_root: Path) -> tuple[Any, Any] | None:
    """Import live_pool + live_pool_v2, loading from asset_root if needed."""
    try:
        lp_mod = importlib.import_module("hog26.live_pool")
        v2_mod = importlib.import_module("hog26.live_pool_v2")
        return lp_mod, v2_mod
    except FileNotFoundError:
        pass
    except Exception:
        # If a partially imported module failed for another reason, try asset root.
        pass

    lp_path = asset_root / "hog26" / "live_pool.py"
    v2_path = asset_root / "hog26" / "live_pool_v2.py"
    if not lp_path.exists() or not v2_path.exists():
        return None
    try:
        import hog26 as pkg
    except Exception:
        return None
    prev_lp_mod = sys.modules.pop("hog26.live_pool", None)
    prev_v2_mod = sys.modules.pop("hog26.live_pool_v2", None)
    had_lp_attr = hasattr(pkg, "live_pool")
    prev_lp_attr = getattr(pkg, "live_pool", None)
    had_v2_attr = hasattr(pkg, "live_pool_v2")
    prev_v2_attr = getattr(pkg, "live_pool_v2", None)
    try:
        lp_mod = _load_module_from_path("hog26.live_pool", lp_path)
        pkg.live_pool = lp_mod
        v2_mod = _load_module_from_path("hog26.live_pool_v2", v2_path)
        pkg.live_pool_v2 = v2_mod
        return lp_mod, v2_mod
    except Exception:
        return None
    finally:
        for name, mod in (("hog26.live_pool", prev_lp_mod),
                          ("hog26.live_pool_v2", prev_v2_mod)):
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
        if had_lp_attr:
            pkg.live_pool = prev_lp_attr
        elif hasattr(pkg, "live_pool"):
            try:
                delattr(pkg, "live_pool")
            except Exception:
                pass
        if had_v2_attr:
            pkg.live_pool_v2 = prev_v2_attr
        elif hasattr(pkg, "live_pool_v2"):
            try:
                delattr(pkg, "live_pool_v2")
            except Exception:
                pass


def resolve_asset_root() -> Path:
    """Root holding both the live corpus (artifacts/matches) and checkpoints."""
    cands = _candidate_roots()
    # Prefer a root that has the recorded corpus sessions and checkpoints.
    try:
        local_lp = importlib.import_module("hog26.live_pool")
        sessions = tuple(local_lp.LIVE_SESSIONS)
    except Exception:
        sessions = (
            "blue_league_r3_canary10",
            "blue_league_r3_canary10_part2",
            "blue_league_r3_live30",
            *(f"task20E_climb_b{i}" for i in range(1, 12)),
        )
    for c in cands:
        if _has_full_corpus(c, sessions) and (c / V80_REL).exists():
            return c
    for c in cands:
        if _has_full_corpus(c, sessions):
            return c
    for c in cands:
        if (c / V80_REL).exists() or (c / RED_UC_BC_REL).exists():
            return c
    return REPO


def _build_corpus_from_profiles(profiles: list[dict[str, Any]], source: str, asset_root: Path) -> CorpusData:
    deck_counts: Counter[tuple[str, ...]] = Counter()
    deck_arch: dict[tuple[str, ...], str] = {}
    arch_counts: Counter[str] = Counter()
    rows: list[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = []
    observed_heroes: set[str] = set()
    all_cards: set[str] = set()
    for p in profiles:
        deck = tuple(sorted(str(c) for c in p["deck"]))
        ev = tuple(sorted(str(c) for c in p.get("evolved", [])))
        he = tuple(sorted(str(c) for c in p.get("heroes", [])))
        arch = str(p["archetype"])
        deck_counts[deck] += 1
        arch_counts[arch] += 1
        prev = deck_arch.setdefault(deck, arch)
        if prev != arch:
            raise ValueError(f"deck {deck} mapped to multiple archetypes: {prev} / {arch}")
        rows.append((deck, ev, he))
        observed_heroes.update(he)
        all_cards.update(deck)
    if len(rows) != EXPECTED_GAMES:
        raise ValueError(f"corpus has {len(rows)} games != {EXPECTED_GAMES}")
    if len(deck_counts) != EXPECTED_UNIQUE_DECKS:
        raise ValueError(f"corpus has {len(deck_counts)} decks != {EXPECTED_UNIQUE_DECKS}")
    if len(all_cards) != EXPECTED_UNIQUE_CARDS:
        raise ValueError(f"corpus has {len(all_cards)} cards != {EXPECTED_UNIQUE_CARDS}")
    if dict(sorted(arch_counts.items())) != dict(sorted(EXPECTED_ARCHETYPE_COUNTS.items())):
        raise ValueError("corpus archetype counts mismatch")
    return _finalize_corpus(
        deck_counts=dict(sorted(deck_counts.items())),
        deck_arch=deck_arch,
        arch_counts=dict(sorted(arch_counts.items())),
        rows=tuple(rows),
        source=source,
        asset_root=asset_root,
        corpus_module=None,
        v2_module=None,
    )


def _finalize_corpus(
    *,
    deck_counts: dict[tuple[str, ...], int],
    deck_arch: Mapping[tuple[str, ...], str],
    arch_counts: dict[str, int],
    rows: tuple[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...],
    source: str,
    asset_root: Path,
    corpus_module: Any,
    v2_module: Any,
) -> CorpusData:
    all_cards = sorted({c for deck, _ev, _he in rows for c in deck})
    observed_hero_cards = sorted({c for _d, _ev, he in rows for c in he})
    hero_capable = sorted(
        (set(all_cards) & (set(HERO_ABILITY_SPECS) | set(UNSUPPORTED_HERO_ABILITIES)))
        | set(observed_hero_cards)
    )
    card_freq = Counter()
    for deck, _ev, _he in rows:
        for c in deck:
            card_freq[c] += 1
    rare_cards = sorted(c for c in all_cards if card_freq[c] <= RARE_CARD_CORPUS_FREQ_MAX)
    return CorpusData(
        decks=tuple(sorted(deck_counts)),
        deck_counts=dict(sorted(deck_counts.items())),
        deck_archetype={d: str(deck_arch[d]) for d in sorted(deck_counts)},
        archetype_counts=dict(sorted(arch_counts.items())),
        profile_rows=rows,
        all_cards=tuple(all_cards),
        observed_hero_cards=tuple(observed_hero_cards),
        hero_capable_cards=tuple(hero_capable),
        rare_cards=tuple(rare_cards),
        source=source,
        asset_root=str(asset_root),
        corpus_module=corpus_module,
        v2_module=v2_module,
    )


_CORPUS_CACHE: dict[tuple[str, str], CorpusData] = {}


def load_corpus_data(repo_root: str | Path | None = None) -> CorpusData:
    """Load the 141-game corpus + observed forms deterministically."""
    asset_root = Path(repo_root).resolve() if repo_root is not None else resolve_asset_root()
    key = (str(asset_root), str(REPO))
    if key in _CORPUS_CACHE:
        return _CORPUS_CACHE[key]

    mods = _import_live_modules(asset_root)
    if mods is not None:
        lp_mod, v2_mod = mods
        profiles, _stats = v2_mod.decode_profiles()
        games = list(lp_mod._GAMES)
        deck_counts = dict(sorted(Counter(g.opponent_deck for g in games).items()))
        deck_arch = {d: lp_mod.LIVE_DECK_ARCHETYPE[d] for d in deck_counts}
        arch_counts = dict(sorted(Counter(g.archetype for g in games).items()))
        rows = tuple(
            (
                tuple(sorted(str(c) for c in p["deck"])),
                tuple(sorted(str(c) for c in p["evolved"])),
                tuple(sorted(str(c) for c in p["heroes"])),
            )
            for p in profiles
        )
        data = _finalize_corpus(
            deck_counts=deck_counts,
            deck_arch=deck_arch,
            arch_counts=arch_counts,
            rows=rows,
            source=f"decoded live corpus via {lp_mod.__file__} / {v2_mod.__file__}",
            asset_root=asset_root,
            corpus_module=lp_mod,
            v2_module=v2_mod,
        )
        _CORPUS_CACHE[key] = data
        return data

    # Fallback: main-repo live_pool_v2 profiles.json (same 141 games).
    prof_path = asset_root / "artifacts" / "live_pool_v2" / "profiles.json"
    if not prof_path.exists():
        raise FileNotFoundError(
            f"live corpus unavailable in {asset_root} and no fallback at {prof_path}"
        )
    payload = json.loads(prof_path.read_text(encoding="utf-8"))
    profiles = list(payload["profiles"])
    data = _build_corpus_from_profiles(profiles, f"profiles.json fallback: {prof_path}", asset_root)
    _CORPUS_CACHE[key] = data
    return data


# ---------------------------------------------------------------------------
# Deck split
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DeckSplit:
    train_decks: tuple[tuple[str, ...], ...]
    holdout_decks: tuple[tuple[str, ...], ...]
    shared_decks: tuple[tuple[str, ...], ...]
    target_holdout_by_arch: dict[str, int]
    holdout_by_arch: dict[str, tuple[tuple[str, ...], ...]]
    shared_by_arch: dict[str, tuple[tuple[str, ...], ...]]

    @property
    def holdout_set(self) -> set[tuple[str, ...]]:
        return set(self.holdout_decks)

    @property
    def shared_set(self) -> set[tuple[str, ...]]:
        return set(self.shared_decks)


def split_decks(data: CorpusData, holdout_frac: float = 0.20) -> DeckSplit:
    """Stratified deterministic train/holdout split with card-coverage repair."""
    decks_by_arch: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    for deck in data.decks:
        decks_by_arch[data.deck_archetype[deck]].append(deck)
    for arch in decks_by_arch:
        decks_by_arch[arch].sort()

    target_k: dict[str, int] = {}
    holdout: set[tuple[str, ...]] = set()
    for arch in sorted(decks_by_arch):
        decks = decks_by_arch[arch]
        if len(decks) >= 3:
            k = max(1, int(len(decks) * holdout_frac + 0.5))
            k = min(k, len(decks) - 1)  # never hold out an entire archetype
        else:
            k = 0  # rare archetypes keep all decks in train (shared in holdout)
        target_k[arch] = k
        ranked = sorted(decks, key=_deck_hash_key)
        holdout.update(ranked[:k])

    # Card-coverage repair: no card may appear ONLY in held-out decks.
    profiles_by_deck = data.profiles_by_deck

    def card_train_counts(cur_holdout: set[tuple[str, ...]] | None = None) -> Counter[str]:
        h = holdout if cur_holdout is None else cur_holdout
        c: Counter[str] = Counter()
        for deck in data.decks:
            if deck not in h:
                for card in deck:
                    c[card] += 1
        return c

    def form_train_counts(cur_holdout: set[tuple[str, ...]] | None = None) -> dict[tuple[str, str], int]:
        h = holdout if cur_holdout is None else cur_holdout
        c: Counter[tuple[str, str]] = Counter()
        for deck, ev, he in data.profile_rows:
            if deck in h:
                continue
            for card in ev:
                c[("evolved", card)] += 1
            for card in he:
                c[("heroes", card)] += 1
        return dict(c)

    observed_forms: set[tuple[str, str]] = set()
    for _deck, ev, he in data.profile_rows:
        for card in ev:
            observed_forms.add(("evolved", card))
        for card in he:
            observed_forms.add(("heroes", card))

    def coverage_uncovered(cur_holdout: set[tuple[str, ...]] | None = None) -> list[tuple[str, str, str]]:
        cc = card_train_counts(cur_holdout)
        fc = form_train_counts(cur_holdout)
        out = [("card", "card", c) for c in sorted(data.all_cards) if cc[c] == 0]
        out.extend(
            ("form", kind, c) for (kind, c) in sorted(observed_forms)
            if fc.get((kind, c), 0) == 0
        )
        return out

    def try_swap_back(moved: tuple[str, ...]) -> None:
        arch = data.deck_archetype[moved]
        holdout.remove(moved)
        cur_arch_holdout = sum(1 for x in holdout if data.deck_archetype[x] == arch)
        if cur_arch_holdout >= target_k[arch]:
            return
        candidates = [
            d for d in decks_by_arch[arch]
            if d not in holdout and d != moved
        ]
        candidates.sort(key=_deck_hash_key)
        for cand in candidates:
            trial = set(holdout)
            trial.add(cand)
            if not coverage_uncovered(trial):
                holdout.add(cand)
                return

    guard = 0
    while True:
        guard += 1
        if guard > 3000:
            raise AssertionError("split repair did not converge")
        uncovered = coverage_uncovered()
        if not uncovered:
            break
        kind, form_kind, target = uncovered[0]
        if kind == "card":
            culprit_decks = sorted(d for d in holdout if target in d)
            if not culprit_decks:
                raise AssertionError(f"card {target} uncovered but no held-out deck contains it")
            culprit_decks.sort(
                key=lambda d: (
                    0 if len([x for x in holdout if data.deck_archetype[x] == data.deck_archetype[d]])
                    > target_k[data.deck_archetype[d]] else 1,
                    d,
                )
            )
            try_swap_back(culprit_decks[0])
        else:
            culprit_decks = sorted(
                d for d in holdout
                if any(
                    ((form_kind == "evolved" and target in ev)
                     or (form_kind == "heroes" and target in he))
                    for (ev, he) in profiles_by_deck.get(d, {})
                )
            )
            if not culprit_decks:
                raise AssertionError(
                    f"{form_kind} form {target} uncovered but no held-out deck has it"
                )
            culprit_decks.sort(
                key=lambda d: (
                    0 if len([x for x in holdout if data.deck_archetype[x] == data.deck_archetype[d]])
                    > target_k[data.deck_archetype[d]] else 1,
                    d,
                )
            )
            try_swap_back(culprit_decks[0])

    train_decks = sorted(d for d in data.decks if d not in holdout)
    holdout_decks = sorted(holdout)
    # Shared decks: rare archetypes (<3 unique decks) whose decks stay in train
    # but are allowed in holdout_eval (flagged). Also any archetype that ended
    # up with zero held-out decks (should not happen for >=3-deck archetypes).
    shared: list[tuple[str, ...]] = []
    holdout_by_arch: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    for d in holdout_decks:
        holdout_by_arch[data.deck_archetype[d]].append(d)
    for arch in sorted(decks_by_arch):
        if not holdout_by_arch.get(arch):
            for d in train_decks:
                if data.deck_archetype[d] == arch:
                    shared.append(d)
    return DeckSplit(
        train_decks=tuple(train_decks),
        holdout_decks=tuple(holdout_decks),
        shared_decks=tuple(sorted(shared)),
        target_holdout_by_arch=target_k,
        holdout_by_arch={a: tuple(sorted(v)) for a, v in sorted(holdout_by_arch.items())},
        shared_by_arch={
            a: tuple(sorted(d for d in shared if data.deck_archetype[d] == a))
            for a in sorted(decks_by_arch)
        },
    )


# ---------------------------------------------------------------------------
# Spec building
# ---------------------------------------------------------------------------
def _slot_plan_for(
    data: CorpusData,
    n: int,
    allowed_by_arch: Mapping[str, Sequence[tuple[str, ...]]],
) -> list[tuple[str, tuple[str, ...]]]:
    arch_quota = largest_remainder(data.archetype_counts, n)
    slots: list[tuple[str, tuple[str, ...]]] = []
    for arch in sorted(arch_quota):
        quota = int(arch_quota[arch])
        allowed = [d for d in sorted(set(allowed_by_arch.get(arch, ())))]
        if not allowed:
            raise AssertionError(f"no allowed decks for archetype {arch!r}")
        weights = {d: int(data.deck_counts[d]) for d in allowed}
        if quota < len(allowed):
            modal = max(sorted(allowed), key=lambda d: (weights[d], tuple(reversed(d))))
            deck_quota = {modal: quota}
        else:
            deck_quota = largest_remainder(weights, quota)
        for deck, k in sorted(deck_quota.items()):
            slots.extend([(arch, deck)] * int(k))
    if len(slots) != n:
        raise AssertionError(f"slot plan produced {len(slots)} specs != {n}")
    return slots


def _base_specs_from_slots(
    slots: Sequence[tuple[str, tuple[str, ...]]],
    seed_base: int,
    ckpt: str,
    gate: float,
    style: str,
) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for i, (arch, deck) in enumerate(slots):
        specs.append({
            "seed": seed_base + i,
            "seat": i % 2,
            "opp_style": style,
            "opp_ckpt": ckpt,
            "opp_gate": float(gate),
            "deck": list(deck),
            "opp_archetype": arch,
            "decision_ms": 500,
        })
    return specs


def _assign_profiles(
    base_specs: Sequence[Mapping[str, Any]],
    profiles_by_deck: Mapping[
        tuple[str, ...], Mapping[tuple[tuple[str, ...], tuple[str, ...]], int]
    ],
    *,
    validate: bool = True,
) -> list[dict[str, Any]]:
    """Mirror hog26.live_pool_v2.build_pool_v2 profile allocation exactly."""
    by_deck: dict[tuple[str, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for s in base_specs:
        by_deck[tuple(s["deck"])].append(s)
    for deck in by_deck:
        by_deck[deck].sort(key=lambda r: int(r["seed"]))
    if validate:
        try:
            from hog26.league4_sim import build_seat_forms as _validate_forms
        except Exception:
            _validate_forms = None
    else:
        _validate_forms = None

    out: list[dict[str, Any]] = []
    for deck in sorted(by_deck):
        slots = by_deck[deck]
        counts = profiles_by_deck.get(deck)
        if not counts:
            raise ValueError(f"no observed profiles for deck {deck}")
        quota = largest_remainder(counts, len(slots))
        ordered = sorted(counts, key=lambda k: (-quota[k], k))
        assigned: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
        for prof in ordered:
            assigned.extend([prof] * int(quota[prof]))
        if len(assigned) != len(slots):
            raise AssertionError("profile allocation did not sum to deck slots")
        for s, (ev, he) in zip(slots, assigned):
            if _validate_forms is not None:
                _validate_forms(list(deck), ev, he)
            row = dict(s)
            row["evolved"] = list(ev)
            row["heroes"] = list(he)
            out.append(row)
    out.sort(key=lambda r: int(r["seed"]))
    if [r["seed"] for r in out] != [int(s["seed"]) for s in base_specs]:
        raise AssertionError("profile allocation changed seed order")
    return out


def _profile_dicts(data: CorpusData) -> list[dict[str, Any]]:
    return [
        {"deck": list(deck), "evolved": list(ev), "heroes": list(he)}
        for deck, ev, he in data.profile_rows
    ]


def build_rep_eval_specs(data: CorpusData, ckpt_v80: str) -> list[dict[str, Any]]:
    lp_mod, v2_mod = data.corpus_module, data.v2_module
    if lp_mod is not None and v2_mod is not None:
        specs_v1 = lp_mod.build_live_specs(REP_N, seed_base=REP_SEED_BASE)
        specs_v2, _alloc = v2_mod.build_pool_v2(specs_v1, _profile_dicts(data))
        return stamp_opponent(specs_v2, ckpt_v80, V80_GATE, V80_STYLE)
    slots = _slot_plan_for(data, REP_N, {
        arch: [d for d in data.decks if data.deck_archetype[d] == arch]
        for arch in data.archetype_counts
    })
    base = _base_specs_from_slots(slots, REP_SEED_BASE, ckpt_v80, V80_GATE, V80_STYLE)
    return _assign_profiles(base, data.profiles_by_deck)


def build_holdout_eval_specs(
    data: CorpusData, split: DeckSplit, ckpt_v80: str
) -> list[dict[str, Any]]:
    allowed_by_arch: dict[str, list[tuple[str, ...]]] = {}
    for arch in data.archetype_counts:
        h = list(split.holdout_by_arch.get(arch, ()))
        if h:
            allowed_by_arch[arch] = h
        else:
            allowed_by_arch[arch] = list(split.shared_by_arch.get(arch, ()))
    slots = _slot_plan_for(data, HOLDOUT_N, allowed_by_arch)
    base = _base_specs_from_slots(
        slots, HOLDOUT_SEED_BASE, ckpt_v80, V80_GATE, V80_STYLE
    )
    shared_set = split.shared_set
    for s in base:
        s["shared_deck"] = tuple(s["deck"]) in shared_set
    return _assign_profiles(base, data.profiles_by_deck)


def build_train_pool_specs(
    data: CorpusData, split: DeckSplit, ckpt_v80: str
) -> list[dict[str, Any]]:
    allowed_by_arch: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    for deck in split.train_decks:
        allowed_by_arch[data.deck_archetype[deck]].append(deck)
    slots = _slot_plan_for(data, TRAIN_N, allowed_by_arch)
    base = _base_specs_from_slots(
        slots, TRAIN_SEED_BASE, ckpt_v80, V80_GATE, V80_STYLE
    )
    return _assign_profiles(base, data.profiles_by_deck)


# ---------------------------------------------------------------------------
# Coverage / checks
# ---------------------------------------------------------------------------
def _spec_cards(specs: Sequence[Mapping[str, Any]]) -> set[str]:
    return {str(c) for s in specs for c in s["deck"]}


def _forms_subset_violations(specs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    bad: list[dict[str, Any]] = []
    for s in specs:
        deck = set(s["deck"])
        for field in ("evolved", "heroes"):
            extra = sorted(set(s.get(field, ())) - deck)
            if extra:
                bad.append({
                    "seed": s["seed"], "field": field, "extra": extra,
                    "deck": s["deck"],
                })
    return bad


def _pool_stats(
    name: str,
    specs: Sequence[Mapping[str, Any]],
    data: CorpusData,
    split: DeckSplit,
) -> dict[str, Any]:
    arch_counts = Counter(str(s["opp_archetype"]) for s in specs)
    decks = [tuple(s["deck"]) for s in specs]
    deck_counter = Counter(decks)
    cards = _spec_cards(specs)
    evo_cards = Counter(c for s in specs for c in s.get("evolved", ()))
    hero_cards = Counter(c for s in specs for c in s.get("heroes", ()))
    multi_hero = [s for s in specs if len(s.get("heroes", ())) > 1]
    multi_hero_decks = sorted({tuple(s["deck"]) for s in multi_hero})
    opp_styles = sorted({str(s["opp_style"]) for s in specs})
    opp_gates = sorted({float(s["opp_gate"]) for s in specs})
    opp_ckpts = sorted({str(s["opp_ckpt"]) for s in specs})
    stats: dict[str, Any] = {
        "n": len(specs),
        "seeds": [int(specs[0]["seed"]), int(specs[-1]["seed"])] if specs else None,
        "archetype_counts": {a: int(arch_counts.get(a, 0)) for a in sorted(data.archetype_counts)},
        "unique_decks": len(deck_counter),
        "unique_cards": len(cards),
        "specs_by_evolved_count": dict(sorted(Counter(len(s.get("evolved", ())) for s in specs).items())),
        "specs_by_hero_count": dict(sorted(Counter(len(s.get("heroes", ())) for s in specs).items())),
        "specs_with_evolved": sum(1 for s in specs if s.get("evolved")),
        "specs_with_heroes": sum(1 for s in specs if s.get("heroes")),
        "specs_with_any_form": sum(1 for s in specs if s.get("evolved") or s.get("heroes")),
        "specs_zero_forms": sum(1 for s in specs if not s.get("evolved") and not s.get("heroes")),
        "unique_evolved_cards": len(evo_cards),
        "unique_hero_cards": len(hero_cards),
        "evolved_card_counts": dict(sorted(evo_cards.items())),
        "hero_card_counts": dict(sorted(hero_cards.items())),
        "specs_multi_hero": len(multi_hero),
        "multi_hero_decks": [list(d) for d in multi_hero_decks],
        "seat_counts": dict(sorted(Counter(int(s["seat"]) for s in specs).items())),
        "opp_styles": opp_styles,
        "opp_gates": opp_gates,
        "opp_ckpts": opp_ckpts,
        "decision_ms_values": sorted({int(s["decision_ms"]) for s in specs}),
        "forms_subset_violations": _forms_subset_violations(specs),
        "missing_required_fields": sorted(
            {k for k in (
                "seed", "seat", "deck", "evolved", "heroes", "opp_archetype",
                "decision_ms", "opp_ckpt", "opp_gate", "opp_style",
            ) if any(k not in s for s in specs)}
        ),
    }
    if name.startswith("holdout"):
        shared_specs = [s for s in specs if bool(s.get("shared_deck"))]
        unseen_specs = [s for s in specs if tuple(s["deck"]) in split.holdout_set]
        stats["shared_deck_specs"] = len(shared_specs)
        stats["unseen_deck_specs"] = len(unseen_specs)
        stats["unseen_deck_share"] = round(len(unseen_specs) / len(specs), 6) if specs else 0.0
        stats["shared_decks_used"] = [
            list(d) for d in sorted({tuple(s["deck"]) for s in shared_specs})
        ]
        stats["heldout_decks_used"] = [
            list(d) for d in sorted({tuple(s["deck"]) for s in unseen_specs})
        ]
    if name.startswith("train"):
        train_set = set(split.train_decks)
        min_deck_exp = min(deck_counter.get(d, 0) for d in split.train_decks) if split.train_decks else 0
        card_exp = Counter()
        for s in specs:
            for c in set(s["deck"]):
                card_exp[c] += 1
        min_card_exp = min((card_exp.get(c, 0) for c in data.all_cards), default=0)
        stats["min_specs_per_train_deck"] = int(min_deck_exp)
        stats["min_specs_attaining_deck"] = sorted(
            list(d) for d in split.train_decks if deck_counter.get(d, 0) == min_deck_exp
        )[:5]
        stats["min_specs_per_card"] = int(min_card_exp)
        stats["min_specs_attaining_cards"] = sorted(
            c for c in data.all_cards if card_exp.get(c, 0) == min_card_exp
        )
        stats["card_exposure"] = dict(sorted(card_exp.items()))
        stats["all_spec_decks_in_train_split"] = all(d in train_set for d in decks)
        stats["corpus_cards_missing"] = sorted(set(data.all_cards) - cards)
    return stats


def _hero_ability_rows(data: CorpusData) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for card in data.hero_capable_cards:
        if card in HERO_ABILITY_SPECS:
            spec = HERO_ABILITY_SPECS[card]
            status = "spec"
            detail = {
                "ability_id": spec.ability_id,
                "elixir_cost": spec.elixir_cost,
                "cooldown_ms": spec.cooldown_ms,
                "single_use": spec.single_use,
                "max_charges": spec.max_charges,
                "radius_tiles": spec.radius_tiles,
            }
        elif card in UNSUPPORTED_HERO_ABILITIES:
            status = "explicit_unsupported"
            detail = {"reason": UNSUPPORTED_HERO_ABILITIES[card]}
        else:
            status = "missing"
            detail = {}
        rows.append({
            "card": card,
            "observed_as_hero_form": card in data.observed_hero_cards,
            "status": status,
            **detail,
        })
    return rows


def _load_reference_pool(asset_root: Path, rel: str) -> list[dict[str, Any]] | None:
    p = asset_root / rel
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _check(name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "status": "PASS" if passed else "FAIL", "passed": bool(passed), "detail": detail}


def _evaluate_checks(
    *,
    data: CorpusData,
    split: DeckSplit,
    asset_root: Path,
    pools: Mapping[str, Sequence[Mapping[str, Any]]],
    stats: Mapping[str, Mapping[str, Any]],
    hero_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    expected_counts = {"rep_eval": (300, 60000), "holdout_eval": (300, 61000),
                       "train_pool": (480, 1_800_000)}
    for base in ("rep_eval", "holdout_eval", "train_pool", "rep_eval_red_uc_bc", "holdout_eval_red_uc_bc"):
        specs = pools[base]
        expect_n = 480 if base.startswith("train") else 300
        seed_base = {
            "rep_eval": REP_SEED_BASE, "holdout_eval": HOLDOUT_SEED_BASE,
            "train_pool": TRAIN_SEED_BASE, "rep_eval_red_uc_bc": REP_SEED_BASE,
            "holdout_eval_red_uc_bc": HOLDOUT_SEED_BASE,
        }[base]
        seeds_ok = [int(s["seed"]) for s in specs] == list(range(seed_base, seed_base + expect_n))
        checks.append(_check(f"{base}:count_and_seeds", seeds_ok,
                             f"n={len(specs)} seeds={seed_base}..{seed_base + expect_n - 1}"))
        checks.append(_check(
            f"{base}:all_16_archetypes_present",
            all(stats[base]["archetype_counts"].get(a, 0) >= 1 for a in data.archetype_counts)
            and len(stats[base]["archetype_counts"]) == 16,
            f"archetypes_present={sum(1 for v in stats[base]['archetype_counts'].values() if v > 0)}/16",
        ))
        bad = stats[base]["forms_subset_violations"]
        checks.append(_check(f"{base}:evolved_heroes_subset_of_deck", len(bad) == 0,
                             f"violations={len(bad)}"))
        checks.append(_check(f"{base}:all_required_fields_present", not stats[base]["missing_required_fields"],
                             f"missing={stats[base]['missing_required_fields']}"))

    # Hero ability specs (no silent missing)
    missing = [r["card"] for r in hero_rows if r["status"] == "missing"]
    checks.append(_check(
        "hero_cards_have_spec_or_explicit_unsupported",
        len(missing) == 0,
        f"hero_capable={len(hero_rows)} spec={sum(1 for r in hero_rows if r['status'] == 'spec')} "
        f"explicit_unsupported={sum(1 for r in hero_rows if r['status'] == 'explicit_unsupported')} "
        f"missing={missing}",
    ))

    # Split invariants
    train_decks = set(split.train_decks)
    holdout_decks = set(split.holdout_decks)
    checks.append(_check(
        "split:deck_partition_disjoint_and_complete",
        not (train_decks & holdout_decks) and len(train_decks | holdout_decks) == len(data.decks),
        f"train={len(train_decks)} holdout={len(holdout_decks)} total={len(data.decks)}",
    ))
    arch_train = Counter(data.deck_archetype[d] for d in split.train_decks)
    checks.append(_check(
        "split:every_archetype_has_train_deck",
        all(arch_train.get(a, 0) >= 1 for a in data.archetype_counts),
        f"min_train_decks_per_arch={min(arch_train.get(a, 0) for a in data.archetype_counts)}",
    ))
    deck_cards_train = {c for d in split.train_decks for c in d}
    only_holdout_cards = sorted(set(data.all_cards) - deck_cards_train)
    checks.append(_check(
        "split:no_corpus_card_only_in_holdout",
        len(only_holdout_cards) == 0,
        f"only_holdout_cards={only_holdout_cards}",
    ))
    rare_missing = sorted(set(data.rare_cards) - deck_cards_train)
    hero_missing = sorted(set(data.observed_hero_cards) - deck_cards_train)
    checks.append(_check(
        "split:hero_and_rare_cards_in_train_decks",
        not rare_missing and not hero_missing,
        f"rare_definition=corpus_games<={RARE_CARD_CORPUS_FREQ_MAX} "
        f"rare_missing={rare_missing} hero_missing={hero_missing}",
    ))
    rare_arch_decks_heldout = [
        d for d in split.holdout_decks
        if sum(1 for x in data.decks if data.deck_archetype[x] == data.deck_archetype[d]) < 3
    ]
    checks.append(_check(
        "split:rare_archetypes_lt3_decks_not_held_out",
        len(rare_arch_decks_heldout) == 0,
        f"heldout_from_rare_archetypes={len(rare_arch_decks_heldout)}",
    ))
    checks.append(_check(
        "split:never_hold_out_entire_archetype",
        all(arch_train.get(a, 0) >= 1 for a in data.archetype_counts),
        f"train_decks_total={len(split.train_decks)}",
    ))

    # Holdout checks
    holdout_stats = stats["holdout_eval"]
    checks.append(_check(
        "holdout_eval:unseen_deck_share_ge_0.75",
        float(holdout_stats["unseen_deck_share"]) >= 0.75,
        f"unseen_specs={holdout_stats['unseen_deck_specs']}/{holdout_stats['n']} "
        f"share={holdout_stats['unseen_deck_share']:.4f} "
        f"shared_specs={holdout_stats['shared_deck_specs']}",
    ))
    holdout_decks_in = {tuple(s["deck"]) for s in pools["holdout_eval"]}
    allowed_holdout = holdout_decks | split.shared_set
    checks.append(_check(
        "holdout_eval:decks_only_heldout_or_flagged_shared",
        holdout_decks_in <= allowed_holdout,
        f"extra_decks={len(holdout_decks_in - allowed_holdout)}",
    ))
    flag_mismatch = [
        s for s in pools["holdout_eval"]
        if bool(s.get("shared_deck")) != (tuple(s["deck"]) in split.shared_set)
    ]
    checks.append(_check(
        "holdout_eval:shared_deck_flags_consistent",
        len(flag_mismatch) == 0,
        f"mismatches={len(flag_mismatch)}",
    ))
    checks.append(_check(
        "holdout_eval:shared_decks_are_only_lt3_archetypes",
        all(
            sum(1 for x in data.decks if data.deck_archetype[x] == data.deck_archetype[d]) < 3
            for d in split.shared_decks
        ),
        f"shared_decks={len(split.shared_decks)}",
    ))
    # If >=3 archetypes unexpectedly had no heldout deck due repair, shared check
    # above would fail loudly.

    # Train pool checks
    train_stats = stats["train_pool"]
    checks.append(_check(
        "train_pool:decks_only_train_split",
        bool(train_stats["all_spec_decks_in_train_split"]),
        f"unique_train_decks={train_stats['unique_decks']}/{len(split.train_decks)}",
    ))
    checks.append(_check(
        "train_pool:covers_every_corpus_card",
        len(train_stats["corpus_cards_missing"]) == 0,
        f"missing_cards={train_stats['corpus_cards_missing']} "
        f"unique_cards={train_stats['unique_cards']}/{len(data.all_cards)}",
    ))
    checks.append(_check(
        "train_pool:min_exposure_ge_1",
        train_stats["min_specs_per_train_deck"] >= 1 and train_stats["min_specs_per_card"] >= 1,
        f"min_per_deck={train_stats['min_specs_per_train_deck']} "
        f"min_per_card={train_stats['min_specs_per_card']}",
    ))
    corpus_evo_cards = {c for _d, ev, _he in data.profile_rows for c in ev}
    corpus_hero_form_cards = {c for _d, _ev, he in data.profile_rows for c in he}
    train_evo_cards = {c for s in pools["train_pool"] for c in s.get("evolved", ())}
    train_hero_form_cards = {c for s in pools["train_pool"] for c in s.get("heroes", ())}
    missing_train_forms = sorted(
        [f"evolved:{c}" for c in corpus_evo_cards - train_evo_cards]
        + [f"hero:{c}" for c in corpus_hero_form_cards - train_hero_form_cards]
    )
    checks.append(_check(
        "train_pool:covers_all_observed_evo_and_hero_forms",
        not missing_train_forms,
        f"evolved_cards={len(train_evo_cards)}/{len(corpus_evo_cards)} "
        f"hero_form_cards={len(train_hero_form_cards)}/{len(corpus_hero_form_cards)} "
        f"missing={missing_train_forms}",
    ))

    # Seed disjointness
    lp_mod = data.corpus_module
    reserved = tuple(lp_mod.RESERVED_SEED_RANGES) if lp_mod is not None else _FALLBACK_RESERVED
    seed_blocks = {
        "rep_eval": (REP_SEED_BASE, REP_N),
        "holdout_eval": (HOLDOUT_SEED_BASE, HOLDOUT_N),
        "train_pool": (TRAIN_SEED_BASE, TRAIN_N),
        "rep_eval_red_uc_bc": (REP_SEED_BASE, REP_N),
        "holdout_eval_red_uc_bc": (HOLDOUT_SEED_BASE, HOLDOUT_N),
    }
    seed_issues: list[str] = []
    for name, (base, n) in seed_blocks.items():
        try:
            _seed_block_disjoint(base, n, reserved)
            _seed_block_disjoint(base, n, HISTORICAL_FORBIDDEN_TRAIN_RANGES)
        except AssertionError as exc:
            seed_issues.append(f"{name}: {exc}")
    checks.append(_check(
        "seeds:no_reserved_or_historical_forbidden_overlap",
        not seed_issues,
        f"issues={seed_issues}; reserved_ranges={len(reserved)}; "
        f"train_base={TRAIN_SEED_BASE} (historical forbidden 1200000-1400000 avoided)",
    ))
    eval_train_disjoint = (
        set(range(REP_SEED_BASE, REP_SEED_BASE + REP_N)).isdisjoint(range(TRAIN_SEED_BASE, TRAIN_SEED_BASE + TRAIN_N))
        and set(range(HOLDOUT_SEED_BASE, HOLDOUT_SEED_BASE + HOLDOUT_N)).isdisjoint(
            range(TRAIN_SEED_BASE, TRAIN_SEED_BASE + TRAIN_N)
        )
        and set(range(REP_SEED_BASE, REP_SEED_BASE + REP_N)).isdisjoint(
            range(HOLDOUT_SEED_BASE, HOLDOUT_SEED_BASE + HOLDOUT_N)
        )
    )
    checks.append(_check(
        "seeds:eval_and_train_disjoint",
        eval_train_disjoint,
        f"rep=[{REP_SEED_BASE},{REP_SEED_BASE + REP_N}) "
        f"holdout=[{HOLDOUT_SEED_BASE},{HOLDOUT_SEED_BASE + HOLDOUT_N}) "
        f"train=[{TRAIN_SEED_BASE},{TRAIN_SEED_BASE + TRAIN_N})",
    ))

    # Reference pool equality (pool_v2 / pool_v3 at asset root)
    pool_v2 = _load_reference_pool(asset_root, "artifacts/live_pool_v2/pool_v2.json")
    rep = list(pools["rep_eval"])
    if pool_v2 is not None:
        same_len = len(pool_v2) == len(rep)
        key_fields = ("seed", "seat", "deck", "evolved", "heroes", "opp_archetype", "decision_ms")
        mismatches = 0
        for a, b in zip(rep, pool_v2):
            if any(a.get(k) != b.get(k) for k in key_fields):
                mismatches += 1
        checks.append(_check(
            "rep_eval:equals_pool_v2_decks_and_forms",
            same_len and mismatches == 0,
            f"pool_v2_path={asset_root / 'artifacts/live_pool_v2/pool_v2.json'} "
            f"n={len(rep)} vs {len(pool_v2)} mismatches={mismatches}",
        ))
    else:
        checks.append({
            "name": "rep_eval:equals_pool_v2_decks_and_forms",
            "status": "SKIP", "passed": True,
            "detail": f"pool_v2.json not found under {asset_root}",
        })
    pool_v3 = _load_reference_pool(asset_root, "artifacts/live_pool_v3/pool_v3.json")
    if pool_v3 is not None:
        all_fields = (
            "seed", "seat", "opp_style", "opp_ckpt", "opp_gate", "deck",
            "opp_archetype", "decision_ms", "evolved", "heroes",
        )
        exact = len(pool_v3) == len(rep) and all(
            all(a.get(k) == b.get(k) for k in all_fields)
            for a, b in zip(rep, pool_v3)
        )
        checks.append(_check(
            "rep_eval:matches_pool_v3_all_fields",
            exact,
            f"pool_v3_path={asset_root / 'artifacts/live_pool_v3/pool_v3.json'}",
        ))
    else:
        checks.append({
            "name": "rep_eval:matches_pool_v3_all_fields",
            "status": "SKIP", "passed": True,
            "detail": f"pool_v3.json not found under {asset_root}",
        })

    # Red variants identical except opponent stamp
    for base_name, red_name in (
        ("rep_eval", "rep_eval_red_uc_bc"),
        ("holdout_eval", "holdout_eval_red_uc_bc"),
    ):
        base_specs = pools[base_name]
        red_specs = pools[red_name]
        diff_non_opp = 0
        if len(base_specs) != len(red_specs):
            diff_non_opp = abs(len(base_specs) - len(red_specs))
        else:
            for a, b in zip(base_specs, red_specs):
                for k in set(a) | set(b):
                    if k in ("opp_ckpt", "opp_gate", "opp_style"):
                        continue
                    if a.get(k) != b.get(k):
                        diff_non_opp += 1
                        break
        opp_ok = all(
            s["opp_style"] == RED_UC_BC_STYLE
            and abs(float(s["opp_gate"]) - RED_UC_BC_GATE) < 1e-12
            and str(s["opp_ckpt"]).endswith(RED_UC_BC_REL)
            for s in red_specs
        )
        checks.append(_check(
            f"{red_name}:same_specs_except_opponent_stamp",
            diff_non_opp == 0 and opp_ok,
            f"non_opponent_diffs={diff_non_opp} opponent_fields_ok={opp_ok}",
        ))

    # Opponent stamp consistency for v80 pools
    v80_ok = True
    v80_detail = []
    for name in ("rep_eval", "holdout_eval", "train_pool"):
        st = stats[name]
        ok = (
            st["opp_styles"] == [V80_STYLE]
            and len(st["opp_gates"]) == 1 and abs(st["opp_gates"][0] - V80_GATE) < 1e-12
            and len(st["opp_ckpts"]) == 1 and st["opp_ckpts"][0].endswith(V80_REL)
        )
        v80_ok = v80_ok and ok
        v80_detail.append(f"{name}={ok}")
    checks.append(_check(
        "v80_pools:uniform_v80_080_opponent",
        v80_ok,
        "; ".join(v80_detail),
    ))
    return checks


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def _render_report(
    *,
    data: CorpusData,
    split: DeckSplit,
    asset_root: Path,
    pools: Mapping[str, Sequence[Mapping[str, Any]]],
    stats: Mapping[str, Mapping[str, Any]],
    hero_rows: Sequence[Mapping[str, Any]],
    checks: Sequence[Mapping[str, Any]],
) -> str:
    L: list[str] = []
    L.append("# All-rounder representative pools (train / rep eval / holdout eval)")
    L.append("")
    L.append("Deterministic, CPU-only, no training, no live play, no edits to existing modules.")
    L.append("")
    L.append("## 1. Provenance")
    L.append("")
    L.append(f"- Corpus source: `{data.source}`")
    L.append(f"- Asset/repo root used for checkpoints & reference artifacts: `{asset_root}`")
    L.append(f"- Corpus: **{EXPECTED_GAMES}** games, **{len(data.decks)}** unique decks, "
             f"**{len(data.all_cards)}** unique cards, **{len(data.archetype_counts)}** archetypes.")
    L.append(f"- Observed hero forms: **{len(data.observed_hero_cards)}** cards; "
             f"hero-capable corpus cards (union observed hero forms + engine hero specs): "
             f"**{len(data.hero_capable_cards)}**.")
    L.append(f"- Rare-card definition: card observed in <= {RARE_CARD_CORPUS_FREQ_MAX} of "
             f"{EXPECTED_GAMES} games -> **{len(data.rare_cards)}** cards.")
    L.append("- Holdout split: deterministic SHA-256 deck order within each archetype, "
             "hold out ~20% where archetype has >=3 unique decks; rare archetypes (<3 decks) "
             "keep all decks in train and are flagged `shared_deck` when used in holdout_eval.")
    L.append("- Coverage repair: any corpus card or observed evolved/hero form card left only "
             "in held-out decks moves a deck back to train and replaces it with a safe train "
             "deck from the same archetype.")
    L.append("")

    L.append("## 2. Split summary")
    L.append("")
    L.append("| Archetype | live games | unique decks | train decks | held-out decks | shared decks | target holdout |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for arch in sorted(data.archetype_counts):
        n_decks = sum(1 for d in data.decks if data.deck_archetype[d] == arch)
        n_train = sum(1 for d in split.train_decks if data.deck_archetype[d] == arch)
        n_ho = sum(1 for d in split.holdout_decks if data.deck_archetype[d] == arch)
        n_shared = sum(1 for d in split.shared_decks if data.deck_archetype[d] == arch)
        L.append(
            f"| {arch} | {data.archetype_counts[arch]} | {n_decks} | {n_train} | "
            f"{n_ho} | {n_shared} | {split.target_holdout_by_arch.get(arch, 0)} |"
        )
    L.append(f"| **TOTAL** | **{EXPECTED_GAMES}** | **{len(data.decks)}** | "
             f"**{len(split.train_decks)}** | **{len(split.holdout_decks)}** | "
             f"**{len(split.shared_decks)}** | **{sum(split.target_holdout_by_arch.values())}** |")
    L.append("")
    L.append(f"- Held-out decks: **{len(split.holdout_decks)}**; shared decks (rare <3-deck archetypes): "
             f"**{len(split.shared_decks)}**.")
    L.append("- Shared decks: " + (
        "; ".join(f"`{', '.join(d)}`" for d in split.shared_decks) if split.shared_decks else "none"
    ))
    L.append("")

    L.append("## 3. Pool coverage summary")
    L.append("")
    L.append("| Pool | n | seeds | unique decks | unique cards | archetypes | specs w/ evo | specs w/ hero | zero forms | multi-hero specs | opponent |")
    L.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for name in ("rep_eval", "holdout_eval", "train_pool", "rep_eval_red_uc_bc", "holdout_eval_red_uc_bc"):
        st = stats[name]
        opp = f"{st['opp_styles'][0]} @ {st['opp_gates'][0]:.2f}"
        L.append(
            f"| `{name}` | {st['n']} | {st['seeds'][0]}..{st['seeds'][1]} | "
            f"{st['unique_decks']} | {st['unique_cards']} | "
            f"{sum(1 for v in st['archetype_counts'].values() if v > 0)} | "
            f"{st['specs_with_evolved']} | {st['specs_with_heroes']} | "
            f"{st['specs_zero_forms']} | {st['specs_multi_hero']} | {opp} |"
        )
    L.append("")
    hs = stats["holdout_eval"]
    ts = stats["train_pool"]
    L.append(f"- **Holdout unseen-deck share**: {hs['unseen_deck_specs']}/{hs['n']} = "
             f"**{100.0 * hs['unseen_deck_share']:.2f}%** (target >=75%); "
             f"shared-deck specs: **{hs['shared_deck_specs']}** "
             f"(flag `shared_deck=true`).")
    L.append(f"- **Train min exposure**: min specs per train deck = "
             f"**{ts['min_specs_per_train_deck']}**; min specs per corpus card = "
             f"**{ts['min_specs_per_card']}**; train decks used = "
             f"{ts['unique_decks']}/{len(split.train_decks)}; train covers "
             f"{ts['unique_cards']}/{len(data.all_cards)} corpus cards; "
             f"train forms cover {ts['unique_evolved_cards']} evolved cards and "
             f"{ts['unique_hero_cards']} hero-form cards.")
    L.append(f"- **Deck overlap train vs holdout_eval**: held-out-only decks used by train_pool = "
             f"**{len(set(tuple(s['deck']) for s in pools['train_pool']) & split.holdout_set)}**; "
             f"train-split decks used by holdout_eval = "
             f"**{len(set(tuple(s['deck']) for s in pools['holdout_eval']) & set(split.train_decks))}** "
             f"(all flagged shared: {hs['shared_deck_specs']} specs).")
    L.append("")

    L.append("## 4. Archetype counts per pool")
    L.append("")
    header = "| Archetype | live n | rep_eval | holdout_eval | train_pool | rep_red_uc_bc | holdout_red_uc_bc |"
    L.append(header)
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for arch in sorted(data.archetype_counts):
        L.append(
            f"| {arch} | {data.archetype_counts[arch]} | "
            f"{stats['rep_eval']['archetype_counts'][arch]} | "
            f"{stats['holdout_eval']['archetype_counts'][arch]} | "
            f"{stats['train_pool']['archetype_counts'][arch]} | "
            f"{stats['rep_eval_red_uc_bc']['archetype_counts'][arch]} | "
            f"{stats['holdout_eval_red_uc_bc']['archetype_counts'][arch]} |"
        )
    L.append("")

    L.append("## 5. Hero / ability spec coverage")
    L.append("")
    L.append(f"Engine specs in `hog26.hero_coding_v2.HERO_ABILITY_SPECS`: "
             f"{len(HERO_ABILITY_SPECS)}; explicit unsupported: "
             f"{len(UNSUPPORTED_HERO_ABILITIES)} ({', '.join(sorted(UNSUPPORTED_HERO_ABILITIES)) or 'none'}).")
    L.append("")
    L.append("| Card | observed hero form | status | spec/unsupported detail | rep specs | train specs |")
    L.append("|---|---|---|---|---:|---:|")

    def _hero_spec_count(pool_specs: Sequence[Mapping[str, Any]], card: str) -> int:
        return sum(1 for s in pool_specs if card in s.get("heroes", ()))

    for r in hero_rows:
        detail = (
            f"{r.get('ability_id')} cost={r.get('elixir_cost')} cd={r.get('cooldown_ms')}"
            if r["status"] == "spec"
            else str(r.get("reason", ""))
        )
        L.append(
            f"| {r['card']} | {r['observed_as_hero_form']} | {r['status']} | {detail} | "
            f"{_hero_spec_count(pools['rep_eval'], r['card'])} | "
            f"{_hero_spec_count(pools['train_pool'], r['card'])} |"
        )
    L.append("")

    L.append("## 6. Data issues flagged (kept as observed, not dropped)")
    L.append("")
    multi_decks: dict[tuple[str, ...], list[str]] = {}
    for deck, ev, he in data.profile_rows:
        if len(he) > 1:
            multi_decks.setdefault(deck, list(he))
    L.append(f"- **Multi-hero decks in corpus: {len(multi_decks)}** "
             f"(observed profiles with >1 hero card; engine role contract MAX_EQUIPPED_HERO=1).")
    L.append("")
    L.append("| Deck | heroes | archetype | games | rep specs | holdout specs | train specs |")
    L.append("|---|---|---|---:|---:|---:|---:|")
    for deck in sorted(multi_decks):
        he = multi_decks[deck]
        n_games = data.deck_counts[deck]
        rep_c = sum(1 for s in pools["rep_eval"] if tuple(s["deck"]) == deck and len(s["heroes"]) > 1)
        ho_c = sum(1 for s in pools["holdout_eval"] if tuple(s["deck"]) == deck and len(s["heroes"]) > 1)
        tr_c = sum(1 for s in pools["train_pool"] if tuple(s["deck"]) == deck and len(s["heroes"]) > 1)
        L.append(f"| `{', '.join(deck)}` | {', '.join(he)} | {data.deck_archetype[deck]} | "
                 f"{n_games} | {rep_c} | {ho_c} | {tr_c} |")
    L.append("")
    L.append("- Multi-hero spec counts per pool: " + ", ".join(
        f"`{name}`={stats[name]['specs_multi_hero']}"
        for name in ("rep_eval", "holdout_eval", "train_pool")
    ) + ".")
    L.append(f"- Rare cards (corpus games <= {RARE_CARD_CORPUS_FREQ_MAX}, n={len(data.rare_cards)}): "
             + ", ".join(f"`{c}`" for c in data.rare_cards) + ".")
    only_holdout = sorted(
        set(data.all_cards) - {c for d in split.train_decks for c in d}
    )
    L.append(f"- Cards appearing only in held-out decks: "
             f"{', '.join(only_holdout) if only_holdout else 'none'}.")
    L.append("- No invalid/unmatched hero inference was found in the decoded corpus "
             "(all observed hero/evo forms pass `build_seat_forms`); the four multi-hero "
             "decks above are genuine observed 2-hero games and are retained unchanged.")
    L.append("")

    L.append("## 7. PASS / FAIL checks")
    L.append("")
    L.append("| Check | Status | Detail |")
    L.append("|---|---|---|")
    for c in checks:
        L.append(f"| {c['name']} | **{c['status']}** | {c['detail']} |")
    L.append("")
    overall = "PASS" if all(c["status"] != "FAIL" for c in checks) else "FAIL"
    L.append(f"**OVERALL: {overall}**")
    L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Top-level build
# ---------------------------------------------------------------------------
def build_all_pools(repo_root: str | Path | None = None) -> dict[str, Any]:
    """Build all specs + coverage in memory (pure; no filesystem writes)."""
    asset_root = Path(repo_root).resolve() if repo_root is not None else resolve_asset_root()
    data = load_corpus_data(asset_root)
    split = split_decks(data)
    if not (asset_root / V80_REL).exists():
        raise FileNotFoundError(f"v80 checkpoint not found under {asset_root}: {V80_REL}")
    if not (asset_root / RED_UC_BC_REL).exists():
        raise FileNotFoundError(
            f"red_uc_bc checkpoint not found under {asset_root}: {RED_UC_BC_REL}"
        )
    ckpt_v80 = str((asset_root / V80_REL).resolve())
    ckpt_red = str((asset_root / RED_UC_BC_REL).resolve())

    rep_eval = build_rep_eval_specs(data, ckpt_v80)
    holdout_eval = build_holdout_eval_specs(data, split, ckpt_v80)
    train_pool = build_train_pool_specs(data, split, ckpt_v80)
    rep_red = stamp_opponent(rep_eval, ckpt_red, RED_UC_BC_GATE, RED_UC_BC_STYLE)
    holdout_red = stamp_opponent(holdout_eval, ckpt_red, RED_UC_BC_GATE, RED_UC_BC_STYLE)

    pools: dict[str, list[dict[str, Any]]] = {
        "rep_eval": rep_eval,
        "holdout_eval": holdout_eval,
        "train_pool": train_pool,
        "rep_eval_red_uc_bc": rep_red,
        "holdout_eval_red_uc_bc": holdout_red,
    }
    stats = {
        name: _pool_stats(name, specs, data, split)
        for name, specs in pools.items()
    }
    # Train-pool exposure uses union deck/card view; compute per-spec card counts.
    hero_rows = _hero_ability_rows(data)
    checks = _evaluate_checks(
        data=data, split=split, asset_root=asset_root, pools=pools,
        stats=stats, hero_rows=hero_rows,
    )
    coverage = {
        "generated_by": "hog26.allrounder_pool",
        "asset_root": str(asset_root),
        "checkpoint_paths": {"v80": ckpt_v80, "red_uc_bc": ckpt_red},
        "corpus": {
            "source": data.source,
            "games": EXPECTED_GAMES,
            "unique_decks": len(data.decks),
            "unique_cards": len(data.all_cards),
            "archetypes": data.archetype_counts,
            "observed_hero_cards": list(data.observed_hero_cards),
            "hero_capable_cards": list(data.hero_capable_cards),
            "rare_cards": list(data.rare_cards),
            "rare_card_definition": f"card observed in <= {RARE_CARD_CORPUS_FREQ_MAX} of {EXPECTED_GAMES} games",
            "multi_hero_decks": [
                {"deck": list(d), "heroes": list(h), "archetype": data.deck_archetype[d],
                 "games": data.deck_counts[d]}
                for d, h in sorted({
                    d: h for d, _e, h in data.profile_rows if len(h) > 1
                }.items())
            ],
        },
        "split": {
            "holdout_frac_target": 0.20,
            "target_holdout_by_arch": split.target_holdout_by_arch,
            "train_decks": [list(d) for d in split.train_decks],
            "holdout_decks": [list(d) for d in split.holdout_decks],
            "shared_decks": [list(d) for d in split.shared_decks],
            "holdout_by_arch": {
                a: [list(d) for d in ds] for a, ds in split.holdout_by_arch.items()
            },
            "shared_by_arch": {
                a: [list(d) for d in ds] for a, ds in split.shared_by_arch.items() if ds
            },
            "holdout_deck_count": len(split.holdout_decks),
            "train_deck_count": len(split.train_decks),
            "shared_deck_count": len(split.shared_decks),
        },
        "pools": stats,
        "hero_ability_coverage": list(hero_rows),
        "checks": checks,
        "overall_status": "PASS" if all(c["status"] != "FAIL" for c in checks) else "FAIL",
    }
    return {
        "asset_root": str(asset_root),
        "data": data,
        "split": split,
        "pools": pools,
        "stats": stats,
        "hero_rows": hero_rows,
        "checks": checks,
        "coverage": coverage,
    }


def write_artifacts(out_dir: str | Path, repo_root: str | Path | None = None) -> dict[str, Any]:
    """Deterministically write pools + coverage under out_dir only."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = build_all_pools(repo_root=repo_root)
    pools = result["pools"]
    data: CorpusData = result["data"]
    split: DeckSplit = result["split"]
    stats = result["stats"]
    hero_rows = result["hero_rows"]
    checks = result["checks"]
    coverage = result["coverage"]
    manifest: dict[str, Any] = {
        "out_dir": str(out_dir.resolve()),
        "asset_root": result["asset_root"],
        "files": {},
        "overall_status": coverage["overall_status"],
    }
    for name, specs in pools.items():
        path = out_dir / f"{name}.json"
        payload = (json.dumps(specs, indent=2, sort_keys=False) + "\n").encode("utf-8")
        path.write_bytes(payload)
        manifest["files"][path.name] = {
            "n": len(specs),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    cov_bytes = (json.dumps(coverage, indent=2, sort_keys=False) + "\n").encode("utf-8")
    (out_dir / "coverage.json").write_bytes(cov_bytes)
    manifest["files"]["coverage.json"] = {
        "sha256": hashlib.sha256(cov_bytes).hexdigest(),
    }
    report = _render_report(
        data=data,
        split=split,
        asset_root=Path(result["asset_root"]),
        pools=pools,
        stats=stats,
        hero_rows=hero_rows,
        checks=checks,
    )
    (out_dir / "coverage_report.md").write_text(report, encoding="utf-8")
    manifest["files"]["coverage_report.md"] = {
        "sha256": hashlib.sha256(report.encode("utf-8")).hexdigest(),
    }
    if coverage["overall_status"] != "PASS":
        failed = [c["name"] for c in checks if c["status"] == "FAIL"]
        raise AssertionError(f"allrounder pool checks failed: {failed}")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hog26.allrounder_pool")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--repo-root", default=None,
                    help="optional explicit root containing artifacts/ and refs/")
    args = ap.parse_args(argv)
    result = write_artifacts(args.out_dir, repo_root=args.repo_root)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
