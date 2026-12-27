"""Task B4: Hard opponent pool v1 combining rebased pool_v3 + admitted B3 bullies.

Pure admission/build/check/sampler helpers plus CLI ``build`` / ``check``.
Writes exclusively inside ``artifacts/bullies_pool/v1/`` (and ensures the
``Everlight_best_red.pt`` symlink alias exists in a bully dir if missing).

Source names match ``hog26.train_stage3_hard.load_hard_pool`` verbatim:
``"base_v3_rebased"`` (total weight 0.5) and ``"bully"`` (total weight 0.5).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parent.parent
BULLIES_STATS = ROOT / "artifacts" / "bullies" / "v1" / "stats.json"
BULLIES_ROOT = ROOT / "artifacts" / "bullies" / "v1"
POOL_V3 = ROOT / "artifacts" / "live_pool_v3" / "pool_v3.json"
POOL_V3_SHA = "392e4c2b12965d6b6d55b0ff98ed9d0666c30d68f7bb1b5ecedd55361930d7a8"
DEFAULT_BC_POOL = ROOT / "artifacts" / "live_opponent_bc" / "pool_b0.json"
OUT_ROOT = ROOT / "artifacts" / "bullies_pool" / "v1"

BASE_SEED_BASE = 62000
BASE_N = 300
BULLY_SEED_BASE = 63000
BULLY_SEED_RESERVED_END = 63500  # exclusive => 63000..63499 inclusive
BC_SEED_BASE = 64000
BC_SEED_RESERVED_END = 64300  # exclusive => 64000..64299 inclusive
BULLY_N_PER_DECK = 40

SOURCE_BASE = "base_v3_rebased"
SOURCE_BULLY = "bully"
SOURCE_BC = "bc_b0"
DEFAULT_BULLY_WEIGHT = 0.25
HIGH_PER_BULLY_WEIGHT_WARN = 0.15

RESERVED_BLOCKS: tuple[tuple[str, int, int], ...] = (
    ("task22_gate 50000..51000", 50000, 51001),
    ("pool_v3 60000..60299", 60000, 60300),
    ("gy_audit 70000..73000", 70000, 73001),
    ("ghost_pilot 80000..80299", 80000, 80300),
    ("b3_eval_qual 91000..91039", 91000, 91040),
    ("b3_eval_qual_v2 92000..92039", 92000, 92040),
    ("b3_training 700000..773116", 700000, 773117),
    ("legacy_league 880000..1100000", 880000, 1100001),
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def slug(archetype: str) -> str:
    return "_".join(archetype.lower().replace("/", " ").split())


def assert_b4_seed_disjointness(
    *,
    base_start: int = BASE_SEED_BASE,
    base_n: int = BASE_N,
    bully_start: int = BULLY_SEED_BASE,
    bully_reserved_end: int = BULLY_SEED_RESERVED_END,
    bc_start: int | None = None,
    bc_reserved_end: int = BC_SEED_RESERVED_END,
) -> dict[str, list[int]]:
    base_end = base_start + base_n
    blocks: list[tuple[str, int, int]] = [
        (f"base [{base_start},{base_end})", base_start, base_end),
        (f"bully [{bully_start},{bully_reserved_end})", bully_start, bully_reserved_end),
    ]
    if bc_start is not None:
        blocks.append((f"bc [{bc_start},{bc_reserved_end})", bc_start, bc_reserved_end))
    for label, lo, hi in blocks:
        if lo >= hi:
            raise AssertionError(f"invalid empty/inverted seed block: {label}")
    for i in range(len(blocks)):
        for j in range(i + 1, len(blocks)):
            l1, a1, b1 = blocks[i]
            l2, a2, b2 = blocks[j]
            if a1 < b2 and b1 > a2:
                raise AssertionError(f"B4 {l1} overlaps {l2}")
    for label, lo, hi in blocks:
        for rlabel, rlo, rhi in RESERVED_BLOCKS:
            if lo < rhi and hi > rlo:
                raise AssertionError(f"seed clash: {label} overlaps {rlabel} [{rlo},{rhi})")
    out = {
        "base_reserved": [base_start, base_end - 1],
        "bully_reserved": [bully_start, bully_reserved_end - 1],
    }
    if bc_start is not None:
        out["bc_reserved"] = [bc_start, bc_reserved_end - 1]
    return out


def _ensure_everlight_alias(bully_dir: Path, *, create: bool = True) -> tuple[Path, Path, str]:
    real = bully_dir / "best_red.pt"
    if not real.is_file():
        raise FileNotFoundError(f"missing bully checkpoint: {real}")
    alias = bully_dir / "Everlight_best_red.pt"
    if not alias.exists() and not alias.is_symlink():
        if not create:
            raise FileNotFoundError(f"missing Everlight alias symlink: {alias}")
        alias.symlink_to("best_red.pt")
    if alias.resolve() != real.resolve():
        raise AssertionError(f"alias {alias} resolves to {alias.resolve()}, expected {real.resolve()}")
    real_sha = sha256_file(real)
    alias_sha = sha256_file(alias)
    if real_sha != alias_sha:
        raise AssertionError(f"alias sha mismatch for {alias}: {alias_sha} != {real_sha}")
    return alias.absolute(), real.resolve(), real_sha


def admit_bullies(
    stats: Mapping[str, Any],
    bullies_root: Path = BULLIES_ROOT,
    *,
    create_alias: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply B4 admission rule in sorted archetype order.

    Admitted iff ALL hold:
    - B3 ``qualified`` is True
    - ``errors == 0`` in both ``qual_baseline`` and ``qual_bully``
    - ``determinism.passed`` is True
    - ``qual_bully.red_wr_pct > qual_baseline.red_wr_pct`` on the same 40 seeds
    - ``best_update`` (when recorded in deck / ``train`` / ``eval``) is not ``0``
    - ``best_red.pt`` exists (and ``Everlight_best_red.pt`` alias resolves with same sha)
    """
    decks = stats.get("decks") or {}
    admitted: list[dict[str, Any]] = []
    table: list[dict[str, Any]] = []
    for arch in sorted(decks):
        d = decks[arch]
        s = d.get("slug") or slug(arch)
        b = d.get("qual_baseline") or {}
        x = d.get("qual_bully") or {}
        det = d.get("determinism") or {}
        train_meta = d.get("train") or {}
        eval_meta = d.get("eval") or {}
        best_upd = d.get("best_update")
        if best_upd is None:
            best_upd = train_meta.get("best_update")
        if best_upd is None:
            best_upd = eval_meta.get("update")
        b_err = b.get("errors")
        x_err = x.get("errors")
        b_wr = b.get("red_wr_pct")
        x_wr = x.get("red_wr_pct")
        real_path = bullies_root / s / "best_red.pt"
        ckpt_ok = real_path.is_file()
        alias_abs: str | None = None
        ckpt_sha: str | None = None
        reasons: list[str] = []
        if not bool(d.get("qualified")):
            reasons.append("not_qualified")
        if b_err != 0 or x_err != 0:
            reasons.append(f"errors(base={b_err},bully={x_err})")
        if det.get("passed") is not True:
            reasons.append("determinism_not_passed")
        if b_wr is None or x_wr is None or float(x_wr) <= float(b_wr):
            reasons.append(f"red_wr_not_above_baseline(bully={x_wr},base={b_wr})")
        if best_upd is not None and int(best_upd) <= 0:
            reasons.append("untrained_best_update_0")
        if not ckpt_ok:
            reasons.append("missing_best_red_pt")
        else:
            alias_path, _real_res, ckpt_sha = _ensure_everlight_alias(
                bullies_root / s, create=create_alias
            )
            alias_abs = str(alias_path)
        ok = not reasons
        row = {
            "archetype": arch,
            "slug": s,
            "admitted": ok,
            "reasons": reasons,
            "qualified": bool(d.get("qualified")),
            "best_update": int(best_upd) if best_upd is not None else None,
            "baseline_errors": b_err,
            "bully_errors": x_err,
            "baseline_red_wr_pct": b_wr,
            "bully_red_wr_pct": x_wr,
            "determinism_passed": det.get("passed") is True,
            "deck": list(d.get("deck", ())),
            "evolved": list(d.get("evolved", ())),
            "heroes": list(d.get("heroes", ())),
            "opp_ckpt_alias": alias_abs,
            "best_red_sha256": ckpt_sha,
        }
        table.append(row)
        if ok:
            admitted.append(row)
    return admitted, table


def build_pool_hard(
    base_specs: Sequence[Mapping[str, Any]],
    admitted: Sequence[Mapping[str, Any]],
    *,
    base_seed_base: int = BASE_SEED_BASE,
    bully_seed_base: int = BULLY_SEED_BASE,
    bully_n_per_deck: int = BULLY_N_PER_DECK,
    bully_weight: float = DEFAULT_BULLY_WEIGHT,
    bc_specs: Sequence[Mapping[str, Any]] | None = None,
    bc_weight: float = 0.0,
    bc_seed_base: int = BC_SEED_BASE,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build combined ``pool_hard`` = 300 rebased pool_v3 + 40*k bully specs (+ optional bc_b0)."""
    if len(base_specs) != BASE_N:
        raise ValueError(f"expected {BASE_N} pool_v3 specs, got {len(base_specs)}")
    if not admitted:
        raise ValueError("cannot build pool_hard with k=0 admitted bullies")
    bw_total = float(bully_weight)
    bc_w_total = float(bc_weight)
    if bc_specs is not None:
        if not bc_specs:
            raise ValueError("bc_specs must be non-empty when provided")
        if not (0.0 < bc_w_total < 1.0):
            raise ValueError(f"bc_weight must be in (0, 1) when bc_specs provided, got {bc_weight}")
        if bc_seed_base + len(bc_specs) > BC_SEED_RESERVED_END:
            raise ValueError(f"bc seed block overflows reserved end {BC_SEED_RESERVED_END}")
    elif bc_w_total != 0.0:
        raise ValueError("bc_weight must be 0.0 when bc_specs is None")
    if not (0.0 < bw_total < 1.0):
        raise ValueError(f"bully_weight must be in (0, 1), got {bully_weight}")
    base_total = 1.0 - bw_total - bc_w_total
    if base_total <= 0.0:
        raise ValueError(
            f"base weight must be > 0, got 1 - {bw_total} - {bc_w_total} = {base_total}"
        )
    k = len(admitted)
    per_bully_arch_w = bw_total / k
    if per_bully_arch_w > HIGH_PER_BULLY_WEIGHT_WARN:
        msg = (
            f"[bully_pool] WARNING: k={k} admitted bully(s) gives "
            f"per_bully_archetype_weight={per_bully_arch_w:.3f} (> {HIGH_PER_BULLY_WEIGHT_WARN:.2f}); "
            "consider lowering --bully-weight"
        )
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        print(msg, file=sys.stderr, flush=True)
    if bully_seed_base + k * bully_n_per_deck > BULLY_SEED_RESERVED_END:
        raise ValueError(f"bully seed block overflows reserved end {BULLY_SEED_RESERVED_END}")
    assert_b4_seed_disjointness(
        base_start=base_seed_base,
        base_n=len(base_specs),
        bully_start=bully_seed_base,
        bully_reserved_end=BULLY_SEED_RESERVED_END,
        bc_start=(bc_seed_base if bc_specs is not None else None),
        bc_reserved_end=BC_SEED_RESERVED_END,
    )

    base_w = base_total / len(base_specs)
    base_out: list[dict[str, Any]] = []
    for i, spec in enumerate(base_specs):
        row = dict(spec)
        expected_old = 60000 + i
        if int(row["seed"]) != expected_old:
            raise ValueError(f"pool_v3[{i}] seed={row['seed']}, expected {expected_old}")
        row["seed"] = int(base_seed_base) + i
        row["source"] = SOURCE_BASE
        row["sample_weight"] = base_w
        base_out.append(row)

    bully_w = bw_total / (k * bully_n_per_deck)
    bully_out: list[dict[str, Any]] = []
    for idx, b in enumerate(admitted):
        alias = str(b["opp_ckpt_alias"])
        if "Everlight" not in Path(alias).name or not Path(alias).is_absolute():
            raise ValueError(f"opp_ckpt must be absolute Everlight alias path, got {alias!r}")
        for j in range(bully_n_per_deck):
            bully_out.append({
                "seed": int(bully_seed_base) + idx * bully_n_per_deck + j,
                "seat": j % 2,
                "opp_style": f"bully_{b['slug']}",
                "opp_ckpt": alias,
                "opp_gate": 0.50,
                "deck": list(b["deck"]),
                "evolved": list(b["evolved"]),
                "heroes": list(b["heroes"]),
                "opp_archetype": str(b["archetype"]),
                "decision_ms": 500,
                "source": SOURCE_BULLY,
                "sample_weight": bully_w,
            })

    bc_out: list[dict[str, Any]] = []
    if bc_specs is not None:
        per_bc_w = bc_w_total / len(bc_specs)
        for i, spec in enumerate(bc_specs):
            ckpt = Path(str(spec["opp_ckpt"]))
            if not ckpt.is_absolute() or not ckpt.is_file():
                raise ValueError(f"bc spec[{i}] opp_ckpt missing or not absolute: {ckpt}")
            row = dict(spec)
            row["seed"] = int(bc_seed_base) + i
            row["source"] = SOURCE_BC
            row["sample_weight"] = per_bc_w
            bc_out.append(row)

    combined = base_out + bully_out + bc_out
    return combined, base_out, bully_out


def sample_pool_hard(
    base_specs: Sequence[Mapping[str, Any]],
    bully_specs: Sequence[Mapping[str, Any]],
    *,
    rng: random.Random,
    base_weight: float = 1.0 - DEFAULT_BULLY_WEIGHT,
    bc_specs: Sequence[Mapping[str, Any]] | None = None,
    bc_weight: float = 0.0,
) -> Mapping[str, Any]:
    """Sample one spec: ``base_weight`` base, ``bc_weight`` BC (optional), remainder bullies."""
    u = rng.random()
    if u < float(base_weight):
        return rng.choice(base_specs)
    if bc_specs and u < float(base_weight) + float(bc_weight):
        return rng.choice(bc_specs)
    return rng.choice(bully_specs)


def check_pool_hard(
    pool: Sequence[Mapping[str, Any]],
    base_orig: Sequence[Mapping[str, Any]],
    *,
    bully_weight: float | None = None,
    bc_weight: float | None = None,
) -> dict[str, Any]:
    base = [r for r in pool if r.get("source") == SOURCE_BASE]
    bullies = [r for r in pool if r.get("source") == SOURCE_BULLY]
    bc_rows = [r for r in pool if r.get("source") == SOURCE_BC]
    if len(base) + len(bullies) + len(bc_rows) != len(pool):
        raise AssertionError("unknown source present in pool_hard")
    if len(base) != BASE_N:
        raise AssertionError(f"expected {BASE_N} base rows, got {len(base)}")
    if not bullies or len(bullies) % BULLY_N_PER_DECK != 0:
        raise AssertionError(f"bully rows must be positive multiple of {BULLY_N_PER_DECK}, got {len(bullies)}")
    k = len(bullies) // BULLY_N_PER_DECK
    # Verify base rows match pool_v3 except seed/source/sample_weight.
    for i, (old, new) in enumerate(zip(base_orig, base)):
        if int(new["seed"]) != BASE_SEED_BASE + i:
            raise AssertionError(f"base[{i}] bad seed {new['seed']}")
        for key, val in old.items():
            if key == "seed":
                continue
            if new.get(key) != val:
                raise AssertionError(f"base[{i}] field {key!r} drifted: {new.get(key)!r} != {val!r}")
    # Verify unique seeds and disjointness.
    seeds = [int(r["seed"]) for r in pool]
    if len(seeds) != len(set(seeds)):
        raise AssertionError("duplicate seeds in pool_hard")
    assert_b4_seed_disjointness(bc_start=(BC_SEED_BASE if bc_rows else None))
    # Verify bully seats 20/20 per archetype & Everlight alias.
    by_arch: dict[str, list[dict[str, Any]]] = {}
    for r in bullies:
        if "Everlight" not in Path(str(r["opp_ckpt"])).name or not Path(str(r["opp_ckpt"])).is_absolute():
            raise AssertionError(f"bad bully opp_ckpt: {r['opp_ckpt']}")
        by_arch.setdefault(str(r["opp_archetype"]), []).append(dict(r))
    for arch, rows in by_arch.items():
        if len(rows) != BULLY_N_PER_DECK:
            raise AssertionError(f"{arch} has {len(rows)} rows, expected {BULLY_N_PER_DECK}")
        seats = [int(r["seat"]) for r in rows]
        if seats.count(0) != 20 or seats.count(1) != 20:
            raise AssertionError(f"{arch} seats not 20/20: {seats.count(0)}/{seats.count(1)}")
    for i, r in enumerate(bc_rows):
        if int(r["seed"]) != BC_SEED_BASE + i:
            raise AssertionError(f"bc[{i}] bad seed {r['seed']}")
        ckpt = Path(str(r["opp_ckpt"]))
        if not ckpt.is_absolute():
            raise AssertionError(f"bc[{i}] opp_ckpt must be absolute: {ckpt}")
    bw = sum(float(r["sample_weight"]) for r in base)
    xw = sum(float(r["sample_weight"]) for r in bullies)
    bcw = sum(float(r["sample_weight"]) for r in bc_rows)
    if bw <= 0.0 or xw <= 0.0 or abs((bw + xw + bcw) - 1.0) > 1e-6:
        raise AssertionError(f"weights drifted: base={bw} bully={xw} bc={bcw}")
    if bully_weight is not None:
        exp_x = float(bully_weight)
        exp_bc = float(bc_weight) if bc_weight is not None else 0.0
        exp_b = 1.0 - exp_x - exp_bc
        if abs(bw - exp_b) > 1e-6 or abs(xw - exp_x) > 1e-6 or abs(bcw - exp_bc) > 1e-6:
            raise AssertionError(
                f"weights mismatch expected (base={exp_b:.6f}, bully={exp_x:.6f}, bc={exp_bc:.6f}): "
                f"got (base={bw}, bully={xw}, bc={bcw})"
            )
    return {
        "n_total": len(pool),
        "n_base": len(base),
        "n_bullies": len(bullies),
        "n_bc": len(bc_rows),
        "k_bullies": k,
        "base_weight_sum": round(bw, 8),
        "bully_weight_sum": round(xw, 8),
        "bc_weight_sum": round(bcw, 8),
        "bully_archetypes": sorted(by_arch),
    }


def write_b4_pool(
    *,
    stats_path: Path = BULLIES_STATS,
    pool_v3_path: Path = POOL_V3,
    bullies_root: Path = BULLIES_ROOT,
    out_root: Path = OUT_ROOT,
    bully_weight: float = DEFAULT_BULLY_WEIGHT,
    include_bc: bool = False,
    bc_pool_path: Path = DEFAULT_BC_POOL,
    bc_weight: float = 0.0,
    pool_version: str = "v1",
    create_alias: bool = True,
) -> dict[str, Any]:
    v3_sha = sha256_file(pool_v3_path)
    if v3_sha != POOL_V3_SHA:
        raise AssertionError(f"pool_v3 sha mismatch: {v3_sha} != {POOL_V3_SHA}")
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    base_orig = json.loads(pool_v3_path.read_text(encoding="utf-8"))
    out_root.mkdir(parents=True, exist_ok=True)
    admitted, table = admit_bullies(stats, bullies_root=bullies_root, create_alias=create_alias)
    k = len(admitted)
    if k == 0:
        (out_root / "POOL_REPORT.md").write_text(
            f"# Task B4 — Hard Opponent Pool {pool_version}\n\n**NO BULLY ADMITTED — STOP**\n",
            encoding="utf-8",
        )
        return {"k": 0, "admitted": [], "admission_table": table, "stop": True}

    bc_specs: list[dict[str, Any]] | None = None
    bc_sha: str | None = None
    eff_bc_w = 0.0
    if include_bc:
        bc_specs = json.loads(bc_pool_path.read_text(encoding="utf-8"))
        bc_sha = sha256_file(bc_pool_path)
        eff_bc_w = float(bc_weight)

    bw_total = float(bully_weight)
    base_total = 1.0 - bw_total - eff_bc_w
    combined, base_out, bully_out = build_pool_hard(
        base_orig,
        admitted,
        bully_weight=bw_total,
        bc_specs=bc_specs,
        bc_weight=eff_bc_w,
    )
    check = check_pool_hard(
        combined, base_orig, bully_weight=bw_total, bc_weight=eff_bc_w
    )
    pool_bytes = (json.dumps(combined, indent=2) + "\n").encode("utf-8")
    eval_bytes = (json.dumps(bully_out, indent=2) + "\n").encode("utf-8")
    pool_path = out_root / "pool_hard.json"
    eval_path = out_root / "bully_pool_eval.json"
    pool_path.write_bytes(pool_bytes)
    eval_path.write_bytes(eval_bytes)
    pool_sha = hashlib.sha256(pool_bytes).hexdigest()
    eval_sha = hashlib.sha256(eval_bytes).hexdigest()

    manifest_warnings: list[str] = []
    if bw_total / k > HIGH_PER_BULLY_WEIGHT_WARN:
        manifest_warnings.append(
            f"per_bully_archetype_weight={bw_total / k:.3f} > {HIGH_PER_BULLY_WEIGHT_WARN:.2f} (k={k})"
        )

    source_names = {
        "base": SOURCE_BASE,
        "bully": SOURCE_BULLY,
    }
    weights_dict: dict[str, float] = {
        "base_component_total": round(base_total, 8),
        "bully_component_total": round(bw_total, 8),
        "per_base_row": base_total / len(base_out),
        "per_bully_row": bw_total / len(bully_out),
        "per_bully_archetype": bw_total / k,
    }
    seed_blocks: dict[str, Any] = {
        "base": [BASE_SEED_BASE, BASE_SEED_BASE + len(base_out) - 1],
        "bully": [BULLY_SEED_BASE, BULLY_SEED_BASE + len(bully_out) - 1],
        "reserved_base": [BASE_SEED_BASE, BASE_SEED_BASE + BASE_N - 1],
        "reserved_bully": [BULLY_SEED_BASE, BULLY_SEED_RESERVED_END - 1],
        "disjoint_from": [lbl for lbl, _lo, _hi in RESERVED_BLOCKS],
    }
    if include_bc and bc_specs is not None:
        source_names["bc"] = SOURCE_BC
        weights_dict["bc_component_total"] = round(eff_bc_w, 8)
        weights_dict["per_bc_row"] = eff_bc_w / len(bc_specs)
        seed_blocks["bc"] = [BC_SEED_BASE, BC_SEED_BASE + len(bc_specs) - 1]
        seed_blocks["reserved_bc"] = [BC_SEED_BASE, BC_SEED_RESERVED_END - 1]

    sampler_contract = (
        f"{base_total:.2f} base uniform / {bw_total:.2f} bullies uniform"
        + (f" / {eff_bc_w:.2f} bc_b0 uniform" if include_bc else "")
    )
    manifest: dict[str, Any] = {
        "pool_version": str(pool_version),
        "pool_hard_path": str(pool_path.resolve()),
        "pool_hard_sha256": pool_sha,
        "bully_pool_eval_path": str(eval_path.resolve()),
        "bully_pool_eval_sha256": eval_sha,
        "pool_v3_sha256": v3_sha,
        "bc_pool_path": str(bc_pool_path.resolve()) if include_bc else None,
        "bc_pool_sha256": bc_sha,
        "k_admitted": k,
        "n_base": len(base_out),
        "n_bullies": len(bully_out),
        "n_bc": len(bc_specs) if bc_specs is not None else 0,
        "n_total": len(combined),
        "source_names": source_names,
        "weights": weights_dict,
        "warnings": manifest_warnings,
        "sampler_contract": sampler_contract,
        "seed_blocks": seed_blocks,
        "admission_table": table,
        "admitted_ckpt_sha256": {
            a["archetype"]: {
                "opp_ckpt_alias": a["opp_ckpt_alias"],
                "best_red_sha256": a["best_red_sha256"],
            }
            for a in admitted
        },
        "check": check,
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"k": k, "pool_hard_sha256": pool_sha, "manifest": manifest, "stop": False}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hog26.bully_pool")
    ap.add_argument("cmd", choices=["build", "check"])
    ap.add_argument("--stats", type=Path, default=BULLIES_STATS)
    ap.add_argument("--pool-v3", type=Path, default=POOL_V3)
    ap.add_argument("--bullies-root", type=Path, default=BULLIES_ROOT)
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--bully-weight", type=float, default=DEFAULT_BULLY_WEIGHT)
    ap.add_argument("--include-bc", action="store_true",
                    help="mix in a BC opponent pool (e.g. artifacts/live_opponent_bc/pool_b0.json)")
    ap.add_argument("--bc-pool", type=Path, default=DEFAULT_BC_POOL)
    ap.add_argument("--bc-weight", type=float, default=0.0)
    ap.add_argument("--pool-version", default="v1")
    ap.add_argument("--no-create-alias", action="store_true",
                    help="do not create Everlight symlink aliases inside --bullies-root")
    args = ap.parse_args(argv)
    if args.cmd == "build":
        res = write_b4_pool(
            stats_path=args.stats,
            pool_v3_path=args.pool_v3,
            bullies_root=args.bullies_root,
            out_root=args.out,
            bully_weight=args.bully_weight,
            include_bc=args.include_bc,
            bc_pool_path=args.bc_pool,
            bc_weight=args.bc_weight,
            pool_version=args.pool_version,
            create_alias=not args.no_create_alias,
        )
        print(json.dumps({"k": res["k"], "stop": res["stop"],
                          "pool_hard_sha256": res.get("pool_hard_sha256")}, indent=2))
        return 3 if res["stop"] else 0
    pool = json.loads((args.out / "pool_hard.json").read_text(encoding="utf-8"))
    base_orig = json.loads(args.pool_v3.read_text(encoding="utf-8"))
    res = check_pool_hard(pool, base_orig)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
