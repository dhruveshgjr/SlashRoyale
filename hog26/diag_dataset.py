"""BC dataset stats: % Cannon/Fireball/Musketeer + card-ID / Evo-Cannon mapping check.

Decodes the ``bc_v2`` BC dataset (``artifacts/bc_v2/601042802c462daa``) actions back to
card names and reports the share of human actions that were Cannon (incl. Evo), Fireball,
and Musketeer. Also verifies the dataset's card-ID -> name mapping matches royalesim's
catalog (no Evo-Cannon / card-ID mismatch).

Run from the repository root::

    .venv/bin/python -m hog26.diag_dataset
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from royalelearn import Learner

SHARD_DIR = Path("artifacts/bc_v2/601042802c462daa")
MANIFEST = SHARD_DIR / "manifest.json"
LIVE_BOT = Path("artifacts/live_bot/ppo_v2_5158528")
OUT = Path("artifacts/bc_v2/diag_dataset.json")
N_TILES = 576
DECK = ("HogRider", "Musketeer", "IceGolemite", "Cannon", "Fireball", "Log", "Skeletons", "IceSpirits")


def main() -> None:
    env = Learner.load_env(LIVE_BOT)
    id2name = {c.card_id: c.name for c in env.engine.cards()}
    env.close()
    name2id = {v: k for k, v in id2name.items()}

    manifest = json.loads(MANIFEST.read_text())
    card_names = manifest.get("context", {}).get("card_names", []) or manifest.get("card_names", [])
    # Cross-check: manifest card_names[cid] must equal the live catalog name for each deck card.
    manifest_check = {}
    for c in DECK:
        cid = name2id.get(c)
        manifest_check[c] = {
            "catalog_id": cid,
            "manifest_name_at_id": card_names[cid] if cid is not None and cid < len(card_names) else None,
            "match": card_names[cid] == c if cid is not None and cid < len(card_names) else False,
        }

    parts = sorted(SHARD_DIR.glob("part-*.npz"))
    total = 0
    plays: Counter[str] = Counter()
    unknown_ids: Counter[int] = Counter()
    for part in parts:
        d = np.load(part)
        act = d["action"]
        vec = d["vector"]
        total += len(act)
        play_idx = np.nonzero(act > 0)[0]
        if len(play_idx) == 0:
            continue
        slots = (act[play_idx] - 1) // N_TILES
        cids = np.empty(len(play_idx), dtype=np.int64)
        for s in range(4):
            sel = slots == s
            if not sel.any():
                continue
            lo = 2 + s * 144
            segs = vec[play_idx[sel]][:, lo : lo + 144]
            cids[sel] = segs.argmax(axis=1)
        for cid in cids.tolist():
            name = id2name.get(cid)
            if name is None:
                unknown_ids[cid] += 1
            else:
                plays[name] += 1

    total_plays = sum(plays.values())
    noop = total - total_plays - sum(unknown_ids.values())
    report = {
        "shard_dir": str(SHARD_DIR),
        "parts": len(parts),
        "total_decisions": total,
        "play_decisions": total_plays,
        "noop_decisions": noop,
        "noop_pct": round(100.0 * noop / max(1, total), 2),
        "manifest_card_names_len": len(card_names),
        "deck_card_id_check": manifest_check,
        "unknown_card_ids": dict(unknown_ids),
        "per_card_plays": {c: plays.get(c, 0) for c in DECK},
        "per_card_pct_of_plays": {
            c: round(100.0 * plays.get(c, 0) / max(1, total_plays), 2) for c in DECK
        },
        "per_card_pct_of_all_decisions": {
            c: round(100.0 * plays.get(c, 0) / max(1, total), 2) for c in DECK
        },
        "all_card_counts": dict(plays.most_common()),
    }
    OUT.write_text(json.dumps(report, indent=2))

    print(f"parts={len(parts)}  decisions={total:,}  plays={total_plays:,}  noop={noop:,} ({report['noop_pct']}%)")
    print(f"manifest card_names length: {len(card_names)}")
    print("\ndeck card-ID / manifest cross-check:")
    for c in DECK:
        m = manifest_check[c]
        print(f"  {c:14s} catalog_id={m['catalog_id']}  manifest_name={m['manifest_name_at_id']}  match={m['match']}")
    print(f"\nunknown card IDs (not in catalog): {dict(unknown_ids) if unknown_ids else 'NONE'}")
    print("\nper-card (Classic 2.6 deck):")
    for c in DECK:
        print(f"  {c:14s} plays={plays.get(c,0):7d}  {report['per_card_pct_of_plays'][c]:5.2f}% of plays  {report['per_card_pct_of_all_decisions'][c]:5.2f}% of all decisions")
    print(f"\nreport written to {OUT}")


if __name__ == "__main__":
    main()