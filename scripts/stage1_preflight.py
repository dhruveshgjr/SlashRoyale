"""Stage 1 runtime preflight: checkpoints, strict load, trunk identity, runtime config.

Writes only to artifacts/stage1_throughput/ (disposable experimental output).
Never writes to production checkpoints or the live repository.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

import hog26.finetune_everlight as fe

ROOT = fe.ROOT
OUT = ROOT / "artifacts" / "stage1_throughput"
LIVE_WARM = Path("/Users/dhruveshgujar/Desktop/Slash_royale/artifacts/Everlight_phase2_run2/upd_075.pt")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(obj) -> str:
    if isinstance(obj, dict):
        items = sorted((str(k), str(v)) for k, v in obj.items())
    elif isinstance(obj, (list, tuple, set)):
        items = sorted((str(v),) for v in obj)
    else:
        items = [(str(obj),)]
    return hashlib.sha256(repr(items).encode()).hexdigest()[:16]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    t0 = time.perf_counter()
    v80_sd = torch.load(fe.V80_CKPT, map_location="cpu", weights_only=False)
    warm_sd = torch.load(LIVE_WARM, map_location="cpu", weights_only=False)
    load_s = time.perf_counter() - t0
    model = fe.load_model(device, warm_sd["model_state_dict"])
    anchor = fe.load_model(device, v80_sd["model_state_dict"])
    strict_ok = True
    try:
        model.load_state_dict(warm_sd["model_state_dict"], strict=True)
        anchor.load_state_dict(v80_sd["model_state_dict"], strict=True)
    except Exception as exc:  # pragma: no cover
        strict_ok = False
        print(f"[preflight] STRICT LOAD FAILED: {exc}", flush=True)
    counts = fe.freeze_trunk(model)
    drift = fe.trunk_drift_vs(model, {k: v for k, v in v80_sd["model_state_dict"].items()})
    probe = fe.InProcessBridge(model, mode="argmax", device=device)
    decks = fe.covered_decks(probe, strict=True)
    tz = probe._tensorizer
    # After covered_decks the probe is closed; build a fresh live tensorizer.
    probe2 = fe.InProcessBridge(model, mode="argmax", device=device)
    from royalegym import make_env
    from hog26.arena import EVO_CARDS_26
    pair = [list(fe.HOG_DECK_NAMES), list(fe.META_DECKS["hog_mirror"])]
    env = make_env(deck=pair, evolved=tuple(c for c in EVO_CARDS_26 if c in pair[0] and c in pair[1]),
                   command_delay_ticks=20, decision_ms=250)
    env.reset(seed=910001)
    frame = fe.state_to_frame(env, env.battle_state, 0)
    obs = fe.bridge_prepare_obs(probe2, frame, 0)
    fe.bridge_start(probe2, frame, 0, obs)
    tz = probe2._tensorizer
    catalog = getattr(tz, "catalog", None)
    ability_map = getattr(tz, "ability_id_by_vocab_id", None)
    report = {
        "device": device,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "v80_path": str(fe.V80_CKPT),
        "v80_sha256": sha256(fe.V80_CKPT),
        "warm_start_path": str(LIVE_WARM),
        "warm_start_sha256": sha256(LIVE_WARM),
        "strict_load_ok": strict_ok,
        "checkpoint_load_seconds": round(load_s, 2),
        "trunk_counts": counts,
        "trunk_drift_vs_v80": drift,
        "covered_decks": sorted(decks),
        "card_table_fingerprint": fingerprint(catalog),
        "ability_map_fingerprint": fingerprint(ability_map),
        "catalog_type": type(catalog).__name__,
        "catalog_len": len(catalog) if hasattr(catalog, "__len__") else None,
        "command_delay_ticks": 20,
        "decision_ms_default": 250,
        "env_max_steps_250ms": fe.max_steps_for_cadence(250),
        "default_max_sim_seconds": fe.DEFAULT_MAX_SIM_SECONDS,
        "tensorizer_config_fingerprint": fingerprint(getattr(tz, "config", None)),
        "mps_allocated_mb": round(torch.mps.current_allocated_memory() / 1e6, 1)
        if device == "mps" else 0.0,
        "rss_mb": round(fe.rss_mb(), 1),
        "memory_pressure_tail": subprocess.run(["memory_pressure"], capture_output=True, text=True,
                                               check=False).stdout.strip().splitlines()[-3:],
    }
    out = OUT / "preflight.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    env.close()
    probe.close()
    probe2.close()
    return 0 if strict_ok and drift == 0.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
