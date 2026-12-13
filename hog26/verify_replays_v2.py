"""Re-simulate every saved bc_v2 evaluation replay and report divergences."""

from __future__ import annotations

import json
from pathlib import Path

from royalegym import verify_trace, load_trace

from .deck import build_env_v2

REPLAYS = Path("artifacts/eval_replays_v2")
OUT = Path("artifacts/bc_v2/replay_verification.json")


def main() -> None:
    env = build_env_v2()
    try:
        engine = env.engine
        rows = []
        for path in sorted(REPLAYS.glob("*.msgpack")):
            trace = load_trace(path)
            problems = verify_trace(trace, engine)
            rows.append({"path": str(path), "divergences": problems})
            print(f"{path.name}: {'OK' if not problems else problems[:2]}")
    finally:
        env.close()
    OUT.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
