"""Print and persist the workspace's environment/build facts."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch

PACKAGES = ("royalegym", "royalesim", "royalelearn", "royaleviser", "royaleimitate", "torch")
ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "artifacts" / "first_battle.msgpack"


def pkg(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def main() -> None:
    sysctl = lambda key: subprocess.run(  # noqa: E731
        ["sysctl", "-n", key], capture_output=True, text=True, check=False
    ).stdout.strip()
    report = {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": sysctl("machdep.cpu.brand_string"),
        "cpu_count": sysctl("hw.ncpu"),
        "ram_bytes": int(sysctl("hw.memsize") or 0),
        "packages": {name: pkg(name) for name in PACKAGES},
        "torch_mps_available": bool(torch.backends.mps.is_available()),
        "torch_mps_built": bool(torch.backends.mps.is_built()),
        "torch_mps_devices": int(torch.mps.device_count()) if torch.backends.mps.is_available() else 0,
        "smoke_replay": {
            "path": str(SMOKE.relative_to(ROOT)),
            "exists": SMOKE.is_file(),
            "bytes": SMOKE.stat().st_size if SMOKE.is_file() else 0,
        },
    }
    out = ROOT / "artifacts" / "env_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
