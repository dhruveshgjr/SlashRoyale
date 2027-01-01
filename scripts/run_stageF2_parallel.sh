#!/usr/bin/env bash
set -euo pipefail

cd /Users/dhruveshgujar/Desktop/Slash_royale

# Part B: launch Stage F2 (40 updates x 32 lanes + 5x32 eval) in background.
mkdir -p artifacts/stageF2_v80e1
caffeinate -i .venv/bin/python -m hog26.train_stageF2 --workers 6 --device mps \
  > artifacts/stageF2_v80e1/run.log 2>&1 &
F2_PID=$!
echo "Launched Stage F2 in background (PID=$F2_PID, log=artifacts/stageF2_v80e1/run.log)"

# Part A: run 40 live validation games in foreground (exits 2 cleanly if ADB not ready).
.venv/bin/python -m hog26.live_validate_stageF --run --max-games 40 --serial d35df4cb4692
