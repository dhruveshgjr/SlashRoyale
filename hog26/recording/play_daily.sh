#!/usr/bin/env bash
# Command 1 - Daily Play (zero recording): direct play_live, timestamped session log.
# Stops any running play_live/auto_session/scrcpy cleanly first (SIGINT -> SIGTERM).
# Never matches finetune_everlight training processes.
stop_existing() {
    for pat in "hog26.play_live" "hog26/recording/auto_session.py" "scrcpy"; do
        pids=$(pgrep -f "$pat" 2>/dev/null || true)
        [ -z "$pids" ] && continue
        echo "[play_daily] stopping: $pat ($pids)"
        echo "$pids" | xargs kill -INT 2>/dev/null || true
        for _ in 1 2 3 4 5; do
            pids=$(pgrep -f "$pat" 2>/dev/null || true)
            [ -z "$pids" ] && break
            sleep 1
        done
        [ -n "$pids" ] && echo "$pids" | xargs kill -TERM 2>/dev/null || true
    done
}
stop_existing
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" && exec .venv/bin/python -m hog26.play_live --bot firstlight:everlight --fl-gate-bias 1.5 --record-session "artifacts/fl_everlight_daily_$(date +%Y%m%d_%H%M%S).jsonl" "$@"
