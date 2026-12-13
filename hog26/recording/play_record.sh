#!/usr/bin/env bash
# Command 2 - Batch Record Launcher: raw-only multi-match recording via auto_session,
# audit table on Ctrl+C, then edit on demand with auto_editor.py --day N --match M.
# Usage: hog26/recording/play_record.sh [--day N] [extra auto_session flags...]
stop_existing() {
    for pat in "hog26.play_live" "hog26/recording/auto_session.py" "scrcpy"; do
        pids=$(pgrep -f "$pat" 2>/dev/null || true)
        [ -z "$pids" ] && continue
        echo "[play_record] stopping: $pat ($pids)"
        echo "$pids" | xargs kill -INT 2>/dev/null || true
        for _ in 1 2 3 4 5; do
            pids=$(pgrep -f "$pat" 2>/dev/null || true)
            [ -z "$pids" ] && break
            sleep 1
        done
        [ -n "$pids" ] && echo "$pids" | xargs kill -TERM 2>/dev/null || true
    done
}
DAY=1; REST=()
while [ $# -gt 0 ]; do
    case "$1" in
        --day) DAY="$2"; shift 2 ;;
        --day=*) DAY="${1#--day=}"; shift ;;
        *) REST+=("$1"); shift ;;
    esac
done
stop_existing
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" && exec .venv/bin/python hog26/recording/auto_session.py --day "$DAY" --bot firstlight:everlight --fl-gate-bias 1.5 "${REST[@]}"
