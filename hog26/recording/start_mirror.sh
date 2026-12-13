#!/usr/bin/env bash
# Slash_royale recording rig: phone mirror pinned to ADB port 5039 ONLY.
# Never touches port 5037, never stops any training process.
# Usage: hog26/recording/start_mirror.sh [--check]
set -u

ADB_BIN="${ADB_BIN:-$HOME/Library/Android/platform-tools/adb}"
# Set ANDROID_SERIAL to target a specific device; otherwise the single
# connected device on the ADB 5039 server is used.
DEVICE_SERIAL="${ANDROID_SERIAL:-}"
ADB_PORT="5039"

if [ ! -x "$ADB_BIN" ]; then
    echo "ERROR: adb not found at $ADB_BIN" >&2
    exit 1
fi

# --- Verify the 5039 daemon sees the phone (start ONLY 5039 if needed) ---
device_state() {
    if [ -n "$DEVICE_SERIAL" ]; then
        "$ADB_BIN" -P "$ADB_PORT" devices 2>/dev/null \
            | awk -v s="$DEVICE_SERIAL" '$1==s {print $2; exit}'
    else
        "$ADB_BIN" -P "$ADB_PORT" devices 2>/dev/null \
            | awk 'NR>1 && $2!="" {print $2; if (DEVICE_SERIAL=="") DEVICE_SERIAL=$1; exit}'
    fi
}

STATE="$(device_state)"
if [ -z "$STATE" ]; then
    echo "ADB 5039 server not answering; starting server on port 5039 only..."
    "$ADB_BIN" -P "$ADB_PORT" start-server >/dev/null 2>&1 || true
    for _ in 1 2 3 4 5; do
        STATE="$(device_state)"
        [ -n "$STATE" ] && break
        sleep 1
    done
fi

if [ "$STATE" != "device" ]; then
    echo "ERROR: $DEVICE_SERIAL not ready on ADB 5039 (state: ${STATE:-absent})." >&2
    echo "Phone up, USB debugging on, and 'Always allow' accepted? Current devices:" >&2
    "$ADB_BIN" -P "$ADB_PORT" devices >&2 2>/dev/null || true
    exit 1
fi
echo "OK: $DEVICE_SERIAL connected via ADB 5039"

# --- Resolve scrcpy (Homebrew if present, else the user-local install) ---
SCRCPY_BIN=""
if command -v scrcpy >/dev/null 2>&1; then
    SCRCPY_BIN="$(command -v scrcpy)"
elif [ -x "/opt/homebrew/bin/scrcpy" ]; then
    SCRCPY_BIN="/opt/homebrew/bin/scrcpy"
elif [ -x "$HOME/.local/bin/scrcpy" ]; then
    SCRCPY_BIN="$HOME/.local/bin/scrcpy"
else
    for p in "$HOME"/.local/scrcpy-macos-*/scrcpy; do
        [ -x "$p" ] && SCRCPY_BIN="$p" && break
    done
fi
if [ -z "$SCRCPY_BIN" ]; then
    echo "ERROR: scrcpy not found. Install with: brew install scrcpy" >&2
    exit 1
fi

if [ "${1:-}" = "--check" ]; then
    echo "CHECK PASSED. Would launch:"
    echo "  ADB=$ADB_BIN ADB_SERVER_SOCKET=tcp:localhost:5039 $SCRCPY_BIN -s $DEVICE_SERIAL --max-fps 60 --window-borderless --window-title CR_LIVE"
    exit 0
fi

# --- Launch mirror, strictly pinned to port 5039 ---
exec env ADB="$ADB_BIN" ADB_SERVER_SOCKET="tcp:localhost:$ADB_PORT" \
    "$SCRCPY_BIN" -s "$DEVICE_SERIAL" --max-fps 60 \
    --window-borderless --window-title "CR_LIVE"
