#!/bin/bash
# Restart script for lookscan hand gesture recognition app
# Usage: bash restart.sh
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_FILE="/tmp/lookscan.log"
PORT=9000

echo "[restart] Stopping existing instances..."

# Kill whatever is on PORT
lsof -ti:"$PORT" 2>/dev/null | xargs kill -9 2>/dev/null || true

# Kill any python app.py processes
pkill -9 -f "python.*app.py" 2>/dev/null || true

# Give processes time to release
sleep 0.5

# Verify port is free
while lsof -ti:"$PORT" >/dev/null 2>&1; do
    echo "[restart] Port $PORT still busy, waiting..."
    sleep 1
done

echo "[restart] Starting app..."
cd "$APP_DIR"
> "$LOG_FILE"
export GLOG_minloglevel=2
nohup python3 -u app.py > "$LOG_FILE" 2>&1 &
PID=$!

# Wait for startup
for i in $(seq 1 30); do
    sleep 1
    if grep -q "Start\|stop\|gesture\|ready\|Running\|listening\|Method" "$LOG_FILE" 2>/dev/null; then
        echo "[restart] App started (PID: $PID)"
        echo "[restart] Open: http://127.0.0.1:$PORT"
        tail -6 "$LOG_FILE"
        exit 0
    fi
    if ! kill -0 "$PID" 2>/dev/null; then
        echo "[restart] ERROR: App crashed during startup. Log:"
        cat "$LOG_FILE"
        exit 1
    fi
done

# Timeout: show what we have
if kill -0 "$PID" 2>/dev/null; then
    echo "[restart] App may have started (PID: $PID) — check log:"
    echo "[restart] Open: http://127.0.0.1:$PORT"
    cat "$LOG_FILE"
else
    echo "[restart] ERROR: App failed to start"
    cat "$LOG_FILE"
    exit 1
fi
