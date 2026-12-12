#!/bin/bash
set -euo pipefail

ROOT=/root/autodl-tmp
WORK=$ROOT/paper_repro/RF-Mem-personamem
PY=$ROOT/envs/rfmem/bin/python
LOG=$ROOT/logs

cd "$WORK"
mkdir -p "$LOG"

export OPENAI_BASE_URL="https://api.agicto.cn/v1"
export OPENAI_MODEL="gpt-4.1-mini"
export RF_API_CONCURRENCY=5

unset http_proxy https_proxy all_proxy
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY

: "${OPENAI_API_KEY:?Missing OPENAI_API_KEY}"

MAX_FAILURES=5
STALL_TIMEOUT=1800
CHECK_INTERVAL=30
RETRY_INTERVAL=60

exec 9>"$LOG/rf_auto_guard.lock"

flock -n 9 || {
    echo "[ERROR] Another watchdog is running"
    exit 1
}

# 防止已有实验进程重复运行
if pgrep -f '[b]ash run_all_api.sh|[p]ython.*run_personamem_api.py|[p]ython.*main_batch.py.*RF-Mem' >/dev/null; then
    echo "[ERROR] Existing RF-Mem process detected"
    exit 1
fi

get_progress() {
    "$PY" - <<'PY'
import json
from pathlib import Path

root = Path(
    "/root/autodl-tmp/results/RF-Mem/gpt-4.1-mini"
)

total = 0

for size in ["32k", "128k", "1M"]:
    p = root / size / "results.json"

    if not p.exists():
        continue

    records = json.loads(p.read_text())

    valid = {
        r["question_id"]
        for r in records
        if isinstance(r.get("score"), bool)
        and isinstance(r.get("model_response"), str)
        and r["model_response"].strip()
    }

    total += len(valid)

print(total)
PY
}

safe_shutdown() {
    echo "========== SHUTDOWN =========="
    echo "Reason: $1"
    date
    sync
    sleep 10
    /usr/bin/shutdown
}

stop_runner() {
    local pid="$1"

    echo "[STOP] Process group: $pid"

    kill -TERM -- "-$pid" 2>/dev/null || true
    sleep 15
    kill -KILL -- "-$pid" 2>/dev/null || true
}

FAILURES=0
ATTEMPT=0
PID=""

trap '
if [ -n "${PID:-}" ]; then
    stop_runner "$PID"
    wait "$PID" 2>/dev/null || true
fi
exit 130
' INT TERM

echo "========== RF AUTO GUARD V2 =========="
date

while true; do

    ATTEMPT=$((ATTEMPT + 1))

    BEFORE=$(get_progress)
    LAST_PROGRESS=$BEFORE
    LAST_CHANGE=$(date +%s)
    TIMED_OUT=0

    echo "========== ATTEMPT $ATTEMPT =========="
    echo "Starting progress: $BEFORE / 5990"

    setsid bash run_all_api.sh 9>&- &
    PID=$!

    echo "Runner PID: $PID"

    while kill -0 "$PID" 2>/dev/null; do

        sleep "$CHECK_INTERVAL"

        if ! kill -0 "$PID" 2>/dev/null; then
            break
        fi

        CURRENT=$(get_progress)
        NOW=$(date +%s)

        if [ "$CURRENT" -gt "$LAST_PROGRESS" ]; then

            echo "[PROGRESS] $LAST_PROGRESS -> $CURRENT"

            LAST_PROGRESS=$CURRENT
            LAST_CHANGE=$NOW
            FAILURES=0

        else

            ELAPSED=$((NOW - LAST_CHANGE))

            echo "[HEARTBEAT] Progress=$CURRENT/5990 No progress=${ELAPSED}s"

            if [ "$ELAPSED" -ge "$STALL_TIMEOUT" ]; then

                echo "[STALL] No progress for 30 minutes"

                TIMED_OUT=1
                stop_runner "$PID"
                break

            fi
        fi
    done

    if wait "$PID"; then
        RC=0
    else
        RC=$?
    fi

    PID=""

    AFTER=$(get_progress)

    echo "[EXIT CODE] $RC"
    echo "[RESULT] Before=$BEFORE After=$AFTER"

    if [ "$TIMED_OUT" -eq 0 ] &&
       [ "$RC" -eq 0 ] &&
       [ "$AFTER" -eq 5990 ]; then

        echo "[SUCCESS] All experiments completed and audited"

        safe_shutdown "All RF-Mem experiments completed"
        exit 0

    fi

    if [ "$AFTER" -gt "$BEFORE" ]; then

        FAILURES=0
        echo "[RESET] New valid results saved"

    else

        FAILURES=$((FAILURES + 1))
        echo "[FAILURE] $FAILURES/$MAX_FAILURES"

    fi

    if [ "$FAILURES" -ge "$MAX_FAILURES" ]; then

        safe_shutdown "Five consecutive attempts without progress"
        exit 1

    fi

    echo "[RETRY] Restart after ${RETRY_INTERVAL}s"
    sleep "$RETRY_INTERVAL"

done
