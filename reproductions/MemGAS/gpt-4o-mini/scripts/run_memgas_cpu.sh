#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/paper_repro/adapters
PYTHON=/root/autodl-tmp/envs/memgas/bin/python
LOG=/root/autodl-tmp/logs

mkdir -p "$LOG"

exec >> "$LOG/memgas_cpu.log" 2>&1

exec 9>"$LOG/memgas_auto_shutdown.lock"
flock -n 9 || exit 1

export CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONNOUSERSITE=1

: "${OPENAI_API_KEY:?API Key missing}"
: "${OPENAI_BASE_URL:?API Base URL missing}"

echo "===== CPU EXPERIMENT START ====="
date

cd "$ROOT/memgas_personamem_128k"

export MEMGAS_API_CONCURRENCY=1

"$PYTHON" -u run_personamem_memgas_qa_api_parallel.py

echo "===== 128K QA DONE ====="

cd "$ROOT/memgas_personamem_1m"

export MEMGAS_API_CONCURRENCY=10

"$PYTHON" -u generate_unique_sessions_api.py

echo "===== 1M MEMORY DONE ====="

echo "SUCCESS: CPU STAGES COMPLETED" \
    > "$LOG/memgas_cpu_status.txt"

sync

shutdown -h now || poweroff
