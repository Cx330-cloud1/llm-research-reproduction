#!/usr/bin/env bash

set -euo pipefail

ROOT=/root/autodl-tmp/paper_repro/adapters
PYTHON=/root/autodl-tmp/envs/memgas/bin/python
LOG=/root/autodl-tmp/logs

mkdir -p "$LOG"

export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false

export MEMGAS_API_CONCURRENCY="${MEMGAS_API_CONCURRENCY:-15}"

: "${OPENAI_API_KEY:?API Key is missing}"
: "${OPENAI_BASE_URL:?API Base URL is missing}"

for SIZE in "$@"
do
    cd "$ROOT/memgas_personamem_$SIZE"

    echo "===== MEMGAS $SIZE: MEMORY ====="

    "$PYTHON" -u generate_unique_sessions_api.py \
        2>&1 | tee -a "$LOG/memgas_${SIZE}_memory_api.log"

    echo "===== MEMGAS $SIZE: EMBEDDINGS ====="

    "$PYTHON" -u "$ROOT/update_memgas_cache_api.py" "$SIZE" \
        2>&1 | tee -a "$LOG/memgas_${SIZE}_embedding_api.log"

    echo "===== MEMGAS $SIZE: RETRIEVAL ====="

    "$PYTHON" -u run_personamem_retrieval_api.py \
        2>&1 | tee -a "$LOG/memgas_${SIZE}_retrieval_api.log"

    echo "===== MEMGAS $SIZE: QA ====="

    "$PYTHON" -u run_personamem_memgas_qa_api_parallel.py \
        2>&1 | tee -a "$LOG/memgas_${SIZE}_qa_api.log"

    echo "===== MEMGAS $SIZE ALL DONE ====="
done

echo "===== ALL REQUESTED MEMGAS EXPERIMENTS DONE ====="
