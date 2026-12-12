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

: "${OPENAI_API_KEY:?Missing OPENAI_API_KEY}"

echo "========== RF-Mem ALL START =========="
date

for SIZE in 32k 128k 1M; do

    echo "========== START $SIZE =========="
    date

    "$PY" -u run_personamem_api.py "$SIZE" \
        2>&1 | tee -a "$LOG/rf_${SIZE}_api_all.log"

    # 严格检查结果完整性
    "$PY" - "$SIZE" <<'PY'
import sys
import json
import csv
from pathlib import Path

size = sys.argv[1]
root = Path("/root/autodl-tmp")

data = root / f"datasets/PersonaMem/data/questions_{size}.csv"
out = root / f"results/RF-Mem/gpt-4.1-mini/{size}/results.json"

with data.open() as f:
    expected = [r["question_id"] for r in csv.DictReader(f)]

records = json.loads(out.read_text())
ids = [r["question_id"] for r in records]

assert len(records) == len(expected), "Incomplete results"
assert len(ids) == len(set(ids)), "Duplicate IDs"
assert set(ids) == set(expected), "ID mismatch"
assert all(isinstance(r.get("score"), bool) for r in records)
assert all(
    isinstance(r.get("model_response"), str)
    and r["model_response"].strip()
    for r in records
), "Empty response"

correct = sum(r["score"] is True for r in records)

metrics = {
    "dataset": size,
    "model": "gpt-4.1-mini",
    "total": len(records),
    "correct": correct,
    "incorrect": len(records) - correct,
    "accuracy": correct / len(records),
    "missing": 0,
    "duplicate_ids": 0,
    "empty_responses": 0
}

(out.parent / "metrics.json").write_text(
    json.dumps(metrics, indent=2)
)

print(json.dumps(metrics, indent=2))
print("AUDIT PASSED:", size)
PY

    echo "========== FINISHED $SIZE =========="
    date

done

echo "========== ALL EXPERIMENTS FINISHED =========="
date
