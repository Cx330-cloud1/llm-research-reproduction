import os
import sys
import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path("/root/autodl-tmp")
PYTHON = ROOT / "envs/rfmem/bin/python"
DATA = ROOT / "datasets/PersonaMem/data"
WORK = ROOT / "paper_repro/RF-Mem-personamem"

assert sys.prefix == str(ROOT / "envs/rfmem")

if not os.environ.get("OPENAI_API_KEY"):
    raise RuntimeError("Missing OPENAI_API_KEY")

SIZE = sys.argv[1] if len(sys.argv) > 1 else "32k"
assert SIZE in {"32k", "128k", "1M"}

BATCH_SIZE = 10

OUT = ROOT / "results/RF-Mem/gpt-4.1-mini" / SIZE
OUT.mkdir(parents=True, exist_ok=True)

questions = DATA / f"questions_{SIZE}.csv"
contexts = DATA / f"shared_contexts_{SIZE}.jsonl"

df = pd.read_csv(questions)

final_json = OUT / "results.json"
final_csv = OUT / "results.csv"

done = {}

if final_json.exists():
    for item in json.loads(final_json.read_text()):
        done[item["question_id"]] = item

def save():
    records = [
        done[qid]
        for qid in df["question_id"]
        if qid in done
    ]

    tmp = OUT / "results.json.tmp"
    tmp.write_text(
        json.dumps(
            records,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )
    tmp.replace(final_json)

    pd.DataFrame(records).to_csv(
        final_csv, index=False
    )

for start in range(0, len(df), BATCH_SIZE):

    batch = df.iloc[start:start+BATCH_SIZE]
    pending = batch[
        ~batch["question_id"].isin(done)
    ]

    if pending.empty:
        continue

    batch_dir = OUT / f"batch_{start:05d}"
    batch_dir.mkdir(exist_ok=True)

    batch_csv = batch_dir / "questions.csv"
    batch_out = batch_dir / "predictions.csv"

    pending.to_csv(batch_csv, index=False)

    cmd = [
        str(PYTHON), "-u", "main_batch.py",
        "--api", "yes",
        "--step", "evaluate",
        "--mode", "RF-Mem",
        "--rag", "yes",
        "--slm_class", "no",
        "--topk", "10",
        "--B", "3",
        "--F", "3",
        "--alpha", "0.8",
        "--tau", "0.20",
        "--retri_name", "multi-qa-MiniLM-L6-cos-v1",
        "--question_path", str(batch_csv),
        "--context_path", str(contexts),
        "--result_path", str(batch_out),
    ]

    print(
        f"\n===== {SIZE} BATCH {start} =====",
        flush=True
    )

    subprocess.run(
        cmd,
        cwd=WORK,
        check=True
    )

    records = json.loads(
        batch_out.with_suffix(".json").read_text()
    )

    expected = set(pending["question_id"])
    valid = set()

    for item in records:
        qid = item["question_id"]
        response = item.get("model_response")

        if qid not in expected:
            continue

        if isinstance(response, str) and response.strip():
            if isinstance(item.get("score"), bool):
                done[qid] = item
                valid.add(qid)

    save()

    print(
        f"Completed: {len(done)}/{len(df)}",
        flush=True
    )

    missing = expected - valid

    if missing:
        print("Incomplete IDs:", sorted(missing))
        raise RuntimeError(
            "Incomplete batch. Restart to retry."
        )

correct = sum(
    item["score"] is True
    for item in done.values()
)

print("\n===== FINAL RESULTS =====")
print("Dataset:", SIZE)
print("Completed:", len(done))
print("Correct:", correct)
print("Accuracy:", correct / len(done))
print("Saved:", final_json)
