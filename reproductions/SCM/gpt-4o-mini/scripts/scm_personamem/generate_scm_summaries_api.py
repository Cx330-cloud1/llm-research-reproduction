import os
import json
import time
import hashlib
import urllib.request
import urllib.error
import tiktoken
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = Path("/root/autodl-tmp/paper_repro/adapters")
OUT = Path("/root/autodl-tmp/results/SCM/gpt-4o-mini")
MODEL = "gpt-4o-mini"
KEY = os.environ["OPENAI_API_KEY"]
URL = os.environ["OPENAI_BASE_URL"].rstrip("/") + "/chat/completions"

PREFIX = (
    "Below is a conversation between a user and an AI assistant. "
    "Please write a summary for each of them in one sentence and "
    "list them in separate paragraphs, while trying to preserve "
    "the key information of the user’s question and the assistant’s "
    "answer as much as possible.\n\n"
    "conversation content: \n\n"
)
SUFFIX = "\n\nSummary:\n"

DATASETS = [
    ("32k", "scm_personamem", 2287, None),
    ("128k", "scm_personamem_128k_dedup", 12841, 9663),
    ("1M", "scm_personamem_1m", 23502, 18736),
]

enc = tiktoken.get_encoding("p50k_base")

def read_jsonl(path):
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)

def generate(prompt):
    budget = 256
    for attempt in range(8):
        try:
            payload = {
                "model": MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": budget,
            }
            req = urllib.request.Request(
                URL,
                data=json.dumps(payload).encode(),
                headers={
                    "Authorization": "Bearer " + KEY,
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=600) as r:
                choice = json.load(r)["choices"][0]

            if choice["finish_reason"] == "length":
                if budget >= 4096:
                    raise RuntimeError("Output length limit")
                budget *= 2
                continue

            text = choice["message"]["content"]
            if choice["finish_reason"] != "stop" or not text or not text.strip():
                raise RuntimeError("Incomplete response")

            return text.strip()

        except Exception as e:
            status = getattr(e, "code", None)
            print("RETRY", attempt + 1, type(e).__name__, status, flush=True)
            if status in (400, 401, 402, 403, 404) or attempt == 7:
                raise RuntimeError("API failure: " + str(status)) from None
            time.sleep(min(2 ** attempt, 30))

    raise RuntimeError("Generation failed")

def process(row):
    raw = row["raw_text"]
    prompt = PREFIX + raw + SUFFIX
    n = len(enc.encode(prompt))
    return {
        "unit_hash": row["unit_hash"],
        "summary": raw if n <= 300 else generate(prompt),
        "source": "raw_under_300" if n <= 300 else MODEL,
        "prompt_tokens": n,
    }

def run(size, dirname, expected, expected_needed):
    src = ROOT / dirname / "unique_scm_memory_units.jsonl"
    dst = OUT / size / "scm_summaries_gpt4omini.jsonl"
    dst.parent.mkdir(parents=True, exist_ok=True)

    targets = {}
    for row in read_jsonl(src):
        h = row["unit_hash"]
        raw = row["raw_text"]
        assert hashlib.sha256(raw.encode()).hexdigest() == h
        assert h not in targets
        targets[h] = len(enc.encode(PREFIX + raw + SUFFIX))

    assert len(targets) == expected
    needed = sum(n > 300 for n in targets.values())
    if expected_needed is not None:
        assert needed == expected_needed

    done = set()
    for row in read_jsonl(dst):
        h = row["unit_hash"]
        assert h in targets and h not in done
        assert row["summary"].strip()
        assert row["source"] == (
            MODEL if targets[h] > 300 else "raw_under_300"
        )
        done.add(h)

    print(f"\n===== SCM {size} =====", flush=True)
    print("Total:", expected, "API needed:", needed,
          "Already done:", len(done), flush=True)

    def save(f, rec):
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
        done.add(rec["unit_hash"])
        print(f"[{size}] {len(done)}/{expected}", flush=True)

    with dst.open("a", encoding="utf-8") as f:
        with ThreadPoolExecutor(max_workers=10) as pool:
            batch = []

            def drain():
                errors = []
                for job in as_completed(batch):
                    try:
                        save(f, job.result())
                    except Exception as e:
                        errors.append(type(e).__name__)
                batch.clear()
                if errors:
                    raise RuntimeError(f"Batch failures: {errors}")

            for row in read_jsonl(src):
                h = row["unit_hash"]
                if h in done:
                    continue

                if targets[h] <= 300:
                    save(f, process(row))
                else:
                    batch.append(pool.submit(process, row))
                    if len(batch) >= 10:
                        drain()

            if batch:
                drain()

    assert done == set(targets)
    print(f"===== SCM {size} SUMMARY SUCCESS =====", flush=True)

for cfg in DATASETS:
    run(*cfg)

print("===== ALL SCM SUMMARIES DONE =====", flush=True)
