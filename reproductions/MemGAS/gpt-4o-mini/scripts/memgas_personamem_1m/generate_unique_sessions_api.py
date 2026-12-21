import os
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI

BASE = Path("/root/autodl-tmp/paper_repro/adapters/memgas_personamem_1m")
OUT = Path("/root/autodl-tmp/results/MemGAS/gpt-4o-mini/1M")
OUT.mkdir(parents=True, exist_ok=True)

INPUT = BASE / "unique_sessions.jsonl"
OUTPUT = OUT / "session_generations_gpt4omini.jsonl"

MODEL = "gpt-4o-mini"

SUMMARY_PROMPT = (
    "Below is an user-AI assistant dialogue memory. "
    "Please summarize the following dialogue as concisely as possible "
    "in a short paragraph, extracting the main themes and key information.\n"
)

KEYWORD_PROMPT = (
    "Below is an user-AI assistant dialogue memory. "
    "Please extract the most relevant keywords, separated by semicolon.\n"
)

client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.environ["OPENAI_BASE_URL"],
    timeout=600,
    max_retries=0,
)

def generate(instruction, entry):

    prompt = f"{instruction}\n\n{entry}\n\nYour answer:"

    max_tokens = 500

    for attempt in range(5):

        try:
            result = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=0,
                max_tokens=max_tokens,
            )

            choices = getattr(result, "choices", None)

            if not choices:
                data = result.model_dump()
                raise RuntimeError(
                    f"API_NULL_CHOICES: "
                    f"error={data.get('error')!r}, "
                    f"fields={list(data.keys())}"
                )

            choice = choices[0]

            if choice is None:
                raise RuntimeError("API_NULL_CHOICE")

            if getattr(choice, "message", None) is None:
                raise RuntimeError("API_NULL_MESSAGE")
            text = choice.message.content

            if not text or not text.strip():
                raise RuntimeError("Empty response")

            if (
                choice.finish_reason == "length"
                and max_tokens < 8000
                and attempt < 4
            ):
                old_limit = max_tokens
                max_tokens = min(max_tokens * 2, 8000)

                print(
                    f"[LENGTH EXPAND] {old_limit} -> {max_tokens}",
                    flush=True,
                )
                continue

            if choice.finish_reason != "stop":
                raise RuntimeError(
                    f"Incomplete response: {choice.finish_reason}"
                )

            return text.strip()

        except Exception as e:

            status = getattr(e, "status_code", None)

            print(
                f"Retry {attempt+1}/5: "
                f"{type(e).__name__}, status={status}, detail={str(e)}",
                flush=True,
            )

            if status in (400, 401, 402, 403, 404):
                raise

            if attempt == 4:
                raise

            time.sleep(min(2 ** (attempt + 1), 30))


def get_session_text(x):
    text = x.get("text")

    if isinstance(text, str) and text.strip():
        return text

    session = x["session"]

    assert isinstance(session, list)
    assert len(session) > 0
    assert all(isinstance(t, str) for t in session)

    return "\n\n".join(session)


def process(x):
    return {
        "hash": x["hash"],
        "summary": generate(
            SUMMARY_PROMPT, get_session_text(x)
        ),
        "keywords": generate(
            KEYWORD_PROMPT, get_session_text(x)
        ),
    }

def load_jsonl(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]

sessions = load_jsonl(INPUT)

done = {
    x["hash"]: x
    for x in load_jsonl(OUTPUT)
    if x.get("summary") and x.get("keywords")
}

pending = [
    x for x in sessions
    if x["hash"] not in done
]

workers = int(os.getenv("MEMGAS_API_CONCURRENCY", "3"))

print("Total:", len(sessions), flush=True)
print("Already done:", len(done), flush=True)
print("Pending:", len(pending), flush=True)
print("Concurrency:", workers, flush=True)

with OUTPUT.open("a", encoding="utf-8") as out:
    with ThreadPoolExecutor(max_workers=workers) as pool:

        futures = {
            pool.submit(process, x): x["hash"]
            for x in pending
        }

        for future in as_completed(futures):

            try:
                row = future.result()
            except Exception as e:
                print(
                    f"[DEFERRED MEMORY] {futures[future]} "
                    f"{type(e).__name__}: {e}",
                    flush=True,
                )
                continue

            out.write(
                json.dumps(
                    row, ensure_ascii=False
                ) + "\n"
            )

            out.flush()
            done[row["hash"]] = row

            print(
                f"[MEMORY {len(done)}/{len(sessions)}] "
                f"{row['hash'][:12]}",
                flush=True,
            )

assert set(done) == {x["hash"] for x in sessions}

print("===== MEMGAS MEMORY GENERATION DONE =====")

# ===== ADAPTIVE MEMORY PATCH =====
