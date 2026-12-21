import json
import re
from collections import defaultdict
from pathlib import Path

import os
import time
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed


BASE = Path("/root/autodl-tmp/paper_repro/adapters/memgas_personamem_128k")


MODEL_NAME = "gpt-4o-mini"
WORKERS = int(os.getenv("MEMGAS_API_CONCURRENCY", "10"))

OUT = Path("/root/autodl-tmp/results/MemGAS/gpt-4o-mini/128k")
OUT.mkdir(parents=True, exist_ok=True)


RETRIEVAL_PATH = OUT / "retrieval_gpt4omini.jsonl"
MEMORY_GEN_PATH = OUT / "session_generations_gpt4omini.jsonl"

FILTER_CACHE = OUT / "personamem_memgas_filter_gpt4omini.jsonl"
ANSWER_CACHE = OUT / "personamem_memgas_answers_gpt4omini.jsonl"
METRICS_PATH = OUT / "personamem_memgas_metrics_gpt4omini.json"


# ------------------------------------------------------------
# Official MemGAS filtering prompt
# Compatibility adaptation:
# PersonaMem has no real session/question dates, so date fields
# are omitted rather than fabricated.
# ------------------------------------------------------------

PROMPT_MULTIGRAN = """
You are an intelligent dialog bot. You will be shown History Dialogs and corresponding multi-granular information.
Filter the History Dialogs, summaries, and keywords to extract only the parts directly relevant to the Question. Preserve original tokens, do not paraphrase. Remove irrelevant turns, redundant info, and non-essential details.

History Dialogs: {retrieved_texts}

Question: {question}
Answer:
"""


# ------------------------------------------------------------
# MemGAS final-generation framing +
# PersonaMem-v1 official MCQ instruction/interface.
# ------------------------------------------------------------

PERSONAMEM_INSTRUCTION = (
    "Find the most appropriate model response and give your final "
    "answer (a), (b), (c), or (d) after the special token "
    "<final_answer>."
)

PROMPT_FINAL = """
You are an intelligent dialog bot. You will be shown History Dialogs. Please read, memorize, and understand the given Dialogs, then generate one concise, coherent and helpful response for the Question.

History Dialogs: {filtered_text}

Question: {question}

{instruction}

{all_options}
"""


def load_jsonl(path):
    rows = []

    if not path.exists():
        return rows

    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    return rows


print("===== LOAD DATA =====", flush=True)

retrieval_rows = load_jsonl(RETRIEVAL_PATH)
memory_rows = load_jsonl(MEMORY_GEN_PATH)

assert len(retrieval_rows) == 2727
assert len(memory_rows) == 1249

memory_by_hash = {}

for x in memory_rows:
    h = x["hash"]
    assert h not in memory_by_hash
    memory_by_hash[h] = x

print("retrieval questions:", len(retrieval_rows), flush=True)
print("memory generations:", len(memory_by_hash), flush=True)


# ------------------------------------------------------------
# Load tokenizer/model
# ------------------------------------------------------------


client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.environ["OPENAI_BASE_URL"],
    timeout=600,
    max_retries=0,
)

def generate(prompt, max_new_tokens):

    token_limit = 16000 if max_new_tokens >= 4000 else 8192

    for attempt in range(5):
        try:
            result = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=0,
                max_tokens=max_new_tokens,
            )

            choice = result.choices[0]
            text = choice.message.content

            if not isinstance(text, str) or not text.strip():
                raise RuntimeError("Empty API response")

            if (
                choice.finish_reason == "length"
                and max_new_tokens < token_limit
                and attempt < 4
            ):
                old_limit = max_new_tokens
                max_new_tokens = min(
                    max_new_tokens * 2, token_limit
                )

                print(
                    f"[LENGTH EXPAND] "
                    f"{old_limit} -> {max_new_tokens}",
                    flush=True,
                )
                continue

            if choice.finish_reason != "stop":
                raise RuntimeError(
                    f"Incomplete response: {choice.finish_reason}"
                )

            tokens = (
                result.usage.prompt_tokens
                if result.usage else None
            )

            return text.strip(), tokens

        except Exception as e:
            status = getattr(e, "status_code", None)

            print(
                f"API Retry {attempt+1}/5: "
                f"{type(e).__name__}, status={status}, detail={str(e)}",
                flush=True,
            )

            if status in (400, 401, 402, 403, 404):
                raise

            if attempt == 4:
                raise

            time.sleep(min(2 ** (attempt + 1), 30))


def _extract_only_options(text):
    text = text.lower()

    in_parens = re.findall(
        r"\(([a-d])\)",
        text,
    )

    if in_parens:
        return set(in_parens)

    return set(
        re.findall(
            r"\b([a-d])\b",
            text,
        )
    )


def extract_answer(predicted_answer, correct_answer):
    """
    Mirrors PersonaMem v1 Evaluation.extract_answer().
    """

    correct = (
        str(correct_answer)
        .lower()
        .strip("() ")
    )

    full_response = predicted_answer or ""

    predicted = full_response.strip()

    if "<final_answer>" in predicted:
        predicted = (
            predicted
            .split("<final_answer>")[-1]
            .strip()
        )

    if predicted.endswith("</final_answer>"):
        predicted = predicted[
            :-len("</final_answer>")
        ].strip()

    pred_options = _extract_only_options(
        predicted
    )

    if pred_options == {correct}:
        return True, predicted, sorted(pred_options)

    # PersonaMem official fallback:
    # inspect whole response if needed.
    response_options = _extract_only_options(
        full_response
    )

    if response_options == {correct}:
        return True, predicted, sorted(response_options)

    return False, predicted, sorted(pred_options)


# ------------------------------------------------------------
# Stage 1: MemGAS top-3 multigranularity filtering
# ------------------------------------------------------------


def filter_one(sample):

    qid = str(sample["question_id"])

    top3 = sample["retrieval_results"]["ranked_items"][:3]
    assert len(top3) == 3

    retrieved_texts = ""

    for item in top3:
        h = item["session_hash"]
        memory = memory_by_hash[h]

        retrieved_texts += (
            "\nSession Content:\n"
            f"{str(item['session'])}\n\n"
            "Session Summary:\n"
            f"{memory['summary']}\n"
            "Session Keyword:\n"
            f"{memory['keywords']}\n"
        )

    prompt = PROMPT_MULTIGRAN.format(
        retrieved_texts=retrieved_texts,
        question=sample["question"],
    )

    response, tokens = generate(prompt, 4000)

    return {
        "question_id": qid,
        "question_type": sample["question_type"],
        "prompt_tokens": tokens,
        "response": response,
    }


def answer_one(sample):

    qid = str(sample["question_id"])

    prompt = PROMPT_FINAL.format(
        filtered_text=existing_filter[qid]["response"],
        question=sample["question"],
        instruction=PERSONAMEM_INSTRUCTION,
        all_options=sample["all_options"],
    )

    response, tokens = generate(prompt, 512)

    correct, parsed, found = extract_answer(
        response,
        sample["correct_answer"],
    )

    return {
        "question_id": qid,
        "persona_id": sample["persona_id"],
        "question_type": sample["question_type"],
        "question": sample["question"],
        "all_options": sample["all_options"],
        "correct_answer": sample["correct_answer"],
        "prompt_tokens": tokens,
        "response": response,
        "parsed_answer": parsed,
        "options_found": found,
        "score": bool(correct),
    }


def run_stage(label, path, worker):

    expected = {
        str(x["question_id"])
        for x in retrieval_rows
    }

    assert len(expected) == 2727

    rows = load_jsonl(path)

    done = {
        str(x["question_id"]): x
        for x in rows
    }

    assert len(done) == len(rows)
    assert set(done).issubset(expected)

    for row in done.values():
        assert row["response"].strip()
        if label == "ANSWER":
            assert isinstance(row["score"], bool)

    pending = [
        x for x in retrieval_rows
        if str(x["question_id"]) not in done
    ]

    print(
        f"===== {label} =====",
        f"done={len(done)}",
        f"pending={len(pending)}",
        f"workers={WORKERS}",
        flush=True,
    )

    with path.open("a", encoding="utf-8") as out:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:

            for start in range(0, len(pending), WORKERS):

                batch = pending[start:start+WORKERS]

                futures = {
                    pool.submit(worker, x): x
                    for x in batch
                }

                errors = []

                for future in as_completed(futures):

                    try:
                        row = future.result()
                    except Exception as e:
                        qid = futures[future]["question_id"]
                        errors.append(str(qid))

                        print(
                            f"[FAILED] {label} {qid} "
                            f"{type(e).__name__}",
                            flush=True,
                        )
                        continue

                    qid = row["question_id"]

                    out.write(
                        json.dumps(
                            row, ensure_ascii=False
                        ) + "\n"
                    )
                    out.flush()

                    done[qid] = row

                    extra = (
                        f" score={int(row['score'])}"
                        if "score" in row
                        else f" chars={len(row['response'])}"
                    )

                    print(
                        f"[{label} {len(done)}/2727]"
                        f" qid={qid}{extra}",
                        flush=True,
                    )

                if errors:
                    print(
                        f"[DEFERRED] {label}: {errors}",
                        flush=True,
                    )

    assert set(done) == expected

    print(f"===== {label} DONE =====", flush=True)

    return done


existing_filter = run_stage(
    "FILTER", FILTER_CACHE, filter_one
)

existing_answers = run_stage(
    "ANSWER", ANSWER_CACHE, answer_one
)


answers = [
    existing_answers[
        str(x["question_id"])
    ]
    for x in retrieval_rows
]

total = len(answers)
correct = sum(
    int(x["score"])
    for x in answers
)

overall_acc = correct / total


by_type = defaultdict(
    lambda: {
        "total": 0,
        "correct": 0,
    }
)

unparsed = 0

for x in answers:
    qt = x["question_type"]

    by_type[qt]["total"] += 1
    by_type[qt]["correct"] += int(
        x["score"]
    )

    if not x["options_found"]:
        unparsed += 1


per_type = {}

for qt in sorted(by_type):
    n = by_type[qt]["total"]
    c = by_type[qt]["correct"]

    per_type[qt] = {
        "total": n,
        "correct": c,
        "accuracy": c / n,
    }


metrics = {
    "benchmark": "PersonaMem-128k",

    "method": "MemGAS",

    "retrieval_parameters": {
        "topk_sessions": 3,
        "num_seednodes": 15,
        "mem_threshold": 30,
        "n_components": 2,
        "damping": 0.1,
        "temp": 0.2,
    },

    "generator": {
        "model": "gpt-4o-mini",
        "filter_max_new_tokens": 4000,
        "filter_adaptive_max_new_tokens": 16000,
        "answer_max_new_tokens": 512,
        "answer_adaptive_max_new_tokens": 8192,
        "temperature": 0,
    },

    "compatibility_notes": [
        "GPT-4o-mini used for memory construction, filtering and generation",
        "PersonaMem has no real session/question date; unavailable date fields omitted",
        "official generation_multigran.py duplicates the same filtered response topk times in stage 2; this benchmark includes the filtered response once",
        "PersonaMem-v1 MCQ answer interface and extraction logic used for final ACC",
    ],

    "total": total,
    "correct": correct,
    "overall_accuracy": overall_acc,
    "unparsed": unparsed,

    "per_question_type": per_type,
}


with open(
    METRICS_PATH,
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        metrics,
        f,
        ensure_ascii=False,
        indent=2,
    )


print("\n===== FINAL METRICS =====", flush=True)

print(
    f"overall: {correct}/{total}"
    f" = {overall_acc * 100:.2f}%",
    flush=True,
)

print(
    "unparsed:",
    unparsed,
    flush=True,
)

for qt, x in per_type.items():
    print(
        f"{qt}:"
        f" {x['correct']}/{x['total']}"
        f" = {x['accuracy'] * 100:.2f}%",
        flush=True,
    )

print(
    "metrics saved:",
    METRICS_PATH,
    flush=True,
)

print(
    "PERSONAMEM_MEMGAS_QA_OK",
    flush=True,
)
