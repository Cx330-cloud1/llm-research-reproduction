import ast
import os
import re
import json
import time
import urllib.request
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import tiktoken

ROOT = Path("/root/autodl-tmp/paper_repro/adapters")
OUT = Path("/root/autodl-tmp/results/SCM/gpt-4o-mini")
HERE = ROOT / "scm_personamem"

MODEL = "gpt-4o-mini"
KEY = os.environ["OPENAI_API_KEY"]
URL = os.environ["OPENAI_BASE_URL"].rstrip("/") + "/chat/completions"
enc = tiktoken.get_encoding("p50k_base")

DATASETS = [
    ("32k", "scm_personamem", 589, 2287),
    ("128k", "scm_personamem_128k_dedup", 2727, 12841),
    ("1M", "scm_personamem_1m", 2674, 23502),
]

def extract_prompt(filename, name):
    tree = ast.parse((HERE / filename).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return ast.literal_eval(node.value)
    raise RuntimeError("Prompt not found: " + name)

JUDGE = extract_prompt(
    "run_scm_controller_multi.py", "judge_prompt"
)
HISTORY = extract_prompt(
    "run_scm_personamem_qa_multi.py", "EN_HISTORY_AGENT_PROMPT"
)
NO_HISTORY = extract_prompt(
    "run_scm_personamem_qa_multi.py", "EN_NO_HISTORY_AGENT_PROMPT"
)

def rows(path):
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)

def index(path, key):
    result = {}
    for row in rows(path):
        k = row[key]
        assert k not in result, (path, k)
        result[k] = row
    return result

def save(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())

def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    os.replace(tmp, path)

def tok(text):
    return len(enc.encode(text))

def api(prompt, budget):
    for attempt in range(5):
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
            with urllib.request.urlopen(req, timeout=600) as f:
                result = json.load(f)

            choices = result.get("choices")
            if not choices:
                raise RuntimeError("Empty API choices")

            choice = choices[0]
            text = (choice.get("message") or {}).get("content")

            if choice.get("finish_reason") == "length":
                if budget >= 4096:
                    raise RuntimeError("Output too long")
                budget *= 2
                continue

            if choice.get("finish_reason") != "stop":
                raise RuntimeError("Incomplete API response")

            if not isinstance(text, str) or not text.strip():
                raise RuntimeError("Empty API content")

            return text.strip()

        except Exception as e:
            status = getattr(e, "code", None)
            print("API RETRY", attempt + 1, type(e).__name__,
                  status, flush=True)

            if status in (400, 401, 402, 403, 404):
                raise RuntimeError("API HTTP " + str(status)) from None

            if attempt == 4:
                raise

            time.sleep(min(2 ** attempt, 30))

    raise RuntimeError("API retries exhausted")

def options(value):
    if isinstance(value, list):
        return value
    try:
        result = json.loads(value)
    except Exception:
        result = ast.literal_eval(value)
    assert isinstance(result, list)
    return result

def normalize(value):
    match = re.fullmatch(r"\(?([abcd])\)?", str(value).strip().lower())
    assert match, value
    return "(" + match.group(1) + ")"

def parse_answer(text):
    region = text
    source = "full_response"

    if "<final_answer>" in text:
        region = text.rsplit("<final_answer>", 1)[1]
        region = region.split("</final_answer>", 1)[0]
        source = "final_answer"

    found = sorted(set(re.findall(r"\(([abcd])\)", region.lower())))

    if len(found) != 1 and source == "final_answer":
        found = sorted(set(re.findall(r"\(([abcd])\)", text.lower())))
        source = "fallback_full_response"

    labels = ["(" + x + ")" for x in found]
    return labels[0] if len(labels) == 1 else None, labels, source

def run(size, dirname, nq, nu):
    base = ROOT / dirname
    out = OUT / size

    units = {
        x["unit_hash"]: x["raw_text"]
        for x in rows(base / "unique_scm_memory_units.jsonl")
    }
    summaries = {
        x["unit_hash"]: x["summary"]
        for x in rows(out / "scm_summaries_gpt4omini.jsonl")
    }
    retrieval = index(
        out / "scm_top6_retrieval_gpt4omini.jsonl", "question_id"
    )

    metadata = base / "question_metadata.jsonl"
    if not metadata.exists():
        metadata = base / "personamem_scm_32k.jsonl"

    questions = {}
    for x in rows(metadata):
        qid = x["question_id"]
        assert qid not in questions
        questions[qid] = {
            k: x[k] for k in (
                "question_id", "question", "question_type",
                "all_options", "correct_answer"
            )
        }

    assert len(units) == nu
    assert set(units) == set(summaries)
    assert len(questions) == nq
    assert set(questions) == set(retrieval)

    controller_path = out / "scm_controller_gpt4omini.jsonl"
    answer_path = out / "personamem_scm_answers_gpt4omini.jsonl"
    metrics_path = out / "personamem_scm_metrics_gpt4omini.json"

    controller = index(controller_path, "question_id")
    answers = index(answer_path, "question_id")

    targets = {
        qid for qid, r in retrieval.items()
        if r["needs_controller"]
    }

    assert set(controller) <= targets
    assert set(answers) <= set(questions)

    print(f"\n===== SCM {size} =====", flush=True)
    print("Controller:", len(controller), "/", len(targets), flush=True)
    print("QA:", len(answers), "/", nq, flush=True)

    judge_cache = {}

    def can_answer(content, query):
        key = (content, query)
        if key not in judge_cache:
            response = api(
                JUDGE.format(content=content, query=query), 64
            )
            judge_cache[key] = ("(B)" not in response, response)
        return judge_cache[key]

    def previous(h):
        return units[h] if tok(units[h]) < 500 else summaries[h]

    def control(qid):
        r = retrieval[qid]
        query = questions[qid]["question"]
        hashes = r["controller_top_hashes"]
        indices = r["controller_top_indices"]
        flags = ["raw"] * len(hashes)
        decisions = []

        def budget():
            return tok(previous(r["previous_hash"])) + sum(
                tok(summaries[h] if flag == "summary" else units[h])
                for h, flag in zip(hashes, flags)
                if flag != "drop"
            )

        assert budget() > 2500
        rounds = 0

        while budget() > 2500:
            rounds += 1

            for pos, h in enumerate(hashes):
                decision = {
                    "round": rounds,
                    "candidate_position": pos,
                    "history_index": indices[pos],
                    "unit_hash": h,
                }

                if rounds == 1:
                    if pos < len(hashes) - 1:
                        ok, response = can_answer(units[h], query)
                        decision["raw_model_output"] = response

                        if not ok:
                            choice = "drop"
                        else:
                            ok, response = can_answer(summaries[h], query)
                            decision["summary_model_output"] = response
                            choice = "summary" if ok else "raw"
                    else:
                        choice = "raw"
                else:
                    choice = "summary" if flags[pos] == "raw" else flags[pos]

                flags[pos] = choice
                decision["choice"] = choice
                decisions.append(decision)

                if rounds > 1 and budget() <= 2500:
                    break

            if rounds > 10:
                raise RuntimeError("Controller did not converge: " + qid)

        positions = {idx: pos for pos, idx in enumerate(indices)}
        pieces = []

        for idx, h in zip(
            r["chronological_top_indices"],
            r["chronological_top_hashes"]
        ):
            flag = flags[positions[idx]]
            if flag != "drop":
                pieces.append(
                    summaries[h] if flag == "summary" else units[h]
                )

        return {
            "question_id": qid,
            "controller_top_indices": indices,
            "controller_top_hashes": hashes,
            "chronological_top_indices": r["chronological_top_indices"],
            "chronological_top_hashes": r["chronological_top_hashes"],
            "flags_controller_order": flags,
            "final_budget_tokens": budget(),
            "rounds": rounds,
            "decisions": decisions,
            "retrieve_history_text": "\n\n".join(pieces) + "\n\n" if pieces else "",
        }

    for qid in sorted(targets - set(controller)):
        rec = control(qid)
        save(controller_path, rec)
        controller[qid] = rec
        print(f"[CONTROLLER {size}] {len(controller)}/{len(targets)}",
              flush=True)

    assert set(controller) == targets

    def answer(qid):
        q = questions[qid]
        r = retrieval[qid]
        prev = previous(r["previous_hash"])

        if qid in controller:
            history = controller[qid]["retrieve_history_text"]
            mode = "controller"
        else:
            history = "\n\n".join(
                units[h] for h in r["chronological_top_hashes"]
            ) + "\n\n"
            mode = "raw_top6"

        option_text = "\n".join(str(x) for x in options(q["all_options"]))

        query = (
            f"{q['question']}\n\n"
            "Choose the single best answer from the options below.\n\n"
            f"{option_text}\n\n"
            "Your final answer must contain exactly one option label from (a), (b), (c), or (d).\n"
            "End your response using exactly this format:\n"
            "<final_answer>(a)</final_answer>\n"
            "Replace (a) with the correct option label."
        )

        template = HISTORY if history else NO_HISTORY
        prompt = template.format(
            history_turn_text=history,
            pre_turn_text=prev,
            input=query,
        )

        response = api(prompt, 512)
        parsed, found, source = parse_answer(response)
        gold = normalize(q["correct_answer"])

        return {
            "question_id": qid,
            "question_type": q["question_type"],
            "question": q["question"],
            "correct_answer": gold,
            "parsed_answer": parsed,
            "correct": parsed == gold,
            "options_found": found,
            "parser_source": source,
            "response": response,
            "memory_meta": {
                "retrieval_mode": mode,
                "previous_mode": r["previous_mode"],
                "previous_hash": r["previous_hash"],
            },
        }

    pending = [qid for qid in questions if qid not in answers]

    with ThreadPoolExecutor(max_workers=10) as pool:
        for start in range(0, len(pending), 10):
            jobs = {
                pool.submit(answer, qid): qid
                for qid in pending[start:start + 10]
            }
            errors = []

            for job in as_completed(jobs):
                try:
                    rec = job.result()
                    save(answer_path, rec)
                    answers[rec["question_id"]] = rec

                    print(f"[QA {size}] {len(answers)}/{nq} "
                          f"correct={rec['correct']}", flush=True)
                except Exception as e:
                    errors.append(jobs[job])
                    print("FAILED", jobs[job], type(e).__name__, flush=True)

            if errors:
                raise RuntimeError("Batch failed; resume required")

    assert set(answers) == set(questions)

    stats = defaultdict(lambda: {
        "correct": 0, "total": 0, "unparsed": 0
    })

    for rec in answers.values():
        s = stats[rec["question_type"]]
        s["total"] += 1
        s["correct"] += int(rec["correct"])
        s["unparsed"] += int(rec["parsed_answer"] is None)

    for s in stats.values():
        s["accuracy"] = s["correct"] / s["total"]

    correct = sum(s["correct"] for s in stats.values())
    unparsed = sum(s["unparsed"] for s in stats.values())

    metrics = {
        "method": "SCM",
        "dataset": "PersonaMem-" + size,
        "setting": "compatibility",
        "text_llm": MODEL,
        "embedding": "Contriever",
        "similar_top_k": 6,
        "max_history_tokens": 2500,
        "max_previous_turn_tokens": 500,
        "questions": nq,
        "correct": correct,
        "overall_accuracy": correct / nq,
        "unparsed": unparsed,
        "controller_triggered": len(targets),
        "per_question_type": dict(stats),
    }

    atomic_json(metrics_path, metrics)

    print(f"===== SCM {size} SUCCESS =====", flush=True)
    print(f"Accuracy: {correct}/{nq} = {correct/nq:.2%}", flush=True)
    print("Unparsed:", unparsed, flush=True)

    for name, s in stats.items():
        print(name, s, flush=True)

    print("Metrics:", metrics_path, flush=True)

for cfg in DATASETS:
    run(*cfg)

print("===== ALL SCM EXPERIMENTS SUCCESS =====", flush=True)
