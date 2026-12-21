import sys
import json
import torch

from pathlib import Path
from transformers import AutoTokenizer, AutoModel

size = sys.argv[1]

configs = {
    "128k": ("128k", 1249, 2727),
    "1m": ("1M", 2090, 2674),
}

label, ns, nq = configs[size]

ROOT = Path("/root/autodl-tmp/paper_repro")

BASE = ROOT / "adapters" / f"memgas_personamem_{size}"

OUT = (
    Path("/root/autodl-tmp/results/MemGAS/gpt-4o-mini")
    / label
)

MODEL = ROOT / "MemGAS/facebook/contriever"

OLD = BASE / f"personamem_{size}_contriever_cache.pt"

NEW = OUT / "personamem_contriever_cache_gpt4omini.pt"

BATCH_SIZE = 32
DEVICE = "cuda:0"

def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]

sessions = load_jsonl(BASE / "unique_sessions.jsonl")

generations = load_jsonl(
    OUT / "session_generations_gpt4omini.jsonl"
)

assert len(sessions) == ns
assert len(generations) == ns

session_map = {
    x["hash"]: x for x in sessions
}

generation_map = {
    x["hash"]: x for x in generations
}

assert len(session_map) == ns
assert len(generation_map) == ns

cache = torch.load(OLD, map_location="cpu")

hashes = cache["session_hashes"]

assert len(hashes) == ns
assert len(set(hashes)) == ns

assert set(hashes) == set(session_map)
assert set(hashes) == set(generation_map)

assert len(cache["question_ids"]) == nq
assert len(set(cache["question_ids"])) == nq

for name in ["raw", "turn_mean", "summary", "keyword", "hybrid"]:
    assert tuple(cache[name].shape) == (ns, 768)
    assert torch.isfinite(cache[name]).all()

assert tuple(cache["question_embeddings"].shape) == (nq, 768)

assert torch.isfinite(
    cache["question_embeddings"]
).all()

print("===== CACHE COMPATIBILITY OK =====", flush=True)

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL),
    local_files_only=True,
)

model = AutoModel.from_pretrained(
    str(MODEL),
    local_files_only=True,
).to(DEVICE)

model.eval()

@torch.inference_mode()
def embed(texts, name):

    result = []

    for start in range(0, len(texts), BATCH_SIZE):

        batch = texts[start:start+BATCH_SIZE]

        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(DEVICE)

        hidden = model(**inputs).last_hidden_state

        mask = inputs["attention_mask"].unsqueeze(-1)

        result.append(
            (
                (hidden * mask).sum(dim=1)
                / mask.sum(dim=1)
            ).cpu()
        )

        print(
            f"[{name}] "
            f"{min(start+BATCH_SIZE,len(texts))}"
            f"/{len(texts)}",
            flush=True,
        )

    return torch.cat(result, dim=0)

summary = []
keyword = []
hybrid = []

for h in hashes:

    raw = "\n".join(session_map[h]["session"])

    g = generation_map[h]

    assert isinstance(g["summary"], str)
    assert isinstance(g["keywords"], str)
    assert g["summary"].strip()
    assert g["keywords"].strip()

    summary.append(g["summary"])
    keyword.append(g["keywords"])

    hybrid.append(
        f"{g['summary']} {g['keywords']} {raw}"
    )

for name, texts in [
    ("summary", summary),
    ("keyword", keyword),
    ("hybrid", hybrid),
]:

    new_tensor = embed(texts, name)

    assert new_tensor.shape == cache[name].shape
    assert torch.isfinite(new_tensor).all()

    cache[name] = new_tensor

cache["meta"]["memory_generation_model"] = "gpt-4o-mini"

cache["meta"]["reused_embeddings"] = [
    "raw",
    "turn_mean",
    "question_embeddings",
]

cache["meta"]["updated_embeddings"] = [
    "summary",
    "keyword",
    "hybrid",
]

cache["meta"]["source_cache"] = str(OLD)

tmp = NEW.with_suffix(".pt.tmp")
torch.save(cache, tmp)
tmp.replace(NEW)

print("Saved:", NEW, flush=True)
print("===== CACHE UPDATE DONE =====", flush=True)
