"""Retrieval evaluation: does the KB return an article with the right intent?

For N dev messages spread across intents (see triage.data.eval_sample) we
retrieve the top 3 chunks and check:
  hit@1: the top chunk comes from an article with the correct intent
  hit@3: any of the top 3 chunks does
Zero LLM calls: only local embeddings.

Run: .venv\\Scripts\\python -m triage.cli eval-retrieval --n 100 --out retrieval_baseline.json
"""

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from triage.config import DEFAULT_EMBEDDING_MODEL
from triage.data import EVAL_SAMPLING, eval_sample, load_split
from triage.retriever import CHUNK_SIZE, KB_DIR, get_retriever

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def run(n: int = 100, out_name: str = "retrieval_latest.json") -> dict:
    # Spread across intents (dev.csv is grouped by intent, so head(n) is not).
    dev = eval_sample(load_split("dev"), n)
    retriever = get_retriever(k=3)

    hits1 = hits3 = 0
    wrong = Counter()
    for message, expected in zip(dev["instruction"], dev["intent"]):
        retrieved = [d.metadata["intent"] for d in retriever.invoke(message)]
        hits1 += retrieved[0] == expected
        hits3 += expected in retrieved
        if retrieved[0] != expected:
            wrong[f"{expected} -> {retrieved[0]}"] += 1

    total = len(dev)
    summary = {
        "n": total,
        "hit@1": round(hits1 / total, 3),
        "hit@3": round(hits3 / total, 3),
        "top_wrong_matches": dict(wrong.most_common(10)),
        "sampling": EVAL_SAMPLING,
        "n_intents_covered": int(dev["intent"].nunique()),  # int(): numpy ints are not JSON
        "intents_covered": sorted(dev["intent"].unique()),
        "kb_has_example_questions": any(
            "## Example customer questions" in p.read_text(encoding="utf-8") for p in KB_DIR.glob("*.md")),
        "chunk_size": CHUNK_SIZE,
        "embedding_model": DEFAULT_EMBEDDING_MODEL,
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    print(f"Dev messages evaluated: {total}")
    print(f"hit@1: {summary['hit@1']:.1%}   hit@3: {summary['hit@3']:.1%}")
    print("\nMost common wrong top-1 matches (expected -> retrieved):")
    for pair, count in wrong.most_common(10):
        print(f"  {count:3d}  {pair}")

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / out_name
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path.relative_to(RESULTS_DIR.parent.parent)}")
    return summary
