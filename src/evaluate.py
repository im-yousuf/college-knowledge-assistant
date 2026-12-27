"""Evaluate retrieval, answers and abstention on a labelled question set.

Usage: python -m src.evaluate
Results are printed as markdown tables and saved to eval/results.json.
IMPORTANT: with the sample documents these numbers are demo values only.
"""
import json
from pathlib import Path

from src.pipeline import Assistant

ROOT = Path(__file__).resolve().parent.parent


def load_questions():
    return json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))


def evaluate(assistant: Assistant, questions, threshold=None):
    threshold = assistant.threshold if threshold is None else threshold
    answerable = [q for q in questions if q["expected_doc"]]
    unanswerable = [q for q in questions if not q["expected_doc"]]
    hits, rr_sum, contains_ok, answered_ok = 0, 0.0, 0, 0
    for q in answerable:
        sources, conf = assistant.retrieve(q["question"])
        docs = [s["doc_id"] for s in sources]
        if q["expected_doc"] in docs:
            hits += 1
            rr_sum += 1.0 / (docs.index(q["expected_doc"]) + 1)
        evidence = " ".join(s["text"] for s in sources[:1]).lower()
        if all(m.lower() in evidence for m in q["must_contain"]):
            contains_ok += 1
        if conf >= threshold:
            answered_ok += 1
    abstained = 0
    for q in unanswerable:
        sources, conf = assistant.retrieve(q["question"])
        if conf < threshold:
            abstained += 1
    n_a, n_u = len(answerable), len(unanswerable)
    return {
        "recall_at_k": hits / n_a,
        "mrr": rr_sum / n_a,
        "top1_has_fact": contains_ok / n_a,
        "answered_when_answerable": answered_ok / n_a,
        "abstained_when_unanswerable": abstained / n_u,
    }


def table(rows, headers):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    questions = load_questions()
    results = {"retrieval": [], "threshold": []}

    rows = []
    for mode in ("bm25", "tfidf", "hybrid"):
        for chunk_words in (40, 120, 250):
            m = evaluate(Assistant(mode=mode, chunk_words=chunk_words, k=3), questions)
            rows.append([mode, chunk_words, f"{m['recall_at_k']:.2f}", f"{m['mrr']:.2f}", f"{m['top1_has_fact']:.2f}"])
            results["retrieval"].append({"mode": mode, "chunk_words": chunk_words, **m})
    print("## Retrieval experiments (k=3)\n")
    print(table(rows, ["Retriever", "Chunk words", "Recall@3", "MRR", "Top-1 has key fact"]))

    base = Assistant(mode="hybrid", chunk_words=120, k=3)
    rows = []
    for t in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
        m = evaluate(base, questions, threshold=t)
        rows.append([t, f"{m['answered_when_answerable']:.2f}", f"{m['abstained_when_unanswerable']:.2f}"])
        results["threshold"].append({"threshold": t, **m})
    print("\n## Abstention threshold sweep (hybrid, 120 words)\n")
    print(table(rows, ["Threshold", "Answers answerable questions", "Abstains on unanswerable"]))

    print("\n## Questions where the expected document was not in the top 3 (hybrid, 120 words)\n")
    for q in questions:
        if q["expected_doc"]:
            docs = [s["doc_id"] for s in base.retrieve(q["question"])[0]]
            if q["expected_doc"] not in docs:
                print(f"- [{q['id']}] ({q['type']}) {q['question']} -> got {docs}")

    (ROOT / "eval" / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
