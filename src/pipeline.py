"""The assistant: retrieve, decide whether to answer, generate, cite."""
import re
from pathlib import Path

from src.chunking import chunk_all
from src.generate import NOT_FOUND, extractive_answer, llm_answer, citations_are_valid
from src.ingest import load_folder
from src.retrievers import (BM25Retriever, TfidfRetriever, DenseRetriever, rank, fuse, tokenize)

OLD_WORDS = ("old circular", "previous", "earlier", "superseded", "last year", "old rule")
ROOT = Path(__file__).resolve().parent.parent


class Assistant:
    def __init__(self, folders=None, chunk_words=120, overlap=1, mode="hybrid", k=3,
                 threshold=0.20, provider="none"):
        folders = folders or [ROOT / "data" / "sample_docs"]
        self.docs = load_folder(*folders)
        self.chunks = chunk_all(self.docs, chunk_words, overlap)
        self.mode, self.k, self.threshold, self.provider = mode, k, threshold, provider
        self.bm25 = BM25Retriever(self.chunks)
        self.tfidf = TfidfRetriever(self.chunks)   # also used for the confidence score
        self.dense = DenseRetriever(self.chunks) if "dense" in mode else None

    # ---- helpers -------------------------------------------------------
    def _wants_old(self, question: str) -> bool:
        q = question.lower()
        if any(w in q for w in OLD_WORDS):
            return True
        years = set(re.findall(r"\b(20\d\d)\b", q))
        for doc in self.docs:
            if doc.status == "superseded" and any(y in doc.title or y in doc.date[:4] for y in years):
                return True
        return False

    def _allowed(self, include_superseded, filters):
        filters = filters or {}
        allowed = []
        for i, c in enumerate(self.chunks):
            if c.status == "superseded" and not include_superseded:
                continue
            if filters.get("regulation") and c.regulation not in ("all", filters["regulation"]):
                continue
            if filters.get("branch") and c.branch not in ("all", filters["branch"]):
                continue
            allowed.append(i)
        return allowed

    # ---- retrieval -----------------------------------------------------
    def retrieve(self, question, include_superseded=None, filters=None):
        if include_superseded is None:
            include_superseded = self._wants_old(question)
        allowed = self._allowed(include_superseded, filters)
        if not allowed:
            return [], 0.0
        tfidf_scores = self.tfidf.scores(question)
        rankings = []
        if "bm25" in self.mode or "hybrid" in self.mode:
            rankings.append(rank(self.bm25.scores(question), allowed))
        if self.mode == "tfidf" or "hybrid" in self.mode:
            rankings.append(rank(tfidf_scores, allowed))
        if self.dense is not None:
            rankings.append(rank(self.dense.scores(question), allowed))
        order = fuse(rankings) if len(rankings) > 1 else rankings[0]
        top = order[: self.k]
        results = []
        for i in top:
            c = self.chunks[i]
            results.append({"chunk_id": c.chunk_id, "doc_id": c.doc_id, "title": c.title, "section": c.section,
                            "page": c.page, "date": c.date, "status": c.status, "text": c.text,
                            "tfidf": float(tfidf_scores[i])})
        confidence = max((r["tfidf"] for r in results), default=0.0)
        return results, confidence

    # ---- full answer ---------------------------------------------------
    def ask(self, question, include_superseded=None, filters=None):
        sources, confidence = self.retrieve(question, include_superseded, filters)
        if not sources or confidence < self.threshold:
            return {"answer": NOT_FOUND, "abstained": True, "confidence": confidence, "sources": sources,
                    "citations_ok": True}
        if self.provider == "none":
            answer = extractive_answer(tokenize(question), sources)
        else:
            answer = llm_answer(question, sources, self.provider)
        ok = citations_are_valid(answer, len(sources), sources) if NOT_FOUND not in answer else True
        abstained = NOT_FOUND in answer
        return {"answer": answer, "abstained": abstained, "confidence": confidence, "sources": sources,
                "citations_ok": ok}
