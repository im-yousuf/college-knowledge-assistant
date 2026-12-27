"""Keyword (BM25), TF-IDF, optional dense embeddings, and hybrid fusion."""
import os
import re
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

STOPWORDS = set("""a an the is are was were be been am do does did of to in on at for from by with and or if as it its
this that these those i me my we our you your can could should would will shall may might what when where who whom which how
why there their they them than then so not no any all each per about into out up down over under again also very just
kitne kitna kitni ke ki ka hai hain mein se ko ka kya aur tak chahiye baje wapas aana""".split())


def tokenize(text: str):
    words = re.findall(r"[a-z0-9]+", text.lower())
    tokens = []
    for w in words:
        if w in STOPWORDS:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        tokens.append(w)
    return tokens


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks):
        self.bm25 = BM25Okapi([tokenize(c.index_text) for c in chunks])

    def scores(self, query):
        return list(self.bm25.get_scores(tokenize(query)))


class TfidfRetriever:
    """A stand-in for semantic search that needs no model download."""
    name = "tfidf"

    def __init__(self, chunks):
        self.vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, ngram_range=(1, 2), sublinear_tf=True,
                                   token_pattern=None)
        self.matrix = self.vec.fit_transform([c.index_text for c in chunks])

    def scores(self, query):
        return list(cosine_similarity(self.vec.transform([query]), self.matrix)[0])


class DenseRetriever:
    """Semantic search with sentence-transformers (install it, then set mode='dense' or 'hybrid+dense').

    Use a multilingual model if you want Hindi or Telugu questions over English documents.
    Set EMBED_MODEL to the model name you choose (check its licence and size first).
    """
    name = "dense"

    def __init__(self, chunks):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError("Install sentence-transformers to use dense retrieval.") from error
        model_name = os.environ.get("EMBED_MODEL")
        if not model_name:
            raise RuntimeError("Set the EMBED_MODEL environment variable to an embedding model name.")
        self.model = SentenceTransformer(model_name)
        self.matrix = self.model.encode([c.index_text for c in chunks], normalize_embeddings=True)

    def scores(self, query):
        q = self.model.encode([query], normalize_embeddings=True)
        return list((self.matrix @ q[0]))


def rank(scores, allowed):
    order = sorted((i for i in allowed), key=lambda i: scores[i], reverse=True)
    return order


def fuse(rankings, k: int = 60):
    """Reciprocal rank fusion over several ranked index lists."""
    fused = {}
    for ranking in rankings:
        for position, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + position + 1)
    return sorted(fused, key=fused.get, reverse=True)
