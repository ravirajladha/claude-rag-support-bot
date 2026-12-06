"""Keyword retrieval with BM25 (rank_bm25).

BM25 needs no embedding API and no vector database, which keeps this demo free
to run. For a large or multilingual knowledge base you would swap this class for
embeddings + a vector store, or combine both (hybrid search); the interface
`search(query, k)` stays the same.
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from .ingest import Chunk

TOKEN_RE = re.compile(r"[a-z0-9]+")
# A tiny stop-word list: enough to stop "the"/"is"/"do" from dominating short queries.
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "get", "have", "how", "i", "if", "in", "is", "it", "me", "my", "of", "on", "or", "our", "the", "to",
    "we", "what", "when", "which", "with", "you", "your",
}


def _stem(token: str) -> str:
    """Crude plural folding so "plans" matches "plan" and "refunds" matches "refund"."""
    return token[:-1] if len(token) > 3 and token.endswith("s") and not token.endswith("ss") else token


def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumerics, drop stop words and 1-letter tokens, fold plurals."""
    return [_stem(tok) for tok in TOKEN_RE.findall(text.lower()) if len(tok) > 1 and tok not in STOP_WORDS]


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("no chunks to index - is the docs folder empty?")
        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        """Return up to k (chunk, score) pairs, best first. Chunks with score <= 0 are dropped,
        so an off-topic question returns an empty list instead of random context."""
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(zip(self.chunks, scores), key=lambda pair: pair[1], reverse=True)
        return [(chunk, float(score)) for chunk, score in ranked[:k] if score > 0]
