"""Semantic retrieval with embeddings and Chroma (optional, set RETRIEVER=chroma).

BM25 matches words; this matches meaning, so "I want my money back" finds the refund policy.
It has the same `search(query, k)` method as BM25Retriever, so the bot does not change.

1. Every chunk is turned into a 384-number vector by all-MiniLM-L6-v2 (local ONNX model, no API key).
2. Chroma stores vector + text + metadata on disk.
3. A question is embedded with the same model and the nearest chunks are returned.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import chromadb
from chromadb.config import Settings

from .ingest import Chunk

COLLECTION = "support-docs"
# Below this cosine similarity a chunk is treated as off-topic. Tuned on the sample docs with
# scripts/compare_retrievers.py; re-tune it for other docs or another embedding model.
MIN_SIMILARITY = 0.25


def default_embedder() -> Callable[[list[str]], list]:
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
    return DefaultEmbeddingFunction()  # downloads the ~80 MB model on first use


class ChromaRetriever:
    def __init__(self, chunks: list[Chunk], path: str | Path, embed: Callable[[list[str]], list] | None = None,
                 min_similarity: float = MIN_SIMILARITY):
        if not chunks:
            raise ValueError("no chunks to index - is the docs folder empty?")
        self.chunks = chunks
        self.min_similarity = min_similarity
        self._by_id = {c.id: c for c in chunks}
        self._embed = embed or default_embedder()
        client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
        # We create the vectors ourselves, so Chroma only stores and searches them.
        self._collection = client.get_or_create_collection(
            COLLECTION, embedding_function=None, configuration={"hnsw": {"space": "cosine"}})
        self._sync()

    def _sync(self) -> None:
        """Make the stored index match the docs: embed new or edited chunks, delete removed ones."""
        stored = self._collection.get(include=["documents"])
        old = dict(zip(stored["ids"], stored["documents"]))
        removed = [chunk_id for chunk_id in old if chunk_id not in self._by_id]
        if removed:
            self._collection.delete(ids=removed)
        changed = [c for c in self.chunks if old.get(c.id) != c.text]
        if changed:
            self._collection.upsert(
                ids=[c.id for c in changed],
                embeddings=self._embed([c.text for c in changed]),
                documents=[c.text for c in changed],
                metadatas=[{"source": c.source, "section": c.section} for c in changed],
            )

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        """Return up to k (chunk, cosine similarity) pairs, best first, without off-topic chunks."""
        if not query.strip():
            return []
        result = self._collection.query(
            query_embeddings=self._embed([query]), n_results=min(k, len(self.chunks)), include=["distances"])
        # Chroma returns cosine distance, which is 1 - similarity.
        pairs = [(self._by_id[i], 1 - float(d)) for i, d in zip(result["ids"][0], result["distances"][0])]
        return [(chunk, score) for chunk, score in pairs if score >= self.min_similarity]
