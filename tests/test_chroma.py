"""Tests for ChromaRetriever. A tiny fake embedder is used, so no model download is needed."""

import pytest

pytest.importorskip("chromadb", reason="install requirements-chroma.txt to run these")

from app.chroma_retriever import ChromaRetriever  # noqa: E402
from app.ingest import Chunk  # noqa: E402

TOPICS = [("refund", "money"), ("price", "cost"), ("slack", "jira")]


class FakeEmbedder:
    """One dimension per topic, plus one for text about none of them. Records what it embedded."""

    def __init__(self):
        self.seen = []

    def __call__(self, texts):
        self.seen += texts
        vectors = []
        for text in texts:
            v = [float(any(word in text.lower() for word in topic)) for topic in TOPICS]
            vectors.append(v + [0.0 if any(v) else 1.0])
        return vectors


def chunk(n, text):
    return Chunk(id=f"doc.md#{n}", source="doc.md", section="", text=text)


CHUNKS = [chunk(0, "Refund within 30 days"), chunk(1, "Price is $15"), chunk(2, "Slack integration")]


def test_finds_by_meaning_not_by_shared_words(tmp_path):
    hits = ChromaRetriever(CHUNKS, tmp_path, FakeEmbedder()).search("give my money back", k=2)
    assert [c.id for c, _ in hits] == ["doc.md#0"]
    assert hits[0][1] == pytest.approx(1.0, abs=1e-5)


def test_off_topic_and_empty_queries_return_nothing(tmp_path):
    retriever = ChromaRetriever(CHUNKS, tmp_path, FakeEmbedder())
    assert retriever.search("zebra lasagna") == []
    assert retriever.search("  ") == []


def test_reopening_embeds_only_changes_and_drops_removed_chunks(tmp_path):
    ChromaRetriever(CHUNKS, tmp_path, FakeEmbedder())
    embedder = FakeEmbedder()
    edited = [chunk(0, "Refund within 60 days"), chunk(1, "Price is $15")]  # #0 edited, #2 removed

    retriever = ChromaRetriever(edited, tmp_path, embedder)

    assert embedder.seen == ["Refund within 60 days"]
    assert retriever.search("refund")[0][0].text == "Refund within 60 days"
    assert retriever.search("slack") == []


def test_no_chunks_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        ChromaRetriever([], tmp_path, FakeEmbedder())
