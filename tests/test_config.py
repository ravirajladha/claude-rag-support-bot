"""RETRIEVER picks the search engine."""

import pytest

from app.main import build_retriever
from app.retriever import BM25Retriever


def test_default_is_bm25(monkeypatch):
    monkeypatch.delenv("RETRIEVER", raising=False)
    assert isinstance(build_retriever(), BM25Retriever)


def test_unknown_retriever_is_rejected(monkeypatch):
    monkeypatch.setenv("RETRIEVER", "magic")
    with pytest.raises(ValueError, match="RETRIEVER"):
        build_retriever()
