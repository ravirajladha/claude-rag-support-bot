"""Tests for chunking and BM25 retrieval (no Claude involved)."""

import pytest

from app.ingest import chunk_document, load_folder
from conftest import ROOT


def test_chunks_split_on_headings_and_keep_titles():
    doc = "# Policy\n\n## Monthly\nCancel any time.\n\n## Annual\nFull refund within 30 days."
    chunks = chunk_document(doc, "policy.md")
    assert [c.section for c in chunks] == ["Monthly", "Annual"]
    assert chunks[1].text.startswith("Policy - Annual")
    assert chunks[1].id == "policy.md#1"


def test_long_section_is_windowed_with_overlap():
    body = " ".join(f"w{i}" for i in range(250))
    chunks = chunk_document(body, "long.txt", max_words=100, overlap=20)
    assert len(chunks) == 3
    first, second = chunks[0].text.split("\n", 1)[1].split(), chunks[1].text.split("\n", 1)[1].split()
    assert len(first) == 100
    assert first[-20:] == second[:20]  # windows share `overlap` words


def test_overlap_must_be_smaller_than_window():
    with pytest.raises(ValueError):
        chunk_document("some text", "x.txt", max_words=10, overlap=10)


def test_load_folder_reads_md_and_txt():
    sources = {c.source for c in load_folder(ROOT / "docs")}
    assert {"pricing.md", "refund-policy.md", "integrations.md", "faq.md", "getting-started.txt"} <= sources


@pytest.mark.parametrize("query, expected_source", [
    ("Can I get a refund on my annual plan?", "refund-policy.md"),
    ("How much does the Growth plan cost per agent?", "pricing.md"),
    ("Do you integrate with Slack and Jira?", "integrations.md"),
    ("Can I import tickets from Zendesk?", "faq.md"),
])
def test_retrieval_ranks_the_right_doc_first(retriever, query, expected_source):
    hits = retriever.search(query, k=3)
    assert hits, "expected at least one hit"
    assert hits[0][0].source == expected_source


def test_off_topic_query_returns_nothing(retriever):
    assert retriever.search("zebra quantum lasagna") == []
