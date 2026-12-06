"""Load markdown / text files from a folder and split them into small chunks.

Chunking strategy (kept deliberately simple):
1. Split each file into sections on markdown headings, so a chunk never mixes
   two unrelated topics (e.g. "Monthly plans" and "Annual plans").
2. If a section is long, cut it into overlapping word windows.
3. Prefix every chunk with its file title + section heading. That gives the
   keyword retriever (BM25) extra signal and lets us show a readable citation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt"}
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass(frozen=True)
class Chunk:
    id: str        # stable id, e.g. "pricing.md#2"
    source: str    # file name the chunk came from
    section: str   # heading of the section ("" if none)
    text: str      # chunk text, including the title/section prefix


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Return (heading, body) pairs. Text before the first heading gets heading ""."""
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in text.splitlines():
        match = HEADING_RE.match(line.strip())
        if match:
            sections.append((match.group(2).strip(), []))
        else:
            sections[-1][1].append(line)
    return [(head, "\n".join(body).strip()) for head, body in sections if head or "\n".join(body).strip()]


def _word_windows(text: str, max_words: int, overlap: int) -> list[str]:
    """Cut text into windows of at most `max_words` words, sharing `overlap` words."""
    words = text.split()
    if len(words) <= max_words:
        return [text] if words else []
    step = max_words - overlap
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words) - overlap, step)]


def chunk_document(text: str, source: str, max_words: int = 120, overlap: int = 30) -> list[Chunk]:
    """Split one document into Chunk objects."""
    if overlap >= max_words:
        raise ValueError("overlap must be smaller than max_words")
    sections = _split_sections(text)
    # The first heading (or the first line of a .txt file) works as the document title.
    title = next((head for head, _ in sections if head), text.strip().splitlines()[0] if text.strip() else source)

    chunks: list[Chunk] = []
    for heading, body in sections:
        if not body:
            continue  # a heading with nothing under it (usually the H1 title)
        for window in _word_windows(body, max_words, overlap):
            prefix = title if heading in ("", title) else f"{title} - {heading}"
            chunks.append(Chunk(id=f"{source}#{len(chunks)}", source=source, section=heading,
                                text=f"{prefix}\n{window}"))
    return chunks


def load_folder(folder: str | Path, **chunk_kwargs) -> list[Chunk]:
    """Read every supported file in `folder` (sorted, non-recursive) and chunk it."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"docs folder not found: {folder}")
    chunks: list[Chunk] = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in SUPPORTED_SUFFIXES:
            chunks.extend(chunk_document(path.read_text(encoding="utf-8"), path.name, **chunk_kwargs))
    return chunks
