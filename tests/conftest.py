"""Shared fixtures. The Anthropic client is replaced by a scripted fake: no network, no API key."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# Keep the module-level app in app.main away from the real data/ folder.
os.environ.setdefault("LEADS_DB", str(ROOT / ".pytest_cache" / "import-leads.db"))

from app.bot import SupportBot  # noqa: E402
from app.ingest import load_folder  # noqa: E402
from app.leads import LeadStore  # noqa: E402
from app.retriever import BM25Retriever  # noqa: E402


def text_block(text):
    return SimpleNamespace(type="text", text=text)


def tool_use_block(name, tool_input, block_id="toolu_1"):
    return SimpleNamespace(type="tool_use", id=block_id, name=name, input=tool_input)


def fake_response(blocks, stop_reason="end_turn"):
    return SimpleNamespace(content=blocks, stop_reason=stop_reason)


class FakeClient:
    """Mimics client.beta.messages.create(); returns queued responses and records every call."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        # Copy the messages list: the bot keeps appending to the same list after this call.
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.responses.pop(0)


@pytest.fixture
def retriever():
    return BM25Retriever(load_folder(ROOT / "docs"))


@pytest.fixture
def lead_store(tmp_path):
    return LeadStore(tmp_path / "leads.db")


@pytest.fixture
def make_bot(retriever, lead_store):
    def _make(responses):
        return SupportBot(retriever, lead_store, client=FakeClient(responses), model="claude-sonnet-5-5")
    return _make
