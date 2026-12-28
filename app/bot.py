"""The chat logic: retrieve context, ask Claude, run the save_lead tool, cite sources.

Flow for one visitor message:
  1. The retriever (BM25 or Chroma) picks the top chunks for the message.
  2. The chunks go into the user turn as a numbered <context> block.
  3. Claude answers using only that context and cites chunks as [1], [2] ...
     If the context does not contain the answer, it says "I don't know".
  4. If the visitor shows buying intent and has shared their details, Claude
     calls the `save_lead` tool; we validate the input, write it to SQLite and
     send the result back so Claude can confirm to the visitor.
"""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING

import anthropic

from .leads import LEAD_FIELDS, LeadStore
from .retriever import BM25Retriever

if TYPE_CHECKING:
    from .chroma_retriever import ChromaRetriever

DEFAULT_MODEL = "claude-sonnet-5-5"
MAX_TOOL_ROUNDS = 3  # safety cap on the tool-use loop
# Models that accept the server-side refusal fallback ("default" routes by refusal category).
FALLBACK_MODELS = {"claude-sonnet-5-5", "claude-opus-5-5", "claude-opus-5", "claude-fable-5-1", "claude-fable-5-2"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"

SYSTEM_PROMPT = """You are the website assistant for AcmeDesk, a helpdesk software product.

Answering questions:
- Answer only from the numbered passages inside <context>. Cite every fact with the passage number in square brackets, e.g. "Growth costs $39 per agent per month [2]."
- If the passages do not contain the answer, say "I don't know" plainly and offer to connect the visitor with the AcmeDesk team. Never guess prices, dates, features or policies.
- Keep answers short: two to four sentences, plain text, no headings.

Qualifying leads:
- If the visitor shows buying intent (asks for a demo, a quote, a sales call, or says they want to buy or switch), help them and ask for whatever is still missing among: name, work email, company size, use case, budget. Ask for at most two things per message.
- Once you know at least their name and email, call the save_lead tool exactly once. Use "unknown" for fields they did not share. Do not call it for visitors who are only asking questions.
- After the tool succeeds, tell the visitor the team will reach out by email."""

SAVE_LEAD_TOOL = {
    "name": "save_lead",
    "description": (
        "Save a qualified sales lead for the AcmeDesk sales team. Call this once, when the visitor "
        "has shown buying intent and has given at least their name and email address."
    ),
    "strict": True,  # guarantees the input matches the schema below
    "input_schema": {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Visitor's full name"},
            "email": {"type": "string", "description": "Visitor's work email"},
            "company_size": {"type": "string", "description": "Number of support agents or employees, or 'unknown'"},
            "use_case": {"type": "string", "description": "What they want to use AcmeDesk for, or 'unknown'"},
            "budget": {"type": "string", "description": "Budget or preferred plan, or 'unknown'"},
        },
        "required": list(LEAD_FIELDS),
        "additionalProperties": False,
    },
}

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
CITATION_RE = re.compile(r"\[(\d+)\]")


class MissingCredentialsError(RuntimeError):
    """No Anthropic credentials were found in the environment."""


def format_context(hits) -> str:
    """Render retrieved chunks as numbered passages for the prompt."""
    if not hits:
        return "<context>\n(no relevant passages found)\n</context>"
    passages = [f"[{i}] (source: {chunk.source})\n{chunk.text}" for i, (chunk, _) in enumerate(hits, start=1)]
    return "<context>\n" + "\n\n".join(passages) + "\n</context>"


class SupportBot:
    def __init__(self, retriever: BM25Retriever | ChromaRetriever, leads: LeadStore, client=None, model: str | None = None):
        self.retriever = retriever
        self.leads = leads
        self._client = client  # injected in tests; created lazily otherwise
        self.model = model or os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL)
        self.effort = os.getenv("ANTHROPIC_EFFORT", "low")  # chat is a low-effort workload

    @property
    def client(self):
        if self._client is None:
            # Reads ANTHROPIC_API_KEY (or an `ant auth login` profile) from the environment.
            self._client = anthropic.Anthropic()
        return self._client

    def _create(self, messages: list) -> object:
        kwargs = dict(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=[SAVE_LEAD_TOOL],
            messages=messages,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort},
        )
        if self.model in FALLBACK_MODELS:
            # If a safety classifier declines, the API retries on a fallback model in the same call.
            kwargs.update(betas=[FALLBACK_BETA], fallbacks="default")
        try:
            return self.client.beta.messages.create(**kwargs)
        except TypeError as exc:
            # The SDK raises TypeError when it finds no API key / auth token / login profile at all.
            if "authentication method" in str(exc):
                raise MissingCredentialsError(str(exc)) from exc
            raise

    def _run_save_lead(self, tool_input: dict) -> tuple[str, bool, int | None]:
        """Validate and store a lead. Returns (tool_result_text, is_error, lead_id)."""
        name = str(tool_input.get("name", "")).strip()
        email = str(tool_input.get("email", "")).strip()
        if not name or name.lower() == "unknown":
            return "Error: name is required. Ask the visitor for their name.", True, None
        if not EMAIL_RE.match(email):
            return "Error: email looks invalid. Ask the visitor to confirm their email.", True, None
        lead_id = self.leads.save(tool_input)
        return f"Lead saved with id {lead_id}.", False, lead_id

    def answer(self, message: str, history: list[dict] | None = None) -> dict:
        """Answer one visitor message. `history` is prior turns as [{"role", "content"}] text."""
        hits = self.retriever.search(message, k=4)
        messages: list = [{"role": m["role"], "content": m["content"]} for m in (history or [])]
        messages.append({"role": "user", "content": f"{format_context(hits)}\n\nVisitor: {message}"})

        lead_id = None
        response = self._create(messages)
        for _ in range(MAX_TOOL_ROUNDS):
            if response.stop_reason != "tool_use":
                break
            # Append the assistant turn unchanged (it may hold thinking blocks), then the tool results.
            messages.append({"role": "assistant", "content": response.content})
            results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                if block.name == "save_lead":
                    text, is_error, saved_id = self._run_save_lead(dict(block.input))
                    lead_id = saved_id or lead_id
                else:
                    text, is_error = f"Error: unknown tool {block.name}", True
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": text, "is_error": is_error})
            messages.append({"role": "user", "content": results})
            response = self._create(messages)

        if response.stop_reason == "refusal":
            text = "Sorry, I can't help with that request. Please email support@acmedesk.example."
        else:
            text = "".join(b.text for b in response.content if b.type == "text").strip()

        # Return only the passages Claude actually cited, in citation order.
        cited = []
        for num in dict.fromkeys(int(n) for n in CITATION_RE.findall(text)):
            if 1 <= num <= len(hits):
                chunk, score = hits[num - 1]
                cited.append({"ref": num, "source": chunk.source, "section": chunk.section,
                              "snippet": chunk.text[:200], "score": round(score, 3)})
        return {"answer": text, "sources": cited, "lead_saved": lead_id is not None, "lead_id": lead_id}
