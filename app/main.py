"""FastAPI app: POST /chat, GET /leads, GET /health and the static chat widget at /.

Run locally:  uvicorn app.main:app --reload
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .bot import MissingCredentialsError, SupportBot
from .ingest import load_folder
from .leads import LeadStore
from .retriever import BM25Retriever

load_dotenv()  # picks up ANTHROPIC_API_KEY etc. from a local .env file, if present

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "static"


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[Turn] = Field(default_factory=list, max_length=20)


def build_retriever():
    """RETRIEVER=bm25 (default, keywords) or chroma (embeddings + vector database)."""
    chunks = load_folder(os.getenv("DOCS_DIR", str(ROOT / "docs")))
    kind = os.getenv("RETRIEVER", "bm25").strip().lower()
    if kind == "bm25":
        return BM25Retriever(chunks)
    if kind == "chroma":
        from .chroma_retriever import ChromaRetriever  # optional dependency
        return ChromaRetriever(chunks, os.getenv("CHROMA_DIR", str(ROOT / "data" / "chroma")))
    raise ValueError(f"RETRIEVER must be 'bm25' or 'chroma', got {kind!r}")


def build_bot() -> SupportBot:
    db_path = os.getenv("LEADS_DB", str(ROOT / "data" / "leads.db"))
    return SupportBot(build_retriever(), LeadStore(db_path))


def create_app(bot: SupportBot | None = None) -> FastAPI:
    app = FastAPI(title="Claude RAG Support Bot", version="0.1.0")
    app.state.bot = bot or build_bot()

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok", "chunks": len(app.state.bot.retriever.chunks), "model": app.state.bot.model}

    @app.post("/chat")
    def chat(req: ChatRequest):
        history = [turn.model_dump() for turn in req.history]
        try:
            return app.state.bot.answer(req.message, history)
        except (MissingCredentialsError, anthropic.AuthenticationError):
            raise HTTPException(500, "Anthropic credentials are missing or invalid - set ANTHROPIC_API_KEY.")
        except anthropic.RateLimitError:
            raise HTTPException(429, "Rate limited by the Anthropic API, please retry shortly.")
        except anthropic.APIStatusError as exc:
            raise HTTPException(502, f"Anthropic API error ({exc.status_code}).")
        except anthropic.APIConnectionError:
            raise HTTPException(502, "Could not reach the Anthropic API.")

    @app.get("/leads")
    def leads(x_admin_token: str | None = Header(default=None)):
        # Optional protection: if ADMIN_TOKEN is set, require it in the X-Admin-Token header.
        expected = os.getenv("ADMIN_TOKEN")
        if expected and x_admin_token != expected:
            raise HTTPException(401, "Missing or wrong X-Admin-Token header.")
        return app.state.bot.leads.list()

    return app


app = create_app()
