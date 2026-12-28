# Claude RAG Support Bot

A small, working website support bot for a SaaS product. It answers visitor questions from your own
docs with source citations, says "I don't know" instead of guessing, and qualifies sales leads by
saving them to a database when a visitor shows buying intent.

This is a **demo / portfolio project** by [Ravi Raj Ladha](https://attentionisallyouneed.in/)
([GitHub](https://github.com/ravirajladha)). The product in `docs/`, "AcmeDesk", is fictional.
It is not a production deployment and has no real users.

## What it does

- **Retrieval-augmented answers.** Markdown/text docs are split into chunks and indexed with BM25
  (`rank_bm25`), so the default setup needs no embedding model or vector database.
- **Optional semantic search.** Set `RETRIEVER=chroma` to search by meaning with local embeddings and Chroma.
- **Citations.** Claude gets the top chunks as numbered passages and cites them as `[1]`, `[2]`.
  The API returns the cited passages (file, section, snippet) next to the answer.
- **Honest fallback.** If the passages do not contain the answer, the bot says "I don't know" and
  offers to connect the visitor with the team.
- **Lead qualification with tool use.** Claude has a `save_lead` tool (name, email, company size,
  use case, budget). When a visitor wants a demo, quote or plan, Claude asks for missing details and
  calls the tool. The server validates the input and writes a row to SQLite. `GET /leads` lists them.
- **Chat widget.** One static `index.html` (vanilla JS, no build step) served by FastAPI.
- **Tests without network.** pytest suite with a fake Anthropic client.

## Architecture

```mermaid
flowchart LR
    V[Visitor<br/>index.html widget] -- POST /chat --> API[FastAPI app]
    API -- query --> R[Retriever<br/>BM25 or Chroma]
    D[(docs/*.md, *.txt)] -- chunk at startup --> R
    R -- top-k chunks --> API
    API -- system prompt + numbered context + save_lead tool --> C[Claude API<br/>Messages + tool use]
    C -- answer with [n] citations --> API
    C -- tool_use: save_lead --> API
    API -- validated lead --> DB[(SQLite leads.db)]
    API -- answer + sources + lead_saved --> V
    S[Sales team] -- GET /leads --> API
```

```
app/
  ingest.py     load docs, split on headings, overlapping word windows
  retriever.py  BM25 index + search(query, k)
  chroma_retriever.py  embeddings + Chroma, same search(query, k)
  bot.py        prompt, Claude call, save_lead tool loop, citation parsing
  leads.py      SQLite lead store
  main.py       FastAPI routes: /, /chat, /leads, /health
static/index.html  chat widget
docs/              sample knowledge base (fictional AcmeDesk)
tests/             pytest, Anthropic client mocked
```

Model: `claude-sonnet-5-5` by default (set `ANTHROPIC_MODEL` to change it), adaptive thinking at
`low` effort (`ANTHROPIC_EFFORT`), and the API's server-side refusal fallback turned on for models
that support it.

## Quickstart (local)

Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then put your key in .env
uvicorn app.main:app --reload
```

Open http://localhost:8000 and chat. For credentials you can set `ANTHROPIC_API_KEY` in `.env`,
or sign in once with the Anthropic CLI (`ant auth login`), which the SDK picks up automatically.

Run the tests (no API key needed):

```bash
pytest -q
```

## Quickstart (Docker)

```bash
docker build -t claude-rag-support-bot .
docker run --rm -p 8000:8000 --env-file .env -v "$(pwd)/data:/app/data" claude-rag-support-bot
```

The volume keeps `leads.db` across restarts.

## Semantic search with Chroma (optional)

```bash
pip install -r requirements-chroma.txt
RETRIEVER=chroma uvicorn app.main:app --reload     # PowerShell: $env:RETRIEVER="chroma"
python -m scripts.compare_retrievers               # BM25 vs Chroma on 16 questions
```

Chunks are embedded with all-MiniLM-L6-v2, which runs locally (about 80 MB, downloaded on first use), and
stored in a Chroma collection that uses cosine similarity. On restart only new or edited chunks are embedded again.

| Question | BM25 | Chroma |
|---|---|---|
| I want my money back | integrations page (wrong) | refund policy |
| Is my information safe? | nothing | FAQ, data security |
| What time can I reach a human? | refund policy (wrong) | nothing (missed) |
| **Right file first, 16 questions** | **10** | **15** |

This is a small check, not a benchmark: I wrote the questions, several to be hard for keyword search, and set the
0.25 similarity cut-off using the same questions. Re-tune it on your own docs.

Chroma has no native Windows-on-ARM build; use an x64 Python there. The Docker image installs the BM25 setup only.

## Example requests

```bash
# Ask a question
curl -s localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"message": "Can I get a refund on an annual plan?"}'

# Lead qualification over a couple of turns (the widget sends history the same way)
curl -s localhost:8000/chat -H "Content-Type: application/json" -d '{
  "message": "I am Priya, priya@example.com. About 30 agents, Shopify store support, budget is the Growth plan.",
  "history": [
    {"role": "user", "content": "We want a demo for our support team."},
    {"role": "assistant", "content": "Happy to help! Could you share your name and work email?"}
  ]}'

# List saved leads (add -H "X-Admin-Token: ..." if ADMIN_TOKEN is set)
curl -s localhost:8000/leads
```

Response shape of `/chat`:

```json
{
  "answer": "Annual plans can be refunded in full within 30 days of purchase [1].",
  "sources": [{"ref": 1, "source": "refund-policy.md", "section": "Annual plans", "snippet": "...", "score": 5.51}],
  "lead_saved": false,
  "lead_id": null
}
```

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | - | API key (or use `ant auth login`) |
| `ANTHROPIC_MODEL` | `claude-sonnet-5-5` | Claude model id |
| `ANTHROPIC_EFFORT` | `low` | `low` / `medium` / `high` |
| `DOCS_DIR` | `./docs` | Folder of `.md` / `.txt` files to index |
| `RETRIEVER` | `bm25` | `bm25` (keywords) or `chroma` (meaning) |
| `CHROMA_DIR` | `./data/chroma` | Where Chroma keeps its index |
| `LEADS_DB` | `./data/leads.db` | SQLite file for leads |
| `ADMIN_TOKEN` | empty | If set, `/leads` requires `X-Admin-Token` |

## How I'd adapt this for your business

1. **Your content.** Point `DOCS_DIR` at your help center, pricing and policy pages (or add a small
   loader for Notion, Confluence, Zendesk Guide or your sitemap). Re-index on a schedule or on publish.
2. **Better retrieval when needed.** BM25 is strong for product docs with specific terms. Chroma
   mode handles paraphrases. Next I would combine both rankings (hybrid search), use a multilingual embedding
   model where needed, and keep the same `search()` interface.
3. **Your lead fields and CRM.** Change the `save_lead` schema to the questions your sales team
   actually qualifies on, and send leads to HubSpot, Salesforce, Pipedrive, Slack or email instead of
   (or as well as) SQLite.
4. **Your widget.** Restyle `index.html` to your brand or embed it as a script tag / iframe; add
   streaming responses for a faster feel.
5. **Production hardening.** Rate limiting and abuse protection on `/chat`, auth on admin routes,
   Postgres instead of SQLite, logging of questions the bot could not answer (they show where your docs
   have gaps), and a small evaluation set of real questions to check answer quality before each change.

## Limitations

- BM25 matches keywords, so heavy paraphrasing can miss the right passage; Chroma mode helps with that.
- Conversation history is kept by the browser and sent with each request; there is no server-side session.
- Citations are parsed from `[n]` markers in the answer text.

## License

MIT - see [LICENSE](LICENSE). Author: Ravi Raj Ladha - https://github.com/ravirajladha - https://attentionisallyouneed.in/
