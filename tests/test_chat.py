"""Tests for /chat, citations and the save_lead tool path, with a fake Anthropic client."""

from fastapi.testclient import TestClient

from app.main import create_app
from conftest import fake_response, text_block, tool_use_block


def test_chat_returns_answer_with_citations(make_bot):
    bot = make_bot([fake_response([text_block("Annual plans are refundable within 30 days [1].")])])
    client = TestClient(create_app(bot))

    res = client.post("/chat", json={"message": "Can I get a refund on an annual plan?"})

    assert res.status_code == 200
    body = res.json()
    assert "30 days" in body["answer"]
    assert body["sources"][0]["ref"] == 1
    assert body["sources"][0]["source"] == "refund-policy.md"
    assert body["lead_saved"] is False

    # The retrieved context and model settings were actually sent to Claude.
    call = bot.client.calls[0]
    assert call["model"] == "claude-sonnet-5-5"
    assert call["thinking"] == {"type": "adaptive"}
    assert "refund" in call["messages"][-1]["content"].lower()
    assert call["tools"][0]["name"] == "save_lead"


def test_citations_out_of_range_are_ignored(make_bot):
    bot = make_bot([fake_response([text_block("See [1] and [9].")])])
    result = bot.answer("How much is the Growth plan?")
    assert [s["ref"] for s in result["sources"]] == [1]


def test_unknown_answer_has_no_sources(make_bot):
    bot = make_bot([fake_response([text_block("I don't know. I can connect you with the AcmeDesk team.")])])
    result = bot.answer("What is the CEO's favourite colour?")
    assert result["answer"].startswith("I don't know")
    assert result["sources"] == []
    assert "no relevant passages" in bot.client.calls[0]["messages"][-1]["content"]


def test_save_lead_tool_writes_a_row(make_bot, lead_store):
    lead = {"name": "Priya Shah", "email": "priya@example.com", "company_size": "30 agents",
            "use_case": "Shopify store support", "budget": "Growth plan"}
    bot = make_bot([
        fake_response([text_block("Great, saving your details."), tool_use_block("save_lead", lead)],
                      stop_reason="tool_use"),
        fake_response([text_block("Thanks Priya, our team will email you shortly.")]),
    ])
    client = TestClient(create_app(bot))

    res = client.post("/chat", json={
        "message": "I'm Priya, priya@example.com, 30 agents, we run a Shopify store. Can I get a demo?",
        "history": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello! How can I help?"}],
    })

    assert res.status_code == 200
    assert res.json()["lead_saved"] is True
    rows = client.get("/leads").json()
    assert len(rows) == 1 and rows[0]["email"] == "priya@example.com" and rows[0]["company_size"] == "30 agents"

    # Second call carries the tool_result back to Claude.
    tool_result = bot.client.calls[1]["messages"][-1]["content"][0]
    assert tool_result["type"] == "tool_result" and tool_result["is_error"] is False


def test_invalid_email_is_rejected_and_not_saved(make_bot, lead_store):
    bad = {"name": "Sam", "email": "not-an-email", "company_size": "unknown", "use_case": "unknown", "budget": "unknown"}
    bot = make_bot([
        fake_response([tool_use_block("save_lead", bad)], stop_reason="tool_use"),
        fake_response([text_block("Could you double-check your email address?")]),
    ])
    result = bot.answer("I want to buy, I'm Sam, not-an-email")
    assert result["lead_saved"] is False
    assert lead_store.list() == []
    assert bot.client.calls[1]["messages"][-1]["content"][0]["is_error"] is True


def test_leads_endpoint_respects_admin_token(make_bot, monkeypatch):
    client = TestClient(create_app(make_bot([])))
    monkeypatch.setenv("ADMIN_TOKEN", "s3cret")
    assert client.get("/leads").status_code == 401
    assert client.get("/leads", headers={"X-Admin-Token": "s3cret"}).status_code == 200


def test_index_page_is_served(make_bot):
    res = TestClient(create_app(make_bot([]))).get("/")
    assert res.status_code == 200 and "AcmeDesk assistant" in res.text
