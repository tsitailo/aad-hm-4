"""Тести MCP-сервера: tools викликаються через in-process клієнт FastMCP (без LLM і ключів)."""

from __future__ import annotations

import asyncio
import json

from fastmcp import Client

from mcp_server import mcp


def call(name: str, args: dict) -> dict:
    async def run():
        async with Client(mcp) as client:
            result = await client.call_tool(name, args, raise_on_error=False)
            return result.content[0].text

    return json.loads(asyncio.run(run()))


def test_server_exposes_four_tools():
    async def run():
        async with Client(mcp) as client:
            return {tool.name for tool in await client.list_tools()}

    assert asyncio.run(run()) == {"search_web", "read_document", "save_report", "check_facts"}


def test_search_web_returns_at_least_five_frameworks():
    out = call("search_web", {"query": "top AI agent frameworks 2026"})
    assert out["status"] == "ok" and out["mock"] is True
    titles = " ".join(r["title"] for r in out["results"])
    assert len(out["results"]) >= 5
    for name in ("LangGraph", "CrewAI", "AutoGen", "ADK", "OpenAI"):
        assert name in titles


def test_search_web_rejects_empty_query():
    assert call("search_web", {"query": "  "})["status"] == "error"


def test_read_document_known_and_unknown_id():
    ok = call("read_document", {"doc_id": "langgraph"})
    assert ok["status"] == "ok" and "interrupt" in ok["text"]
    assert call("read_document", {"doc_id": "does-not-exist"})["status"] == "error"
    assert call("read_document", {"doc_id": "../etc/passwd"})["status"] == "error"


def test_check_facts_verdicts():
    assert call("check_facts", {"statement": "LangGraph supports checkpoint and interrupt"})["verdict"] == "supported"
    assert call("check_facts", {"statement": "Market grew by 340%"})["verdict"] == "unsupported"
    assert call("check_facts", {"statement": "Something unrelated"})["verdict"] == "unknown"


def test_save_report_writes_file(tmp_path, monkeypatch):
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path))
    out = call("save_report", {"title": "AI agents 2026", "content": "Текст звіту"})
    assert out["status"] == "ok" and out["saved"] is True
    saved = tmp_path / "ai-agents-2026.md"
    assert saved.exists() and "Текст звіту" in saved.read_text(encoding="utf-8")


def test_save_report_rejects_path_traversal(tmp_path, monkeypatch):
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path))
    out = call("save_report", {"title": "../../evil", "content": "x"})
    assert out["status"] == "error"
    assert list(tmp_path.iterdir()) == []


def test_mcp_topic_is_in_knowledge_base_with_correct_expansion():
    out = call("read_document", {"doc_id": "mcp-protocol"})
    assert out["status"] == "ok" and "Model Context Protocol" in out["text"]
    hits = call("search_web", {"query": "MCP protocol"})["results"]
    assert any(r["doc_id"] == "mcp-protocol" for r in hits)
