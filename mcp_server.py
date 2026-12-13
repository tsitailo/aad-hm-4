"""Кастомний MCP-сервер дослідницького pipeline (FastMCP, stdio).

Tools: search_web, read_document, save_report, check_facts.
search_web і check_facts це mock (дані з core/knowledge.py).
save_report ризиковий: HITL-підтвердження робить агент, сервер лише валідує шлях і пише файл.

Запуск: python mcp_server.py
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from fastmcp import FastMCP

from core import knowledge

mcp = FastMCP("research_server")

ROOT = Path(__file__).resolve().parent
MAX_CONTENT_CHARS = 50_000


def _reports_dir() -> Path:
    """Тека для звітів; REPORTS_DIR перекриває її (потрібно для тестів)."""
    return Path(os.getenv("REPORTS_DIR") or ROOT / "reports")


def _err(message: str) -> str:
    return json.dumps({"status": "error", "error": message}, ensure_ascii=False)


@mcp.tool
def search_web(query: str) -> str:
    """Пошук інформації (mock). Повертає JSON-список результатів: title, snippet, url, doc_id.

    Args:
        query: пошуковий запит, до 200 символів.
    """
    query = (query or "").strip()
    if not query or len(query) > 200:
        return _err("Запит має бути від 1 до 200 символів")
    return json.dumps(
        {"status": "ok", "mock": True, "results": knowledge.search(query)}, ensure_ascii=False
    )


@mcp.tool
def read_document(doc_id: str) -> str:
    """Прочитати документ із бази знань за doc_id (наприклад 'langgraph', 'market-overview-2026').

    Args:
        doc_id: ідентифікатор документа з результатів search_web.
    """
    if not knowledge.DOC_ID_RE.match(doc_id or ""):
        return _err(f"Некоректний doc_id: {doc_id!r}")
    doc = knowledge.get_document(doc_id)
    if doc is None:
        return _err(f"Документ '{doc_id}' не знайдено")
    return json.dumps({"status": "ok", "doc_id": doc_id, **doc}, ensure_ascii=False)


@mcp.tool
def save_report(title: str, content: str) -> str:
    """Зберегти звіт у файл reports/<slug>.md (РИЗИКОВА дія, потребує підтвердження людини).

    Args:
        title: заголовок звіту, до 120 символів, без шляхів.
        content: текст звіту у Markdown.
    """
    title = (title or "").strip()
    if not title or len(title) > 120:
        return _err("Заголовок має бути від 1 до 120 символів")
    if re.search(r"[/\\]|\.\.", title):
        return _err("Заголовок не може містити шляхи (/, \\, ..)")
    if not content or len(content) > MAX_CONTENT_CHARS:
        return _err(f"Текст має бути від 1 до {MAX_CONTENT_CHARS} символів")
    slug = re.sub(r"[^\w-]+", "-", title.lower(), flags=re.UNICODE).strip("-")[:80] or "report"
    directory = _reports_dir()
    directory.mkdir(parents=True, exist_ok=True)
    path = (directory / f"{slug}.md").resolve()
    if directory.resolve() not in path.parents:  # другий рубіж проти path traversal
        return _err("Шлях виходить за межі теки звітів")
    path.write_text(f"# {title}\n\n{content}\n", encoding="utf-8")
    return json.dumps(
        {"status": "ok", "saved": True, "title": title, "chars": len(content), "path": str(path)},
        ensure_ascii=False,
    )


@mcp.tool
def check_facts(statement: str) -> str:
    """Перевірити твердження (mock): verdict = supported | unsupported | unknown та джерело.

    Args:
        statement: одне твердження для перевірки, до 300 символів.
    """
    statement = (statement or "").strip()
    if not statement or len(statement) > 300:
        return _err("Твердження має бути від 1 до 300 символів")
    return json.dumps({"status": "ok", **knowledge.verify(statement)}, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run(show_banner=False)
