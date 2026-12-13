"""LangSmith tracing для обох реалізацій MAS.

- LangGraph: нативний трейсинг через змінні LANGSMITH_* (кожен вузол і виклик LLM = span).
- CrewAI: OpenTelemetry (openinference-instrumentation-crewai) -> LangSmith, плюс кореневий @traceable.
- export_trace(): зберігає JSON-фрагмент trace (потрібен для здачі).
"""

from __future__ import annotations

import json
import os
import time
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

warnings.filterwarnings("ignore", message=".*list_runs.*")
ROOT = Path(__file__).resolve().parent
PROJECT = "aad-hm-4"
_crewai_instrumented = False


def setup_tracing(project: str = PROJECT) -> bool:
    """Увімкнути LangSmith. Повертає False, якщо немає LANGSMITH_API_KEY."""
    load_dotenv(ROOT / ".env", override=True)
    if not os.getenv("LANGSMITH_API_KEY"):
        return False
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_PROJECT"] = project
    return True


def instrument_crewai(project: str = PROJECT) -> None:
    """Підключити OTel-інструментацію CrewAI з експортом у LangSmith (один раз за процес)."""
    global _crewai_instrumented
    if _crewai_instrumented or not setup_tracing(project):
        return
    from langsmith.integrations.otel import configure
    from openinference.instrumentation.crewai import CrewAIInstrumentor

    configure(project_name=project)
    from openinference.instrumentation.openai import OpenAIInstrumentor

    CrewAIInstrumentor().instrument()
    OpenAIInstrumentor().instrument()  # LLM-spans: CrewAI викликає нативний клієнт openai
    _crewai_instrumented = True


def _run_to_dict(run) -> dict:
    return {
        "id": str(run.id),
        "name": run.name,
        "run_type": run.run_type,
        "parent_run_id": str(run.parent_run_id) if run.parent_run_id else None,
        "start_time": run.start_time.isoformat() if run.start_time else None,
        "end_time": run.end_time.isoformat() if run.end_time else None,
        "status": run.status,
        "error": run.error,
        "total_tokens": run.total_tokens,
        "prompt_tokens": run.prompt_tokens,
        "completion_tokens": run.completion_tokens,
        "total_cost": float(run.total_cost) if run.total_cost is not None else None,
    }


def flush_tracing() -> None:
    """Дослати фонові батчі: LangSmith-клієнт і OpenTelemetry-провайдер."""
    try:
        from langchain_core.tracers.langchain import wait_for_all_tracers

        wait_for_all_tracers()
    except Exception:
        pass
    try:
        from opentelemetry import trace

        provider = trace.get_tracer_provider()
        if hasattr(provider, "force_flush"):
            provider.force_flush()
    except Exception:
        pass


def export_trace(name_prefix: str, out_path: str | Path, since: datetime, project: str = PROJECT) -> dict | None:
    """Зберегти перший кореневий trace з ім'ям name_prefix*, створений після since, разом зі spans."""
    from langsmith import Client

    client = Client()
    roots = [
        r for r in client.list_runs(project_name=project, is_root=True, start_time=since, limit=100)
        if r.name.startswith(name_prefix)
    ]
    if not roots:
        return None
    root = min(roots, key=lambda r: r.start_time)
    spans = list(client.list_runs(project_name=project, trace_id=root.trace_id))
    spans.sort(key=lambda r: r.start_time)
    payload = {
        "project": project,
        "trace_id": str(root.trace_id),
        "root": root.name,
        "span_count": len(spans),
        "spans": [_run_to_dict(r) for r in spans],
    }
    Path(out_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
