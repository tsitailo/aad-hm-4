"""Окремо експортувати trace-фрагменти з LangSmith за часом останнього demo.py (comparison.json)."""

import json
import time
from datetime import datetime
from pathlib import Path

import tracing

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    tracing.setup_tracing()
    results = json.loads((ROOT / "comparison.json").read_text(encoding="utf-8"))
    for key, prefix, file in (("langgraph", "mas-langgraph", "trace_langgraph.json"), ("crewai", "Crew_", "trace_crewai.json")):
        since = datetime.fromisoformat(results[key]["trace_since"])
        payload = tracing.export_trace(prefix, ROOT / file, since)
        print(key, "->", f"{file}: {payload['span_count']} spans" if payload else "не знайдено")
