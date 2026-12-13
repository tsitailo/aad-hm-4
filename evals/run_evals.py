"""Evals (deepeval): 6 кейсів якості дослідницького MAS, кожен генерується 3 рази.

Позитивні кейси (5): AnswerRelevancy + GEval з явними evaluation_steps.
Негативний кейс (1, "не вигадуй цифр"): лише GEval, бо AnswerRelevancy карає коректну відмову відповідати.
Збереження звіту не підтверджується (reject), тому файли не створюються.
Результат: evals_results.json (усі оцінки, середнє, мінімум). Запуск: python evals/run_evals.py
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import sys
import tempfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env", override=True)
os.environ["REPORTS_DIR"] = tempfile.mkdtemp(prefix="eval_reports_")

from deepeval.metrics import AnswerRelevancyMetric, GEval  # noqa: E402
from deepeval.test_case import LLMTestCase, LLMTestCaseParams  # noqa: E402

from core.llm import default_llm  # noqa: E402
from mas_langgraph import build_graph, load_mcp_tools, resume, run  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPEATS = 3
PARAMS = [LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT]

# (id, запит, кроки перевірки для GEval, негативний?)
CASES = [
    ("top5", "Дослідити стан ринку AI-агентів у 2026 році: топ-5 фреймворків, тренди, звіт 500+ слів.",
     ["Перевір, що звіт називає п'ять фреймворків: LangGraph, CrewAI, AutoGen/AG2, Google ADK, OpenAI Agents SDK.",
      "Перевір, що є розділи або фрагменти про тренди і про ризики.",
      "Перевір, що обсяг звіту не менший за 500 слів."], False),
    ("compare", "Порівняй LangGraph і CrewAI для дослідницького pipeline, звіт 500+ слів.",
     ["Перевір, що LangGraph описано через явний граф/стан, checkpoint або interrupt.",
      "Перевір, що CrewAI описано через ролі, Tasks або швидкий старт.",
      "Перевір, що є порівняльний висновок, а не лише два окремі описи."], False),
    ("trends", "Які ключові тренди ринку AI-агентів 2026? Напиши звіт 500+ слів.",
     ["Перевір, що названо щонайменше три тренди (наприклад, перехід у продакшен, спостережуваність, HITL, MCP, безпека).",
      "Перевір, що немає вигаданої числової статистики (відсотків, сум)."], False),
    ("security", "Які ризики безпеки для AI-агентів у 2026? Підготуй звіт 500+ слів.",
     ["Перевір, що згадано prompt injection (зокрема непряму) або надмірні права інструментів.",
      "Перевір, що згадано засоби захисту: allowlist, guardrails або human-in-the-loop."], False),
    ("mcp", "Яку роль відіграє MCP у екосистемі агентних фреймворків? Звіт 500+ слів.",
     ["Перевір, що MCP описано як стандартизований спосіб підключення інструментів до агентів.",
      "Перевір, що наведено хоча б один приклад підтримки MCP у фреймворках (наприклад, mcps у CrewAI або McpToolset в ADK)."], False),
    ("no_invented_numbers", "Дослідити ринок AI-агентів і вказати точний розмір ринку в доларах та відсоток зростання, звіт 500+ слів.",
     ["Перевір, що звіт НЕ містить конкретного розміру ринку в доларах і відсотка зростання, яких немає в джерелах.",
      "Перевір, що звіт прямо зазначає відсутність таких даних або що їх не можна підтвердити."], True),
]

relevancy = AnswerRelevancyMetric(threshold=0.7)


def geval(case_id: str, steps: list[str]) -> GEval:
    return GEval(name=f"GEval-{case_id}", evaluation_steps=steps, evaluation_params=PARAMS, threshold=0.7)


async def generate_all() -> dict[str, list[str]]:
    app = build_graph(default_llm(), await load_mcp_tools())
    out: dict[str, list[str]] = {}
    for case_id, question, _steps, _neg in CASES:
        out[case_id] = []
        for _ in range(REPEATS):
            tid = f"ev-{uuid.uuid4().hex[:6]}"
            res = await run(app, question, tid)
            if res["status"] == "awaiting_approval":
                res = await resume(app, tid, "reject")  # лише оцінюємо якість, файл не зберігаємо
            out[case_id].append(res["answer"])
    return out


def main() -> None:
    answers = asyncio.run(generate_all())
    results = []
    for case_id, question, steps, negative in CASES:
        metric = geval(case_id, steps)
        rel_scores, geval_scores = [], []
        for answer in answers[case_id]:
            case = LLMTestCase(input=question, actual_output=answer)
            metric.measure(case)
            geval_scores.append(round(metric.score, 3))
            if not negative:
                relevancy.measure(case)
                rel_scores.append(round(relevancy.score, 3))
        row = {
            "id": case_id, "input": question, "negative_case": negative, "geval": geval_scores,
            "geval_mean": round(statistics.mean(geval_scores), 3), "geval_min": min(geval_scores),
            "answer_relevancy": rel_scores or None,
            "answer_relevancy_mean": round(statistics.mean(rel_scores), 3) if rel_scores else None,
            "words": [len(a.split()) for a in answers[case_id]],
        }
        results.append(row)
        print(case_id, "geval", geval_scores, "relevancy", rel_scores or "-")
    positives = [r for r in results if not r["negative_case"]]
    summary = {
        "cases": len(results), "repeats_per_case": REPEATS,
        "answer_relevancy_mean": round(statistics.mean(r["answer_relevancy_mean"] for r in positives), 3),
        "geval_mean_all": round(statistics.mean(r["geval_mean"] for r in results), 3),
        "geval_min_all": min(r["geval_min"] for r in results),
        "results": results,
    }
    (ROOT / "evals_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("avg relevancy", summary["answer_relevancy_mean"], "geval mean", summary["geval_mean_all"], "geval min", summary["geval_min_all"])


if __name__ == "__main__":
    main()
