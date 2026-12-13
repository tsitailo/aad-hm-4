"""Вимірювання токенів і вартості для LangGraph та CrewAI (бонус: cost tracking).

Ціни gpt-4.1 за 1M токенів (USD): input 2.00, cached input 0.50, output 8.00.
Перевірте актуальність на сторінці OpenAI pricing перед використанням цифр у звіті.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

PRICES_PER_MTOK = {"gpt-4.1": {"in": 2.00, "out": 8.00}}


@dataclass
class Usage:
    framework: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    llm_calls: int
    seconds: float

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def cost_usd(self) -> float:
        price = PRICES_PER_MTOK.get(self.model, PRICES_PER_MTOK["gpt-4.1"])
        return round(self.prompt_tokens / 1e6 * price["in"] + self.completion_tokens / 1e6 * price["out"], 5)

    def as_dict(self) -> dict:
        return {**asdict(self), "total_tokens": self.total_tokens, "cost_usd": self.cost_usd}


def usage_from_langchain(callback_usage: dict, framework: str, seconds: float) -> Usage:
    """callback_usage - результат UsageMetadataCallbackHandler.usage_metadata ({model: {...}})."""
    prompt = sum(v.get("input_tokens", 0) for v in callback_usage.values())
    completion = sum(v.get("output_tokens", 0) for v in callback_usage.values())
    model = next(iter(callback_usage), "gpt-4.1")
    return Usage(framework, model, prompt, completion, 0, seconds)


def usage_from_crewai(metrics: dict | None, model: str, seconds: float) -> Usage:
    metrics = metrics or {}
    return Usage("crewai", model, metrics.get("prompt_tokens", 0), metrics.get("completion_tokens", 0),
                 metrics.get("successful_requests", 0), seconds)
