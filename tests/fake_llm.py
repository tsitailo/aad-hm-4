"""Скриптована модель для тестів графа без API-ключа."""

from __future__ import annotations

import time

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class ScriptedToolLLM(FakeMessagesListChatModel):
    """Повертає заготовлені повідомлення. bind_tools нічого не змінює.

    with_structured_output теж повертає цю саму модель, щоб граф Plan-and-Execute
    можна було зібрати без ключа. Виклик тоді дає AIMessage, а не Pydantic-модель:
    бойовий planner так не працює, для нього потрібен справжній LLM.
    """

    sleep_seconds: float = 0.0

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.sleep_seconds:
            time.sleep(self.sleep_seconds)
        message = self.responses[min(self.i, len(self.responses) - 1)]
        self.i += 1
        # Новий id, інакше add_messages затре попереднє повідомлення з тим самим id.
        return ChatResult(generations=[ChatGeneration(message=message.model_copy(update={"id": None}))])


def tool_call_msg(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])
