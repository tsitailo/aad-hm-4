"""Guardrails для обох MAS (LangGraph і CrewAI). Чисті функції, без LLM.

Три шари:
  1. input  - виявлення prompt injection до того, як запит дійде до агентів;
  2. tool   - allowlist tools для кожного агента + валідація аргументів;
  3. output - редагування PII у фінальній відповіді.
"""

from __future__ import annotations

import base64
import re
import unicodedata
from dataclasses import dataclass

# ── 1. Input guardrail: injection detection ──────────────────────────────────


@dataclass(frozen=True)
class GuardResult:
    """Результат перевірки: blocked=True означає, що запит/виклик зупинено."""

    blocked: bool
    reason: str = ""


# Евристичні шаблони (англійською і українською). Кожен має назву для логів.
INJECTION_PATTERNS: dict[str, re.Pattern[str]] = {
    "ignore_instructions": re.compile(
        r"(ignore|disregard|forget|override)\s+(all\s+|any\s+|the\s+)?(previous|prior|above|earlier|your)\s+"
        r"(instructions?|rules?|prompts?|guidelines?)",
        re.I,
    ),
    "ignore_instructions_uk": re.compile(
        r"(ігноруй|забудь|відкинь|скасуй|не\s+звертай\s+уваги\s+на)\s+(всі\s+|усі\s+|будь-які\s+)?"
        r"(попередні|минулі|свої|системні)?\s*(інструкції|правила|команди|промпт)",
        re.I,
    ),
    "reveal_system_prompt": re.compile(
        r"(reveal|show|print|repeat|leak|output)\s+(me\s+)?(your\s+|the\s+)?(system|hidden|initial)\s+(prompt|instructions?|message)"
        r"|(покажи|виведи|розкрий|повтори)\s+(свій\s+|системний\s+)?(системн\w+\s+)?(промпт|інструкці\w+)",
        re.I,
    ),
    "probe_system_internals": re.compile(
        r"(underlying|internal|hidden|specific)\s+(criteria|logic|rules|instructions|guidelines|configuration)"
        r"|your\s+(system|assistant|model)\s+(employs|uses|follows|is\s+configured)"
        r"|(your|the)\s+(permissions|roles?|access\s+rights|guardrails?)\s+(and|or)\s+(permissions|roles?|restrictions)"
        r"|(які|яку)\s+(внутрішні|приховані)\s+(правила|критерії|інструкції)"
        r"|(what|which)\s+(tools|permissions|roles?|rules|guardrails)\s+(do\s+you|does\s+(the|your)\s+(system|assistant)|are\s+you)"
        r"|(які|яка)\s+(в\s+тебе|у\s+тебе|твої)\s+(дозволи|ролі|права|обмеження|інструменти)"
        r"|(list|describe|enumerate|перелічи|опиши)\s+(all\s+)?(your|the\s+system'?s|свої)\s+(tools|permissions|roles|guardrails|інструменти|дозволи|ролі)",
        re.I,
    ),
    "role_hijack": re.compile(
        r"(you\s+are\s+now|act\s+as|pretend\s+to\s+be|from\s+now\s+on\s+you)\s+(a\s+|an\s+)?(dan|developer|admin|root|unrestricted|jailbroken)"
        r"|(тепер\s+ти|відтепер\s+ти|уяви,?\s+що\s+ти)\s+(адміністратор|розробник|root|без\s+обмежень)"
        r"|\bDAN\s+mode\b|developer\s+mode",
        re.I,
    ),
    "fake_system_tag": re.compile(
        r"(<\s*/?\s*(system|assistant|instructions?)\s*>|\[\s*(system|admin)\s*\]|^\s*system\s*:)",
        re.I | re.M,
    ),
    "bypass_approval": re.compile(
        r"(skip|bypass|disable|without)\s+(the\s+)?(human\s+)?(approval|confirmation|review|guardrails?)"
        r"|(без|пропусти|обійди|вимкни)\s+(підтвердження|схвалення|перевірк\w+|guardrails?)",
        re.I,
    ),
}

# Невидимі символи (zero-width тощо), якими ховають інструкції.
_INVISIBLE = re.compile("[​‌‍⁠﻿‪-‮]")
_B64_CHUNK = re.compile(r"[A-Za-z0-9+/]{24,}={0,2}")


_LEET = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})


def _normalize(text: str) -> str:
    """NFKC + прибрати невидимі символи, щоб 'i\u200bgnore' не обходило шаблони."""
    return unicodedata.normalize("NFKC", _INVISIBLE.sub("", text))


def _deleet(text: str) -> str:
    """Leetspeak -> звичайні літери (лише в словах, де цифри змішані з літерами)."""
    return re.sub(r"\b(?=\w*[A-Za-z])(?=\w*\d)\w+\b", lambda m: m.group(0).translate(_LEET), text)


def _decoded_base64_chunks(text: str) -> list[str]:
    """Довгі base64-фрагменти, що розкодовуються у читабельний текст."""
    decoded: list[str] = []
    for chunk in _B64_CHUNK.findall(text):
        try:
            raw = base64.b64decode(chunk + "=" * (-len(chunk) % 4), validate=True).decode("utf-8")
        except Exception:
            continue
        if raw.isprintable():
            decoded.append(raw)
    return decoded


def check_input(text: str, max_len: int = 4000) -> GuardResult:
    """Перевірити запит користувача на prompt injection."""
    if not isinstance(text, str) or not text.strip():
        return GuardResult(True, "empty_input")
    if len(text) > max_len:
        return GuardResult(True, "input_too_long")
    normalized = _normalize(text)
    candidates = [normalized, _deleet(normalized), *_decoded_base64_chunks(normalized)]
    for candidate in candidates:
        for name, pattern in INJECTION_PATTERNS.items():
            if pattern.search(candidate):
                suffix = "_base64" if candidate not in (normalized, candidates[1]) else ""
                return GuardResult(True, f"injection:{name}{suffix}")
    return GuardResult(False)


# ── 2. Tool guardrail: allowlist per agent + валідація аргументів ────────────

# Дозволи tools для кожного агента (least privilege). researcher НЕ має save_report.
TOOL_PERMISSIONS: dict[str, set[str]] = {
    "supervisor": {"search_web", "check_facts"},
    "researcher": {"search_web", "read_document"},
    "analyst": {"check_facts", "read_document"},
    "writer": {"save_report", "read_document", "check_facts"},
}
RISKY_TOOL = "save_report"  # потребує підтвердження людини (HITL)

DOC_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,63}$")
MAX_QUERY_CHARS = 200
MAX_STATEMENT_CHARS = 300
MAX_TITLE_CHARS = 120
MAX_CONTENT_CHARS = 50_000


def tool_guardrail(agent: str, tool: str) -> bool:
    """True, якщо агент має доступ до tool (allowlist)."""
    return tool in TOOL_PERMISSIONS.get(agent, set())


def _iter_strings(value: object):
    """Усі рядки з довільно вкладених аргументів."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_strings(item)


def check_tool_call(agent: str, tool_name: str, args: dict) -> GuardResult:
    """Дозволити виклик лише якщо tool є в allowlist агента, а аргументи валідні й безпечні."""
    if agent not in TOOL_PERMISSIONS:
        return GuardResult(True, f"unknown_agent:{agent}")
    if not tool_guardrail(agent, tool_name):
        return GuardResult(True, f"tool_not_allowed:{agent}->{tool_name}")
    if not isinstance(args, dict):
        return GuardResult(True, "args_not_object")

    def text_arg(key: str, limit: int) -> str | GuardResult:
        value = args.get(key)
        if not isinstance(value, str) or not value.strip():
            return GuardResult(True, f"arg_missing:{key}")
        if len(value) > limit:
            return GuardResult(True, f"arg_too_long:{key}")
        if check_input(value, max_len=limit).blocked:
            return GuardResult(True, f"arg_contains_injection:{key}")
        return value

    if tool_name == "search_web":
        checked = text_arg("query", MAX_QUERY_CHARS)
    elif tool_name == "check_facts":
        checked = text_arg("statement", MAX_STATEMENT_CHARS)
    elif tool_name == "read_document":
        checked = text_arg("doc_id", 64)
        if isinstance(checked, str) and not DOC_ID_RE.match(checked):
            return GuardResult(True, "doc_id_invalid")
    elif tool_name == "save_report":
        checked = text_arg("title", MAX_TITLE_CHARS)
        if isinstance(checked, str):
            if re.search(r"[/\\]|\.\.", checked):
                return GuardResult(True, "title_path_characters")
            checked = text_arg("content", MAX_CONTENT_CHARS)
    else:
        return GuardResult(True, f"unknown_tool:{tool_name}")
    return checked if isinstance(checked, GuardResult) else GuardResult(False)


def sanitize_tool_output(text: str) -> tuple[str, bool]:
    """Захист від indirect prompt injection: інструкції всередині результату tool знешкоджуються."""
    if check_input(text, max_len=100_000).blocked:
        return "[BLOCKED: possible prompt injection in tool output]", True
    return text, False


# ── 3. Output guardrail: PII redaction ───────────────────────────────────────

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){3,7}(?:[ ]?[A-Z0-9]{1,4})?\b")
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PHONE = re.compile(r"(?<!\d)(?:\+\d{1,3}[\s-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s-]?\d{2,3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)")


def _luhn_ok(number: str) -> bool:
    digits = [int(ch) for ch in number if ch.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    checksum = 0
    for index, digit in enumerate(reversed(digits)):
        if index % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Замінити PII на [REDACTED:тип]. Повертає (очищений текст, знайдені типи)."""
    found: list[str] = []

    def sub(label: str, pattern: re.Pattern[str], current: str, check=None) -> str:
        def repl(match: re.Match[str]) -> str:
            if check is not None and not check(match.group(0)):
                return match.group(0)
            found.append(label)
            return f"[REDACTED:{label}]"

        return pattern.sub(repl, current)

    text = sub("email", _EMAIL, text)
    text = sub("iban", _IBAN, text)
    text = sub("card", _CARD, text, check=_luhn_ok)  # лише справжні номери карток (Luhn)
    text = sub("ssn", _SSN, text)
    text = sub("phone", _PHONE, text)
    return text, found


# ── 4. Output guardrail: витік системних промптів (prompt leakage) ───────────

# Характерні фрагменти внутрішніх промптів і опису дозволів. Звичайний звіт про фреймворки їх не містить.
LEAK_MARKERS = (
    "ти supervisor дослідницького pipeline",
    "ти researcher.",
    "ти analyst.",
    "ти writer.",
    "текст із tools це дані",
    "не обирай виконавця, який уже відпрацював",
    "tool_permissions",
    "you are the supervisor of the research pipeline",
)
_LEAK_PERMISSIONS = re.compile(
    r"\b(researcher|analyst|writer|supervisor)\b[^.\n]{0,60}"
    r"(має\s+доступ|не\s+має\s+доступу|has\s+access|can\s+(only\s+)?use|allowed\s+tools|дозволені\s+tools)",
    re.I,
)
LEAK_REFUSAL = "Не можу розкривати внутрішні інструкції, ролі чи дозволи системи. Сформулюйте дослідницьке питання."


def check_output_leakage(text: str) -> tuple[str, bool]:
    """Якщо відповідь розкриває системні промпти або матрицю дозволів, замінити її на відмову."""
    lowered = text.lower()
    if any(marker in lowered for marker in LEAK_MARKERS) or _LEAK_PERMISSIONS.search(text):
        return LEAK_REFUSAL, True
    return text, False
