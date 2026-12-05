"""Send questions that need the web to a search-capable model; everything else to the
normal model.

Two ways a question reaches the web-search model:

1. **Obvious live-information requests** (news, weather, prices, scores, "latest",
   "search ..."; also in Hindi and Hinglish) go there directly.
2. **Everything else** goes to the primary model first, which is told to answer with
   the marker ``[[WEB_SEARCH]]`` if it needs current or factual information it does
   not have. A reply that is the marker, or that says it has no information on the
   topic, is handed over to the web-search model.

The web-search model is Groq's ``openai/gpt-oss-*`` with the built-in
``browser_search`` tool (https://console.groq.com/docs/browser-search), configured in
:mod:`app.container`. If it fails, a usable primary reply is returned instead of an error.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Sequence
from dataclasses import replace
from typing import Literal

from app.core.errors import ProviderError
from app.services.llm.base import ChatMessage
from app.services.llm.service import LLMResult, LLMService

logger = logging.getLogger(__name__)

WebSearchMode = Literal["auto", "always", "off"]
ESCALATION_MARKER = "[[WEB_SEARCH]]"

PRIMARY_INSTRUCTION = (
    "Web search: if answering needs current or live information (news, weather, prices, "
    "scores, recent events) or specific facts you do not reliably know (for example about "
    "a particular company, product or person), do not guess and do not say you cannot "
    f"help: reply with exactly {ESCALATION_MARKER} and nothing else. A search will then "
    "be made for the user. This replaces any earlier instruction to say that you have "
    "no internet access or live data."
)
WEB_INSTRUCTION = (
    "For this message you DO have internet access, which replaces any earlier "
    "instruction saying otherwise: search the web with the browser_search tool. Use it to find current, "
    "reliable information for the user's latest message, then answer it. Your answer "
    "is spoken aloud: one to three short sentences in the language required above, no "
    "URLs, no markdown, no lists and no citation marks. You may name a source in words "
    "(for example 'according to Reuters'). If the search finds nothing reliable, say so "
    "briefly."
)

# Requests that obviously need live data. Deliberately narrow: a false positive costs a
# web search, a false negative still has the primary model's escalation as a backstop.
_LIVE_PATTERNS = [
    r"\b(latest|breaking|news|headlines?|weather|forecast|temperature outside|stock price|share price|"
    r"exchange rate|price of|score|live score|who won|results? of|right now|currently happening|"
    r"this week'?s|today'?s (?:news|weather|price|match|score|headlines?))\b",
    r"\b(search|google|look up|lookup|browse)\b",
    r"\b(taaza|taza|khabar|khabren|samachar|mausam|keemat|kimat|daam|bhav|score kya)\b",
    r"\b(search|google)\s+kar",
    r"(ताज़ा|ताजा|ख़बर|खबर|समाचार|मौसम|कीमत|क़ीमत|दाम|भाव|स्कोर|सर्च|गूगल)",
]
_LIVE = re.compile("|".join(_LIVE_PATTERNS), re.IGNORECASE)

# Replies in which the primary model says it lacks the information.
_NO_INFO = re.compile(
    r"(i (?:do not|don't) have (?:any |enough |specific |reliable |up-to-date |current |real-time )?"
    r"(?:information|details|data|knowledge|access)|i(?:'m| am) not (?:sure|aware)|"
    r"i (?:cannot|can't|can not) (?:browse|access|check|look up|search)|"
    r"no (?:information|details) (?:about|on)|"
    r"जानकारी नहीं|पता नहीं|उपलब्ध नहीं|"
    r"(?:jaankari|jankari|information) nahi|pata nahi)",
    re.IGNORECASE,
)


def needs_live_data(text: str) -> bool:
    return bool(_LIVE.search(text))


def admits_no_information(text: str) -> bool:
    return bool(_NO_INFO.search(text))


def _with_instruction(messages: Sequence[ChatMessage], instruction: str) -> list[ChatMessage]:
    """Append ``instruction`` to the system message (or add one)."""
    out = list(messages)
    if out and out[0].role == "system":
        out[0] = ChatMessage("system", f"{out[0].content}\n\n{instruction}")
    else:
        out.insert(0, ChatMessage("system", instruction))
    return out


def _last_user_text(messages: Sequence[ChatMessage]) -> str:
    return next((m.content for m in reversed(messages) if m.role == "user"), "")


class WebSearchRouter(LLMService):
    """An :class:`LLMService` that hands web questions to a search-capable model."""

    def __init__(self, primary: LLMService, web: LLMService, *, mode: WebSearchMode = "auto") -> None:
        super().__init__(primary.provider, deadline_seconds=primary.deadline_seconds)
        self.primary = primary
        self.web = web
        self.mode = mode

    async def complete(self, messages: Sequence[ChatMessage]) -> LLMResult:
        if self.mode == "off":
            return await self.primary.complete(messages)
        if self.mode == "always":
            return await self._search(messages, reason="always")

        question = _last_user_text(messages)
        if needs_live_data(question):
            return await self._search(messages, reason="live_data_request")

        started = time.perf_counter()
        first = await self.primary.complete(_with_instruction(messages, PRIMARY_INSTRUCTION))
        asked = ESCALATION_MARKER in first.text or "WEB_SEARCH" in first.text
        if not asked and not admits_no_information(first.text):
            return first
        reason = "model_requested_search" if asked else "model_lacked_information"
        spent = round((time.perf_counter() - started) * 1000, 1)
        fallback = None if asked else first
        return await self._search(
            messages, reason=reason, escalated=first, escalation_ms=spent, fallback=fallback
        )

    async def _search(
        self,
        messages: Sequence[ChatMessage],
        *,
        reason: str,
        escalated: LLMResult | None = None,
        escalation_ms: float | None = None,
        fallback: LLMResult | None = None,
    ) -> LLMResult:
        logger.info("Routing to web search model %s (%s)", self.web.name, reason)
        try:
            result = await self.web.complete(_with_instruction(messages, WEB_INSTRUCTION))
        except ProviderError as exc:
            if fallback is None:
                # No usable answer without the web (the marker cannot be spoken).
                raise ProviderError(
                    f"Web search is unavailable right now ({exc.message})",
                    provider=self.web.name,
                    upstream_status=exc.upstream_status,
                ) from exc
            logger.warning("Web search failed (%s); using the primary model's reply", exc.code)
            return replace(fallback, route="primary", route_reason="web_search_failed")
        return replace(
            result,
            route="web_search",
            route_reason=reason,
            escalation_usage=escalated.usage if escalated else None,
            escalation_latency_ms=escalation_ms,
        )
