"""Routing web questions to Groq (gpt-oss + browser_search); everything else to the main LLM."""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import SecretStr

from app.container import build_container
from app.conversation.formatter import ResponseFormatter
from app.core.config import Settings
from app.core.errors import ProviderError
from app.language import Language
from app.services.llm.base import ChatMessage
from app.services.llm.router import (
    ESCALATION_MARKER,
    WebSearchRouter,
    admits_no_information,
    needs_live_data,
)
from app.services.llm.service import LLMService
from tests.conftest import FakeLLM, make_conversations

MESSAGES = [ChatMessage("system", "Be brief. You have no internet access."), ChatMessage("user", "Tell me about Evalueserve")]


def router(primary_reply: str = "Sure!", web_reply: str = "Evalueserve is an analytics company.", mode="auto"):
    primary, web = FakeLLM(primary_reply), FakeLLM(web_reply)
    web.name = "Groq web search"
    return WebSearchRouter(LLMService(primary), LLMService(web), mode=mode), primary, web


@pytest.mark.parametrize(
    "text",
    [
        "What's the latest news on ISRO?",
        "weather in Delhi",
        "search for the best laptops",
        "aaj ka mausam kaisa hai",
        "petrol ki keemat kya hai",
        "आज की ताज़ा ख़बर क्या है",
        "India vs Australia ka score kya hai",
    ],
)
def test_live_data_requests_are_recognised(text: str) -> None:
    assert needs_live_data(text)


@pytest.mark.parametrize("text", ["Tell me a joke", "मुझे एक कहानी सुनाओ", "aaj mujhe kya karna chahiye", "How do I cook dal?"])
def test_ordinary_requests_are_not_live(text: str) -> None:
    assert not needs_live_data(text)


def test_no_information_replies_are_recognised() -> None:
    assert admits_no_information("I'm sorry, I don't have information about Evalueserve.")
    assert admits_no_information("मुझे इसके बारे में जानकारी नहीं है।")
    assert admits_no_information("Mujhe iske baare mein jankari nahi hai")
    assert not admits_no_information("Dal is cooked with lentils, water and spices.")


async def test_ordinary_question_stays_on_primary() -> None:
    llm, primary, web = router("Sure! Here's how.")
    result = await llm.complete([ChatMessage("system", "Be brief."), ChatMessage("user", "How do I cook dal?")])
    assert result.route == "primary" and result.text == "Sure! Here's how."
    assert len(primary.calls) == 1 and not web.calls
    assert ESCALATION_MARKER in primary.calls[0][0].content  # primary was told how to escalate


async def test_live_question_goes_straight_to_web_search() -> None:
    llm, primary, web = router()
    result = await llm.complete([ChatMessage("system", "Be brief."), ChatMessage("user", "latest cricket score")])
    assert result.route == "web_search" and result.route_reason == "live_data_request"
    assert not primary.calls and len(web.calls) == 1
    assert "browser_search" in web.calls[0][0].content and "DO have internet access" in web.calls[0][0].content


async def test_marker_escalates_and_records_primary_usage() -> None:
    llm, primary, web = router(ESCALATION_MARKER)
    result = await llm.complete(MESSAGES)
    assert result.route == "web_search" and result.route_reason == "model_requested_search"
    assert result.text == "Evalueserve is an analytics company."
    assert result.escalation_usage is not None and result.escalation_usage.total_tokens == 50
    assert web.calls[0][-1].content == "Tell me about Evalueserve"  # same question and history


async def test_i_dont_know_reply_escalates() -> None:
    llm, _, web = router("Sorry, I don't have information about Evalueserve.")
    result = await llm.complete(MESSAGES)
    assert result.route_reason == "model_lacked_information" and len(web.calls) == 1


async def test_web_failure_falls_back_to_the_primary_reply() -> None:
    llm, _, web = router("Sorry, I don't have information about Evalueserve.")
    web.fail = True
    result = await llm.complete(MESSAGES)
    assert result.route == "primary" and result.route_reason == "web_search_failed"
    assert "don't have information" in result.text


async def test_web_failure_after_marker_is_an_error() -> None:
    llm, _, web = router(ESCALATION_MARKER)
    web.fail = True
    with pytest.raises(ProviderError, match="Web search is unavailable"):
        await llm.complete(MESSAGES)


async def test_modes_always_and_off() -> None:
    always, primary, web = router(mode="always")
    assert (await always.complete(MESSAGES)).route == "web_search" and not primary.calls
    off, primary, web = router(mode="off")
    assert (await off.complete(MESSAGES)).route == "primary" and not web.calls
    assert ESCALATION_MARKER not in primary.calls[0][0].content


async def test_route_is_stored_with_the_reply() -> None:
    primary, web = FakeLLM(ESCALATION_MARKER), FakeLLM("Evalueserve is based in Gurugram.")
    conversations = make_conversations(None)
    conversations.llm = WebSearchRouter(LLMService(primary), LLMService(web))
    reply = await conversations.respond("Tell me about Evalueserve")
    assert reply.text == "Evalueserve is based in Gurugram."
    [_, assistant] = await conversations.memory.turns(reply.conversation.conversation_id)
    assert assistant.metadata["llm"]["route"] == "web_search"


def test_citation_marks_are_not_spoken() -> None:
    out = ResponseFormatter().format(
        "Evalueserve was founded in 2000 【0†L1-L4】 and is based in Gurugram [1].",
        target=Language.ENGLISH,
        finish_reason="stop",
    )
    assert out.text == "Evalueserve was founded in 2000 and is based in Gurugram."


async def test_groq_request_matches_the_documented_browser_search_call(tmp_path) -> None:
    """Wiring: the container sends Groq the documented request and routes the reply."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = json.loads(request.content)
        if request.url.host == "api.groq.com":
            return httpx.Response(200, json={
                "id": "groq_1", "model": body["model"],
                "choices": [{"message": {"role": "assistant", "content": "Evalueserve is an analytics firm 【0†L2】."}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 900, "completion_tokens": 120, "total_tokens": 1020},
            })
        return httpx.Response(200, json={  # Sonex Vyas asks for a search
            "id": "vyas_1", "model": "vyas",
            "choices": [{"message": {"role": "assistant", "content": ESCALATION_MARKER}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 300, "completion_tokens": 5, "total_tokens": 305},
        })

    settings = Settings(
        _env_file=None, environment="test", sonex_api_key=SecretStr("vsk_test"), llm_provider="sonex",
        groq_api_key=SecretStr("gsk_test"), sonex_max_retries=0, conversation_backend="memory",
        pipeline_log_path=str(tmp_path / "p.jsonl"), tts_log_path=str(tmp_path / "t.jsonl"),
    )
    container = build_container(settings, transport=httpx.MockTransport(handler))
    try:
        reply = await container.agent.conversations.respond("Tell me about Evalueserve")
    finally:
        await container.aclose()

    assert reply.text == "Evalueserve is an analytics firm."
    assert reply.llm.provider == "Groq web search" and reply.llm.escalation_usage.total_tokens == 305
    groq = next(r for r in seen if r.url.host == "api.groq.com")
    assert str(groq.url) == "https://api.groq.com/openai/v1/chat/completions"
    assert groq.headers["Authorization"] == "Bearer gsk_test"
    body = json.loads(groq.content)
    assert body["model"] == "openai/gpt-oss-20b"
    assert body["tools"] == [{"type": "browser_search"}]
    assert body["tool_choice"] == "required" and body["reasoning_effort"] == "low"
    sonex = next(r for r in seen if r.url.host == "api.sonexlabs.com")
    assert sonex.headers["Authorization"] == "Bearer vsk_test"  # keys never cross providers


def test_web_search_needs_a_groq_key() -> None:
    assert not Settings(_env_file=None, groq_api_key=None).web_search_enabled
    assert Settings(_env_file=None, groq_api_key=SecretStr("g")).web_search_enabled
    assert not Settings(_env_file=None, groq_api_key=SecretStr("g"), web_search_mode="off").web_search_enabled
