"""Contract tests for the OpenAI-compatible (Sonex Vyas) LLM adapter against the documented request/response shapes."""

import json

import httpx
import pytest

from app.core.errors import ProviderError
from app.services.http import RetryPolicy
from app.services.llm.openai_compatible import OpenAICompatibleLLM
from app.services.llm.base import ChatMessage

POLICY = RetryPolicy(max_retries=2, backoff_base_seconds=0)


def sonex_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url="https://api.sonexlabs.com",
        headers={"Authorization": "Bearer vsk_test"},
        transport=httpx.MockTransport(handler),
    )


# --- Vyas / OpenAI-compatible LLM ---------------------------------------------------------
async def test_llm_sends_openai_request_and_parses_reply() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "model": "vyas",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": " Namaste! "}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
            },
        )

    client = httpx.AsyncClient(
        base_url="https://api.sonexlabs.com/v1", transport=httpx.MockTransport(handler)
    )
    llm = OpenAICompatibleLLM(client, model="vyas", provider_name="Sonex Vyas", max_tokens=50)
    reply = await llm.generate([ChatMessage("system", "Be brief."), ChatMessage("user", "Hi")])

    assert seen[0].url.path == "/v1/chat/completions"
    body = json.loads(seen[0].content)
    assert body["model"] == "vyas"
    assert body["max_tokens"] == 50
    assert body["messages"][1] == {"role": "user", "content": "Hi"}
    assert reply.text == "Namaste!"
    assert reply.completion_tokens == 3


async def test_llm_empty_reply_raises() -> None:
    client = httpx.AsyncClient(
        base_url="https://x/v1",
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "  "}}]})
        ),
    )
    llm = OpenAICompatibleLLM(client, model="vyas", provider_name="Sonex Vyas")
    with pytest.raises(ProviderError, match="empty reply"):
        await llm.generate([ChatMessage("user", "Hi")])
