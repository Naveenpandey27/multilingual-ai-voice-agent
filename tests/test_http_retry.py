import httpx
import pytest

from app.core.errors import (
    ProviderAuthError,
    ProviderQuotaError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderUnavailableError,
)
from app.services.http import RetryPolicy, send_with_retries

POLICY = RetryPolicy(max_retries=2, backoff_base_seconds=0)


def client_for(responses: list[httpx.Response | Exception]) -> tuple[httpx.AsyncClient, list[int]]:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        item = responses[min(len(calls), len(responses) - 1)]
        calls.append(1)
        if isinstance(item, Exception):
            raise item
        return item

    return httpx.AsyncClient(base_url="https://test", transport=httpx.MockTransport(handler)), calls


async def test_retries_5xx_then_succeeds() -> None:
    sleeps: list[float] = []

    async def record_sleep(delay: float) -> None:
        sleeps.append(delay)

    client, calls = client_for([httpx.Response(503), httpx.Response(200, json={"ok": True})])
    response = await send_with_retries(
        client, "GET", "/x", provider="P", policy=POLICY, sleep=record_sleep
    )
    assert response.json() == {"ok": True}
    assert len(calls) == 2
    assert len(sleeps) == 1


async def test_honours_retry_after_header() -> None:
    sleeps: list[float] = []

    async def record_sleep(delay: float) -> None:
        sleeps.append(delay)

    client, _ = client_for(
        [httpx.Response(429, headers={"Retry-After": "2"}), httpx.Response(200)]
    )
    await send_with_retries(client, "GET", "/x", provider="P", policy=POLICY, sleep=record_sleep)
    assert sleeps == [2.0]


async def test_retries_timeouts_then_raises_unavailable() -> None:
    client, calls = client_for([httpx.ReadTimeout("slow")])

    async def no_sleep(_: float) -> None: ...

    with pytest.raises(ProviderUnavailableError, match="timed out"):
        await send_with_retries(client, "GET", "/x", provider="P", policy=POLICY, sleep=no_sleep)
    assert len(calls) == 3  # 1 attempt + 2 retries


@pytest.mark.parametrize(
    ("status", "error_type"),
    [
        (401, ProviderAuthError),
        (402, ProviderQuotaError),
        (415, ProviderRequestError),
    ],
)
async def test_non_retryable_errors_fail_fast(status: int, error_type: type) -> None:
    client, calls = client_for(
        [httpx.Response(status, json={"error": "bad", "message": "nope"})]
    )
    with pytest.raises(error_type) as exc_info:
        await send_with_retries(client, "GET", "/x", provider="P", policy=POLICY)
    assert len(calls) == 1
    assert exc_info.value.upstream_status == status


async def test_rate_limit_exhausted_raises_rate_limit_error() -> None:
    client, calls = client_for(
        [httpx.Response(429, json={"error": "rate_limit_exceeded", "message": "slow down"})]
    )

    async def no_sleep(_: float) -> None: ...

    with pytest.raises(ProviderRateLimitError) as exc_info:
        await send_with_retries(client, "GET", "/x", provider="P", policy=POLICY, sleep=no_sleep)
    assert exc_info.value.upstream_code == "rate_limit_exceeded"
    assert len(calls) == 3


async def test_parses_openai_style_error_body() -> None:
    client, _ = client_for(
        [httpx.Response(400, json={"error": {"message": "too long", "code": "context_length_exceeded"}})]
    )
    with pytest.raises(ProviderRequestError) as exc_info:
        await send_with_retries(client, "POST", "/x", provider="P", policy=POLICY)
    assert exc_info.value.upstream_code == "context_length_exceeded"
    assert "too long" in exc_info.value.message
