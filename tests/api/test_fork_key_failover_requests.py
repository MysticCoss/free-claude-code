"""Fork regression coverage: a spent key fails over to the provider's next key.

Kept in its own file so upstream rewrites of ``test_fallback_key_requests.py``
cannot drop it. With no MODEL_FALLBACKS at all, a model whose first key is out
of quota (or rejected) runs on the next configured key of the same provider;
a failure no key change fixes is not repeated on every key.
"""

import json
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Unpack

import httpx
import httpx2
import pytest
from fastapi.testclient import TestClient
from typing_extensions import TypedDict

from free_claude_code.config.loader import settings_from_env
from free_claude_code.config.settings import Settings
from free_claude_code.providers.admission import ProviderAdmissionController
from free_claude_code.providers.admission_capacity import ProviderCapacityLimiter
from tests.api.support import create_test_app
from tests.api.test_delivered_stream_recovery import text_events

KEYS = ["synthetic-spent", "synthetic-fresh"]
MODEL = "groq/same-model"
_ERRORS = {
    429: ("rate_limit_error", "GoUsageLimitError: monthly quota used up"),
    403: ("permission_error", "Model access is disabled"),
    401: ("authentication_error", "Invalid API key"),
    400: ("invalid_request_error", "Unsupported parameter"),
}


class _NativeClientOptions(TypedDict, total=False, closed=True):
    timeout: httpx.Timeout
    follow_redirects: bool
    event_hooks: Mapping[str, list[Callable[[httpx.Request], Awaitable[None]]]]


class _SDKClientOptions(TypedDict, total=False, closed=True):
    timeout: httpx2.Timeout | float | None
    follow_redirects: bool
    limits: httpx2.Limits


def _serve(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure_status: int
) -> list[str]:
    """Answer chat completions; the first key fails with ``failure_status``."""
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "missing-ca.pem"))
    build = ProviderAdmissionController.__init__

    def one_attempt(
        self: ProviderAdmissionController,
        *,
        provider_name: str,
        rate_limit: int = 40,
        rate_window: float = 60.0,
        max_concurrency: int = 5,
        max_attempts: int = 1,
        capacity: ProviderCapacityLimiter | None = None,
    ) -> None:
        build(
            self,
            provider_name=provider_name,
            rate_limit=rate_limit,
            rate_window=rate_window,
            max_concurrency=max_concurrency,
            max_attempts=1,
            capacity=capacity,
        )

    monkeypatch.setattr(ProviderAdmissionController, "__init__", one_attempt)
    tokens: list[str] = []

    def payload(request: httpx.Request | httpx2.Request) -> tuple[int, bytes]:
        token = request.headers.get("authorization", "").removeprefix("Bearer ")
        tokens.append(token)
        if token == KEYS[0]:
            kind, message = _ERRORS[failure_status]
            body = {"error": {"type": kind, "message": message}}
            return failure_status, json.dumps(body).encode()
        events = text_events("chat", "fresh key worked")
        return 200, "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode()

    def native_response(request: httpx.Request) -> httpx.Response:
        status, content = payload(request)
        return httpx.Response(status, content=content)

    def sdk_response(request: httpx2.Request) -> httpx2.Response:
        status, content = payload(request)
        return httpx2.Response(status, content=content)

    native_init = httpx.AsyncClient.__init__
    sdk_init = httpx2.AsyncClient.__init__

    def init_native_client(
        client: httpx.AsyncClient,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        proxy: str | httpx.URL | httpx.Proxy | None = None,
        **options: Unpack[_NativeClientOptions],
    ) -> None:
        native_init(client, transport=httpx.MockTransport(native_response), **options)

    def init_sdk_client(
        client: httpx2.AsyncClient,
        *,
        transport: httpx2.AsyncBaseTransport | None = None,
        proxy: str | httpx2.URL | httpx2.Proxy | None = None,
        **options: Unpack[_SDKClientOptions],
    ) -> None:
        sdk_init(client, transport=httpx2.MockTransport(sdk_response), **options)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", init_native_client)
    monkeypatch.setattr(httpx2.AsyncClient, "__init__", init_sdk_client)
    return tokens


def _post(settings: Settings, wire: str) -> httpx.Response:
    body = (
        {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 64}
        if wire == "messages"
        else {"input": "hello"}
    )
    with TestClient(create_test_app(settings)) as client:
        return client.post(f"/v1/{wire}", json={"model": MODEL, "stream": True, **body})


def _settings() -> Settings:
    return settings_from_env(
        {
            "MODEL": MODEL,
            "GROQ_API_KEY": KEYS,
            "PROVIDER_RATE_LIMIT": 1000,
            "PROVIDER_RATE_WINDOW": 1,
        }
    )


@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize("failure_status", [429, 403, 401])
def test_spent_key_fails_over_to_the_next_key_without_fallbacks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure_status: int, wire: str
) -> None:
    tokens = _serve(monkeypatch, tmp_path, failure_status)

    result = _post(_settings(), wire)

    assert result.status_code == 200, result.text
    assert "fresh key worked" in result.text
    assert tokens == KEYS
    assert all(key not in result.text for key in KEYS)


def test_request_failures_are_not_repeated_on_every_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tokens = _serve(monkeypatch, tmp_path, 400)

    result = _post(_settings(), "messages")

    assert "fresh key worked" not in result.text
    assert tokens == [KEYS[0]]


@pytest.mark.parametrize("wire", ["messages", "responses"])
def test_a_request_failure_on_the_last_model_reaches_the_client(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, wire: str
) -> None:
    # Skipped alternate keys must not turn the failure into an empty success.
    _ = _serve(monkeypatch, tmp_path, 400)

    result = _post(_settings(), wire)

    assert result.status_code == 400, result.text
    assert "Unsupported parameter" in result.text


def test_a_request_failure_still_falls_back_to_another_configured_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Only the failed model's added alternate keys are skipped: a configured
    # fallback row still runs (here on Key 2, which answers).
    tokens = _serve(monkeypatch, tmp_path, 400)
    settings = settings_from_env(
        {
            "MODEL": MODEL,
            "GROQ_API_KEY": KEYS,
            "PROVIDER_RATE_LIMIT": 1000,
            "PROVIDER_RATE_WINDOW": 1,
            "MODEL_FALLBACKS": [{"model": "groq/other-model", "api_key_number": 2}],
        }
    )

    result = _post(settings, "messages")

    assert result.status_code == 200, result.text
    assert "fresh key worked" in result.text
    assert tokens == KEYS
