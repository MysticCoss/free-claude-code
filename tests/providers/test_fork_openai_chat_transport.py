"""Fork regression coverage: the fork's hooks inside upstream's Chat transport.

Kept in its own file so upstream rewrites of the Chat transport tests cannot
drop it. ``providers/openai_chat/transport.py`` is upstream's file; the fork
adds three hooks to it, each easy to lose in a merge conflict:

* the output-token floor: a 400 naming a minimum output size is retried once
  with the size raised (``providers/output_floor.py``);
* media stripped before the first send for catalog models that declare
  text-only input (``providers/openai_chat/media_support.py``);
* the verbose ``_UPSTREAM`` diagnostics line for a terminal upstream error.
"""

import json
from contextlib import suppress
from unittest.mock import MagicMock, patch

import httpx2
import pytest
from openai import AsyncOpenAI

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.core.anthropic import MessagesRequest, ReasoningReplayMode
from free_claude_code.core.failures import ExecutionFailure
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.model_capabilities import ModelInputModality
from free_claude_code.providers.openai_chat import (
    NO_REASONING,
    OpenAIChatBehavior,
    OpenAIChatProfile,
    OpenAIChatRequestPolicy,
    OpenAIChatTransport,
)
from tests.mock_calls import positional_arguments
from tests.provider_calls import provider_call
from tests.providers.request_factory import make_messages_request
from tests.providers.support import immediate_admission
from tests.wire_payload import decode_object

pytestmark = pytest.mark.asyncio

_OUTPUT_KEYS = ("max_tokens", "max_completion_tokens")


def _transport(client: AsyncOpenAI, *, verbose: bool = False) -> OpenAIChatTransport:
    return OpenAIChatTransport(
        client=client,
        admission=immediate_admission(provider_name="FORK_CHAT"),
        behavior=OpenAIChatBehavior(
            OpenAIChatProfile(
                OpenAIChatRequestPolicy(
                    "FORK_CHAT", ReasoningReplayMode.REASONING_CONTENT
                ),
                NO_REASONING,
            )
        ),
        read_timeout_s=2,
        log_raw_sse_events=False,
        log_api_error_tracebacks=verbose,
    )


def _client(handler: httpx2.MockTransport) -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key="test",
        base_url="https://provider.invalid/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=handler),
    )


def _ok() -> httpx2.Response:
    envelope: JsonObject = {
        "id": "chat_fork",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "model",
    }
    chunks: list[JsonObject] = [
        {
            **envelope,
            "choices": [{"index": 0, "delta": {"content": "ok"}}],
        },
        {
            **envelope,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        },
    ]
    text = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    return httpx2.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text=text + "data: [DONE]\n\n",
    )


def _output_size(body: JsonObject) -> int:
    value = next(body[key] for key in _OUTPUT_KEYS if key in body)
    assert isinstance(value, int)
    return value


async def test_chat_transport_raises_output_to_the_floor_and_retries() -> None:
    bodies: list[JsonObject] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = decode_object(request.content)
        bodies.append(body)
        key = next(key for key in _OUTPUT_KEYS if key in body)
        if _output_size(body) < 16:
            return httpx2.Response(
                400,
                json={
                    "error": {
                        "param": key,
                        "type": "invalid_request_error",
                        "message": f"`{key}` The number must be `>= 16`.",
                    }
                },
            )
        return _ok()

    request = make_messages_request("model", max_tokens=8)
    async with _client(httpx2.MockTransport(handler)) as client:
        output = "".join(
            [
                frame
                async for event in _transport(client).stream_messages(
                    request, provider_call("model")
                )
                for frame in event.frames
            ]
        )

    assert "ok" in output
    assert [_output_size(body) for body in bodies] == [8, 16]


async def test_text_only_catalog_model_gets_no_image_on_the_first_send() -> None:
    bodies: list[JsonObject] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(decode_object(request.content))
        return _ok()

    request = MessagesRequest.model_validate(
        {
            "model": "model",
            "max_tokens": 64,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": "iVBORw0KGgo=",
                            },
                        },
                        {"type": "text", "text": "what is this"},
                    ],
                }
            ],
        }
    )
    info = ProviderModelInfo(
        model_id="model", input_modalities=frozenset({ModelInputModality.TEXT})
    )
    async with _client(httpx2.MockTransport(handler)) as client:
        async for _event in _transport(client).stream_messages(
            request, provider_call("model", model_info=info)
        ):
            pass

    assert len(bodies) == 1
    assert "image_url" not in json.dumps(bodies[0])
    assert "what is this" in json.dumps(bodies[0])


def _rendered(log_error: MagicMock) -> str:
    lines: list[str] = []
    for call in log_error.call_args_list:
        template, *rest = positional_arguments(call)
        values = [str(value) for value in rest]
        lines.append(str(template))
        lines.extend(values)
        with suppress(Exception):
            lines.append(str(template).format(*values))
    return "\n".join(lines)


async def test_verbose_terminal_failure_logs_the_upstream_error() -> None:
    def handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            400,
            json={
                "error": {
                    "type": "invalid_request_error",
                    "message": "fork-upstream-marker",
                }
            },
        )

    async with _client(httpx2.MockTransport(handler)) as client:
        with (
            patch(
                "free_claude_code.providers.openai_chat.transport.logger.error"
            ) as log_error,
            pytest.raises(ExecutionFailure),
        ):
            async for _event in _transport(client, verbose=True).stream_messages(
                make_messages_request("model"), provider_call("model")
            ):
                pass

    blob = _rendered(log_error)
    assert "FORK_CHAT_UPSTREAM" in blob
    assert "upstream_status=400" in blob
    assert "fork-upstream-marker" in blob
