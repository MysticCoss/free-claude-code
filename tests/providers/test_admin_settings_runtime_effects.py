"""Admin UI settings take effect on provider runtime behavior.

Each test starts from a valid ``Settings`` object (the Admin UI writes
Settings) and proves the value drives real runtime behavior end to end:
timeouts reach ``ProviderConfig``, admission limits throttle live calls,
and host/port values bind.
"""

import asyncio
import socket
from unittest.mock import patch

import httpx2
import pytest

from free_claude_code.cli.server_socket import ServerSockets
from free_claude_code.config.loader import settings_from_env
from free_claude_code.config.provider_catalog import PROVIDER_CATALOG
from free_claude_code.config.settings import Settings
from free_claude_code.providers.admission import (
    ProviderAdmissionController,
    ProviderOperationKind,
)
from free_claude_code.providers.admission_policy import ProviderAdmissionLimits
from free_claude_code.providers.nvidia_nim import NvidiaNimProvider
from free_claude_code.providers.runtime import build_provider_config
from tests.mock_calls import keyword_arguments
from tests.providers.support import immediate_admission


def _admission_from_settings(settings: Settings) -> ProviderAdmissionController:
    """Build the real admission controller from the production limits policy."""
    limits = ProviderAdmissionLimits.from_settings(settings)
    return ProviderAdmissionController(
        provider_name="nvidia_nim",
        rate_limit=limits.rate_limit,
        rate_window=limits.rate_window,
        max_concurrency=limits.max_concurrency,
    )


def test_settings_http_timeouts_reach_provider_config() -> None:
    """Distinct Settings timeouts arrive intact on the built ProviderConfig."""
    settings = settings_from_env(
        {
            "NVIDIA_NIM_API_KEY": "test-key",
            "HTTP_CONNECT_TIMEOUT": 5.0,
            "HTTP_READ_TIMEOUT": 600.0,
            "HTTP_WRITE_TIMEOUT": 15.0,
        }
    )

    config = build_provider_config(PROVIDER_CATALOG["nvidia_nim"], settings)

    assert config.http_connect_timeout == 5.0
    assert config.http_read_timeout == 600.0
    assert config.http_write_timeout == 15.0


def test_settings_http_timeouts_reach_provider_client() -> None:
    """Settings timeouts flow through ProviderConfig into the HTTP client."""
    settings = settings_from_env(
        {
            "NVIDIA_NIM_API_KEY": "test-key",
            "HTTP_CONNECT_TIMEOUT": 5.0,
            "HTTP_READ_TIMEOUT": 600.0,
            "HTTP_WRITE_TIMEOUT": 15.0,
        }
    )
    config = build_provider_config(PROVIDER_CATALOG["nvidia_nim"], settings)

    with patch(
        "free_claude_code.providers.openai_chat.client.AsyncOpenAI"
    ) as mock_openai:
        _ = NvidiaNimProvider(config, admission=immediate_admission())
        timeout = keyword_arguments(mock_openai.call_args)["timeout"]

    assert isinstance(timeout, httpx2.Timeout)
    assert timeout.connect == 5.0
    assert timeout.read == 600.0
    assert timeout.write == 15.0


@pytest.mark.asyncio
async def test_settings_max_concurrency_limits_in_flight_provider_calls() -> None:
    """Settings(provider_max_concurrency=2) caps concurrent provider calls at 2."""
    settings = settings_from_env(
        {
            "NVIDIA_NIM_API_KEY": "test-key",
            "PROVIDER_RATE_LIMIT": 1_000_000,
            "PROVIDER_RATE_WINDOW": 1,
            "PROVIDER_MAX_CONCURRENCY": 2,
        }
    )
    controller = _admission_from_settings(settings)
    release = asyncio.Event()
    entered = asyncio.Event()
    in_flight = 0
    max_in_flight = 0
    entered_count = 0

    async def fake_provider_call() -> str:
        nonlocal in_flight, max_in_flight, entered_count
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        entered_count += 1
        if entered_count == 2:
            entered.set()
        try:
            await release.wait()
        finally:
            in_flight -= 1
        return "ok"

    tasks = [
        asyncio.create_task(
            controller.start_execution().run_call(
                fake_provider_call,
                operation_kind=ProviderOperationKind.GENERATION,
            )
        )
        for _ in range(4)
    ]
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        await asyncio.sleep(0.05)
        assert max_in_flight == 2
        assert all(not task.done() for task in tasks)
        release.set()
        results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=2)
        assert results == ["ok", "ok", "ok", "ok"]
        assert max_in_flight == 2
    finally:
        release.set()
        for task in tasks:
            _ = task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_settings_rate_limit_holds_excess_calls_in_window() -> None:
    """Settings(provider_rate_limit=1) parks the second call for the window."""
    settings = settings_from_env(
        {
            "NVIDIA_NIM_API_KEY": "test-key",
            "PROVIDER_RATE_LIMIT": 1,
            "PROVIDER_RATE_WINDOW": 60,
            "PROVIDER_MAX_CONCURRENCY": 1_000,
        }
    )
    controller = _admission_from_settings(settings)

    first = await controller.start_execution().open_attempt(
        ProviderOperationKind.GENERATION
    )
    try:
        await first.accept()
    finally:
        await first.aclose()

    second_task = asyncio.create_task(
        controller.start_execution().open_attempt(ProviderOperationKind.GENERATION)
    )
    try:
        await asyncio.sleep(0.1)
        assert not second_task.done()
    finally:
        _ = second_task.cancel()
        await asyncio.gather(second_task, return_exceptions=True)


def test_settings_host_port_bind_configured_loopback() -> None:
    """Settings host/port values are the address actually bound and listening."""
    settings = Settings(host="127.0.0.1", port=0)
    assert (settings.host, settings.port) != ("0.0.0.0", 8082)

    with ServerSockets.reserve(settings.host, settings.port) as reserved:
        assert len(reserved.sockets) > 0
        address: tuple[str, int] = reserved.sockets[0].getsockname()
        bound_port = address[1]
        assert bound_port not in (0, 8082, 8083)
        with socket.create_connection((settings.host, bound_port), timeout=2) as client:
            assert client.getpeername()[1] == bound_port


def test_settings_explicit_ephemeral_port_is_honored() -> None:
    """A concrete configured port number is the port the listener takes."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.bind(("127.0.0.1", 0))
        free_port: int = probe.getsockname()[1]
    finally:
        probe.close()
    assert free_port not in (8082, 8083)

    settings = Settings(host="127.0.0.1", port=free_port)

    with ServerSockets.reserve(settings.host, settings.port) as reserved:
        assert len(reserved.sockets) > 0
        assert {listener.getsockname()[1] for listener in reserved.sockets} == {
            free_port
        }
