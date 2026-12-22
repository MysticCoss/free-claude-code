"""Claude Desktop 3P listener lifecycle beside the main FCC server.

The main server serves both ports. It used to run the desktop port as a second
uvicorn server in its own thread, whose event loop shared the runtime with the
main one: upstream HTTP pools, admission events, and locks are loop-bound, so
requests failed with "bound to a different event loop" as soon as both ports
reused one pooled connection.

Each test runs real ``ServerSupervisor`` generations on ephemeral ports.
"""

import asyncio
import http.client
import http.server
import json
import socket
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from typing import override
from unittest.mock import patch

import httpx
import pytest
from starlette.types import ASGIApp, Receive, Scope, Send

from free_claude_code.cli import commands
from free_claude_code.cli.commands import ServerSupervisor
from free_claude_code.config.settings import Settings
from free_claude_code.core.json_types import JsonObject
from free_claude_code.runtime.asgi import RuntimeASGIApp
from tests.api.support import create_test_app, runtime_for_app
from tests.wire_payload import decode_object


def _ephemeral_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        address: tuple[str, int] = probe.getsockname()
        return address[1]


def _settings() -> Settings:
    return Settings(
        host="127.0.0.1",
        port=_ephemeral_port(),
        messaging_platform="none",
        fcc_update_auto=False,
        enable_claude_desktop_3p=True,
        claude_desktop_port=_ephemeral_port(),
    )


async def _respond(send: Send, payload: JsonObject) -> None:
    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-type", b"application/json")],
        }
    )
    await send({"type": "http.response.body", "body": json.dumps(payload).encode()})


async def _report_loop(scope: Scope, receive: Receive, send: Send) -> None:
    """Answer with the accepting port and the event loop that served it."""
    server: tuple[str, int] = scope["server"]
    await _respond(
        send, {"port": server[1], "loop": str(id(asyncio.get_running_loop()))}
    )


def _get(port: int, path: str = "/") -> JsonObject:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        assert response.status == 200
        return decode_object(response.read())
    finally:
        connection.close()


def _await_served(port: int, timeout_s: float = 15.0) -> JsonObject:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            return _get(port)
        except OSError, http.client.HTTPException:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.05)


def _is_released(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1", port)) != 0


def _hold_port(port: int) -> socket.socket:
    holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    holder.bind(("127.0.0.1", port))
    holder.listen(16)
    return holder


@contextmanager
def _served(
    settings: Settings, app: ASGIApp = _report_loop
) -> Generator[ServerSupervisor]:
    """Run supervised generations of ``app`` until the block exits."""

    def build(_settings: Settings, **_callbacks: object) -> RuntimeASGIApp:
        return RuntimeASGIApp(app, runtime_for_app(create_test_app(settings)))

    supervisor = ServerSupervisor(console_logging=False)
    errors: list[BaseException] = []

    def serve() -> None:
        try:
            supervisor.run(open_admin_browser=False)
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=serve, name="fcc-test-supervisor", daemon=True)
    with (
        patch.object(commands, "load_server_settings", return_value=settings),
        patch("free_claude_code.runtime.bootstrap.build_asgi_app", build),
    ):
        worker.start()
        try:
            yield supervisor
        finally:
            supervisor.request_stop()
            worker.join(20.0)
    assert not worker.is_alive(), "supervisor did not exit after a full stop"
    assert errors == []


def test_one_event_loop_serves_both_ports() -> None:
    settings = _settings()
    with _served(settings):
        main = _await_served(settings.port)
        desktop = _await_served(settings.claude_desktop_port)

    assert main["port"] == settings.port
    assert desktop["port"] == settings.claude_desktop_port
    assert main["loop"] == desktop["loop"]
    assert _is_released(settings.port)
    assert _is_released(settings.claude_desktop_port)


def test_both_ports_reuse_one_pooled_upstream_connection() -> None:
    connections: set[int] = set()

    class Upstream(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            connections.add(self.client_address[1])
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            _ = self.wfile.write(b"ok")

        @override
        def log_message(self, format: str, *args: object) -> None:
            pass

    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    upstream.daemon_threads = True
    thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    thread.start()
    clients: list[httpx.AsyncClient] = []

    async def relay(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["path"] == "/close":
            # Only the loop that opened the pooled connection can close it.
            await clients[0].aclose()
            await _respond(send, {})
            return
        if len(clients) == 0:
            clients.append(httpx.AsyncClient(trust_env=False))
        response = await clients[0].get(f"http://127.0.0.1:{upstream.server_port}/")
        await _respond(send, {"upstream": response.text})

    settings = _settings()
    try:
        with _served(settings, relay):
            _ = _await_served(settings.port)
            try:
                _ = _await_served(settings.claude_desktop_port)
                for _ in range(3):
                    assert _get(settings.port) == {"upstream": "ok"}
                    assert _get(settings.claude_desktop_port) == {"upstream": "ok"}
            finally:
                _ = _get(settings.port, "/close")
        assert len(connections) == 1
    finally:
        upstream.shutdown()
        upstream.server_close()
        thread.join(5)


def test_contended_desktop_port_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """The previous generation's socket may briefly outlive its server.

    Serving without reserving the port first died on EADDRINUSE while the logs
    already claimed "starting", so 8083 stayed dead until the next restart.
    """

    monkeypatch.setattr(commands, "DESKTOP_LISTENER_BIND_ATTEMPTS", 200)
    monkeypatch.setattr(commands, "DESKTOP_LISTENER_BIND_RETRY_SECONDS", 0.05)
    settings = _settings()
    holder = _hold_port(settings.claude_desktop_port)
    releaser = threading.Timer(0.3, holder.close)
    releaser.daemon = True
    with _served(settings):
        releaser.start()
        desktop = _await_served(settings.claude_desktop_port)
    releaser.join()

    assert desktop["port"] == settings.claude_desktop_port


def test_held_desktop_port_leaves_the_main_server_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(commands, "DESKTOP_LISTENER_BIND_ATTEMPTS", 2)
    monkeypatch.setattr(commands, "DESKTOP_LISTENER_BIND_RETRY_SECONDS", 0.01)
    settings = _settings()
    holder = _hold_port(settings.claude_desktop_port)
    try:
        with _served(settings):
            assert _await_served(settings.port)["port"] == settings.port
    finally:
        holder.close()


def test_configuration_restart_serves_the_desktop_port_again() -> None:
    settings = _settings()
    with _served(settings) as supervisor:
        first = _await_served(settings.claude_desktop_port)
        _ = _await_served(settings.port)
        assert supervisor.request_restart()
        deadline = time.monotonic() + 15
        while True:
            second = _await_served(settings.claude_desktop_port)
            if second["loop"] != first["loop"] or time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        main = _await_served(settings.port)

    assert second["port"] == settings.claude_desktop_port
    assert second["loop"] != first["loop"]
    assert main["loop"] == second["loop"]
