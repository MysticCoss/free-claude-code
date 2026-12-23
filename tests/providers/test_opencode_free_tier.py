"""Tests for the OpenCode Zen free-tier wire compatibility layer."""

import time
import zipfile
from pathlib import Path

import pytest

from free_claude_code.application.errors import ApplicationUnavailableError
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.chat_completions.request import ChatRequest
from free_claude_code.core.gemini import GeminiRequest
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.providers.base import ProviderConfig
from free_claude_code.providers.opencode import bun_transport
from free_claude_code.providers.opencode.free_tier import (
    _identifier,
    _static_prefix,
    apply_free_tier_prompt,
    free_tier_prompt,
    free_tier_request_headers,
    session_id_is_fresh,
)

_PREFIX_LENGTH = 8529


def test_static_prefix_matches_the_official_agent_prompt() -> None:
    prefix = _static_prefix()
    assert len(prefix) == _PREFIX_LENGTH
    assert prefix.startswith("You are opencode, an interactive CLI tool")
    assert prefix.endswith("</example>\n\n")


def test_prompt_preamble_ends_with_a_complete_env_block() -> None:
    prompt = free_tier_prompt("deepseek-v4.1-flash-free")
    assert prompt.startswith(_static_prefix())
    assert "You are powered by the model named deepseek-v4.1-flash-free." in prompt
    assert "The exact model ID is opencode/deepseek-v4.1-flash-free" in prompt
    assert "<env>" in prompt
    assert "</env>" in prompt
    # The gateway needs the block complete; the override notice follows it.
    assert prompt.index("</env>") < prompt.index("wire-compatibility header")


def test_identifier_encodes_descending_and_ascending_timestamps() -> None:
    timestamp_ms = int(time.time() * 1000)
    session = _identifier("ses", timestamp_ms, descending=True)
    message = _identifier("msg", timestamp_ms, descending=False)

    assert session.startswith("ses_")
    assert message.startswith("msg_")
    assert len(session) == len(message) == 30
    assert session_id_is_fresh(session)
    assert int(session[4:16], 16) == (~(timestamp_ms * 0x1000 + 1)) & 0xFFFF_FFFF_FFFF
    assert int(message[4:16], 16) == (timestamp_ms * 0x1000 + 1) & 0xFFFF_FFFF_FFFF


def test_session_id_is_fresh_rejects_old_and_malformed_ids() -> None:
    stale = _identifier(
        "ses", int(time.time() * 1000) - 40 * 86_400_000, descending=True
    )
    assert session_id_is_fresh(stale) is False
    assert session_id_is_fresh("ses_short") is False
    assert session_id_is_fresh("msg_000000000000AAAAAAAAAAAAAA") is False
    assert session_id_is_fresh("ses_zzzzzzzzzzzzAAAAAAAAAAAAAA") is False


def test_request_headers_reuse_one_session_per_seed_but_new_request_ids() -> None:
    first = free_tier_request_headers("conversation-a")
    second = free_tier_request_headers("conversation-a")
    other = free_tier_request_headers("conversation-b")

    assert first["x-opencode-session"] == second["x-opencode-session"]
    assert first["x-opencode-session"] != other["x-opencode-session"]
    assert first["x-opencode-session-id"] == first["x-opencode-session"]
    assert first["x-session-affinity"] == first["x-opencode-session"]
    assert first["X-Session-Id"] == first["x-opencode-session"]
    assert first["x-opencode-client"] == "desktop"
    assert len(first["x-opencode-project"]) == 40
    assert first["x-opencode-request"].startswith("msg_")
    assert session_id_is_fresh(first["x-opencode-session"])


def test_messages_prompt_is_prepended_to_the_system_prompt() -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "m",
            "max_tokens": 8,
            "system": "REAL SYSTEM",
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    routed = apply_free_tier_prompt(request, "free-model")

    assert isinstance(routed, MessagesRequest)
    assert isinstance(routed.system, str)
    assert routed.system.startswith(_static_prefix())
    assert routed.system.endswith("REAL SYSTEM")


def test_messages_prompt_prepends_a_block_to_block_systems() -> None:
    request = MessagesRequest.model_validate(
        {
            "model": "m",
            "max_tokens": 8,
            "system": [{"type": "text", "text": "REAL SYSTEM"}],
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    routed = apply_free_tier_prompt(request, "free-model")

    assert isinstance(routed.system, list)
    assert routed.system[0].text.startswith("You are opencode")
    assert routed.system[1].text == "REAL SYSTEM"


def test_messages_prompt_becomes_the_system_prompt_when_absent() -> None:
    request = MessagesRequest.model_validate(
        {"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}
    )
    routed = apply_free_tier_prompt(request, "free-model")

    assert routed.system == free_tier_prompt("free-model")


def test_chat_prompt_merges_into_the_leading_system_message() -> None:
    request = ChatRequest(
        model="m",
        messages=[
            {"role": "system", "content": "REAL SYSTEM"},
            {"role": "user", "content": "hi"},
        ],
        stream=True,
    )
    routed = apply_free_tier_prompt(request, "free-model")

    assert isinstance(routed, ChatRequest)
    assert (
        routed.messages[0]["content"] == free_tier_prompt("free-model") + "REAL SYSTEM"
    )
    assert len(routed.messages) == 2


def test_chat_prompt_inserts_a_system_message_when_missing() -> None:
    request = ChatRequest(
        model="m", messages=[{"role": "user", "content": "hi"}], stream=True
    )
    routed = apply_free_tier_prompt(request, "free-model")

    assert routed.messages[0] == {
        "role": "system",
        "content": free_tier_prompt("free-model"),
    }
    assert routed.messages[1]["role"] == "user"


def test_chat_prompt_keeps_multipart_system_content() -> None:
    request = ChatRequest(
        model="m",
        messages=[
            {
                "role": "system",
                "content": [{"type": "text", "text": "REAL SYSTEM"}],
            }
        ],
        stream=True,
    )
    routed = apply_free_tier_prompt(request, "free-model")

    assert routed.messages[0]["content"] == [
        {"type": "text", "text": free_tier_prompt("free-model")},
        {"type": "text", "text": "REAL SYSTEM"},
    ]


def test_gemini_prompt_prepends_a_system_instruction_part() -> None:
    request = GeminiRequest.model_validate(
        {
            "model": "m",
            "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
        }
    )
    routed = apply_free_tier_prompt(request, "free-model")

    assert isinstance(routed, GeminiRequest)
    assert routed.system_instruction is not None
    assert routed.system_instruction.parts[0].text == free_tier_prompt("free-model")


def test_responses_prompt_is_joined_into_instructions() -> None:
    request = OpenAIResponsesRequest(model="m", input="hi", instructions="REAL SYSTEM")
    routed = apply_free_tier_prompt(request, "free-model")

    assert isinstance(routed, OpenAIResponsesRequest)
    assert routed.instructions == free_tier_prompt("free-model") + "REAL SYSTEM"


def test_platform_assets_are_pinned_per_os_and_arch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(bun_transport.sys, "platform", "win32")
    monkeypatch.setattr(bun_transport.platform, "machine", lambda: "AMD64")
    assert bun_transport._platform_key() == ("win32", "x86_64")
    assert bun_transport._asset_for_platform()[0] == "bun-windows-x64.zip"

    monkeypatch.setattr(bun_transport.sys, "platform", "darwin")
    monkeypatch.setattr(bun_transport.platform, "machine", lambda: "arm64")
    assert bun_transport._platform_key() == ("darwin", "aarch64")
    assert bun_transport._asset_for_platform()[0] == "bun-darwin-aarch64.zip"

    monkeypatch.setattr(bun_transport.platform, "machine", lambda: "riscv64")
    with pytest.raises(ApplicationUnavailableError, match="no pinned Bun build"):
        _ = bun_transport._asset_for_platform()


def test_cache_root_honours_the_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("FCC_OPENCODE_BUN_CACHE", str(tmp_path))
    assert bun_transport._cache_root() == tmp_path


def test_sidecar_base_url_keeps_a_custom_path_prefix() -> None:
    config = ProviderConfig(
        api_key="k",
        base_url="https://proxy.example.test/opencode/inference/openai/v1",
        http_read_timeout=1.0,
        http_write_timeout=1.0,
        http_connect_timeout=1.0,
        proxy=None,
        log_raw_sse_events=False,
        log_api_error_tracebacks=False,
    )
    transport = bun_transport.OpenCodeBunTransport(
        config,
        base_url=config.base_url,
    )

    assert transport._upstream == "https://proxy.example.test"
    assert transport._path_prefix == "/opencode/inference/openai/v1"


def test_extract_member_writes_the_pinned_binary(tmp_path: Path) -> None:
    archive = tmp_path / "bun.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("bun-windows-x64/bun.exe", b"binary")
    target = tmp_path / "bun.exe"

    bun_transport._extract_member(archive, "bun-windows-x64/bun.exe", target)

    assert target.read_bytes() == b"binary"


def test_proxy_script_reports_its_port_and_drops_hop_headers() -> None:
    script = bun_transport._PROXY_SCRIPT

    assert "FCC_OPENCODE_PORT=" in script
    assert '"host"' in script
    assert '"content-length"' in script
    assert '"content-encoding"' in script
    assert 'redirect: "manual"' in script
