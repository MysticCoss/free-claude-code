"""Fork regression coverage for compaction and 1M-context routing.

Kept in its own file so upstream rewrites of ``test_routing.py`` cannot drop
it. Claude Code marks a compaction request in the system prompt or in the last
user turn; FCC sends it to ``MODEL_COMPACT`` when one is configured.
"""

import pytest

from free_claude_code.application.routing import (
    COMPACT_SYSTEM_MARKER,
    COMPACT_USER_MARKER,
    ModelRouter,
)
from free_claude_code.config.loader import settings_from_env
from free_claude_code.config.model_refs import normalize_retired_model_settings
from free_claude_code.config.reasoning import ReasoningPreference
from free_claude_code.config.settings import Settings
from free_claude_code.core.anthropic import MessagesRequest
from free_claude_code.core.gateway_model_ids import gateway_model_id
from free_claude_code.core.json_types import JsonObject, JsonValue

RETIRED = "nvidia_nim/nvidia/nemotron-3-super-120b-a12b"
REPLACEMENT = "nvidia_nim/nvidia/nemotron-3.5-super-vl-120b-a12b"


def _settings(**values: object) -> Settings:
    return settings_from_env(
        {
            "MODEL": "deepseek/deepseek-chat",
            "MODEL_FALLBACKS": "open_router/fallback-model",
            "MODEL_COMPACT": "groq/compact-model[1m]",
            "REASONING_POLICY": ReasoningPreference.OFF,
            "REASONING_SONNET": ReasoningPreference.HIGH,
            "DEEPSEEK_API_KEY": "deepseek-key",
            "GROQ_API_KEY": "groq-key",
            "OPENROUTER_API_KEY": "open-router-key",
        }
        | values
    )


def _request(
    messages: list[JsonObject], system: JsonValue | None = None
) -> MessagesRequest:
    return MessagesRequest.model_validate(
        {
            "model": "claude-sonnet-5-5",
            "max_tokens": 64,
            "messages": messages,
            "system": system,
        }
    )


def _user(content: JsonValue) -> JsonObject:
    return {"role": "user", "content": content}


def _text(text: str) -> JsonObject:
    return {"type": "text", "text": text}


_SYSTEM_PROMPT = f"You are a helpful assistant tasked with {COMPACT_SYSTEM_MARKER}."
_USER_PROMPT = f"{COMPACT_USER_MARKER}. Do not call any tools."


@pytest.mark.parametrize(
    "request_data",
    [
        _request([_user("summarize")], system=_SYSTEM_PROMPT),
        _request(
            [_user("summarize")], system=[_text("billing"), _text(_SYSTEM_PROMPT)]
        ),
        _request([_user("hi"), _user(_USER_PROMPT)]),
        _request(
            [
                _user(
                    [
                        {"type": "tool_result", "tool_use_id": "t", "content": "ok"},
                        _text(_USER_PROMPT),
                    ]
                )
            ]
        ),
        # A trailing assistant prefill does not hide the prompt.
        _request(
            [_user([_text(_USER_PROMPT)]), {"role": "assistant", "content": "<s>"}]
        ),
    ],
    ids=["system-text", "system-blocks", "user-text", "user-blocks", "prefill"],
)
def test_compaction_requests_use_the_compaction_model(
    request_data: MessagesRequest,
) -> None:
    routed = ModelRouter(_settings()).resolve_messages_request(request_data)

    assert routed.resolved.primary.provider_model_ref == "groq/compact-model"
    assert routed.request.model == "compact-model"
    assert routed.resolved.fallbacks == ()
    # The compaction route follows the root policy, not the matched model's.
    assert routed.resolved.reasoning_preference is ReasoningPreference.OFF
    assert request_data.model == "claude-sonnet-5-5"


@pytest.mark.parametrize(
    "request_data",
    [
        _request([_user("please help")], system="You are Claude Code."),
        # Only the last user turn counts: an already compacted history may
        # still carry the marker in an earlier one.
        _request([_user(_USER_PROMPT), _user("continue")]),
        _request([_user(f"Why does the log say '{COMPACT_USER_MARKER}'?")]),
    ],
    ids=["ordinary", "earlier-turn", "quoted"],
)
def test_ordinary_requests_keep_normal_routing(request_data: MessagesRequest) -> None:
    routed = ModelRouter(_settings()).resolve_messages_request(request_data)

    assert routed.resolved.primary.provider_model_ref == "deepseek/deepseek-chat"
    assert len(routed.resolved.fallbacks) == 1
    assert routed.resolved.reasoning_preference is ReasoningPreference.HIGH


def test_compaction_without_a_compaction_model_keeps_normal_routing() -> None:
    routed = ModelRouter(_settings(MODEL_COMPACT=None)).resolve_messages_request(
        _request([_user(_USER_PROMPT)], system=_SYSTEM_PROMPT)
    )

    assert routed.resolved.primary.provider_model_ref == "deepseek/deepseek-chat"
    assert len(routed.resolved.fallbacks) == 1


@pytest.mark.parametrize("ref", [RETIRED, f"{RETIRED}[1m]"])
@pytest.mark.parametrize("gateway", [False, True])
def test_retired_selections_migrate_with_the_1m_marker(ref: str, gateway: bool) -> None:
    router = ModelRouter(_settings(NVIDIA_NIM_API_KEY="nvidia-key"))

    resolved = router.resolve(gateway_model_id(ref) if gateway else ref)

    assert resolved.primary.provider_model_ref == REPLACEMENT


@pytest.mark.parametrize(
    ("saved", "expected"),
    [(RETIRED, REPLACEMENT), ("github_models/openai/gpt-4.1", None)],
)
def test_saved_compaction_model_follows_retired_model_migrations(
    saved: str, expected: str | None
) -> None:
    migrated = normalize_retired_model_settings(
        {"MODEL_COMPACT": saved}, preserve_empty_overrides=False
    )

    assert migrated.get("MODEL_COMPACT") == expected


def test_mapped_model_with_1m_marker_reaches_the_provider_bare() -> None:
    # The [1m] strip on the MODEL_* mapping path sits inside upstream's
    # resolve(); the other [1m] tests cover the direct and Desktop paths.
    route = ModelRouter(_settings(MODEL_SONNET="deepseek/deepseek-chat[1m]")).resolve(
        "claude-sonnet-5-5"
    )

    assert route.primary.provider_model == "deepseek-chat"
    assert route.primary.provider_model_ref == "deepseek/deepseek-chat"


def test_1m_model_list_is_trimmed_deduplicated_and_idempotent() -> None:
    settings = _settings(FCC_1M_MODELS=" a/b , a/b[1m],, c/d ")

    assert settings.one_m_model_refs() == {"a/b", "c/d"}


def test_compaction_model_must_be_a_provider_model_ref() -> None:
    with pytest.raises(ValueError, match="MODEL_COMPACT"):
        _ = _settings(MODEL_COMPACT="no-slash")
