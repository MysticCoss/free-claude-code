"""Fork regression coverage for Claude Desktop 3P model-id compatibility.

Kept in its own file so upstream rewrites of ``test_model_listing.py`` or
``test_routing.py`` cannot drop it. Covers the desktop-safe id codec
interop with every catalog provider, the dedicated-port and Desktop
user-agent request detection, the /v1/models desktop view, the supervisor
listener plan, and inbound routing. The readable munging scheme (hyphen +
first-vowel rotation, spelled out where Desktop would still reject it) is
the fork's own; this file pins its integration (second listener, port
default view, [1m] variants and rows).
"""

import re

import pytest
from fastapi import Request
from fastapi.testclient import TestClient
from pydantic import ValidationError

from free_claude_code.api.dependencies import is_claude_desktop_request
from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.application.routing import ModelRouter
from free_claude_code.cli.commands import desktop_listener_port
from free_claude_code.config.admin.manifest import FIELD_BY_KEY
from free_claude_code.config.loader import settings_from_env
from free_claude_code.config.provider_catalog import SUPPORTED_PROVIDER_IDS
from free_claude_code.config.reasoning import ReasoningPreference
from free_claude_code.config.settings import Settings
from free_claude_code.core.gateway_model_ids import (
    decode_gateway_model_id,
    desktop_model_id,
    munge_desktop_ref,
)
from free_claude_code.core.json_types import JsonObject
from tests.api.support import create_test_app, provider_manager_for_app
from tests.wire_payload import object_array, response_object

_PROVIDER_IDS = frozenset(SUPPORTED_PROVIDER_IDS)
_DESKTOP_BASE_URL = "http://testserver:8083"
_MAIN_BASE_URL = "http://testserver"

# Claude Desktop lists models with Electron's default user agent; the
# Windows Store build appends " MSIX".
_DESKTOP_USER_AGENTS = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like "
    "Gecko) Claude/1.6.0 Chrome/140.0.7339.249 Electron/38.4.0 Safari/537.36 MSIX",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, "
    "like Gecko) Claude/1.6.0 Chrome/140.0.7339.249 Electron/38.4.0 Safari/537.36",
)
_OTHER_USER_AGENTS = (
    "claude-cli/2.1.30 (external, cli)",
    "claude-cli/2.1.30 (external, claude-desktop)",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like "
    "Gecko) Chrome/140.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like "
    "Gecko) Slack/4.46.99 Chrome/140.0.7339.249 Electron/38.4.0 Safari/537.36",
    "",
)

# model_construct skips the validator that builds providers from env keys.
_PROVIDERS = settings_from_env(
    {
        "DEEPSEEK_API_KEY": "deepseek-key",
        "GROQ_API_KEY": "groq-key",
        "OPENROUTER_API_KEY": "open-router-key",
    }
).providers


def _settings(
    *,
    desktop: bool,
    model: str = "deepseek/deepseek-chat",
    model_sonnet: str | None = None,
    model_opus: str | None = None,
    model_haiku: str | None = None,
    model_fable: str | None = None,
    model_compact: str | None = None,
    fcc_1m_models: str | None = None,
    port: int = 8082,
    claude_desktop_port: int = 8083,
) -> Settings:
    return Settings.model_construct(
        model=model,
        model_fable=model_fable,
        model_opus=model_opus,
        model_sonnet=model_sonnet,
        model_haiku=model_haiku,
        model_compact=model_compact,
        model_fallbacks=None,
        fcc_1m_models=fcc_1m_models,
        enable_claude_desktop_3p=desktop,
        claude_desktop_port=claude_desktop_port,
        port=port,
        proxy_auth_enabled=False,
        proxy_auth_token="freecc",
        providers=_PROVIDERS,
    )


@pytest.mark.parametrize("provider_id", sorted(_PROVIDER_IDS))
def test_every_catalog_provider_round_trips(provider_id: str) -> None:
    # The munged desktop ids must decode cleanly for every catalog provider
    # and pass Desktop's discovery name filter — the fork's desktop view
    # serves exactly these ids on the dedicated port.
    ref = f"{provider_id}/some-model"
    model_id = desktop_model_id(ref)
    assert _desktop_name_filter_passes(model_id)
    decoded = decode_gateway_model_id(model_id)
    assert decoded is not None
    assert decoded.provider_id == provider_id
    assert decoded.provider_model == "some-model"
    assert not decoded.force_reasoning_off
    no_thinking_id = desktop_model_id(ref, no_thinking=True)
    assert _desktop_name_filter_passes(no_thinking_id)
    no_thinking = decode_gateway_model_id(no_thinking_id)
    assert no_thinking is not None
    assert no_thinking.provider_id == provider_id
    assert no_thinking.provider_model == "some-model"
    assert no_thinking.force_reasoning_off


@pytest.mark.parametrize(
    "model_name",
    [
        "claude-sonnet-4-20250514",
        "claude-3-haiku-20240307",
        "claude-3-5-sonnet-20241022",
        "claude-fable-5",
        "claude-haiku-4-5-20251001",
        "claude-not-a-provider-model",
        "claude-deepseek-",
        "deepseek-v4-flash",
    ],
)
def test_non_desktop_ids_are_not_decoded(model_name: str) -> None:
    # Plain claude-* aliases and bare model names carry no provider segment
    # in the desktop/gateway id schemes, so the decoder passes them through
    # as None and they route through the alias/shortcut machinery instead.
    assert decode_gateway_model_id(model_name) is None


def _request_from_port(port: int | None, user_agent: str | None = None) -> Request:
    headers = [] if user_agent is None else [(b"user-agent", user_agent.encode())]
    scope: dict[str, object] = {
        "type": "http",
        "method": "GET",
        "path": "/v1/models",
        "headers": headers,
    }
    if port is not None:
        scope["server"] = ("127.0.0.1", port)
    return Request(scope)


@pytest.mark.parametrize(
    ("port", "expected"),
    [
        (8083, True),
        (8082, False),
        (443, False),
    ],
)
def test_is_claude_desktop_request_matches_listener_port(
    port: int, expected: bool
) -> None:
    settings = _settings(desktop=True)

    assert is_claude_desktop_request(_request_from_port(port), settings) is expected


def test_is_claude_desktop_request_requires_feature_enabled() -> None:
    assert (
        is_claude_desktop_request(_request_from_port(8083), _settings(desktop=False))
        is False
    )


def test_is_claude_desktop_request_handles_missing_server_scope() -> None:
    settings = _settings(desktop=True)

    assert is_claude_desktop_request(_request_from_port(None), settings) is False


def test_is_claude_desktop_request_honors_custom_desktop_port() -> None:
    settings = _settings(desktop=True, claude_desktop_port=9099)

    assert is_claude_desktop_request(_request_from_port(9099), settings) is True


@pytest.mark.parametrize("user_agent", _DESKTOP_USER_AGENTS)
@pytest.mark.parametrize("desktop", [True, False])
def test_is_claude_desktop_request_matches_desktop_user_agent_on_main_port(
    user_agent: str, desktop: bool
) -> None:
    request = _request_from_port(8082, user_agent)

    assert is_claude_desktop_request(request, _settings(desktop=desktop)) is True


@pytest.mark.parametrize("user_agent", _OTHER_USER_AGENTS)
def test_is_claude_desktop_request_ignores_other_user_agents(user_agent: str) -> None:
    request = _request_from_port(8082, user_agent)

    assert is_claude_desktop_request(request, _settings(desktop=True)) is False


@pytest.mark.parametrize(
    ("desktop", "expected"),
    [
        (False, None),
        (True, 8083),
    ],
)
def test_desktop_listener_plan(desktop: bool, expected: int | None) -> None:
    assert desktop_listener_port(_settings(desktop=desktop)) is expected


def test_desktop_listener_refused_when_ports_collide() -> None:
    # model_construct bypasses validators; the plan must still refuse a clash.
    settings = _settings(desktop=True, port=8083, claude_desktop_port=8083)

    assert desktop_listener_port(settings) is None


def test_settings_reject_same_port_when_desktop_enabled() -> None:
    with pytest.raises(ValidationError, match="CLAUDE_DESKTOP_PORT"):
        _ = Settings(
            port=8083,
            claude_desktop_port=8083,
            enable_claude_desktop_3p=True,
        )

    settings = Settings(
        port=8083,
        claude_desktop_port=8083,
        enable_claude_desktop_3p=False,
    )
    assert settings.claude_desktop_port == 8083


def _get_model_entries(
    settings: Settings,
    cache: dict[str, list[str]],
    base_url: str = _MAIN_BASE_URL,
    *,
    user_agent: str = "testclient",
    view: str | None = None,
) -> list[JsonObject]:
    app = create_test_app(settings)
    for provider_id, model_ids in cache.items():
        provider_manager_for_app(app).cache_model_infos(
            provider_id,
            {ProviderModelInfo(model_id) for model_id in model_ids},
        )
    response = TestClient(app, base_url=base_url).get(
        "/v1/models",
        params={} if view is None else {"view": view},
        headers={"User-Agent": user_agent},
    )
    assert response.status_code == 200
    return object_array(response_object(response)["data"])


def _get_model_ids(
    settings: Settings,
    cache: dict[str, list[str]],
    base_url: str = _MAIN_BASE_URL,
    *,
    user_agent: str = "testclient",
    view: str | None = None,
) -> list[str]:
    entries = _get_model_entries(
        settings, cache, base_url, user_agent=user_agent, view=view
    )
    return [str(entry["id"]) for entry in entries]


# Claude Desktop 3P discovery keeps a /v1/models entry only when its id
# passes a "recognizably Claude" name check: the lowercase id must contain no
# third-party vendor token (blacklist wins even when the id starts with
# "claude-"), and it must contain a family/vendor name. The gateway id codec
# makes every advertised desktop id pass on its name alone.
# The constants below replicate the filter shipped in Claude Desktop 1.46388.
_DESKTOP_FAMILY_TIERS = ("sonnet", "opus", "haiku", "fable", "mythos")
_DESKTOP_VENDOR_BLACKLIST = re.compile(
    r"ark-code|astron|command-r|deepseek|doubao|gemini|gemma|glm|gpt|grok|hermes|hy3|kimi|lfm"
    r"|\bling\b|llama|longcat|mimo|minimax|mistral|mixtral|moonshot|nemotron|openai|phi-|qianfan"
    r"|qwen|tc-code|\bunic\b|yi-|stepfun|step-3|seed-|bytedance|hunyuan|granite|amazon\.nova"
    r"|nova-|devstral|ministral|ernie|codex|arcee|trinity|abab|phi\d|\bk2\.|\bm2\.|jamba|arctic"
    r"|solar|mercury|zamba|kat-coder|\bds-|dpsk"
)


def _desktop_name_filter_passes(model_id: str) -> bool:
    lowered = model_id.lower()
    if _DESKTOP_VENDOR_BLACKLIST.search(lowered) is not None:
        return False
    return any(
        token in lowered for token in ("claude", *_DESKTOP_FAMILY_TIERS, "anthropic")
    )


def test_desktop_catalog_entries_all_survive_desktop_discovery_filter() -> None:
    entries = _get_model_entries(
        _settings(desktop=True),
        {"open_router": ["deepseek/deepseek-v4-pro", "qwen/qwen3.8-flash"]},
        base_url=_DESKTOP_BASE_URL,
    )

    assert len(entries) > 0
    rejected = [
        str(entry["id"])
        for entry in entries
        if not _desktop_name_filter_passes(str(entry["id"]))
    ]
    assert rejected == []


def test_desktop_ids_encode_blacklisted_vendor_names() -> None:
    # Desktop's blacklist wins over the claude-substring pass, so raw
    # vendor-carrying ids would be filtered out — the desktop view must
    # serve the munged ids instead, which pass on the name alone.
    assert not _desktop_name_filter_passes("claude-deepseek-deepseek-chat")
    assert not _desktop_name_filter_passes(
        "claude-3-freecc-no-thinking/open_router/qwen/qwen3.8-flash"
    )
    assert _desktop_name_filter_passes(desktop_model_id("deepseek/deepseek-chat"))
    assert _desktop_name_filter_passes(
        desktop_model_id("open_router/qwen/qwen3.8-flash", no_thinking=True)
    )

    entries = _get_model_entries(
        _settings(desktop=True),
        {"open_router": ["qwen/qwen3.8-flash"]},
        base_url=_DESKTOP_BASE_URL,
    )
    by_id = {str(entry["id"]): entry for entry in entries}
    assert all("anthropic_family_tier" not in entry for entry in entries)
    for model_id in (
        desktop_model_id("deepseek/deepseek-chat"),
        desktop_model_id("open_router/qwen/qwen3.8-flash"),
        desktop_model_id("deepseek/deepseek-chat", no_thinking=True),
        desktop_model_id("open_router/qwen/qwen3.8-flash", no_thinking=True),
    ):
        assert model_id in by_id, model_id
    for raw_id in (
        "anthropic/deepseek/deepseek-chat",
        "anthropic/open_router/qwen/qwen3.8-flash",
        "claude-3-freecc-no-thinking/deepseek/deepseek-chat",
        "claude-3-freecc-no-thinking/open_router/qwen/qwen3.8-flash",
    ):
        assert raw_id not in by_id, raw_id


# Real refs whose readable munging still trips Desktop's check: a vendor
# token that starts mid-word, or ``k2.``/``m2.`` before a separator.
_SPELLED_OUT_REFS = (
    "opencode_zen/minimax-m2.5",
    "opencode_go/kimi-k2.5",
    "open_router/meta-llama/llama-4-maverick",
    "open_router/openai/chatgpt-4o-latest",
    "open_router/nousresearch/deephermes-3-mistral-24b-preview",
    "nvidia_nim/nvidia/nvidia-nemotron-nano-9b-v2",
    "nvidia_nim/deepseek-ai/deepseek-r1-distill-qwen-32b",
    "nvidia_nim/meta/codellama-70b",
)


@pytest.mark.parametrize("ref", _SPELLED_OUT_REFS)
@pytest.mark.parametrize("no_thinking", [False, True])
def test_desktop_ids_spell_out_refs_munging_leaves_blocked(
    ref: str, no_thinking: bool
) -> None:
    model_id = desktop_model_id(ref, no_thinking=no_thinking)

    assert not _desktop_name_filter_passes(f"claude-fcc/{munge_desktop_ref(ref)}")
    assert _desktop_name_filter_passes(model_id)
    assert model_id.split("/", 1)[1] == "".join(f"-{char}" for char in ref)
    decoded = decode_gateway_model_id(model_id)
    assert decoded is not None
    assert f"{decoded.provider_id}/{decoded.provider_model}" == ref
    assert decoded.force_reasoning_off is no_thinking
    synthesized_1m = decode_gateway_model_id(f"{model_id}[1m]")
    assert synthesized_1m == decoded


def test_desktop_ids_keep_readable_munging_desktop_already_keeps() -> None:
    assert (
        desktop_model_id("deepseek/deepseek-chat")
        == "claude-fcc/d-iepseek/d-iepseek-chat"
    )
    assert (
        desktop_model_id("opencode_go/minimax-m2", no_thinking=True)
        == "claude-3-fcc/o-pincode_g-u/m-onimax-m2"
    )


@pytest.mark.parametrize("desktop", [True, False])
@pytest.mark.parametrize("user_agent", _DESKTOP_USER_AGENTS)
def test_main_port_gives_claude_desktop_the_desktop_view(
    desktop: bool, user_agent: str
) -> None:
    cache = {"open_router": ["qwen/qwen3.8-flash", "meta-llama/llama-4-maverick"]}
    listener = _get_model_entries(
        _settings(desktop=True), cache, base_url=_DESKTOP_BASE_URL
    )

    entries = _get_model_entries(
        _settings(desktop=desktop), cache, user_agent=user_agent
    )

    assert entries == listener
    assert all(_desktop_name_filter_passes(str(entry["id"])) for entry in entries)
    assert desktop_model_id("open_router/meta-llama/llama-4-maverick") in {
        str(entry["id"]) for entry in entries
    }


def test_explicit_view_wins_over_claude_desktop_user_agent() -> None:
    ids = _get_model_ids(
        _settings(desktop=True),
        {"open_router": ["qwen/qwen3.8-flash"]},
        user_agent=_DESKTOP_USER_AGENTS[0],
        view="claude",
    )

    assert "anthropic/open_router/qwen/qwen3.8-flash" in ids
    assert desktop_model_id("open_router/qwen/qwen3.8-flash") not in ids


@pytest.mark.parametrize("user_agent", _OTHER_USER_AGENTS)
def test_main_port_keeps_raw_ids_for_other_clients(user_agent: str) -> None:
    ids = _get_model_ids(
        _settings(desktop=True),
        {"open_router": ["qwen/qwen3.8-flash"]},
        user_agent=user_agent,
    )

    assert "anthropic/open_router/qwen/qwen3.8-flash" in ids
    assert desktop_model_id("open_router/qwen/qwen3.8-flash") not in ids


def test_main_port_catalog_keeps_raw_ids_without_tier_field() -> None:
    entries = _get_model_entries(
        _settings(desktop=True),
        {"open_router": ["qwen/qwen3.8-flash"]},
    )

    assert len(entries) > 0
    assert all("anthropic_family_tier" not in entry for entry in entries)
    ids = {str(entry["id"]) for entry in entries}
    assert "anthropic/deepseek/deepseek-chat" in ids
    assert "anthropic/open_router/qwen/qwen3.8-flash" in ids
    # The encoded desktop ids stay exclusive to the desktop view.
    assert desktop_model_id("deepseek/deepseek-chat") not in ids
    assert desktop_model_id("open_router/qwen/qwen3.8-flash") not in ids


def test_disabled_desktop_port_catalog_keeps_main_port_form() -> None:
    entries = _get_model_entries(
        _settings(desktop=False),
        {"open_router": ["qwen/qwen3.8-flash"]},
        base_url=_DESKTOP_BASE_URL,
    )

    assert len(entries) > 0
    assert all("anthropic_family_tier" not in entry for entry in entries)
    ids = {str(entry["id"]) for entry in entries}
    assert "anthropic/open_router/qwen/qwen3.8-flash" in ids
    assert desktop_model_id("open_router/qwen/qwen3.8-flash") not in ids


def test_desktop_listener_advertises_claude_prefixed_ids() -> None:
    ids = _get_model_ids(
        _settings(desktop=True),
        {"open_router": ["meta/llama-3.3"]},
        base_url=_DESKTOP_BASE_URL,
    )

    assert desktop_model_id("deepseek/deepseek-chat") in ids
    assert desktop_model_id("open_router/meta/llama-3.3") in ids
    assert desktop_model_id("open_router/meta/llama-3.3[1m]") not in ids
    assert not any(model_id.startswith("anthropic/") for model_id in ids)
    # The no-thinking variant shares the desktop prefix scheme.
    assert desktop_model_id("deepseek/deepseek-chat", no_thinking=True) in ids
    # Genuine Claude aliases are untouched.
    assert "claude-sonnet-5-5" in ids


def test_desktop_listener_annotates_1m_base_entries() -> None:
    # Desktop synthesizes the `[1m]` picker row itself from an annotated
    # base entry (gateway contract): the desktop view carries no separate
    # munged-`[1m]` id (a suffix folded into the munged id never pairs),
    # and the base entry advertises `supports_1m` (+ `max_input_tokens`
    # when the provider catalog reports a context window).
    app = create_test_app(
        _settings(desktop=True, fcc_1m_models="deepseek/deepseek-chat")
    )
    provider_manager_for_app(app).cache_model_infos(
        "deepseek",
        {
            ProviderModelInfo("deepseek-chat", context_window_tokens=1_000_000),
            ProviderModelInfo("other-model"),
        },
    )
    response = TestClient(app, base_url=_DESKTOP_BASE_URL).get("/v1/models")
    entries = {
        str(entry["id"]): entry
        for entry in object_array(response_object(response)["data"])
    }

    assert desktop_model_id("deepseek/deepseek-chat[1m]") not in entries
    base = entries[desktop_model_id("deepseek/deepseek-chat")]
    assert base["supports_1m"] is True
    assert base["max_input_tokens"] == 1_000_000
    other = entries[desktop_model_id("deepseek/other-model")]
    assert "supports_1m" not in other
    assert "max_input_tokens" not in other


def _desktop_offers_1m_row(entry: JsonObject) -> bool:
    """Desktop's own rule: a `supports_1m` boolean wins, else 1M+ input."""
    supports_1m = entry.get("supports_1m")
    if isinstance(supports_1m, bool):
        return supports_1m
    max_input_tokens = entry.get("max_input_tokens")
    return isinstance(max_input_tokens, int) and max_input_tokens >= 1_000_000


@pytest.mark.parametrize("base_url", [_DESKTOP_BASE_URL, _MAIN_BASE_URL])
def test_desktop_view_reports_provider_context_so_1m_models_get_1m_rows(
    base_url: str,
) -> None:
    app = create_test_app(_settings(desktop=True, fcc_1m_models="deepseek/forced-1m"))
    provider_manager_for_app(app).cache_model_infos(
        "deepseek",
        {
            ProviderModelInfo("deepseek-chat", context_window_tokens=1_048_576),
            ProviderModelInfo("mid-context", context_window_tokens=400_000),
            ProviderModelInfo("forced-1m", context_window_tokens=200_000),
            ProviderModelInfo("unknown-context"),
        },
    )
    response = TestClient(app, base_url=base_url).get(
        "/v1/models", headers={"User-Agent": _DESKTOP_USER_AGENTS[0]}
    )
    entries = {
        str(entry["id"]): entry
        for entry in object_array(response_object(response)["data"])
    }

    for no_thinking in (False, True):
        one_m = entries[
            desktop_model_id("deepseek/deepseek-chat", no_thinking=no_thinking)
        ]
        assert "supports_1m" not in one_m
        assert one_m["max_input_tokens"] == 1_048_576
        assert _desktop_offers_1m_row(one_m)

        mid = entries[desktop_model_id("deepseek/mid-context", no_thinking=no_thinking)]
        assert mid["max_input_tokens"] == 400_000
        assert not _desktop_offers_1m_row(mid)

        forced = entries[
            desktop_model_id("deepseek/forced-1m", no_thinking=no_thinking)
        ]
        assert forced["supports_1m"] is True
        assert _desktop_offers_1m_row(forced)

        unknown = entries[
            desktop_model_id("deepseek/unknown-context", no_thinking=no_thinking)
        ]
        assert "max_input_tokens" not in unknown
        assert not _desktop_offers_1m_row(unknown)


def test_main_port_reports_no_desktop_context_fields_to_claude_code() -> None:
    app = create_test_app(_settings(desktop=True))
    provider_manager_for_app(app).cache_model_infos(
        "deepseek",
        {ProviderModelInfo("deepseek-chat", context_window_tokens=1_048_576)},
    )
    response = TestClient(app, base_url=_MAIN_BASE_URL).get("/v1/models")
    entries = object_array(response_object(response)["data"])

    assert len(entries) > 0
    assert all("max_input_tokens" not in entry for entry in entries)
    assert all("supports_1m" not in entry for entry in entries)


def test_desktop_listener_emits_no_standalone_munged_1m_ids() -> None:
    ids = _get_model_ids(
        _settings(desktop=True, fcc_1m_models="deepseek/deepseek-chat"),
        {},
        base_url=_DESKTOP_BASE_URL,
    )

    assert desktop_model_id("deepseek/deepseek-chat") in ids
    assert not any(model_id.endswith("[1m]") for model_id in ids)


def test_main_port_keeps_literal_1m_variants() -> None:
    # Claude Code's own discovery contract reads the literal `[1m]`
    # suffix on the main port, unchanged by the desktop annotation.
    ids = _get_model_ids(
        _settings(desktop=True, fcc_1m_models="deepseek/deepseek-chat"),
        {},
    )

    assert "anthropic/deepseek/deepseek-chat[1m]" in ids


def test_main_port_stays_normal_while_desktop_enabled() -> None:
    ids = _get_model_ids(
        _settings(desktop=True),
        {"open_router": ["meta/llama-3.3"]},
    )

    assert "anthropic/deepseek/deepseek-chat" in ids
    assert "anthropic/open_router/meta/llama-3.3" in ids
    assert "claude-deepseek-deepseek-chat" not in ids
    assert desktop_model_id("deepseek/deepseek-chat") not in ids


def test_desktop_port_normal_when_feature_disabled() -> None:
    ids = _get_model_ids(_settings(desktop=False), {}, base_url=_DESKTOP_BASE_URL)

    assert "anthropic/deepseek/deepseek-chat" in ids
    assert "claude-deepseek-deepseek-chat" not in ids


def test_router_routes_desktop_munged_id() -> None:
    router = ModelRouter(_settings(desktop=False, model="groq/llama-3.3-70b"))

    model_id = desktop_model_id("deepseek/deepseek-v4-flash")
    resolved = router.resolve(model_id)

    assert resolved.original_model == model_id
    assert resolved.primary.provider_id == "deepseek"
    assert resolved.primary.provider_model == "deepseek-v4-flash"
    assert resolved.primary.provider_model_ref == "deepseek/deepseek-v4-flash"


def test_router_strips_1m_suffix_from_desktop_id() -> None:
    router = ModelRouter(_settings(desktop=True))

    resolved = router.resolve(desktop_model_id("deepseek/deepseek-v4-flash[1m]"))

    assert resolved.primary.provider_model == "deepseek-v4-flash"


@pytest.mark.parametrize("no_thinking", [False, True])
def test_router_routes_desktop_synthesized_1m_id(no_thinking: bool) -> None:
    # Desktop appends a literal `[1m]` to the discovered base munged id
    # when it synthesizes the 1M picker row; decode must tolerate the
    # suffix so the router still reaches the bare upstream model.
    router = ModelRouter(_settings(desktop=True))

    synthesized = desktop_model_id(
        "deepseek/deepseek-v4-flash", no_thinking=no_thinking
    )
    resolved = router.resolve(f"{synthesized}[1m]")

    assert resolved.original_model == f"{synthesized}[1m]"
    assert resolved.primary.provider_id == "deepseek"
    assert resolved.primary.provider_model == "deepseek-v4-flash"
    assert (resolved.reasoning_preference is ReasoningPreference.OFF) is no_thinking


def test_router_strips_1m_suffix_from_plain_ref() -> None:
    router = ModelRouter(_settings(desktop=True))

    resolved = router.resolve("deepseek/deepseek-v4-flash[1m]")

    assert resolved.primary.provider_id == "deepseek"
    assert resolved.primary.provider_model == "deepseek-v4-flash"


def test_router_routes_no_thinking_desktop_id() -> None:
    router = ModelRouter(_settings(desktop=True))

    resolved = router.resolve(
        desktop_model_id("open_router/qwen/qwen3.8-flash", no_thinking=True)
    )

    assert resolved.primary.provider_id == "open_router"
    assert resolved.primary.provider_model == "qwen/qwen3.8-flash"
    assert resolved.reasoning_preference is ReasoningPreference.OFF


def test_router_keeps_existing_id_forms_working_alongside_desktop_ids() -> None:
    router = ModelRouter(_settings(desktop=True, model_sonnet="deepseek/deepseek-chat"))

    gateway = router.resolve("anthropic/deepseek/deepseek-v4-flash")
    no_thinking = router.resolve(
        "claude-3-freecc-no-thinking/deepseek/deepseek-v4-flash"
    )
    desktop = router.resolve(desktop_model_id("deepseek/deepseek-v4-flash"))
    sonnet = router.resolve("claude-sonnet-4-20250514")

    assert gateway.primary.provider_model == "deepseek-v4-flash"
    assert no_thinking.primary.provider_model == "deepseek-v4-flash"
    assert desktop.primary.provider_id == "deepseek"
    assert desktop.primary.provider_model == "deepseek-v4-flash"
    assert sonnet.primary.provider_model == "deepseek-chat"


def test_desktop_admin_fields_require_restart() -> None:
    # The desktop listener exists only from a supervisor generation start,
    # so Admin Apply must trigger the automatic restart for both fields;
    # without restart_required the toggle would silently do nothing until a
    # manual process restart.
    assert FIELD_BY_KEY["ENABLE_CLAUDE_DESKTOP_3P"].restart_required is True
    assert FIELD_BY_KEY["CLAUDE_DESKTOP_PORT"].restart_required is True


def test_desktop_fields_live_in_runtime_section() -> None:
    # The 3P toggle + port belong with the server-process settings (next to
    # PORT), not with model routing: they control a second listener, not
    # which model a route resolves to.
    assert FIELD_BY_KEY["ENABLE_CLAUDE_DESKTOP_3P"].section_id == "runtime"
    assert FIELD_BY_KEY["CLAUDE_DESKTOP_PORT"].section_id == "runtime"
