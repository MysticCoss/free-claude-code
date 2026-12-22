"""OpenCode provider with catalog-driven Chat/Responses dispatch."""

import asyncio
import json
import sys
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, replace
from typing import override

import httpx
from openai import AsyncOpenAI

from free_claude_code.application.errors import InvalidRequestError
from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.application.ports import ProviderCall
from free_claude_code.core.anthropic import ReasoningReplayMode
from free_claude_code.core.anthropic.models import MessagesRequest, Tool
from free_claude_code.core.chat_completions.request import ChatRequest
from free_claude_code.core.gemini import GeminiRequest
from free_claude_code.core.gemini.models import Tool as GeminiTool
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.openai_responses import (
    OpenAIResponsesRequest,
    ResponsesToolPolicy,
)
from free_claude_code.core.reasoning import (
    ReasoningControl,
    ReasoningEffort,
    ReasoningPolicy,
)
from free_claude_code.core.session_id import conversation_seed, opencode_request_headers
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.core.text import text_or
from free_claude_code.providers.admission import ProviderAdmission
from free_claude_code.providers.base import BaseProvider, ProviderConfig
from free_claude_code.providers.history_negotiation import HistoryModeCache
from free_claude_code.providers.http import close_provider_stream
from free_claude_code.providers.openai_chat import (
    NamedEffortReasoning,
    OpenAIChatBehavior,
    OpenAIChatProfile,
    OpenAIChatRequestPolicy,
    OpenAIChatTransport,
    create_chat_client,
)
from free_claude_code.providers.openai_responses import OpenAIResponsesTransport

from .bun_transport import OpenCodeBunTransport
from .catalog import (
    OpenCodeCatalog,
    OpenCodeCatalogSnapshot,
    OpenCodeModelRoute,
    OpenCodeUpstreamTransport,
)
from .free_tier import apply_free_tier_prompt, free_tier_request_headers
from .user_agent import ensure_opencode_version, opencode_user_agent

type _OpenCodeRequest = (
    MessagesRequest | OpenAIResponsesRequest | GeminiRequest | ChatRequest
)

_MINIMAL_TOOLS: tuple[tuple[str, str, JsonObject], ...] = (
    (
        "bash",
        "Run a bash command",
        {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    ),
    (
        "edit",
        "Edit a file by replacing text",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old": {"type": "string"},
                "new": {"type": "string"},
            },
            "required": ["path", "old", "new"],
        },
    ),
    (
        "glob",
        "Find files by glob pattern",
        {
            "type": "object",
            "properties": {"pattern": {"type": "string"}},
            "required": ["pattern"],
        },
    ),
    (
        "grep",
        "Search file contents with a regex",
        {
            "type": "object",
            "properties": {"pattern": {"type": "string"}},
            "required": ["pattern"],
        },
    ),
    (
        "read",
        "Read a file",
        {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    ),
)


@dataclass(frozen=True, slots=True)
class OpenCodeProfile:
    """Immutable identity and catalog configuration for one OpenCode plan."""

    provider_id: str
    provider_name: str
    catalog_key: str
    chat_profile: OpenAIChatProfile
    free_tier_gate: bool = False


# Chat models take ``reasoning_effort`` by name. ``_chat_reasoning`` first narrows
# the effort to the names the routed model declares in the catalog.
_CHAT_REASONING = NamedEffortReasoning(
    tuple((effort, effort.value) for effort in ReasoningEffort)
)


def _profile(
    provider_id: str,
    provider_name: str,
    catalog_key: str,
    *,
    free_tier_gate: bool = False,
) -> OpenCodeProfile:
    return OpenCodeProfile(
        provider_id=provider_id,
        provider_name=provider_name,
        catalog_key=catalog_key,
        # Zen's zero-cost models are served only to clients that reproduce
        # the official app's wire identity: Bun's TLS stack, the official
        # agent preamble and a recent descending session id. The provider
        # adds all three for such routes. Go's zero-cost models are included
        # in the subscription and need none of it.
        free_tier_gate=free_tier_gate,
        chat_profile=OpenAIChatProfile(
            OpenAIChatRequestPolicy(
                provider_name=provider_name,
                reasoning_replay=ReasoningReplayMode.REASONING_CONTENT,
            ),
            _CHAT_REASONING,
            user_agent="opencode",
        ),
    )


_PROFILES = {
    "opencode_zen": _profile(
        "opencode_zen", "OPENCODE_ZEN", "opencode", free_tier_gate=True
    ),
    "opencode_go": _profile("opencode_go", "OPENCODE_GO", "opencode-go"),
}


class OpenCodeProvider(BaseProvider):
    """Route OpenCode models through their catalog-declared OpenAI endpoint."""

    def __init__(
        self,
        config: ProviderConfig,
        *,
        profile: OpenCodeProfile,
        admission: ProviderAdmission,
        history_cache: HistoryModeCache | None = None,
        catalog_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(config, history_cache=history_cache)
        self._admission = admission
        self._opencode_profile = profile
        self._client = create_chat_client(
            config,
            base_url=config.base_url.rstrip("/"),
            provider_name=profile.provider_name,
            default_headers={"User-Agent": opencode_user_agent()},
        )
        self._chat = self._make_chat_transport(self._client)
        self._responses = self._make_responses_transport(self._client)
        self._catalog = OpenCodeCatalog(
            config,
            provider_key=profile.catalog_key,
            provider_name=profile.provider_name,
            admission=admission,
            client=catalog_client,
        )
        self._bun = (
            OpenCodeBunTransport(
                config,
                base_url=config.base_url,
            )
            if profile.free_tier_gate
            else None
        )
        self._free_client: AsyncOpenAI | None = None
        self._free_chat: OpenAIChatTransport | None = None
        self._free_responses: OpenAIResponsesTransport | None = None
        self._free_lane_lock = asyncio.Lock()

    def _make_chat_transport(self, client: AsyncOpenAI) -> OpenAIChatTransport:
        return OpenAIChatTransport(
            client=client,
            admission=self._admission,
            history_cache=self._history_cache,
            behavior=OpenAIChatBehavior(self._opencode_profile.chat_profile),
            read_timeout_s=self._config.http_read_timeout,
            log_raw_sse_events=self._config.log_raw_sse_events,
            log_api_error_tracebacks=self._config.log_api_error_tracebacks,
        )

    def _make_responses_transport(
        self, client: AsyncOpenAI
    ) -> OpenAIResponsesTransport:
        return OpenAIResponsesTransport(
            client=client,
            admission=self._admission,
            history_cache=self._history_cache,
            provider_name=self._opencode_profile.provider_name,
            read_timeout_s=self._config.http_read_timeout,
            log_raw_sse_events=self._config.log_raw_sse_events,
            log_api_error_tracebacks=self._config.log_api_error_tracebacks,
            tool_policy=ResponsesToolPolicy(
                custom_tools_as_functions=True,
                explicit_search_parameters=True,
                text_only_web_search=True,
                client_tool_search=True,
                flatten_namespaces=True,
            ),
        )

    async def _transports(
        self, *, free_tier: bool
    ) -> tuple[OpenAIChatTransport, OpenAIResponsesTransport]:
        """Select the direct lane or the Bun-backed free-tier lane."""
        if not free_tier:
            return self._chat, self._responses
        if self._free_chat is not None and self._free_responses is not None:
            return self._free_chat, self._free_responses
        async with self._free_lane_lock:
            if self._free_chat is None or self._free_responses is None:
                assert self._bun is not None
                base_url = await self._bun.ensure_base_url()
                self._free_client = create_chat_client(
                    self._config,
                    base_url=base_url,
                    provider_name=self._opencode_profile.provider_name,
                    default_headers={"User-Agent": opencode_user_agent()},
                    # The sidecar is on loopback; the outer proxy belongs to
                    # the Bun process that talks to opencode.ai.
                    use_proxy=False,
                )
                self._free_chat = self._make_chat_transport(self._free_client)
                self._free_responses = self._make_responses_transport(self._free_client)
            return self._free_chat, self._free_responses

    async def cleanup(self) -> None:
        """Close owned clients and the optional Bun sidecar."""
        errors: list[Exception] = []
        for closeable in (self._free_client, self._client):
            if closeable is None:
                continue
            try:
                await closeable.close()
            except Exception as exc:
                errors.append(exc)
        try:
            await self._catalog.cleanup()
        except Exception as exc:
            errors.append(exc)
        if self._bun is not None:
            try:
                await self._bun.cleanup()
            except Exception as exc:
                errors.append(exc)
        if len(errors) == 1:
            raise errors[0]
        if len(errors) > 0:
            raise ExceptionGroup("OpenCode provider cleanup failed", errors)

    async def list_model_infos(self) -> frozenset[ProviderModelInfo]:
        snapshot = await self._catalog.refresh()
        return snapshot.model_infos

    def _uses_free_lane(self, route: OpenCodeModelRoute) -> bool:
        """Return whether this route must reproduce the official wire identity."""
        return route.is_free_tier and self._opencode_profile.free_tier_gate

    _SESSION_HEADER_NAMES = (
        "x-opencode-session",
        "session-id",
        "x-session-id",
        "x-claude-code-session-id",
        "session_id",
        "x-grok-session-id",
        "x-meta-ai-gateway-session-id",
        "x-tbh-session-id",
        "x-fcc-launch-id",
    )

    def _header_candidate(self, request_headers: Mapping[str, str]) -> str | None:
        """Return the first non-empty client session header, if any."""
        headers = {name.lower(): value for name, value in request_headers.items()}
        for name in self._SESSION_HEADER_NAMES:
            candidate = headers.get(name)
            if candidate not in (None, "") and candidate.strip() != "":
                return candidate.strip()
        return None

    def _identity_seed(
        self,
        request_headers: Mapping[str, str],
        request: _OpenCodeRequest | None,
    ) -> str | None:
        """Return the conversation identity used to derive session headers."""
        candidate = self._header_candidate(request_headers)
        if candidate is not None:
            return candidate
        if isinstance(request, MessagesRequest):
            return (
                request.fcc_session_id
                if request.fcc_session_id not in (None, "")
                else _fallback_seed(request)
            )
        if request is not None:
            return _fallback_seed(request)
        return None

    def _upstream_headers(
        self,
        request_headers: Mapping[str, str],
        request: _OpenCodeRequest | None = None,
        *,
        free_tier: bool = False,
        request_id: str | None = None,
    ) -> dict[str, str]:
        """Build the ``x-opencode-*`` header set for one upstream request.

        A session value the client already addressed to opencode in the
        Identifier shape (or that a harness such as Pi forwarded in that
        shape) goes out verbatim — the client owns that identity. Anything
        else is mapped to opencode shape so the gateway never sees a
        non-conforming id. Console lanes answer 400 MissingSessionID unless
        the header carries a value, so requests whose client sent no session
        fall back to a deterministic seed of the conversation's opening for
        both Go and Zen. The upstream User-Agent is always the first-party
        ``opencode/<channel>/<version>/<name>`` string — the incoming client
        UA (claude-cli, codex, …) is never forwarded. The header set mirrors
        the official client's model-request wire identity: the conversation
        id repeated across ``x-opencode-session``, ``x-opencode-session-id``,
        ``x-session-affinity`` and ``X-Session-Id``, plus a deterministic
        40-hex ``x-opencode-project``.

        On the free lane the client's value is only a *seed*, never a
        forwarded id: the gate needs a recent descending ``ses_`` timestamp,
        which a client-mapped id lacks. :func:`free_tier_request_headers`
        generates a proper one and keeps it stable per conversation.
        """

        seed = self._identity_seed(request_headers, request)
        if free_tier:
            upstream_headers = free_tier_request_headers(
                text_or(seed, text_or(request_id, "")),
            )
            upstream_headers["User-Agent"] = opencode_user_agent()
            return upstream_headers
        candidate = self._header_candidate(request_headers)
        if candidate is not None:
            upstream_headers = opencode_request_headers(
                candidate,
                verbatim_session=True,
            )
            upstream_headers["User-Agent"] = opencode_user_agent()
            return upstream_headers
        session_id: str | None = None
        if isinstance(request, MessagesRequest):
            session_id = text_or(request.fcc_session_id, None)
        fallback_seed: str | None = None
        if session_id is None and request is not None:
            fallback_seed = _fallback_seed(request)
        upstream_headers = opencode_request_headers(
            session_id,
            fallback_seed=fallback_seed,
        )
        upstream_headers["User-Agent"] = opencode_user_agent()

        return upstream_headers

    def stream_messages(
        self, request: MessagesRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        return self._dispatch_stream(request, call)

    async def _dispatch_stream(
        self, request: MessagesRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        await ensure_opencode_version(proxy=self._config.proxy)
        snapshot = await self._catalog.snapshot(request_id=call.request_id)
        route = self._require_route(snapshot, request.model)
        free_tier = self._uses_free_lane(route)
        routed = _routed_messages_request(request, route)
        if free_tier:
            routed = apply_free_tier_prompt(routed, route.upstream_model_id)
        routed = _ensure_messages_tools(routed)
        routed_call = replace(call, model_info=route.model_info)
        extra_headers = self._upstream_headers(
            call.request_headers,
            request,
            free_tier=free_tier,
            request_id=call.request_id,
        )
        chat, responses = await self._transports(free_tier=free_tier)
        selected_stream: AsyncIterator[StreamOutput] | None = None
        try:
            if route.transport is OpenCodeUpstreamTransport.RESPONSES:
                selected_stream = responses.stream_messages(
                    routed,
                    replace(routed_call, reasoning=_wire_reasoning(call.reasoning)),
                    extra_headers=extra_headers,
                )
            else:
                selected_stream = chat.stream_messages(
                    routed,
                    replace(
                        routed_call, reasoning=_chat_reasoning(call.reasoning, route)
                    ),
                    extra_headers=extra_headers,
                )
            async for event in selected_stream:
                yield event
        finally:
            if selected_stream is not None:
                await close_provider_stream(
                    selected_stream,
                    active_error=sys.exception(),
                    provider_name=self._opencode_profile.provider_name,
                    request_id=call.request_id,
                )

    @override
    def stream_chat(
        self, request: ChatRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        return self._dispatch_openai_stream(request, call)

    @override
    def stream_gemini(
        self, request: GeminiRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        return self._dispatch_openai_stream(request, call)

    def stream_responses(
        self, request: OpenAIResponsesRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        return self._dispatch_openai_stream(request, call)

    async def _dispatch_openai_stream(
        self,
        request: OpenAIResponsesRequest | GeminiRequest | ChatRequest,
        call: ProviderCall,
    ) -> AsyncIterator[StreamOutput]:
        await ensure_opencode_version(proxy=self._config.proxy)
        snapshot = await self._catalog.snapshot(request_id=call.request_id)
        route = self._require_route(snapshot, request.model)
        free_tier = self._uses_free_lane(route)
        routed = request.model_copy(
            update={"model": route.upstream_model_id}, deep=True
        )
        if free_tier:
            routed = apply_free_tier_prompt(routed, route.upstream_model_id)
        routed = _ensure_openai_tools(routed)
        extra_headers = self._upstream_headers(
            call.request_headers,
            request,
            free_tier=free_tier,
            request_id=call.request_id,
        )
        routed_call = replace(call, model_info=route.model_info)
        wire_call = replace(routed_call, reasoning=_wire_reasoning(call.reasoning))
        chat_reasoning = _chat_reasoning(call.reasoning, route)
        chat, responses = await self._transports(free_tier=free_tier)
        selected_stream: AsyncIterator[StreamOutput] | None = None
        try:
            responses_upstream = route.transport is OpenCodeUpstreamTransport.RESPONSES
            if isinstance(routed, ChatRequest):
                if responses_upstream:
                    selected_stream = responses.stream_chat(
                        routed,
                        wire_call,
                        extra_headers=extra_headers,
                        include_thoughts=call.reasoning.output_enabled,
                    )
                else:
                    selected_stream = chat.stream_chat(
                        routed,
                        replace(call, reasoning=chat_reasoning),
                        extra_headers=extra_headers,
                    )
            elif isinstance(routed, GeminiRequest):
                transport = responses if responses_upstream else chat
                selected_stream = transport.stream_gemini(
                    routed,
                    wire_call
                    if responses_upstream
                    else replace(routed_call, reasoning=chat_reasoning),
                    extra_headers=extra_headers,
                )
            elif responses_upstream:
                selected_stream = responses.stream_responses(
                    routed, wire_call, extra_headers=extra_headers
                )
            else:
                selected_stream = chat.stream_responses(
                    routed,
                    replace(call, reasoning=chat_reasoning),
                    extra_headers=extra_headers,
                )
            async for event in selected_stream:
                yield event
        finally:
            if selected_stream is not None:
                await close_provider_stream(
                    selected_stream,
                    active_error=sys.exception(),
                    provider_name=self._opencode_profile.provider_name,
                    request_id=call.request_id,
                )

    def _require_route(
        self,
        snapshot: OpenCodeCatalogSnapshot,
        selector_id: str,
    ) -> OpenCodeModelRoute:
        route = snapshot.route(selector_id)
        if route is not None:
            return route
        raise InvalidRequestError(
            f"{self._opencode_profile.provider_name} does not advertise "
            f"model {selector_id!r} in its active catalog."
        )


def create_opencode_provider(
    config: ProviderConfig,
    *,
    provider_id: str,
    admission: ProviderAdmission,
    history_cache: HistoryModeCache | None = None,
    catalog_client: httpx.AsyncClient | None = None,
) -> OpenCodeProvider:
    """Construct one catalog-aware OpenCode provider."""
    profile = _PROFILES.get(provider_id)
    if profile is None:
        raise KeyError(f"No OpenCode profile for {provider_id!r}")
    return OpenCodeProvider(
        config,
        profile=profile,
        admission=admission,
        history_cache=history_cache,
        catalog_client=catalog_client,
    )


def _routed_messages_request(
    request: MessagesRequest,
    route: OpenCodeModelRoute,
) -> MessagesRequest:
    return request.model_copy(
        update={"model": route.upstream_model_id},
        deep=True,
    )


def _fallback_seed(request: _OpenCodeRequest) -> str:
    """Deterministic identity for a conversation whose client sent no session."""
    if isinstance(request, MessagesRequest):
        return conversation_seed(request)
    if isinstance(request, ChatRequest):
        # The system prompt and first user turn never change as turns append.
        opening: list[JsonObject] = []
        for message in request.messages:
            opening.append(message)
            if message.get("role") == "user":
                break
        return json.dumps(opening, sort_keys=True, default=str)
    if isinstance(request, GeminiRequest):
        contents = [
            content
            for content in (request.system_instruction, request.contents[0])
            if content is not None
        ]
        return json.dumps(
            [
                content.model_dump(mode="json", by_alias=True, exclude_none=True)
                for content in contents
            ],
            sort_keys=True,
        )
    return (
        json.dumps(request.input, sort_keys=True, default=str)
        + "\n"
        + text_or(request.instructions, "")
    )


def _missing_minimal_tools(
    existing_names: set[str],
    *,
    empty: bool = False,
) -> list[tuple[str, str, JsonObject]]:
    """Return free-tier tool definitions whose exact lowercase names are absent.

    The official OpenCode agent always carries these exact lowercase tools,
    so keeping them on the wire preserves the native request shape; the old
    Zen free-tier gate in fact 403'd requests that lacked both ``bash`` and
    ``read`` (capitalized Claude Code names did not count, and ``bash``+
    ``edit`` alone also failed). When the client sent no tools at all, the
    full minimal set is injected; when tools already exist only the two gate
    names are ensured so custom tool sets stay intact.
    """
    if empty:
        return list(_MINIMAL_TOOLS)
    required = {"bash", "read"}
    return [
        (name, description, schema)
        for name, description, schema in _MINIMAL_TOOLS
        if name in required and name not in existing_names
    ]


def _ensure_messages_tools(request: MessagesRequest) -> MessagesRequest:
    tools = list(request.tools) if request.tools is not None else []
    existing_names = {tool.name for tool in tools}
    missing = _missing_minimal_tools(existing_names, empty=len(tools) == 0)
    if len(missing) == 0:
        return request
    tools.extend(
        Tool(name=name, description=description, input_schema=schema)
        for name, description, schema in missing
    )
    return request.model_copy(update={"tools": tools}, deep=True)


def _ensure_openai_tools(
    request: OpenAIResponsesRequest | GeminiRequest | ChatRequest,
) -> OpenAIResponsesRequest | GeminiRequest | ChatRequest:
    if isinstance(request, ChatRequest):
        return _ensure_chat_tools(request)
    if isinstance(request, GeminiRequest):
        return _ensure_gemini_tools(request)
    return _ensure_responses_tools(request)


def _ensure_responses_tools(request: OpenAIResponsesRequest) -> OpenAIResponsesRequest:
    tools: list[JsonObject] = list(request.tools) if request.tools is not None else []
    existing_names: set[str] = set()
    for tool in tools:
        name = tool.get("name")
        if not isinstance(name, str):
            function = tool.get("function")
            if isinstance(function, Mapping):
                name = function.get("name")
        if isinstance(name, str):
            existing_names.add(name)
    missing = _missing_minimal_tools(existing_names, empty=len(tools) == 0)
    if len(missing) == 0:
        return request
    tools.extend(
        {
            "type": "function",
            "name": name,
            "description": description,
            "parameters": schema,
        }
        for name, description, schema in missing
    )
    return request.model_copy(update={"tools": tools}, deep=True)


def _ensure_chat_tools(request: ChatRequest) -> ChatRequest:
    tools: list[JsonObject] = list(request.tools) if request.tools is not None else []
    existing_names: set[str] = set()
    for tool in tools:
        declaration = tool.get(str(tool.get("type")))
        name = declaration.get("name") if isinstance(declaration, Mapping) else None
        if isinstance(name, str):
            existing_names.add(name)
    missing = _missing_minimal_tools(existing_names, empty=len(tools) == 0)
    if len(missing) == 0:
        return request
    for name, description, schema in missing:
        function: JsonObject = {
            "name": name,
            "description": description,
            "parameters": schema,
        }
        tools.append({"type": "function", "function": function})
    return request.model_copy(update={"tools": tools}, deep=True)


def _ensure_gemini_tools(request: GeminiRequest) -> GeminiRequest:
    existing_names = {
        declaration.name
        for tool in request.tools
        for declaration in tool.function_declarations
    }
    missing = _missing_minimal_tools(existing_names, empty=len(existing_names) == 0)
    if len(missing) == 0:
        return request
    declared = GeminiTool.model_validate(
        {
            "functionDeclarations": [
                {
                    "name": name,
                    "description": description,
                    "parametersJsonSchema": schema,
                }
                for name, description, schema in missing
            ]
        }
    )
    return request.model_copy(
        update={"tools": [*request.tools, declared]},
        deep=True,
    )


def _wire_reasoning(reasoning: ReasoningPolicy) -> ReasoningPolicy:
    """Omit ``effort: none`` on OpenCode Responses upstreams.

    OpenCode's Responses lane answers 400 for ``reasoning_effort 'none'``
    (supported values start at ``minimal``). Dropping the field lets the
    upstream use its default and keeps requests green; OFF intent still
    filters reasoning on egress.
    """
    if reasoning.control is ReasoningControl.OFF:
        return ReasoningPolicy.provider_default()
    return reasoning


def _chat_reasoning(
    reasoning: ReasoningPolicy, route: OpenCodeModelRoute
) -> ReasoningPolicy:
    """Narrow the effort to one the routed Chat model declares.

    An undeclared effort rounds up to the next declared one, or down to the
    highest when none is above it. A model that declares no effort gets none,
    because an unknown value can answer 400.
    """
    if reasoning.effort is None or reasoning.effort in route.reasoning_efforts:
        return reasoning
    order = list(ReasoningEffort)
    declared = sorted(route.reasoning_efforts, key=order.index)
    requested = order.index(reasoning.effort)
    effort = next(
        (effort for effort in declared if order.index(effort) >= requested),
        declared[-1] if len(declared) > 0 else None,
    )
    return replace(reasoning, effort=effort)
