"""OpenCode provider with catalog-driven Chat/Responses dispatch."""

import json
import sys
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from typing import override

import httpx

from free_claude_code.application.errors import InvalidRequestError
from free_claude_code.application.model_metadata import ProviderModelInfo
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
    DEFAULT_REASONING_POLICY,
    ReasoningControl,
    ReasoningPolicy,
)
from free_claude_code.core.session_id import conversation_seed, opencode_request_headers
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.core.stream_recovery import ContinuationSeed
from free_claude_code.providers.admission import ProviderAdmissionController
from free_claude_code.providers.base import BaseProvider, ProviderConfig
from free_claude_code.providers.endpoint_types import EndpointContext
from free_claude_code.providers.history_negotiation import HistoryModeCache
from free_claude_code.providers.http import close_provider_stream
from free_claude_code.providers.openai_chat import (
    NO_REASONING,
    OpenAIChatBehavior,
    OpenAIChatProfile,
    OpenAIChatRequestPolicy,
    OpenAIChatTransport,
    create_chat_client,
)
from free_claude_code.providers.openai_responses import OpenAIResponsesTransport

from .catalog import (
    OpenCodeCatalog,
    OpenCodeCatalogSnapshot,
    OpenCodeModelRoute,
    OpenCodeUpstreamTransport,
)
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


def _profile(
    provider_id: str,
    provider_name: str,
    catalog_key: str,
) -> OpenCodeProfile:
    return OpenCodeProfile(
        provider_id=provider_id,
        provider_name=provider_name,
        catalog_key=catalog_key,
        chat_profile=OpenAIChatProfile(
            OpenAIChatRequestPolicy(
                provider_name=provider_name,
                reasoning_replay=ReasoningReplayMode.REASONING_CONTENT,
            ),
            NO_REASONING,
            user_agent="opencode",
        ),
    )


_PROFILES = {
    "opencode_zen": _profile("opencode_zen", "OPENCODE_ZEN", "opencode"),
    "opencode_go": _profile("opencode_go", "OPENCODE_GO", "opencode-go"),
}


class OpenCodeProvider(BaseProvider):
    """Route OpenCode models through their catalog-declared OpenAI endpoint."""

    def __init__(
        self,
        config: ProviderConfig,
        *,
        profile: OpenCodeProfile,
        admission: ProviderAdmissionController,
        history_cache: HistoryModeCache | None = None,
        catalog_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(config, history_cache=history_cache)
        self._client = create_chat_client(
            config,
            base_url=profile.chat_profile.base_url(config.base_url).rstrip("/"),
            provider_name=profile.provider_name,
            default_headers={"User-Agent": opencode_user_agent()},
        )
        self._chat = OpenAIChatTransport(
            client=self._client,
            admission=admission,
            history_cache=self._history_cache,
            behavior=OpenAIChatBehavior(profile.chat_profile),
            read_timeout_s=config.http_read_timeout,
            log_raw_sse_events=config.log_raw_sse_events,
            log_api_error_tracebacks=config.log_api_error_tracebacks,
        )
        self._opencode_profile = profile
        self._catalog = OpenCodeCatalog(
            config,
            provider_key=profile.catalog_key,
            provider_name=profile.provider_name,
            admission=admission,
            client=catalog_client,
        )
        self._responses = OpenAIResponsesTransport(
            client=self._client,
            admission=admission,
            history_cache=self._history_cache,
            provider_name=profile.provider_name,
            read_timeout_s=config.http_read_timeout,
            log_raw_sse_events=config.log_raw_sse_events,
            log_api_error_tracebacks=config.log_api_error_tracebacks,
            tool_policy=ResponsesToolPolicy(
                custom_tools_as_functions=True,
                explicit_search_parameters=True,
                text_only_web_search=True,
                client_tool_search=True,
                flatten_namespaces=True,
            ),
        )

    async def cleanup(self) -> None:
        """Close both owned clients even when one cleanup fails."""
        errors: list[Exception] = []
        try:
            await self._client.close()
        except Exception as exc:
            errors.append(exc)
        try:
            await self._catalog.cleanup()
        except Exception as exc:
            errors.append(exc)
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise ExceptionGroup("OpenCode provider cleanup failed", errors)

    async def list_model_infos(self) -> frozenset[ProviderModelInfo]:
        snapshot = await self._catalog.refresh()
        return snapshot.model_infos

    def _upstream_headers(
        self,
        request_headers: Mapping[str, str],
        request: _OpenCodeRequest | None = None,
        request_id: str | None = None,
    ) -> Mapping[str, str]:
        """Build the x-opencode-* header trio for one upstream request.

        A session value the client already addressed to opencode in the
        Identifier shape (or that a harness such as Pi forwarded in that
        shape) goes out verbatim — the client owns that identity. Anything
        else is mapped to opencode shape so the free-tier gateway never sees
        a non-conforming id. Console Go answers 400 MissingSessionID unless
        the header carries a value, so requests whose client sent no session
        fall back to a deterministic seed of the conversation's opening for
        both Go and Zen — the free-tier gateway answers 403 FreeTierError
        without the header. The upstream User-Agent is always the first-party
        ``opencode/<version>`` string — the incoming client UA (claude-cli,
        codex, …) is never forwarded.
        """

        headers = {name.lower(): value for name, value in request_headers.items()}
        if request_id is None and isinstance(request, MessagesRequest):
            request_id = request.fcc_request_id or None

        for name in (
            "x-opencode-session",
            "session-id",
            "x-session-id",
            "x-claude-code-session-id",
            "session_id",
            "x-grok-session-id",
            "x-meta-ai-gateway-session-id",
            "x-tbh-session-id",
            "x-fcc-launch-id",
        ):
            candidate = headers.get(name)
            if candidate and candidate.strip():
                upstream_headers = opencode_request_headers(
                    candidate,
                    request_id=request_id,
                    verbatim_session=True,
                )
                upstream_headers["User-Agent"] = opencode_user_agent()
                return upstream_headers
        session_id: str | None = None
        if isinstance(request, MessagesRequest):
            session_id = request.fcc_session_id or None
        fallback_seed: str | None = None
        if session_id is None and request is not None:
            fallback_seed = _fallback_seed(request)
        upstream_headers = opencode_request_headers(
            session_id,
            request_id=request_id,
            fallback_seed=fallback_seed,
        )
        upstream_headers["User-Agent"] = opencode_user_agent()

        return upstream_headers

    def stream_messages(
        self,
        request: MessagesRequest,
        input_tokens: int = 0,
        *,
        request_id: str | None = None,
        response_model: str | None = None,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
        endpoint_context: EndpointContext | None = None,
        request_headers: Mapping[str, str] | None = None,
        model_info: ProviderModelInfo | None = None,
        continuation: ContinuationSeed | None = None,
    ) -> AsyncIterator[StreamOutput]:
        return self._dispatch_stream(
            request,
            input_tokens=input_tokens,
            request_id=request_id,
            response_model=response_model or request.model,
            reasoning=reasoning,
            endpoint_context=endpoint_context,
            request_headers=request_headers,
            continuation=continuation,
        )

    async def _dispatch_stream(
        self,
        request: MessagesRequest,
        *,
        input_tokens: int,
        request_id: str | None,
        response_model: str,
        reasoning: ReasoningPolicy,
        endpoint_context: EndpointContext | None = None,
        request_headers: Mapping[str, str] | None = None,
        continuation: ContinuationSeed | None = None,
    ) -> AsyncIterator[StreamOutput]:
        await ensure_opencode_version(proxy=self._config.proxy)
        snapshot = await self._catalog.snapshot(request_id=request_id)
        route = self._require_route(snapshot, request.model)
        routed = _ensure_messages_tools(_routed_messages_request(request, route))
        selected_stream: AsyncIterator[StreamOutput] | None = None
        try:
            if route.transport is OpenCodeUpstreamTransport.RESPONSES:
                selected_stream = self._responses.stream_messages(
                    routed,
                    input_tokens=input_tokens,
                    request_id=request_id,
                    response_model=response_model,
                    reasoning=_wire_reasoning(reasoning),
                    endpoint_context=endpoint_context,
                    extra_headers=self._upstream_headers(
                        request_headers or {}, request, request_id
                    ),
                    model_info=route.model_info,
                    continuation=continuation,
                )
            else:
                selected_stream = self._chat.stream_messages(
                    routed,
                    input_tokens=input_tokens,
                    request_id=request_id,
                    response_model=response_model,
                    reasoning=reasoning,
                    endpoint_context=endpoint_context,
                    extra_headers=self._upstream_headers(
                        request_headers or {}, request, request_id
                    ),
                    model_info=route.model_info,
                    continuation=continuation,
                )
            async for event in selected_stream:
                yield event
        finally:
            if selected_stream is not None:
                await close_provider_stream(
                    selected_stream,
                    active_error=sys.exception(),
                    provider_name=self._opencode_profile.provider_name,
                    request_id=request_id,
                )

    @override
    def stream_chat(
        self,
        request: ChatRequest,
        input_tokens: int = 0,
        *,
        request_id: str | None = None,
        response_model: str | None = None,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
        endpoint_context: EndpointContext | None = None,
        request_headers: Mapping[str, str] | None = None,
        model_info: ProviderModelInfo | None = None,
        continuation: ContinuationSeed | None = None,
    ) -> AsyncIterator[StreamOutput]:
        return self._dispatch_openai_stream(
            request,
            input_tokens=input_tokens,
            request_id=request_id,
            response_model=response_model or request.model,
            reasoning=reasoning,
            endpoint_context=endpoint_context,
            request_headers=request_headers,
            continuation=continuation,
        )

    @override
    def stream_gemini(
        self,
        request: GeminiRequest,
        input_tokens: int = 0,
        *,
        request_id: str | None = None,
        response_model: str | None = None,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
        endpoint_context: EndpointContext | None = None,
        request_headers: Mapping[str, str] | None = None,
        model_info: ProviderModelInfo | None = None,
        continuation: ContinuationSeed | None = None,
    ) -> AsyncIterator[StreamOutput]:
        return self._dispatch_openai_stream(
            request,
            input_tokens=input_tokens,
            request_id=request_id,
            response_model=response_model or request.model,
            reasoning=reasoning,
            endpoint_context=endpoint_context,
            request_headers=request_headers,
            continuation=continuation,
        )

    def stream_responses(
        self,
        request: OpenAIResponsesRequest,
        input_tokens: int = 0,
        *,
        request_id: str | None = None,
        response_model: str | None = None,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
        endpoint_context: EndpointContext | None = None,
        request_headers: Mapping[str, str] | None = None,
        model_info: ProviderModelInfo | None = None,
        continuation: ContinuationSeed | None = None,
    ) -> AsyncIterator[StreamOutput]:
        return self._dispatch_openai_stream(
            request,
            input_tokens=input_tokens,
            request_id=request_id,
            response_model=response_model or request.model,
            reasoning=reasoning,
            endpoint_context=endpoint_context,
            request_headers=request_headers,
            continuation=continuation,
        )

    async def _dispatch_openai_stream(
        self,
        request: OpenAIResponsesRequest | GeminiRequest | ChatRequest,
        *,
        input_tokens: int,
        request_id: str | None,
        response_model: str,
        reasoning: ReasoningPolicy,
        endpoint_context: EndpointContext | None = None,
        request_headers: Mapping[str, str] | None = None,
        continuation: ContinuationSeed | None = None,
    ) -> AsyncIterator[StreamOutput]:
        await ensure_opencode_version(proxy=self._config.proxy)
        snapshot = await self._catalog.snapshot(request_id=request_id)
        route = self._require_route(snapshot, request.model)
        routed = _ensure_openai_tools(
            request.model_copy(update={"model": route.upstream_model_id}, deep=True)
        )
        extra_headers = self._upstream_headers(
            request_headers or {}, request, request_id
        )
        selected_stream: AsyncIterator[StreamOutput] | None = None
        try:
            responses_upstream = route.transport is OpenCodeUpstreamTransport.RESPONSES
            if isinstance(routed, ChatRequest):
                if responses_upstream:
                    selected_stream = self._responses.stream_chat(
                        routed,
                        input_tokens=input_tokens,
                        request_id=request_id,
                        response_model=response_model,
                        reasoning=_wire_reasoning(reasoning),
                        endpoint_context=endpoint_context,
                        extra_headers=extra_headers,
                        model_info=route.model_info,
                        include_thoughts=reasoning.output_enabled,
                        continuation=continuation,
                    )
                else:
                    selected_stream = self._chat.stream_chat(
                        routed,
                        input_tokens=input_tokens,
                        request_id=request_id,
                        response_model=response_model,
                        reasoning=reasoning,
                        endpoint_context=endpoint_context,
                        extra_headers=extra_headers,
                        continuation=continuation,
                    )
            elif isinstance(routed, GeminiRequest):
                transport = self._responses if responses_upstream else self._chat
                selected_stream = transport.stream_gemini(
                    routed,
                    input_tokens=input_tokens,
                    request_id=request_id,
                    response_model=response_model,
                    reasoning=(
                        _wire_reasoning(reasoning) if responses_upstream else reasoning
                    ),
                    endpoint_context=endpoint_context,
                    extra_headers=extra_headers,
                    model_info=route.model_info,
                    continuation=continuation,
                )
            elif responses_upstream:
                selected_stream = self._responses.stream_responses(
                    routed,
                    input_tokens=input_tokens,
                    request_id=request_id,
                    response_model=response_model,
                    reasoning=_wire_reasoning(reasoning),
                    endpoint_context=endpoint_context,
                    extra_headers=extra_headers,
                    model_info=route.model_info,
                    continuation=continuation,
                )
            else:
                selected_stream = self._chat.stream_responses(
                    routed,
                    input_tokens=input_tokens,
                    request_id=request_id,
                    response_model=response_model,
                    reasoning=reasoning,
                    endpoint_context=endpoint_context,
                    extra_headers=extra_headers,
                    continuation=continuation,
                )
            async for event in selected_stream:
                yield event
        finally:
            if selected_stream is not None:
                await close_provider_stream(
                    selected_stream,
                    active_error=sys.exception(),
                    provider_name=self._opencode_profile.provider_name,
                    request_id=request_id,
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
    provider_id: str,
    config: ProviderConfig,
    admission: ProviderAdmissionController,
    history_cache: HistoryModeCache | None = None,
    *,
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
        + (request.instructions or "")
    )


def _missing_minimal_tools(
    existing_names: set[str],
    *,
    empty: bool = False,
) -> list[tuple[str, str, JsonObject]]:
    """Return free-tier tool definitions whose exact lowercase names are absent.

    Zen free tier requires both lowercase ``bash`` and ``read`` on the wire
    (capitalized Claude Code names do not count; ``bash``+``edit`` alone also
    403s). When the client sent no tools at all, the full minimal set is
    injected; when tools already exist only the two gate names are ensured so
    custom tool sets stay intact.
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
    existing_names = {tool.name for tool in request.tools or ()}
    missing = _missing_minimal_tools(existing_names, empty=not request.tools)
    if not missing:
        return request
    tools = list(request.tools or ())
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
    existing_names: set[str] = set()
    for tool in request.tools or ():
        name = tool.get("name")
        if not isinstance(name, str):
            function = tool.get("function")
            if isinstance(function, Mapping):
                name = function.get("name")
        if isinstance(name, str):
            existing_names.add(name)
    missing = _missing_minimal_tools(existing_names, empty=not request.tools)
    if not missing:
        return request
    tools: list[JsonObject] = list(request.tools or ())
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
    existing_names: set[str] = set()
    for tool in request.tools or ():
        declaration = tool.get(str(tool.get("type")))
        name = declaration.get("name") if isinstance(declaration, Mapping) else None
        if isinstance(name, str):
            existing_names.add(name)
    missing = _missing_minimal_tools(existing_names, empty=not request.tools)
    if not missing:
        return request
    tools: list[JsonObject] = list(request.tools or ())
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
    missing = _missing_minimal_tools(existing_names, empty=not existing_names)
    if not missing:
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

    Zen free-tier models such as muse-spark answer 400 for
    ``reasoning_effort 'none'`` (supported values start at ``minimal``).
    Dropping the field lets the upstream use its default and keeps the
    free-tier gate green; OFF intent still filters reasoning on egress.
    """
    if reasoning.control is ReasoningControl.OFF:
        return ReasoningPolicy.provider_default()
    return reasoning
