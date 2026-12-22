"""Pydantic models for the Anthropic Messages protocol."""

from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializeAsAny,
    SkipValidation,
    field_validator,
)

from free_claude_code.core.json_types import (
    JsonObject,
    JsonValue,
    is_wire_dict,
    is_wire_list,
)

# Serialize decoded JSON at its native depth. Keep SkipValidation outermost so
# Pydantic retains the JsonValue definition in the standalone Tool schema.
_DecodedObject = dict[str, SkipValidation[SerializeAsAny[JsonValue]]]


class _AnthropicBlockBase(BaseModel):
    """Pass through protocol extensions such as ``cache_control``."""

    model_config = ConfigDict(extra="allow")


class ContentBlockText(_AnthropicBlockBase):
    type: Literal["text"]
    text: str


class ContentBlockImage(_AnthropicBlockBase):
    type: Literal["image"]
    source: dict[str, object]


class ContentBlockDocument(_AnthropicBlockBase):
    """Anthropic document block (e.g. PDF files via the Files API)."""

    type: Literal["document"]
    source: dict[str, object]


class ContentBlockToolUse(_AnthropicBlockBase):
    type: Literal["tool_use"]
    id: str
    name: str
    input: dict[str, object]


class ContentBlockToolResult(_AnthropicBlockBase):
    type: Literal["tool_result"]
    tool_use_id: str
    content: str | list[object] | dict[str, object]


class ContentBlockThinking(_AnthropicBlockBase):
    type: Literal["thinking"]
    thinking: str
    signature: str | None = None


class ContentBlockRedactedThinking(_AnthropicBlockBase):
    type: Literal["redacted_thinking"]
    data: str


class ContentBlockServerToolUse(_AnthropicBlockBase):
    """Anthropic server-side tool invocation (e.g. ``web_search``, ``web_fetch``)."""

    type: Literal["server_tool_use"]
    id: str
    name: str
    input: dict[str, object]


class ContentBlockWebSearchToolResult(_AnthropicBlockBase):
    type: Literal["web_search_tool_result"]
    tool_use_id: str
    content: JsonValue


class ContentBlockWebFetchToolResult(_AnthropicBlockBase):
    type: Literal["web_fetch_tool_result"]
    tool_use_id: str
    content: JsonValue


class SystemContent(_AnthropicBlockBase):
    type: Literal["text"]
    text: str


MessageContentBlock = (
    ContentBlockText
    | ContentBlockImage
    | ContentBlockDocument
    | ContentBlockToolUse
    | ContentBlockToolResult
    | ContentBlockThinking
    | ContentBlockRedactedThinking
    | ContentBlockServerToolUse
    | ContentBlockWebSearchToolResult
    | ContentBlockWebFetchToolResult
)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str | list[MessageContentBlock]
    reasoning_content: str | None = None

    @field_validator("content", mode="before")
    @classmethod
    def _flatten_tool_notices(cls, value: object) -> object:
        if not is_wire_list(value):
            return value
        return [_tool_notice_as_text(block) for block in value]


def _tool_notice_as_text(block: object) -> object:
    """Render Claude Code's deferred-tool notices as text.

    ``tool_addition`` and ``tool_removal`` blocks announce tools appearing or
    disappearing mid-conversation. Translated providers have no equivalent
    blocks; the tools themselves are still advertised through ``tools``, so
    only the notice needs to survive.
    """
    if not is_wire_dict(block):
        return block
    raw_tool = block.get("tool")
    tool: Mapping[object, object] = raw_tool if is_wire_dict(raw_tool) else {}
    if block.get("type") == "tool_addition":
        text = _tool_addition_text(tool)
    elif block.get("type") == "tool_removal":
        text = _tool_removal_text(tool)
    else:
        return block
    notice: dict[str, object] = {"type": "text", "text": text}
    if "cache_control" in block:
        notice["cache_control"] = block["cache_control"]
    return notice


def _tool_addition_text(tool: Mapping[object, object]) -> str:
    raw_definition = tool.get("definition")
    definition = raw_definition if is_wire_dict(raw_definition) else tool
    name = definition.get("name")
    description = definition.get("description")
    text = f"Tool now available: {name}" if bool(name) else "A tool is now available."
    if bool(description):
        text += f" — {description}"
    return text


def _tool_removal_text(tool: Mapping[object, object]) -> str:
    name = tool.get("name")
    return (
        f"Tool no longer available: {name}"
        if bool(name)
        else "A tool is no longer available."
    )


class Tool(_AnthropicBlockBase):
    name: str
    type: str | None = None
    description: str | None = None
    input_schema: _DecodedObject | None = None


class ThinkingConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    enabled: bool | None = True
    type: str | None = None
    budget_tokens: int | None = None
    display: Literal["summarized", "omitted", "updates"] | None = None


class MessagesRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    original_model: str | None = Field(default=None, exclude=True)
    resolved_provider_model: str | None = Field(default=None, exclude=True)
    max_tokens: int | None = None
    messages: list[Message]
    system: str | list[SystemContent] | None = None
    stop_sequences: list[str] | None = None
    stream: bool = False
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    metadata: _DecodedObject | None = None
    tools: list[Tool] | None = None
    tool_choice: JsonObject | None = None
    thinking: ThinkingConfig | None = None
    context_management: dict[str, object] | None = None
    output_config: dict[str, object] | None = None
    mcp_servers: list[dict[str, object]] | None = None
    extra_body: _DecodedObject | None = None
    # Only native Anthropic passthrough can carry Claude Code's server review.
    safeguards: list[JsonObject] | None = Field(default=None, exclude=True)
    betas: list[str] | None = Field(default=None, exclude=True)
    # Conversation identity forwarded as x-opencode-* headers by the
    # OpenCode providers so the billing dashboard correlates requests.
    fcc_session_id: str | None = Field(default=None, exclude=True)

    @property
    def listed_tools(self) -> Sequence[Tool]:
        """Read the tool list without changing omission or null on the wire."""
        return self.tools if self.tools is not None else ()

    @field_validator("max_tokens", mode="before")
    @classmethod
    def _reject_boolean_output_limit(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("max_tokens must not be a boolean")
        return value


class TokenCountRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    original_model: str | None = Field(default=None, exclude=True)
    resolved_provider_model: str | None = Field(default=None, exclude=True)
    messages: list[Message]
    system: str | list[SystemContent] | None = None
    tools: list[Tool] | None = None
    thinking: ThinkingConfig | None = None
    tool_choice: JsonObject | None = None
    context_management: dict[str, object] | None = None
    output_config: dict[str, object] | None = None
    mcp_servers: list[dict[str, object]] | None = None
    betas: list[str] | None = Field(default=None, exclude=True)


class TokenCountResponse(BaseModel):
    input_tokens: int


class NativeTokenCountMessage(BaseModel):
    """The outer message shape needed by local estimation, with opaque blocks."""

    model_config = ConfigDict(extra="allow", strict=True)

    role: str
    content: str | list[dict[str, object]]


class NativeTokenCountRequest(BaseModel):
    """Count native inputs without applying compatibility protocol validation."""

    model_config = ConfigDict(extra="allow", strict=True)

    model: str = Field(min_length=1)
    messages: list[NativeTokenCountMessage]
    system: str | list[dict[str, object]] | None = None
    tools: list[dict[str, object]] | None = None


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


class MessagesResponse(BaseModel):
    id: str
    model: str
    role: Literal["assistant"] = "assistant"
    content: list[
        ContentBlockText
        | ContentBlockToolUse
        | ContentBlockThinking
        | ContentBlockRedactedThinking
        | dict[str, object]
    ]
    type: Literal["message"] = "message"
    stop_reason: (
        Literal["end_turn", "max_tokens", "stop_sequence", "tool_use"] | None
    ) = None
    stop_sequence: str | None = None
    usage: Usage
