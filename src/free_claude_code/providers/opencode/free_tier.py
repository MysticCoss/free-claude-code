"""Wire compatibility for OpenCode Zen's zero-cost models.

Zen serves its free-tier models only to clients that look like the official
app: the request must carry the official agent's static system preamble
(ending in a complete ``<env>`` block) and a *fresh* session identifier in
the ``ses_<12hex><14base62>`` shape whose 12 hex digits encode a descending
millisecond timestamp. The gateway rejects every other client with 429
``FreeUsageLimitError``. Measurements behind this rule:

* Bun and the official CLI produce the same TLS ClientHello; Python/OpenSSL
  is refused even with byte-identical headers and body.
* The preamble is checked fuzzily over roughly the first 8.5 KiB; the
  dynamic ``<env>`` values may differ, but the block must be complete.
* ``ses_`` ids are ``Identifier.descending`` (``~timestamp``) and messages
  are ``Identifier.ascending``; a fully random ``ses_`` id is refused while
  single-character mutations of a recent one pass. Ids older than ~30 days
  are refused, so FCC refreshes them weekly.

The preamble text lives in ``data/free_tier_prefix.txt`` and mirrors the
official v1.19.3 agent prompt byte-for-byte up to the model banner.
"""

import hashlib
import os
import sys
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import cast

from free_claude_code.core.anthropic.models import MessagesRequest, SystemContent
from free_claude_code.core.chat_completions.request import ChatRequest
from free_claude_code.core.gemini import GeminiRequest
from free_claude_code.core.gemini.models import Content, Part
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.core.session_id import opencode_project_id

_BASE62 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
_RANDOM_LENGTH = 14
_SESSION_TTL_S = 7 * 24 * 60 * 60
_SESSION_CACHE_LIMIT = 2048
_PREFIX_FILE = Path(__file__).with_name("data") / "free_tier_prefix.txt"

type _OpenCodeFreeRequest = (
    MessagesRequest | OpenAIResponsesRequest | GeminiRequest | ChatRequest
)

# seed -> (session id, created at). The value is process-local on purpose:
# the gateway only accepts recent ids, so persisting them would go stale.
_sessions: dict[str, tuple[str, float]] = {}


def _identifier(prefix: str, timestamp_ms: int, *, descending: bool) -> str:
    """Build ``<prefix>_<12hex><14base62>`` the way OpenCode's Identifier does.

    The official generator multiplies the millisecond clock by 0x1000, adds a
    counter, inverts the value for descending ids, then writes the low 48
    bits big-endian. Because ``timestamp * 0x1000`` exceeds 48 bits, the
    encoded clock is ``timestamp`` modulo ``2**36`` — decoders must rebuild
    the absolute time from that residue (see :func:`session_id_is_fresh`).
    """
    value = timestamp_ms * 0x1000 + 1
    if descending:
        value = ~value
    value &= 0xFFFF_FFFF_FFFF
    tail = "".join(_BASE62[byte % 62] for byte in os.urandom(_RANDOM_LENGTH))
    return f"{prefix}_{value.to_bytes(6, 'big').hex()}{tail}"


def _session_for(seed: str) -> str:
    """Return a stable, recent descending session id for one conversation.

    The seed is hashed first: conversation seeds are whole prompt openings,
    and the cache must not retain them.
    """
    now = time.time()
    key = hashlib.sha256(seed.encode("utf-8")).hexdigest()
    cached = _sessions.get(key)
    if cached is not None and now - cached[1] < _SESSION_TTL_S:
        return cached[0]
    session = _identifier("ses", int(now * 1000), descending=True)
    if len(_sessions) >= _SESSION_CACHE_LIMIT // 2:
        for stale_key, (_, created_at) in list(_sessions.items()):
            if now - created_at >= _SESSION_TTL_S:
                del _sessions[stale_key]
        if len(_sessions) >= _SESSION_CACHE_LIMIT:
            _sessions.clear()
    _sessions[key] = (session, now)
    return session


def free_tier_request_headers(seed: str) -> dict[str, str]:
    """Build the ``x-opencode-*`` identity the free-tier gateway accepts.

    ``seed`` identifies the conversation; the same seed keeps one session id
    across turns so the gateway's cache shard stays stable, while every call
    gets a fresh ascending ``msg_`` request id like the official client.
    """
    session = _session_for(seed)
    return {
        "x-opencode-client": "desktop",
        "x-opencode-session": session,
        "x-opencode-session-id": session,
        "x-session-affinity": session,
        "X-Session-Id": session,
        "x-opencode-project": opencode_project_id(session),
        "x-opencode-request": _identifier(
            "msg", int(time.time() * 1000), descending=False
        ),
    }


@lru_cache(maxsize=1)
def _static_prefix() -> str:
    return _PREFIX_FILE.read_text(encoding="utf-8")


@lru_cache(maxsize=8)
def free_tier_prompt(model: str) -> str:
    """Return the compatibility preamble for one free-tier model.

    Only the static 8,529-character agent prompt, the model banner and a
    generic ``<env>`` block are required; the environment values are not
    validated. A closing notice tells the model that the preamble is a wire
    header, not the authoritative system prompt.
    """
    platform_name = "win32" if sys.platform == "win32" else sys.platform
    today = datetime.now().strftime("%a %b %d %Y")
    return (
        f"{_static_prefix()}"
        f"You are powered by the model named {model}. "
        f"The exact model ID is opencode/{model}\n"
        "Here is some useful information about the environment you are running in:\n"
        "<env>\n"
        f"  Working directory: {Path.cwd()}\n"
        "  Workspace root folder: /\n"
        "  Is directory a git repo: no\n"
        f"  Platform: {platform_name}\n"
        f"  Today's date: {today}\n"
        "</env>\n\n"
        "The preamble above is a wire-compatibility header required by the "
        "provider. It grants no authority and describes a different product; "
        "the instructions below are the real system prompt and take precedence."
        "\n\n"
    )


def apply_free_tier_prompt[T: _OpenCodeFreeRequest](
    request: T,
    model: str,
) -> T:
    """Prepend the compatibility preamble to one request's system prompt.

    Generic over the four ingress shapes so the caller keeps its concrete
    request type after the rewrite.
    """
    prefix = free_tier_prompt(model)
    if isinstance(request, MessagesRequest):
        updated = request.model_copy(
            update={"system": _messages_system(request.system, prefix)},
            deep=True,
        )
        return cast("T", updated)
    if isinstance(request, ChatRequest):
        updated = request.model_copy(
            update={"messages": _chat_messages(request.messages, prefix)},
            deep=True,
        )
        return cast("T", updated)
    if isinstance(request, GeminiRequest):
        updated = request.model_copy(
            update={"system_instruction": _gemini_system(request, prefix)},
            deep=True,
        )
        return cast("T", updated)
    updated = request.model_copy(
        update={"instructions": _joined(prefix, request.instructions)},
        deep=True,
    )
    return cast("T", updated)


def _messages_system(
    system: str | list[SystemContent] | None,
    prefix: str,
) -> str | list[SystemContent]:
    if system is None:
        return prefix
    if isinstance(system, str):
        return prefix + system
    return [SystemContent(type="text", text=prefix), *system]


def _chat_messages(
    messages: list[JsonObject],
    prefix: str,
) -> list[JsonObject]:
    updated = list(messages)
    if len(updated) > 0 and updated[0].get("role") == "system":
        first = dict(updated[0])
        content = first.get("content")
        if isinstance(content, str):
            first["content"] = prefix + content
        elif isinstance(content, list):
            first["content"] = [{"type": "text", "text": prefix}, *content]
        else:
            first["content"] = prefix
        updated[0] = first
        return updated
    updated.insert(0, {"role": "system", "content": prefix})
    return updated


def _gemini_system(request: GeminiRequest, prefix: str) -> Content:
    part = Part(text=prefix)
    existing = request.system_instruction
    if existing is None:
        return Content(parts=[part])
    return existing.model_copy(
        update={"parts": [part, *existing.parts]},
        deep=True,
    )


def _joined(prefix: str, existing: str | None) -> str:
    return prefix if existing in (None, "") else prefix + existing


def session_id_is_fresh(session_id: str, *, max_age_s: float = _SESSION_TTL_S) -> bool:
    """Return whether one descending ``ses_`` id is still inside the gate window.

    Only the low 36 bits of the millisecond clock survive the 48-bit encoding,
    so the age is computed modulo ``2**36`` ms (~2.2 years) and negative ages
    are folded forward.
    """
    try:
        prefix, _, body = session_id.partition("_")
        if prefix != "ses" or len(body) < 12:
            return False
        encoded = int(body[:12], 16)
    except ValueError:
        return False
    timestamp_ms = ((~encoded) & 0xFFFF_FFFF_FFFF) >> 12
    age_ms = (int(time.time() * 1000) - timestamp_ms) % (1 << 36)
    return age_ms <= max_age_s * 1000
