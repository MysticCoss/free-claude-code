"""Deterministic Claude/Anthropic session id → opencode session id converter.

The opencode CLI sends a session id of the form ``ses_<12hex><14base62>`` (30
chars) verbatim as the ``x-opencode-session`` header. The OpenCode Zen gateway
uses that string to group requests in its billing dashboard.

Claude Code (the Anthropic SDK) sends a different shape of session id over
HTTP headers (e.g. ``sess_<uuid>``). This proxy forwards those ids to the
upstream provider, but raw values don't conform to the opencode ``Identifier``
schema (which validates ``startsWith("ses")``) and they cluster oddly in the
dashboard next to native opencode sessions.

This module provides a **pure deterministic** mapping so the same Claude
session id always produces the same opencode-shape id — across processes,
restarts, and machines — with no RNG and no clock dependency. Short inputs
(session headers) are memoized; long inputs (conversation seeds) are not, so
the cache cannot grow with prompt size.

Algorithm:
    digest    = sha256(input.encode("utf-8"))      # 32 bytes
    hex_part  = digest[:6].hex()                   # 12 lowercase hex chars
    b62_part  = digest[6:20].translate(B62_TABLE)  # 14 base62 chars
    return f"ses_{hex_part}{b62_part}"             # 30 chars, opencode-shaped

If the input is ``None`` or empty, the function returns the empty string.
Callers must omit the ``x-opencode-session`` header in that case rather than
invent an identity; falling back to a synthesized request id would conflate
two distinct identifiers.
Also provides :func:`conversation_seed`, a deterministic snapshot of a
conversation's opening (system prompt + first user message) used as a fallback
session identity for clients that send no session header. OpenCode Go
("Console Go") rejects requests that carry no ``x-opencode-session`` value
with HTTP 400 ``MissingSessionID``, and the free-tier Zen gateway answers
403 ``FreeTierError`` without it, so a fallback is mandatory on both lanes.

And :func:`opencode_request_headers`, the single builder for the
``x-opencode-*`` header set the official client sends
(packages/core/src/session/model-request.ts) so the chat and responses
transports cannot drift: the conversation identity rides in
``x-opencode-session``, ``x-opencode-session-id``, ``x-session-affinity``
and ``X-Session-Id`` together, and a deterministic 40-hex project id —
the shape of the CLI's ``sha1("directory:…")`` project ids — rides in
``x-opencode-project``. The old ``x-opencode-request`` header is gone:
the current official client does not send it.
"""

import hashlib
import re
from functools import lru_cache

from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.json_types import is_wire_dict

_BASE62 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
_PREFIX = "ses_"
_HEX_LEN = 6  # 6 bytes → 12 hex chars (time-shape portion of opencode id)
_RANDOM_LEN = 14  # 14 base62 chars (random-shape suffix of opencode id)
_B62_TABLE = bytes(ord(_BASE62[b % 62]) for b in range(256))
_OPENCODE_SESSION_RE = re.compile(r"ses_[0-9a-f]{12}[0-9A-Za-z]{14}\Z")
_MAX_CACHED_INPUT = 256  # session headers are short; conversation seeds are not


def _convert(claude_session_id: str) -> str:
    digest = hashlib.sha256(claude_session_id.encode("utf-8")).digest()
    hex_part = digest[:_HEX_LEN].hex()
    base62_part = (
        digest[_HEX_LEN : _HEX_LEN + _RANDOM_LEN].translate(_B62_TABLE).decode("ascii")
    )
    return f"{_PREFIX}{hex_part}{base62_part}"


@lru_cache(maxsize=1024)
def _convert_cached(claude_session_id: str) -> str:
    return _convert(claude_session_id)


def claude_to_opencode_session_id(claude_session_id: str | None) -> str:
    """Map a Claude/Anthropic session id to an opencode-shaped session id.

    Pure function: same input always yields the same output, no I/O, no RNG,
    no clock dependency. Safe to call on every request; short inputs are
    memoized.

    Args:
        claude_session_id: The session id forwarded by Claude Code / SDK
            via an HTTP header (e.g. ``sess_<uuid>``). May be ``None`` or
            empty if no session header was provided.

    Returns:
        A 30-character ``ses_<12hex><14base62>`` string when the input is
        non-empty, or the empty string when the input is ``None`` or empty.
    """
    if claude_session_id in (None, ""):
        return ""
    if len(claude_session_id) <= _MAX_CACHED_INPUT:
        return _convert_cached(claude_session_id)
    return _convert(claude_session_id)


def _block_text(block: object) -> str:
    """Text carried by one content/system block, or "" for non-text blocks."""
    text = getattr(block, "text", None)
    if text is None and is_wire_dict(block):
        text = block.get("text")
    return text if isinstance(text, str) else ""


def conversation_seed(request: MessagesRequest) -> str:
    """Deterministic snapshot of a conversation's opening.

    Joins the system prompt and the text of the very first message — both
    immutable for the life of a Claude conversation while later turns are
    appended — so every request of one conversation maps to the same
    ``x-opencode-session`` value. Returns "" when the request carries no
    text at all (the empty sentinel then applies).
    """
    parts: list[str] = []
    system = request.system
    if isinstance(system, str):
        parts.append(system)
    elif isinstance(system, list):
        parts.extend(_block_text(block) for block in system)
    if len(request.messages) > 0:
        content = request.messages[0].content
        if isinstance(content, str):
            parts.append(content)
        else:
            parts.extend(_block_text(block) for block in content)
    return "\n".join(part for part in parts if part != "")


def opencode_request_headers(
    claude_session_id: str | None,
    *,
    fallback_seed: str | None = None,
    verbatim_session: bool = False,
) -> dict[str, str]:
    """Build the ``x-opencode-*`` header set for one upstream request.

    ``fallback_seed`` (e.g. :func:`conversation_seed`) is mapped only when no
    client-forwarded session id exists. ``verbatim_session`` forwards a client
    value only when it already matches the opencode ``Identifier`` shape
    (``ses_<12hex><14alnum>``); anything else is mapped so the gateway never
    sees a non-conforming id. Mapping always applies to Claude-shaped ids
    extracted into ``fcc_session_id``. When no session identity exists at all
    every session header is omitted entirely — an empty value is
    wire-equivalent to absent for gateways but breaks the "no invented
    identity" contract. The same conversation identity is announced through
    ``x-opencode-session``, ``x-opencode-session-id``, ``x-session-affinity``
    and ``X-Session-Id``, and a deterministic 40-hex project id derived from
    it rides in ``x-opencode-project`` — mirroring the official client, which
    groups a conversation's requests under one project id.
    """
    if verbatim_session and claude_session_id not in (None, ""):
        if _OPENCODE_SESSION_RE.match(claude_session_id) is not None:
            session_id = claude_session_id
        else:
            session_id = claude_to_opencode_session_id(claude_session_id)
    else:
        session_id = claude_to_opencode_session_id(claude_session_id)
        if session_id == "":
            session_id = claude_to_opencode_session_id(fallback_seed)
    headers = {"x-opencode-client": "desktop"}
    if session_id != "":
        headers["x-opencode-session"] = session_id
        headers["x-opencode-session-id"] = session_id
        headers["x-session-affinity"] = session_id
        headers["X-Session-Id"] = session_id
        headers["x-opencode-project"] = opencode_project_id(session_id)
    return headers


def opencode_project_id(session_id: str) -> str:
    """Deterministic 40-hex project id for one conversation identity.

    The official CLI derives project ids as ``sha1`` over stable strings
    (``directory:<path>``, ``git-remote:<url>``, or a git root commit), so
    every session of one project shares the value. FCC has no project
    registry; hashing the conversation identity keeps the same per-project
    stability on a value the gateway already accepts as opaque.
    """
    return hashlib.sha1(f"directory:{session_id}".encode()).hexdigest()
