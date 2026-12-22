"""Versioned OpenCode User-Agent for first-party upstream requests.

The OpenCode gateways expect the official client's product token
``opencode/<channel>/<version>/<name>`` (e.g.
``opencode/latest/2.4.6/desktop`` — the identity the shipped CLI builds
send). The version is refreshed from the GitHub releases API (primary) or
the npm registry (fallback) on a TTL so the proxy tracks new CLI releases
without a code change; on any failure the last known version is kept.

``opencode_user_agent()`` is a pure sync read of the module cache and is safe
on the hot path. ``ensure_opencode_version()`` is awaited once per dispatch
when the TTL has expired and never raises.
"""

import re
import time

import httpx
from loguru import logger

from free_claude_code.core.json_types import is_wire_dict

FALLBACK_VERSION = "2.4.6"
OPENCODE_CHANNEL = "latest"
OPENCODE_CLIENT_NAME = "desktop"
_TTL_S = 6 * 60 * 60
_FETCH_TIMEOUT_S = 5.0
_GITHUB_URL = "https://api.github.com/repos/anomalyco/opencode/releases/latest"
_NPM_URL = "https://registry.npmjs.org/opencode-ai/latest"
_VERSION_RE = re.compile(r"\d+\.\d+")

_version = FALLBACK_VERSION
# Stale at import so the first dispatch refreshes; tests re-seed freshness.
# This must not be 0.0: time.monotonic() counts from boot, so on a machine
# with less uptime than _TTL_S (every fresh CI runner, any rebooted host)
# 0.0 reads as "refreshed just now" and the first dispatch would serve the
# fallback version without ever trying the network. -inf is stale on every
# clock.
_refreshed_at = float("-inf")


def opencode_user_agent() -> str:
    """Return the current ``opencode/<channel>/<version>/<name>`` string."""
    return f"opencode/{OPENCODE_CHANNEL}/{_version}/{OPENCODE_CLIENT_NAME}"


async def ensure_opencode_version(*, proxy: str | None = None) -> str:
    """Refresh the cached version when the TTL has expired.

    GitHub releases first, npm registry second; any network or parse failure
    keeps the previous version and still stamps the TTL so a flaky upstream
    cannot stampede. Never raises.
    """
    global _version, _refreshed_at
    if time.monotonic() - _refreshed_at < _TTL_S:
        return _version
    try:
        async with httpx.AsyncClient(
            proxy=proxy,
            timeout=_FETCH_TIMEOUT_S,
            follow_redirects=True,
        ) as client:
            fetched = await _github_version(client)
            if fetched is None:
                fetched = await _npm_version(client)
        if fetched is not None:
            _version = fetched
    except Exception as exc:
        logger.debug("opencode version refresh failed: {}", exc)
    _refreshed_at = time.monotonic()
    return _version


def _normalize(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    version = raw.strip()
    if version.startswith("v"):
        version = version[1:]
    if _VERSION_RE.match(version) is not None:
        return version
    return None


async def _get_json(client: httpx.AsyncClient, url: str) -> object:
    try:
        response = await client.get(
            url,
            headers={
                "Accept": "application/json",
                "User-Agent": "free-claude-code",
            },
        )
        _ = response.raise_for_status()
        payload: object = response.json()
        return payload
    except Exception:
        return None


def _field_version(payload: object, key: str) -> str | None:
    if not is_wire_dict(payload):
        return None
    return _normalize(payload.get(key))


async def _github_version(client: httpx.AsyncClient) -> str | None:
    return _field_version(await _get_json(client, _GITHUB_URL), "tag_name")


async def _npm_version(client: httpx.AsyncClient) -> str | None:
    return _field_version(await _get_json(client, _NPM_URL), "version")
