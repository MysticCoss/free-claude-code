"""FastAPI dependencies for the explicit runtime service boundary."""

import re
import secrets

from fastapi import Depends, FastAPI, HTTPException, Request
from loguru import logger

from free_claude_code.application.errors import UnknownProviderError
from free_claude_code.application.ports import ProviderPort, RequestRuntimeLease
from free_claude_code.config.settings import Settings
from free_claude_code.core.json_types import is_wire_sequence

from .ports import ApiServices


def get_services(request: Request) -> ApiServices:
    """Return the complete services supplied when the app was constructed."""
    app: object = request.scope.get("app")
    if not isinstance(app, FastAPI):
        raise RuntimeError("FCC dependencies require the FastAPI application.")
    return app_services(app)


def app_services(app: FastAPI) -> ApiServices:
    """Read the services attached by the application factory."""
    services: object = getattr(app.state, "services", None)
    if not isinstance(services, ApiServices):
        raise RuntimeError("FCC application services are unavailable.")
    return services


def get_settings(services: ApiServices = Depends(get_services)) -> Settings:
    """Return the current request-runtime settings snapshot."""
    return services.requests.current_settings()


# Claude Desktop lists gateway models from its Electron main process, whose
# default user agent names the app right before Chrome and Electron, e.g.
# "... (KHTML, like Gecko) Claude/1.6.0 Chrome/140.0.0.0 Electron/38.1.0 ...".
_CLAUDE_DESKTOP_USER_AGENT = re.compile(r"\bClaude/\S+ Chrome/\S+ Electron/")


def is_claude_desktop_request(request: Request, settings: Settings) -> bool:
    """True when Claude Desktop sent the request or it reached the 3P listener.

    Desktop's gateway may point at the main port, where its own user agent
    identifies it. The dedicated listener shares the ASGI app with the main
    port, so there the accepting socket (uvicorn's ``scope["server"]``, never
    the client-controlled Host header) marks a request as desktop-served.
    """
    if (
        _CLAUDE_DESKTOP_USER_AGENT.search(request.headers.get("user-agent", ""))
        is not None
    ):
        return True
    if not settings.enable_claude_desktop_3p:
        return False
    server: object = request.scope.get("server")
    if not is_wire_sequence(server) or len(server) < 2:
        return False
    return server[1] == settings.claude_desktop_port


async def resolve_provider(
    provider_type: str,
    api_key_number: int = 1,
    *,
    lease: RequestRuntimeLease,
) -> ProviderPort:
    """Resolve a provider through one retained generation."""
    should_log_init = not lease.is_provider_cached(provider_type, api_key_number)
    try:
        provider = await lease.resolve_provider(provider_type, api_key_number)
    except UnknownProviderError:
        logger.error(
            "Unknown provider_type: '{}'. Supported: {}",
            provider_type,
            ", ".join(f"'{key}'" for key in lease.settings.provider_ids),
        )
        raise
    if should_log_init:
        logger.info("Provider initialized: {} Key {}", provider_type, api_key_number)
    return provider


def require_proxy_auth(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> None:
    """Require the configured proxy token as HTTP bearer authorization."""
    if not settings.proxy_auth_enabled:
        return

    authorization = request.headers.get("authorization")
    if authorization in (None, ""):
        raise HTTPException(
            status_code=401,
            detail="Missing proxy authentication token",
        )

    if not _proxy_token_matches(
        authorization,
        settings.proxy_auth_token,
        require_bearer=True,
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid proxy authentication token",
        )


def require_anthropic_proxy_auth(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> None:
    """Require Bearer or Anthropic ``x-api-key`` proxy authentication."""
    if not settings.proxy_auth_enabled:
        return

    authorization = request.headers.get("authorization")
    if authorization is not None:
        if _proxy_token_matches(
            authorization,
            settings.proxy_auth_token,
            require_bearer=True,
        ):
            return
        raise HTTPException(
            status_code=401,
            detail="Invalid proxy authentication token",
        )

    x_api_key = request.headers.get("x-api-key")
    if x_api_key is None:
        raise HTTPException(
            status_code=401,
            detail="Missing proxy authentication token",
        )

    if not _proxy_token_matches(
        x_api_key,
        settings.proxy_auth_token,
        require_bearer=False,
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid proxy authentication token",
        )


def require_gemini_proxy_auth(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> None:
    keys = request.query_params.getlist("key")
    if len(keys) > 1:
        raise HTTPException(
            status_code=400, detail="Repeated key query credentials are unsupported"
        )
    if not settings.proxy_auth_enabled:
        return
    credential = request.headers.get("authorization")
    bearer = credential is not None
    if credential is None:
        credential = request.headers.get("x-goog-api-key")
    if credential is None:
        credential = keys[0] if len(keys) > 0 else None
    if credential is None:
        raise HTTPException(
            status_code=401, detail="Missing proxy authentication token"
        )
    if not _proxy_token_matches(
        credential, settings.proxy_auth_token, require_bearer=bearer
    ):
        raise HTTPException(
            status_code=401, detail="Invalid proxy authentication token"
        )


def _proxy_token_matches(
    credential: str,
    configured_token: str,
    *,
    require_bearer: bool,
) -> bool:
    token = credential.strip()
    if require_bearer:
        parts = token.split(maxsplit=1)
        if len(parts) != 2 or parts[0].casefold() != "bearer":
            return False
        token = parts[1].strip()

    return bool(token) and secrets.compare_digest(
        token.encode("utf-8"),
        configured_token.encode("utf-8"),
    )
