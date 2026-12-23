"""Pure FastAPI application factory."""

import inspect
from collections.abc import Sequence

from fastapi import FastAPI, Request, Response
from fastapi.exception_handlers import (
    http_exception_handler,
    request_validation_exception_handler,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from loguru import logger
from pydantic_core import ErrorDetails
from starlette.exceptions import HTTPException

from free_claude_code.application.code_sessions import (
    CodeConflictError,
    CodeError,
    CodeNotFoundError,
    CodeUnavailableError,
    CodeValidationError,
)
from free_claude_code.application.errors import ApplicationError
from free_claude_code.core.anthropic import anthropic_error_payload
from free_claude_code.core.diagnostics import safe_exception_message
from free_claude_code.core.gemini import gemini_error_payload
from free_claude_code.core.json_types import JsonValue
from free_claude_code.core.openai_responses import openai_error_payload
from free_claude_code.core.trace import (
    extract_claude_session_id_from_headers,
    trace_event,
)
from free_claude_code.core.version import package_version

from .admin_cache import AdminNoStoreMiddleware, attach_admin_no_store
from .admin_routes import router as admin_router
from .code_sessions_routes import router as code_router
from .generation_paths import generation_api
from .ports import ApiServices
from .request_errors import (
    log_api_error_forensics,
    ordinary_application_error_response,
)
from .request_ids import (
    RequestCorrelationMiddleware,
    attach_request_id_headers,
    get_request_id,
)
from .request_lifetime import ClientRequestLifetimeMiddleware
from .request_outcomes import RequestOutcomeMiddleware
from .routes import router
from .validation_log import summarize_request_validation_body


def _public_http_error_message(detail: object) -> str:
    """Convert FastAPI's JSON detail to the message expected by generation clients."""
    return str(detail)


def _new_fastapi(title: str, version: str) -> FastAPI:
    """Create the application with FastAPI's own OpenTelemetry instrumentation off.

    FastAPI 0.142 and later instrument every request once they see a configured
    OpenTelemetry provider. FCC exports no telemetry, and an installation that is
    not pinned to uv.lock (as older FCC updaters make) can pair FastAPI with an
    OpenTelemetry release that it misreads: opentelemetry-api 1.46.0 moved its
    default logger provider, so FastAPI 0.165.1 takes it for a configured one and
    then calls get_logger with arguments that 1.46.0 refuses, failing every request
    with HTTP 500. The FastAPI release in uv.lock has no telemetry option.
    """
    if "telemetry" not in inspect.signature(FastAPI).parameters:
        return FastAPI(title=title, version=version)
    return FastAPI(
        title=title,
        version=version,
        telemetry={
            "tracing": False,
            "metrics": False,
            "logs": False,
            "auto_configure": False,
        },
    )


def create_app(services: ApiServices) -> FastAPI:
    """Create the HTTP adapter around explicitly supplied runtime services."""
    app = _new_fastapi("Claude Code Proxy", package_version())
    app.state.services = services
    app.add_middleware(AdminNoStoreMiddleware)
    app.add_middleware(ClientRequestLifetimeMiddleware)
    app.add_middleware(RequestOutcomeMiddleware)
    app.add_middleware(RequestCorrelationMiddleware)

    app.include_router(admin_router)
    app.include_router(code_router)
    app.include_router(router)

    @app.exception_handler(HTTPException)
    async def public_http_error_handler(
        request: Request, exc: HTTPException
    ) -> Response:
        """Log deliberate HTTP errors, then answer in the selected wire protocol."""
        await log_api_error_forensics(
            request,
            services.requests.current_settings(),
            exc,
            context="HTTP error",
            status_code=exc.status_code,
        )
        if generation_api(request.url.path) == "chat":
            return JSONResponse(
                status_code=exc.status_code,
                headers=exc.headers,
                content=openai_error_payload(
                    message=_public_http_error_message(exc.detail),
                    error_type="authentication_error"
                    if exc.status_code == 401
                    else "invalid_request_error",
                ),
            )
        if generation_api(request.url.path) == "gemini":
            return JSONResponse(
                status_code=exc.status_code,
                content=gemini_error_payload(
                    exc.status_code, _public_http_error_message(exc.detail)
                ),
                headers=exc.headers,
            )
        return await http_exception_handler(request, exc)

    @app.exception_handler(CodeError)
    async def code_error_handler(request: Request, exc: CodeError) -> JSONResponse:
        if isinstance(exc, CodeNotFoundError):
            status_code = 404
        elif isinstance(exc, CodeConflictError):
            status_code = 409
        elif isinstance(exc, CodeValidationError):
            status_code = 400
        elif isinstance(exc, CodeUnavailableError):
            status_code = 503
        else:
            status_code = 500
        await log_api_error_forensics(
            request,
            services.requests.current_settings(),
            exc,
            context="Code error",
            status_code=status_code,
        )
        response = JSONResponse(
            status_code=status_code,
            content={"detail": str(exc), "code": type(exc).__name__},
        )
        attach_admin_no_store(response, path=request.url.path)
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Log request shape for 422 debugging without content values."""
        body: JsonValue
        try:
            body = await request.json()
        except Exception as error:
            body = {"_json_error": type(error).__name__}

        message_summary, tool_names = summarize_request_validation_body(body)
        errors: Sequence[ErrorDetails] = exc.errors()
        trace_event(
            stage="ingress",
            event="server.request.validation_failed",
            source="api",
            path=request.url.path,
            query={
                key: "[REDACTED]" if key == "key" else value
                for key, value in request.query_params.items()
            },
            error_locs=[list(error["loc"]) for error in errors],
            error_types=[error["type"] for error in errors],
            message_summary=message_summary,
            tool_names=tool_names,
        )
        wire_api = generation_api(request.url.path)
        await log_api_error_forensics(
            request,
            services.requests.current_settings(),
            exc,
            context="Request validation failed",
            status_code=400 if wire_api in {"gemini", "chat"} else 422,
        )
        if wire_api in {"gemini", "chat"}:
            message = "; ".join(
                f"{'.'.join(map(str, error['loc']))}: {error['msg']}"
                for error in errors
            )
            return JSONResponse(
                status_code=400,
                content=gemini_error_payload(400, message)
                if wire_api == "gemini"
                else openai_error_payload(
                    message=message, error_type="invalid_request_error"
                ),
            )
        if request.url.path == "/admin/api/config/apply":
            return JSONResponse(
                status_code=422,
                content={
                    "detail": [
                        {
                            "loc": error["loc"],
                            "msg": error["msg"],
                            "type": error["type"],
                        }
                        for error in errors
                    ]
                },
            )
        return await request_validation_exception_handler(request, exc)

    @app.exception_handler(ApplicationError)
    async def application_error_handler(
        request: Request, exc: ApplicationError
    ) -> JSONResponse:
        """Serialize defensive application failures in the selected wire protocol."""
        await log_api_error_forensics(
            request,
            services.requests.current_settings(),
            exc,
            context="Application error",
            status_code=exc.status_code,
        )
        api = generation_api(request.url.path)
        return ordinary_application_error_response(
            exc,
            wire_api=api if api is not None else "messages",
            request_id=get_request_id(request),
        )

    @app.exception_handler(Exception)
    async def general_error_handler(request: Request, exc: Exception) -> JSONResponse:
        """Handle general errors and return Anthropic format."""
        request_id = get_request_id(request)
        claude_sid = extract_claude_session_id_from_headers(request.headers)
        settings = services.requests.current_settings()
        with logger.contextualize(
            http_method=request.method,
            http_path=request.url.path,
            claude_session_id=claude_sid,
            request_id=request_id,
        ):
            await log_api_error_forensics(
                request,
                settings,
                exc,
                context="General error",
                status_code=500,
            )
            message = safe_exception_message(exc)
            if generation_api(request.url.path) == "gemini":
                content = gemini_error_payload(500, message)
            elif generation_api(request.url.path) in {"responses", "chat"}:
                content = openai_error_payload(message=message, error_type="api_error")
            else:
                content = anthropic_error_payload(
                    error_type="api_error",
                    message=message,
                    request_id=request_id,
                )
            response = JSONResponse(status_code=500, content=content)
        attach_admin_no_store(response, path=request.url.path)
        attach_request_id_headers(
            response,
            request_id=request_id,
            path=request.url.path,
        )
        return response

    return app
