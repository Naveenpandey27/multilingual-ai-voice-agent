"""FastAPI application entry point.

Run with::

    uvicorn app.main:app --reload
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import __version__
from app.api.conversations import router as conversations_router
from app.api.experiments import router as experiments_router
from app.api.routes import router
from app.api.tts import router as tts_router
from app.container import ServiceContainer, build_container
from app.core.config import Settings, get_settings
from app.core.errors import ProviderError, RateLimitedError, VoiceAgentError
from app.core.logging import configure_logging, request_id_var
from app.core.middleware import RequestContextMiddleware

logger = logging.getLogger(__name__)

HTTP_ERROR_CODES = {
    400: "bad_request",
    401: "unauthorized",
    404: "not_found",
    405: "method_not_allowed",
    413: "request_too_large",
}


def _error_response(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message, "request_id": request_id_var.get()}},
    )


def create_app(
    settings: Settings | None = None, container: ServiceContainer | None = None
) -> FastAPI:
    """Build the FastAPI application.

    Args:
        settings: Configuration; defaults to environment/``.env``.
        container: Pre-built services (used by tests). When omitted, services are built
            from ``settings`` at startup and closed at shutdown.
    """
    settings = settings or (container.settings if container else get_settings())
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned = container is None
        services = container or build_container(settings)
        app.state.container = services
        await services.start()
        logger.info("Started %s v%s (%s)", settings.app_name, __version__, settings.environment)
        if settings.api_auth_token is None:
            logger.warning(
                "API_AUTH_TOKEN is not set: anyone who can reach this backend can spend your "
                "provider credits. Set it whenever the API is not bound to localhost."
            )
        try:
            yield
        finally:
            await services.stop()
            if owned:
                await services.aclose()

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description="Speech in Hindi, English or Hinglish -> transcript -> reply -> speech.",
        lifespan=lifespan,
        docs_url="/docs" if settings.api_docs_enabled else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.api_docs_enabled else None,
    )

    if settings.cors_allow_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_allow_origins,
            allow_methods=["GET", "POST", "PATCH", "DELETE"],
            allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
            expose_headers=["X-Request-ID", "Retry-After"],
            allow_credentials=False,  # bearer tokens, not cookies
            max_age=600,
        )

    @app.exception_handler(VoiceAgentError)
    async def handle_app_error(request: Request, exc: VoiceAgentError) -> JSONResponse:
        if isinstance(exc, ProviderError):
            logger.warning(
                "Provider error from %s: %s (upstream_status=%s, upstream_request_id=%s)",
                exc.provider,
                exc.message,
                exc.upstream_status,
                exc.request_id,
            )
        else:
            logger.info("Request failed: %s (%s)", exc.code, exc.message)
        response = _error_response(exc.status_code, exc.code, exc.message)
        retry_after = exc.retry_after if isinstance(exc, ProviderError | RateLimitedError) else None
        if retry_after:
            response.headers["Retry-After"] = str(int(retry_after + 0.999))
        return response

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = HTTP_ERROR_CODES.get(exc.status_code, "http_error")
        return _error_response(exc.status_code, code, str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Echo where and why validation failed, but never the submitted values (they may
        # be user text or audio bytes).
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err.get('loc', ()) if p != 'body')}: {err.get('msg')}"
            for err in exc.errors()[:5]
        )
        return _error_response(422, "validation_error", problems or "Invalid request.")

    @app.exception_handler(Exception)
    async def handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return _error_response(500, "internal_error", "An unexpected error occurred.")

    app.include_router(router)
    app.include_router(conversations_router)
    app.include_router(experiments_router)
    app.include_router(tts_router)
    # Outermost, so every response (including errors) carries the request ID.
    app.add_middleware(RequestContextMiddleware, max_body_bytes=settings.max_request_bytes)
    return app


app = create_app()
