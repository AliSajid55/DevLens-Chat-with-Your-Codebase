from __future__ import annotations

import logging
import sys

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from app.api.health import router as health_router
from app.api.routes import router as api_router
from app.core.config import get_settings

settings = get_settings()

# ── Structured Logging Setup ──────────────────────────────────────────────────

def _configure_logging() -> None:
    
    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)

    shared_processors = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
    ]

    if settings.app_env == "production":
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=True)

    structlog.configure(
        processors=shared_processors + [renderer],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
    )

    # Keep stdlib logging working (for libraries that use it directly)
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=log_level,
    )

_configure_logging()
logger = logging.getLogger(__name__)

# ── FastAPI App Factory ───────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title="DevLens API",
        description=(
            "AI-powered developer assistant that lets you chat with any GitHub "
            "codebase using a RAG pipeline backed by Google Gemini and Pinecone."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # ── CORS ──────────────────────────────────────────────────────────────────
    
    allowed_origins = (
        ["*"]
        if settings.app_env == "development"
        else ["https://your-production-domain.com"]
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    # ── Routers ───────────────────────────────────────────────────────────────
    app.include_router(health_router)                        # GET  /health
    app.include_router(api_router, prefix="/api/v1")         # POST /api/v1/load-repo
                                                             # POST /api/v1/ask-question

    # ── Root redirect → Swagger ───────────────────────────────────────────────
    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    # ── Startup / shutdown hooks ──────────────────────────────────────────────
    @app.on_event("startup")
    async def on_startup() -> None:
        logger.info(
            "DevLens API starting | env=%s | host=%s | port=%s",
            settings.app_env,
            settings.app_host,
            settings.app_port,
        )

    @app.on_event("shutdown")
    async def on_shutdown() -> None:
        logger.info("DevLens API shutting down.")

    return app


app = create_app()