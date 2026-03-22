from __future__ import annotations

import logging

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.core.config import get_settings
from app.schema import HealthResponse

logger = logging.getLogger(__name__)
settings = get_settings()

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description=(
        "Returns the operational status of DevLens and its downstream "
        "services (Pinecone vector store and Google Gemini)."
    ),
)
async def health_check() -> JSONResponse:
    """
    Probe Pinecone and Gemini, then return a structured health report.

    HTTP 200 always — the caller must inspect `services` for partial outages.
    """
    service_status: dict[str, str] = {}

    # ── Probe Pinecone ────────────────────────────────────────────────────────
    try:
        from pinecone import Pinecone

        pc = Pinecone(api_key=settings.pinecone_api_key)
        pc.list_indexes()
        service_status["pinecone"] = "ok"
    except Exception as exc:  # noqa: BLE001
        logger.error("Pinecone health probe failed: %s", exc)
        service_status["pinecone"] = f"error: {type(exc).__name__}"

    # ── Probe Gemini ──────────────────────────────────────────────────────────
    try:
        import google.generativeai as genai

        genai.configure(api_key=settings.google_api_key)
        # list_models() is a cheap, non-billable call
        models = list(genai.list_models())
        service_status["gemini"] = f"ok ({len(models)} models visible)"
    except Exception as exc:  # noqa: BLE001
        logger.error("Gemini health probe failed: %s", exc)
        service_status["gemini"] = f"error: {type(exc).__name__}"

    # ── Build response ────────────────────────────────────────────────────────
    overall = "ok" if all("ok" in v for v in service_status.values()) else "degraded"

    return JSONResponse(
        status_code=200,
        content=HealthResponse(
            status=overall,
            environment=settings.app_env,
            services=service_status,
        ).model_dump(),
    )