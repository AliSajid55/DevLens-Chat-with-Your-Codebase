from __future__ import annotations

import logging
import time
from functools import lru_cache
from typing import List

from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import Pinecone as LangchainPinecone  # 0.0.1 API
from pinecone import Pinecone, ServerlessSpec
from google.api_core.exceptions import ResourceExhausted

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

_KNOWN_MODEL_DIMENSIONS = {
    "models/gemini-embedding-001": 3072,
    "models/gemini-embedding-2-preview": 3072,
    "models/embedding-001": 768,
    "models/text-embedding-004": 768,
}


# ── Embedding model singleton ─────────────────────────────────────────────────


def _get_preferred_embedding_models() -> list[str]:
    configured = settings.google_embedding_model.strip()
    candidates: list[str] = []

    if configured:
        candidates.append(configured)

    for model_name in settings.google_embedding_fallback_models.split(","):
        name = model_name.strip()
        if name and name not in candidates:
            candidates.append(name)

    return candidates


@lru_cache(maxsize=1)
def _list_available_embedding_models() -> tuple[str, ...]:
    try:
        import google.generativeai as genai

        genai.configure(api_key=settings.google_api_key)
        models = list(genai.list_models())
        supported = sorted(
            model.name
            for model in models
            if "embedContent"
            in (getattr(model, "supported_generation_methods", []) or [])
        )

        if not supported:
            logger.warning("No embedding-capable Gemini models are visible for this API key.")
            return tuple()

        logger.info("Visible embedding models: %s", ", ".join(supported))
        return tuple(supported)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not list Gemini models. Falling back to configured model. Error: %s", exc)
        return tuple()


@lru_cache(maxsize=1)
def resolve_embedding_model_name() -> str:
    preferred = _get_preferred_embedding_models()
    available = _list_available_embedding_models()

    if not available:
        selected = preferred[0] if preferred else settings.google_embedding_model
        logger.info("Using embedding model '%s' (model discovery unavailable).", selected)
        return selected

    for candidate in preferred:
        if candidate in available:
            logger.info("Using embedding model '%s'.", candidate)
            return candidate

    selected = available[0]
    logger.warning(
        "Configured embedding models are not visible. Falling back to first available model '%s'.",
        selected,
    )
    return selected


def resolve_embedding_dimension(model_name: str) -> int:
    dim = _KNOWN_MODEL_DIMENSIONS.get(model_name)
    if dim is None:
        logger.warning(
            "Unknown embedding model '%s' dimension. Falling back to configured embedding_dimension=%d.",
            model_name,
            settings.embedding_dimension,
        )
        return settings.embedding_dimension
    return dim


def get_embedding_model(
    model_name: str | None = None,
    task_type: str = "retrieval_document",
) -> GoogleGenerativeAIEmbeddings:
    selected_model = model_name or resolve_embedding_model_name()
    return GoogleGenerativeAIEmbeddings(
        model=selected_model,
        task_type=task_type,
        google_api_key=None,  # Reads from GOOGLE_API_KEY env var
        client=None,
        client_options=None,
        transport=None,
        request_options=None,
    )


# ── Pinecone index management ─────────────────────────────────────────────────

def get_pinecone_client() -> Pinecone:
    
    return Pinecone(api_key=settings.pinecone_api_key)


def _wait_for_index_ready(pc: Pinecone, index_name: str) -> None:
    deadline = time.time() + 60
    while time.time() < deadline:
        status = pc.describe_index(index_name).status
        if status.get("ready"):
            logger.info("Pinecone index '%s' is ready.", index_name)
            return
        time.sleep(2)
    raise TimeoutError(f"Pinecone index '{index_name}' did not become ready in 60 s.")


def ensure_index_exists(pc: Pinecone, expected_dimension: int) -> None:
   
    index_name = settings.pinecone_index_name
    existing = [idx.name for idx in pc.list_indexes()]

    if index_name not in existing:
        logger.info("Creating Pinecone index '%s' …", index_name)
        pc.create_index(
            name=index_name,
            dimension=expected_dimension,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=settings.pinecone_cloud,
                region=settings.pinecone_region,
            ),
        )
        _wait_for_index_ready(pc, index_name)
    else:
        desc = pc.describe_index(index_name)
        current_dimension = getattr(desc, "dimension", None)

        if current_dimension != expected_dimension:
            msg = (
                f"Pinecone index '{index_name}' dimension mismatch: "
                f"index={current_dimension}, expected={expected_dimension}."
            )
            if settings.pinecone_recreate_index_on_dimension_mismatch:
                logger.warning("%s Recreating index as configured.", msg)
                pc.delete_index(index_name)
                pc.create_index(
                    name=index_name,
                    dimension=expected_dimension,
                    metric="cosine",
                    spec=ServerlessSpec(
                        cloud=settings.pinecone_cloud,
                        region=settings.pinecone_region,
                    ),
                )
                _wait_for_index_ready(pc, index_name)
            else:
                raise ValueError(
                    msg
                    + " Set PINECONE_RECREATE_INDEX_ON_DIMENSION_MISMATCH=true "
                    + "or update EMBEDDING_DIMENSION to match your model."
                )
        else:
            logger.info("Pinecone index '%s' already exists with matching dimension %d.", index_name, expected_dimension)


# ── Upsert pipeline ───────────────────────────────────────────────────────────

def embed_and_store(
    chunks: List[Document],
    namespace: str,
) -> int:
   
    if not chunks:
        logger.warning("embed_and_store called with 0 chunks — nothing to index.")
        return 0

    model_name = resolve_embedding_model_name()
    expected_dimension = resolve_embedding_dimension(model_name)

    pc = get_pinecone_client()
    ensure_index_exists(pc, expected_dimension=expected_dimension)

    embeddings = get_embedding_model(model_name=model_name, task_type="retrieval_document")
    batch_size = settings.embedding_batch_size
    max_requests_per_minute = settings.embedding_max_requests_per_minute
    delay_between_batches = 60.0 / max_requests_per_minute  # seconds
    retry_max_attempts = settings.embedding_retry_max_attempts
    initial_retry_delay = settings.embedding_initial_retry_delay_sec

    logger.info(
        "Upserting %d chunks into namespace '%s' (batch_size=%d) …",
        len(chunks),
        namespace,
        batch_size,
    )

    total_stored = 0
    
    # Process chunks in smaller batches to respect embedding API quota
    for batch_idx in range(0, len(chunks), batch_size):
        batch_chunks = chunks[batch_idx : batch_idx + batch_size]
        batch_num = (batch_idx // batch_size) + 1
        total_batches = (len(chunks) + batch_size - 1) // batch_size

        logger.info(
            "Processing batch %d/%d (%d chunks) …",
            batch_num,
            total_batches,
            len(batch_chunks),
        )

        # Retry logic for quota-exceeded (429) errors
        for attempt in range(1, retry_max_attempts + 1):
            try:
                LangchainPinecone.from_documents(
                    documents=batch_chunks,
                    embedding=embeddings,
                    index_name=settings.pinecone_index_name,
                    namespace=namespace,
                )
                total_stored += len(batch_chunks)
                logger.info(
                    "  ✓ Batch %d stored (%d total so far).",
                    batch_num,
                    total_stored,
                )
                break  # Success; move to next batch
            except ResourceExhausted as quota_exc:
                if attempt < retry_max_attempts:
                    wait_seconds = initial_retry_delay * (2 ** (attempt - 1))
                    logger.warning(
                        "Batch %d exceeded quota (attempt %d/%d). Waiting %.1f seconds …",
                        batch_num,
                        attempt,
                        retry_max_attempts,
                        wait_seconds,
                    )
                    time.sleep(wait_seconds)
                else:
                    logger.error(
                        "Batch %d failed after %d retries: %s",
                        batch_num,
                        retry_max_attempts,
                        str(quota_exc),
                    )
                    raise
            except Exception as exc:
                logger.error(
                    "Unexpected error processing batch %d: %s",
                    batch_num,
                    exc,
                )
                raise

        # Rate limit: delay before next batch (allows quota to refresh)
        if batch_idx + batch_size < len(chunks):
            logger.debug(
                "Rate limit: waiting %.2f seconds before next batch …",
                delay_between_batches,
            )
            time.sleep(delay_between_batches)

    logger.info("Upsert complete — %d chunks stored.", total_stored)
    return total_stored


def get_vector_store(namespace: str) -> LangchainPinecone:
    model_name = resolve_embedding_model_name()
    expected_dimension = resolve_embedding_dimension(model_name)

    pc = get_pinecone_client()
    ensure_index_exists(pc, expected_dimension=expected_dimension)
    embeddings = get_embedding_model(model_name=model_name, task_type="retrieval_query")

    return LangchainPinecone.from_existing_index(
        index_name=settings.pinecone_index_name,
        embedding=embeddings,
        namespace=namespace,
    )