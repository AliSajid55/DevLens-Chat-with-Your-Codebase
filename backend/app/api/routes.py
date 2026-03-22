from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import AsyncGenerator

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse
from sse_starlette.sse import EventSourceResponse

from app.core.rag_pipeline import answer_question, index_repository
from app.schema import (
    AskQuestionRequest,
    AskQuestionResponse,
    IndexingStatus,
    LoadRepoRequest,
    LoadRepoResponse,
    SourceReference,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["DevLens"])


def _validate_namespace_or_raise(namespace: str) -> str:
    value = namespace.strip()
    if value.lower() in {"string", "namespace", "default"}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "Invalid namespace placeholder. Use the namespace returned by /load-repo "
                "(for example: owner_repo-<hash>)."
            ),
        )

    if "://" in value.lower() or value.lower().startswith("http"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Namespace cannot be a URL. Use the namespace returned by /load-repo.",
        )

    if not re.fullmatch(r"[A-Za-z0-9_-]{3,64}", value):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "Invalid namespace format. Allowed characters: letters, numbers, '_' and '-'; "
                "length 3-64."
            ),
        )

    return value

# ── POST /load-repo ───────────────────────────────────────────────────────────

@router.post(
    "/load-repo",
    response_model=LoadRepoResponse,
    status_code=status.HTTP_200_OK,
    summary="Index a GitHub repository",
    description=(
        "Clone a public GitHub repository, split its source files into chunks, "
        "generate Google embeddings, and store them in Pinecone. "
        "Returns the namespace to use in subsequent /ask-question calls."
    ),
)
async def load_repo(body: LoadRepoRequest) -> LoadRepoResponse:
    """
    Indexing can take 30–120 s for large repos.
    The endpoint is synchronous but runs the blocking pipeline in a thread pool
    via asyncio.to_thread so it doesn't block the event loop.
    """
    logger.info("POST /load-repo  url=%s  branch=%s", body.repo_url, body.branch)

    try:
        namespace, repo_name, total_chunks = await asyncio.to_thread(
            index_repository,
            str(body.repo_url),
            body.branch or "main",
        )
    except ValueError as exc:
        # Raised when the repo contains no indexable files
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        # Raised when git clone fails (private repo, bad URL, network error)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected error during repo indexing: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="An unexpected error occurred while indexing the repository. "
                   "Please check the server logs.",
        ) from exc

    return LoadRepoResponse(
        status=IndexingStatus.READY,
        namespace=namespace,
        repo_name=repo_name,
        total_chunks=total_chunks,
        message=(
            f"Repository '{repo_name}' indexed successfully. "
            f"{total_chunks} code chunks are ready for querying."
        ),
    )


# ── POST /ask-question (streaming via SSE) ───────────────────────────────────

@router.post(
    "/ask-question",
    summary="Ask a question about the indexed codebase",
    description=(
        "Send a natural-language question and the Pinecone namespace returned by "
        "/load-repo. The endpoint streams the Gemini response token-by-token via "
        "Server-Sent Events (SSE). A final 'sources' event carries the JSON-encoded "
        "SourceReference list."
    ),
)
async def ask_question(body: AskQuestionRequest) -> EventSourceResponse:
    namespace = _validate_namespace_or_raise(body.namespace)

    logger.info(
        "POST /ask-question  namespace=%s  question='%s…'",
        namespace,
        body.question[:60],
    )

    async def event_generator() -> AsyncGenerator[dict, None]:
        try:
            # answer_question is blocking (Gemini HTTP call); run in thread pool
            answer, references = await asyncio.to_thread(
                answer_question,
                body.question,
                namespace,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Error during answer generation: %s", exc)
            yield {
                "event": "error",
                "data": json.dumps(
                    {"detail": "Failed to generate an answer. Please try again."}
                ),
            }
            return

        # Stream answer text word-by-word for the typewriter effect
        words = answer.split(" ")
        for i, word in enumerate(words):
            chunk = word if i == 0 else f" {word}"
            yield {"event": "token", "data": chunk}
            # Small delay preserves the typewriter feel without blocking
            await asyncio.sleep(0.01)

        # Send the structured source references as a single JSON event
        sources_payload = [ref.model_dump() for ref in references]
        yield {"event": "sources", "data": json.dumps(sources_payload)}

        # Signal that the stream is complete
        yield {"event": "done", "data": "[DONE]"}

    return EventSourceResponse(event_generator())


# ── POST /ask-question-json (non-streaming JSON) ────────────────────────────

@router.post(
    "/ask-question-json",
    response_model=AskQuestionResponse,
    summary="Ask a question (non-streaming JSON)",
    description=(
        "Same request body as POST /ask-question, but returns a single JSON response "
        "instead of Server-Sent Events."
    ),
)
async def ask_question_json(body: AskQuestionRequest) -> AskQuestionResponse:
    namespace = _validate_namespace_or_raise(body.namespace)

    logger.info(
        "POST /ask-question-json  namespace=%s  question='%s…'",
        namespace,
        body.question[:60],
    )

    try:
        answer, references = await asyncio.to_thread(
            answer_question,
            body.question,
            namespace,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Error during non-streaming answer generation: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to generate an answer.",
        ) from exc

    return AskQuestionResponse(
        answer=answer,
        sources=references,
        namespace=namespace,
    )


# ── GET /ask-question (non-streaming fallback) ───────────────────────────────

@router.get(
    "/ask-question",
    response_model=AskQuestionResponse,
    summary="Ask a question (non-streaming JSON fallback)",
    description=(
        "Same as POST /ask-question but returns a single JSON response. "
        "Useful for testing and for clients that don't support SSE."
    ),
)
async def ask_question_sync(question: str, namespace: str) -> AskQuestionResponse:
    """Non-streaming version — useful for Swagger testing and simple clients."""
    logger.info(
        "GET /ask-question  namespace=%s  question='%s…'",
        namespace,
        question[:60],
    )

    if not question or len(question) < 3:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="'question' must be at least 3 characters long.",
        )

    namespace = _validate_namespace_or_raise(namespace)

    try:
        answer, references = await asyncio.to_thread(
            answer_question, question, namespace
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to generate an answer.",
        ) from exc

    return AskQuestionResponse(
        answer=answer,
        sources=references,
        namespace=namespace,
    )