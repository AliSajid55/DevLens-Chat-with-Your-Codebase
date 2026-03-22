from __future__ import annotations

from enum import Enum
import re
from typing import List, Optional
from pydantic import BaseModel, HttpUrl, Field, field_validator

# ── Shared primitives ─────────────────────────────────────────────────────────

class IndexingStatus(str, Enum):
    PENDING = "pending"
    CLONING = "cloning"
    INDEXING = "indexing"
    READY = "ready"
    FAILED = "failed"

# ── /load-repo ────────────────────────────────────────────────────────────────

class LoadRepoRequest(BaseModel):

    repo_url: HttpUrl = Field(
        ...,
        examples=["https://github.com/tiangolo/fastapi"],
        description="Public GitHub repository URL to clone and index.",
    )
    branch: Optional[str] = Field(
        default="main",
        description="Branch to clone. Defaults to 'main'.",
    )

class LoadRepoResponse(BaseModel):

    status: IndexingStatus
    namespace: str = Field(
        ...,
        description="Pinecone namespace that stores this repo's vectors.",
    )
    repo_name: str
    total_chunks: int = Field(
        description="Number of code chunks embedded and stored in Pinecone.",
    )
    message: str

# ── /ask-question ─────────────────────────────────────────────────────────────

class AskQuestionRequest(BaseModel):
    """Body sent by the frontend chat interface."""

    question: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        examples=["Where is the database connection handled?"],
    )
    namespace: str = Field(
        ...,
        min_length=3,
        max_length=64,
        description="Pinecone namespace returned by /load-repo.",
    )

    @field_validator("namespace")
    @classmethod
    def validate_namespace(cls, value: str) -> str:
        cleaned = value.strip()
        lowered = cleaned.lower()

        # Common Swagger/examples placeholders that are not real namespaces.
        if lowered in {"string", "namespace", "default"}:
            raise ValueError(
                "Invalid namespace placeholder. First call /load-repo and use the returned namespace value."
            )

        if "://" in lowered or lowered.startswith("http"):
            raise ValueError(
                "Namespace cannot be a URL. Use the namespace returned by /load-repo."
            )

        if not re.fullmatch(r"[A-Za-z0-9_-]{3,64}", cleaned):
            raise ValueError(
                "Invalid namespace format. Allowed characters: letters, numbers, '_' and '-'; length 3-64."
            )

        return cleaned

class SourceReference(BaseModel):
    """A single code chunk retrieved from Pinecone, attached to an answer."""

    file_path: str
    start_line: Optional[int] = None
    end_line: Optional[int] = None
    snippet: str = Field(description="The raw code excerpt for this reference.")


class AskQuestionResponse(BaseModel):
    """Full response from the RAG pipeline."""

    answer: str
    sources: List[SourceReference] = Field(
        default_factory=list,
        description="Top retrieved code chunks that informed the answer.",
    )
    namespace: str

# ── Health ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str = "ok"
    environment: str
    version: str = "1.0.0"
    services: dict = Field(
        default_factory=dict,
        description="Connectivity status of downstream services (Pinecone, Gemini).",
    )