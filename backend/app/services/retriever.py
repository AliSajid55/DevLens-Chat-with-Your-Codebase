from __future__ import annotations

import logging
from typing import List, Tuple

from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.core.config import get_settings
from app.helpers import extract_line_numbers
from app.schema import SourceReference
from app.services.embeddings import get_vector_store, resolve_embedding_model_name

logger = logging.getLogger(__name__)
settings = get_settings()


class CodeRetriever:

    def __init__(self, namespace: str, top_k: int | None = None) -> None:
        self.namespace = namespace
        self.top_k = top_k or settings.top_k_results
        self._vector_store = get_vector_store(namespace)

    # ── Public interface ──────────────────────────────────────────────────────

    def retrieve(
        self, question: str
    ) -> Tuple[List[Document], List[SourceReference]]:
        
        logger.info(
            "Retrieving top-%d chunks for question: '%s…' (namespace: %s)",
            self.top_k,
            question[:60],
            self.namespace,
        )

        # similarity_search_with_score returns (Document, score) pairs
        results: List[Tuple[Document, float]] = (
            self._vector_store.similarity_search_with_score(
                query=question,
                k=self.top_k,
            )
        )

        if not results:
            logger.warning("No chunks found for namespace '%s'.", self.namespace)
            return [], []

        raw_docs: List[Document] = []
        references: List[SourceReference] = []

        for doc, score in results:
            logger.debug(
                "  score=%.4f  file=%s",
                score,
                doc.metadata.get("file_path", "unknown"),
            )
            raw_docs.append(doc)

            start_line, end_line = extract_line_numbers(doc.metadata)
            references.append(
                SourceReference(
                    file_path=doc.metadata.get("file_path", "unknown"),
                    start_line=start_line,
                    end_line=end_line,
                    snippet=doc.page_content[:500],   # truncate for the response body
                )
            )

        return raw_docs, references

    # ── Convenience: query embedding (for /ask-question streaming) ────────────

    @staticmethod
    def get_query_embedder() -> GoogleGenerativeAIEmbeddings:
        return GoogleGenerativeAIEmbeddings(
            model=resolve_embedding_model_name(),
            google_api_key=None,  # Reads from GOOGLE_API_KEY env var
            task_type="retrieval_query",
            client=None,
            client_options=None,
            transport=None,
            request_options=None,
        )