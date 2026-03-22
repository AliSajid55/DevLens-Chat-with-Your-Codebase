from __future__ import annotations

from functools import lru_cache
import logging
from typing import List, Tuple

from pydantic.v1 import SecretStr
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI

from app.core.config import get_settings
from app.helpers import sanitize_namespace, repo_namespace
from app.schema import SourceReference
from app.services.embeddings import embed_and_store
from app.services.repo_loader import RepoLoader
from app.services.retriever import CodeRetriever

logger = logging.getLogger(__name__)
settings = get_settings()


# ── Text splitter ─────────────────────────────────────────────────────────────

def _build_splitter() -> RecursiveCharacterTextSplitter:
   
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=[
            "\n\nclass ",      # Python/JS class definitions
            "\n\ndef ",        # Python functions
            "\n\nasync def ",
            "\nfunction ",     # JS functions
            "\n\n",            # Blank lines (paragraph boundary)
            "\n",
            " ",
            "",
        ],
        length_function=len,
        is_separator_regex=False,
    )

# ── LLM ───────────────────────────────────────────────────────────────────────

def _preferred_chat_models() -> list[str]:
    candidates: list[str] = []
    configured = settings.google_chat_model.strip()
    if configured:
        candidates.append(configured)

    for model_name in settings.google_chat_fallback_models.split(","):
        name = model_name.strip()
        if name and name not in candidates:
            candidates.append(name)

    return candidates


@lru_cache(maxsize=1)
def _available_chat_models() -> tuple[str, ...]:
    try:
        import google.generativeai as genai

        genai.configure(api_key=settings.google_api_key)
        models = list(genai.list_models())
        supported = sorted(
            model.name
            for model in models
            if "generateContent"
            in (getattr(model, "supported_generation_methods", []) or [])
        )

        if supported:
            logger.info("Visible chat models: %s", ", ".join(supported[:8]))

        return tuple(supported)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not discover chat models. Falling back to configured model. Error: %s", exc)
        return tuple()


@lru_cache(maxsize=1)
def resolve_chat_model_name() -> str:
    preferred = _preferred_chat_models()
    available = _available_chat_models()

    if not available:
        chosen = preferred[0] if preferred else settings.google_chat_model
        logger.info("Using chat model '%s' (model discovery unavailable).", chosen)
        return chosen

    for candidate in preferred:
        if candidate in available:
            logger.info("Using chat model '%s'.", candidate)
            return candidate

    chosen = available[0]
    logger.warning(
        "Configured chat models are not visible. Falling back to first available model '%s'.",
        chosen,
    )
    return chosen

def _build_llm() -> ChatGoogleGenerativeAI:
    """Return a configured chat model that is visible for the current API key."""
    return ChatGoogleGenerativeAI(
        model=resolve_chat_model_name(),
        google_api_key=SecretStr(settings.google_api_key),
        temperature=0.2,
        max_output_tokens=2048,
        client_options=None,
        transport=None,
        additional_headers=None,
        client=None,
        async_client=None,
    )


# ── Prompt builder ────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are DevLens, an expert developer assistant with full access to a code repository.
Answer the user's question using ONLY the code context provided below.
If the answer is not in the context, say so honestly — do not hallucinate.

Guidelines:
- Always cite the exact file path (e.g. `app/database.py`) and line numbers when referencing code.
- Format code blocks with triple backticks and the appropriate language tag.
- Be concise but complete.
- If multiple files are relevant, mention all of them.
"""

def _build_prompt(question: str, chunks: List[Document]) -> str:
   
    context_blocks: List[str] = []
    for i, doc in enumerate(chunks, start=1):
        meta = doc.metadata
        file_path = meta.get("file_path", "unknown")
        start = meta.get("start_line", "?")
        end = meta.get("end_line", "?")

        context_blocks.append(
            f"[Chunk {i}] File: {file_path}  Lines: {start}–{end}\n"
            f"```\n{doc.page_content}\n```"
        )

    context = "\n\n".join(context_blocks)
    return (
        f"{_SYSTEM_PROMPT}\n\n"
        f"=== REPOSITORY CONTEXT ===\n{context}\n"
        f"=== END CONTEXT ===\n\n"
        f"Question: {question}"
    )

# ── Public pipeline functions ─────────────────────────────────────────────────

def index_repository(repo_url: str, branch: str = "main") -> Tuple[str, str, int]:
   
    loader = RepoLoader(repo_url=repo_url, branch=branch)
    namespace = loader.namespace
    repo_name = loader.repo_name

    logger.info("=== Starting indexing pipeline for '%s' ===", repo_name)

    # Step 1 – Load documents from the cloned repo
    documents = loader.load()
    if not documents:
        raise ValueError(
            f"No indexable files found in repository '{repo_url}'. "
            "Ensure the repo is public and contains supported file types."
        )

    # Step 2 – Chunk documents
    splitter = _build_splitter()
    chunks = splitter.split_documents(documents)
    logger.info("Split %d files into %d chunks.", len(documents), len(chunks))

    # Step 3 – Embed + store
    total_stored = embed_and_store(chunks=chunks, namespace=namespace)

    # Step 4 – Clean up local clone (vectors are now in Pinecone)
    loader.cleanup()

    logger.info("=== Indexing complete: %d chunks in namespace '%s' ===", total_stored, namespace)
    return namespace, repo_name, total_stored


def answer_question(question: str, namespace: str) -> Tuple[str, List[SourceReference]]:
    
    logger.info("=== Answering question (namespace: '%s') ===", namespace)

    # Step 1 – Retrieve relevant code chunks
    retriever = CodeRetriever(namespace=namespace)
    raw_docs, references = retriever.retrieve(question)

    if not raw_docs:
        return (
            "I couldn't find any relevant code for that question. "
            "Please ensure the repository has been indexed via /load-repo first.",
            [],
        )

    # Step 2 – Build the grounded prompt
    prompt = _build_prompt(question=question, chunks=raw_docs)

    # Step 3 – Call Gemini
    llm = _build_llm()
    logger.info("Sending prompt to Gemini (%d chars) …", len(prompt))
    response = llm.invoke(prompt)

    answer_text = response.content
    if isinstance(answer_text, list):
        answer_text = "\n".join(str(x) for x in answer_text)
    elif not isinstance(answer_text, str):
        answer_text = str(answer_text)
    
    logger.info("Gemini responded (%d chars).", len(answer_text))

    return answer_text, references