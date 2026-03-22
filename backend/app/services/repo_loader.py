from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import git
from git.exc import GitCommandError
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document

from app.core.config import get_settings
from app.helpers import (
    clone_path,
    is_indexable_file,
    parse_repo_name,
    repo_namespace,
    safe_remove_dir,
    sanitize_namespace,
)

logger = logging.getLogger(__name__)
settings = get_settings()


class RepoLoader:

    def __init__(self, repo_url: str, branch: str = "main") -> None:
        self.repo_url = str(repo_url)
        self.branch = branch
        self.repo_name = parse_repo_name(self.repo_url)
        self.namespace = sanitize_namespace(repo_namespace(self.repo_url, branch))
        self.local_path: Path = clone_path(settings.repo_clone_dir, self.namespace)

    # ── Public interface ──────────────────────────────────────────────────────

    def load(self) -> List[Document]:
       
        self._clone_or_pull()
        docs = self._load_documents()
        logger.info(
            "Loaded %d documents from '%s' (branch: %s)",
            len(docs),
            self.repo_name,
            self.branch,
        )
        return docs

    def cleanup(self) -> None:
        
        safe_remove_dir(self.local_path)
        logger.info("Cleaned up clone at %s", self.local_path)

    # ── Private helpers ───────────────────────────────────────────────────────

    def _clone_or_pull(self) -> None:
       
        if self.local_path.exists():
            logger.info("Repo already cloned at %s — pulling latest …", self.local_path)
            try:
                repo = git.Repo(self.local_path)
                repo.remotes.origin.pull()
                return
            except GitCommandError as exc:
                logger.warning("Pull failed (%s); re-cloning …", exc)
                safe_remove_dir(self.local_path)

        logger.info("Cloning %s (branch: %s) → %s", self.repo_url, self.branch, self.local_path)
        self.local_path.mkdir(parents=True, exist_ok=True)

        try:
            git.Repo.clone_from(
                self.repo_url,
                self.local_path,
                branch=self.branch,
                depth=1,          # Shallow clone — we only need the latest snapshot
                single_branch=True,
            )
        except GitCommandError as exc:
            safe_remove_dir(self.local_path)
            raise RuntimeError(
                f"Failed to clone repository '{self.repo_url}': {exc}"
            ) from exc

    def _load_documents(self) -> List[Document]:
        
        documents: List[Document] = []
        repo_root = self.local_path

        for file_path in sorted(repo_root.rglob("*")):
            if not file_path.is_file():
                continue
            if not is_indexable_file(file_path):
                continue

            relative_path = str(file_path.relative_to(repo_root))

            try:
                # TextLoader handles encoding detection; fall back to latin-1
                loader = TextLoader(str(file_path), encoding="utf-8", autodetect_encoding=True)
                raw_docs = loader.load()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping %s — could not load: %s", relative_path, exc)
                continue

            for doc in raw_docs:
                # Enrich metadata so retriever can surface source references
                doc.metadata.update(
                    {
                        "source": str(file_path),
                        "file_path": relative_path,
                        "repo_name": self.repo_name,
                        "branch": self.branch,
                    }
                )
                documents.append(doc)

        return documents