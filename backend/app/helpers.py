from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path
from urllib.parse import urlparse

# ── Repository helpers ────────────────────────────────────────────────────────

def parse_repo_name(repo_url: str) -> str:
    
    path = urlparse(str(repo_url)).path.strip("/").removesuffix(".git")
    return path.replace("/", "_")

def repo_namespace(repo_url: str, branch: str = "main") -> str:
   
    key = f"{repo_url}#{branch}"
    digest = hashlib.sha256(key.encode()).hexdigest()[:12]
    return f"{parse_repo_name(str(repo_url))}-{digest}"


def clone_path(base_dir: str, namespace: str) -> Path:
    """Return the local filesystem path where a repo will be cloned."""
    return Path(base_dir) / namespace


def safe_remove_dir(path: Path) -> None:
    """Delete a directory tree silently; ignores missing paths."""
    shutil.rmtree(path, ignore_errors=True)

# ── Code / text helpers ───────────────────────────────────────────────────────

# File extensions considered 'code' that we want to index.
INDEXABLE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py", ".js", ".ts", ".jsx", ".tsx",
        ".java", ".go", ".rs", ".cpp", ".c", ".h",
        ".cs", ".rb", ".php", ".swift", ".kt",
        ".html", ".css", ".scss",
        ".sql", ".sh", ".bash",
        ".yaml", ".yml", ".toml", ".json",
        ".md", ".txt", ".env.example",
    }
)

# Directories that are virtually never useful in a RAG codebase index.
SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git", "node_modules", "__pycache__", ".venv", "venv",
        "dist", "build", ".next", ".nuxt", "coverage",
        ".mypy_cache", ".pytest_cache",
    }
)

def is_indexable_file(file_path: str | Path) -> bool:
  
    p = Path(file_path)

    # Skip any file inside an excluded directory
    for part in p.parts:
        if part in SKIP_DIRS:
            return False

    # Lock files (package-lock.json, poetry.lock …) are noisy
    if p.name in {"package-lock.json", "yarn.lock", "poetry.lock", "Pipfile.lock"}:
        return False

    return p.suffix.lower() in INDEXABLE_EXTENSIONS


def extract_line_numbers(metadata: dict) -> tuple[int | None, int | None]:
    
    start = metadata.get("start_line") or metadata.get("loc", {}).get("lines", {}).get("from")
    end = metadata.get("end_line") or metadata.get("loc", {}).get("lines", {}).get("to")
    return (int(start) if start else None), (int(end) if end else None)


def sanitize_namespace(text: str) -> str:
    """
    Ensure a Pinecone namespace contains only alphanumeric chars, hyphens,
    and underscores (Pinecone enforces this).
    """
    return re.sub(r"[^a-zA-Z0-9\-_]", "_", text)[:64]