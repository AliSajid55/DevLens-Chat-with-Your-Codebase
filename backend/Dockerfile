# ── Stage 1: Builder ──────────────────────────────────────────────────────────
# Install Python deps in an isolated layer so the final image stays lean.
FROM python:3.11-slim AS builder

WORKDIR /build

# Install git (needed by GitPython to clone repos at runtime)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install --prefix=/install --no-cache-dir -r requirements.txt

# ── Stage 2: Runtime ──────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

WORKDIR /app

# git must be present at runtime for GitPython clone operations
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application source
COPY app/ ./app/

# Temp directory for cloned repos (matches REPO_CLONE_DIR in .env)
RUN mkdir -p /tmp/devlens_repos

# Non-root user for security
RUN useradd -m -u 1001 devlens
USER devlens

EXPOSE 8000

# Uvicorn with 2 workers; increase in production behind a load balancer
CMD ["uvicorn", "app.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "2", \
     "--log-level", "info"]