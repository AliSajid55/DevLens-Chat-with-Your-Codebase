# DevLens – Developer Makefile
# Usage: make <target>

.PHONY: help dev backend frontend build up down logs lint test clean

help:        ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

# ── Local development ─────────────────────────────────────────────────────────

backend:     ## Run FastAPI with hot-reload (requires local venv)
	cd backend && uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

frontend:    ## Run Next.js dev server
	cd frontend && npm run dev

# ── Docker ────────────────────────────────────────────────────────────────────

build:       ## Build all Docker images
	docker compose build

up:          ## Start full stack in detached mode
	docker compose up -d

down:        ## Stop and remove containers
	docker compose down

logs:        ## Tail backend logs
	docker compose logs -f backend

# ── Code quality ──────────────────────────────────────────────────────────────

lint:        ## Lint backend with ruff
	cd backend && ruff check app/

format:      ## Auto-format backend with ruff
	cd backend && ruff format app/

test:        ## Run backend tests with pytest
	cd backend && pytest tests/ -v --tb=short

# ── Setup ─────────────────────────────────────────────────────────────────────

install:     ## Install backend dependencies in a virtual env
	cd backend && python -m venv .venv && .venv/bin/pip install -r requirements.txt

clean:       ## Remove __pycache__, .pyc files, cloned repos
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf /tmp/devlens_repos