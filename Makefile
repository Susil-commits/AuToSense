.PHONY: help up down db-logs setup etl etl-load dev api frontend test lint

UV ?= uv
PY ?= $(UV) run --directory backend python
NPM ?= npm --prefix frontend

help:
	@echo "AutoSense AI — Slice 1 targets"
	@echo "  make up        Start Postgres 16 + pgvector via Docker Compose"
	@echo "  make down      Stop Docker Compose services"
	@echo "  make setup     Install Python (uv) and frontend (npm) dependencies"
	@echo "  make etl       Download FD001, run Bronze/Silver/Gold ETL, and load Postgres"
	@echo "  make etl-only  Run ETL without loading Postgres"
	@echo "  make api       Start FastAPI dev server on :8000"
	@echo "  make frontend  Start Vite React dev server on :5173"
	@echo "  make dev       Run FastAPI and Vite dev servers together"
	@echo "  make test      Run backend pytest and frontend build check"
	@echo "  make lint      Run ruff and frontend eslint/tsc"

up:
	docker compose up -d postgres

down:
	docker compose down

db-logs:
	docker compose logs -f postgres

setup:
	$(UV) sync --directory backend
	$(NPM) install

etl-only:
	$(PY) -m etl.download_cmapss
	$(PY) -m etl.pipeline

etl: etl-only
	$(PY) -m etl.load_db

api:
	$(UV) run --directory backend uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

frontend:
	$(NPM) run dev

dev:
	$(MAKE) -j2 api frontend

test:
	$(UV) run --directory backend pytest -v
	$(NPM) run build

lint:
	$(UV) run --directory backend ruff check .
	$(NPM) run lint
