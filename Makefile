.PHONY: help install test test-all test-integration test-live lint fmt typecheck run up up-lean down logs clean

UV := uv

help:
	@echo "install          Create .venv and install all dependencies"
	@echo "test             Unit + generator tests (offline, no DB, no network)"
	@echo "test-all         Also run slow full-size generation tests"
	@echo "test-integration Database tests (testcontainers PostgreSQL)"
	@echo "test-live        Real Vertex AI round-trips (needs credentials)"
	@echo "lint / fmt       Ruff check / format"
	@echo "typecheck        mypy"
	@echo "run              Streamlit on the host (needs a reachable PostgreSQL)"
	@echo "up               Full docker stack: app + postgres + langfuse"
	@echo "up-lean          Just app + postgres (fast; no tracing backend)"
	@echo "down             Stop the stack"
	@echo "clean            Remove caches and build artifacts"

install:
	$(UV) python install 3.12
	$(UV) sync --extra dev

test:
	$(UV) run pytest

test-all:
	$(UV) run pytest -m "not live and not integration or slow"

test-integration:
	$(UV) run pytest -m integration

test-live:
	$(UV) run pytest -m live

lint:
	$(UV) run ruff check app tests

fmt:
	$(UV) run ruff format app tests
	$(UV) run ruff check --fix app tests

typecheck:
	$(UV) run mypy app

run:
	$(UV) run streamlit run app/main.py

up:
	docker compose up -d --build

up-lean:
	docker compose up -d --build app postgres

down:
	docker compose down

logs:
	docker compose logs -f app

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage dist build
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
