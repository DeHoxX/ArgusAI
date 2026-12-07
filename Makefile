# Argus Phase 2 Local-Only Commands
.PHONY: install test lint run ui-build eval

install:
	uv sync --extra dev
	cd platform/ui && npm install && npm run build

test:
	uv run pytest -v

lint:
	uv run ruff check platform tests scripts evals

run:
	uv run python scripts/run_demo.py --serve

eval:
	uv run python scripts/run_eval.py

ui-build:
	cd platform/ui && npm run build
