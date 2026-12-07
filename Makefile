# Argus Phase 1 One-Command Helpers
.PHONY: test lint demo compose-check ui-build

test:
	uv run pytest

lint:
	uv run ruff check platform tests scripts

demo:
	uv run python scripts/run_demo.py

compose-check:
	docker compose --env-file .env.example -f deploy/docker-compose.yml config -q

ui-build:
	cd platform/ui && npm ci && npm run build
