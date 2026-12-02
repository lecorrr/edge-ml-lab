# One command per job. CI runs `make check` on every push, so green here means green there.

MODEL_DIR := firmware/esp32s3/main/model

.PHONY: check lint types test data study smoke

check: lint types test

lint:
	uv run ruff format --check src tests
	uv run ruff check src tests

types:
	uv run mypy

test:
	uv run pytest --cov=edgeml --cov-report=term-missing:skip-covered

# SKAB at a pinned commit, every file checked against its SHA-256.
data:
	uv run edgeml sensors fetch

# The full sensors study: three seeds, every stage. About 1.5 hours on 2 CPU cores.
study: data
	uv run edgeml sensors study --export $(MODEL_DIR)

# The same pipeline, one seed and two epochs: proves every stage runs, measures nothing.
smoke: data
	uv run edgeml sensors study --seeds 0 --epochs 2 --runs build/runs --export $(MODEL_DIR)
