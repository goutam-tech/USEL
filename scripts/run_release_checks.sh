#!/usr/bin/env bash
# Run the full quality gate used before tagging a release.
set -euo pipefail

echo "Checking version consistency..."
uv run python scripts/check_version.py

echo "Running Ruff..."
uv run ruff check .

echo "Running Black (check mode)..."
uv run black --check .

echo "Running MyPy..."
uv run mypy src

echo "Running pytest with coverage..."
uv run pytest --cov=usel --cov-report=term-missing

echo "All release checks passed."
