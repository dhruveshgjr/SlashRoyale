.PHONY: setup smoke env test check clean

setup:
	uv venv && uv pip install -e ".[dev]"

env:
	.venv/bin/python scripts/check_env.py

smoke:
	.venv/bin/python scripts/smoke_test.py

test:
	.venv/bin/python -m pytest -q

check: test smoke

clean:
	find . -name __pycache__ -type d -not -path "./.venv/*" -exec rm -rf {} + 2>/dev/null || true
