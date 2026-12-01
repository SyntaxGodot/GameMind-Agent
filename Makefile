.PHONY: help install install-dev test lint format typecheck eval clean

help:
	@echo "Available commands:"
	@echo "  make install       Install runtime dependencies"
	@echo "  make install-dev   Install development dependencies"
	@echo "  make test          Run the test suite"
	@echo "  make lint          Run ruff and mypy"
	@echo "  make format        Format code with ruff"
	@echo "  make eval          Run the evaluation harness"
	@echo "  make clean         Remove build artifacts and caches"

install:
	pip install -r requirements.txt
	pip install -e .

install-dev:
	pip install -r requirements-dev.txt
	pip install -e .
	pre-commit install

test:
	pytest

lint:
	ruff check gga_agent scripts tests
	mypy gga_agent

format:
	ruff format gga_agent scripts tests
	ruff check gga_agent scripts tests --fix

eval:
	gga-eval --config configs/eval.yaml

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache
	rm -rf runs/
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.py[co]" -delete