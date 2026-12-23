.PHONY: help setup test lint paper clean

PY ?= .venv/bin/python

help:   ## Show available targets
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/'

setup:  ## Create .venv and install the package with dev + figure extras (needs uv)
	uv venv --python 3.13 .venv
	uv pip install --python .venv/bin/python -e ".[dev,figures]"

test:   ## Run the unit tests
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(PY) -m pytest -q

lint:   ## Check for unused names and import order
	$(PY) -m ruff check src tests

paper:  ## Build paper/main.pdf (needs latexmk)
	$(MAKE) -C paper

clean:  ## Remove Python caches
	find src tests scripts -name __pycache__ -type d -prune -exec rm -r {} +
	rm -rf .pytest_cache .ruff_cache
