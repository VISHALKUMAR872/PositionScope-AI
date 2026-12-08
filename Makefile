.PHONY: help test lint reproduce

PYTHON ?= python3
PYTHONPATH := src

help:
	@echo "PositionScope AI — Reproducible Research Targets"
	@echo "  make test       Run full unit & integration test suite (pytest)"
	@echo "  make lint       Run ruff lint and mypy static type checks"
	@echo "  make reproduce  Run deterministic end-to-end mock verification & syntax audit"

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest -v

lint:
	ruff check src tests app.py pages
	mypy src/positionscope --ignore-missing-imports

reproduce:
	$(PYTHON) -m compileall -q app.py pages scripts src tests
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest -v -k "v14 or v17 or v18"
