PYTHON ?= python3
VENV_PYTHON ?= .venv/bin/python
VENV_PYTEST ?= .venv/bin/pytest
VENV_RUFF ?= .venv/bin/ruff
SYNTHEA_JAR ?= synthea/synthea-with-dependencies.jar
SYNTHEA_OUT ?= synthea/output_smoke

.PHONY: help test lint verify synthea

help:
	@printf "Targets:\n"
	@printf "  make synthea  - generate a small Synthea sample into %s\n" "$(SYNTHEA_OUT)"
	@printf "  make lint     - run Ruff on src/ and tests/\n"
	@printf "  make test     - run the focused pytest suite in .venv\n"
	@printf "  make verify   - run lint and test\n"

synthea:
	java -jar $(SYNTHEA_JAR) -p 100 -o $(SYNTHEA_OUT)

lint:
	$(VENV_RUFF) check src tests

test:
	$(VENV_PYTEST) -q tests/test_service_contract.py tests/test_pipeline_artifacts.py

verify: lint test
