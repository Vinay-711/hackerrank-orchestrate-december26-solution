PYTHON ?= ../.venv/bin/python
export PYTHONDONTWRITEBYTECODE = 1
export HYPOTHESIS_STORAGE_DIRECTORY = $(abspath ../.venv/hypothesis)
export RUFF_CACHE_DIR = $(abspath ../.venv/ruff_cache)
export PYTEST_ADDOPTS = -p no:cacheprovider -W error

.PHONY: test unit integration samples verify audit lint
test:
	$(PYTHON) -m pytest -q tests
unit:
	$(PYTHON) -m pytest -q tests --ignore=tests/test_integration.py --ignore=tests/test_samples.py
integration:
	$(PYTHON) -m pytest -q tests/test_integration.py
samples:
	$(PYTHON) -m audit.samples
	$(PYTHON) -m pytest -q tests/test_samples.py
verify:
	$(PYTHON) -m audit.coverage
	$(PYTHON) -m audit.reference
	$(PYTHON) -m pytest -q tests/test_samples.py tests/test_math.py
audit:
	$(PYTHON) -m audit.reports
lint:
	$(PYTHON) -m ruff check campaign audit tests
	$(PYTHON) -m ruff format --check campaign audit tests

.PHONY: ai-test media validate-config pilot-dry phase5a
ai-test:
	$(PYTHON) -m pytest -q tests/test_ai*.py
media:
	$(PYTHON) -m audit.media
validate-config:
	$(PYTHON) -m audit.pilot --validate
pilot-dry:
	$(PYTHON) -m audit.pilot
phase5a:
	$(PYTHON) -m audit.benchmark
	$(PYTHON) -m audit.ai_reports
