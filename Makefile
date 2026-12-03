PYTHON ?= python3
VENV_PYTHON := .venv/bin/python

.PHONY: setup test dev kb-index health lint eval report demo

setup:
	$(PYTHON) scripts/setup.py

test:
	PYTHONPATH=backend $(VENV_PYTHON) -m neuroroute.cli test

dev:
	PYTHONPATH=backend $(VENV_PYTHON) -m neuroroute.cli dev

kb-index:
	PYTHONPATH=backend $(VENV_PYTHON) -m neuroroute.cli kb-index

health:
	PYTHONPATH=backend $(VENV_PYTHON) -m neuroroute.cli health

lint:
	PYTHONPATH=backend $(VENV_PYTHON) -m ruff check backend scripts

eval:
	PYTHONPATH=backend $(VENV_PYTHON) -m neuroroute.cli eval --split val --mock

report:
	PYTHONPATH=backend $(VENV_PYTHON) -m neuroroute.cli report --split val

demo: kb-index health
	@echo "NeuroRoute demo ready. Start backend: 'make dev' (http://127.0.0.1:8000) and frontend: 'cd frontend && npm run dev' (http://127.0.0.1:5173)."
