.PHONY: install install-ml lint format test cov api ui cli up down benchmark smoke clean
PY ?= python
SWEEP ?= configs/sweeps/e1_chunking.yaml

install:            ## core + dev dependencies
	$(PY) -m pip install -r requirements-dev.txt && pre-commit install

install-ml:         ## open embedders, re-ranker, fine-tuning, BertViz
	$(PY) -m pip install -r requirements-ml.txt

lint:
	ruff check . && ruff format --check .

format:
	ruff check . --fix && ruff format .

test:
	$(PY) -m pytest -q

cov:
	$(PY) -m pytest --cov --cov-report=term-missing

api:
	uvicorn app.api.main:app --reload --port 8000

ui:
	streamlit run ui/Home.py

up:
	docker compose up --build

down:
	docker compose down

benchmark:          ## make benchmark SWEEP=configs/sweeps/e4_hybrid.yaml [ARGS=--skip-judge]
	$(PY) -m eval.run_benchmark --sweep $(SWEEP) $(ARGS)

smoke:              ## no API key needed: offline sweep over ingested docs
	$(PY) -m eval.run_benchmark --sweep configs/sweeps/smoke_offline.yaml --skip-judge $(ARGS)

clean:
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov **/__pycache__
