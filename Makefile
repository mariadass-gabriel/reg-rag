PY ?= .venv/bin/python
export PYTHONPATH := src

.PHONY: setup ingest index questions eval-retrieval eval-answers eval
.PHONY: train-lora eval-lora eval-agent compare-agents serve test lint docker

setup:
	python3 -m uv venv --python 3.12 .venv
	python3 -m uv pip install --python $(PY) -e ".[mlx,dev]"

ingest:
	$(PY) -m regrag.ingestion.pipeline

index:
	$(PY) -m regrag.retrieval.build

questions:
	$(PY) -m regrag.evaluation.evalset

eval-retrieval:
	$(PY) -m regrag.evaluation.retrieval_eval A,B,C

eval-answers:
	$(PY) -m regrag.evaluation.answer_eval all A,C

eval: eval-retrieval eval-answers

train-lora:
	$(PY) -m regrag.lora.pipeline

eval-lora:
	$(PY) -m regrag.lora.evaluate

eval-agent:
	$(PY) -m regrag.agent.evaluate

compare-agents:
	$(PY) -m regrag.agent.compare

serve:
	$(PY) -m uvicorn regrag.api.app:default_app --factory --host 0.0.0.0 --port 8000

test:
	$(PY) -m pytest -q

test-local:
	REGRAG_LOCAL_TESTS=1 HF_HUB_OFFLINE=1 $(PY) -m pytest -q tests/test_regression.py

lint:
	$(PY) -m ruff check src tests scripts
	$(PY) scripts/check_style.py

docker:
	docker build -f docker/Dockerfile -t reg-rag:latest .
