PYTHON ?= python

.PHONY: install lint test run smoke-ollama bench-engine bench-analyzer bench-ablation bench-adversarial bench-judge plots

install:
	$(PYTHON) -m pip install -r requirements.txt -r requirements-dev.txt

lint:
	ruff check .

test:
	pytest -v

run:
	$(PYTHON) -m uvicorn src.server:app --reload

smoke-ollama:
	$(PYTHON) -m src.llm_agent --smoke-test

bench-engine:
	$(PYTHON) eval/run_benchmark.py --engine-only

bench-analyzer:
	$(PYTHON) eval/run_benchmark.py --analyzer

bench-ablation:
	$(PYTHON) eval/run_benchmark.py --ablation

bench-adversarial:
	$(PYTHON) eval/run_benchmark.py --adversarial

bench-judge:
	$(PYTHON) eval/llm_judge.py --turns-file $(TURNS_FILE) --backend ollama --model mistral-nemo

plots:
	$(PYTHON) eval/plot_results.py --engine-only
