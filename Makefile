.PHONY: install lint test smoke report

install:
	pip install -e ".[train,report,dev]"

lint:
	ruff check src tests && ruff format --check src tests

test:
	pytest -q

# tiny end-to-end run (downloads AG News + a toy BERT; runs in minutes, even on CPU)
smoke:
	lora-study run --config configs/smoke.yaml --suite main
	lora-study aggregate --config configs/smoke.yaml --suite main

# regenerate docs/ from the committed results
report:
	lora-study report --results results/study_v2 --out docs
