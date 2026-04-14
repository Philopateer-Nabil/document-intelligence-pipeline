.PHONY: install extract serve evaluate generate-samples test lint format

install:
	pip install -e ".[all]"

extract:
	doc-intelligence extract $(FILE)

serve:
	doc-intelligence serve

evaluate:
	doc-intelligence evaluate

generate-samples:
	python scripts/generate_samples.py

test:
	pytest tests/ -v

lint:
	ruff check src/ tests/

format:
	ruff format src/ tests/
