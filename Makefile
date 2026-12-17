.PHONY: help install data pipeline test lint format dashboard serve

help:  ## List the available commands
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-10s %s\n", $$1, $$2}'

install:  ## Install pinned dependencies and the credit_risk package
	pip install -r requirements.txt
	pip install -e . --no-deps

data:  ## Load data/raw/accepted_2007_to_2018Q4.csv.gz into DuckDB
	credit-risk ingest

pipeline:  ## Run every stage, from data checks to the dashboard snapshot
	credit-risk all

test:  ## Run the test suite (synthetic data, no download needed)
	pytest

lint:  ## Check style and formatting
	ruff check .
	ruff format --check .

format:  ## Fix style and formatting
	ruff check --fix .
	ruff format .

dashboard:  ## Rebuild the React dashboard and run its rendering checks
	cd risk_app/frontend && npm ci && node check.mjs && npm run build && npm run build:demo

serve:  ## Serve the dashboard locally at http://127.0.0.1:8000
	python risk_app/run.py
