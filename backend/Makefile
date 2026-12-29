.PHONY: challenger install lint format type test cov eval check run mcp docker retrain model-check drift migrate contract

install:
	pip install -e ".[dev]"

lint:
	ruff check src tests evals

format:
	ruff format src tests evals

type:
	mypy src

test:
	pytest

cov:
	pytest --cov --cov-report=term-missing

eval:
	python -m evals.run && python evals/check_thresholds.py

contract:  ## validate the food catalogue against its data contract
	python -m planmymeals.data.contract

model-check:  ## fail if the shipped confidence model is stale vs the data in this commit
	python -m planmymeals.mlops.retrain --check

retrain:  ## retrain, evaluate, gate, version, and publish the confidence model + drift baseline
	python -m planmymeals.mlops.retrain --publish

challenger:  ## compare a PyTorch MLP against the production scorer (needs `pip install -e .[ml]`)
	python -m planmymeals.mlops.retrain --challenger

drift:  ## drift report for the current database (exit 3 = alert)
	python -m planmymeals.monitoring.cli report

migrate:  ## apply database migrations
	alembic upgrade head

check: lint type test eval contract model-check  ## main local checks (CI runs additional ones)

run:
	python -m planmymeals

mcp:  ## local stdio MCP server (needs PMM_MCP_TOKEN; create one with `planmymeals-mcp token`)
	planmymeals-mcp stdio

docker:
	docker compose up --build
