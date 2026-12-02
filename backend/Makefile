.PHONY: install lint format type test cov eval check run mcp docker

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

check: lint type test eval  ## everything CI runs

run:
	python -m planmymeals

mcp:  ## local stdio MCP server (needs PMM_MCP_TOKEN; create one with `planmymeals-mcp token`)
	planmymeals-mcp stdio

docker:
	docker compose up --build
