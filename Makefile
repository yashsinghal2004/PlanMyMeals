.PHONY: install lint format type test cov eval check run docker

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

docker:
	docker compose up --build
