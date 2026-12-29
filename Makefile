.PHONY: install dev backend frontend check check-backend check-frontend up down

install:           ## install both apps
	$(MAKE) -C backend install
	cd frontend && npm ci

backend:           ## API on :8000
	$(MAKE) -C backend run

frontend:          ## web app on :3000 (needs the API running)
	cd frontend && npm run dev

check: check-backend check-frontend  ## local lint, types, tests and builds (CI runs additional checks)

check-backend:
	$(MAKE) -C backend check

check-frontend:
	cd frontend && npm run check

up:                ## whole stack with Docker: web :3000, API :8000, MCP :8001, Redis
	docker compose up --build

down:
	docker compose down
