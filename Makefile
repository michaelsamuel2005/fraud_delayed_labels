# ── Fraud scoring service — Makefile ──────────────────────────────────────
#
# Targets
# -------
#   make install          install all dependencies (dev + serve)
#   make data             download the transaction dataset
#   make train            run the full pipeline (Project A)
#   make train-b          run the network-feature pipeline (Project B)
#   make train-c          velocity model via the serving code (Project C)
#   make test             run all tests (Projects A + B + serving parity)
#   make test-unit        run only fast unit tests (no data file needed)
#   make register         regenerate docs/test_register.csv
#   make lint             run ruff linter
#   make build            build Docker image
#   make up               start service in Docker (model A)
#   make up-shadow        start service, shadow-scoring every request
#   make rollback         restart the service on model a
#   make up-redis         start service + Redis velocity store
#   make down             stop containers
#   make load-test        run stand-alone load test against localhost:8000
#   make load-test-docker run locust inside Docker compose
#   make ci               full local CI: lint → test → build
# ──────────────────────────────────────────────────────────────────────────

.DEFAULT_GOAL := help
PYTHON := python3
IMAGE  := fraud-scorer

.PHONY: help install data train train-b test test-unit register lint build \
        up up-shadow rollback up-redis down train-c load-test load-test-docker ci

help:
	@echo ""
	@echo "  make install          install dependencies"
	@echo "  make data             download dataset"
	@echo "  make train            train Project A (LightGBM + PyTorch)"
	@echo "  make train-b          train Project B (+ network features)"
	@echo "  make train-c          train Project C velocity model (serving code path)"
	@echo "  make test             all tests (A + B + serving parity)"
	@echo "  make test-unit        fast unit tests only"
	@echo "  make build            build Docker image"
	@echo "  make up               start scorer on :8000 (live c, shadow a on request)"
	@echo "  make up-shadow        same, shadow-scoring every request"
	@echo "  make rollback         restart scorer on model a"
	@echo "  make up-redis         start scorer + Redis"
	@echo "  make down             stop containers"
	@echo "  make load-test        stand-alone load test vs localhost:8000"
	@echo "  make ci               lint → test → build"
	@echo ""

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements-serve.txt
	$(PYTHON) -m pip install pytest ruff lightgbm networkx locust

data:
	$(PYTHON) data/fetch_data.py

train:
	$(PYTHON) -m src.pipeline

train-b:
	$(PYTHON) -m src.pipeline_b

train-c:
	$(PYTHON) -m src.pipeline_c

test:
	$(PYTHON) -m pytest tests/ -v --tb=short

test-unit:
	$(PYTHON) -m pytest tests/test_graph_features.py tests/test_serving_parity.py -v --tb=short

register:
	$(PYTHON) tests/make_register.py

lint:
	ruff check src/ app/ tests/ --ignore E501,F401

build:
	docker build -t $(IMAGE):latest .
	@echo "Image built: $(IMAGE):latest"

up:
	docker compose up --build -d scorer
	@echo "Scorer running at http://localhost:8000 (live c, shadow a)"

up-shadow:
	SHADOW_MODE=all docker compose up --build -d scorer

rollback:
	MODEL_VERSION=a docker compose up -d scorer
	@echo "Rolled back: live model a"

up-redis:
	VELOCITY_STORE=redis docker compose --profile redis up --build -d scorer redis
	@echo "Scorer + Redis running. http://localhost:8000"

down:
	docker compose down

load-test:
	$(PYTHON) locustfile.py http://localhost:8000 1000 output/load_test.json

load-test-docker:
	docker compose --profile loadtest up loadtest

ci: lint test build
	@echo ""
	@echo "  ✅ CI passed: lint → test → build"
	@echo ""
