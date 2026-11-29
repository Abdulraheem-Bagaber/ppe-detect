.DEFAULT_GOAL := help
UV ?= uv

# Which torch build this machine holds. Written by `make cpu` / `make gpu` and
# remembered in a gitignored file, so every target below selects the same
# extra and no command can silently revert the other one.
# `tr` strips anything but letters, so a BOM or trailing newline cannot leak in.
TORCH := $(shell tr -cd 'a-z' < .torch 2>/dev/null || echo cpu)
TORCH := $(if $(TORCH),$(TORCH),cpu)
PORT ?= 8001
UVRUN := $(UV) run --extra $(TORCH)

.PHONY: help install hooks cpu gpu test test-fast lint format typecheck check \
        prepare-data train eval export benchmark serve viewer cameras camera watch events \
        broker broker-stop mqtt-listen webhook-receiver gate clean

help:  ## Show available targets
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'
	@echo "\n  torch build in use: $(TORCH)"

install:  ## Create the venv and install everything
	$(UV) sync --extra $(TORCH) --dev

hooks:  ## Install the pre-commit git hooks
	$(UVRUN) pre-commit install

gpu:  ## Switch to the CUDA torch build, and remember the choice
	@echo gpu > .torch
	$(UV) sync --extra gpu --dev
	@$(UV) run --extra gpu python -c \
		"import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"

cpu:  ## Switch back to the CPU build, which is what the Docker image uses
	@echo cpu > .torch
	$(UV) sync --extra cpu --dev

test:  ## Run the full test suite with coverage
	$(UVRUN) pytest

test-fast:  ## Skip anything marked slow, gpu or model
	$(UVRUN) pytest -m "not slow and not gpu and not model"

lint:  ## Lint and check formatting
	$(UVRUN) ruff check .
	$(UVRUN) ruff format --check .

format:  ## Apply formatting and safe lint fixes
	$(UVRUN) ruff format .
	$(UVRUN) ruff check --fix .

typecheck:  ## Static type check
	$(UVRUN) mypy

check: lint typecheck test  ## Everything CI runs

prepare-data:  ## Phase 1: convert a source dataset to YOLO format
	$(UVRUN) python scripts/prepare_data.py

train:  ## Phase 2: fine-tune the baseline detector
	$(UVRUN) python scripts/train.py

eval:  ## Phase 5: violation-level precision, recall and error breakdown
	$(UVRUN) python scripts/evaluate.py

export:  ## Phase 6: export to ONNX and verify parity
	$(UVRUN) python scripts/export_onnx.py

benchmark:  ## Phase 7: latency and throughput across backends
	$(UVRUN) python scripts/benchmark.py

serve:  ## Run the API locally, reloading on code changes
	$(UVRUN) uvicorn ppe.api.app:create_app --factory --reload --host 127.0.0.1 --port $(PORT) --timeout-graceful-shutdown 5

viewer:  ## Run the local debug viewer at http://127.0.0.1:8001
	$(UVRUN) uvicorn ppe.api.app:create_app --factory --host 127.0.0.1 --port $(PORT) --timeout-graceful-shutdown 5

cameras:  ## List the cameras in the config
	$(UVRUN) ppe cameras

camera:  ## Probe one camera and log reconnects: make camera CAMERA=phone-rtsp
	$(UVRUN) ppe probe $(CAMERA)

watch:  ## Detect on one camera and record events: make watch CAMERA=phone-rtsp
	$(UVRUN) ppe watch $(CAMERA)

events:  ## Show the newest stored events
	$(UVRUN) ppe events

broker:  ## Start the Mosquitto MQTT broker in Docker
	docker compose -f docker/docker-compose.yml up -d mosquitto

broker-stop:  ## Stop the Mosquitto broker
	docker compose -f docker/docker-compose.yml stop mosquitto

mqtt-listen:  ## Print events as they arrive over MQTT
	$(UVRUN) python scripts/mqtt_listen.py

webhook-receiver:  ## Run a local webhook receiver on :9000 that checks signatures
	$(UVRUN) python scripts/webhook_receiver.py

gate:  ## Run the mock door controller on :8002 (gate-1)
	$(UVRUN) uvicorn ppe.gate.controller:create_gate_app --factory --host 127.0.0.1 --port 8002

clean:  ## Remove caches and build artefacts
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage coverage.xml
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
