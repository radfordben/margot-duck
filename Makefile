.PHONY: help setup test test-fast lint format info skills eval-official studio clean

SKILL ?= stand
STEPS ?= 100000
ENVS ?= 4
RUN ?= $(SKILL)-dev
PORT ?= 8765

help:
	@echo "margot-duck — Pollen Robotics MicroDuck Training & Skill Studio"
	@echo ""
	@echo "  make setup          Clone upstream microduck_rl MJCFs, fetch official HF policies, uv sync"
	@echo "  make test           Run full pytest suite"
	@echo "  make test-fast      Run unit + contract tests (skip slow training tests)"
	@echo "  make lint           Run ruff linter"
	@echo "  make info           Show hardware facts, upstream status, and installed policies"
	@echo "  make skills         List all registered trainable skills & reward terms"
	@echo "  make train          Train a skill (SKILL=stand STEPS=100000 ENVS=4 RUN=stand-dev)"
	@echo "  make eval-official  Run BAM safety gates against official Pollen velstand.onnx"
	@echo "  make studio         Launch interactive 3D Web Studio on http://localhost:$(PORT)"
	@echo "  make clean          Remove local runs/ and renders/ artifacts"

setup:
	./scripts/setup.sh

test:
	uv run --group dev pytest -v

test-fast:
	uv run --group dev pytest -v -m "not slow"

lint:
	uv run --group dev ruff check src tests

format:
	uv run --group dev ruff check --fix src tests

info:
	uv run margot info

skills:
	uv run margot skills

train:
	uv run margot train $(SKILL) --steps $(STEPS) --envs $(ENVS) --run-name $(RUN)

eval-official:
	uv run margot eval policies/official/velstand.onnx --suite full

studio:
	uv run margot studio --port $(PORT)

clean:
	rm -rf runs/ renders/ exports/
