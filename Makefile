# CI runs these targets, so green here means green there.

# The locked venv is the whole environment: a shell's PYTHONPATH (a sourced ROS 2 setup sets one)
# would load another interpreter's packages and pytest plugins.
unexport PYTHONPATH

MODEL_DIR := firmware/esp32s3/main/model
TFLM_DIR := build/deps/esp-tflite-micro
# A bare -j starts every compile at once and can exhaust memory.
JOBS ?= $(shell nproc)
# The host build exists to check the code, so it runs under sanitizers; SANITIZE= turns them off.
SANITIZE ?= address,undefined
# The newest recorded study unless given: make firmware-model RUN=runs/<run>
RUN ?= $(lastword $(sort $(wildcard runs/*-sensors-study)))

.PHONY: check lint types test data study smoke firmware-model firmware-host

check: lint types test

lint:
	uv run ruff format --check src tests
	uv run ruff check src tests

types:
	uv run mypy

test:
	uv run pytest --cov=edgeml --cov-report=term-missing:skip-covered

# SKAB at a pinned commit, every file checked against its SHA-256.
data:
	uv run edgeml sensors fetch

# Three seeds, every stage: about 45 minutes on 2 CPU cores.
study: data
	uv run edgeml sensors study --export $(MODEL_DIR)

# One seed and two epochs: proves every stage runs, measures nothing.
smoke: data
	uv run edgeml sensors study --seeds 0 --epochs 2 --runs build/runs --export $(MODEL_DIR)

# A recorded run's deployed model as the files the firmware builds from.
firmware-model:
	uv run edgeml sensors export --run $(RUN) --out $(MODEL_DIR)

# The firmware's code and TFLite Micro's reference kernels, built here and checked against the
# golden data in $(MODEL_DIR).
firmware-host:
	firmware/host/fetch_tflm.sh $(TFLM_DIR)
	cmake -S firmware/host -B build/host -DTFLM_DIR=$(abspath $(TFLM_DIR)) -DMODEL_DIR=$(abspath $(MODEL_DIR)) \
	  -DEDGEML_SANITIZE=$(SANITIZE)
	cmake --build build/host --parallel $(JOBS)
	ctest --test-dir build/host --output-on-failure
