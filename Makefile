# One command per job. CI runs `make check` on every push, so green here means green there.

# The locked venv is the whole Python environment. A PYTHONPATH from the shell (a sourced ROS 2
# setup adds its own Python's packages) would put another interpreter's packages, and their
# pytest plugins, into ours.
unexport PYTHONPATH

MODEL_DIR := firmware/esp32s3/main/model
TFLM_DIR := build/deps/esp-tflite-micro
# Bounded on purpose: a bare -j starts every compile at once and can exhaust memory.
JOBS ?= $(shell nproc)
# The host build only checks code, so it runs under the sanitizers: make firmware-host SANITIZE=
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

# The full sensors study: three seeds, every stage. About 45 minutes on 2 CPU cores.
study: data
	uv run edgeml sensors study --export $(MODEL_DIR)

# The same pipeline, one seed and two epochs: proves every stage runs, measures nothing.
smoke: data
	uv run edgeml sensors study --seeds 0 --epochs 2 --runs build/runs --export $(MODEL_DIR)

# A recorded run's deployed model, as the files the firmware builds from.
firmware-model:
	uv run edgeml sensors export --run $(RUN) --out $(MODEL_DIR)

# The firmware's detector and TFLite Micro built for this computer, checked against the golden
# data in $(MODEL_DIR): the same code and kernels the board runs, without the board.
firmware-host:
	firmware/host/fetch_tflm.sh $(TFLM_DIR)
	cmake -S firmware/host -B build/host -DTFLM_DIR=$(abspath $(TFLM_DIR)) -DMODEL_DIR=$(abspath $(MODEL_DIR)) \
	  -DEDGEML_SANITIZE=$(SANITIZE)
	cmake --build build/host --parallel $(JOBS)
	ctest --test-dir build/host --output-on-failure
