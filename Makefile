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

# The Cortex-M builds: two cores, each with CMSIS-NN and with TFLM's reference kernels.
CORTEXM_DEPS := build/deps/cortexm
CORTEXM_CORES := cortex-m4 cortex-m33
CORTEXM_KERNELS := cmsis_nn reference

# The vision study's GPU; "cpu" runs everything TensorRT does not need.
DEVICE ?= 0
WORKERS ?= 8

.PHONY: check lint types test data study smoke firmware-model firmware-host firmware-cortexm \
	check-gpu vision-data vision-smoke vision-study vision-report geometry-sheet geometry-study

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

# The firmware with TFLite Micro for Cortex-M4 and Cortex-M33, with CMSIS-NN and with the reference
# kernels. Each QEMU image runs the replay check and counts instructions per window; each part's
# image is linked against that part's memory, so one that does not fit fails here. Records the
# results under runs/. Needs apt's gcc-arm-none-eabi, libnewlib-arm-none-eabi,
# libstdc++-arm-none-eabi-newlib and qemu-system-arm.
firmware-cortexm:
	firmware/cortexm/fetch_deps.sh $(CORTEXM_DEPS)
	@set -e; for core in $(CORTEXM_CORES); do for kernels in $(CORTEXM_KERNELS); do \
	  cmake -S firmware/cortexm -B build/cortexm/$$core-$$kernels \
	    -DCMAKE_TOOLCHAIN_FILE=$(abspath firmware/cortexm/toolchain.cmake) -DEDGEML_CPU=$$core \
	    -DEDGEML_KERNELS=$$kernels -DDEPS_DIR=$(abspath $(CORTEXM_DEPS)) \
	    -DMODEL_DIR=$(abspath $(MODEL_DIR)); \
	  cmake --build build/cortexm/$$core-$$kernels --parallel $(JOBS); \
	done; done
	uv run edgeml sensors cortexm --build build/cortexm --deps $(CORTEXM_DEPS) --model $(MODEL_DIR)

# The TensorRT tests on this machine's GPU; they fail rather than skip without CUDA or TensorRT.
# Only their file is collected: collecting the sensors tests imports TensorFlow's CPU-only set-up,
# which hides the GPU from the whole test process (in `make check` they skip for that reason).
check-gpu:
	EDGEML_REQUIRE_GPU=1 uv run pytest -m gpu --no-cov tests/vision/test_gpu.py

# VisDrone2019-DET from Ultralytics' mirror, every archive checked against its SHA-256.
vision-data:
	uv run edgeml vision fetch

# Every stage on a sliver of the data, one epoch each: about half an hour on the GPU with the
# downloads. It proves the pipeline and measures nothing. Results go to runs/vision-smoke.
vision-smoke:
	uv run edgeml vision study --profile smoke --device $(DEVICE) --workers $(WORKERS)

# The full study into runs/vision-full. After a power cut, run it again: it continues from the
# first unfinished stage, and an interrupted training run resumes from its last epoch.
vision-study:
	uv run edgeml vision study --profile full --device $(DEVICE) --workers $(WORKERS)

vision-report:
	uv run edgeml vision report --study runs/vision-full

# The printable sheet for real photos: print it at actual size (100%).
geometry-sheet:
	uv run edgeml geometry sheet --out build/geometry-sheet.png

# The synthetic accuracy study: about two minutes on 2 CPU cores, into runs/<time>-geometry-full.
geometry-study:
	uv run edgeml geometry study --profile full
