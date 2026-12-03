# Architecture

A Python package trains, compresses and exports the model; the firmware runs it. They meet only in the files `export.py` writes ([`docs/handoff.md`](docs/handoff.md)).

| Part | Stack | Runs on | Status |
|---|---|---|---|
| `src/edgeml` | Python 3.12, TensorFlow / Keras 2, LiteRT, TFLite Micro | any CPU | built |
| `firmware` | C++17, ESP-IDF 5.5, TFLite Micro, esp-nn | ESP32-S3; QEMU and the host in CI | built; on-board measurements pending |

## Layout

```
src/edgeml/
  runs.py              run records: commit, config, seed, versions, metrics, artifacts
  cli.py               entry point: parses arguments, wires modules, saves results
  sensors/
    contracts.py       shared types, channel order, int8 rounding, the result record
    preprocess.py      core: standardisation and windows (the one preprocessing path)
    scoring.py         core: residuals, alarm threshold, SKAB's window rule
    metrics.py         core: F1, FAR, MAR as SKAB defines them; bootstrap intervals
    synthetic.py       core: injected anomalies for selection; golden test windows
    evaluate.py        core: scores any Reconstructor on the SKAB protocol
    selection.py       core: the rules that choose teacher, student and deployed variant
    report.py          core: results as Markdown tables
    skab.py            adapter: download, manifest check, parsing; skab_manifest.json beside it
    tfenv.py           adapter: imports TensorFlow with Keras 2, seeds
    models.py          adapter: Keras model builders
    train.py           adapter: fitting and distillation
    compress.py        adapter: PTQ, QAT, magnitude and structured pruning
    runtimes.py        adapter: Keras, LiteRT and TFLite Micro behind one Reconstructor
    arena_probe.py     adapter: one TFLite Micro arena probe, run in a child process
    export.py          adapter: C arrays and golden vectors for the firmware
    study.py           the study's stages, in order
tests/                 one file per module or behaviour; tests/skab_tree.py builds a stand-in SKAB

firmware/
  common/              portable C++: the detector (a mirror of the Python one), the replay check, boot
  host/                CMake build of common/ and TFLite Micro for this computer; unit and replay tests
  esp32s3/             ESP-IDF project: app_main, sdkconfig for the board and for QEMU
    main/model/        written by `edgeml sensors export`, git-ignored
docs/handoff.md        what the firmware receives from the export and how each promise is checked
```

`firmware/common` may include TFLite Micro and the generated model files, never ESP-IDF: that is what lets the host build run the board's code path. Board specifics (clock, task yield, restart) enter through `edgeml::Platform` from `app_main.cc` or `host_main.cc`.

## Rules

| Module | May import |
|---|---|
| `contracts`, `preprocess`, `scoring`, `metrics`, `synthetic`, `evaluate`, `selection`, `report` | NumPy and each other |
| `skab`, `runs` | core modules and the standard library |
| `tfenv`, `models`, `train`, `compress`, `runtimes`, `arena_probe`, `export` | core modules, `tfenv`, each other |
| `study` | everything |
| `cli` | core modules at import; everything else inside the command that needs it |

The core never imports TensorFlow or a TFLite runtime. `tests/test_architecture.py` blocks those packages in a child interpreter and imports every core module, so a stray import fails the build. Every backend (a Keras model, an int8 TFLite file in LiteRT, the same file in TFLite Micro) is wrapped as a `Reconstructor`, so one evaluation scores them all and a difference between them belongs to the backend, not the harness.

## Data roles

Fixed before any model was trained, and the reason the reported SKAB numbers are a test:

- **train**: each experiment's first 400 rows (SKAB's own training part) and the first 70% of the anomaly-free recording, cut into 1000-row chunks, each standardised on its own first 400 rows.
- **selection**: 25 episodes of synthetic anomalies (spikes, level shifts, drift, noise bursts, stuck sensors) injected into the last 30% of the anomaly-free recording. Teacher, student and deployed variant are all chosen here.
- **test**: every experiment's rows after the first 400, with SKAB's labels. Scored after the choices were made; it chooses nothing.

## Conventions

- Sensor windows are `(window, channel)` float32 in SKAB's channel order, `contracts.SKAB_CHANNELS`.
- Standardisation is fitted on an experiment's first 400 rows and applied to the whole experiment. The firmware does the same on its first 400 samples.
- Float to int8 rounds half away from zero, in Python (`contracts.quantize`) and in the firmware (`Quantize`), with the same double-precision formula.
- TensorFlow loads only through `tfenv`, which refuses to run after it: Keras 2, quiet logs, and the CPU only. The models are tiny, CPU runs reproduce the recorded numbers, and TensorFlow 2.22's int8 converter fails on a machine with an NVIDIA driver but no CUDA runtime.
- An int8 model must give byte-identical outputs in LiteRT (reference kernels) and TFLite Micro; the study records the count of differing windows for every variant.
- TFLite Micro can crash, not just fail, when its arena is too small, so the minimal arena is searched with one child process per probe.
- Datasets live in `data/` and runs in `runs/`, both git-ignored. A dataset is accepted only if every file matches its manifest. Golden vectors for the firmware come from a seeded signal, never from SKAB.

## Extending

- A new sensor dataset: a new adapter beside `skab.py` that returns `Experiment` objects; nothing else changes.
- A new backend (ONNX Runtime, a vendor NPU delegate): a new `Reconstructor` in `runtimes.py`.
- A new compression method: a new function in `compress.py` and one entry in `study._compressed_variants`; selection, evaluation and the report pick it up.
- A new board: a new folder under `firmware/` that consumes the files `export.py` writes.
