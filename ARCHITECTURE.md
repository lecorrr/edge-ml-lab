# Architecture

Three tracks share the run records and the command line. In the sensors track a Python package trains, compresses and exports the model and the firmware runs it; they meet only in the files `sensors/export.py` writes ([`docs/handoff.md`](docs/handoff.md)). The vision track trains, compresses and benchmarks a detector for a GPU ([`docs/vision.md`](docs/vision.md)). The geometry track measures objects from one calibrated camera and studies its own accuracy on synthetic photos ([`docs/geometry.md`](docs/geometry.md)).

| Part | Stack | Runs on | Status |
|---|---|---|---|
| `src/edgeml/sensors` | Python 3.12, TensorFlow / Keras 2, LiteRT, TFLite Micro | any CPU | built |
| `firmware` | C++17, ESP-IDF 5.5, TFLite Micro, esp-nn; CMSIS-NN and the GNU Arm toolchain for Cortex-M | ESP32-S3, Cortex-M4 and M33 parts; QEMU and the host in CI | built; on-board measurements pending |
| `src/edgeml/vision` | PyTorch, Ultralytics YOLO26, SAHI, Albumentations, Torch-Pruning, ModelOpt, ONNX Runtime, TensorRT 11 | an NVIDIA GPU; everything but TensorRT and QAT also on a CPU | built; results pending the GPU run |
| `src/edgeml/geometry` | NumPy, OpenCV 5 | any CPU | built; synthetic study recorded, real photos pending |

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
  vision/
    contracts.py       core: Truth, Detections, the ten classes; boxes are x1 y1 x2 y2 image pixels
    boxes.py           core: IoU, VisDrone's ignored-region rule, cropping boxes to a tile
    tiling.py          core: the tile grid (SAHI's), tile detections back into the frame
    evaluate.py        core: COCO-style AP equal to pycocotools', bootstrap and paired intervals
    timing.py          core: latency summaries
    quiet.py           core: how busy the CPU is (/proc/stat); timing waits for a quiet machine
    selection.py       core: the rules that choose mode, head, student and deployed variant
    report.py          core: results as Markdown tables
    config.py          core: settings, inference modes, the full and smoke profiles
    visdrone.py        adapter: download, manifest check, parsing; visdrone_manifest.json beside it
    yolo_data.py       adapter: whole-frame and native-resolution tile datasets for Ultralytics
    ultra.py           adapter: the only import path for Ultralytics; pinned pretrained weights
    augment.py         adapter: the Albumentations pipeline
    train.py           adapter: Ultralytics training, resumable, each run in its own process; the trainer that keeps a pruned model
    prune.py           adapter: Torch-Pruning on YOLO26
    export.py          adapter: ONNX, ModelOpt FP16 AutoCast and INT8 Q/DQ
    engine.py          adapter: TensorRT 11 engines (GPU only)
    runtimes.py        adapter: one Detector for PyTorch, ONNX Runtime and TensorRT; tiles batched
    sahi_ref.py        adapter: SAHI's own pipeline, the reference for the tiler
    bench.py           adapter: score a model file in a mode on a split, detections saved
    store.py           adapter: the study's folders, records and saved detections
    study.py           the study's stages, in order, each resumable
  geometry/
    contracts.py       core: BoardSpec, Area, Camera, Measured; plane millimetres in the board's frame
    fitting.py         core: circle, line and rectangle least-squares fits
    lens.py            core: OpenCV's camera model in NumPy (projection and Rodrigues)
    report.py          core: the study's summaries, slices and Markdown; one object as a line of text
    board.py           adapter: the ChArUco sheet (for printing and rendering) and corner detection
    calibrate.py       adapter: OpenCV calibration with outlier views dropped
    measure.py         adapter: pose, orthophoto, edges in the photo, fits, blur correction
    render.py          adapter: synthetic photos of the sheet through a known camera
    files.py           adapter: photos, the printable PNG, camera files, annotated pictures, study outputs
    study.py           the synthetic study: calibrate, then measure every frame six ways
tests/                 one file per module or behaviour; skab_tree.py and vision_tree.py build stand-in datasets

firmware/
  common/              portable C++: the detector (a mirror of the Python one), the replay check, boot
  host/                CMake build of common/ and TFLite Micro for this computer; unit and replay tests
  esp32s3/             ESP-IDF project: app_main, sdkconfig for the board and for QEMU
    main/model/        written by `edgeml sensors export`, git-ignored
  cortexm/             CMake build of common/ with upstream TFLite Micro and CMSIS-NN for one core:
                       start-up, linker scripts per part, QEMU and board consoles, fetch_deps.sh
docs/handoff.md        what the firmware receives from the export and how each promise is checked
```

`firmware/common` may include TFLite Micro and the generated model files, never ESP-IDF or a vendor SDK: that is what lets the host and Cortex-M builds run the board's code path. `src/edgeml/sensors/cortexm.py` only reads what the Cortex-M build produced (QEMU logs, binutils output) into a run record. Board specifics (clock, task yield, restart) enter through `edgeml::Platform` from `app_main.cc` or `host_main.cc`.

## Rules

| Module | May import |
|---|---|
| `contracts`, `preprocess`, `scoring`, `metrics`, `synthetic`, `evaluate`, `selection`, `report` | NumPy and each other |
| `skab`, `runs` | core modules and the standard library |
| `tfenv`, `models`, `train`, `compress`, `runtimes`, `arena_probe`, `export` | core modules, `tfenv`, each other |
| `study` | everything |
| `cli` | core modules at import; everything else inside the command that needs it |

In `geometry/`, the core modules (contracts, fitting, lens, report) import NumPy and each other only; the adapters import OpenCV, the core and each other; `study` imports everything. In `vision/`, the core modules (contracts, boxes, tiling, evaluate, timing, selection, report, config) import NumPy and each other only; adapters import the core, `ultra` and each other; `study` imports everything; `cli` imports `vision.contracts` at import and the rest inside its commands. Ultralytics is imported only through `vision/ultra.py`, which turns off its run-time package installs and network checks first and refuses to load after anyone else imported Ultralytics.

The core never imports TensorFlow, a TFLite runtime, torch, Ultralytics, SAHI, ONNX, TensorRT or OpenCV. `tests/test_architecture.py` blocks those packages in a child interpreter and imports every core module, so a stray import fails the build. Every backend (a Keras model, an int8 TFLite file in LiteRT, the same file in TFLite Micro) is wrapped as a `Reconstructor`, so one evaluation scores them all and a difference between them belongs to the backend, not the harness.

## Data roles

Fixed before any model was trained, and the reason the reported SKAB numbers are a test:

- **train**: each experiment's first 400 rows (SKAB's own training part) and the first 70% of the anomaly-free recording, cut into 1000-row chunks, each standardised on its own first 400 rows.
- **selection**: 25 episodes of synthetic anomalies (spikes, level shifts, drift, noise bursts, stuck sensors) injected into the last 30% of the anomaly-free recording. Teacher, student and deployed variant are all chosen here.
- **test**: every experiment's rows after the first 400, with SKAB's labels. Scored after the choices were made; it chooses nothing.

Vision, fixed before any model was trained: VisDrone's **train** split trains (and supplies the INT8 calibration tiles), **val** makes every choice, and **test-dev** is scored once, after them, in the `test` stage.

## Conventions

- Sensor windows are `(window, channel)` float32 in SKAB's channel order, `contracts.SKAB_CHANNELS`.
- Standardisation is fitted on an experiment's first 400 rows and applied to the whole experiment. The firmware does the same on its first 400 samples.
- Float to int8 rounds half away from zero, in Python (`contracts.quantize`) and in the firmware (`Quantize`), with the same double-precision formula.
- TensorFlow loads only through `tfenv`, which refuses to run after it: Keras 2, quiet logs, and the CPU only. The models are tiny, CPU runs reproduce the recorded numbers, and TensorFlow 2.22's int8 converter fails on a machine with an NVIDIA driver but no CUDA runtime.
- An int8 model must give byte-identical outputs in LiteRT (reference kernels) and TFLite Micro; the study records the count of differing windows for every variant.
- TFLite Micro can crash, not just fail, when its arena is too small, so the minimal arena is searched with one child process per probe.
- Datasets live in `data/` and runs in `runs/`, both git-ignored. A dataset is accepted only if every file matches its manifest. Golden vectors for the firmware come from a seeded signal, never from SKAB.

- Vision boxes are float64 (x1, y1, x2, y2) in the pixels of the image they belong to; a detector's output arrives in the same frame.
- Every vision backend gets the same input: the frame (or tile) letterboxed to the model size with full padding by Ultralytics' `LetterBox`; the same post-processing follows: boxes whose sides cross are removed and counted (`runtimes.without_crossed`), then Ultralytics' NMS, with its time limit off, and box scaling; a box with NaN or infinite sides is an error. A head is chosen explicitly (`DetectorSettings.end2end`), and a file whose head differs is refused.
- A study directory belongs to one configuration; a stage's record marks it finished, and saved detections are reused instead of rerunning a model.

- Geometry works in board millimetres: x to the right, y down, z away from the camera, origin at the board's top-left corner; an object's top face is at z = -thickness. Pixels follow OpenCV: pixel (0, 0)'s centre is at (0, 0).
- One function draws the sheet (`board.sheet_image`) for printing and for the renderer. One camera model serves every step: OpenCV's, which calibration and pose estimation fit, `lens.project` reimplements for speed (a test holds the two equal), and the renderer inverts with `cv2.undistortPoints`.
- Every synthetic size is exact: shapes are drawn from their signed distance, so the study's errors belong to the method, not to the scene.

## Extending

- A new sensor dataset: a new adapter beside `skab.py` that returns `Experiment` objects; nothing else changes.
- A new backend (ONNX Runtime, a vendor NPU delegate): a new `Reconstructor` in `runtimes.py`.
- A new compression method: a new function in `compress.py` and one entry in `study._compressed_variants`; selection, evaluation and the report pick it up.
- A new board: a new folder under `firmware/` that consumes the files `export.py` writes. A new Cortex-M4 or M33 part is one `edgeml_image` line in `firmware/cortexm/CMakeLists.txt` with its flash and RAM.
- A new detection dataset: an adapter beside `visdrone.py` that returns `Sample` objects; the evaluator and the study take it from there.
- A new inference backend (OpenVINO, a vendor NPU runtime): a `Variant` in `study.deployment_variants`, loadable by AutoBackend or by a new class beside `runtimes.Detector`.
- A new compression variant: one entry in `study.INT8_PTQ` (or a function in `export.py`) and the variant list; scoring, selection and the report pick it up.
- A new shape to measure (an ellipse, a slot): a fit in `fitting.py`, a branch in `measure.classify_and_fit`, a `render.Shape` kind with its signed distance; the study and its report pick it up.
- A different sheet: a `BoardSpec` (squares, size, dictionary, blank rows); detection, the band and the renderer follow it.
