# edge-ml-lab

[![ci](https://github.com/lecorrr/edge-ml-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/lecorrr/edge-ml-lab/actions/workflows/ci.yml)

Models taken from training to measured deployment on the hardware they are meant for, in three tracks:

- **Sensors on a microcontroller.** Anomaly detection on industrial sensor data ([SKAB](https://github.com/waico/SKAB)), compressed to an int8 model that runs in TensorFlow Lite Micro on an ESP32-S3, and with CMSIS-NN on Cortex-M4 and Cortex-M33 parts (STM32, nRF). The firmware's C++ detector reproduces the Python one exactly: byte-identical int8 outputs, the same threshold, the same alarms.
- **Vision on a GPU.** Small objects in high-resolution drone frames ([VisDrone](https://github.com/VisDrone/VisDrone-Dataset)): slice-aided training and SAHI tiling, then structured pruning, distillation, FP16 and INT8 (post-training and quantisation-aware) for TensorRT 11 and ONNX Runtime, measured on an RTX 4060 Ti. The study design is [below](#vision-small-objects-on-a-gpu); its results are pending the run on the GPU.
- **Geometry from one camera.** Circles and rectangles on a printed ChArUco sheet measured in millimetres from a single photo: calibration, subpixel edges traced through the lens model, and a correction for the bias blur puts on curved edges. A synthetic study with exact ground truth puts the median error at 0.004 mm and the 95th percentile at 0.018 mm, and shows what each step is worth.

Every number traces to a run record and a commit.

## Sensors: results

SKAB outlier detection: 34 experiments, each scored on its rows after the first 400, with SKAB's published metrics. Run `20261202T165202Z-sensors-study` from commit `b27f19f`, 44 minutes on 2 CPU cores.

| Model | Parameters | Flash | RAM (tensor arena) | F1 (95% CI) | FAR % | MAR % |
|---|---|---|---|---|---|---|
| SKAB Conv-AE, published leaderboard | | | | 0.78 | 13.55 | 28.02 |
| SKAB Conv-AE, reproduced here (3 seeds) | one model per experiment | | | 0.783 (seeds 0.783-0.784) | 13.6 | 28.0 |
| **Deployed: 1,488-parameter student, int8, TFLite Micro** | 1,488 | 9.9 KiB | 6.6 KiB | **0.818** (0.769-0.854) | **11.9** | **23.7** |

The deployed model is on par with the best published result in 9.9 KiB of flash and 6.6 KiB of tensor arena, at 52k multiply-accumulates per window. The interval contains 0.78, so this is parity, not a proven win. Nor is it a like-for-like leaderboard entry: SKAB's baselines train on each experiment's first 400 rows, while this model trains once on all of them plus the anomaly-free recording, as a shipped model would. Calibration and scoring are SKAB's, per experiment.

What the study found:

1. **Bigger teachers were worse.** Both teachers lost to the 4,088-parameter convolutional student (GRU 0.568, Transformer 0.706, student 0.766 mean), so distilling from them lowered the student's F1 (0.742). The study does not show why; a plausible reason is that on eight slow channels sampled at 1 Hz a small convolution's bias fits better than extra capacity.
2. **Seeds matter as much as models.** The same student ranges from 0.731 to 0.793 over three seeds. Selection on synthetic anomalies picked seed 2 (0.774 on SKAB), not the best on SKAB (seed 0, 0.793). That is the price of never looking at the test labels, and the reason every table shows ranges.
3. **int8 cost nothing.** Post-training quantisation of the chosen student scores 0.774, as the float model does. Quantisation-aware training and 50% magnitude pruning land inside the seed spread (0.782, 0.787).
4. **Magnitude pruning shrinks the download, not the device.** TFLite stores the zeros: flash and arena stay the same, only the gzipped model drops (6.8 to 5.7 KB), which helps an over-the-air update and nothing else.
5. **Channel pruning shrinks the device.** Keeping 8 and 4 of the 16 and 8 filters, then fine-tuning, cuts multiply-accumulates from 128k to 52k per window, the arena from 9.3 to 6.6 KiB and flash from 13.1 to 9.9 KiB, at no loss. The deployment rule picked it: the least RAM among variants within 0.02 of the float model's synthetic score.
6. **A microcontroller and a Linux board do not agree bit for bit.** Every variant gives byte-identical outputs in TFLite Micro and in LiteRT with reference kernels, but LiteRT's default XNNPACK kernels change some output byte in 114 to 157 of 202 probe windows. Golden data for a microcontroller has to come from microcontroller kernels, as it does here.
7. **The pipeline is deterministic.** An earlier run, interrupted partway, had recorded six results (the baseline and the GRU teacher, three seeds each); all six are identical, field for field, in this run.

All models (selection on synthetic episodes, test on SKAB; seeds as mean and range):

| Model | Stage | Runs | Synthetic F1 (selection) | SKAB F1 | FAR % | MAR % | Size |
|---|---|---|---|---|---|---|---|
| skab_conv_ae (per experiment) | baseline | 3 | n/a | 0.783 (0.783-0.784) | 13.6 (13.5-13.6) | 28.0 (27.9-28.1) | one model per experiment |
| gru_teacher | teacher | 3 | 0.318 (0.288-0.365) | 0.568 (0.542-0.596) | 4.8 (3.7-5.9) | 58.6 (55.4-61.7) | 10,632 parameters |
| transformer_teacher | teacher | 3 | 0.417 (0.409-0.424) | 0.706 (0.701-0.710) | 9.1 (8.7-9.4) | 41.2 (40.5-42.0) | 29,324 parameters |
| student | student | 3 | 0.486 (0.472-0.500) | 0.766 (0.731-0.793) | 11.5 (10.7-12.1) | 31.6 (27.6-37.0) | 4,088 parameters |
| student distilled from transformer_teacher | student | 3 | 0.469 (0.447-0.489) | 0.742 (0.689-0.782) | 12.1 (10.4-13.1) | 34.7 (28.7-42.7) | 4,088 parameters |
| int8 PTQ | int8 (TFLite Micro) | 1 | 0.493 | 0.774 | 12.2 | 30.2 | 13.1 KiB, arena 9.3 KiB |
| int8 QAT | int8 (TFLite Micro) | 1 | 0.510 | 0.782 | 12.4 | 28.8 | 13.1 KiB, arena 9.3 KiB |
| pruned 50% + int8 PTQ | int8 (TFLite Micro) | 1 | 0.516 | 0.787 | 12.4 | 28.2 | 13.1 KiB, arena 9.3 KiB |
| channels 8/4 + int8 PTQ **(deployed)** | int8 (TFLite Micro) | 1 | 0.485 | 0.818 | 11.9 | 23.7 | 9.9 KiB, arena 6.6 KiB |

The int8 variants of the chosen student, every one run by TFLite Micro (probe windows: 202 training windows):

| Variant | SKAB F1 (95% CI) | Flash | Gzip | Arena | MACs | Differs from LiteRT ref | Differs from XNNPACK |
|---|---|---|---|---|---|---|---|
| int8 PTQ | 0.774 (0.706-0.828) | 13,424 B | 6,778 B | 9,488 B | 127,680 | 0 of 202 | 129 of 202 |
| int8 QAT | 0.782 (0.721-0.831) | 13,432 B | 6,405 B | 9,488 B | 127,680 | 0 of 202 | 157 of 202 |
| pruned 50% + int8 PTQ | 0.787 (0.731-0.834) | 13,424 B | 5,727 B | 9,488 B | 127,680 | 0 of 202 | 114 of 202 |
| channels 8/4 + int8 PTQ | 0.818 (0.769-0.854) | 10,136 B | 4,066 B | 6,784 B | 52,080 | 0 of 202 | 124 of 202 |

## Sensors: how the numbers were made

- **Data.** SKAB at commit `b2c0d46`, 35 files, each checked against a SHA-256 in [`skab_manifest.json`](src/edgeml/sensors/skab_manifest.json) before use. SKAB is GPL-3.0, so it is downloaded at run time and never committed.
- **Protocol.** SKAB's scoring is reimplemented as published (residual, 4/3 x 99.9th-percentile threshold, window rule, F1, FAR and MAR) and validated first: SKAB's own Conv-AE, trained per experiment as SKAB does, reproduces at F1 0.783 on all three seeds against the published 0.78.
- **One model for every experiment.** A device ships one model and calibrates on site, so the models here are trained once, on each experiment's first 400 rows and the anomaly-free recording, and each experiment only fits its standardisation and threshold on its own first 400 rows. SKAB's baselines instead retrain per experiment.
- **Selection never sees the test labels.** Every choice (teacher, student, compression variant) is made on 25 episodes of synthetic anomalies (spikes, level shifts, drift, noise bursts, stuck sensors) injected into the held-out end of the anomaly-free recording. SKAB's labels are scored once, after the choices.
- **Spread, not single runs.** Every trained model runs with three seeds; tables give the mean and the range. The 95% intervals are bootstrapped over SKAB's 34 experiments.
- **Every run is recorded.** `runs/<time>-sensors-study/record.json` holds the commit, the full configuration, library versions, the machine and the metrics; a run started on an uncommitted tree says so.

## Sensors: the firmware

```
standardise -> window (60 x C) -> int8 -> TFLite Micro -> residual -> threshold -> window rule
```

[`firmware/common`](firmware/common) is that pipeline in C++, written to match the Python code operation by operation: quantisation in double with the same rounding, numpy's linear quantile for the threshold, `-ffp-contract=off` so no fused multiply-add rounds differently on the S3's FPU. The export writes the model, its constants, its op resolver and golden data, and the replay check holds the two sides together:

| Where | What runs | Checked |
|---|---|---|
| this computer, `make firmware-host` | the firmware code and TFLite Micro's reference kernels, under ASan and UBSan | every push |
| QEMU, CI job `esp32s3` | the ESP-IDF build for the ESP32-S3, esp-nn's portable kernels | every push |
| QEMU, CI job `cortexm` | Cortex-M4 and Cortex-M33 builds with CMSIS-NN and with the reference kernels; images linked for STM32L432, STM32F411, nRF52840, nRF54L15 and STM32U585 | every push |
| the ESP32-S3 board | the same build with esp-nn's S3 assembly kernels | when the board arrives |

The replay passes only if every golden window's int8 output is byte-identical to TFLite Micro's in Python, and a 700-sample golden recording gets the same threshold, residuals (to 1e-9) and alarms as the Python detector.

On Cortex-M (run `20261209T064059Z-cortexm`, a model of the deployed architecture): CMSIS-NN's DSP kernels pass the replay on both cores with 19 times fewer instructions per window than the reference kernels (875 thousand against 16.7 million, counted by QEMU), and the image, golden data included, fits the smallest part, an STM32L432KC, in 200 of its 256 KiB of flash and 39 of its 64 KiB of RAM. These images have not run on a board. Details, memory budget and how to change the model: [`docs/handoff.md`](docs/handoff.md).

## Vision: small objects on a GPU

VisDrone2019-DET has 6,471 train, 548 val and 1,610 test-dev frames up to 2000x1500 pixels, and about two thirds of its objects are smaller than 32x32 pixels. Squeezing such a frame into a 640-pixel model input shrinks those objects below what the model can resolve, so the study compares that baseline with slice-aided training (640-pixel tiles cut at native resolution) and tiled inference, then compresses the better model and measures every backend on the same frames.

| Question | Compared | Chosen on val by |
|---|---|---|
| How to look at a frame | whole frame at 640 and 1280; 640 tiles (SAHI's grid); tiles plus the whole frame | AP |
| Which model | YOLO26n on frames (3 seeds), on tiles, distilled from a YOLO26s teacher; our Albumentations pipeline against Ultralytics' defaults | AP |
| Which head | YOLO26's one-to-many head with NMS against its NMS-free one-to-one head | AP |
| What ships | PyTorch FP32 and FP16; ONNX Runtime CPU and CUDA; TensorRT FP32, FP16, four INT8 post-training variants, INT8 QAT; 30% channel-pruned | lowest latency within 1 AP point of FP32 |

Test-dev is scored once, after every choice, with bootstrap intervals and paired differences. AP is COCO-style and equal to pycocotools' (a test checks it), with VisDrone's ignored-region rule from the official toolkit; latency is per frame from decoded pixels to final detections, tiles batched into one call. The design, the metric details and how to deploy the engines elsewhere are in [`docs/vision.md`](docs/vision.md).

**Results: pending.** The full study runs for several hours on the desktop GPU; this section gets its numbers from the run records when it finishes.

## Geometry: sizes from one photo

![A synthetic test frame and its measurement](docs/images/geometry-example.png)

The objects lie in the blank band of a ChArUco board whose middle rows are not printed, so the 24 corners above and below them fix the plane on both sides, and the pose's error stays out of the sizes. Edges are measured in the photo, where the data is, then traced to the plane through the calibrated lens; a circle's radius gets back the sigma^2 / 2R that blur takes off it, with sigma measured from its own edges.

A synthetic study renders the sheet through a known webcam (1024 x 768, barrel distortion, blur, noise, JPEG), calibrates on 20 views and measures 504 sizes in 72 frames at 340 and 440 mm, tilted up to 35 degrees, six ways. Run `20261209T060214Z-geometry-full`, 2 minutes on 2 CPU cores:

| Method | Median abs error, mm (95% CI) | 95th percentile, mm | Mean signed, mm |
|---|---|---|---|
| **Full** | **0.004** (0.004-0.005) | **0.018** | -0.001 |
| Without the subpixel step | 0.096 (0.095-0.097) | 0.137 | -0.096 |
| Without the lens model | 0.299 (0.276-0.345) | 1.168 | +0.445 |
| Without the blur correction | 0.010 (0.008-0.011) | 0.074 | -0.017 |
| True camera and true pose | 0.003 (0.003-0.004) | 0.013 | +0.000 |

Edges and fits are nearly all the error: the real camera and pose instead of the calibrated and estimated ones improve the 95th percentile only from 0.018 to 0.013 mm. The intervals resample whole frames, since errors in one frame share its pose. These numbers are the method's floor under a known optical model; a real photo adds the printer's scale (measure the board: 175 mm), paper flatness and a real lens's blur. The method, the study, its limits and the procedure for real photos are in [`docs/geometry.md`](docs/geometry.md).

## Reproduce

Python 3.12 and [uv](https://docs.astral.sh/uv/); everything else is pinned in `uv.lock`. The sensors track trains on the CPU: its models are tiny, and CPU runs reproduce the recorded numbers.

```bash
uv sync --locked --all-extras   # the gpu extra (TensorRT, ONNX Runtime's CUDA libraries) needs Linux x86-64; CI installs the others
make check            # format, lint, mypy --strict, tests (two run whole studies on stand-in datasets)
make data             # SKAB, checked file by file
make study            # the full sensors study: about 45 minutes on 2 CPU cores, or the "sensors study" workflow
make firmware-model   # the newest run's deployed model as firmware files
make firmware-host    # the firmware's detector on this computer against the golden data
make firmware-cortexm # Cortex-M4 and M33 with CMSIS-NN in QEMU, every part's image linked (apt: gcc-arm-none-eabi,
                      # libnewlib-arm-none-eabi, libstdc++-arm-none-eabi-newlib, qemu-system-arm)
```

The vision track on an NVIDIA GPU:

```bash
make check-gpu        # TensorRT FP32, FP16 and INT8 engines on this GPU
make vision-smoke     # every stage on a sliver of VisDrone, one epoch each: proves the pipeline
make vision-study     # the full study; after an interruption, run it again to continue
```

The geometry track on any CPU:

```bash
make geometry-study   # the synthetic study: about 2 minutes on 2 CPU cores
make geometry-sheet   # the printable sheet; docs/geometry.md has the procedure for real photos
```

On an ESP32-S3, with [ESP-IDF v5.5.6](https://docs.espressif.com/projects/esp-idf/en/v5.5.6/esp32s3/get-started/):

```bash
cd firmware/esp32s3
idf.py set-target esp32s3 build flash monitor   # the boot log prints "edgeml: replay PASS"
```

## Repository

[`ARCHITECTURE.md`](ARCHITECTURE.md) has the layout, the import rules (the cores never import TensorFlow, torch or any runtime; a test enforces it) and how to extend each part. In short: `src/edgeml/sensors` holds the core (protocol, metrics, selection, report) and the adapters (SKAB, Keras, compression, LiteRT and TFLite Micro runtimes, export); `firmware/` holds the C++, the ESP-IDF project and the Cortex-M build; `src/edgeml/vision` holds the detection core (metrics, tiling, selection) and the adapters (VisDrone, Ultralytics training, pruning, ONNX and ModelOpt export, TensorRT, one detector for every backend); `src/edgeml/geometry` holds the fitting, camera-model and report core and the OpenCV adapters (board, calibration, measurement, the renderer for the study). CI runs lint, types and tests, a smoke study on SKAB with the host replay, then the board build and a QEMU boot.

## Pending

- The vision study's results, from the full run on the RTX 4060 Ti.
- Geometry on real photos: a printed sheet, a calibrated webcam, a bank card and objects measured with a caliper.
- The ESP32-S3 board has not arrived, so latency, power and esp-nn's S3 assembly kernels are not yet measured on it. After that comes live input from an MPU6050, with its own recordings and a model trained on them.
- Cycles and power on an STM32 or nRF board: the Cortex-M images link and pass in QEMU, but none has run on silicon.

## Licence

Code: MIT. SKAB data: GPL-3.0, fetched at run time and not redistributed; the firmware's golden data is synthetic. esp-tflite-micro, esp-nn, TensorFlow Lite Micro, CMSIS-NN and FlatBuffers: Apache-2.0, fetched at build time. VisDrone: academic use only, fetched at run time and not redistributed. The vision track imports Ultralytics, which is AGPL-3.0: whoever distributes or serves software built on it takes on the AGPL (or Ultralytics' commercial licence).
