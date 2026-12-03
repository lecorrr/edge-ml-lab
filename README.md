# edge-ml-lab

[![ci](https://github.com/lecorrr/edge-ml-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/lecorrr/edge-ml-lab/actions/workflows/ci.yml)

Models trained, compressed and deployed to edge hardware, with every number traceable to a run record and a commit.

The first track is complete: anomaly detection on industrial sensor data ([SKAB](https://github.com/waico/SKAB)), compressed to an int8 model that runs in TensorFlow Lite Micro on an ESP32-S3. The firmware's C++ detector reproduces the Python one exactly: byte-identical int8 outputs, the same threshold, the same alarms.

## Results

SKAB outlier detection: 34 experiments, each scored on its rows after the first 400, with SKAB's published metrics. Run `20261202T165202Z-sensors-study` from commit `b27f19f`, 44 minutes on 2 CPU cores.

| Model | Parameters | Flash | RAM (tensor arena) | F1 (95% CI) | FAR % | MAR % |
|---|---|---|---|---|---|---|
| SKAB Conv-AE, published leaderboard | | | | 0.78 | 13.55 | 28.02 |
| SKAB Conv-AE, reproduced here (3 seeds) | one model per experiment | | | 0.783 (seeds 0.783-0.784) | 13.6 | 28.0 |
| **Deployed: 1,488-parameter student, int8, TFLite Micro** | 1,488 | 9.9 KiB | 6.6 KiB | **0.818** (0.770-0.854) | **11.9** | **23.7** |

The deployed model is on par with the best published result, and the model itself takes 9.9 KiB of flash and 6.6 KiB of tensor arena, at 52k multiply-accumulates per window. The interval contains 0.78, so this is parity, not a proven win. It is also not a like-for-like leaderboard entry: SKAB's baselines train on each experiment's first 400 rows, while this model trains once on all of them plus the anomaly-free recording, as a shipped model would; calibration and scoring are SKAB's, per experiment.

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

## How the numbers were made

- **Data.** SKAB at commit `b2c0d46`, 35 files, each checked against a SHA-256 in [`skab_manifest.json`](src/edgeml/sensors/skab_manifest.json) before use. SKAB is GPL-3.0, so it is downloaded at run time and never committed.
- **Protocol.** SKAB's scoring is reimplemented as published (residual, 4/3 x 99.9th-percentile threshold, window rule, F1, FAR and MAR) and validated first: SKAB's own Conv-AE, trained per experiment as SKAB does, reproduces at F1 0.783 on all three seeds against the published 0.78.
- **One model for every experiment.** A device ships one model and calibrates on site, so the models here are trained once, on each experiment's first 400 rows and the anomaly-free recording, and each experiment only fits its standardisation and threshold on its own first 400 rows. SKAB's baselines instead retrain per experiment.
- **Selection never sees the test labels.** Every choice (teacher, student, compression variant) is made on 25 episodes of synthetic anomalies (spikes, level shifts, drift, noise bursts, stuck sensors) injected into the held-out end of the anomaly-free recording. SKAB's labels are scored once, after the choices.
- **Spread, not single runs.** Every trained model runs with three seeds; tables give the mean and the range. The 95% intervals are bootstrapped over SKAB's 34 experiments.
- **Every run is recorded.** `runs/<time>-sensors-study/record.json` holds the commit, the full configuration, library versions, the machine and the metrics; a run started on an uncommitted tree says so.

## The firmware

```
standardise -> window (60 x C) -> int8 -> TFLite Micro -> residual -> threshold -> window rule
```

[`firmware/common`](firmware/common) is that pipeline in C++, written to match the Python code operation by operation: quantisation in double with the same rounding, numpy's linear quantile for the threshold, `-ffp-contract=off` so no fused multiply-add rounds differently on the S3's FPU. The export writes the model, its constants, its op resolver and golden data, and the replay check holds the two sides together:

| Where | What runs | Checked |
|---|---|---|
| this computer, `make firmware-host` | the firmware code and TFLite Micro's reference kernels, under ASan and UBSan | every push |
| QEMU, CI job `esp32s3` | the ESP-IDF build for the ESP32-S3, esp-nn's portable kernels | every push |
| the ESP32-S3 board | the same build with esp-nn's S3 assembly kernels | when the board arrives |

The replay passes only if every golden window's int8 output is byte-identical to TFLite Micro's in Python, and a 700-sample golden recording gets the same threshold, residuals (to 1e-9) and alarms as the Python detector. Details, memory budget and how to change the model: [`docs/handoff.md`](docs/handoff.md).

## Reproduce

Python 3.12 and [uv](https://docs.astral.sh/uv/). Everything else is pinned in `uv.lock`. The sensors track runs on the CPU; a GPU is neither needed nor used.

```bash
uv sync --all-extras
make check            # format, lint, mypy --strict, tests (one runs the whole study on a stand-in dataset)
make data             # SKAB, checked file by file
make study            # the full study: about 45 minutes on 2 CPU cores, or the "sensors study" workflow
make firmware-model   # the newest run's deployed model as firmware files
make firmware-host    # the firmware's detector on this computer against the golden data
```

On an ESP32-S3, with [ESP-IDF v5.5](https://docs.espressif.com/projects/esp-idf/en/v5.5.1/esp32s3/get-started/):

```bash
cd firmware/esp32s3
idf.py set-target esp32s3 build flash monitor   # the boot log ends with "edgeml: replay PASS"
```

## Repository

[`ARCHITECTURE.md`](ARCHITECTURE.md) has the layout, the import rules (the core never imports TensorFlow; a test enforces it) and how to extend each part. In short: `src/edgeml/sensors` holds the core (protocol, metrics, selection, report) and the adapters (SKAB, Keras, compression, LiteRT and TFLite Micro runtimes, export); `firmware/` holds the C++ and the ESP-IDF project; CI runs lint, types and tests, a smoke study on SKAB with the host replay, then the board build and a QEMU boot.

## Next

- **On the board:** latency and power with the S3 assembly kernels, then live input from an MPU6050 on a fan, with its own recordings and a model trained on them.
- **Vision track:** small-object detection on VisDrone, tiled inference, pruning, ONNX and TensorRT FP16/INT8 on an RTX 4060 Ti.
- **Metrology track:** camera calibration and sub-pixel edge measurement, checked against synthetic renders with exact ground truth.

## Licence

Code: MIT. SKAB data: GPL-3.0, fetched at run time and not redistributed; the firmware's golden data is synthetic. esp-tflite-micro and esp-nn: Apache-2.0, fetched at build time.
