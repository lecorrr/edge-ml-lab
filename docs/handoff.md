# Handing the sensors model to firmware

What the embedded side receives from `edgeml sensors export`, what it can rely on, and how each promise is checked. Nothing here is copied by hand: every number comes from the generated files.

## The files

`uv run edgeml sensors export --run runs/<run> --out firmware/esp32s3/main/model` (or `make firmware-model` for the newest run) writes:

| File | Contents |
|---|---|
| `model_data.h`, `model_data.cc` | the int8 `.tflite` model as `g_model[]`, 16-byte aligned, and `g_model_len` |
| `model_config.h` | `MODEL_VERSION` (first 12 hex digits of the model's SHA-256), window, channels, calibration rows, input and output scale and zero point, `MODEL_ARENA_BYTES`, the threshold rule |
| `model_ops.h` | `AddModelOps()`: registers exactly the ops the model uses, and `ModelOpResolver` sized to them |
| `golden_vectors.h` | six standardised windows, TFLite Micro's int8 output for each, and its residual |
| `golden_stream.h` | a 700-sample raw recording, and the threshold, residual and alarm the Python detector computes for each of its windows |

The golden data comes from a seeded synthetic signal, never from SKAB, whose GPL-3.0 licence would otherwise travel with the firmware.

## The contract

| Step | Rule | Python | C++ |
|---|---|---|---|
| Standardise | per channel, mean and population standard deviation of the first 400 samples, in double, kept as float; a channel with (almost) no variance gets scale 1 | `preprocess.Standardizer` | `Standardizer` |
| Window | the last 60 standardised samples, `(time, channel)`, row-major; scored windows use samples after the first 400 only | `preprocess.windows` | `Detector::Push` |
| Quantise | divide by the input scale in double, round half away from zero with `floor(abs(x) + 0.5)`, add the zero point, saturate to -128..127 | `contracts.quantize` | `Quantize` |
| Infer | int8 `[1, 60, C]` in, int8 `[1, 60, C]` out | TFLite Micro | TFLite Micro |
| Dequantise | `(q - zero_point) * scale` in float | `contracts.dequantize` | `Dequantize` |
| Residual | mean over time of `abs(x - x_hat)` per channel, summed over channels, in double | `scoring.residuals` | `Detector::Residual` |
| Threshold | numpy's linear 0.999 quantile of the 341 calibration windows' residuals, times 4/3, in double | `scoring.upper_control_limit` | `Quantile`, `Detector::Calibrate` |
| Alarm | residual strictly above the threshold | `evaluate.score_stream` | `Detector::Push` |
| Anomaly | 59 alarming windows in a row; a stream decides this about 60 samples after the row it concerns | `scoring.window_rule` | `WindowRule` |

Two details matter for exact agreement. Threshold constants are double literals, and `-Wdouble-promotion` in the host build turns a float one into a compile error. And the firmware component is compiled with `-ffp-contract=off`, because a fused multiply-add on the S3's FPU rounds differently from numpy.

## How each promise is checked

| Where | Command | What passes |
|---|---|---|
| This computer | `make firmware-host` | the replay check, plus unit checks of `Quantize`, `Dequantize`, `Quantile`, `WindowRule` and `Standardizer` against values computed by the Python package |
| CI, every push | job `sensors` | the same, on a model trained in that job |
| QEMU, every push | job `esp32s3`, `firmware/esp32s3/qemu_check.sh` | the board build boots in Espressif's QEMU and prints `edgeml: replay PASS` |
| The board | `idf.py flash monitor` | the same line, with the real arena use and microseconds per window |

The replay check passes only if every golden window's int8 output is byte-identical to TFLite Micro's in Python, the residuals and the threshold agree to a relative 1e-9, and every alarm in the golden stream agrees. A residual within 1e-9 of the threshold is reported as a near tie instead of a mismatch.

QEMU runs esp-nn's portable C kernels (`sdkconfig.qemu`); the board runs its S3 assembly kernels. esp-nn keeps both bit-exact with TFLite Micro's reference kernels unless `CONFIG_NN_SKIP_NUDGE` is set, which this project never sets; the replay check on the board is what confirms it.

## Memory on the board

- Tensor arena: `MODEL_ARENA_BYTES`, the minimum TFLite Micro needs for the model (found by binary search, each probe in its own process) plus 25% for scratch the esp-nn kernels may want. The boot log prints how much is used.
- Detector: 400 x C floats of calibration samples, 341 doubles of calibration residuals and 60 x C floats of window: about 17 KB for 8 channels, in static storage.
- Flash: the model, TFLite Micro with only the registered kernels linked, and about 37 KB of golden data that a production build can leave out.

## Changing the model

1. Train and choose it with `make study`; the run lands in `runs/`.
2. `make firmware-model` writes its files; `model_config.h` and `model_ops.h` follow the model.
3. `make firmware-host`, then the board: both must print `edgeml: replay PASS`.
4. A new TFLite Micro version (the pin is in `firmware/esp32s3/main/idf_component.yml`) is a model change too: run all three checks again.

## Not measured yet

- Latency and power on the ESP32-S3 itself: the board has not arrived. QEMU's timings are emulated and are labelled as such.
- Live input: an MPU6050 on I2C, with its own channels, its own recordings and a model trained on them.
