"""Making the student smaller and integer-only, and saying what each step buys on a microcontroller.

- PTQ: convert a float model to full int8 with a representative dataset; no retraining.
- QAT: retrain with fake quantisation in the graph, so the weights adapt to int8 before conversion.
- Magnitude pruning: zero the smallest weights. The file compresses better, but TFLite Micro
  multiplies by every zero, so RAM and latency stay the same.
- Structured pruning: drop whole channels with the smallest L1 norm, then fine-tune. A narrower
  network, so fewer multiply-accumulates, a smaller arena and a faster invoke.
"""

from __future__ import annotations

import gzip
from collections.abc import Iterator
from typing import Any

import numpy as np

from edgeml.sensors.contracts import FloatArray, SensorsError
from edgeml.sensors.models import student_conv_ae
from edgeml.sensors.tfenv import keras, tf
from edgeml.sensors.train import FitExtras, FitSettings, fit_autoencoder

REPRESENTATIVE_WINDOWS = 500


def _representative(windows: FloatArray, seed: int = 0) -> Any:
    rng = np.random.default_rng(seed)
    picked = windows[
        rng.choice(len(windows), size=min(REPRESENTATIVE_WINDOWS, len(windows)), replace=False)
    ]

    def generate() -> Iterator[list[FloatArray]]:
        for window in picked:
            yield [window[np.newaxis].astype(np.float32)]

    return generate


def to_int8_tflite(model: Any, calibration: FloatArray) -> bytes:
    """Full-integer conversion: int8 weights, activations, input and output."""
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = _representative(calibration)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return bytes(converter.convert())


def to_float_tflite(model: Any) -> bytes:
    return bytes(tf.lite.TFLiteConverter.from_keras_model(model).convert())


def quantization_aware(
    model: Any, train: FloatArray, validation: FloatArray, settings: FitSettings
) -> Any:
    import tensorflow_model_optimization as tfmot

    quantized = tfmot.quantization.keras.quantize_model(model)
    fit_autoencoder(quantized, train, validation, settings)
    return quantized


def magnitude_pruned(
    model: Any, sparsity: float, train: FloatArray, validation: FloatArray, settings: FitSettings
) -> Any:
    import tensorflow_model_optimization as tfmot

    if not 0 < sparsity < 1:
        raise SensorsError(f"sparsity must be between 0 and 1, got {sparsity}")
    # The mask is recomputed every step: with a sparser schedule a short fine-tune ends before
    # the first update and nothing is pruned at all.
    schedule = tfmot.sparsity.keras.ConstantSparsity(sparsity, begin_step=0, frequency=1)
    pruned = tfmot.sparsity.keras.prune_low_magnitude(model, pruning_schedule=schedule)
    pruning_step = FitExtras(callbacks=(tfmot.sparsity.keras.UpdatePruningStep(),))
    fit_autoencoder(pruned, train, validation, settings, pruning_step)
    return tfmot.sparsity.keras.strip_pruning(pruned)


def _conv_layers(model: Any) -> list[Any]:
    kinds = (keras.layers.Conv2D, keras.layers.Conv2DTranspose)
    return [layer for layer in model.layers if isinstance(layer, kinds)]


def channel_pruned(model: Any, keep: tuple[int, int]) -> Any:
    """A narrower student holding the strongest channels of `model`, before fine-tuning.

    The student's convolutions are conv(wide) -> conv(narrow) -> deconv(narrow) -> deconv(wide)
    -> conv(channels). Each hidden layer keeps its `keep` output channels with the largest L1
    norm, and the next layer keeps the matching input slices. Conv2D kernels are
    (h, w, in, out); Conv2DTranspose kernels are (h, w, out, in).
    """
    convs = _conv_layers(model)
    if len(convs) != 5:
        raise SensorsError(f"expected the student's 5 convolutions, found {len(convs)}")
    wide, narrow = keep
    sizes = (wide, narrow, narrow, wide)
    kept: list[np.ndarray] = []
    for layer, size in zip(convs[:4], sizes, strict=True):
        kernel, _ = layer.get_weights()
        transposed = isinstance(layer, keras.layers.Conv2DTranspose)
        out_axis = 2 if transposed else 3
        if not 0 < size <= kernel.shape[out_axis]:
            raise SensorsError(
                f"{layer.name}: cannot keep {size} of {kernel.shape[out_axis]} channels"
            )
        norms = np.abs(kernel).sum(axis=tuple(a for a in range(4) if a != out_axis))
        kept.append(np.sort(np.argsort(norms)[::-1][:size]))
    window, channels = model.input_shape[1], model.input_shape[2]
    narrower = student_conv_ae(window, channels, filters=keep)
    previous: np.ndarray | None = None
    for layer, target, index in zip(convs, _conv_layers(narrower), [*kept, None], strict=True):
        kernel, bias = layer.get_weights()
        transposed = isinstance(layer, keras.layers.Conv2DTranspose)
        in_axis, out_axis = (3, 2) if transposed else (2, 3)
        if previous is not None:
            kernel = np.take(kernel, previous, axis=in_axis)
        if index is not None:
            kernel, bias = np.take(kernel, index, axis=out_axis), bias[index]
        target.set_weights([kernel, bias])
        previous = index
    return narrower


def multiply_accumulates(model: Any) -> int:
    """MACs per window, counted from the convolution shapes."""
    total = 0
    for layer in _conv_layers(model):
        kh, kw = layer.kernel_size
        in_channels = int(layer.input_shape[-1])
        out_h, out_w, out_channels = (int(v) for v in layer.output_shape[1:])
        if isinstance(layer, keras.layers.Conv2DTranspose):
            in_h, in_w = (int(v) for v in layer.input_shape[1:3])
            total += in_h * in_w * in_channels * kh * kw * out_channels
        else:
            total += out_h * out_w * out_channels * kh * kw * in_channels
    return total


def gzip_bytes(blob: bytes) -> int:
    return len(gzip.compress(blob, compresslevel=9, mtime=0))
