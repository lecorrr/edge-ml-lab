"""Models, compression, runtimes and export, on small random data (needs the sensors extra)."""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

if importlib.util.find_spec("tf_keras") is None:
    pytest.skip("needs the sensors extra", allow_module_level=True)
pytestmark = pytest.mark.tf

# compress, like every module here, loads TensorFlow through tfenv, which refuses to run after it.
from edgeml.sensors import arena_probe, compress, export, models, tfenv  # noqa: E402
from edgeml.sensors.contracts import WINDOW, SensorsError  # noqa: E402
from edgeml.sensors.runtimes import (  # noqa: E402
    KerasReconstructor,
    LiteRTReconstructor,
    TFLMReconstructor,
    int8_parity,
    minimal_arena_bytes,
)
from edgeml.sensors.tfenv import seed_everything  # noqa: E402
from edgeml.sensors.train import FitSettings, blended_targets, fit_autoencoder  # noqa: E402

CHANNELS = 3
QUICK = FitSettings(epochs=2, batch_size=32, patience=2)


def random_windows(count: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(WINDOW, dtype=np.float32)
    base = np.sin(t[None, :, None] / 5 + rng.uniform(0, 6, (count, 1, CHANNELS)))
    return (base + 0.1 * rng.normal(size=(count, WINDOW, CHANNELS))).astype(np.float32)


@pytest.fixture(scope="module")
def trained_student() -> Any:
    seed_everything(0)
    model = models.student_conv_ae(WINDOW, CHANNELS)
    fit_autoencoder(model, random_windows(256), random_windows(64, seed=1), QUICK)
    return model


@pytest.fixture(scope="module")
def int8_model(trained_student: Any) -> bytes:
    return compress.to_int8_tflite(trained_student, random_windows(128, seed=2))


def test_every_model_maps_a_window_to_a_window() -> None:
    for model in (
        models.student_conv_ae(WINDOW, CHANNELS),
        models.gru_ae(WINDOW, CHANNELS, units=8),
        models.transformer_ae(WINDOW, CHANNELS),
    ):
        assert model.output_shape == (None, WINDOW, CHANNELS)
    assert models.skab_conv_ae(WINDOW, CHANNELS).output_shape == (None, WINDOW, 1)
    with pytest.raises(ValueError, match="multiple of patch"):
        models.transformer_ae(WINDOW, CHANNELS, models.TransformerSize(patch=7))


def test_the_student_is_small_and_its_macs_are_counted_from_shapes() -> None:
    model = models.student_conv_ae(WINDOW, 8)
    assert model.count_params() == 4088
    # conv 30*16*7*8 + conv 15*8*7*16 + deconv 15*8*7*8 + deconv 30*8*7*16 + conv 60*8*7*16
    assert compress.multiply_accumulates(model) == 127_680


def test_channel_pruning_is_exact_when_the_dropped_channels_are_silent() -> None:
    seed_everything(1)
    model = models.student_conv_ae(WINDOW, CHANNELS)
    silent = {0: [1, 4, 7, 9, 12, 15], 1: [0, 3, 6], 2: [2, 5, 7], 3: [0, 2, 4, 6, 8, 10]}
    convs = compress._conv_layers(model)
    for index, channels in silent.items():
        kernel, bias = convs[index].get_weights()
        axis = 2 if index >= 2 else 3  # Conv2DTranspose kernels are (h, w, out, in)
        kernel = kernel.copy()
        np.moveaxis(kernel, axis, 0)[channels] = 0.0
        bias = bias.copy()
        bias[channels] = -1.0  # ReLU keeps a dropped channel at zero whatever reaches it
        convs[index].set_weights([kernel, bias])
    narrower = compress.channel_pruned(model, keep=(10, 5))
    x = random_windows(16, seed=3)
    np.testing.assert_allclose(narrower(x).numpy(), model(x).numpy(), atol=1e-5)
    assert compress.multiply_accumulates(narrower) < compress.multiply_accumulates(model)
    with pytest.raises(Exception, match="cannot keep 20"):
        compress.channel_pruned(model, keep=(20, 5))


def test_magnitude_pruning_zeroes_the_requested_share() -> None:
    seed_everything(2)
    model = models.student_conv_ae(WINDOW, CHANNELS)
    pruned = compress.magnitude_pruned(
        model, 0.5, random_windows(128), random_windows(32, 1), QUICK
    )
    kernels = [layer.get_weights()[0] for layer in compress._conv_layers(pruned)]
    zero_share = sum(int(np.sum(k == 0)) for k in kernels) / sum(k.size for k in kernels)
    assert 0.45 <= zero_share <= 0.55


def test_int8_model_runs_identically_in_litert_and_tflite_micro(int8_model: bytes) -> None:
    windows = random_windows(20, seed=4)
    arena = minimal_arena_bytes(int8_model)
    assert 1024 < arena < 64 * 1024
    assert int8_parity(int8_model, windows, arena_bytes=arena) == 0
    litert = LiteRTReconstructor(int8_model)
    tflm = TFLMReconstructor(int8_model, arena_bytes=arena)
    np.testing.assert_array_equal(litert.reconstruct(windows), tflm.reconstruct(windows))


def test_int8_model_stays_close_to_the_float_model(trained_student: Any, int8_model: bytes) -> None:
    windows = random_windows(20, seed=5)
    float_out = KerasReconstructor(trained_student).reconstruct(windows)
    int8_out = LiteRTReconstructor(int8_model).reconstruct(windows)
    assert np.abs(float_out - int8_out).mean() < 0.05


def test_quantization_aware_training_converts_to_int8(trained_student: Any) -> None:
    qat = compress.quantization_aware(
        trained_student, random_windows(128), random_windows(32, 1), QUICK
    )
    model = compress.to_int8_tflite(qat, random_windows(64, seed=6))
    assert LiteRTReconstructor(model).input_quant is not None
    assert int8_parity(model, random_windows(8, seed=7), arena_bytes=64 * 1024) == 0


def test_blended_targets_are_the_convex_combination() -> None:
    x = np.ones((2, WINDOW, CHANNELS), dtype=np.float32)
    t = np.zeros_like(x)
    np.testing.assert_allclose(blended_targets(x, t, 0.25), 0.75)
    with pytest.raises(Exception, match=r"0\.\.1"):
        blended_targets(x, t, 1.5)


def test_export_writes_headers_the_firmware_can_trust(int8_model: bytes, tmp_path: Path) -> None:
    arena = minimal_arena_bytes(int8_model)
    facts = export.write_firmware_files(tmp_path, int8_model, arena)
    data = (tmp_path / "model_data.cc").read_text()
    assert len(re.findall(r"0x[0-9a-f]{2}", data)) == len(int8_model)
    assert f"g_model_len = {len(int8_model)};" in data
    config = (tmp_path / "model_config.h").read_text()
    assert f'#define MODEL_VERSION "{facts.version}"' in config
    expected_arena = int(np.ceil(arena * export.ARENA_MARGIN / 16) * 16)
    assert f"#define MODEL_ARENA_BYTES {expected_arena}" in config
    # Threshold constants are doubles: the device computes the threshold in double, like numpy.
    assert "#define MODEL_UCL_FACTOR 1.3333333333333333\n" in config
    assert "#define MODEL_UCL_QUANTILE 0.999\n" in config
    ops = (tmp_path / "model_ops.h").read_text()
    assert f"constexpr int kModelOpCount = {len(facts.ops)};" in ops
    assert "resolver.AddConv2D()" in ops
    assert "resolver.AddTransposeConv()" in ops
    golden = (tmp_path / "golden_vectors.h").read_text()
    assert "#define GOLDEN_COUNT 6" in golden
    stream = (tmp_path / "golden_stream.h").read_text()
    assert "#define STREAM_ROWS 700" in stream
    assert "static const double kStreamThreshold = " in stream
    assert facts.channels == CHANNELS


def test_an_op_without_a_resolver_method_stops_the_export() -> None:
    with pytest.raises(SensorsError, match="no op-resolver method known for MYSTERY_OP"):
        export._ops(("CONV_2D", "MYSTERY_OP"))


def test_arena_search_survives_tflite_micro_crashing_on_a_small_arena() -> None:
    # TFLite Micro segfaults instead of failing at some too-small arenas for this model (seen
    # with 8 channels and 8/4 filters). Each probe runs in a child process, so the search lives.
    narrow = compress.channel_pruned(models.student_conv_ae(WINDOW, 8), (8, 4))
    calibration = np.random.default_rng(0).normal(size=(128, WINDOW, 8)).astype(np.float32)
    model = compress.to_int8_tflite(narrow, calibration)
    arena = minimal_arena_bytes(model)
    assert 1024 < arena < 64 * 1024
    with pytest.raises(SensorsError, match=r"does not run even in 64 bytes of arena \(probe exit"):
        minimal_arena_bytes(model, upper=64)


def test_arena_probe_runs_the_model_and_rejects_bad_arguments(
    int8_model: bytes, tmp_path: Path
) -> None:
    path = tmp_path / "model.tflite"
    path.write_bytes(int8_model)
    assert arena_probe.main([str(path), str(64 * 1024)]) == arena_probe.EXIT_FITS
    assert arena_probe.main([str(path)]) == arena_probe.EXIT_USAGE
    assert arena_probe.main([str(path), "-1"]) == arena_probe.EXIT_USAGE


def test_tensorflow_runs_on_the_cpu_only() -> None:
    # tfenv hides GPUs; its docstring says why (no gain, reproducible numbers, a TF 2.22 bug).
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
    assert tfenv.tf.config.list_physical_devices("GPU") == []


def test_tfenv_refuses_to_run_after_tensorflow_is_loaded() -> None:
    code = "import tensorflow\nimport edgeml.sensors.tfenv\n"
    result = subprocess.run(  # noqa: S603 (fixed arguments: this interpreter and constant code)
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=300, check=False
    )
    assert result.returncode != 0
    assert "TensorFlow was imported before edgeml.sensors.tfenv" in result.stderr
