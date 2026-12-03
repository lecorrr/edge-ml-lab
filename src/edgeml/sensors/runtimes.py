"""Keras, LiteRT and TFLite Micro behind the Reconstructor interface.

LiteRT is the interpreter a Linux board runs; TFLite Micro is the one the firmware links, used
here through its Python wrapper with the same C++ kernels.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from edgeml.sensors.contracts import (
    FloatArray,
    Int8Array,
    QuantParams,
    SensorsError,
    dequantize,
    quantize,
)

DEFAULT_ARENA_BYTES = 256 * 1024
PROBE_MODULE = "edgeml.sensors.arena_probe"
PROBE_TIMEOUT_S = 60


@dataclass
class KerasReconstructor:
    model: Any
    batch_size: int = 1024
    # SKAB's Conv-AE predicts one series and compares it with every channel.
    broadcast_single_channel: bool = False

    @property
    def name(self) -> str:
        return f"keras:{self.model.name}"

    def reconstruct(self, windows: FloatArray) -> FloatArray:
        # Fixed-size batches: predicting on arrays of varying length retraces the graph.
        parts = []
        for start in range(0, len(windows), self.batch_size):
            batch = windows[start : start + self.batch_size]
            padded = np.zeros((self.batch_size, *batch.shape[1:]), dtype=np.float32)
            padded[: len(batch)] = batch
            parts.append(np.asarray(self.model.predict_on_batch(padded))[: len(batch)])
        out = np.concatenate(parts)
        if self.broadcast_single_channel and out.shape[-1] == 1:
            out = np.broadcast_to(out, windows.shape)
        return np.asarray(out, dtype=np.float32)


def _quant(details: dict[str, Any]) -> QuantParams | None:
    if details["dtype"] != np.int8:
        return None
    scale, zero_point = details["quantization"]
    return QuantParams(float(scale), int(zero_point))


@dataclass
class LiteRTReconstructor:
    """LiteRT with reference kernels by default, which match TFLite Micro byte for byte.

    `reference_kernels=False` selects XNNPACK, as a Linux board would use; its int8 outputs can
    differ from the microcontroller's by one step.
    """

    model: bytes
    label: str = "model"
    reference_kernels: bool = True
    _interpreter: Any = field(init=False, repr=False)

    def __post_init__(self) -> None:
        from ai_edge_litert.interpreter import Interpreter, OpResolverType

        resolver = OpResolverType.BUILTIN_REF if self.reference_kernels else OpResolverType.AUTO
        self._interpreter = Interpreter(
            model_content=self.model, experimental_op_resolver_type=resolver
        )
        self._interpreter.allocate_tensors()

    @property
    def name(self) -> str:
        kernels = "ref" if self.reference_kernels else "xnnpack"
        return f"litert-{kernels}:{self.label}"

    @property
    def input_quant(self) -> QuantParams | None:
        return _quant(self._interpreter.get_input_details()[0])

    @property
    def output_quant(self) -> QuantParams | None:
        return _quant(self._interpreter.get_output_details()[0])

    @property
    def input_shape(self) -> tuple[int, ...]:
        return tuple(int(n) for n in self._interpreter.get_input_details()[0]["shape"])

    @property
    def output_shape(self) -> tuple[int, ...]:
        return tuple(int(n) for n in self._interpreter.get_output_details()[0]["shape"])

    @property
    def op_names(self) -> tuple[str, ...]:
        """The model's distinct builtin ops, sorted."""
        return tuple(sorted({op["op_name"] for op in self._interpreter._get_ops_details()}))

    def _invoke(self, window: np.ndarray) -> np.ndarray:
        interpreter = self._interpreter
        interpreter.set_tensor(interpreter.get_input_details()[0]["index"], window[np.newaxis])
        interpreter.invoke()
        return np.asarray(interpreter.get_tensor(interpreter.get_output_details()[0]["index"])[0])

    def run_int8(self, window: Int8Array) -> Int8Array:
        return self._invoke(window).astype(np.int8)

    def run_float(self, window: FloatArray) -> FloatArray:
        return self._invoke(window).astype(np.float32)

    def reconstruct(self, windows: FloatArray) -> FloatArray:
        return _run_each(
            windows, self.input_quant, self.output_quant, self.run_int8, self.run_float
        )


@dataclass
class TFLMReconstructor:
    model: bytes
    label: str = "model"
    arena_bytes: int = DEFAULT_ARENA_BYTES
    input_quant: QuantParams | None = None
    output_quant: QuantParams | None = None
    _interpreter: Any = field(init=False, repr=False)

    def __post_init__(self) -> None:
        from tflite_micro.python.tflite_micro import runtime

        self._interpreter = runtime.Interpreter.from_bytes(self.model, arena_size=self.arena_bytes)
        if self.input_quant is None or self.output_quant is None:
            probe = LiteRTReconstructor(self.model)
            self.input_quant, self.output_quant = probe.input_quant, probe.output_quant

    @property
    def name(self) -> str:
        return f"tflm:{self.label}"

    def run_int8(self, window: Int8Array) -> Int8Array:
        self._interpreter.set_input(window[np.newaxis], 0)
        self._interpreter.invoke()
        return np.asarray(self._interpreter.get_output(0)[0])

    def reconstruct(self, windows: FloatArray) -> FloatArray:
        return _run_each(windows, self.input_quant, self.output_quant, self.run_int8, None)


def _run_each(
    windows: FloatArray,
    input_quant: QuantParams | None,
    output_quant: QuantParams | None,
    run_int8: Callable[[Int8Array], Int8Array],
    run_float: Callable[[FloatArray], FloatArray] | None,
) -> FloatArray:
    if input_quant is None or output_quant is None:
        if run_float is None:
            raise SensorsError("this runtime is used for int8 models only")
        return np.stack([run_float(w) for w in windows]).astype(np.float32)
    quantized = quantize(windows, input_quant)
    out = np.stack([run_int8(w) for w in quantized])
    return dequantize(out, output_quant)


def int8_parity(
    model: bytes, windows: FloatArray, arena_bytes: int, reference_kernels: bool = True
) -> int:
    """How many windows give a different int8 output in LiteRT than in TFLite Micro."""
    litert = LiteRTReconstructor(model, reference_kernels=reference_kernels)
    tflm = TFLMReconstructor(model, arena_bytes=arena_bytes)
    if litert.input_quant is None:
        raise SensorsError("parity is defined for int8 models")
    differing = 0
    for window in quantize(windows, litert.input_quant):
        if not np.array_equal(litert.run_int8(window), tflm.run_int8(window)):
            differing += 1
    return differing


def _probe(model_path: Path, arena_bytes: int) -> subprocess.CompletedProcess[str]:
    """Run the model in a child process: a too-small arena can crash TFLite Micro."""
    command = [sys.executable, "-I", "-m", PROBE_MODULE, str(model_path), str(arena_bytes)]
    return subprocess.run(  # noqa: S603
        command, capture_output=True, text=True, timeout=PROBE_TIMEOUT_S, check=False
    )


def minimal_arena_bytes(model: bytes, upper: int = DEFAULT_ARENA_BYTES) -> int:
    """The smallest tensor arena, to 16 bytes, in which TFLite Micro can run the model."""
    with tempfile.TemporaryDirectory() as scratch:
        model_path = Path(scratch) / "model.tflite"
        model_path.write_bytes(model)
        largest = _probe(model_path, upper)
        if largest.returncode != 0:
            lines = largest.stderr.strip().splitlines() or ["no output"]
            raise SensorsError(
                f"the model does not run even in {upper} bytes of arena "
                f"(probe exit {largest.returncode}: {lines[-1]})"
            )
        low, high = 16, upper
        while high - low > 16:
            middle = (low + high) // 2 // 16 * 16
            if _probe(model_path, middle).returncode == 0:
                high = middle
            else:
                low = middle
    return high
