"""TensorFlow, imported one way for the whole track.

Three settings must be in place before TensorFlow loads, which is why every TensorFlow import in
this package goes through this module, and why it refuses to run after TensorFlow is loaded:

- Keras 2 (tf_keras): TensorFlow Model Optimization's quantisation-aware training and pruning
  work only with it.
- CPU only. The models have a few thousand parameters, so a GPU gains nothing, and CPU runs
  reproduce the recorded results. It also avoids a TensorFlow 2.22 failure: on a machine with an
  NVIDIA driver but no CUDA runtime, the int8 converter's graph optimiser finds the GPU through
  the driver and then raises "Error loading CUDA libraries". Applies to this process only.
- Quieter C++ logging.
"""

from __future__ import annotations

import os
import sys

# A None entry means an import of TensorFlow is blocked (tests do that), not that it is loaded.
if sys.modules.get("tensorflow") is not None:
    raise RuntimeError(
        "TensorFlow was imported before edgeml.sensors.tfenv, so its settings (Keras 2, CPU only)"
        " cannot take effect; import TensorFlow through edgeml.sensors.tfenv"
    )

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import tensorflow as tf
import tf_keras as keras

__all__ = ["keras", "seed_everything", "tf"]


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and TensorFlow, and make TensorFlow's kernels deterministic."""
    keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
