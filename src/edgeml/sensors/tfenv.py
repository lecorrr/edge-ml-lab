"""The package's only way to import TensorFlow; these settings must precede its first import.

- Keras 2 (tf_keras): TensorFlow Model Optimization's QAT and pruning need it.
- CPU only: the models are tiny, CPU runs reproduce the recorded results, and TensorFlow 2.22's
  int8 converter fails on machines with an NVIDIA driver but no CUDA runtime.
- Quieter C++ logs.
"""

from __future__ import annotations

import os
import sys

# None means the import is blocked (as tests do), not that TensorFlow is loaded.
if sys.modules.get("tensorflow") is not None:
    raise RuntimeError(
        "TensorFlow was imported before edgeml.sensors.tfenv, so its settings cannot take"
        " effect; import TensorFlow through edgeml.sensors.tfenv"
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
