"""TensorFlow, imported one way for the whole track.

Keras 2 (tf_keras), because TensorFlow Model Optimization's quantisation-aware training and
pruning work only with it; the variable must be set before TensorFlow is first imported, which is
why every TensorFlow import in this package goes through this module.
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf
import tf_keras as keras

__all__ = ["keras", "seed_everything", "tf"]


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and TensorFlow, and make TensorFlow's kernels deterministic."""
    keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
