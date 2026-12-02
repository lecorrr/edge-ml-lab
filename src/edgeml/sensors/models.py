"""Keras autoencoders for sensor windows of shape (window, channels).

- `skab_conv_ae`: SKAB's published Conv-AE, layer for layer, to reproduce its leaderboard entry.
- `student_conv_ae`: the model that ships to the microcontroller. Conv2D over (window, 1, channels)
  rather than Conv1D, because TFLite turns Conv1D into EXPAND_DIMS + CONV_2D + SQUEEZE and
  quantisation-aware training supports Conv2D and Conv2DTranspose directly.
- `gru_ae` and `transformer_ae`: larger teachers for distillation. Both squeeze each window
  through a bottleneck, or they would learn to copy their input and reconstruct anomalies too.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from edgeml.sensors.tfenv import keras

layers = keras.layers


def skab_conv_ae(window: int, channels: int) -> Any:
    """SKAB's core/Conv_AE.py. Its last layer has one filter: one series is predicted and compared
    with every channel, a quirk kept here so the reproduction is exact."""
    return keras.Sequential(
        [
            keras.Input(shape=(window, channels)),
            layers.Conv1D(32, 7, padding="same", strides=2, activation="relu"),
            layers.Dropout(0.2),
            layers.Conv1D(16, 7, padding="same", strides=2, activation="relu"),
            layers.Conv1DTranspose(16, 7, padding="same", strides=2, activation="relu"),
            layers.Dropout(0.2),
            layers.Conv1DTranspose(32, 7, padding="same", strides=2, activation="relu"),
            layers.Conv1DTranspose(1, 7, padding="same"),
        ],
        name="skab_conv_ae",
    )


def student_conv_ae(window: int, channels: int, filters: tuple[int, int] = (16, 8)) -> Any:
    """About 4k parameters at the default width: 4 KB of int8 weights."""
    wide, narrow = filters
    kernel = (7, 1)
    return keras.Sequential(
        [
            keras.Input(shape=(window, channels)),
            layers.Reshape((window, 1, channels)),
            layers.Conv2D(wide, kernel, strides=(2, 1), padding="same", activation="relu"),
            layers.Dropout(0.2),
            layers.Conv2D(narrow, kernel, strides=(2, 1), padding="same", activation="relu"),
            layers.Conv2DTranspose(
                narrow, kernel, strides=(2, 1), padding="same", activation="relu"
            ),
            layers.Dropout(0.2),
            layers.Conv2DTranspose(wide, kernel, strides=(2, 1), padding="same", activation="relu"),
            layers.Conv2D(channels, kernel, padding="same"),
            layers.Reshape((window, channels)),
        ],
        name=f"student_conv_ae_{wide}_{narrow}",
    )


def gru_ae(window: int, channels: int, units: int = 32) -> Any:
    """The whole window is encoded into one state of `units` numbers, then unrolled again."""
    return keras.Sequential(
        [
            keras.Input(shape=(window, channels)),
            layers.GRU(units),
            layers.RepeatVector(window),
            layers.GRU(units, return_sequences=True),
            layers.TimeDistributed(layers.Dense(channels)),
        ],
        name=f"gru_ae_{units}",
    )


@dataclass(frozen=True)
class TransformerSize:
    patch: int = 5  # time steps per token
    width: int = 32
    heads: int = 4
    blocks: int = 2
    latent: int = 4  # numbers per token at the bottleneck


def transformer_ae(window: int, channels: int, size: TransformerSize | None = None) -> Any:
    """Patches of `patch` steps become tokens; each token is squeezed to `latent` numbers.

    At the defaults a 60 x 8 window (480 values) passes through 12 x 4 = 48 numbers.
    """
    size = size or TransformerSize()
    patch, width, heads, blocks, latent = (
        size.patch,
        size.width,
        size.heads,
        size.blocks,
        size.latent,
    )
    if window % patch:
        raise ValueError(f"window {window} must be a multiple of patch {patch}")
    tokens = window // patch
    inputs = keras.Input(shape=(window, channels))
    x = layers.Reshape((tokens, patch * channels))(inputs)
    x = layers.Dense(width)(x)
    x = PositionEmbedding(tokens, width)(x)
    for _ in range(blocks):
        x = _encoder_block(x, width, heads)
    x = layers.Dense(latent, name="bottleneck")(x)
    x = layers.Dense(width)(x)
    x = PositionEmbedding(tokens, width)(x)
    x = _encoder_block(x, width, heads)
    x = layers.Dense(patch * channels)(x)
    outputs = layers.Reshape((window, channels))(x)
    return keras.Model(inputs, outputs, name=f"transformer_ae_{width}_{latent}")


def _encoder_block(x: Any, width: int, heads: int) -> Any:
    attended = layers.MultiHeadAttention(num_heads=heads, key_dim=width // heads)(x, x)
    x = layers.LayerNormalization()(x + attended)
    expanded = layers.Dense(2 * width, activation="gelu")(x)
    return layers.LayerNormalization()(x + layers.Dense(width)(expanded))


@keras.utils.register_keras_serializable(package="edgeml")
class PositionEmbedding(keras.layers.Layer):  # type: ignore[misc]
    """A learned vector per token position, added to the token."""

    def __init__(self, tokens: int, width: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.tokens, self.width = tokens, width

    def build(self, input_shape: Any) -> None:
        self.table = self.add_weight(
            name="table", shape=(self.tokens, self.width), initializer="random_normal"
        )

    def call(self, x: Any) -> Any:
        return x + self.table

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "tokens": self.tokens, "width": self.width}
