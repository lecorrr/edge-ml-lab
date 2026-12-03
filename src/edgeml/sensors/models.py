"""Keras autoencoders for sensor windows shaped (window, channels).

The student uses Conv2D over (window, 1, channels) instead of Conv1D: TFLite lowers Conv1D to
EXPAND_DIMS + CONV_2D + SQUEEZE, and quantisation-aware training supports Conv2D and
Conv2DTranspose directly. Both teachers pass each window through a small bottleneck, otherwise
they learn to copy the input and reconstruct anomalies as well.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from edgeml.sensors.tfenv import keras

layers = keras.layers


def skab_conv_ae(window: int, channels: int) -> Any:
    """SKAB's core/Conv_AE.py, layer for layer.

    The last layer has a single filter, so one series is compared with every channel; kept to
    reproduce the published result.
    """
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
    latent: int = 4  # values per token at the bottleneck


def transformer_ae(window: int, channels: int, size: TransformerSize | None = None) -> Any:
    """Tokens of `patch` time steps, each squeezed to `latent` values at the bottleneck."""
    size = size or TransformerSize()
    if window % size.patch:
        raise ValueError(f"window {window} must be a multiple of patch {size.patch}")
    tokens = window // size.patch
    inputs = keras.Input(shape=(window, channels))
    x = layers.Reshape((tokens, size.patch * channels))(inputs)
    x = layers.Dense(size.width)(x)
    x = PositionEmbedding(tokens, size.width)(x)
    for _ in range(size.blocks):
        x = _encoder_block(x, size.width, size.heads)
    x = layers.Dense(size.latent, name="bottleneck")(x)
    x = layers.Dense(size.width)(x)
    x = PositionEmbedding(tokens, size.width)(x)
    x = _encoder_block(x, size.width, size.heads)
    x = layers.Dense(size.patch * channels)(x)
    outputs = layers.Reshape((window, channels))(x)
    return keras.Model(inputs, outputs, name=f"transformer_ae_{size.width}_{size.latent}")


def _encoder_block(x: Any, width: int, heads: int) -> Any:
    attended = layers.MultiHeadAttention(num_heads=heads, key_dim=width // heads)(x, x)
    x = layers.LayerNormalization()(x + attended)
    expanded = layers.Dense(2 * width, activation="gelu")(x)
    return layers.LayerNormalization()(x + layers.Dense(width)(expanded))


@keras.utils.register_keras_serializable(package="edgeml")
class PositionEmbedding(keras.layers.Layer):  # type: ignore[misc]
    """A learned vector per token position, added to the tokens."""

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
